#include "expression/fusion.h"

#include "common/cuda_driver.h"

#include <nvrtc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/device_scalar.hpp>

#include "common/cudf_types.h"
#include "common/gpu.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/evaluator.h"
#include "creekdb/exception.h"

namespace creekdb::fusion {

namespace {

// ---------------------------------------------------------------------------------------------
// Physical types

enum class Phys : uint8_t { NONE, BOOL, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64 };

Phys physOf(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::BOOL: return Phys::BOOL;
    case TypeID::INT8: return Phys::I8;
    case TypeID::INT16: return Phys::I16;
    case TypeID::INT32:
    case TypeID::DATE: return Phys::I32;
    case TypeID::INT64:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ:
    case TypeID::INTERNAL_ID: return Phys::I64;
    case TypeID::UINT8: return Phys::U8;
    case TypeID::UINT16: return Phys::U16;
    case TypeID::UINT32: return Phys::U32;
    case TypeID::UINT64: return Phys::U64;
    case TypeID::FLOAT: return Phys::F32;
    case TypeID::DOUBLE: return Phys::F64;
    default: return Phys::NONE;
    }
}

const char* cName(Phys p) {
    switch (p) {
    case Phys::BOOL: return "bool";
    case Phys::I8: return "i8";
    case Phys::I16: return "i16";
    case Phys::I32: return "i32";
    case Phys::I64: return "i64";
    case Phys::U8: return "u8";
    case Phys::U16: return "u16";
    case Phys::U32: return "u32";
    case Phys::U64: return "u64";
    case Phys::F32: return "f32";
    case Phys::F64: return "f64";
    default: return "?";
    }
}

int widthOf(Phys p) {
    switch (p) {
    case Phys::BOOL:
    case Phys::I8:
    case Phys::U8: return 1;
    case Phys::I16:
    case Phys::U16: return 2;
    case Phys::I32:
    case Phys::U32:
    case Phys::F32: return 4;
    default: return 8;
    }
}

bool isFloat(Phys p) {
    return p == Phys::F32 || p == Phys::F64;
}
bool isInt(Phys p) {
    return p != Phys::NONE && p != Phys::BOOL && !isFloat(p);
}
bool isSigned(Phys p) {
    return p == Phys::I8 || p == Phys::I16 || p == Phys::I32 || p == Phys::I64;
}

// Plain numbers: excludes DATE, TIMESTAMP and INTERNAL_ID, whose arithmetic has other rules.
bool isNumber(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64:
    case TypeID::FLOAT:
    case TypeID::DOUBLE: return true;
    default: return false;
    }
}
bool isNumberOrBool(const LogicalType& t) {
    return isNumber(t) || t.id() == TypeID::BOOL;
}

// Host -> the 64-bit kernel argument holding a constant.
uint64_t constantWord(const Value& v, Phys p) {
    switch (p) {
    case Phys::BOOL: return v.get<uint8_t>() != 0;
    case Phys::I8: return static_cast<uint64_t>(static_cast<int64_t>(v.get<int8_t>()));
    case Phys::I16: return static_cast<uint64_t>(static_cast<int64_t>(v.get<int16_t>()));
    case Phys::I32: return static_cast<uint64_t>(static_cast<int64_t>(v.get<int32_t>()));
    case Phys::I64: return static_cast<uint64_t>(v.get<int64_t>());
    case Phys::U8: return v.get<uint8_t>();
    case Phys::U16: return v.get<uint16_t>();
    case Phys::U32: return v.get<uint32_t>();
    case Phys::U64: return v.get<uint64_t>();
    case Phys::F32: {
        const float f = v.get<float>();
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        return bits;
    }
    case Phys::F64: {
        const double d = v.get<double>();
        uint64_t bits;
        std::memcpy(&bits, &d, sizeof(bits));
        return bits;
    }
    default: throw InternalException("fusion: constant of an unsupported type");
    }
}

std::string int64Text(int64_t v) {
    if (v == INT64_MIN) {
        return "(-9223372036854775807LL-1)";
    }
    return std::to_string(v) + "LL";
}

int64_t minOf(Phys p) {
    switch (p) {
    case Phys::I8: return INT8_MIN;
    case Phys::I16: return INT16_MIN;
    case Phys::I32: return INT32_MIN;
    case Phys::I64: return INT64_MIN;
    default: return 0;
    }
}

uint64_t maxOf(Phys p) {
    switch (p) {
    case Phys::I8: return INT8_MAX;
    case Phys::I16: return INT16_MAX;
    case Phys::I32: return INT32_MAX;
    case Phys::I64: return INT64_MAX;
    case Phys::U8: return UINT8_MAX;
    case Phys::U16: return UINT16_MAX;
    case Phys::U32: return UINT32_MAX;
    default: return UINT64_MAX;
    }
}

// ---------------------------------------------------------------------------------------------
// Which nodes are operators of a fused kernel

enum class FnClass : uint8_t {
    NONE,
    ARITH,
    UNARY_SAME,  // NEGATE, ABS, CEIL, FLOOR
    SIGN,
    BITWISE,
    // DOUBLE -> DOUBLE. Only functions with an exact result: SIN, LN, ^ and the like are not correctly
    // rounded, their last bit depends on the compiler's --fmad (the kernels nvcc built contract, NVRTC
    // here does not), so they stay leaves. FusionE2E.FloatingPointIsBitIdentical found pow differing.
    MATH1,
    COALESCE,
    NULLIF,
    COMPARE,
    CUDA,
};

struct FnInfo {
    FnClass cls;
    const char* text; // ARITH, MATH: helper function; BITWISE, COMPARE: operator
};

const std::map<std::string, FnInfo>& functionTable() {
    static const std::map<std::string, FnInfo> table = {
        {"+", {FnClass::ARITH, "creekdb_add"}},
        {"-", {FnClass::ARITH, "creekdb_sub"}},
        {"*", {FnClass::ARITH, "creekdb_mul"}},
        {"/", {FnClass::ARITH, "creekdb_div"}},
        {"%", {FnClass::ARITH, "creekdb_mod"}},
        {"NEGATE", {FnClass::UNARY_SAME, "creekdb_neg"}},
        {"ABS", {FnClass::UNARY_SAME, "creekdb_abs"}},
        {"CEIL", {FnClass::UNARY_SAME, "creekdb_ceil"}},
        {"FLOOR", {FnClass::UNARY_SAME, "creekdb_floor"}},
        {"SIGN", {FnClass::SIGN, "creekdb_sign"}},
        {"BITWISE_AND", {FnClass::BITWISE, "creekdb_band"}},
        {"BITWISE_OR", {FnClass::BITWISE, "creekdb_bor"}},
        {"BITWISE_XOR", {FnClass::BITWISE, "creekdb_bxor"}},
        {"BITSHIFT_LEFT", {FnClass::BITWISE, "creekdb_shl"}},
        {"BITSHIFT_RIGHT", {FnClass::BITWISE, "creekdb_shr"}},
        {"DEGREES", {FnClass::MATH1, "creekdb_degrees"}},
        {"RADIANS", {FnClass::MATH1, "creekdb_radians"}},
        {"SQRT", {FnClass::MATH1, "sqrt"}},
        {"EVEN", {FnClass::MATH1, "creekdb_even"}},
        {"COALESCE", {FnClass::COALESCE, ""}},
        {"IFNULL", {FnClass::COALESCE, ""}},
        {"NULLIF", {FnClass::NULLIF, ""}},
        {"EQUALS", {FnClass::COMPARE, "=="}},
        {"NOT_EQUALS", {FnClass::COMPARE, "!="}},
        {"GREATER_THAN", {FnClass::COMPARE, ">"}},
        {"GREATER_THAN_EQUALS", {FnClass::COMPARE, ">="}},
        {"LESS_THAN", {FnClass::COMPARE, "<"}},
        {"LESS_THAN_EQUALS", {FnClass::COMPARE, "<="}},
    };
    return table;
}

bool allPhys(const Expr& e) {
    return std::all_of(e.children.begin(), e.children.end(),
        [](const ExprPtr& c) { return physOf(c->type) != Phys::NONE; });
}

bool sameTypeChildren(const Expr& e) {
    return std::all_of(e.children.begin(), e.children.end(),
        [&](const ExprPtr& c) { return c->type == e.type; });
}

// The class of a FUNCTION node when it can be fused (types checked).
FnInfo classify(const Expr& e) {
    const FnInfo none{FnClass::NONE, ""};
    const auto& fn = *e.function;
    if (fn.cuda) {
        return allPhys(e) && physOf(e.type) != Phys::NONE ? FnInfo{FnClass::CUDA, ""} : none;
    }
    if (fn.flags & FN_VOLATILE) {
        return none;
    }
    const auto& table = functionTable();
    auto it = table.find(fn.name);
    if (it == table.end()) {
        return none;
    }
    const auto argc = e.children.size();
    const bool sameAsResult = sameTypeChildren(e);
    switch (it->second.cls) {
    case FnClass::ARITH:
        return argc == 2 && sameAsResult && isNumber(e.type) ? it->second : none;
    case FnClass::UNARY_SAME:
        return argc == 1 && sameAsResult && isNumber(e.type) ? it->second : none;
    case FnClass::SIGN:
        return argc == 1 && isNumber(e.children[0]->type) && e.type.id() == TypeID::INT64 ? it->second
                                                                                          : none;
    case FnClass::BITWISE:
        return argc == 2 && sameAsResult && e.type.id() == TypeID::INT64 ? it->second : none;
    case FnClass::MATH1:
        return argc == 1 && sameAsResult && e.type.id() == TypeID::DOUBLE ? it->second : none;
    case FnClass::COALESCE:
    case FnClass::NULLIF:
        return argc >= 1 && sameAsResult && physOf(e.type) != Phys::NONE ? it->second : none;
    case FnClass::COMPARE:
        return argc == 2 && e.children[0]->type == e.children[1]->type &&
                       physOf(e.children[0]->type) != Phys::NONE
                   ? it->second
                   : none;
    default: return none;
    }
}

bool constantIsNull(const Expr& e, const EvalContext& ctx) {
    if (e.kind == ExprKind::LITERAL) {
        return e.value.isNull();
    }
    if (e.kind == ExprKind::PARAMETER && ctx.parameters) {
        auto it = ctx.parameters->find(e.name);
        return it != ctx.parameters->end() && it->second.isNull();
    }
    return false;
}

bool hasVolatile(const Expr& e) {
    if (e.kind == ExprKind::FUNCTION && (e.function->flags & FN_VOLATILE)) {
        return true;
    }
    return std::any_of(e.children.begin(), e.children.end(), [](const ExprPtr& c) { return hasVolatile(*c); });
}

bool isOperator(const Expr& e, const EvalContext& ctx) {
    switch (e.kind) {
    case ExprKind::AND:
    case ExprKind::OR:
    case ExprKind::XOR:
    case ExprKind::NOT: return allPhys(e);
    case ExprKind::IS_NULL:
    case ExprKind::IS_NOT_NULL: return e.children[0]->type.id() != TypeID::ANY;
    case ExprKind::COMPARISON:
        return e.children[0]->type == e.children[1]->type && physOf(e.children[0]->type) != Phys::NONE;
    case ExprKind::CAST:
        // Numbers do not cast to BOOL (castColumn refuses).
        return isNumberOrBool(e.children[0]->type) && isNumber(e.type);
    case ExprKind::CASE: {
        // A side effect must happen only on the rows that take the branch: evalNode's row-by-row path.
        if (physOf(e.type) == Phys::NONE || hasVolatile(e)) {
            return false;
        }
        const size_t branches = (e.children.size() - 1) / 2;
        for (size_t b = 0; b < branches; b++) {
            if (e.children[2 * b + 1]->type != e.type || e.children[2 * b]->type.id() != TypeID::BOOL) {
                return false;
            }
        }
        return e.children.back()->type == e.type;
    }
    case ExprKind::FUNCTION: {
        if (classify(e).cls == FnClass::NONE) {
            return false;
        }
        // The evaluator does not even evaluate the later arguments of a NULL-propagating function
        // after a NULL constant; leave such a call to it.
        if (!(e.function->flags & FN_SPECIAL_NULLS)) {
            for (const auto& c : e.children) {
                if (constantIsNull(*c, ctx)) {
                    return false;
                }
            }
        }
        return true;
    }
    default: return false;
    }
}

// ---------------------------------------------------------------------------------------------
// Kernel generation

constexpr const char* PRELUDE = R"CREEKDB(
typedef signed char i8; typedef short i16; typedef int i32; typedef long long i64;
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32;
typedef unsigned long long u64; typedef float f32; typedef double f64;
typedef i8 int8_t; typedef i16 int16_t; typedef i32 int32_t; typedef i64 int64_t;
typedef u8 uint8_t; typedef u16 uint16_t; typedef u32 uint32_t; typedef u64 uint64_t;
#define GF __forceinline__ __device__
GF bool creekdb_bit(const u32* m, i64 k) { return (m[k >> 5] >> (k & 31)) & 1u; }
GF f32 creekdb_f32(u64 w) { union { u32 a; f32 b; } u; u.a = (u32)w; return u.b; }
GF f64 creekdb_f64(u64 w) { union { u64 a; f64 b; } u; u.a = w; return u.b; }
#define GG_NARROW(T, LO, HI) \
GF T creekdb_add(T a, T b, bool& o) { const i64 r = (i64)a + (i64)b; o = r < LO || r > HI; return (T)r; } \
GF T creekdb_sub(T a, T b, bool& o) { const i64 r = (i64)a - (i64)b; o = r < LO || r > HI; return (T)r; } \
GF T creekdb_mul(T a, T b, bool& o) { const i64 r = (i64)a * (i64)b; o = r < LO || r > HI; return (T)r; }
GG_NARROW(i8, -128LL, 127LL) GG_NARROW(i16, -32768LL, 32767LL)
GG_NARROW(i32, -2147483648LL, 2147483647LL)
GG_NARROW(u8, 0LL, 255LL) GG_NARROW(u16, 0LL, 65535LL)
GF u32 creekdb_add(u32 a, u32 b, bool& o) { const u32 r = a + b; o = r < a; return r; }
GF u32 creekdb_sub(u32 a, u32 b, bool& o) { o = a < b; return a - b; }
GF u32 creekdb_mul(u32 a, u32 b, bool& o) { const u64 r = (u64)a * b; o = r > 0xffffffffULL; return (u32)r; }
GF i64 creekdb_add(i64 a, i64 b, bool& o) { const i64 r = (i64)((u64)a + (u64)b); o = ((a ^ r) & (b ^ r)) < 0; return r; }
GF i64 creekdb_sub(i64 a, i64 b, bool& o) { const i64 r = (i64)((u64)a - (u64)b); o = ((a ^ b) & (a ^ r)) < 0; return r; }
GF i64 creekdb_mul(i64 a, i64 b, bool& o) { const i64 r = (i64)((u64)a * (u64)b); o = __mul64hi(a, b) != (r >> 63); return r; }
GF u64 creekdb_add(u64 a, u64 b, bool& o) { const u64 r = a + b; o = r < a; return r; }
GF u64 creekdb_sub(u64 a, u64 b, bool& o) { o = a < b; return a - b; }
GF u64 creekdb_mul(u64 a, u64 b, bool& o) { o = __umul64hi(a, b) != 0; return a * b; }
#define GG_DIV_SIGNED(T, LO) \
GF T creekdb_div(T a, T b, bool& o) { o = b == 0 || (a == LO && b == -1); return o ? (T)0 : (T)(a / b); } \
GF T creekdb_mod(T a, T b, bool& o) { o = b == 0 || (a == LO && b == -1); return o ? (T)0 : (T)(a % b); } \
GF T creekdb_neg(T a, bool& o) { o = a == LO; return (T)(0 - (u64)a); } \
GF T creekdb_abs(T a, bool& o) { o = a == LO; return a < 0 ? (T)(0 - (u64)a) : a; } \
GF T creekdb_ceil(T a, bool& o) { o = false; return a; } \
GF T creekdb_floor(T a, bool& o) { o = false; return a; } \
GF i64 creekdb_sign(T a) { return a > 0 ? 1 : (a < 0 ? -1 : 0); }
GG_DIV_SIGNED(i8, (i8)-128) GG_DIV_SIGNED(i16, (i16)-32768) GG_DIV_SIGNED(i32, (i32)(-2147483647 - 1))
GG_DIV_SIGNED(i64, (-9223372036854775807LL - 1))
#define GG_DIV_UNSIGNED(T) \
GF T creekdb_div(T a, T b, bool& o) { o = b == 0; return o ? (T)0 : (T)(a / b); } \
GF T creekdb_mod(T a, T b, bool& o) { o = b == 0; return o ? (T)0 : (T)(a % b); } \
GF T creekdb_neg(T a, bool& o) { o = false; return (T)(0 - a); } \
GF T creekdb_abs(T a, bool& o) { o = false; return a; } \
GF T creekdb_ceil(T a, bool& o) { o = false; return a; } \
GF T creekdb_floor(T a, bool& o) { o = false; return a; } \
GF i64 creekdb_sign(T a) { return a > 0 ? 1 : 0; }
GG_DIV_UNSIGNED(u8) GG_DIV_UNSIGNED(u16) GG_DIV_UNSIGNED(u32) GG_DIV_UNSIGNED(u64)
#define GG_FP(T) \
GF T creekdb_add(T a, T b, bool& o) { o = false; return a + b; } \
GF T creekdb_sub(T a, T b, bool& o) { o = false; return a - b; } \
GF T creekdb_mul(T a, T b, bool& o) { o = false; return a * b; } \
GF T creekdb_div(T a, T b, bool& o) { o = false; return a / b; } \
GF T creekdb_mod(T a, T b, bool& o) { o = false; return (T)fmod((f64)a, (f64)b); } \
GF T creekdb_neg(T a, bool& o) { o = false; return -a; } \
GF T creekdb_abs(T a, bool& o) { o = false; return a < 0 ? -a : (a == 0 ? (T)0 : a); } \
GF T creekdb_ceil(T a, bool& o) { o = false; return (T)ceil((f64)a); } \
GF T creekdb_floor(T a, bool& o) { o = false; return (T)floor((f64)a); } \
GF i64 creekdb_sign(T a) { return a > 0 ? 1 : (a < 0 || signbit(a) ? -1 : 0); }
GG_FP(f32) GG_FP(f64)
GF i64 creekdb_band(i64 a, i64 b) { return a & b; }
GF i64 creekdb_bor(i64 a, i64 b) { return a | b; }
GF i64 creekdb_bxor(i64 a, i64 b) { return a ^ b; }
GF i64 creekdb_shl(i64 a, i64 b) { return (i64)((u64)a << (b & 63)); }
GF i64 creekdb_shr(i64 a, i64 b) { return a >> (b & 63); }
GF f64 creekdb_degrees(f64 x) { return x * (180.0 / 3.14159265358979323846); }
GF f64 creekdb_radians(f64 x) { return x * (3.14159265358979323846 / 180.0); }
GF f64 creekdb_even(f64 x) { f64 v = x >= 0 ? ceil(x) : floor(x); if (fmod(v, 2.0) != 0) { v += x >= 0 ? 1 : -1; } return v; }
)CREEKDB";

// Kernel arguments are limited to 4 KB; a shape this large would rather stay node by node anyway.
constexpr int MAX_OPERATORS = 4096;
constexpr size_t MAX_INPUTS = 128;

// A kernel input: the result of a subtree the normal evaluator computes.
struct Slot {
    Slot(const Expr* expr_, Phys phys_, bool validityOnly_, Operand op_ = {})
        : expr(expr_), phys(phys_), validityOnly(validityOnly_), op(std::move(op_)) {}

    const Expr* expr;
    Phys phys;
    bool validityOnly; // IS NULL of a type the kernel cannot read: only the mask is used
    Operand op;
    std::string value;   // variable names in the generated row body
    std::string valid;
    bool nonNull = false;
    bool constantNull = false;
};

// Variables holding a node's value and validity.
struct Var {
    std::string value;
    std::string valid;
    bool nonNull;
};

uint64_t hashText(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h = (h ^ c) * 1099511628211ULL;
    }
    return h;
}

class Region {
public:
    Region(const EvalContext& ctx) : ctx_(ctx) {}

    void collect(const Expr& e) {
        if (!isOperator(e, ctx_)) {
            addLeaf(e, physOf(e.type), false);
            return;
        }
        operators_++;
        appendShape(e);
        if ((e.kind == ExprKind::IS_NULL || e.kind == ExprKind::IS_NOT_NULL) &&
            physOf(e.children[0]->type) == Phys::NONE) {
            addLeaf(*e.children[0], Phys::NONE, true);
            return;
        }
        for (const auto& c : e.children) {
            collect(*c);
        }
    }

    // The call itself is the only operator; its arguments were evaluated by the caller.
    void collectCall(const Expr& call, std::vector<Operand>& args) {
        operators_ = 1;
        for (size_t i = 0; i < args.size(); i++) {
            slots_.emplace_back(call.children[i].get(), physOf(call.children[i]->type), false,
                std::move(args[i]));
            bySlot_[call.children[i].get()] = i;
        }
    }

    int operators() const { return operators_; }
    bool readsRows() const { return readsRows_; }
    const std::string& shape() const { return shape_; }
    std::vector<Slot>& slots() { return slots_; }

    // Evaluated slots only: operands -> source + kernel arguments.
    std::string generate(const Expr& root, cudf::size_type numRows, bool& nullable,
        std::vector<uint64_t>& words);

    // The subtree with slots replaced by references to their operands: `e` evaluated node by node
    // on the same leaf columns.
    ExprPtr rewritten(const Expr& e, std::vector<cudf::column_view>& columns) const;

private:
    void addLeaf(const Expr& e, Phys phys, bool validityOnly) {
        shape_ += phys == Phys::NONE ? "?" : cName(phys);
        if (e.kind == ExprKind::COLUMN) {
            // The same column read twice is one input.
            auto it = byColumn_.find(e.index);
            if (it != byColumn_.end()) {
                slots_[it->second].validityOnly &= validityOnly;
                bySlot_[&e] = it->second;
                shape_ += "#" + std::to_string(it->second);
                return;
            }
            byColumn_[e.index] = slots_.size();
        }
        if (e.kind != ExprKind::LITERAL && e.kind != ExprKind::PARAMETER) {
            readsRows_ = true;
        }
        if (constantIsNull(e, ctx_)) {
            shape_ += "N";
        }
        bySlot_[&e] = slots_.size();
        slots_.emplace_back(&e, phys, validityOnly);
        shape_ += ",";
    }

    void appendShape(const Expr& e) {
        shape_ += static_cast<char>('A' + static_cast<int>(e.kind));
        shape_ += cName(physOf(e.type));
        if (e.kind == ExprKind::COMPARISON) {
            shape_ += static_cast<char>('0' + static_cast<int>(e.cmp));
        }
        if (e.kind == ExprKind::FUNCTION) {
            shape_ += e.function->name;
            if (e.function->cuda) {
                shape_ += std::to_string(hashText(e.function->cuda->source));
            }
        }
        shape_ += ":" + std::to_string(e.children.size()) + ";";
    }

    Var generateNode(const Expr& e);
    Var generateFunction(const Expr& e);
    Var generateCast(const Expr& e);
    std::string nextId() { return std::to_string(nextVar_++); }

    const EvalContext& ctx_;
    std::vector<Slot> slots_;
    std::unordered_map<uint32_t, size_t> byColumn_;
    std::unordered_map<const Expr*, size_t> bySlot_;
    std::string shape_;
    int operators_ = 0;
    bool readsRows_ = false;
    int nextVar_ = 0;
    std::string body_;
    std::string udfs_;
    std::vector<uint64_t> emittedUdfs_;
};

std::string andValid(const Var& a, const Var& b) {
    if (a.nonNull) {
        return b.valid;
    }
    if (b.nonNull) {
        return a.valid;
    }
    return "(" + a.valid + " & " + b.valid + ")";
}

Var Region::generateCast(const Expr& e) {
    const Var a = generateNode(*e.children[0]);
    const Phys from = physOf(e.children[0]->type);
    const Phys to = physOf(e.type);
    const auto id = nextId();
    const std::string v = "v" + id;
    const std::string n = a.valid;
    const std::string T = cName(to);
    std::string overflow;
    std::string conversion = "(" + T + ")" + a.value;
    if (isFloat(to)) {
        // As is.
    } else if (from == Phys::BOOL) {
        conversion = "(" + T + ")(" + a.value + " ? 1 : 0)";
    } else if (isFloat(from)) {
        // Round half to even; [lo, hi) as the unfused cast.
        const std::string lo = isSigned(to) ? "-" + std::to_string(uint64_t{1} << (widthOf(to) * 8 - 1)) + ".0" : "0.0";
        const std::string hi = isSigned(to)
                                   ? std::to_string(uint64_t{1} << (widthOf(to) * 8 - 1)) + ".0"
                                   : (widthOf(to) == 8 ? "18446744073709551616.0"
                                                       : std::to_string(uint64_t{1} << (widthOf(to) * 8)) + ".0");
        body_ += "const f64 r" + id + " = rint((f64)" + a.value + ");\n";
        overflow = "!(r" + id + " >= " + lo + " && r" + id + " < " + hi + ")";
        conversion = "(" + T + ")r" + id;
    } else if (isSigned(from) == isSigned(to)) {
        if (widthOf(to) < widthOf(from)) {
            overflow = isSigned(from) ? "(i64)" + a.value + " < " + int64Text(minOf(to)) + " || (i64)" +
                                            a.value + " > " + int64Text(static_cast<int64_t>(maxOf(to)))
                                      : "(u64)" + a.value + " > " + std::to_string(maxOf(to)) + "ULL";
        }
    } else if (isSigned(from)) {
        overflow = a.value + " < 0 || (u64)" + a.value + " > " + std::to_string(maxOf(to)) + "ULL";
    } else {
        overflow = "(u64)" + a.value + " > " + std::to_string(maxOf(to)) + "ULL";
    }
    if (overflow.empty()) {
        body_ += "const " + T + " " + v + " = " + conversion + ";\n";
    } else {
        body_ += "const bool o" + id + " = " + overflow + ";\n";
        body_ += "const " + T + " " + v + " = o" + id + " ? (" + T + ")0 : " + conversion + ";\n";
        body_ += "err = err | (" + a.valid + " & o" + id + ");\n";
    }
    return Var{v, n, a.nonNull};
}

Var Region::generateFunction(const Expr& e) {
    const auto info = classify(e);
    const std::string T = cName(physOf(e.type));
    if (info.cls == FnClass::COALESCE) {
        std::vector<Var> args;
        for (const auto& c : e.children) {
            args.push_back(generateNode(*c));
        }
        const auto id = nextId();
        std::string value = args.back().value;
        std::string valid = args.back().valid;
        bool nonNull = args.back().nonNull;
        for (size_t i = args.size() - 1; i-- > 0;) {
            if (args[i].nonNull) {
                value = args[i].value;
                valid = "true";
                nonNull = true;
                continue;
            }
            value = "(" + args[i].valid + " ? " + args[i].value + " : " + value + ")";
            valid = "(" + args[i].valid + " | " + valid + ")";
        }
        body_ += "const " + T + " v" + id + " = " + value + ";\n";
        body_ += "const bool n" + id + " = " + valid + ";\n";
        return Var{"v" + id, "n" + id, nonNull};
    }
    std::vector<Var> args;
    for (const auto& c : e.children) {
        args.push_back(generateNode(*c));
    }
    const auto id = nextId();
    const std::string v = "v" + id;
    const std::string n = "n" + id;
    switch (info.cls) {
    case FnClass::NULLIF: {
        const auto both = andValid(args[0], args[1]);
        body_ += "const bool n" + id + " = " + args[0].valid + " & !(" + both + " & (" + args[0].value +
                 " == " + args[1].value + "));\n";
        return Var{args[0].value, n, false};
    }
    case FnClass::COMPARE: {
        body_ += "const bool " + v + " = " + args[0].value + " " + info.text + " " + args[1].value + ";\n";
        const bool nonNull = args[0].nonNull && args[1].nonNull;
        body_ += "const bool " + n + " = " + andValid(args[0], args[1]) + ";\n";
        return Var{v, n, nonNull};
    }
    case FnClass::ARITH: {
        body_ += "bool o" + id + " = false;\n";
        body_ += "const " + T + " " + v + " = " + info.text + "(" + args[0].value + ", " + args[1].value +
                 ", o" + id + ");\n";
        body_ += "const bool " + n + " = " + andValid(args[0], args[1]) + ";\n";
        if (isInt(physOf(e.type))) {
            body_ += "err = err | (" + n + " & o" + id + ");\n";
        }
        return Var{v, n, args[0].nonNull && args[1].nonNull};
    }
    case FnClass::UNARY_SAME: {
        body_ += "bool o" + id + " = false;\n";
        body_ += "const " + T + " " + v + " = " + info.text + "(" + args[0].value + ", o" + id + ");\n";
        body_ += "err = err | (" + args[0].valid + " & o" + id + ");\n";
        return Var{v, args[0].valid, args[0].nonNull};
    }
    case FnClass::SIGN:
    case FnClass::MATH1:
        body_ += "const " + T + " " + v + " = " + info.text + "(" + args[0].value + ");\n";
        return Var{v, args[0].valid, args[0].nonNull};
    case FnClass::BITWISE:
        body_ += "const " + T + " " + v + " = " + info.text + "(" + args[0].value + ", " + args[1].value + ");\n";
        body_ += "const bool " + n + " = " + andValid(args[0], args[1]) + ";\n";
        return Var{v, n, args[0].nonNull && args[1].nonNull};
    case FnClass::CUDA: {
        const auto& body = *e.function->cuda;
        const auto hash = hashText(body.source);
        const std::string ns = "creekdb_udf_" + std::to_string(hash);
        if (std::find(emittedUdfs_.begin(), emittedUdfs_.end(), hash) == emittedUdfs_.end()) {
            emittedUdfs_.push_back(hash);
            udfs_ += "namespace " + ns + " {\n" + body.source + "\n}\n";
        }
        std::string valid = args.empty() ? "true" : args[0].valid;
        bool nonNull = args.empty() || args[0].nonNull;
        std::string call = ns + "::" + body.entry + "(";
        for (size_t i = 0; i < args.size(); i++) {
            call += (i ? ", " : "") + args[i].value;
            if (i > 0) {
                Var acc{"", valid, nonNull};
                valid = andValid(acc, args[i]);
                nonNull = nonNull && args[i].nonNull;
            }
        }
        call += ")";
        // User code only sees valid rows.
        body_ += "const bool " + n + " = " + valid + ";\n";
        body_ += T + " " + v + " = " + T + "();\n";
        body_ += "if (" + n + ") { " + v + " = " + call + "; }\n";
        return Var{v, n, nonNull};
    }
    default: throw InternalException("fusion: unexpected function " + e.function->name);
    }
}

Var Region::generateNode(const Expr& e) {
    auto slot = bySlot_.find(&e);
    if (slot != bySlot_.end()) {
        const auto& s = slots_[slot->second];
        return Var{s.value, s.valid, s.nonNull};
    }
    switch (e.kind) {
    case ExprKind::FUNCTION: return generateFunction(e);
    case ExprKind::CAST: return generateCast(e);
    case ExprKind::COMPARISON: {
        const Var a = generateNode(*e.children[0]);
        const Var b = generateNode(*e.children[1]);
        const auto id = nextId();
        static const char* ops[] = {"==", "!=", "<", "<=", ">", ">="};
        body_ += "const bool v" + id + " = " + a.value + " " + ops[static_cast<int>(e.cmp)] + " " + b.value + ";\n";
        body_ += "const bool n" + id + " = " + andValid(a, b) + ";\n";
        return Var{"v" + id, "n" + id, a.nonNull && b.nonNull};
    }
    case ExprKind::AND:
    case ExprKind::OR: {
        const Var a = generateNode(*e.children[0]);
        const Var b = generateNode(*e.children[1]);
        const auto id = nextId();
        const bool isAnd = e.kind == ExprKind::AND;
        // The deciding value of either side settles the result, NULL or not.
        const std::string neg = isAnd ? "!" : "";
        body_ += "const bool d" + id + " = (" + a.valid + " & " + neg + a.value + ") | (" + b.valid + " & " +
                 neg + b.value + ");\n";
        body_ += "const bool v" + id + " = " + (isAnd ? "!d" : "d") + id + ";\n";
        body_ += "const bool n" + id + " = d" + id + " | " + andValid(a, b) + ";\n";
        return Var{"v" + id, "n" + id, a.nonNull && b.nonNull};
    }
    case ExprKind::XOR: {
        const Var a = generateNode(*e.children[0]);
        const Var b = generateNode(*e.children[1]);
        const auto id = nextId();
        body_ += "const bool v" + id + " = (" + a.valid + " & " + a.value + ") != (" + b.valid + " & " + b.value + ");\n";
        body_ += "const bool n" + id + " = " + andValid(a, b) + ";\n";
        return Var{"v" + id, "n" + id, a.nonNull && b.nonNull};
    }
    case ExprKind::NOT: {
        const Var a = generateNode(*e.children[0]);
        const auto id = nextId();
        body_ += "const bool v" + id + " = !" + a.value + ";\n";
        return Var{"v" + id, a.valid, a.nonNull};
    }
    case ExprKind::IS_NULL:
    case ExprKind::IS_NOT_NULL: {
        const Var a = generateNode(*e.children[0]);
        const auto id = nextId();
        body_ += "const bool v" + id + " = " + (e.kind == ExprKind::IS_NULL ? "!" : "") + a.valid + ";\n";
        return Var{"v" + id, "true", true};
    }
    case ExprKind::CASE: {
        std::vector<Var> args;
        for (const auto& c : e.children) {
            args.push_back(generateNode(*c));
        }
        const auto id = nextId();
        const std::string T = cName(physOf(e.type));
        const size_t branches = (e.children.size() - 1) / 2;
        std::string value = args.back().value;
        std::string valid = args.back().valid;
        bool nonNull = args.back().nonNull;
        for (size_t b = branches; b-- > 0;) {
            const std::string cond = "(" + args[2 * b].valid + " & " + args[2 * b].value + ")";
            value = "(" + cond + " ? " + args[2 * b + 1].value + " : " + value + ")";
            valid = "(" + cond + " ? " + args[2 * b + 1].valid + " : " + valid + ")";
            nonNull = nonNull && args[2 * b + 1].nonNull;
        }
        body_ += "const " + T + " v" + id + " = " + value + ";\n";
        body_ += "const bool n" + id + " = " + valid + ";\n";
        return Var{"v" + id, "n" + id, nonNull};
    }
    default: throw InternalException("fusion: unexpected node " + e.toString());
    }
}

std::string Region::generate(const Expr& root, cudf::size_type numRows, bool& nullable,
    std::vector<uint64_t>& words) {
    // Argument words: 0 row count, 1 output, 2 output mask, 3 null count, 4 error flag, then inputs.
    words.assign(5, 0);
    words[0] = static_cast<uint64_t>(numRows);
    std::string loads;
    std::string reads;
    const auto word = [&](uint64_t w) {
        words.push_back(w);
        return "p.w[" + std::to_string(words.size() - 1) + "]";
    };
    for (size_t k = 0; k < slots_.size(); k++) {
        auto& s = slots_[k];
        const auto id = std::to_string(k);
        const std::string T = cName(s.phys);
        if (s.op.isConstant()) {
            if (s.op.value().isNull()) {
                s.constantNull = true;
                s.value = s.validityOnly ? "false" : "(" + T + ")0";
                s.valid = "false";
                continue;
            }
            s.nonNull = true;
            s.valid = "true";
            if (s.validityOnly) {
                continue;
            }
            s.value = "sc" + id;
            const auto w = word(constantWord(s.op.value(), s.phys));
            if (s.phys == Phys::F32) {
                loads += "const f32 sc" + id + " = creekdb_f32(" + w + ");\n";
            } else if (s.phys == Phys::F64) {
                loads += "const f64 sc" + id + " = creekdb_f64(" + w + ");\n";
            } else if (s.phys == Phys::BOOL) {
                loads += "const bool sc" + id + " = " + w + " != 0;\n";
            } else {
                loads += "const " + T + " sc" + id + " = (" + T + ")" + w + ";\n";
            }
            continue;
        }
        const auto view = s.op.view();
        if (!s.validityOnly) {
            const std::string D = s.phys == Phys::BOOL ? "u8" : T;
            const auto data = reinterpret_cast<uint64_t>(view.head<char>()) +
                              static_cast<uint64_t>(view.offset()) * widthOf(s.phys);
            loads += "const " + D + "* sd" + id + " = (const " + D + "*)" + word(data) + ";\n";
            reads += "const " + T + " sv" + id + " = sd" + id + "[i]" +
                     (s.phys == Phys::BOOL ? " != 0" : "") + ";\n";
            s.value = "sv" + id;
        }
        if (view.nullable() && view.null_count() > 0) {
            loads += "const u32* sm" + id + " = (const u32*)" + word(reinterpret_cast<uint64_t>(view.null_mask())) + ";\n";
            loads += "const i64 so" + id + " = (i64)" + word(static_cast<uint64_t>(view.offset())) + ";\n";
            reads += "const bool st" + id + " = creekdb_bit(sm" + id + ", so" + id + " + i);\n";
            s.valid = "st" + id;
            s.nonNull = false;
        } else {
            s.valid = "true";
            s.nonNull = true;
        }
    }
    body_.clear();
    const Var r = generateNode(root);
    nullable = !r.nonNull;

    const Phys out = physOf(root.type);
    const std::string O = out == Phys::BOOL ? "u8" : cName(out);
    std::string src = PRELUDE;
    src += udfs_;
    src += "struct creekdb_params { u64 w[" + std::to_string(words.size()) + "]; };\n";
    src += "extern \"C\" __global__ void creekdb_fused(const creekdb_params p) {\n";
    src += "const i64 n = (i64)p.w[0];\n" + std::string("") + O + "* out = (" + O + "*)p.w[1];\n";
    src += "u32* outMask = (u32*)p.w[2];\nint* nullCount = (int*)p.w[3];\nu32* errFlag = (u32*)p.w[4];\n";
    src += loads;
    src += "bool err = false;\n";
    const std::string rowBody = reads + body_ + "out[i] = (" + O + ")" + r.value + ";\n";
    if (nullable) {
        src += "const int lane = threadIdx.x % 32;\n";
        src += "const i64 warps = (i64)gridDim.x * blockDim.x / 32;\n";
        src += "int nulls = 0;\n";
        src += "for (i64 w = ((i64)blockIdx.x * blockDim.x + threadIdx.x) / 32; w * 32 < n; w += warps) {\n";
        src += "const i64 i = w * 32 + lane;\nbool valid = false;\nif (i < n) {\n";
        src += rowBody;
        src += "valid = " + r.valid + ";\n}\n";
        src += "const u32 ballot = __ballot_sync(0xffffffffu, valid);\n";
        src += "if (lane == 0) {\noutMask[w] = ballot;\nconst i64 rows = n - w * 32 < 32 ? n - w * 32 : 32;\n";
        src += "nulls += (int)rows - __popc(ballot);\n}\n}\n";
        src += "if (lane == 0 && nulls) { atomicAdd(nullCount, nulls); }\n";
    } else {
        src += "for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {\n";
        src += rowBody;
        src += "}\n";
    }
    src += "if (err) { *errFlag = 1; }\n}\n";
    return src;
}

ExprPtr Region::rewritten(const Expr& e, std::vector<cudf::column_view>& columns) const {
    auto slot = bySlot_.find(&e);
    if (slot != bySlot_.end()) {
        const auto& s = slots_[slot->second];
        auto leaf = std::make_shared<Expr>();
        leaf->type = e.type;
        if (s.op.isConstant()) {
            leaf->kind = ExprKind::LITERAL;
            leaf->value = s.op.value();
        } else {
            leaf->kind = ExprKind::COLUMN;
            leaf->index = static_cast<uint32_t>(columns.size());
            columns.push_back(s.op.view());
        }
        return leaf;
    }
    auto copy = std::make_shared<Expr>(e);
    copy->children.clear();
    for (const auto& c : e.children) {
        copy->children.push_back(rewritten(*c, columns));
    }
    return copy;
}

// ---------------------------------------------------------------------------------------------
// Compilation and the cache

struct Kernel {
    std::once_flag once;
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    std::string error;
};

std::mutex cacheMutex;
std::mutex compileMutex; // NVRTC is not documented to be reentrant
std::unordered_map<std::string, std::shared_ptr<Kernel>> kernels_;
std::unordered_map<std::string, int64_t> heat;

std::mutex statsMutex;
Stats statistics;

struct Target {
    std::string flag;
    bool cubin = false; // machine code for this device, else PTX the driver compiles
};

// Machine code for the device when this NVRTC knows its architecture: a cubin from NVRTC 12.x loads
// on any 12.x driver, while its PTX needs a driver at least as new as NVRTC (Colab's driver can be
// older than the NVRTC in the wheel). A GPU newer than NVRTC gets PTX of the newest architecture
// NVRTC has, which the driver compiles.
Target target() {
    int device = 0;
    GG_CUDA_CHECK(cudaGetDevice(&device));
    int major = 0, minor = 0;
    GG_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    GG_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    const int sm = major * 10 + minor;
    int count = 0;
    std::vector<int> supported;
    if (nvrtcGetNumSupportedArchs(&count) == NVRTC_SUCCESS && count > 0) {
        supported.resize(static_cast<size_t>(count));
        if (nvrtcGetSupportedArchs(supported.data()) != NVRTC_SUCCESS) {
            supported.clear();
        }
    }
    int newest = 0;
    for (const int a : supported) {
        if (a == sm) {
            return {"--gpu-architecture=sm_" + std::to_string(sm), true};
        }
        if (a < sm) {
            newest = std::max(newest, a);
        }
    }
    return {"--gpu-architecture=compute_" + std::to_string(newest ? newest : sm), false};
}

// NVRTC -> cubin (or PTX) -> module. Fills kernel.error on failure.
void compile(Kernel& kernel, const std::string& source) {
    std::lock_guard compiling(compileMutex);
    const auto start = std::chrono::steady_clock::now();
    nvrtcProgram program = nullptr;
    const auto check = [&](nvrtcResult r, const char* what) {
        if (r != NVRTC_SUCCESS && kernel.error.empty()) {
            kernel.error = std::string(what) + ": " + nvrtcGetErrorString(r);
        }
        return r == NVRTC_SUCCESS;
    };
    std::string image;
    if (check(nvrtcCreateProgram(&program, source.c_str(), "creekdb_fused.cu", 0, nullptr, nullptr),
            "nvrtcCreateProgram")) {
        const auto chosen = target();
        // No fused multiply-add: a kernel of one operation per node cannot contract, and results
        // must stay bit-identical to it. (ROUND is not fused for this reason: its kernel, built by
        // nvcc, does contract x * scale + 0.5.)
        const char* options[] = {chosen.flag.c_str(), "--fmad=false", "--std=c++17"};
        const auto compiled = nvrtcCompileProgram(program, 3, options);
        if (compiled != NVRTC_SUCCESS) {
            size_t size = 0;
            nvrtcGetProgramLogSize(program, &size);
            std::string log(size, '\0');
            nvrtcGetProgramLog(program, log.data());
            kernel.error = log;
        } else {
            size_t size = 0;
            if (chosen.cubin) {
                if (check(nvrtcGetCUBINSize(program, &size), "nvrtcGetCUBINSize")) {
                    image.resize(size);
                    check(nvrtcGetCUBIN(program, image.data()), "nvrtcGetCUBIN");
                }
            } else if (check(nvrtcGetPTXSize(program, &size), "nvrtcGetPTXSize")) {
                image.resize(size);
                check(nvrtcGetPTX(program, image.data()), "nvrtcGetPTX");
            }
        }
        nvrtcDestroyProgram(&program);
    }
    if (kernel.error.empty()) {
        // Runtime-loaded modules are a driver API matter; the stream and context are cudart's.
        const auto& cu = gpu::driver();
        CUcontext context = nullptr;
        cu.ctxGetCurrent(&context);
        if (!context) {
            int device = 0;
            GG_CUDA_CHECK(cudaGetDevice(&device));
            cu.devicePrimaryCtxRetain(&context, device);
            cu.ctxSetCurrent(context);
        }
        auto loaded = cu.moduleLoadData(&kernel.module, image.data());
        if (loaded == CUDA_SUCCESS) {
            loaded = cu.moduleGetFunction(&kernel.function, kernel.module, "creekdb_fused");
        }
        if (loaded != CUDA_SUCCESS) {
            const char* text = nullptr;
            cu.getErrorString(loaded, &text);
            kernel.error = std::string("loading the module: ") + (text ? text : "unknown error");
            kernel.function = nullptr;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start)
                          .count();
    std::lock_guard lock(statsMutex);
    statistics.compilations++;
    statistics.compileMs += ms;
    if (!kernel.error.empty()) {
        statistics.compileFailures++;
        statistics.lastError = kernel.error;
    }
}

std::shared_ptr<Kernel> kernelFor(const std::string& source) {
    // A module belongs to one device's context and is built for its architecture: both are in the key.
    int device = 0;
    GG_CUDA_CHECK(cudaGetDevice(&device));
    int major = 0, minor = 0;
    GG_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    GG_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    const std::string key =
        "// device " + std::to_string(device) + " sm_" + std::to_string(major * 10 + minor) + "\n" + source;
    std::shared_ptr<Kernel> kernel;
    {
        std::lock_guard lock(cacheMutex);
        auto& slot = kernels_[key];
        if (!slot) {
            slot = std::make_shared<Kernel>();
        }
        kernel = slot;
    }
    std::call_once(kernel->once, [&] { compile(*kernel, source); });
    return kernel;
}

// Row-operators seen for this shape reached the threshold?
bool isHot(const std::string& shape, int64_t rows, int operators, int64_t threshold) {
    if (threshold <= 0) {
        return true;
    }
    std::lock_guard lock(cacheMutex);
    if (heat.size() > 100'000) {
        heat.clear();
    }
    auto& h = heat[shape];
    h += rows * operators;
    return h >= threshold;
}

// Launches the kernel; false if its error flag came up.
struct KernelResult {
    std::unique_ptr<cudf::column> column;
    bool error = false;
};

KernelResult run(Kernel& kernel, const Expr& root, cudf::size_type n, bool nullable,
    std::vector<uint64_t>& words, int operators) {
    auto result = cudf::make_fixed_width_column(toCudfType(root.type), n,
        nullable ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED, gpu::stream(),
        gpu::memoryResource());
    if (n == 0) {
        return {std::move(result), false};
    }
    const int zero = 0;
    const unsigned noError = 0;
    rmm::device_scalar<int> nulls(zero, gpu::stream(), gpu::memoryResource());
    rmm::device_scalar<unsigned> flag(noError, gpu::stream(), gpu::memoryResource());
    auto view = result->mutable_view();
    words[1] = reinterpret_cast<uint64_t>(view.head<char>());
    words[2] = nullable ? reinterpret_cast<uint64_t>(view.null_mask()) : 0;
    words[3] = reinterpret_cast<uint64_t>(nulls.data());
    words[4] = reinterpret_cast<uint64_t>(flag.data());
    void* args[] = {words.data()};
    const auto launched = gpu::driver().launchKernel(kernel.function, kernels::gridFor(n), 1, 1, kernels::BLOCK, 1, 1,
        0, gpu::stream().get(), args, nullptr);
    if (launched != CUDA_SUCCESS) {
        throw InternalException("launching a fused kernel failed with CUDA error " +
                                std::to_string(static_cast<int>(launched)));
    }
    const bool error = flag.value(gpu::stream()) != 0;
    if (nullable) {
        result->set_null_count(nulls.value(gpu::stream()));
    }
    {
        std::lock_guard lock(statsMutex);
        statistics.launches++;
        statistics.operators += static_cast<uint64_t>(operators);
    }
    return {std::move(result), error};
}

// Blocks fusion for the evaluator calls inside its scope.
class Unfused {
public:
    explicit Unfused(EvalContext& ctx) : ctx_(ctx) { ctx_.jitBlocked++; }
    ~Unfused() { ctx_.jitBlocked--; }

private:
    EvalContext& ctx_;
};

// A leaf column has the width its logical type promises.
bool layoutMatches(const Slot& s) {
    if (s.op.isConstant() || s.validityOnly) {
        return true;
    }
    const auto type = s.op.view().type();
    return cudf::is_fixed_width(type) && cudf::size_of(type) == static_cast<size_t>(widthOf(s.phys));
}

Operand nodeByNode(const Expr& e, Region& region, cudf::size_type n, EvalContext& ctx) {
    std::vector<cudf::column_view> columns;
    auto plain = region.rewritten(e, columns);
    EvalInput in;
    in.columns = std::move(columns);
    in.numRows = n;
    Unfused unfused(ctx);
    return evalNode(*plain, in, ctx);
}

} // namespace

Stats stats() {
    std::lock_guard lock(statsMutex);
    return statistics;
}

void resetStats() {
    std::lock_guard lock(statsMutex);
    statistics = Stats{};
}

std::optional<Operand> tryEvaluate(const Expr& e, const EvalInput& input, EvalContext& ctx) {
    if (input.numRows == 0 || !isOperator(e, ctx)) {
        return std::nullopt;
    }
    Region region(ctx);
    region.collect(e);
    if (region.operators() < 2 || region.operators() > MAX_OPERATORS ||
        region.slots().size() > MAX_INPUTS || !region.readsRows() ||
        !isHot(region.shape(), input.numRows, region.operators() - 1, ctx.jitThreshold)) {
        return std::nullopt;
    }
    try {
        for (auto& s : region.slots()) {
            s.op = evalNode(*s.expr, input, ctx);
        }
    } catch (const Exception&) {
        // Which error comes first is the node-by-node order's to decide.
        Unfused unfused(ctx);
        return evalNode(e, input, ctx);
    }
    const auto& slots = region.slots();
    if (std::all_of(slots.begin(), slots.end(), [](const Slot& s) { return s.op.isConstant(); }) ||
        !std::all_of(slots.begin(), slots.end(), layoutMatches)) {
        return nodeByNode(e, region, input.numRows, ctx);
    }
    bool nullable = false;
    std::vector<uint64_t> words;
    const auto source = region.generate(e, input.numRows, nullable, words);
    auto kernel = kernelFor(source);
    if (!kernel->function) {
        return nodeByNode(e, region, input.numRows, ctx);
    }
    auto result = run(*kernel, e, input.numRows, nullable, words, region.operators());
    if (result.error) {
        {
            std::lock_guard lock(statsMutex);
            statistics.errorReruns++;
        }
        return nodeByNode(e, region, input.numRows, ctx);
    }
    return Operand::owned(std::move(result.column), e.type);
}

std::unique_ptr<cudf::column> evaluateCudaCall(std::vector<Operand>& args, const ExecContext& ec) {
    Region region(ec.eval);
    region.collectCall(ec.call, args);
    bool nullable = false;
    std::vector<uint64_t> words;
    const auto source = region.generate(ec.call, ec.numRows, nullable, words);
    auto kernel = kernelFor(source);
    if (!kernel->function) {
        throw RuntimeException("CUDA function " + ec.call.function->name +
                               " failed to compile: " + kernel->error);
    }
    auto result = run(*kernel, ec.call, ec.numRows, nullable, words, 1);
    for (size_t i = 0; i < args.size(); i++) {
        args[i] = std::move(region.slots()[i].op);
    }
    return std::move(result.column);
}

const char* cudaTypeName(const LogicalType& type) {
    const auto p = physOf(type);
    return p == Phys::NONE ? nullptr : cName(p);
}

void checkCudaFunction(const CudaFunctionBody& body, const std::vector<LogicalType>& params,
    const LogicalType& result) {
    // A kernel that only references the function: the same program a call compiles to, without
    // needing any data.
    std::string source = PRELUDE;
    source += "namespace creekdb_udf {\n" + body.source + "\n}\n";
    source += "extern \"C\" __global__ void creekdb_fused(";
    std::string call = "creekdb_udf::" + body.entry + "(";
    for (size_t i = 0; i < params.size(); i++) {
        source += (i ? ", " : "") + std::string(cudaTypeName(params[i])) + " a" + std::to_string(i);
        call += (i ? ", a" : "a") + std::to_string(i);
    }
    const std::string out = cudaTypeName(result);
    source += (params.empty() ? "" : ", ") + out + "* out) { *out = " + call + "); }\n";
    auto kernel = kernelFor(source);
    if (!kernel->function) {
        throw BinderException("CUDA function does not compile:\n" + kernel->error);
    }
}

} // namespace creekdb::fusion
