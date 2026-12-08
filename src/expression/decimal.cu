// DT-04: DECIMAL(p, s) arithmetic and casts, exact in 128-bit integers on the GPU. Rounding when
// digits are dropped is half away from zero (as the reference does).

#include "expression/decimal.h"

#include <cmath>
#include <limits>
#include <type_traits>

#include <cudf/column/column_factories.hpp>

#include "common/cudf_types.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/type_dispatch.h"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

using i128 = __int128;

__host__ __device__ inline i128 pow10i(int n) {
    i128 r = 1;
    for (int i = 0; i < n; i++) {
        r *= 10;
    }
    return r;
}

// Any DECIMAL32 / 64 / 128 column (or constant) read as unscaled 128-bit integers.
struct DecIn {
    const void* data = nullptr;
    const cudf::bitmask_type* mask = nullptr;
    cudf::size_type offset = 0;
    int width = 16;
    bool constant = false;
    bool constantValid = false;
    i128 value = 0;

    __device__ bool valid(cudf::size_type i) const {
        if (constant) {
            return constantValid;
        }
        return mask == nullptr || cudf::bit_is_set(mask, offset + i);
    }
    __device__ i128 operator[](cudf::size_type i) const {
        if (constant) {
            return value;
        }
        switch (width) {
        case 4: return static_cast<const int32_t*>(data)[i];
        case 8: return static_cast<const int64_t*>(data)[i];
        default: return static_cast<const i128*>(data)[i];
        }
    }
};

DecIn decIn(cudf::column_view v) {
    DecIn in;
    in.width = static_cast<int>(cudf::size_of(v.type()));
    in.data = v.head<uint8_t>() + static_cast<size_t>(v.offset()) * in.width;
    in.mask = v.nullable() && v.null_count() > 0 ? v.null_mask() : nullptr;
    in.offset = v.offset();
    return in;
}

DecIn decIn(const Operand& op) {
    if (!op.isConstant()) {
        return decIn(op.view());
    }
    DecIn in;
    in.constant = true;
    in.constantValid = !op.value().isNull();
    if (in.constantValid) {
        in.value = op.type().precision() <= 18 ? static_cast<i128>(op.value().get<int64_t>())
                                               : op.value().get<i128>();
    }
    return in;
}

// Writes unscaled values of a DECIMAL column of `type`.
template<typename F>
std::unique_ptr<cudf::column> decimalMap(const LogicalType& type, cudf::size_type n, F f) {
    const auto cudfType = toCudfType(type);
    switch (cudfType.id()) {
    case cudf::type_id::DECIMAL32:
        return kernels::map<int32_t>(cudfType, n, [=] __device__(cudf::size_type i, int32_t& out) {
            i128 v;
            const bool ok = f(i, v);
            out = static_cast<int32_t>(v);
            return ok;
        });
    case cudf::type_id::DECIMAL64:
        return kernels::map<int64_t>(cudfType, n, [=] __device__(cudf::size_type i, int64_t& out) {
            i128 v;
            const bool ok = f(i, v);
            out = static_cast<int64_t>(v);
            return ok;
        });
    default:
        return kernels::map<i128>(cudfType, n, [=] __device__(cudf::size_type i, i128& out) {
            return f(i, out);
        });
    }
}

// v * 10^(to - from), rounding half away from zero when digits are dropped. False on overflow.
__device__ inline bool rescale(i128 v, int from, int to, i128& out) {
    if (to >= from) {
        const i128 m = pow10i(to - from);
        const i128 limit = std::numeric_limits<i128>::max() / m;
        if (v > limit || v < -limit) {
            return false;
        }
        out = v * m;
        return true;
    }
    const i128 d = pow10i(from - to);
    i128 q = v / d;
    const i128 r = v % d;
    if (r * 2 >= d) {
        q++;
    } else if (-r * 2 >= d) {
        q--;
    }
    out = q;
    return true;
}

__device__ inline bool fits(i128 v, int precision) {
    const i128 limit = pow10i(precision);
    return v < limit && v > -limit;
}

enum DecOp : int { D_ADD, D_SUB, D_MUL, D_MOD };

constexpr int ERR_OVERFLOW = 1;
constexpr int ERR_ZERO = 2;

template<int OP>
std::unique_ptr<cudf::column> decimalArithmetic(std::vector<Operand>& args, const ExecContext& ec) {
    const auto& type = ec.resultType();
    const int sa = ec.argType(0).scale();
    const int sb = ec.argType(1).scale();
    const int s = type.scale();
    const int p = type.precision();
    auto a = decIn(args[0]);
    auto b = decIn(args[1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = decimalMap(type, ec.numRows, [=] __device__(cudf::size_type i, i128& out) {
        if (!a.valid(i) || !b.valid(i)) {
            return false;
        }
        i128 x = a[i], y = b[i];
        if (OP == D_MUL) {
            // scale sa + sb; reduce to s if the type capped it.
            const i128 ax = x < 0 ? -x : x;
            const i128 ay = y < 0 ? -y : y;
            if (ax != 0 && ay > std::numeric_limits<i128>::max() / ax) {
                err.raise(i, ERR_OVERFLOW);
                return false;
            }
            if (!rescale(x * y, sa + sb, s, out) || !fits(out, p)) {
                err.raise(i, ERR_OVERFLOW);
                return false;
            }
            return true;
        }
        if (!rescale(x, sa, s, x) || !rescale(y, sb, s, y)) {
            err.raise(i, ERR_OVERFLOW);
            return false;
        }
        if (OP == D_ADD) {
            out = x + y;
        } else if (OP == D_SUB) {
            out = x - y;
        } else {
            if (y == 0) {
                err.raise(i, ERR_ZERO);
                return false;
            }
            out = x % y;
        }
        if (!fits(out, p)) {
            err.raise(i, ERR_OVERFLOW);
            return false;
        }
        return true;
    });
    if (auto e = flag.check()) {
        if (e->code == ERR_ZERO) {
            throw RuntimeException("Modulo by zero.");
        }
        static const char* symbols[] = {"+", "-", "*", "%"};
        throw OverflowException("Value " + operandText(args[0], e->row) + " " + symbols[OP] + " " +
                                operandText(args[1], e->row) + " is not within " +
                                type.toString() + " range.");
    }
    return result;
}

enum DecUnary : int { U_NEGATE, U_ABS, U_FLOOR, U_CEIL };

template<int OP>
std::unique_ptr<cudf::column> decimalUnary(std::vector<Operand>& args, const ExecContext& ec) {
    const auto& type = ec.resultType();
    const int s = type.scale();
    auto a = decIn(args[0]);
    return decimalMap(type, ec.numRows, [=] __device__(cudf::size_type i, i128& out) {
        if (!a.valid(i)) {
            return false;
        }
        const i128 x = a[i];
        if (OP == U_NEGATE) {
            out = -x;
        } else if (OP == U_ABS) {
            out = x < 0 ? -x : x;
        } else {
            // Result keeps the scale: floor / ceil to a whole number.
            const i128 d = pow10i(s);
            i128 q = x / d;
            const i128 r = x % d;
            if (OP == U_FLOOR && r < 0) {
                q--;
            }
            if (OP == U_CEIL && r > 0) {
                q++;
            }
            out = q * d;
        }
        return true;
    });
}

std::unique_ptr<cudf::column> decimalSign(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = decIn(args[0]);
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!a.valid(i)) {
                return false;
            }
            const i128 x = a[i];
            out = x > 0 ? 1 : (x < 0 ? -1 : 0);
            return true;
        });
}

int integerDigits(TypeID id) {
    switch (id) {
    case TypeID::INT8:
    case TypeID::UINT8: return 3;
    case TypeID::INT16:
    case TypeID::UINT16: return 5;
    case TypeID::INT32:
    case TypeID::UINT32: return 10;
    case TypeID::INT64: return 19;
    default: return 20;
    }
}

// Integers become DECIMAL(digits, 0) when combined with a decimal.
LogicalType asDecimal(const LogicalType& t) {
    if (t.id() == TypeID::DECIMAL) {
        return t;
    }
    if (t.isInteger()) {
        return LogicalType::decimal(static_cast<uint8_t>(integerDigits(t.id())), 0);
    }
    return LogicalType::decimal(18, 3);
}

// Result types as the reference computes them (observed), except *: an integer operand takes the
// other operand's DECIMAL type; + and -: DECIMAL(max(p) + 1, s1 + s2), or DECIMAL(38, max(s)) when
// that would exceed 38 digits; %: DECIMAL(max(p), max(s)).
// *: DECIMAL(min(p1 + p2 + 1, 38), s1 + s2). The reference rejects a product above 38 digits while
// binding; here a row overflows only if its value does not fit (SPEC_DECISIONS E9, as DuckDB does).
// Only a scale above 38 cannot be represented at all and is an error while binding.
BindResult bindDecimalArithmetic(const std::vector<ExprPtr>& args, int op) {
    const auto& t0 = args[0]->type;
    const auto& t1 = args[1]->type;
    LogicalType a = t0.id() == TypeID::DECIMAL ? t0 : (t1.id() == TypeID::DECIMAL ? t1 : asDecimal(t0));
    LogicalType b = t1.id() == TypeID::DECIMAL ? t1 : a;
    if (t0.id() != TypeID::DECIMAL) {
        a = b;
    }
    int p, s;
    if (op == D_MUL) {
        p = std::min(a.precision() + b.precision() + 1, 38);
        s = a.scale() + b.scale();
        if (s > 38) {
            throw OverflowException("Decimal multiplication needs scale " + std::to_string(s) +
                                    ", above the maximum of 38. Cast an operand to a lower scale or to DOUBLE.");
        }
    } else if (op == D_MOD) {
        p = std::max(a.precision(), b.precision());
        s = std::max(a.scale(), b.scale());
    } else {
        p = std::max(a.precision(), b.precision()) + 1;
        s = a.scale() + b.scale();
        if (p > 38) {
            p = 38;
            s = std::max(a.scale(), b.scale());
        }
    }
    s = std::min(s, p);
    return BindResult{{a, b}, LogicalType::decimal(static_cast<uint8_t>(p), static_cast<uint8_t>(s)),
        nullptr};
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Casts

namespace {

template<typename T>
std::unique_ptr<cudf::column> decimalToNumber(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    auto in = decIn(v);
    const int s = from.scale();
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<T>(toCudfType(to), v.size(), [=] __device__(cudf::size_type i, T& out) {
        const int scale = s;
        const auto error = err;
        if (!in.valid(i)) {
            return false;
        }
        const i128 x = in[i];
        if constexpr (std::is_floating_point_v<T>) {
            out = static_cast<T>(static_cast<double>(x) / static_cast<double>(pow10i(scale)));
        } else {
            i128 r;
            rescale(x, scale, 0, r);
            if (r < static_cast<i128>(std::numeric_limits<T>::min()) ||
                r > static_cast<i128>(std::numeric_limits<T>::max())) {
                error.raise(i);
                return false;
            }
            out = static_cast<T>(r);
        }
        return true;
    });
    if (auto e = flag.check()) {
        throw OverflowException("Value " + toValue(v, from, static_cast<cudf::size_type>(e->row)).toString() +
                                " is not within " + to.toString() + " range");
    }
    return result;
}

template<typename T>
std::unique_ptr<cudf::column> numberToDecimal(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    auto in = kernels::inColumn<T>(v);
    const int s = to.scale();
    const int p = to.precision();
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = decimalMap(to, v.size(), [=] __device__(cudf::size_type i, i128& out) {
        const int scale = s;
        if (!in.valid(i)) {
            return false;
        }
        const T x = in[i];
        bool ok;
        if constexpr (std::is_floating_point_v<T>) {
            const double scaled = static_cast<double>(x) * static_cast<double>(pow10i(scale));
            const double r = scaled >= 0 ? floor(scaled + 0.5) : ceil(scaled - 0.5);
            ok = isfinite(r) && fabs(r) < 1.7e38;
            out = ok ? static_cast<i128>(r) : 0;
        } else {
            ok = rescale(static_cast<i128>(x), 0, scale, out);
        }
        if (!ok || !fits(out, p)) {
            err.raise(i);
            return false;
        }
        return true;
    });
    if (auto e = flag.check()) {
        throw OverflowException("Value " + toValue(v, from, static_cast<cudf::size_type>(e->row)).toString() +
                                " is not within " + to.toString() + " range");
    }
    return result;
}

std::unique_ptr<cudf::column> decimalToDecimal(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    auto in = decIn(v);
    const int sf = from.scale();
    const int st = to.scale();
    const int p = to.precision();
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = decimalMap(to, v.size(), [=] __device__(cudf::size_type i, i128& out) {
        if (!in.valid(i)) {
            return false;
        }
        if (!rescale(in[i], sf, st, out) || !fits(out, p)) {
            err.raise(i);
            return false;
        }
        return true;
    });
    if (auto e = flag.check()) {
        throw OverflowException("Value " + toValue(v, from, static_cast<cudf::size_type>(e->row)).toString() +
                                " is not within " + to.toString() + " range");
    }
    return result;
}

} // namespace

std::unique_ptr<cudf::column> castDecimal(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    if (from.id() == TypeID::DECIMAL && to.id() == TypeID::DECIMAL) {
        return decimalToDecimal(v, from, to);
    }
    if (from.id() == TypeID::DECIMAL) {
        return dispatchNumeric(to.id(), [&]<typename T>() -> std::unique_ptr<cudf::column> {
            if constexpr (std::is_void_v<T> || std::is_same_v<T, bool>) {
                throw ConversionException("Unsupported casting function from " + from.toString() +
                                          " to " + to.toString() + ".");
            } else {
                return decimalToNumber<T>(v, from, to);
            }
        });
    }
    return dispatchNumeric(from.id(), [&]<typename T>() -> std::unique_ptr<cudf::column> {
        if constexpr (std::is_void_v<T> || std::is_same_v<T, bool>) {
            throw ConversionException("Unsupported casting function from " + from.toString() +
                                      " to " + to.toString() + ".");
        } else {
            return numberToDecimal<T>(v, from, to);
        }
    });
}

void registerDecimalFunctions(FunctionRegistry& r) {
    auto arith = [&](const char* name, int op, ScalarExecFn exec) {
        ScalarFunction fn;
        fn.name = name;
        fn.params = {TypeID::DECIMAL, TypeID::DECIMAL};
        fn.flags = FN_MAY_THROW;
        fn.bind = [op](const std::vector<ExprPtr>& args) { return bindDecimalArithmetic(args, op); };
        fn.exec = std::move(exec);
        r.addScalar(std::move(fn));
    };
    arith("+", D_ADD, decimalArithmetic<D_ADD>);
    arith("-", D_SUB, decimalArithmetic<D_SUB>);
    arith("*", D_MUL, decimalArithmetic<D_MUL>);
    arith("%", D_MOD, decimalArithmetic<D_MOD>);
    // Division gives DOUBLE (as the reference): DECIMAL converts to DOUBLE implicitly.
    auto unary = [&](const char* name, ScalarExecFn exec) {
        ScalarFunction fn;
        fn.name = name;
        fn.params = {TypeID::DECIMAL};
        fn.bind = [](const std::vector<ExprPtr>& args) {
            return BindResult{{args[0]->type}, args[0]->type, nullptr};
        };
        fn.exec = std::move(exec);
        r.addScalar(std::move(fn));
    };
    unary("NEGATE", decimalUnary<U_NEGATE>);
    unary("ABS", decimalUnary<U_ABS>);
    unary("FLOOR", decimalUnary<U_FLOOR>);
    unary("CEIL", decimalUnary<U_CEIL>);
    r.addScalar(makeFunction("SIGN", {TypeID::DECIMAL}, TypeID::INT64, decimalSign));
}

} // namespace creekdb
