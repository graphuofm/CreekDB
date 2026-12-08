// FN-ARI, EXP-03, EXP-13: arithmetic, math and bitwise functions, RANDOM / SETSEED.

#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

#include <cudf/column/column_factories.hpp>

#include "expression/decimal.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/type_dispatch.h"
#include "expression/evaluator.h"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"
#include "common/cudf_types.h"
#include "temporal/counter_rng.h"

namespace creekdb {

namespace {

enum ArithOp : int { ADD, SUB, MUL, DIV, MOD };
constexpr int ERR_OVERFLOW = 1;
constexpr int ERR_DIV_ZERO = 2;
constexpr int ERR_MOD_ZERO = 3;

const char* arithSymbol(int op) {
    static const char* s[] = {"+", "-", "*", "/", "%"};
    return s[op];
}

template<typename T, int OP>
__device__ int arith(T a, T b, T& out) {
    if constexpr (std::is_floating_point_v<T>) {
        switch (OP) {
        case ADD: out = a + b; break;
        case SUB: out = a - b; break;
        case MUL: out = a * b; break;
        case DIV: out = a / b; break;
        default: out = static_cast<T>(fmod(static_cast<double>(a), static_cast<double>(b))); break;
        }
        return 0;
    } else {
        using Wide = std::conditional_t<std::is_signed_v<T>, __int128, unsigned __int128>;
        Wide r = 0;
        switch (OP) {
        case ADD: r = static_cast<Wide>(a) + static_cast<Wide>(b); break;
        case SUB:
            if constexpr (std::is_unsigned_v<T>) {
                if (a < b) {
                    return ERR_OVERFLOW;
                }
            }
            r = static_cast<Wide>(a) - static_cast<Wide>(b);
            break;
        case MUL: r = static_cast<Wide>(a) * static_cast<Wide>(b); break;
        case DIV:
            if (b == 0) {
                return ERR_DIV_ZERO;
            }
            r = static_cast<Wide>(a) / static_cast<Wide>(b);
            break;
        default:
            if (b == 0) {
                return ERR_MOD_ZERO;
            }
            if constexpr (std::is_signed_v<T>) {
                if (a == std::numeric_limits<T>::min() && b == -1) {
                    return ERR_OVERFLOW;
                }
            }
            r = static_cast<Wide>(a) % static_cast<Wide>(b);
            break;
        }
        if (r < static_cast<Wide>(std::numeric_limits<T>::min()) ||
            r > static_cast<Wide>(std::numeric_limits<T>::max())) {
            return ERR_OVERFLOW;
        }
        out = static_cast<T>(r);
        return 0;
    }
}

// INT128 with overflow checks done in the 128-bit range itself.
template<int OP>
__device__ int arith128(__int128 a, __int128 b, __int128& out) {
    using u128 = unsigned __int128;
    const __int128 min = static_cast<__int128>(static_cast<u128>(1) << 127);
    switch (OP) {
    case ADD: {
        const __int128 r = static_cast<__int128>(static_cast<u128>(a) + static_cast<u128>(b));
        if (((a ^ r) & (b ^ r)) < 0) {
            return ERR_OVERFLOW;
        }
        out = r;
        return 0;
    }
    case SUB: {
        const __int128 r = static_cast<__int128>(static_cast<u128>(a) - static_cast<u128>(b));
        if (((a ^ b) & (a ^ r)) < 0) {
            return ERR_OVERFLOW;
        }
        out = r;
        return 0;
    }
    case MUL: {
        if (a == 0 || b == 0) {
            out = 0;
            return 0;
        }
        if ((a == -1 && b == min) || (b == -1 && a == min)) {
            return ERR_OVERFLOW;
        }
        const __int128 r = static_cast<__int128>(static_cast<u128>(a) * static_cast<u128>(b));
        if (r / b != a) {
            return ERR_OVERFLOW;
        }
        out = r;
        return 0;
    }
    case DIV:
        if (b == 0) {
            return ERR_DIV_ZERO;
        }
        if (a == min && b == -1) {
            return ERR_OVERFLOW;
        }
        out = a / b;
        return 0;
    default:
        if (b == 0) {
            return ERR_MOD_ZERO;
        }
        if (a == min && b == -1) {
            return ERR_OVERFLOW;
        }
        out = a % b;
        return 0;
    }
}

template<int OP>
std::unique_ptr<cudf::column> arithmetic128(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::in<__int128>(args[0]);
    auto b = kernels::in<__int128>(args[1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<__int128>(toCudfType(ec.resultType()), ec.numRows,
        [=] __device__(cudf::size_type i, __int128& out) {
            if (!a.valid(i) || !b.valid(i)) {
                return false;
            }
            int code = arith128<OP>(a[i], b[i], out);
            if (code) {
                err.raise(i, code);
                return false;
            }
            return true;
        });
    if (auto e = flag.check()) {
        if (e->code == ERR_DIV_ZERO) {
            throw RuntimeException("Divide by zero.");
        }
        if (e->code == ERR_MOD_ZERO) {
            throw RuntimeException("Modulo by zero.");
        }
        throw OverflowException("Value " + operandText(args[0], e->row) + " " + arithSymbol(OP) + " " +
                                operandText(args[1], e->row) + " is not within INT128 range.");
    }
    return result;
}

std::unique_ptr<cudf::column> unary128(std::vector<Operand>& args, const ExecContext& ec, int kind) {
    auto a = kernels::in<__int128>(args[0]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    const bool sign = kind == 2;
    auto body = [=] __device__(cudf::size_type i, __int128& out) {
        if (!a.valid(i)) {
            return false;
        }
        const __int128 x = a[i];
        const __int128 min = static_cast<__int128>(static_cast<unsigned __int128>(1) << 127);
        if (kind == 0 || kind == 1) { // NEGATE, ABS
            if (x == min && (kind == 0 || x < 0)) {
                err.raise(i);
                return false;
            }
            out = kind == 0 ? -x : (x < 0 ? -x : x);
        } else if (kind == 2) {
            out = x > 0 ? 1 : (x < 0 ? -1 : 0);
        } else {
            out = x; // CEIL / FLOOR
        }
        return true;
    };
    std::unique_ptr<cudf::column> result;
    if (sign) {
        result = kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
            [=] __device__(cudf::size_type i, int64_t& out) {
                __int128 v;
                const bool ok = body(i, v);
                out = static_cast<int64_t>(v);
                return ok;
            });
    } else {
        result = kernels::map<__int128>(toCudfType(ec.resultType()), ec.numRows, body);
    }
    if (auto e = flag.check()) {
        throw OverflowException("Value " + operandText(args[0], e->row) +
                                (kind == 0 ? " cannot be negated" : " has no absolute value") +
                                " within INT128 range.");
    }
    return result;
}

template<typename T, int OP>
std::unique_ptr<cudf::column> arithmetic(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::in<T>(args[0]);
    auto b = kernels::in<T>(args[1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<T>(toCudfType(ec.resultType()), ec.numRows,
        [=] __device__(cudf::size_type i, T& out) {
            if (!a.valid(i) || !b.valid(i)) {
                return false;
            }
            int code = arith<T, OP>(a[i], b[i], out);
            if (code) {
                err.raise(i, code);
                return false;
            }
            return true;
        });
    if constexpr (!std::is_floating_point_v<T>) {
        if (auto e = flag.check()) {
            if (e->code == ERR_DIV_ZERO) {
                throw RuntimeException("Divide by zero.");
            }
            if (e->code == ERR_MOD_ZERO) {
                throw RuntimeException("Modulo by zero.");
            }
            throw OverflowException("Value " + operandText(args[0], e->row) + " " +
                                    arithSymbol(OP) + " " + operandText(args[1], e->row) +
                                    " is not within " + ec.resultType().toString() + " range.");
        }
    }
    return result;
}

// Unary map over a numeric column: f(x, out) -> error code.
template<typename In, typename Out, typename F>
std::unique_ptr<cudf::column> unary(const Operand& arg, const ExecContext& ec, F f,
    kernels::ErrorFlag* flag = nullptr) {
    auto a = kernels::in<In>(arg);
    kernels::ErrorRef err = flag ? flag->ref() : kernels::ErrorRef{nullptr};
    return kernels::map<Out>(toCudfType(ec.resultType()), ec.numRows,
        [=] __device__(cudf::size_type i, Out& out) {
            if (!a.valid(i)) {
                return false;
            }
            int code = f(a[i], out);
            if (code) {
                err.raise(i, code);
                return false;
            }
            return true;
        });
}

// NEGATE of an unsigned type wraps around (as the reference: -CAST(24 AS UINT8) = 232).
template<typename T>
std::unique_ptr<cudf::column> negateUnsigned(std::vector<Operand>& args, const ExecContext& ec) {
    return unary<T, T>(args[0], ec, [] __device__(T x, T& out) {
        out = static_cast<T>(0 - x);
        return 0;
    });
}

template<typename T>
std::unique_ptr<cudf::column> negate(std::vector<Operand>& args, const ExecContext& ec) {
    kernels::ErrorFlag flag;
    auto result = unary<T, T>(args[0], ec,
        [] __device__(T x, T& out) {
            if constexpr (std::is_integral_v<T>) {
                if (x == std::numeric_limits<T>::min()) {
                    return ERR_OVERFLOW;
                }
            }
            out = -x;
            return 0;
        },
        &flag);
    if (auto e = flag.check()) {
        throw OverflowException("Value " + operandText(args[0], e->row) +
                                " cannot be negated within " + ec.resultType().toString() +
                                " range.");
    }
    return result;
}

template<typename T>
std::unique_ptr<cudf::column> absValue(std::vector<Operand>& args, const ExecContext& ec) {
    kernels::ErrorFlag flag;
    auto result = unary<T, T>(args[0], ec,
        [] __device__(T x, T& out) {
            if constexpr (std::is_floating_point_v<T>) {
                out = x < 0 ? -x : (x == 0 ? T(0) : x);
            } else if constexpr (std::is_signed_v<T>) {
                if (x == std::numeric_limits<T>::min()) {
                    return ERR_OVERFLOW;
                }
                out = x < 0 ? T(-x) : x;
            } else {
                out = x;
            }
            return 0;
        },
        &flag);
    if (auto e = flag.check()) {
        throw OverflowException("Cannot take the absolute value of " +
                                operandText(args[0], e->row) + " within " +
                                ec.resultType().toString() + " range.");
    }
    return result;
}

template<typename T, bool CEIL>
std::unique_ptr<cudf::column> ceilFloor(std::vector<Operand>& args, const ExecContext& ec) {
    return unary<T, T>(args[0], ec, [] __device__(T x, T& out) {
        if constexpr (std::is_floating_point_v<T>) {
            out = CEIL ? ceil(x) : floor(x);
        } else {
            out = x;
        }
        return 0;
    });
}

template<typename T>
std::unique_ptr<cudf::column> sign(std::vector<Operand>& args, const ExecContext& ec) {
    return unary<T, int64_t>(args[0], ec, [] __device__(T x, int64_t& out) {
        if constexpr (std::is_floating_point_v<T>) {
            out = x > 0 ? 1 : (x < 0 || signbit(x) ? -1 : 0);
        } else if constexpr (std::is_signed_v<T>) {
            out = x > 0 ? 1 : (x < 0 ? -1 : 0);
        } else {
            out = x > 0 ? 1 : 0;
        }
        return 0;
    });
}

enum MathFn : int {
    M_ACOS, M_ASIN, M_ATAN, M_COS, M_SIN, M_TAN, M_COT, M_CBRT, M_DEGREES, M_RADIANS, M_GAMMA,
    M_LGAMMA, M_LN, M_LOG10, M_LOG2, M_SQRT, M_EVEN
};

template<int FN>
__device__ double math(double x) {
    switch (FN) {
    case M_ACOS: return acos(x);
    case M_ASIN: return asin(x);
    case M_ATAN: return atan(x);
    case M_COS: return cos(x);
    case M_SIN: return sin(x);
    case M_TAN: return tan(x);
    case M_COT: return 1.0 / tan(x);
    case M_CBRT: return cbrt(x);
    case M_DEGREES: return x * (180.0 / 3.14159265358979323846);
    case M_RADIANS: return x * (3.14159265358979323846 / 180.0);
    case M_GAMMA: return tgamma(x);
    case M_LGAMMA: return lgamma(x);
    case M_LN: return log(x);
    case M_LOG10: {
        // Exact for powers of ten.
        const double r = log10(x);
        const double k = rint(r);
        return k >= -22 && k <= 22 && x == exp10(k) ? k : r;
    }
    case M_LOG2: {
        // Exact for powers of two (the device log2 may be one ulp off).
        int e;
        const double m = frexp(x, &e);
        return m == 0.5 ? static_cast<double>(e - 1) : log2(x);
    }
    case M_SQRT: return sqrt(x);
    default: {
        // EVEN: away from zero to the next even integer.
        double v = x >= 0 ? ceil(x) : floor(x);
        if (fmod(v, 2.0) != 0) {
            v += x >= 0 ? 1 : -1;
        }
        return v;
    }
    }
}

template<int FN>
std::unique_ptr<cudf::column> mathFn(std::vector<Operand>& args, const ExecContext& ec) {
    return unary<double, double>(args[0], ec, [] __device__(double x, double& out) {
        out = math<FN>(x);
        return 0;
    });
}

enum Binary2 : int { B_ATAN2, B_POW, B_ROUND, B_AND, B_OR, B_XOR, B_SHL, B_SHR };

template<typename A, typename B, typename Out, int FN>
std::unique_ptr<cudf::column> binary2(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::in<A>(args[0]);
    auto b = kernels::in<B>(args[1]);
    return kernels::map<Out>(toCudfType(ec.resultType()), ec.numRows,
        [=] __device__(cudf::size_type i, Out& out) {
            if (!a.valid(i) || !b.valid(i)) {
                return false;
            }
            const A x = a[i];
            const B y = b[i];
            if constexpr (FN == B_ATAN2) {
                out = atan2(x, y);
            } else if constexpr (FN == B_POW) {
                out = pow(x, y);
            } else if constexpr (FN == B_ROUND) {
                // Half away from zero at `y` decimal digits (negative: left of the point).
                const double scale = pow(10.0, static_cast<double>(y));
                const double v = x * scale;
                const double r = v >= 0 ? floor(v + 0.5) : ceil(v - 0.5);
                out = r / scale;
                if (!isfinite(out)) {
                    out = x;
                }
            } else if constexpr (FN == B_AND) {
                out = x & y;
            } else if constexpr (FN == B_OR) {
                out = x | y;
            } else if constexpr (FN == B_XOR) {
                out = x ^ y;
            } else if constexpr (FN == B_SHL) {
                out = static_cast<Out>(static_cast<uint64_t>(x) << (y & 63));
            } else {
                out = x >> (y & 63);
            }
            return true;
        });
}

std::unique_ptr<cudf::column> factorial(std::vector<Operand>& args, const ExecContext& ec) {
    return unary<int64_t, int64_t>(args[0], ec, [] __device__(int64_t n, int64_t& out) {
        // Wraps around like the reference; n! = 0 mod 2^64 from n = 66 on.
        uint64_t r = 1;
        const int64_t limit = n < 66 ? n : 66;
        for (int64_t k = 2; k <= limit; k++) {
            r *= static_cast<uint64_t>(k);
        }
        out = static_cast<int64_t>(r);
        return 0;
    });
}

// RANDOM(): uniform double in [0, 1) from H(seed, q, row, call site) (guide/01 §9).
struct RandomBindData : FunctionBindData {
    int64_t callSite;
};


std::unique_ptr<cudf::column> randomFn(std::vector<Operand>&, const ExecContext& ec) {
    const auto seed = static_cast<int64_t>(ec.eval.rngSeed);
    const auto callSite = ec.call.bindData ? ec.bindData<RandomBindData>().callSite : 0;
    const auto rowOffset = ec.eval.rowOffset;
    kernels::In<int64_t> q = kernels::inConstant<int64_t>(true, 0);
    if (ec.eval.queryColumn >= 0) {
        q = kernels::inColumn<int64_t>(ec.input.columns.at(ec.eval.queryColumn));
    }
    return kernels::map<double>(cudf::data_type{cudf::type_id::FLOAT64}, ec.numRows,
        [=] __device__(cudf::size_type i, double& out) {
            const uint64_t h = temporal::counterHash(seed, q[i], rowOffset + i, callSite);
            out = static_cast<double>(h >> 11) * 0x1.0p-53;
            return true;
        });
}

std::unique_ptr<cudf::column> setseed(std::vector<Operand>& args, const ExecContext& ec) {
    if (!args[0].isConstant()) {
        throw RuntimeException("SETSEED expects a constant seed.");
    }
    const double x = args[0].value().get<double>();
    if (!(x >= -1.0 && x <= 1.0)) {
        throw RuntimeException("SETSEED: the seed must be between -1 and 1.");
    }
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint64_t seed = temporal::splitmix64(bits);
    ec.eval.rngSeed = seed;
    if (ec.eval.sessionSeed) {
        *ec.eval.sessionSeed = seed;
    }
    return makeNullColumn(TypeID::BOOL, ec.numRows);
}

std::unique_ptr<cudf::column> piFn(std::vector<Operand>&, const ExecContext& ec) {
    return makeConstantColumn(Value(3.14159265358979323846), TypeID::DOUBLE, ec.numRows);
}

} // namespace

void registerArithmeticFunctions(FunctionRegistry& r) {
    // + - * / %
#define GG_ARITH(ID, T)                                                                            \
    r.addScalar(makeFunction("+", {TypeID::ID, TypeID::ID}, TypeID::ID, arithmetic<T, ADD>,       \
        FN_MAY_THROW));                                                                            \
    r.addScalar(makeFunction("-", {TypeID::ID, TypeID::ID}, TypeID::ID, arithmetic<T, SUB>,       \
        FN_MAY_THROW));                                                                            \
    r.addScalar(makeFunction("*", {TypeID::ID, TypeID::ID}, TypeID::ID, arithmetic<T, MUL>,       \
        FN_MAY_THROW));                                                                            \
    r.addScalar(makeFunction("/", {TypeID::ID, TypeID::ID}, TypeID::ID, arithmetic<T, DIV>,       \
        FN_MAY_THROW));                                                                            \
    r.addScalar(makeFunction("%", {TypeID::ID, TypeID::ID}, TypeID::ID, arithmetic<T, MOD>,       \
        FN_MAY_THROW));                                                                            \
    r.addScalar(makeFunction("ABS", {TypeID::ID}, TypeID::ID, absValue<T>, FN_MAY_THROW));        \
    r.addScalar(makeFunction("CEIL", {TypeID::ID}, TypeID::ID, ceilFloor<T, true>));              \
    r.addScalar(makeFunction("FLOOR", {TypeID::ID}, TypeID::ID, ceilFloor<T, false>));            \
    r.addScalar(makeFunction("SIGN", {TypeID::ID}, TypeID::INT64, sign<T>));
    GG_FOR_EACH_NUMERIC(GG_ARITH)
#undef GG_ARITH
#define GG_NEGATE(ID, T)                                                                           \
    r.addScalar(makeFunction("NEGATE", {TypeID::ID}, TypeID::ID, negate<T>, FN_MAY_THROW));
    GG_FOR_EACH_SIGNED(GG_NEGATE)
    GG_FOR_EACH_FLOAT(GG_NEGATE)
#undef GG_NEGATE
    r.addScalar(makeFunction("NEGATE", {TypeID::UINT8}, TypeID::UINT8, negateUnsigned<uint8_t>));
    r.addScalar(makeFunction("NEGATE", {TypeID::UINT16}, TypeID::UINT16, negateUnsigned<uint16_t>));
    r.addScalar(makeFunction("NEGATE", {TypeID::UINT32}, TypeID::UINT32, negateUnsigned<uint32_t>));
    r.addScalar(makeFunction("NEGATE", {TypeID::UINT64}, TypeID::UINT64, negateUnsigned<uint64_t>));
    registerDecimalFunctions(r);
    {
        const auto L = TypeID::INT128;
        r.addScalar(makeFunction("+", {L, L}, L, arithmetic128<ADD>, FN_MAY_THROW));
        r.addScalar(makeFunction("-", {L, L}, L, arithmetic128<SUB>, FN_MAY_THROW));
        r.addScalar(makeFunction("*", {L, L}, L, arithmetic128<MUL>, FN_MAY_THROW));
        r.addScalar(makeFunction("/", {L, L}, L, arithmetic128<DIV>, FN_MAY_THROW));
        r.addScalar(makeFunction("%", {L, L}, L, arithmetic128<MOD>, FN_MAY_THROW));
        auto unaryFn = [](int kind) {
            return [kind](std::vector<Operand>& a, const ExecContext& ec) { return unary128(a, ec, kind); };
        };
        r.addScalar(makeFunction("NEGATE", {L}, L, unaryFn(0), FN_MAY_THROW));
        r.addScalar(makeFunction("ABS", {L}, L, unaryFn(1), FN_MAY_THROW));
        r.addScalar(makeFunction("SIGN", {L}, TypeID::INT64, unaryFn(2)));
        r.addScalar(makeFunction("CEIL", {L}, L, unaryFn(3)));
        r.addScalar(makeFunction("FLOOR", {L}, L, unaryFn(3)));
    }
    r.addAlias("CEILING", "CEIL");

    const auto D = TypeID::DOUBLE;
    r.addScalar(makeFunction("^", {D, D}, D, binary2<double, double, double, B_POW>));
    r.addAlias("POW", "^");
    r.addAlias("POWER", "^");
    r.addScalar(makeFunction("ATAN2", {D, D}, D, binary2<double, double, double, B_ATAN2>));
    r.addScalar(
        makeFunction("ROUND", {D, TypeID::INT64}, D, binary2<double, int64_t, double, B_ROUND>));
    const auto I = TypeID::INT64;
    r.addScalar(makeFunction("BITWISE_AND", {I, I}, I, binary2<int64_t, int64_t, int64_t, B_AND>));
    r.addScalar(makeFunction("BITWISE_OR", {I, I}, I, binary2<int64_t, int64_t, int64_t, B_OR>));
    r.addScalar(makeFunction("BITWISE_XOR", {I, I}, I, binary2<int64_t, int64_t, int64_t, B_XOR>));
    r.addScalar(
        makeFunction("BITSHIFT_LEFT", {I, I}, I, binary2<int64_t, int64_t, int64_t, B_SHL>));
    r.addScalar(
        makeFunction("BITSHIFT_RIGHT", {I, I}, I, binary2<int64_t, int64_t, int64_t, B_SHR>));
    r.addAlias("&", "BITWISE_AND");
    r.addAlias("|", "BITWISE_OR");
    r.addAlias("<<", "BITSHIFT_LEFT");
    r.addAlias(">>", "BITSHIFT_RIGHT");

#define GG_MATH(NAME, FN) r.addScalar(makeFunction(NAME, {D}, D, mathFn<FN>));
    GG_MATH("ACOS", M_ACOS)
    GG_MATH("ASIN", M_ASIN)
    GG_MATH("ATAN", M_ATAN)
    GG_MATH("COS", M_COS)
    GG_MATH("SIN", M_SIN)
    GG_MATH("TAN", M_TAN)
    GG_MATH("COT", M_COT)
    GG_MATH("CBRT", M_CBRT)
    GG_MATH("DEGREES", M_DEGREES)
    GG_MATH("RADIANS", M_RADIANS)
    GG_MATH("GAMMA", M_GAMMA)
    GG_MATH("LGAMMA", M_LGAMMA)
    GG_MATH("LN", M_LN)
    GG_MATH("LOG", M_LOG10)
    GG_MATH("LOG2", M_LOG2)
    GG_MATH("SQRT", M_SQRT)
    GG_MATH("EVEN", M_EVEN)
#undef GG_MATH
    r.addAlias("LOG10", "LOG");
    r.addScalar(makeFunction("FACTORIAL", {I}, I, factorial));
    r.addScalar(makeFunction("PI", {}, D, piFn));

    ScalarFunction random = makeFunction("RANDOM", {}, D, randomFn, FN_VOLATILE);
    random.bind = [](const std::vector<ExprPtr>&) {
        auto data = std::make_shared<RandomBindData>();
        data->callSite = creekdb::nextCallSite();
        return BindResult{{}, LogicalType(TypeID::DOUBLE), data};
    };
    r.addScalar(std::move(random));
    r.addScalar(makeFunction("SETSEED", {D}, TypeID::BOOL, setseed, FN_VOLATILE | FN_MAY_THROW | FN_SIDE_EFFECTS));
}

} // namespace creekdb
