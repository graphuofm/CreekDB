// FN-ARI, EXP-03, EXP-13: expectations checked against the reference shell.

#include <cmath>
#include <random>

#include <gtest/gtest.h>

#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "temporal/counter_rng.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class ArithmeticTest : public ExprTest {
protected:
    double num(std::string_view name, std::vector<Value> args) {
        std::vector<ExprPtr> exprs;
        for (auto& a : args) {
            exprs.push_back(lit(std::move(a)));
        }
        auto v = eval1(fn(name, std::move(exprs)));
        return v.get<double>();
    }
};

using V = std::vector<std::string>;

TEST_F(ArithmeticTest, Operators) {
    EXPECT_EQ(call("+", {I(2), I(3)}), "5");
    EXPECT_EQ(call("-", {I(2), I(3)}), "-1");
    EXPECT_EQ(call("*", {I(-4), I(3)}), "-12");
    EXPECT_EQ(call("/", {I(7), I(2)}), "3");
    EXPECT_EQ(call("/", {I(-7), I(2)}), "-3");
    EXPECT_EQ(call("%", {I(-7), I(3)}), "-1");
    EXPECT_EQ(call("%", {I(7), I(-3)}), "1");
    EXPECT_EQ(call("%", {D(7.5), I(2)}), "1.5");
    EXPECT_EQ(call("/", {D(7.0), I(2)}), "3.5");
    EXPECT_EQ(call("^", {I(2), I(3)}), "8.0");
    EXPECT_EQ(call("^", {I(2), I(-1)}), "0.5");
    EXPECT_EQ(call("POW", {I(0), I(0)}), "1.0");
    EXPECT_EQ(fn("^", {lit(I(2)), lit(I(3))})->type, LogicalType(TypeID::DOUBLE));
    EXPECT_EQ(call("%", {D(5.0), D(0.0)}), "nan");
    EXPECT_EQ(call("/", {D(-1.0), I(0)}), "-inf");
    EXPECT_EQ(call("NEGATE", {D(1.5)}), "-1.5");
    // Unsigned arithmetic stays unsigned; going below zero overflows.
    auto u3 = F<uint8_t>(TypeID::UINT8, 3);
    auto u5 = F<uint8_t>(TypeID::UINT8, 5);
    EXPECT_THROW(call("-", {u3, u5}), OverflowException);
    EXPECT_EQ(call("-", {u5, u3}), "2");
    EXPECT_THROW(call("*", {F<int16_t>(TypeID::INT16, 300), F<int16_t>(TypeID::INT16, 300)}),
        OverflowException);
    EXPECT_THROW(call("%", {I(INT64_MIN), I(-1)}), OverflowException);
    EXPECT_THROW(call("/", {F<int8_t>(TypeID::INT8, -128), F<int8_t>(TypeID::INT8, -1)}),
        OverflowException);
    EXPECT_EQ(call("+", {N(TypeID::INT64), I(1)}), "NULL");
    EXPECT_THROW(call("+", {I(1), I(1), I(1)}), BinderException);
}

TEST_F(ArithmeticTest, ErrorMessages) {
    try {
        call("+", {I(INT64_MAX), I(1)});
        FAIL();
    } catch (const OverflowException& e) {
        EXPECT_STREQ(e.what(),
            "Overflow error: Value 9223372036854775807 + 1 is not within INT64 range.");
    }
    try {
        call("/", {I(1), I(0)});
        FAIL();
    } catch (const RuntimeException& e) {
        EXPECT_STREQ(e.what(), "Runtime error: Divide by zero.");
    }
    try {
        call("ABS", {I(INT64_MIN)});
        FAIL();
    } catch (const OverflowException& e) {
        EXPECT_STREQ(e.what(), "Overflow error: Cannot take the absolute value of "
                               "-9223372036854775808 within INT64 range.");
    }
}

TEST_F(ArithmeticTest, MathFunctions) {
    EXPECT_NEAR(num("ACOS", {D(0.5)}), 1.047198, 1e-6);
    EXPECT_NEAR(num("ASIN", {D(0.5)}), 0.523599, 1e-6);
    EXPECT_NEAR(num("ATAN", {I(1)}), 0.785398, 1e-6);
    EXPECT_NEAR(num("ATAN2", {I(1), I(1)}), 0.785398, 1e-6);
    EXPECT_EQ(num("COS", {I(0)}), 1.0);
    EXPECT_EQ(num("SIN", {I(0)}), 0.0);
    EXPECT_NEAR(num("TAN", {I(1)}), 1.557408, 1e-6);
    EXPECT_NEAR(num("COT", {I(1)}), 0.642093, 1e-6);
    EXPECT_NEAR(num("CBRT", {I(-8)}), -2.0, 1e-12);
    EXPECT_NEAR(num("GAMMA", {D(0.5)}), 1.772454, 1e-6);
    EXPECT_NEAR(num("GAMMA", {I(5)}), 24.0, 1e-9);
    EXPECT_NEAR(num("LGAMMA", {I(10)}), 12.801827, 1e-6);
    EXPECT_NEAR(num("LN", {D(2.718281828459045)}), 1.0, 1e-12);
    EXPECT_EQ(num("LN", {I(0)}), -INFINITY);
    EXPECT_TRUE(std::isnan(num("LN", {I(-1)})));
    EXPECT_NEAR(num("LOG", {I(100)}), 2.0, 1e-12);
    EXPECT_NEAR(num("LOG10", {I(1000)}), 3.0, 1e-12);
    EXPECT_EQ(num("LOG2", {I(1024)}), 10.0);
    EXPECT_EQ(num("LOG2", {I(8)}), 3.0);
    EXPECT_EQ(num("LOG10", {I(1000)}), 3.0);
    EXPECT_EQ(num("LOG", {D(0.001)}), -3.0);
    EXPECT_NEAR(num("SQRT", {I(2)}), 1.414214, 1e-6);
    EXPECT_TRUE(std::isnan(num("SQRT", {I(-1)})));
    EXPECT_NEAR(num("DEGREES", {D(M_PI)}), 180.0, 1e-9);
    EXPECT_NEAR(num("RADIANS", {I(180)}), M_PI, 1e-12);
    EXPECT_EQ(num("PI", {}), M_PI);
    EXPECT_EQ(num("EVEN", {D(2.5)}), 4.0);
    EXPECT_EQ(num("EVEN", {D(-2.5)}), -4.0);
    EXPECT_EQ(num("EVEN", {I(3)}), 4.0);
    EXPECT_EQ(num("EVEN", {I(4)}), 4.0);
    EXPECT_EQ(num("ROUND", {D(2.5), I(0)}), 3.0);
    EXPECT_EQ(num("ROUND", {D(-2.5), I(0)}), -3.0);
    EXPECT_NEAR(num("ROUND", {D(2.567), I(2)}), 2.57, 1e-12);
    EXPECT_NEAR(num("ROUND", {D(-1.25), I(1)}), -1.3, 1e-12);
    EXPECT_NEAR(num("ROUND", {D(1.005), I(2)}), 1.0, 1e-12);
    EXPECT_EQ(num("ROUND", {D(1234.5), I(-2)}), 1200.0);
    EXPECT_EQ(num("ROUND", {I(25), I(-1)}), 30.0);
    EXPECT_EQ(call("ACOS", {D(2)}), "nan");
}

TEST_F(ArithmeticTest, TypePreservingFunctions) {
    auto i8 = F<int8_t>(TypeID::INT8, -3);
    EXPECT_EQ(fn("ABS", {lit(i8)})->type, LogicalType(TypeID::INT8));
    EXPECT_EQ(call("ABS", {i8}), "3");
    EXPECT_EQ(call("ABS", {D(-3.5)}), "3.5");
    EXPECT_EQ(call("ABS", {F<uint16_t>(TypeID::UINT16, 7)}), "7");
    EXPECT_EQ(fn("CEIL", {lit(I(3))})->type, LogicalType(TypeID::INT64));
    EXPECT_EQ(call("CEIL", {D(-2.5)}), "-2.0");
    EXPECT_EQ(call("CEILING", {D(2.1)}), "3.0");
    EXPECT_EQ(call("FLOOR", {D(-2.5)}), "-3.0");
    EXPECT_EQ(call("FLOOR", {F<int8_t>(TypeID::INT8, 3)}), "3");
    EXPECT_EQ(fn("FLOOR", {lit(F<float>(TypeID::FLOAT, 2.5f))})->type, LogicalType(TypeID::FLOAT));
    EXPECT_EQ(fn("SIGN", {lit(D(-2.5))})->type, LogicalType(TypeID::INT64));
    EXPECT_EQ(call("SIGN", {D(-2.5)}), "-1");
    EXPECT_EQ(call("SIGN", {I(0)}), "0");
    EXPECT_EQ(call("SIGN", {D(-0.0)}), "-1");
    EXPECT_EQ(call("SIGN", {F<uint8_t>(TypeID::UINT8, 0)}), "0");
    EXPECT_EQ(call("SIGN", {I(42)}), "1");
}

TEST_F(ArithmeticTest, FactorialAndBitwise) {
    EXPECT_EQ(call("FACTORIAL", {I(5)}), "120");
    EXPECT_EQ(call("FACTORIAL", {I(20)}), "2432902008176640000");
    EXPECT_EQ(call("FACTORIAL", {I(0)}), "1");
    EXPECT_EQ(call("FACTORIAL", {I(-1)}), "1");
    // Wraps around like the reference.
    EXPECT_EQ(call("FACTORIAL", {I(21)}), "-4249290049419214848");
    EXPECT_EQ(call("FACTORIAL", {I(1000000000)}), "0");
    EXPECT_EQ(call("BITWISE_XOR", {I(5), I(3)}), "6");
    EXPECT_EQ(call("BITWISE_AND", {I(5), I(3)}), "1");
    EXPECT_EQ(call("&", {I(5), I(3)}), "1");
    EXPECT_EQ(call("BITWISE_OR", {I(5), I(3)}), "7");
    EXPECT_EQ(call("|", {I(1), I(2)}), "3");
    EXPECT_EQ(call(">>", {I(-16), I(2)}), "-4");
    EXPECT_EQ(call("BITSHIFT_RIGHT", {I(-1), I(63)}), "-1");
    EXPECT_EQ(call("<<", {I(3), I(2)}), "12");
    EXPECT_EQ(call("BITSHIFT_LEFT", {I(1), I(64)}), "1");
    EXPECT_EQ(call("BITSHIFT_LEFT", {I(1), I(-1)}), "-9223372036854775808");
    EXPECT_EQ(fn("BITWISE_AND", {lit(F<int32_t>(TypeID::INT32, 1)), lit(I(3))})->type,
        LogicalType(TypeID::INT64));
}

// Property check: GPU arithmetic on random columns equals a host computation.
TEST_F(ArithmeticTest, RandomColumnsMatchHost) {
    std::mt19937_64 rng(7);
    const int n = 5000;
    std::vector<Value> a, b;
    std::vector<std::optional<int64_t>> ha, hb;
    for (int i = 0; i < n; i++) {
        auto x = static_cast<int64_t>(rng() % 2000001) - 1000000;
        auto y = static_cast<int64_t>(rng() % 2001) - 1000;
        const bool nullA = rng() % 10 == 0;
        a.push_back(nullA ? N(TypeID::INT64) : I(x));
        b.push_back(y == 0 ? I(7) : I(y));
        ha.push_back(nullA ? std::nullopt : std::optional<int64_t>(x));
        hb.push_back(y == 0 ? 7 : y);
    }
    auto chunk = makeChunk({{TypeID::INT64, a}, {TypeID::INT64, b}});
    auto ca = expr::column(0, TypeID::INT64);
    auto cb = expr::column(1, TypeID::INT64);
    auto e = fn("+", {fn("*", {ca, cb}), fn("%", {ca, cb})});
    auto q = fn("/", {ca, cb});
    auto out = eval(e, chunk);
    auto outQ = eval(q, chunk);
    for (int i = 0; i < n; i++) {
        if (!ha[i]) {
            EXPECT_TRUE(out[i].isNull());
            continue;
        }
        EXPECT_EQ(out[i].get<int64_t>(), *ha[i] * *hb[i] + *ha[i] % *hb[i]);
        EXPECT_EQ(outQ[i].get<int64_t>(), *ha[i] / *hb[i]);
    }
}

TEST_F(ArithmeticTest, CounterRandom) {
    // Same seed and rows -> same numbers; values in [0, 1); different call sites differ.
    auto r1 = fn("RANDOM", {});
    auto r2 = fn("RANDOM", {});
    EXPECT_EQ(r1->type, LogicalType(TypeID::DOUBLE));
    EvalContext ctx;
    ctx.rngSeed = 42;
    auto c1 = evaluate(*r1, cudf::table_view{}, 1000, ctx);
    auto c1b = evaluate(*r1, cudf::table_view{}, 1000, ctx);
    auto c2 = evaluate(*r2, cudf::table_view{}, 1000, ctx);
    auto v1 = toValues(c1->view(), TypeID::DOUBLE);
    auto v1b = toValues(c1b->view(), TypeID::DOUBLE);
    auto v2 = toValues(c2->view(), TypeID::DOUBLE);
    double sum = 0;
    int same = 0;
    for (size_t i = 0; i < v1.size(); i++) {
        const double x = v1[i].get<double>();
        EXPECT_GE(x, 0.0);
        EXPECT_LT(x, 1.0);
        EXPECT_EQ(x, v1b[i].get<double>());
        same += x == v2[i].get<double>();
        sum += x;
    }
    EXPECT_LT(same, 5);
    EXPECT_NEAR(sum / 1000, 0.5, 0.05);
    // Row r of a chunk starting at rowOffset k equals row k + r of one big chunk.
    EvalContext ctx2;
    ctx2.rngSeed = 42;
    ctx2.rowOffset = 500;
    auto tail = toValues(evaluate(*r1, cudf::table_view{}, 500, ctx2)->view(), TypeID::DOUBLE);
    for (size_t i = 0; i < 500; i++) {
        EXPECT_EQ(tail[i].get<double>(), v1[500 + i].get<double>());
    }
    // SETSEED changes the seed seen by later evaluations and the session.
    uint64_t session = 0;
    EvalContext ctx3;
    ctx3.sessionSeed = &session;
    evaluate(*fn("SETSEED", {lit(D(0.5))}), cudf::table_view{}, 1, ctx3);
    EXPECT_NE(session, 0u);
    EXPECT_EQ(ctx3.rngSeed, session);
    EXPECT_THROW(evaluate(*fn("SETSEED", {lit(D(2.0))}), cudf::table_view{}, 1, ctx3),
        RuntimeException);
}

} // namespace

namespace {

TEST_F(ArithmeticTest, Int128AndUnsignedNegate) {
    auto big = [](const char* s) { return expr::cast(lit(S(s)), TypeID::INT128); };
    auto text = [](const ExprPtr& e) { return eval1(e).toString(); };
    EXPECT_EQ(text(fn("+", {big("160141183460469231731687303715884105727"), big("-7000000000000000000000000000000000000")})),
        "153141183460469231731687303715884105727");
    EXPECT_THROW(text(fn("+", {big("160141183460469231731687303715884105727"), big("70000000000000000000000000000000000000")})),
        OverflowException);
    EXPECT_EQ(text(fn("/", {big("-160141183460469231731687303715884100"), big("1101")})), "-145450666176629638266745961594808");
    EXPECT_EQ(text(fn("%", {big("-160141183460469231731687303715884100"), big("123478")})), "-60560");
    EXPECT_EQ(text(fn("*", {big("160141183460469231731687303715884105"), big("-700")})),
        "-112098828422328462212181112601118873500");
    EXPECT_THROW(text(fn("*", {big("160141183460469231731687303715884105727"), big("2")})), OverflowException);
    EXPECT_EQ(text(fn("NEGATE", {big("-7000000000000000000000000000000000000")})), "7000000000000000000000000000000000000");
    EXPECT_EQ(text(fn("ABS", {big("-5")})), "5");
    EXPECT_EQ(text(fn("SIGN", {big("-5")})), "-1");
    EXPECT_THROW(text(fn("/", {big("1"), big("0")})), RuntimeException);
    EXPECT_EQ(fn("+", {big("1"), lit(I(1))})->type, LogicalType(TypeID::INT128));
    EXPECT_EQ(fn("+", {lit(F<uint64_t>(TypeID::UINT64, 1)), lit(I(1))})->type, LogicalType(TypeID::INT128));
    EXPECT_EQ(call("NEGATE", {F<uint8_t>(TypeID::UINT8, 24)}), "232");
    EXPECT_EQ(call("NEGATE", {F<uint64_t>(TypeID::UINT64, 202474672468)}), "18446743871234879148");
}

} // namespace
