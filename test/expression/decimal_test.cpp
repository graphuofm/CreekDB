// DT-04: exact DECIMAL arithmetic and casts.

#include <gtest/gtest.h>

#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class DecimalTest : public ExprTest {
protected:
    ExprPtr dec(const char* text, uint8_t p, uint8_t s) {
        return expr::cast(lit(S(text)), LogicalType::decimal(p, s));
    }
    std::string text(const ExprPtr& e) {
        auto v = eval1(e);
        return v.isNull() ? "NULL" : v.toString();
    }
};

TEST_F(DecimalTest, ArithmeticIsExact) {
    auto a = dec("1.5", 5, 2);
    auto b = dec("2.3", 4, 1);
    auto sum = fn("+", {a, b});
    // Result types follow the reference: DECIMAL(max(p) + 1, s1 + s2) for + and -.
    EXPECT_EQ(sum->type, LogicalType::decimal(6, 3));
    EXPECT_EQ(text(sum), "3.800");
    EXPECT_EQ(text(fn("-", {a, b})), "-0.800");
    auto prod = fn("*", {a, b});
    EXPECT_EQ(prod->type, LogicalType::decimal(10, 3));
    EXPECT_EQ(text(prod), "3.450");
    EXPECT_EQ(text(fn("%", {dec("7.5", 5, 2), dec("2", 4, 1)})), "1.50");
    // 0.1 + 0.2 is exactly 0.3 in DECIMAL.
    EXPECT_EQ(text(fn("+", {dec("0.1", 18, 1), dec("0.2", 18, 1)})), "0.30");
    // 38-digit values.
    auto big = dec("12345678901234567890123456789.123456789", 38, 9);
    EXPECT_EQ(text(fn("-", {big, big})), "0.000000000");
    // DECIMAL(6, 4) cannot hold 1999.98: an overflow, as in the reference.
    EXPECT_THROW(text(fn("+", {dec("999.99", 5, 2), dec("999.99", 5, 2)})), OverflowException);
    EXPECT_THROW(text(fn("+", {dec("500.0", 4, 1), dec("500.0", 4, 1)})), OverflowException);
    EXPECT_THROW(text(fn("*", {big, big})), OverflowException);
    // Integer and DECIMAL -> DECIMAL; DOUBLE and DECIMAL -> DOUBLE; division -> DOUBLE.
    auto withInt = fn("+", {a, lit(I(1))});
    EXPECT_EQ(withInt->type.id(), TypeID::DECIMAL);
    EXPECT_EQ(text(withInt), "2.5000");
    EXPECT_EQ(fn("+", {a, lit(D(1.5))})->type, LogicalType(TypeID::DOUBLE));
    EXPECT_EQ(fn("/", {a, b})->type, LogicalType(TypeID::DOUBLE));
    EXPECT_NEAR(eval1(fn("/", {a, b})).get<double>(), 1.5 / 2.3, 1e-12);
    EXPECT_THROW(text(fn("%", {a, dec("0", 4, 1)})), RuntimeException);
    EXPECT_EQ(text(fn("+", {a, expr::nullLiteral()})), "NULL");
}

// SPEC_DECISIONS E9: a product above 38 digits binds; only a value that does not fit overflows.
TEST_F(DecimalTest, ProductAboveThirtyEightDigitsIsCapped) {
    auto capped = fn("*", {dec("1.5", 20, 10), dec("2.5", 20, 10)});
    EXPECT_EQ(capped->type, LogicalType::decimal(38, 20));
    EXPECT_EQ(text(capped), "3.75000000000000000000");
    // price * (1 - discount) * (1 + tax), as TPC-H Q1 writes it.
    auto price = dec("100.00", 15, 2);
    auto discount = dec("0.05", 15, 2);
    auto tax = dec("0.06", 15, 2);
    auto charge = fn("*", {fn("*", {price, fn("-", {lit(I(1)), discount})}), fn("+", {lit(I(1)), tax})});
    EXPECT_EQ(charge->type, LogicalType::decimal(38, 10));
    EXPECT_EQ(text(charge), "100.7000000000");
    // Fits in 128 bits but not in 38 digits, and does not fit in 128 bits.
    EXPECT_THROW(text(fn("*", {dec("10000000000000000000", 20, 0), dec("10000000000000000000", 20, 0)})),
        OverflowException);
    EXPECT_THROW(text(fn("*", {dec("99999999999999999999999999.00", 30, 2), dec("99999999999999999999999999.00", 30, 2)})),
        OverflowException);
    // One digit below that fits exactly.
    EXPECT_EQ(text(fn("*", {dec("10000000000000000000", 20, 0), dec("1000000000000000000", 19, 0)})),
        "10000000000000000000000000000000000000");
    // A scale above 38 has no representation: an error while binding.
    EXPECT_THROW(fn("*", {dec("1", 38, 20), dec("1", 38, 20)}), OverflowException);
}

TEST_F(DecimalTest, Comparisons) {
    auto a = dec("1.50", 5, 2);
    EXPECT_EQ(text(expr::comparison(CmpOp::EQ, a, dec("1.5", 4, 1))), "true");
    EXPECT_EQ(text(expr::comparison(CmpOp::LT, a, lit(I(1000000)))), "true");
    EXPECT_EQ(text(expr::comparison(CmpOp::GT, a, lit(D(1.25)))), "true");
    EXPECT_EQ(expr::list({a, lit(I(7))})->type, LogicalType::list(LogicalType::decimal(21, 2)));
}

TEST_F(DecimalTest, UnaryFunctions) {
    auto x = dec("-1.55", 5, 2);
    EXPECT_EQ(text(fn("NEGATE", {x})), "1.55");
    EXPECT_EQ(text(fn("ABS", {x})), "1.55");
    EXPECT_EQ(text(fn("FLOOR", {x})), "-2.00");
    EXPECT_EQ(text(fn("CEIL", {x})), "-1.00");
    EXPECT_EQ(text(fn("SIGN", {x})), "-1");
    EXPECT_EQ(fn("FLOOR", {x})->type, LogicalType::decimal(5, 2));
}

TEST_F(DecimalTest, CastsRoundHalfAwayFromZero) {
    EXPECT_EQ(text(expr::cast(lit(D(1.555)), LogicalType::decimal(5, 2))), "1.56");
    EXPECT_EQ(text(expr::cast(lit(D(-1.555)), LogicalType::decimal(5, 2))), "-1.56");
    EXPECT_EQ(text(expr::cast(dec("1.55", 5, 2), TypeID::INT64)), "2");
    EXPECT_EQ(text(expr::cast(dec("2.5", 5, 1), TypeID::INT64)), "3");
    EXPECT_EQ(text(expr::cast(dec("-2.5", 5, 1), TypeID::INT64)), "-3");
    EXPECT_EQ(text(expr::cast(dec("1.25", 5, 2), LogicalType::decimal(5, 1))), "1.3");
    EXPECT_EQ(text(expr::cast(dec("1.25", 5, 2), LogicalType::decimal(10, 4))), "1.2500");
    EXPECT_EQ(text(expr::cast(lit(I(42)), LogicalType::decimal(5, 2))), "42.00");
    EXPECT_THROW(text(expr::cast(lit(I(1000)), LogicalType::decimal(5, 2))), OverflowException);
    EXPECT_THROW(text(expr::cast(dec("300", 5, 0), TypeID::INT8)), OverflowException);
    EXPECT_EQ(text(expr::cast(dec("1.5", 5, 2), TypeID::DOUBLE)), "1.5");
    EXPECT_EQ(text(expr::cast(dec("1.5", 5, 2), TypeID::STRING)), "1.50");
    EXPECT_EQ(text(expr::cast(lit(S("-12.345")), LogicalType::decimal(10, 3))), "-12.345");
}

TEST_F(DecimalTest, Columns) {
    auto t = LogicalType::decimal(12, 2);
    auto chunk = makeChunk({{t, {Value::fixed(t, int64_t{150}), Value::null(t), Value::fixed(t, int64_t{-1})}}});
    auto x = expr::column(0, t);
    EXPECT_EQ(strings(eval(fn("*", {x, x}), chunk)), (std::vector<std::string>{"2.2500", "NULL", "0.0001"}));
    EXPECT_EQ(strings(eval(fn("+", {x, lit(I(1))}), chunk)), (std::vector<std::string>{"2.5000", "NULL", "0.9900"}));
}

} // namespace
