// EXP-14, FN-CST, FN-UTL, FN-CMP.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include <gtest/gtest.h>

#include "expression/cast.h"
#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class CastTest : public ExprTest {
protected:
    std::string cast(Value v, LogicalType to) {
        auto r = eval1(expr::cast(lit(std::move(v)), std::move(to)));
        return r.isNull() ? "NULL" : r.toString();
    }
    std::string castColumnText(const std::vector<Value>& values, const LogicalType& from,
        const LogicalType& to) {
        auto chunk = makeChunk({{from, values}});
        auto out = eval(expr::cast(expr::column(0, from), to), chunk);
        std::string s;
        for (const auto& v : out) {
            s += (s.empty() ? "" : "|") + (v.isNull() ? std::string("NULL") : v.toString());
        }
        return s;
    }
};

using V = std::vector<std::string>;

TEST_F(CastTest, NumericRoundingAndOverflow) {
    // Floating point to integer rounds half to even, like the reference.
    EXPECT_EQ(cast(D(2.5), TypeID::INT64), "2");
    EXPECT_EQ(cast(D(3.5), TypeID::INT64), "4");
    EXPECT_EQ(cast(D(-2.5), TypeID::INT64), "-2");
    EXPECT_EQ(cast(D(2.7), TypeID::INT64), "3");
    EXPECT_EQ(cast(D(-2.7), TypeID::INT32), "-3");
    EXPECT_EQ(cast(D(0.5), TypeID::INT8), "0");
    EXPECT_EQ(cast(I(300), TypeID::INT16), "300");
    EXPECT_EQ(cast(B(true), TypeID::INT64), "1");
    EXPECT_EQ(cast(I(1), TypeID::DOUBLE), "1.0");
    EXPECT_EQ(cast(F<uint64_t>(TypeID::UINT64, UINT64_MAX), TypeID::DOUBLE), "18446744073709551616.0");
    try {
        cast(I(300), TypeID::INT8);
        FAIL();
    } catch (const OverflowException& e) {
        EXPECT_STREQ(e.what(), "Overflow error: Value 300 is not within INT8 range");
    }
    EXPECT_THROW(cast(I(-1), TypeID::UINT8), OverflowException);
    EXPECT_THROW(cast(D(1e30), TypeID::INT64), OverflowException);
    EXPECT_THROW(cast(D(9223372036854775808.0), TypeID::INT64), OverflowException);
    EXPECT_EQ(cast(D(-9223372036854775808.0), TypeID::INT64), "-9223372036854775808");
    EXPECT_THROW(cast(D(NAN), TypeID::INT32), OverflowException);
    EXPECT_EQ(cast(F<uint32_t>(TypeID::UINT32, 4000000000u), TypeID::INT64), "4000000000");
    EXPECT_THROW(cast(F<uint32_t>(TypeID::UINT32, 4000000000u), TypeID::INT32), OverflowException);
    EXPECT_THROW(expr::cast(lit(I(1)), TypeID::BOOL), BinderException);
    EXPECT_EQ(castColumnText({I(1), N(), I(-3)}, TypeID::INT64, TypeID::INT8), "1|NULL|-3");
}

TEST_F(CastTest, FromString) {
    EXPECT_EQ(cast(S("  3 "), TypeID::INT64), "3");
    EXPECT_EQ(cast(S("-42"), TypeID::INT16), "-42");
    EXPECT_EQ(cast(S("18446744073709551615"), TypeID::UINT64), "18446744073709551615");
    EXPECT_THROW(cast(S("+3"), TypeID::INT64), ConversionException);
    EXPECT_THROW(cast(S("3.7"), TypeID::INT64), ConversionException);
    EXPECT_THROW(cast(S("128"), TypeID::INT8), ConversionException);
    EXPECT_THROW(cast(S(""), TypeID::INT64), ConversionException);
    try {
        cast(S("abc"), TypeID::INT64);
        FAIL();
    } catch (const ConversionException& e) {
        EXPECT_STREQ(e.what(), "Conversion error: Cast failed. Could not convert \"abc\" to INT64.");
    }
    EXPECT_EQ(cast(S("3.0"), TypeID::DOUBLE), "3.0");
    EXPECT_EQ(cast(S(" 1e3 "), TypeID::DOUBLE), "1000.0");
    EXPECT_EQ(cast(S("-0.25"), TypeID::FLOAT), "-0.25");
    EXPECT_THROW(cast(S("1.2.3"), TypeID::DOUBLE), ConversionException);
    EXPECT_EQ(cast(S(" true "), TypeID::BOOL), "true");
    EXPECT_EQ(cast(S("T"), TypeID::BOOL), "true");
    EXPECT_EQ(cast(S("FALSE"), TypeID::BOOL), "false");
    EXPECT_EQ(cast(S("0"), TypeID::BOOL), "false");
    EXPECT_THROW(cast(S("yes"), TypeID::BOOL), ConversionException);
    EXPECT_EQ(castColumnText({S("1"), N(), S("2")}, TypeID::STRING, TypeID::INT32), "1|NULL|2");
}

TEST_F(CastTest, Temporal) {
    EXPECT_EQ(cast(S("2020-1-5"), TypeID::DATE), "2020-01-05");
    EXPECT_EQ(cast(S("2020/01/05"), TypeID::DATE), "2020-01-05");
    EXPECT_EQ(cast(S(" 2020-01-01 "), TypeID::DATE), "2020-01-01");
    EXPECT_EQ(cast(S("10000-01-01"), TypeID::DATE), "10000-01-01");
    EXPECT_EQ(cast(S("1969-12-31"), TypeID::DATE), "1969-12-31");
    EXPECT_EQ(cast(S("2024-02-29"), TypeID::DATE), "2024-02-29");
    EXPECT_THROW(cast(S("2021-02-29"), TypeID::DATE), ConversionException);
    EXPECT_THROW(cast(S("20200105"), TypeID::DATE), ConversionException);
    EXPECT_EQ(cast(S("2020-01-01T01:02:03Z"), TypeID::TIMESTAMP), "2020-01-01 01:02:03");
    EXPECT_EQ(cast(S("2020-01-01 01:02:03+02:00"), TypeID::TIMESTAMP), "2019-12-31 23:02:03");
    EXPECT_EQ(cast(S("2020-01-01 01:02:03-0130"), TypeID::TIMESTAMP), "2020-01-01 02:32:03");
    EXPECT_EQ(cast(S("2020-01-01"), TypeID::TIMESTAMP), "2020-01-01 00:00:00");
    EXPECT_EQ(cast(S("2020-01-01 1:2:3.123456789"), TypeID::TIMESTAMP), "2020-01-01 01:02:03.123456");
    EXPECT_EQ(cast(S("1969-12-31 23:59:59.5"), TypeID::TIMESTAMP), "1969-12-31 23:59:59.5");
    EXPECT_THROW(cast(S("2020-01-01 25:00:00"), TypeID::TIMESTAMP), ConversionException);
    EXPECT_THROW(cast(S("2020-01-01 01:02"), TypeID::TIMESTAMP), ConversionException);
    EXPECT_EQ(cast(S("1 year 2 months 3 days"), TypeID::INTERVAL), "1 year 2 months 3 days");
    EXPECT_EQ(cast(S("2 hours 30 minutes"), TypeID::INTERVAL), "02:30:00");
    EXPECT_EQ(cast(S("1 day 02:03:04"), TypeID::INTERVAL), "1 day 02:03:04");
    EXPECT_EQ(cast(S("1.5 days"), TypeID::INTERVAL), "1 day 12:00:00");
    EXPECT_EQ(cast(S("10 microseconds"), TypeID::INTERVAL), "00:00:00.00001");
    EXPECT_EQ(cast(S("5 ms"), TypeID::INTERVAL), "00:00:00.005");
    EXPECT_EQ(cast(S("2 weeks"), TypeID::INTERVAL), "14 days");
    EXPECT_EQ(cast(S("1 decade"), TypeID::INTERVAL), "10 years");
    EXPECT_EQ(cast(S("3 mins 2 secs"), TypeID::INTERVAL), "00:03:02");
    EXPECT_EQ(cast(S("2 years 13 months"), TypeID::INTERVAL), "3 years 1 month");
    EXPECT_EQ(cast(S("100000 hours"), TypeID::INTERVAL), "100000:00:00");
    EXPECT_THROW(cast(S("- day"), TypeID::INTERVAL), ConversionException);
    EXPECT_THROW(cast(S("3 fortnights"), TypeID::INTERVAL), ConversionException);
    // DATE <-> TIMESTAMP
    EXPECT_EQ(cast(F<int32_t>(TypeID::DATE, -1), TypeID::TIMESTAMP), "1969-12-31 00:00:00");
    EXPECT_EQ(cast(F<int64_t>(TypeID::TIMESTAMP, -1), TypeID::DATE), "1969-12-31");
    // Round trip of formatted values.
    EXPECT_EQ(cast(F<int64_t>(TypeID::TIMESTAMP, 1'500'000), TypeID::STRING), "1970-01-01 00:00:01.5");
    EXPECT_EQ(cast(F<int32_t>(TypeID::DATE, 18262), TypeID::STRING), "2020-01-01");
}

TEST_F(CastTest, ToStringMatchesValueToString) {
    auto check = [&](const Value& v) { EXPECT_EQ(cast(v, TypeID::STRING), v.toString()) << v.type().toString(); };
    check(I(-42));
    check(F<uint64_t>(TypeID::UINT64, UINT64_MAX));
    check(F<int8_t>(TypeID::INT8, -128));
    check(B(true));
    check(B(false));
    check(F<int32_t>(TypeID::DATE, 0));
    check(F<int32_t>(TypeID::DATE, -800000));
    check(F<int64_t>(TypeID::TIMESTAMP, 86'400'000'001));
    check(F<int64_t>(TypeID::INTERNAL_ID, (int64_t{2} << 48) | 17));
    auto interval = LogicalType(TypeID::INTERVAL);
    auto iv = [&](int32_t m, int32_t d, int64_t u) {
        return Value::nested(interval, {F<int32_t>(TypeID::INT32, m), F<int32_t>(TypeID::INT32, d), I(u)});
    };
    check(iv(14, 3, 4'500'000));
    check(iv(0, 0, 0));
    check(iv(-13, -1, -1));
    check(iv(1, 1, 3'600'000'000));
    check(L(TypeID::INT64, {I(1), N(TypeID::INT64), I(3)}));
    check(L(TypeID::INT64, {}));
    auto nested = LogicalType::list(LogicalType::list(TypeID::STRING));
    check(Value::nested(nested, {L(TypeID::STRING, {S("a"), S("b")}), N(), L(TypeID::STRING, {})}));
    std::vector<StructField> fields;
    fields.emplace_back("a", TypeID::INT64);
    fields.emplace_back("b", LogicalType::list(TypeID::STRING));
    auto st = LogicalType::structOf(fields);
    check(Value::nested(st, {I(1), L(TypeID::STRING, {S("x")})}));
    check(Value::nested(st, {N(), N()}));
    auto map = LogicalType::map(TypeID::STRING, TypeID::INT64);
    check(Value::nested(map, {Value::nested(map.childType(), {S("k"), I(1)}),
                                 Value::nested(map.childType(), {S("j"), I(2)})}));
    auto period = LogicalType(TypeID::PERIOD);
    check(Value::nested(period, {F<int64_t>(TypeID::TIMESTAMP, 0), F<int64_t>(TypeID::TIMESTAMP, INT64_MAX)}));
    check(Value::fixed(LogicalType::decimal(5, 2), int64_t{-150}));
    check(D(1.5));
    check(D(-0.25));
    check(D(2.0));
    // A NULL list stays NULL.
    EXPECT_EQ(castColumnText({L(TypeID::INT64, {I(1)}), N()}, LogicalType::list(TypeID::INT64), TypeID::STRING),
        "[1]|NULL");
}

TEST_F(CastTest, UuidAndBlob) {
    EXPECT_EQ(cast(S("A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11"), TypeID::UUID),
        "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11");
    EXPECT_EQ(cast(S("{a0eebc999c0b4ef8bb6d6bb9bd380a11}"), TypeID::UUID),
        "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11");
    EXPECT_THROW(cast(S("a0eebc99"), TypeID::UUID), ConversionException);
    auto blob = eval1(expr::cast(lit(S("\\xAA\\xBBz")), TypeID::BLOB));
    EXPECT_EQ(blob.str(), std::string("\xAA\xBBz"));
    EXPECT_EQ(cast(blob, TypeID::STRING), "\\xAA\\xBBz");
    EXPECT_THROW(cast(S("\\xZZ"), TypeID::BLOB), ConversionException);
}

TEST_F(CastTest, NestedCasts) {
    auto l = L(TypeID::INT64, {I(1), N(TypeID::INT64), I(3)});
    EXPECT_EQ(cast(l, LogicalType::list(TypeID::DOUBLE)), "[1.0, , 3.0]");
    EXPECT_EQ(cast(l, LogicalType::list(TypeID::STRING)), "[1, , 3]");
    EXPECT_EQ(cast(l, LogicalType::array(TypeID::INT64, 3)), "[1, , 3]");
    EXPECT_THROW(cast(l, LogicalType::array(TypeID::INT64, 2)), ConversionException);
    std::vector<StructField> from, to;
    from.emplace_back("a", TypeID::INT64);
    to.emplace_back("a", TypeID::STRING);
    auto st = Value::nested(LogicalType::structOf(from), {I(5)});
    EXPECT_EQ(cast(st, LogicalType::structOf(to)), "{a: 5}");
}

TEST_F(CastTest, StringToNested) {
    auto il = LogicalType::list(TypeID::INT64);
    EXPECT_EQ(cast(S("[a, b ,c]"), LogicalType::list(TypeID::STRING)), "[a, b, c]");
    EXPECT_EQ(eval1(fn("SIZE", {expr::cast(lit(S("[a, b ,c]")), LogicalType::list(TypeID::STRING))})).toString(), "3");
    EXPECT_EQ(cast(S("['a,b', c]"), LogicalType::list(TypeID::STRING)), "['a,b', c]");
    EXPECT_EQ(cast(S("[1, NULL, 3]"), il), "[1, , 3]");
    EXPECT_EQ(cast(S("[1, , 3]"), il), "[1, , 3]");
    EXPECT_EQ(cast(S("[]"), il), "[]");
    EXPECT_EQ(cast(S(" [1,2] "), il), "[1, 2]");
    EXPECT_THROW(cast(S("[1,2"), il), ConversionException);
    EXPECT_THROW(cast(S("[x]"), il), ConversionException);
    EXPECT_EQ(cast(S("[[1,2],[3]]"), LogicalType::list(il)), "[[1, 2], [3]]");
    EXPECT_EQ(cast(S("[1,2]"), LogicalType::list(TypeID::DOUBLE)), "[1.0, 2.0]");
    EXPECT_EQ(cast(S("[1,2,3]"), LogicalType::array(TypeID::INT64, 3)), "[1, 2, 3]");
    EXPECT_THROW(cast(S("[1,2]"), LogicalType::array(TypeID::INT64, 3)), ConversionException);
    EXPECT_EQ(cast(S("[ab cd]"), LogicalType::list(TypeID::STRING)), "[ab cd]");
    std::vector<StructField> f;
    f.emplace_back("a", TypeID::INT64);
    f.emplace_back("b", il);
    EXPECT_EQ(cast(S("{a: 1, b: [1,2]}"), LogicalType::structOf(f)), "{a: 1, b: [1, 2]}");
    EXPECT_EQ(cast(S("{b: [2], A: 1}"), LogicalType::structOf(f)), "{a: 1, b: [2]}");
    EXPECT_EQ(cast(S("{a: 1}"), LogicalType::structOf(f)), "{a: 1, b: }");
    EXPECT_EQ(cast(S("{a: NULL}"), LogicalType::structOf(f)), "{a: , b: }");
    EXPECT_THROW(cast(S("{c: 1}"), LogicalType::structOf(f)), ConversionException);
    EXPECT_EQ(cast(S("{1=2, 3=4}"), LogicalType::map(TypeID::INT64, TypeID::INT64)), "{1=2, 3=4}");
    EXPECT_EQ(cast(S("{a=[1], b=[2,3]}"), LogicalType::map(TypeID::STRING, il)), "{a=[1], b=[2, 3]}");
    // Round trip of printed values, and NULL rows.
    EXPECT_EQ(castColumnText({S("[1, 2]"), N(TypeID::STRING), S("[]")}, TypeID::STRING, il), "[1, 2]|NULL|[]");
    EXPECT_EQ(call("CAST", {S("[1,2]"), S("INT64[]")}), "[1, 2]");
}

TEST_F(CastTest, CastFunctions) {
    EXPECT_EQ(call("TO_INT64", {S("12")}), "12");
    EXPECT_EQ(call("TO_INT32", {D(2.5)}), "2");
    EXPECT_EQ(call("TO_INT16", {I(7)}), "7");
    EXPECT_EQ(call("TO_INT8", {I(7)}), "7");
    EXPECT_EQ(call("TO_UINT64", {I(7)}), "7");
    EXPECT_EQ(call("TO_UINT32", {I(7)}), "7");
    EXPECT_EQ(call("TO_UINT16", {I(7)}), "7");
    EXPECT_EQ(call("TO_UINT8", {I(7)}), "7");
    EXPECT_EQ(call("TO_SERIAL", {I(7)}), "7");
    EXPECT_EQ(call("TO_INT128", {I(7)}), "7");
    EXPECT_EQ(call("TO_UINT128", {I(7)}), "7");
    EXPECT_EQ(call("TO_DOUBLE", {I(1)}), "1.0");
    EXPECT_EQ(call("TO_FLOAT", {D(1.5)}), "1.5");
    EXPECT_EQ(call("TO_BOOL", {S("true")}), "true");
    EXPECT_EQ(call("TO_STRING", {I(5)}), "5");
    EXPECT_EQ(call("STRING", {D(1.5)}), "1.5");
    EXPECT_EQ(call("TO_DATE", {S("2020-01-01")}), "2020-01-01");
    EXPECT_EQ(call("DATE", {S("2020-01-01")}), "2020-01-01");
    EXPECT_EQ(call("TIMESTAMP", {S("2020-01-01 01:02:03.5")}), "2020-01-01 01:02:03.5");
    EXPECT_EQ(call("TO_INTERVAL", {S("1 year 2 days 3 seconds")}), "1 year 2 days 00:00:03");
    EXPECT_EQ(call("INTERVAL", {S("1 day")}), "1 day");
    EXPECT_EQ(call("DURATION", {S("1 day")}), "1 day");
    EXPECT_EQ(call("TO_UUID", {S("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11")}), "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11");
    EXPECT_EQ(call("UUID", {S("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11")}), "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11");
    EXPECT_EQ(call("TO_BLOB", {S("ab")}), "ab");
    EXPECT_EQ(call("BLOB", {S("ab")}), "ab");
    EXPECT_EQ(call("CAST", {I(1), S("STRING")}), "1");
    EXPECT_EQ(call("CAST", {L(TypeID::INT64, {I(1)}), S("DOUBLE[]")}), "[1.0]");
    EXPECT_EQ(call("TO_INT64", {N(TypeID::STRING)}), "NULL");
    EXPECT_THROW(fn("CAST", {lit(I(1)), expr::column(0, TypeID::STRING)}), BinderException);
}

TEST_F(CastTest, TypeNames) {
    EXPECT_EQ(parseTypeName("int64"), LogicalType(TypeID::INT64));
    EXPECT_EQ(parseTypeName("SERIAL"), LogicalType(TypeID::INT64));
    EXPECT_EQ(parseTypeName("REAL"), LogicalType(TypeID::FLOAT));
    EXPECT_EQ(parseTypeName("STRING[][]"), LogicalType::list(LogicalType::list(TypeID::STRING)));
    EXPECT_EQ(parseTypeName("FLOAT[3]"), LogicalType::array(TypeID::FLOAT, 3));
    EXPECT_EQ(parseTypeName("DECIMAL(10, 2)"), LogicalType::decimal(10, 2));
    // Review W20: the parameters are checked before the narrowing cast (257 is not 1, 258 is not 2).
    for (const char* bad : {"DECIMAL(257, 0)", "DECIMAL(10, 258)", "DECIMAL(300, 5)", "DECIMAL(0)", "DECIMAL(39)",
                            "DECIMAL(5, 6)"}) {
        try {
            parseTypeName(bad);
            FAIL() << bad;
        } catch (const BinderException& e) {
            EXPECT_NE(std::string(e.what()).find(std::string(bad).substr(0, std::string(bad).find(')'))),
                      std::string::npos) << bad << ": " << e.what();
        }
    }
    EXPECT_EQ(parseTypeName("MAP(STRING, INT64)"), LogicalType::map(TypeID::STRING, TypeID::INT64));
    EXPECT_EQ(parseTypeName("STRUCT(a INT64, b STRING[])").toString(), "STRUCT(a INT64, b STRING[])");
    EXPECT_EQ(parseTypeName("LIST(INT32)"), LogicalType::list(TypeID::INT32));
    EXPECT_THROW(parseTypeName("NOPE"), BinderException);
    EXPECT_THROW(parseTypeName("INT64 x"), BinderException);
}

TEST_F(CastTest, UtilityFunctions) {
    EXPECT_EQ(call("COALESCE", {N(), I(2), I(3)}), "2");
    EXPECT_EQ(call("COALESCE", {N(), N(), D(2.5)}), "2.5");
    EXPECT_EQ(call("COALESCE", {N()}), "NULL");
    EXPECT_EQ(fn("COALESCE", {lit(I(1)), lit(D(2.5))})->type, LogicalType(TypeID::DOUBLE));
    EXPECT_THROW(fn("COALESCE", {lit(I(1)), lit(S("a"))}), BinderException);
    EXPECT_EQ(call("IFNULL", {N(), S("a")}), "a");
    EXPECT_EQ(call("IFNULL", {S("b"), S("a")}), "b");
    EXPECT_EQ(call("NULLIF", {I(1), I(1)}), "NULL");
    EXPECT_EQ(call("NULLIF", {I(1), I(2)}), "1");
    EXPECT_EQ(call("NULLIF", {N(), I(1)}), "NULL");
    EXPECT_EQ(call("NULLIF", {I(1), N()}), "1");
    EXPECT_EQ(call("CONSTANT_OR_NULL", {I(1), N()}), "NULL");
    EXPECT_EQ(call("CONSTANT_OR_NULL", {I(1), I(2)}), "1");
    EXPECT_EQ(call("CONSTANT_OR_NULL", {N(), I(2)}), "NULL");
    EXPECT_EQ(call("COUNT_IF", {B(true)}), "1");
    EXPECT_EQ(call("COUNT_IF", {B(false)}), "0");
    EXPECT_EQ(call("COUNT_IF", {N(TypeID::BOOL)}), "NULL");
    EXPECT_EQ(call("COUNT_IF", {I(3)}), "1");
    EXPECT_EQ(fn("COUNT_IF", {lit(B(true))})->type, LogicalType(TypeID::UINT8));
    EXPECT_EQ(call("TYPEOF", {I(1)}), "INT64");
    EXPECT_EQ(call("TYPEOF", {N()}), "NULL");
    EXPECT_EQ(call("TYPEOF", {L(TypeID::INT64, {})}), "INT64[]");
    try {
        call("ERROR", {S("boom")});
        FAIL();
    } catch (const RuntimeException& e) {
        EXPECT_STREQ(e.what(), "Runtime error: boom");
    }
    // Column arguments.
    auto chunk = makeChunk({{TypeID::INT64, {N(TypeID::INT64), I(2), N(TypeID::INT64)}},
        {TypeID::INT64, {I(7), I(8), N(TypeID::INT64)}}});
    auto a = expr::column(0, TypeID::INT64);
    auto b = expr::column(1, TypeID::INT64);
    EXPECT_EQ(strings(eval(fn("COALESCE", {a, b, lit(I(0))}), chunk)), (V{"7", "2", "0"}));
    EXPECT_EQ(strings(eval(fn("NULLIF", {b, lit(I(8))}), chunk)), (V{"7", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(fn("CONSTANT_OR_NULL", {lit(S("x")), b}), chunk)), (V{"x", "x", "NULL"}));
    auto msgs = makeChunk({{TypeID::STRING, {N(TypeID::STRING), S("second row failed")}}});
    try {
        eval(fn("ERROR", {expr::column(0, TypeID::STRING)}), msgs);
        FAIL();
    } catch (const RuntimeException& e) {
        EXPECT_STREQ(e.what(), "Runtime error: second row failed");
    }
}

} // namespace

namespace {

// Property check: DOUBLE / FLOAT -> STRING on the GPU equals Value::toString (std::to_chars
// shortest round trip) for random bit patterns, powers of ten and denormals.
TEST_F(CastTest, FloatTextMatchesValueToString) {
    std::mt19937_64 rng(17);
    std::vector<Value> doubles, floats;
    for (int i = 0; i < 20000; i++) {
        uint64_t bits = rng();
        double d;
        std::memcpy(&d, &bits, 8);
        doubles.push_back(D(d));
        uint32_t fb = static_cast<uint32_t>(rng());
        float f;
        std::memcpy(&f, &fb, 4);
        floats.push_back(F<float>(TypeID::FLOAT, f));
    }
    for (int e = -320; e <= 308; e++) {
        doubles.push_back(D(std::pow(10.0, e)));
        doubles.push_back(D(1.5 * std::pow(10.0, e)));
    }
    for (double d : {0.0, -0.0, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.1, 0.2,
             0.3, 1.0 / 3, 2.0 / 3, 123456.789, 1e21, 1e22, 9007199254740993.0, -2.5}) {
        doubles.push_back(D(d));
    }
    for (float f : {0.1f, 1.0f / 3, 1e-45f, 3.4028235e38f, 16777217.0f, 1e7f, 1e8f}) {
        floats.push_back(F<float>(TypeID::FLOAT, f));
    }
    auto check = [&](const std::vector<Value>& values, TypeID type) {
        auto col = toColumn(values, type);
        auto text = toValues(castColumn(col->view(), type, TypeID::STRING)->view(), TypeID::STRING);
        for (size_t i = 0; i < values.size(); i++) {
            ASSERT_EQ(text[i].str(), values[i].toString()) << i;
        }
    };
    check(doubles, TypeID::DOUBLE);
    check(floats, TypeID::FLOAT);
}

// Not run by default: millions of random bit patterns against std::to_chars, and the speed.
//   expression_test --gtest_also_run_disabled_tests --gtest_filter='*DISABLED_FloatTextAtScale'
TEST_F(CastTest, DISABLED_FloatTextAtScale) {
    constexpr size_t N = 2'000'000;
    std::mt19937_64 rng(1234);
    auto run = [&](auto zero, TypeID type) {
        using T = decltype(zero);
        std::vector<Value> values;
        values.reserve(N);
        for (size_t i = 0; i < N; i++) {
            const uint64_t bits = rng();
            T v;
            std::memcpy(&v, &bits, sizeof(T));
            values.push_back(F<T>(type, v));
        }
        auto col = toColumn(values, type);
        double best = 1e30;
        std::unique_ptr<cudf::column> text;
        for (int i = 0; i < 3; i++) {
            gpu::stream().sync();
            const auto start = std::chrono::steady_clock::now();
            text = castColumn(col->view(), type, TypeID::STRING);
            gpu::stream().sync();
            best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count());
        }
        printf("%s: %.2f ns/value\n", LogicalType(type).toString().c_str(), best / static_cast<double>(N));
        auto host = toValues(text->view(), TypeID::STRING);
        for (size_t i = 0; i < N; i++) {
            ASSERT_EQ(host[i].str(), values[i].toString()) << i;
        }
    };
    run(double{}, TypeID::DOUBLE);
    run(float{}, TypeID::FLOAT);
}

} // namespace

namespace {

// DT-02, DT-10, DT-17: INT128, UINT128, timestamp units, UNION.
TEST_F(CastTest, NewerTypes) {
    // Timestamp units: parsing keeps the unit's precision, printing follows Value::toString.
    EXPECT_EQ(cast(S("2020-01-01 01:02:03.123456789"), TypeID::TIMESTAMP_NS), "2020-01-01 01:02:03.123456789");
    EXPECT_EQ(cast(S("2020-01-01 01:02:03.123456789"), TypeID::TIMESTAMP_MS), "2020-01-01 01:02:03.123");
    EXPECT_EQ(cast(S("2020-01-01 01:02:03.5"), TypeID::TIMESTAMP_SEC), "2020-01-01 01:02:03");
    EXPECT_EQ(cast(S("2020-01-01 01:02:03+02:00"), TypeID::TIMESTAMP_TZ), "2019-12-31 23:02:03+00");
    auto ns = expr::cast(lit(S("1969-12-31 23:59:59.999999999")), TypeID::TIMESTAMP_NS);
    EXPECT_EQ(eval1(expr::cast(ns, TypeID::TIMESTAMP)).toString(), "1969-12-31 23:59:59.999999");
    EXPECT_EQ(eval1(expr::cast(ns, TypeID::DATE)).toString(), "1969-12-31");
    EXPECT_EQ(eval1(expr::cast(ns, TypeID::TIMESTAMP_SEC)).toString(), "1969-12-31 23:59:59");
    EXPECT_EQ(cast(F<int32_t>(TypeID::DATE, 1), TypeID::TIMESTAMP_NS), "1970-01-02 00:00:00");
    EXPECT_EQ(eval1(expr::comparison(CmpOp::LT, ns, lit(F<int64_t>(TypeID::TIMESTAMP, 0)))).toString(), "true");
    EXPECT_THROW(cast(F<int64_t>(TypeID::TIMESTAMP, INT64_MAX / 10), TypeID::TIMESTAMP_NS), OverflowException);
    // INT128
    EXPECT_EQ(cast(S("170141183460469231731687303715884105727"), TypeID::INT128).substr(0, 10), "1701411834");
    EXPECT_EQ(cast(I(-5), TypeID::INT128), "-5");
    EXPECT_EQ(cast(Value::fixed(LogicalType(TypeID::INT128), static_cast<__int128>(42)), TypeID::INT32), "42");
    EXPECT_EQ(cast(Value::fixed(LogicalType(TypeID::INT128), static_cast<__int128>(42)), TypeID::DOUBLE), "42.0");
    // UINT128
    EXPECT_EQ(cast(S("340282366920938463463374607431768211455"), TypeID::UINT128),
        "340282366920938463463374607431768211455");
    EXPECT_EQ(cast(I(7), TypeID::UINT128), "7");
    EXPECT_THROW(cast(I(-7), TypeID::UINT128), OverflowException);
    auto big = expr::cast(lit(S("18446744073709551616")), TypeID::UINT128);
    EXPECT_THROW(eval1(expr::cast(big, TypeID::UINT64)), OverflowException);
    EXPECT_EQ(eval1(expr::cast(big, TypeID::DOUBLE)).toString(), "18446744073709551616.0");
    EXPECT_EQ(eval1(expr::comparison(CmpOp::GT, big, expr::cast(lit(I(1)), TypeID::UINT128))).toString(), "true");
    // UNION
    auto u = expr::unionValue("a", lit(I(5)));
    EXPECT_EQ(u->type.toString(), "UNION(a INT64)");
    EXPECT_EQ(eval1(u).toString(), "5");
    EXPECT_EQ(eval1(expr::cast(u, TypeID::STRING)).toString(), "5");
    EXPECT_EQ(eval1(fn("UNION_TAG", {u})).toString(), "a");
    EXPECT_EQ(eval1(fn("UNION_EXTRACT", {u, lit(S("a"))})).toString(), "5");
    std::vector<StructField> members;
    members.emplace_back("b", TypeID::STRING);
    members.emplace_back("a", TypeID::INT64);
    auto wide = LogicalType::unionOf(members);
    auto widened = expr::cast(u, wide);
    EXPECT_EQ(eval1(fn("UNION_TAG", {widened})).toString(), "a");
    EXPECT_EQ(eval1(fn("UNION_EXTRACT", {widened, lit(S("b"))})).isNull(), true);
    EXPECT_EQ(eval1(fn("UNION_EXTRACT", {widened, lit(S("a"))})).toString(), "5");
    EXPECT_EQ(eval1(expr::cast(lit(S("x")), wide)).toString(), "x");
    EXPECT_EQ(eval1(fn("UNION_TAG", {expr::cast(lit(S("x")), wide)})).toString(), "b");
    EXPECT_EQ(eval1(fn("HASH", {expr::unionValue("a", lit(I(1)))})).toString(), "11489440998606276176");
    EXPECT_EQ(parseTypeName("UNION(b STRING, a INT64)"), wide);
    EXPECT_EQ(parseTypeName("TIMESTAMP_NS"), LogicalType(TypeID::TIMESTAMP_NS));
    EXPECT_EQ(parseTypeName("INT128"), LogicalType(TypeID::INT128));
}

// Any scalar is accepted where a STRING parameter is expected, as in the reference.
TEST_F(CastTest, ImplicitTextArguments) {
    EXPECT_EQ(call("LEFT", {I(12345), I(2)}), "12");
    EXPECT_EQ(call("RIGHT", {F<uint64_t>(TypeID::UINT64, 12345), I(3)}), "345");
    EXPECT_EQ(call("UPPER", {I(123)}), "123");
    EXPECT_EQ(call("LEFT", {B(true), I(4)}), "true");
    EXPECT_EQ(call("LEFT", {D(1.34), I(8)}), "1.34");
    EXPECT_EQ(call("MD5", {I(1)}), "c4ca4238a0b923820dcc509a6f75849b");
    EXPECT_EQ(eval1(fn("LEFT", {expr::cast(lit(S("1950-05-14")), TypeID::DATE), lit(I(10))})).toString(), "1950-05-14");
    // Typed overloads still win.
    EXPECT_EQ(call("+", {I(1), I(2)}), "3");
}

} // namespace
