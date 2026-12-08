#include <gtest/gtest.h>

#include "common/datetime.h"
#include "storage/text_parse.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

struct Parsed {
    std::vector<Value> values;
    std::vector<bool> errors;
};

Parsed parseAll(const std::vector<Value>& texts, const LogicalType& type) {
    initGpu();
    auto col = valuesToColumn(texts, TypeID::STRING);
    auto r = parseText(cudf::strings_column_view(col->view()), type);
    Parsed p;
    p.values = columnToValues(r.column->view(), type);
    for (auto& e : columnToValues(r.errors->view(), TypeID::BOOL)) {
        p.errors.push_back(e.get<uint8_t>() != 0);
    }
    return p;
}

Value ts(int64_t days, int64_t h, int64_t m, int64_t s, int64_t us = 0) {
    return Value::fixed(LogicalType(TypeID::TIMESTAMP),
        days * datetime::MICROS_PER_DAY + ((h * 60 + m) * 60 + s) * datetime::MICROS_PER_SECOND + us);
}

Value interval(int32_t months, int32_t days, int64_t micros) {
    return Value::nested(LogicalType(TypeID::INTERVAL),
        {Value::fixed(LogicalType(TypeID::INT32), months),
            Value::fixed(LogicalType(TypeID::INT32), days),
            Value::fixed(LogicalType(TypeID::INT64), micros)});
}

} // namespace

TEST(TextParseTest, Integers) {
    auto p = parseAll({str("42"), str(" -7 "), str("+3"), str("9223372036854775807"),
                          str("9223372036854775808"), str("1.5"), str(""), Value::null(TypeID::STRING)},
        TypeID::INT64);
    EXPECT_EQ(p.values[0], i64(42));
    EXPECT_EQ(p.values[1], i64(-7));
    EXPECT_EQ(p.values[2], i64(3));
    EXPECT_EQ(p.values[3], i64(INT64_MAX));
    EXPECT_TRUE(p.errors[4]);
    EXPECT_TRUE(p.errors[5]);
    EXPECT_TRUE(p.errors[6]);
    EXPECT_FALSE(p.errors[7]);
    EXPECT_TRUE(p.values[7].isNull());
    auto u = parseAll({str("255"), str("256"), str("-1")}, TypeID::UINT8);
    EXPECT_EQ(u.values[0], Value::fixed(LogicalType(TypeID::UINT8), uint8_t{255}));
    EXPECT_TRUE(u.errors[1]);
    EXPECT_TRUE(u.errors[2]);
    auto big = parseAll({str("18446744073709551615")}, TypeID::UINT64);
    EXPECT_EQ(big.values[0].get<uint64_t>(), UINT64_MAX);
}

TEST(TextParseTest, FloatsDecimalsBools) {
    auto d = parseAll({str("5.1"), str("-0.25e2"), str("1e-5"), str("nan"), str("-inf"), str("x"),
                          str("1.731")},
        TypeID::DOUBLE);
    EXPECT_EQ(d.values[0].get<double>(), 5.1);
    EXPECT_EQ(d.values[1].get<double>(), -25.0);
    EXPECT_EQ(d.values[2].get<double>(), 1e-5);
    EXPECT_TRUE(std::isnan(d.values[3].get<double>()));
    EXPECT_EQ(d.values[4].get<double>(), -INFINITY);
    EXPECT_TRUE(d.errors[5]);
    EXPECT_EQ(d.values[6].get<double>(), 1.731);
    auto f = parseAll({str("1.30")}, TypeID::FLOAT);
    EXPECT_EQ(f.values[0].get<float>(), 1.30f);
    auto dec = parseAll({str("12.345"), str("-0.5"), str("1234567")},
        LogicalType::decimal(8, 2));
    EXPECT_EQ(dec.values[0].get<int64_t>(), 1235); // rounded half up
    EXPECT_EQ(dec.values[1].get<int64_t>(), -50);
    EXPECT_TRUE(dec.errors[2]); // 7 integer digits > 6
    auto b = parseAll({str("True"), str("false"), str("yes")}, TypeID::BOOL);
    EXPECT_EQ(b.values[0], Value(true));
    EXPECT_EQ(b.values[1], Value(false));
    EXPECT_TRUE(b.errors[2]);
}

TEST(TextParseTest, DatesAndTimestamps) {
    auto d = parseAll({str("1900-01-01"), str("1950-7-23"), str("2024-02-29"), str("2023-02-29"),
                          str("2024/03/01")},
        TypeID::DATE);
    EXPECT_EQ(d.values[0].get<int32_t>(), datetime::daysFromCivil(1900, 1, 1));
    EXPECT_EQ(d.values[1].get<int32_t>(), datetime::daysFromCivil(1950, 7, 23));
    EXPECT_EQ(d.values[2].get<int32_t>(), datetime::daysFromCivil(2024, 2, 29));
    EXPECT_TRUE(d.errors[3]);
    EXPECT_EQ(d.values[4].get<int32_t>(), datetime::daysFromCivil(2024, 3, 1));
    // The tinysnb registerTime formats.
    auto t = parseAll({str("2011-08-20 11:25:30Z+00:00"), str("2008-11-03 13:25:30.000526-02:00"),
                          str("1911-08-20 02:32:21"), str("2031-11-30 12:25:30Z"),
                          str("1976-12-23 11:21:42Z+06:40"), str("1972-07-31 13:22:30.678559"),
                          str("2011-08-20"), str("2011-08-20T01:02")},
        TypeID::TIMESTAMP);
    auto day = [](int y, int m, int dd) { return datetime::daysFromCivil(y, m, dd); };
    EXPECT_EQ(t.values[0], ts(day(2011, 8, 20), 11, 25, 30));
    EXPECT_EQ(t.values[1], ts(day(2008, 11, 3), 15, 25, 30, 526));
    EXPECT_EQ(t.values[2], ts(day(1911, 8, 20), 2, 32, 21));
    EXPECT_EQ(t.values[3], ts(day(2031, 11, 30), 12, 25, 30));
    EXPECT_EQ(t.values[4], ts(day(1976, 12, 23), 4, 41, 42));
    EXPECT_EQ(t.values[5], ts(day(1972, 7, 31), 13, 22, 30, 678559));
    EXPECT_EQ(t.values[6], ts(day(2011, 8, 20), 0, 0, 0));
    EXPECT_EQ(t.values[7], ts(day(2011, 8, 20), 1, 2, 0));
}

TEST(TextParseTest, Intervals) {
    constexpr int64_t S = datetime::MICROS_PER_SECOND;
    auto p = parseAll({str("3 years 2 days 13 hours 2 minutes"),
                          str("10 years 5 months 13 hours 24 us"),
                          str("48 hours 24 minutes 11 seconds"), str("18 minutes 24 milliseconds"),
                          str("2 years 4 hours 22 us 34 minutes"), str("3 years 2 days 13:02:00"),
                          str("10 days"), str("5 parsecs")},
        TypeID::INTERVAL);
    EXPECT_EQ(p.values[0], interval(36, 2, (13 * 3600 + 2 * 60) * S));
    EXPECT_EQ(p.values[1], interval(125, 0, 13 * 3600 * S + 24));
    EXPECT_EQ(p.values[2], interval(0, 0, (48 * 3600 + 24 * 60 + 11) * S));
    EXPECT_EQ(p.values[3], interval(0, 0, 18 * 60 * S + 24000));
    EXPECT_EQ(p.values[4], interval(24, 0, (4 * 3600 + 34 * 60) * S + 22));
    EXPECT_EQ(p.values[5], interval(36, 2, (13 * 3600 + 2 * 60) * S));
    EXPECT_EQ(p.values[6], interval(0, 10, 0));
    EXPECT_TRUE(p.errors[7]);
}

TEST(TextParseTest, UuidAndBlob) {
    auto u = parseAll({str("A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11"),
                          str("{a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a12}"),
                          str("a0eebc999c0b4ef8bb6d6bb9bd380a13"),
                          str("a0ee-bc99-9c0b-4ef8-bb6d-6bb9-bd38-0a14"), str("xyz")},
        TypeID::UUID);
    EXPECT_EQ(u.values[0].str(), "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11");
    EXPECT_EQ(u.values[1].str(), "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a12");
    EXPECT_EQ(u.values[2].str(), "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a13");
    EXPECT_EQ(u.values[3].str(), "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a14");
    EXPECT_TRUE(u.errors[4]);
    auto b = parseAll({str("\\xAA\\xABinteresting\\x0B"), str("plain")}, TypeID::BLOB);
    EXPECT_EQ(b.values[0].str(), std::string("\xAA\xABinteresting\x0B"));
    EXPECT_EQ(b.values[1].str(), "plain");
}

TEST(TextParseTest, ListsArraysStructsMaps) {
    auto l = parseAll({str("[10,5]"), str("[]"), str("[1, null, 3]"), str("[1,,2]"), str("[x]"),
                          str("1,2")},
        LogicalType::list(TypeID::INT64));
    EXPECT_EQ(l.values[0].children(), (std::vector<Value>{i64(10), i64(5)}));
    EXPECT_TRUE(l.values[1].children().empty());
    EXPECT_FALSE(l.values[1].isNull());
    EXPECT_TRUE(l.values[2].children()[1].isNull());
    EXPECT_TRUE(l.values[3].children()[1].isNull());
    EXPECT_TRUE(l.errors[4]);
    EXPECT_TRUE(l.errors[5]);
    auto nested = parseAll({str("[[10,8],[6,7,8]]"), str("[[7],[10],[6,7]]")},
        LogicalType::list(LogicalType::list(TypeID::INT64)));
    EXPECT_EQ(nested.values[0].children()[1].children().size(), 3u);
    EXPECT_EQ(nested.values[1].children()[2].children()[1], i64(7));
    auto strs = parseAll({str("[Aida]"), str("[Carmen,Fred]"), str("['toronto', 'montr,eal']"),
                             str("[\"vanco,uver north area\"]")},
        LogicalType::list(TypeID::STRING));
    EXPECT_EQ(strs.values[1].children()[1], str("Fred"));
    // Quotes protect the comma and stay part of the value, as in Kuzu.
    EXPECT_EQ(strs.values[2].children()[1], str("'montr,eal'"));
    EXPECT_EQ(strs.values[3].children()[0], str("\"vanco,uver north area\""));
    auto arr = parseAll({str("[96,54,86,92]"), str("[1,2]")}, LogicalType::array(TypeID::INT64, 4));
    EXPECT_EQ(arr.values[0].children().size(), 4u);
    EXPECT_TRUE(arr.errors[1]);

    auto stock = LogicalType::structOf(
        {StructField("price", LogicalType::list(TypeID::INT64)), StructField("volume", TypeID::INT64)});
    auto state = LogicalType::structOf({StructField("revenue", TypeID::INT16),
        StructField("location", LogicalType::list(TypeID::STRING)), StructField("stock", stock)});
    auto s = parseAll(
        {str("{'revenue': 138, location: ['toronto', 'montr,eal'], stock: {price: [96, 56], volume: 1000}}"),
            str("{revenue: 152, location: [\"vanco,uver north area\"], stock: {'price': [15, 78, 671], 'volume': 432}}"),
            str("{}"), str("{nope: 1}")},
        state);
    EXPECT_EQ(s.values[0].children()[0], Value::fixed(LogicalType(TypeID::INT16), int16_t{138}));
    EXPECT_EQ(s.values[0].children()[1].children()[1], str("'montr,eal'"));
    EXPECT_EQ(s.values[0].children()[2].children()[1], i64(1000));
    EXPECT_EQ(s.values[1].children()[2].children()[0].children()[2], i64(671));
    EXPECT_FALSE(s.values[2].isNull());
    EXPECT_TRUE(s.values[2].children()[0].isNull());
    EXPECT_TRUE(s.errors[3]);

    auto m = parseAll({str("{a=b}"), str("{c=d, e=f, 1=2}"), str("{}"), str("{audience1= 52,audience53= 42}")},
        LogicalType::map(TypeID::STRING, TypeID::STRING));
    EXPECT_EQ(m.values[0].children()[0].children()[0], str("a"));
    EXPECT_EQ(m.values[1].children()[2].children()[1], str("2"));
    EXPECT_TRUE(m.values[2].children().empty());
    EXPECT_EQ(m.values[3].children()[1].children()[1], str("42"));
}

TEST(TextParseTest, NewTypes) {
    auto i = parseAll({str("1844674407370955161811111111"), str("-1844674407370955161511"),
                          str("-170141183460469231731687303715884105728"),
                          str("170141183460469231731687303715884105728")},
        TypeID::INT128);
    EXPECT_EQ(i.values[0].toString(), "1844674407370955161811111111");
    EXPECT_EQ(i.values[1].toString(), "-1844674407370955161511");
    EXPECT_EQ(i.values[2].toString(), "-170141183460469231731687303715884105728");
    EXPECT_TRUE(i.errors[3]);
    auto u = parseAll({str("340282366920938463463374607431768211455"), str("-1")}, TypeID::UINT128);
    EXPECT_EQ(u.values[0].get<unsigned __int128>(), ~static_cast<unsigned __int128>(0));
    EXPECT_TRUE(u.errors[1]);
    auto ns = parseAll({str("2011-08-20 11:25:30.1234567")}, TypeID::TIMESTAMP_NS);
    auto day = datetime::daysFromCivil(2011, 8, 20);
    EXPECT_EQ(ns.values[0].get<int64_t>(),
        ((day * 86400 + 11 * 3600 + 25 * 60 + 30) * int64_t{1000000000}) + 123456700);
    auto ms = parseAll({str("2011-08-20 11:25:30.1234567")}, TypeID::TIMESTAMP_MS);
    EXPECT_EQ(ms.values[0].get<int64_t>(), (day * 86400 + 11 * 3600 + 25 * 60 + 30) * 1000 + 123);
    auto sec = parseAll({str("1969-12-31 23:59:59.5")}, TypeID::TIMESTAMP_SEC);
    EXPECT_EQ(sec.values[0].get<int64_t>(), -1); // floored
    auto tz = parseAll({str("2018-11-13 11:33:11.1234567-02")}, TypeID::TIMESTAMP_TZ);
    EXPECT_EQ(tz.values[0].toString().substr(0, 19), "2018-11-13 13:33:11");
    auto unionType = LogicalType::unionOf({StructField("firstmet", TypeID::DATE),
        StructField("type", TypeID::INT16), StructField("comment", TypeID::STRING)});
    auto un = parseAll({str("1"), str("2020-10-10"), str("nice weather"), Value::null(TypeID::STRING)},
        unionType);
    EXPECT_EQ(un.values[0].children()[0].get<uint8_t>(), 1); // INT16
    EXPECT_EQ(un.values[0].toString(), "1");
    EXPECT_EQ(un.values[1].children()[0].get<uint8_t>(), 0); // DATE
    EXPECT_EQ(un.values[2].children()[0].get<uint8_t>(), 2); // STRING
    EXPECT_EQ(un.values[2].toString(), "nice weather");
    EXPECT_TRUE(un.values[3].isNull());
}

TEST(TextParseTest, UnionMemberOrder) {
    auto t = LogicalType::unionOf({StructField("credit", TypeID::BOOL),
        StructField("grade1", TypeID::DOUBLE), StructField("grade2", TypeID::INT64)});
    auto p = parseAll({str("true"), str("8.989"), str("254")}, t);
    EXPECT_EQ(p.values[0].children()[0].get<uint8_t>(), 0);
    EXPECT_EQ(p.values[1].children()[0].get<uint8_t>(), 1);
    EXPECT_EQ(p.values[2].children()[0].get<uint8_t>(), 1); // the reference picks grade1 too
    EXPECT_EQ(p.values[2].children()[2].get<double>(), 254.0);
}

TEST(TextParseTest, MapDuplicateKeys) {
    auto m = parseAll({str("{dan=52,carol=42,dan=53}"), str("{a=1, b=2}"), Value::null(TypeID::STRING)},
        LogicalType::map(TypeID::STRING, TypeID::INT64));
    EXPECT_TRUE(m.errors[0]);
    EXPECT_FALSE(m.errors[1]);
    EXPECT_FALSE(m.errors[2]);
}
