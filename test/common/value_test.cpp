#include <gtest/gtest.h>

#include "creekdb/value.h"

using namespace creekdb;

TEST(ValueTest, Scalars) {
    EXPECT_EQ(Value(true).toString(), "true");
    EXPECT_EQ(Value(int64_t{-42}).toString(), "-42");
    EXPECT_EQ(Value(1.5).toString(), "1.5");
    EXPECT_EQ(Value(2.0).toString(), "2.0");
    EXPECT_EQ(Value(0.1).toString(), "0.1");
    EXPECT_EQ(Value("abc").toString(), "abc");
    EXPECT_EQ(Value::null(TypeID::INT64).toString(), "");
    EXPECT_EQ(Value::fixed(LogicalType::decimal(10, 3), int64_t{-1234}).toString(), "-1.234");
    EXPECT_EQ(Value::fixed(LogicalType::decimal(10, 3), int64_t{5}).toString(), "0.005");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::INTERNAL_ID}, (int64_t{3} << 48) | 17).toString(),
        "3:17");
}

TEST(ValueTest, Temporal) {
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::DATE}, int32_t{0}).toString(), "1970-01-01");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::DATE}, int32_t{19782}).toString(), "2024-02-29");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::DATE}, int32_t{-1}).toString(), "1969-12-31");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::TIMESTAMP}, int64_t{-1}).toString(),
        "1969-12-31 23:59:59.999999");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::TIMESTAMP}, int64_t{1'709'211'909'250'000})
                  .toString(),
        "2024-02-29 13:05:09.25");
    auto interval = Value::nested(TypeID::INTERVAL,
        {Value::fixed(LogicalType{TypeID::INT32}, int32_t{14}),
            Value::fixed(LogicalType{TypeID::INT32}, int32_t{3}), Value(int64_t{14'706'500'000})});
    EXPECT_EQ(interval.toString(), "1 year 2 months 3 days 04:05:06.5");
}

TEST(ValueTest, Nested) {
    auto list = Value::nested(LogicalType::list(TypeID::INT64), {Value(int64_t{1}),
                                                                     Value::null(TypeID::INT64),
                                                                     Value(int64_t{3})});
    EXPECT_EQ(list.toString(), "[1, , 3]");
    std::vector<StructField> fields;
    fields.emplace_back("a", TypeID::INT64);
    fields.emplace_back("b", TypeID::STRING);
    auto s = Value::nested(LogicalType::structOf(fields), {Value(int64_t{1}), Value("x")});
    EXPECT_EQ(s.toString(), "{a: 1, b: x}");
    EXPECT_EQ(s, Value::nested(LogicalType::structOf(fields), {Value(int64_t{1}), Value("x")}));
    EXPECT_NE(s, Value::nested(LogicalType::structOf(fields), {Value(int64_t{2}), Value("x")}));
}

TEST(ValueTest, WideIntegersUnionsAndTimestampUnits) {
    __int128 big = static_cast<__int128>(INT64_MAX) * 1000 + 7;
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::INT128}, big).toString(), "9223372036854775807007");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::INT128}, -big).toString(), "-9223372036854775807007");
    unsigned __int128 ubig = ~static_cast<unsigned __int128>(0);
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::UINT128}, ubig).toString(),
        "340282366920938463463374607431768211455");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::TIMESTAMP_SEC}, int64_t{86400}).toString(),
        "1970-01-02 00:00:00");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::TIMESTAMP_MS}, int64_t{1500}).toString(),
        "1970-01-01 00:00:01.5");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::TIMESTAMP_NS}, int64_t{1'000'000'123}).toString(),
        "1970-01-01 00:00:01.000000123");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::TIMESTAMP_NS}, int64_t{-1}).toString(),
        "1969-12-31 23:59:59.999999999");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::TIMESTAMP_NS}, int64_t{2'500'000'000}).toString(),
        "1970-01-01 00:00:02.5");
    EXPECT_EQ(Value::fixed(LogicalType{TypeID::TIMESTAMP_TZ}, int64_t{0}).toString(),
        "1970-01-01 00:00:00+00");
    std::vector<StructField> members;
    members.emplace_back("a", TypeID::INT64);
    members.emplace_back("b", TypeID::STRING);
    auto u = Value::nested(LogicalType::unionOf(members),
        {Value::fixed(LogicalType{TypeID::UINT8}, uint8_t{1}), Value::null(TypeID::INT64),
            Value("x")});
    EXPECT_EQ(u.toString(), "x");
}
