#include <gtest/gtest.h>

#include "common/cudf_types.h"
#include "creekdb/exception.h"
#include "creekdb/types.h"

using namespace creekdb;

TEST(TypesTest, Names) {
    EXPECT_EQ(LogicalType(TypeID::INT64).toString(), "INT64");
    EXPECT_EQ(LogicalType::list(TypeID::STRING).toString(), "STRING[]");
    EXPECT_EQ(LogicalType::array(TypeID::FLOAT, 3).toString(), "FLOAT[3]");
    EXPECT_EQ(LogicalType::decimal(18, 3).toString(), "DECIMAL(18, 3)");
    EXPECT_EQ(LogicalType::map(TypeID::STRING, TypeID::INT32).toString(), "MAP(STRING, INT32)");
    std::vector<StructField> fields;
    fields.emplace_back("a", TypeID::INT64);
    fields.emplace_back("b", LogicalType::list(TypeID::DATE));
    EXPECT_EQ(LogicalType::structOf(fields).toString(), "STRUCT(a INT64, b DATE[])");
}

TEST(TypesTest, Equality) {
    EXPECT_EQ(LogicalType::list(TypeID::INT64), LogicalType::list(TypeID::INT64));
    EXPECT_NE(LogicalType::list(TypeID::INT64), LogicalType::list(TypeID::INT32));
    EXPECT_NE(LogicalType::array(TypeID::INT64, 2), LogicalType::array(TypeID::INT64, 3));
    EXPECT_NE(LogicalType(TypeID::INT64), LogicalType::list(TypeID::INT64));
    EXPECT_THROW(LogicalType(TypeID::LIST), InternalException);
    EXPECT_THROW(LogicalType::decimal(40, 2), BinderException);
}

TEST(TypesTest, CudfLayout) {
    EXPECT_EQ(toCudfType(TypeID::DATE).id(), cudf::type_id::TIMESTAMP_DAYS);
    EXPECT_EQ(toCudfType(TypeID::TIMESTAMP).id(), cudf::type_id::TIMESTAMP_MICROSECONDS);
    EXPECT_EQ(toCudfType(LogicalType::decimal(30, 4)).id(), cudf::type_id::DECIMAL128);
    EXPECT_EQ(toCudfType(LogicalType::decimal(30, 4)).scale(), -4);
    EXPECT_EQ(toCudfType(LogicalType::node({})).id(), cudf::type_id::STRUCT);
    EXPECT_EQ(LogicalType::node({}).fields()[0].name, "_ID");
}

TEST(TypesTest, WideIntegersUnionsAndTimestampUnits) {
    EXPECT_EQ(LogicalType(TypeID::INT128).toString(), "INT128");
    EXPECT_TRUE(LogicalType(TypeID::UINT128).isInteger());
    EXPECT_TRUE(LogicalType(TypeID::TIMESTAMP_NS).isTimestamp());
    EXPECT_FALSE(LogicalType(TypeID::DATE).isTimestamp());
    std::vector<StructField> members;
    members.emplace_back("a", TypeID::INT64);
    members.emplace_back("b", TypeID::STRING);
    auto u = LogicalType::unionOf(members);
    EXPECT_EQ(u.toString(), "UNION(a INT64, b STRING)");
    EXPECT_EQ(u.fields().size(), 2u);
    EXPECT_THROW(LogicalType::unionOf({}), BinderException);
    EXPECT_EQ(toCudfType(TypeID::INT128).id(), cudf::type_id::DECIMAL128);
    EXPECT_EQ(toCudfType(TypeID::UINT128).id(), cudf::type_id::STRUCT);
    EXPECT_EQ(toCudfType(u).id(), cudf::type_id::STRUCT);
    EXPECT_EQ(toCudfType(TypeID::TIMESTAMP_NS).id(), cudf::type_id::TIMESTAMP_NANOSECONDS);
    EXPECT_EQ(toCudfType(TypeID::TIMESTAMP_SEC).id(), cudf::type_id::TIMESTAMP_SECONDS);
    EXPECT_EQ(toCudfType(TypeID::TIMESTAMP_TZ).id(), cudf::type_id::TIMESTAMP_MICROSECONDS);
}
