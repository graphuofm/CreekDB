#include <gtest/gtest.h>

#include <cudf/copying.hpp>

#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class ValueConversionTest : public ExprTest {
protected:
    void roundTrip(const LogicalType& type, const std::vector<Value>& values) {
        auto column = toColumn(values, type);
        EXPECT_EQ(column->size(), static_cast<cudf::size_type>(values.size()));
        auto back = toValues(column->view(), type);
        ASSERT_EQ(back.size(), values.size());
        for (size_t i = 0; i < values.size(); i++) {
            EXPECT_EQ(back[i].isNull(), values[i].isNull()) << type.toString() << " row " << i;
            EXPECT_EQ(back[i].toString(), values[i].toString()) << type.toString() << " row " << i;
            if (!values[i].isNull()) {
                EXPECT_EQ(back[i].type(), type);
            }
        }
        // Sliced view: offsets are honoured.
        if (values.size() >= 3) {
            auto sliced = cudf::slice(column->view(), {1, static_cast<int>(values.size())}).front();
            auto part = toValues(sliced, type);
            for (size_t i = 1; i < values.size(); i++) {
                EXPECT_EQ(part[i - 1].toString(), values[i].toString()) << "sliced row " << i;
                EXPECT_EQ(part[i - 1].isNull(), values[i].isNull());
            }
        }
    }
};

TEST_F(ValueConversionTest, Scalars) {
    roundTrip(TypeID::INT64, {I(1), N(TypeID::INT64), I(-5), I(INT64_MIN)});
    roundTrip(TypeID::INT8, {F<int8_t>(TypeID::INT8, -3), N(TypeID::INT8), F<int8_t>(TypeID::INT8, 7)});
    roundTrip(TypeID::UINT32, {F<uint32_t>(TypeID::UINT32, 4000000000u), N()});
    roundTrip(TypeID::DOUBLE, {D(1.5), D(-0.25), N()});
    roundTrip(TypeID::FLOAT, {F<float>(TypeID::FLOAT, 2.5f), N(), F<float>(TypeID::FLOAT, 1.0f)});
    roundTrip(TypeID::BOOL, {B(true), N(), B(false)});
    roundTrip(TypeID::STRING, {S("abc"), N(), S(""), S("héllo")});
    roundTrip(TypeID::DATE, {F<int32_t>(TypeID::DATE, 18262), N(), F<int32_t>(TypeID::DATE, -1)});
    roundTrip(TypeID::TIMESTAMP, {F<int64_t>(TypeID::TIMESTAMP, 1'500'000), N()});
    roundTrip(TypeID::INTERNAL_ID, {F<int64_t>(TypeID::INTERNAL_ID, (int64_t{3} << 48) | 7)});
    roundTrip(LogicalType::decimal(5, 2), {Value::fixed(LogicalType::decimal(5, 2), int64_t{150}),
                                              N(), Value::fixed(LogicalType::decimal(5, 2), int64_t{-7})});
    roundTrip(LogicalType::decimal(30, 3),
        {Value::fixed(LogicalType::decimal(30, 3), static_cast<__int128>(123456789) * 1000000000)});
}

TEST_F(ValueConversionTest, Nested) {
    auto list = LogicalType::list(TypeID::INT64);
    roundTrip(list, {L(TypeID::INT64, {I(1), I(2)}), N(), L(TypeID::INT64, {}),
                        L(TypeID::INT64, {N(TypeID::INT64), I(3)})});
    auto nested = LogicalType::list(list);
    roundTrip(nested, {Value::nested(nested, {L(TypeID::INT64, {I(1)}), N(), L(TypeID::INT64, {})}),
                          N(), Value::nested(nested, {})});
    std::vector<StructField> fields;
    fields.emplace_back("a", TypeID::INT64);
    fields.emplace_back("b", TypeID::STRING);
    auto st = LogicalType::structOf(fields);
    roundTrip(st, {Value::nested(st, {I(1), S("x")}), N(), Value::nested(st, {N(), S("y")})});
    auto map = LogicalType::map(TypeID::STRING, TypeID::INT64);
    auto entry = map.childType();
    roundTrip(map, {Value::nested(map, {Value::nested(entry, {S("k"), I(1)}),
                                           Value::nested(entry, {S("j"), N()})}),
                       N(), Value::nested(map, {})});
    auto interval = LogicalType(TypeID::INTERVAL);
    roundTrip(interval,
        {Value::nested(interval, {F<int32_t>(TypeID::INT32, 14), F<int32_t>(TypeID::INT32, 3),
                                     I(4'000'000)}),
            N()});
    auto period = LogicalType(TypeID::PERIOD);
    roundTrip(period, {Value::nested(period, {F<int64_t>(TypeID::TIMESTAMP, 0),
                                                 F<int64_t>(TypeID::TIMESTAMP, INT64_MAX)})});
    auto array = LogicalType::array(TypeID::FLOAT, 2);
    roundTrip(array, {Value::nested(array, {F<float>(TypeID::FLOAT, 1.f), F<float>(TypeID::FLOAT, 2.f)}), N()});
}

TEST_F(ValueConversionTest, ConstantAndNullColumns) {
    auto c = makeConstantColumn(S("ab"), TypeID::STRING, 3);
    EXPECT_EQ(strings(toValues(c->view(), TypeID::STRING)), (std::vector<std::string>{"ab", "ab", "ab"}));
    auto l = makeConstantColumn(L(TypeID::INT64, {I(1), I(2)}), LogicalType::list(TypeID::INT64), 2);
    EXPECT_EQ(strings(toValues(l->view(), LogicalType::list(TypeID::INT64))),
        (std::vector<std::string>{"[1, 2]", "[1, 2]"}));
    auto n = makeNullColumn(TypeID::DATE, 2);
    EXPECT_EQ(n->null_count(), 2);
    auto any = makeNullColumn(LogicalType(), 4);
    EXPECT_EQ(toValues(any->view(), LogicalType()).size(), 4u);
}

} // namespace
