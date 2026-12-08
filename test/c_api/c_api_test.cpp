#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "c_api/c_api_handles.h"
#include "creekdb/creekdb_c.h"
#include "creekdb/version.h"

namespace {

// Owning wrappers so that failed assertions do not leak.
struct Free {
    void operator()(void* p) const { creekdb_free(p); }
};
using CString = std::unique_ptr<char, Free>;
struct ResultDeleter {
    void operator()(creekdb_query_result* r) const { creekdb_query_result_destroy(r); }
};
using Result = std::unique_ptr<creekdb_query_result, ResultDeleter>;
struct ValueDeleter {
    void operator()(creekdb_value* v) const { creekdb_value_destroy(v); }
};
using ValuePtr = std::unique_ptr<creekdb_value, ValueDeleter>;
struct TypeDeleter {
    void operator()(creekdb_logical_type* t) const { creekdb_logical_type_destroy(t); }
};
using TypePtr = std::unique_ptr<creekdb_logical_type, TypeDeleter>;

std::string take(char* s) {
    CString owned(s);
    return s == nullptr ? std::string("<null>") : std::string(s);
}

class CApiTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        creekdb_system_config config = creekdb_default_system_config();
        config.gpu_memory_limit = uint64_t{1} << 30;
        char* error = nullptr;
        ASSERT_EQ(creekdb_database_open(nullptr, &config, &db_, &error), CREEKDB_SUCCESS) << take(error);
        ASSERT_EQ(creekdb_connection_open(db_, &conn_), CREEKDB_SUCCESS);
        for (const char* q : {
                 "CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, tags STRING[], "
                 "born DATE, info STRUCT(city STRING, zip INT64))",
                 "CREATE REL TABLE Knows(FROM Person TO Person, since INT64)",
                 "CREATE (:Person {id: 1, name: 'Alice', age: 30, tags: ['a', 'b'], born: date('1994-05-06'), "
                 "info: {city: 'Paris', zip: 75001}})",
                 "CREATE (:Person {id: 2, name: 'Bob', age: 25, tags: ['c'], born: date('1999-01-02'), "
                 "info: {city: 'Rome', zip: 100}})",
                 "MATCH (a:Person {id: 1}), (b:Person {id: 2}) CREATE (a)-[:Knows {since: 2020}]->(b)"}) {
            creekdb_query_result* r = nullptr;
            ASSERT_EQ(creekdb_connection_query(conn_, q, &r), CREEKDB_SUCCESS) << q << ": " << creekdb_get_last_error();
            creekdb_query_result_destroy(r);
        }
    }
    static void TearDownTestSuite() {
        creekdb_connection_close(conn_);
        creekdb_database_close(db_);
        conn_ = nullptr;
        db_ = nullptr;
    }

    static Result query(const char* text) {
        creekdb_query_result* r = nullptr;
        const creekdb_state state = creekdb_connection_query(conn_, text, &r);
        EXPECT_EQ(state, CREEKDB_SUCCESS) << text << ": " << creekdb_get_last_error();
        return Result(r);
    }
    // The first column of a query's rows as text.
    static std::vector<std::string> column(const char* text) {
        Result r = query(text);
        std::vector<std::string> out;
        for (uint64_t i = 0; r && i < creekdb_query_result_get_num_rows(r.get()); ++i) {
            creekdb_value* v = nullptr;
            EXPECT_EQ(creekdb_query_result_get_value(r.get(), i, 0, &v), CREEKDB_SUCCESS);
            char* s = creekdb_value_to_string(v);
            out.emplace_back(s);
            creekdb_free(s);
            creekdb_value_destroy(v);
        }
        return out;
    }
    // The single value of a one-row, one-column query.
    static ValuePtr scalar(const char* text) {
        Result r = query(text);
        creekdb_value* v = nullptr;
        EXPECT_EQ(creekdb_query_result_get_value(r.get(), 0, 0, &v), CREEKDB_SUCCESS) << creekdb_get_last_error();
        return ValuePtr(v);
    }

    static creekdb_database* db_;
    static creekdb_connection* conn_;
};

creekdb_database* CApiTest::db_ = nullptr;
creekdb_connection* CApiTest::conn_ = nullptr;

TEST_F(CApiTest, VersionAndConfig) {
    EXPECT_STREQ(creekdb_get_version(), CREEKDB_VERSION);
    const creekdb_system_config c = creekdb_default_system_config();
    EXPECT_EQ(c.struct_size, sizeof(creekdb_system_config));
    EXPECT_EQ(c.gpu_memory_limit, 0u);
    EXPECT_FALSE(c.read_only);
}

TEST_F(CApiTest, OpenFailureReportsError) {
    creekdb_database* db = nullptr;
    char* error = nullptr;
    EXPECT_EQ(creekdb_database_open("/proc/version/not-a-directory", nullptr, &db, &error), CREEKDB_ERROR);
    EXPECT_EQ(db, nullptr);
    ASSERT_NE(error, nullptr);
    EXPECT_GT(std::strlen(error), 0u);
    creekdb_free(error);
    EXPECT_EQ(creekdb_database_open(nullptr, nullptr, nullptr, nullptr), CREEKDB_ERROR);
}

TEST_F(CApiTest, QueryShapeAndCursor) {
    Result r = query("MATCH (p:Person) RETURN p.id AS id, p.name AS name ORDER BY id");
    EXPECT_TRUE(creekdb_query_result_is_success(r.get()));
    EXPECT_EQ(take(creekdb_query_result_get_error_message(r.get())), "");
    ASSERT_EQ(creekdb_query_result_get_num_columns(r.get()), 2u);
    ASSERT_EQ(creekdb_query_result_get_num_rows(r.get()), 2u);
    char* name = nullptr;
    ASSERT_EQ(creekdb_query_result_get_column_name(r.get(), 1, &name), CREEKDB_SUCCESS);
    EXPECT_EQ(take(name), "name");
    creekdb_logical_type* type = nullptr;
    ASSERT_EQ(creekdb_query_result_get_column_type(r.get(), 0, &type), CREEKDB_SUCCESS);
    EXPECT_EQ(creekdb_logical_type_get_id(type), CREEKDB_TYPE_INT64);
    creekdb_logical_type_destroy(type);
    EXPECT_EQ(creekdb_query_result_get_column_name(r.get(), 2, &name), CREEKDB_ERROR);
    EXPECT_NE(std::string(creekdb_get_last_error()).find("out of range"), std::string::npos);
    EXPECT_GE(creekdb_query_result_get_compile_time_ms(r.get()), 0.0);
    EXPECT_GE(creekdb_query_result_get_execution_time_ms(r.get()), 0.0);
    EXPECT_EQ(take(creekdb_query_result_to_string(r.get())), "1|Alice\n2|Bob");

    std::vector<std::string> rows;
    while (creekdb_query_result_has_next(r.get())) {
        creekdb_flat_tuple* t = nullptr;
        ASSERT_EQ(creekdb_query_result_get_next(r.get(), &t), CREEKDB_SUCCESS);
        EXPECT_EQ(creekdb_flat_tuple_get_num_values(t), 2u);
        rows.push_back(take(creekdb_flat_tuple_to_string(t)));
        creekdb_value* v = nullptr;
        EXPECT_EQ(creekdb_flat_tuple_get_value(t, 5, &v), CREEKDB_ERROR);
        creekdb_flat_tuple_destroy(t);
    }
    EXPECT_EQ(rows, (std::vector<std::string>{"1|Alice", "2|Bob"}));
    creekdb_flat_tuple* t = nullptr;
    EXPECT_EQ(creekdb_query_result_get_next(r.get(), &t), CREEKDB_ERROR);
    creekdb_query_result_reset_iterator(r.get());
    EXPECT_TRUE(creekdb_query_result_has_next(r.get()));
    creekdb_value* v = nullptr;
    EXPECT_EQ(creekdb_query_result_get_value(r.get(), 2, 0, &v), CREEKDB_ERROR);
}

TEST_F(CApiTest, FailedQueryStillReturnsResult) {
    creekdb_query_result* r = nullptr;
    EXPECT_EQ(creekdb_connection_query(conn_, "MATCH (p:Person) RETURN q", &r), CREEKDB_ERROR);
    ASSERT_NE(r, nullptr);
    EXPECT_FALSE(creekdb_query_result_is_success(r));
    const std::string message = take(creekdb_query_result_get_error_message(r));
    EXPECT_NE(message.find("q"), std::string::npos);
    EXPECT_EQ(message, creekdb_get_last_error());
    creekdb_query_result_destroy(r);
    r = nullptr;
    EXPECT_EQ(creekdb_connection_query(conn_, "MATCH (p RETURN p", &r), CREEKDB_ERROR);
    EXPECT_NE(take(creekdb_query_result_get_error_message(r)).find("Parser error"), std::string::npos);
    creekdb_query_result_destroy(r);
}

TEST_F(CApiTest, SeveralStatements) {
    creekdb_query_result* first = nullptr;
    ASSERT_EQ(creekdb_connection_query(conn_, "RETURN 1 AS a; RETURN 'two' AS b", &first), CREEKDB_SUCCESS);
    ASSERT_TRUE(creekdb_query_result_has_next_query_result(first));
    creekdb_query_result* second = nullptr;
    ASSERT_EQ(creekdb_query_result_get_next_query_result(first, &second), CREEKDB_SUCCESS);
    creekdb_query_result_destroy(first); // the second handle stays valid
    EXPECT_EQ(take(creekdb_query_result_to_string(second)), "two");
    EXPECT_FALSE(creekdb_query_result_has_next_query_result(second));
    creekdb_query_result* none = nullptr;
    EXPECT_EQ(creekdb_query_result_get_next_query_result(second, &none), CREEKDB_ERROR);
    creekdb_query_result_destroy(second);
    // A failing later statement makes the call fail; the first result is still there.
    creekdb_query_result* r = nullptr;
    EXPECT_EQ(creekdb_connection_query(conn_, "RETURN 1; RETURN nope", &r), CREEKDB_ERROR);
    ASSERT_NE(r, nullptr);
    EXPECT_TRUE(creekdb_query_result_is_success(r));
    creekdb_query_result_destroy(r);
}

TEST_F(CApiTest, ScalarValues) {
    bool b = false;
    ASSERT_EQ(creekdb_value_get_bool(scalar("RETURN true").get(), &b), CREEKDB_SUCCESS);
    EXPECT_TRUE(b);

    ValuePtr i8 = scalar("RETURN CAST(7 AS INT8)");
    EXPECT_EQ(creekdb_value_get_type_id(i8.get()), CREEKDB_TYPE_INT8);
    int64_t i64 = 0;
    ASSERT_EQ(creekdb_value_get_int64(i8.get(), &i64), CREEKDB_SUCCESS); // widening
    EXPECT_EQ(i64, 7);
    ValuePtr big = scalar("RETURN 300");
    int8_t small = 0;
    EXPECT_EQ(creekdb_value_get_int8(big.get(), &small), CREEKDB_ERROR); // does not fit
    uint32_t u32 = 0;
    ASSERT_EQ(creekdb_value_get_uint32(big.get(), &u32), CREEKDB_SUCCESS);
    EXPECT_EQ(u32, 300u);
    uint64_t u64 = 0;
    EXPECT_EQ(creekdb_value_get_uint64(scalar("RETURN -1").get(), &u64), CREEKDB_ERROR);

    double d = 0;
    ASSERT_EQ(creekdb_value_get_double(scalar("RETURN 2.5").get(), &d), CREEKDB_SUCCESS);
    EXPECT_EQ(d, 2.5);
    float f = 0;
    ASSERT_EQ(creekdb_value_get_float(scalar("RETURN CAST(1.25 AS FLOAT)").get(), &f), CREEKDB_SUCCESS);
    EXPECT_EQ(f, 1.25f);
    ValuePtr dec = scalar("RETURN CAST('3.50' AS DECIMAL(10, 2))");
    char* decText = nullptr;
    ASSERT_EQ(creekdb_value_get_decimal_string(dec.get(), &decText), CREEKDB_SUCCESS);
    EXPECT_EQ(take(decText), "3.50");
    ASSERT_EQ(creekdb_value_get_double(dec.get(), &d), CREEKDB_SUCCESS);
    EXPECT_EQ(d, 3.5);

    char* s = nullptr;
    ASSERT_EQ(creekdb_value_get_string(scalar("RETURN 'héllo'").get(), &s), CREEKDB_SUCCESS);
    EXPECT_EQ(take(s), "héllo");
    EXPECT_EQ(creekdb_value_get_string(big.get(), &s), CREEKDB_ERROR);
    EXPECT_NE(std::string(creekdb_get_last_error()).find("cannot read a INT64 value as STRING"), std::string::npos);

    int32_t days = 0;
    ASSERT_EQ(creekdb_value_get_date(scalar("RETURN date('1970-01-11')").get(), &days), CREEKDB_SUCCESS);
    EXPECT_EQ(days, 10);
    int64_t micros = 0;
    ASSERT_EQ(creekdb_value_get_timestamp(scalar("RETURN timestamp('1970-01-01 00:00:01.5')").get(), &micros),
              CREEKDB_SUCCESS);
    EXPECT_EQ(micros, 1500000);
    creekdb_interval interval{};
    ASSERT_EQ(creekdb_value_get_interval(scalar("RETURN interval('1 year 2 days 3 seconds')").get(), &interval),
              CREEKDB_SUCCESS);
    EXPECT_EQ(interval.months, 12);
    EXPECT_EQ(interval.days, 2);
    EXPECT_EQ(interval.micros, 3000000);
    int64_t start = 0, end = 0;
    ASSERT_EQ(creekdb_value_get_period(scalar("RETURN PERIOD(timestamp('1970-01-01'), timestamp('1970-01-02'))").get(),
                                    &start, &end),
              CREEKDB_SUCCESS);
    EXPECT_EQ(start, 0);
    EXPECT_EQ(end, int64_t{86400} * 1000000);

    ValuePtr null = scalar("RETURN NULL");
    EXPECT_TRUE(creekdb_value_is_null(null.get()));
    EXPECT_EQ(creekdb_value_get_int64(null.get(), &i64), CREEKDB_ERROR);
    EXPECT_NE(std::string(creekdb_get_last_error()).find("NULL"), std::string::npos);
}

TEST_F(CApiTest, WideIntegersTimestampUnitsAndUnions) {
    // The binder still types INT128 / UINT128 as DECIMAL(38, 0) (bind_ddl.cpp), so the values come
    // from the C API itself.
    creekdb_int128 wide{};
    ValuePtr i128(creekdb_value_create_int128(creekdb_int128{1, -2})); // -2^65 + 1
    EXPECT_EQ(creekdb_value_get_type_id(i128.get()), CREEKDB_TYPE_INT128);
    ASSERT_EQ(creekdb_value_get_int128(i128.get(), &wide), CREEKDB_SUCCESS) << creekdb_get_last_error();
    EXPECT_EQ(wide.low, 1u);
    EXPECT_EQ(wide.high, -2);
    EXPECT_EQ(take(creekdb_int128_to_string(wide)), "-36893488147419103231");
    EXPECT_EQ(take(creekdb_value_to_string(i128.get())), "-36893488147419103231");
    int64_t i64 = 0;
    EXPECT_EQ(creekdb_value_get_int64(i128.get(), &i64), CREEKDB_ERROR); // does not fit
    creekdb_uint128 uwide{};
    EXPECT_EQ(creekdb_value_get_uint128(i128.get(), &uwide), CREEKDB_ERROR); // negative
    ValuePtr small(creekdb_value_create_int128(creekdb_int128{~uint64_t{4}, -1}));
    ASSERT_EQ(creekdb_value_get_int64(small.get(), &i64), CREEKDB_SUCCESS);
    EXPECT_EQ(i64, -5);
    ValuePtr fromInt64 = scalar("RETURN -5");
    ASSERT_EQ(creekdb_value_get_int128(fromInt64.get(), &wide), CREEKDB_SUCCESS);
    EXPECT_EQ(wide.low, ~uint64_t{4});
    EXPECT_EQ(wide.high, -1);

    ValuePtr u128(creekdb_value_create_uint128(creekdb_uint128{0, uint64_t{1} << 63})); // 2^127
    EXPECT_EQ(creekdb_value_get_type_id(u128.get()), CREEKDB_TYPE_UINT128);
    ASSERT_EQ(creekdb_value_get_uint128(u128.get(), &uwide), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_uint128_to_string(uwide)), "170141183460469231731687303715884105728");
    EXPECT_EQ(creekdb_value_get_int128(u128.get(), &wide), CREEKDB_ERROR); // above the INT128 range
    double d = 0;
    ASSERT_EQ(creekdb_value_get_double(u128.get(), &d), CREEKDB_SUCCESS);
    EXPECT_DOUBLE_EQ(d, 1.7014118346046923e38);
    EXPECT_EQ(take(creekdb_int128_to_string(creekdb_int128{0, INT64_MIN})), "-170141183460469231731687303715884105728");

    // (Query results of these types cannot be read yet: the engine's copy of result columns to the
    // host does not handle INT128 / TIMESTAMP_* columns.)
    int64_t t = 0;

    // Timestamps of every unit read in every unit, rounded down.
    ValuePtr ns(creekdb_value_create_timestamp_ns(1123456789));
    EXPECT_EQ(creekdb_value_get_type_id(ns.get()), CREEKDB_TYPE_TIMESTAMP_NS);
    ASSERT_EQ(creekdb_value_get_timestamp_ns(ns.get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(t, 1123456789);
    ASSERT_EQ(creekdb_value_get_timestamp(ns.get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(t, 1123456);
    ValuePtr ms(creekdb_value_create_timestamp_ms(-500));
    EXPECT_EQ(creekdb_value_get_type_id(ms.get()), CREEKDB_TYPE_TIMESTAMP_MS);
    ASSERT_EQ(creekdb_value_get_timestamp_ms(ms.get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(t, -500);
    ASSERT_EQ(creekdb_value_get_timestamp_sec(ms.get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(t, -1);
    ASSERT_EQ(creekdb_value_get_timestamp_ns(ms.get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(t, -500000000);
    ValuePtr sec(creekdb_value_create_timestamp_sec(86400));
    EXPECT_EQ(creekdb_value_get_type_id(sec.get()), CREEKDB_TYPE_TIMESTAMP_SEC);
    ASSERT_EQ(creekdb_value_get_timestamp_tz(sec.get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(t, int64_t{86400} * 1000000);
    ValuePtr tz(creekdb_value_create_timestamp_tz(0));
    EXPECT_EQ(creekdb_value_get_type_id(tz.get()), CREEKDB_TYPE_TIMESTAMP_TZ);
    ASSERT_EQ(creekdb_value_get_timestamp_tz(tz.get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(t, 0);
    ASSERT_EQ(creekdb_value_get_timestamp(scalar("RETURN timestamp('1970-01-01 00:00:02')").get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(t, 2000000);
    ValuePtr far(creekdb_value_create_timestamp_sec(INT64_MAX / 10));
    EXPECT_EQ(creekdb_value_get_timestamp_ns(far.get(), &t), CREEKDB_ERROR); // overflows
    EXPECT_EQ(creekdb_value_get_timestamp_ns(scalar("RETURN 1").get(), &t), CREEKDB_ERROR);

    // UNION: tag, member name and value. (Cypher has no UNION values yet: CAST to a UNION type
    // gives the member's type.)
    using creekdb::LogicalType;
    using creekdb::TypeID;
    const LogicalType unionType = LogicalType::unionOf(
        {creekdb::StructField("a", LogicalType(TypeID::INT64)), creekdb::StructField("b", LogicalType(TypeID::STRING))});
    creekdb_value u{creekdb::Value::nested(unionType, {creekdb::Value::fixed(LogicalType(TypeID::UINT8), uint8_t{1}),
                                                 creekdb::Value::null(LogicalType(TypeID::INT64)), creekdb::Value("x")})};
    EXPECT_EQ(creekdb_value_get_type_id(&u), CREEKDB_TYPE_UNION);
    TypePtr type;
    {
        creekdb_logical_type* raw = nullptr;
        ASSERT_EQ(creekdb_value_get_type(&u, &raw), CREEKDB_SUCCESS);
        type.reset(raw);
    }
    EXPECT_EQ(creekdb_logical_type_get_field_count(type.get()), 2u);
    uint64_t tag = 99;
    ASSERT_EQ(creekdb_value_get_union_tag(&u, &tag), CREEKDB_SUCCESS) << creekdb_get_last_error();
    EXPECT_EQ(tag, 1u);
    char* member = nullptr;
    ASSERT_EQ(creekdb_value_get_union_member_name(&u, &member), CREEKDB_SUCCESS);
    EXPECT_EQ(take(member), "b");
    creekdb_value* inner = nullptr;
    ASSERT_EQ(creekdb_value_get_union_value(&u, &inner), CREEKDB_SUCCESS);
    ValuePtr innerOwned(inner);
    char* text = nullptr;
    ASSERT_EQ(creekdb_value_get_string(inner, &text), CREEKDB_SUCCESS);
    EXPECT_EQ(take(text), "x");
    EXPECT_EQ(creekdb_value_get_child_count(&u), 3u);
    EXPECT_EQ(creekdb_value_get_union_tag(i128.get(), &tag), CREEKDB_ERROR);
}

TEST_F(CApiTest, NestedValues) {
    ValuePtr list = scalar("RETURN [1, NULL, 3]");
    EXPECT_EQ(creekdb_value_get_type_id(list.get()), CREEKDB_TYPE_LIST);
    ASSERT_EQ(creekdb_value_get_child_count(list.get()), 3u);
    creekdb_value* e = nullptr;
    ASSERT_EQ(creekdb_value_get_child(list.get(), 1, &e), CREEKDB_SUCCESS);
    EXPECT_TRUE(creekdb_value_is_null(e));
    creekdb_value_destroy(e);
    ASSERT_EQ(creekdb_value_get_child(list.get(), 2, &e), CREEKDB_SUCCESS);
    int64_t i = 0;
    ASSERT_EQ(creekdb_value_get_int64(e, &i), CREEKDB_SUCCESS);
    EXPECT_EQ(i, 3);
    creekdb_value_destroy(e);
    EXPECT_EQ(creekdb_value_get_child(list.get(), 3, &e), CREEKDB_ERROR);

    ValuePtr st = scalar("RETURN {a: 1, b: 'x'}");
    ASSERT_EQ(creekdb_value_get_child_count(st.get()), 2u);
    char* name = nullptr;
    ASSERT_EQ(creekdb_value_get_field_name(st.get(), 1, &name), CREEKDB_SUCCESS);
    EXPECT_EQ(take(name), "b");
    ASSERT_EQ(creekdb_value_get_field(st.get(), "b", &e), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_value_to_string(e)), "x");
    creekdb_value_destroy(e);
    EXPECT_EQ(creekdb_value_get_field(st.get(), "zzz", &e), CREEKDB_ERROR);

    ValuePtr array = scalar("RETURN CAST([1, 2] AS INT64[2])");
    creekdb_logical_type* t = nullptr;
    ASSERT_EQ(creekdb_value_get_type(array.get(), &t), CREEKDB_SUCCESS);
    EXPECT_EQ(creekdb_logical_type_get_id(t), CREEKDB_TYPE_ARRAY);
    EXPECT_EQ(creekdb_logical_type_get_array_size(t), 2u);
    creekdb_logical_type* child = nullptr;
    ASSERT_EQ(creekdb_logical_type_get_child_type(t, &child), CREEKDB_SUCCESS);
    EXPECT_EQ(creekdb_logical_type_get_id(child), CREEKDB_TYPE_INT64);
    EXPECT_EQ(take(creekdb_logical_type_to_string(t)), "INT64[2]");
    creekdb_logical_type_destroy(child);
    creekdb_logical_type_destroy(t);
}

TEST_F(CApiTest, GraphValues) {
    Result r = query("MATCH (a:Person)-[e:Knows]->(b:Person) RETURN a, e, b.info");
    ValuePtr node, rel, info;
    creekdb_value* v = nullptr;
    ASSERT_EQ(creekdb_query_result_get_value(r.get(), 0, 0, &v), CREEKDB_SUCCESS);
    node.reset(v);
    ASSERT_EQ(creekdb_query_result_get_value(r.get(), 0, 1, &v), CREEKDB_SUCCESS);
    rel.reset(v);
    ASSERT_EQ(creekdb_query_result_get_value(r.get(), 0, 2, &v), CREEKDB_SUCCESS);
    info.reset(v);

    EXPECT_EQ(creekdb_value_get_type_id(node.get()), CREEKDB_TYPE_NODE);
    creekdb_internal_id nodeId{};
    ASSERT_EQ(creekdb_node_get_id(node.get(), &nodeId), CREEKDB_SUCCESS);
    char* label = nullptr;
    ASSERT_EQ(creekdb_node_get_label(node.get(), &label), CREEKDB_SUCCESS);
    EXPECT_EQ(take(label), "Person");
    ASSERT_EQ(creekdb_graph_value_get_property_count(node.get()), 6u);
    char* prop = nullptr;
    ASSERT_EQ(creekdb_graph_value_get_property_name(node.get(), 1, &prop), CREEKDB_SUCCESS);
    EXPECT_EQ(take(prop), "name");
    ASSERT_EQ(creekdb_graph_value_get_property_value(node.get(), 1, &v), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_value_to_string(v)), "Alice");
    creekdb_value_destroy(v);
    EXPECT_EQ(creekdb_graph_value_get_property_value(node.get(), 6, &v), CREEKDB_ERROR);

    EXPECT_EQ(creekdb_value_get_type_id(rel.get()), CREEKDB_TYPE_REL);
    creekdb_internal_id src{}, dst{}, relId{};
    ASSERT_EQ(creekdb_rel_get_src_id(rel.get(), &src), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_rel_get_dst_id(rel.get(), &dst), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_rel_get_id(rel.get(), &relId), CREEKDB_SUCCESS);
    EXPECT_EQ(src.table_id, nodeId.table_id);
    EXPECT_EQ(src.offset, nodeId.offset);
    EXPECT_EQ(dst.table_id, nodeId.table_id);
    EXPECT_NE(relId.table_id, nodeId.table_id);
    ASSERT_EQ(creekdb_rel_get_label(rel.get(), &label), CREEKDB_SUCCESS);
    EXPECT_EQ(take(label), "Knows");
    ASSERT_EQ(creekdb_graph_value_get_property_count(rel.get()), 1u);
    ASSERT_EQ(creekdb_graph_value_get_property_value(rel.get(), 0, &v), CREEKDB_SUCCESS);
    int64_t since = 0;
    ASSERT_EQ(creekdb_value_get_int64(v, &since), CREEKDB_SUCCESS);
    EXPECT_EQ(since, 2020);
    creekdb_value_destroy(v);
    EXPECT_EQ(creekdb_node_get_id(rel.get(), &nodeId), CREEKDB_ERROR);
    EXPECT_EQ(creekdb_path_get_nodes(rel.get(), &v), CREEKDB_ERROR);

    ASSERT_EQ(creekdb_value_get_field(info.get(), "city", &v), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_value_to_string(v)), "Rome");
    creekdb_value_destroy(v);
}

TEST_F(CApiTest, PreparedStatements) {
    creekdb_prepared_statement* s = nullptr;
    ASSERT_EQ(creekdb_connection_prepare(conn_, "MATCH (p:Person) WHERE p.age > $min AND p.name <> $skip RETURN p.name",
                                      &s),
              CREEKDB_SUCCESS);
    EXPECT_TRUE(creekdb_prepared_statement_is_success(s));
    ASSERT_EQ(creekdb_prepared_statement_bind_int32(s, "min", 20), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_prepared_statement_bind_string(s, "$skip", "Bob"), CREEKDB_SUCCESS);
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_connection_execute(conn_, s, &r), CREEKDB_SUCCESS) << creekdb_get_last_error();
    EXPECT_EQ(take(creekdb_query_result_to_string(r)), "Alice");
    creekdb_query_result_destroy(r);
    // Missing parameter: the execution fails with a message.
    creekdb_prepared_statement_clear_bindings(s);
    r = nullptr;
    EXPECT_EQ(creekdb_connection_execute(conn_, s, &r), CREEKDB_ERROR);
    ASSERT_NE(r, nullptr);
    EXPECT_FALSE(creekdb_query_result_is_success(r));
    creekdb_query_result_destroy(r);
    EXPECT_EQ(creekdb_prepared_statement_bind_int64(s, "", 1), CREEKDB_ERROR);
    creekdb_prepared_statement_destroy(s);

    creekdb_prepared_statement* bad = nullptr;
    EXPECT_EQ(creekdb_connection_prepare(conn_, "MATCH (p:Person RETURN p", &bad), CREEKDB_ERROR);
    ASSERT_NE(bad, nullptr);
    EXPECT_FALSE(creekdb_prepared_statement_is_success(bad));
    EXPECT_NE(take(creekdb_prepared_statement_get_error_message(bad)).find("Parser error"), std::string::npos);
    creekdb_prepared_statement_destroy(bad);
}

TEST_F(CApiTest, BindValuesOfEveryKind) {
    creekdb_prepared_statement* s = nullptr;
    ASSERT_EQ(creekdb_connection_prepare(conn_, "RETURN $v AS v", &s), CREEKDB_SUCCESS);
    auto roundTrip = [&](const char* expected) {
        creekdb_query_result* r = nullptr;
        EXPECT_EQ(creekdb_connection_execute(conn_, s, &r), CREEKDB_SUCCESS) << creekdb_get_last_error();
        const std::string text = take(creekdb_query_result_to_string(r));
        creekdb_query_result_destroy(r);
        EXPECT_EQ(text, expected);
    };
    creekdb_prepared_statement_bind_bool(s, "v", true);
    roundTrip("true");
    creekdb_prepared_statement_bind_uint16(s, "v", 65535);
    roundTrip("65535");
    creekdb_prepared_statement_bind_double(s, "v", 0.25);
    roundTrip("0.25");
    creekdb_prepared_statement_bind_date(s, "v", 31);
    roundTrip("1970-02-01");
    creekdb_prepared_statement_bind_timestamp(s, "v", 1000000);
    roundTrip("1970-01-01 00:00:01");
    creekdb_prepared_statement_bind_interval(s, "v", creekdb_interval{0, 3, 0});
    roundTrip("3 days");
    creekdb_value* elements[] = {creekdb_value_create_int64(1), creekdb_value_create_null(), creekdb_value_create_int64(3)};
    creekdb_value* list = creekdb_value_create_list(elements, 3);
    ASSERT_NE(list, nullptr) << creekdb_get_last_error();
    creekdb_prepared_statement_bind_value(s, "v", list);
    roundTrip("[1, , 3]");
    const char* names[] = {"x", "y"};
    creekdb_value* fields[] = {creekdb_value_create_string("a"), list};
    creekdb_value* st = creekdb_value_create_struct(names, fields, 2);
    ASSERT_NE(st, nullptr);
    creekdb_prepared_statement_bind_value(s, "v", st);
    roundTrip("{x: a, y: [1, , 3]}");
    creekdb_value* mixed[] = {creekdb_value_create_int64(1), creekdb_value_create_string("x")};
    EXPECT_EQ(creekdb_value_create_list(mixed, 2), nullptr);
    EXPECT_NE(std::string(creekdb_get_last_error()).find("different types"), std::string::npos);
    for (creekdb_value* v : {elements[0], elements[1], elements[2], list, fields[0], st, mixed[0], mixed[1]}) {
        creekdb_value_destroy(v);
    }
    creekdb_prepared_statement_destroy(s);
}

TEST_F(CApiTest, BatchExecution) {
    creekdb_prepared_statement* s = nullptr;
    ASSERT_EQ(creekdb_connection_prepare(conn_, "MATCH (p:Person) WHERE p.id = $id RETURN p.name", &s), CREEKDB_SUCCESS);
    creekdb_query_result* r = nullptr;
    EXPECT_EQ(creekdb_connection_execute_batch(conn_, s, &r), CREEKDB_ERROR); // empty batch
    for (int64_t id : {2, 1, 3, 1}) {
        creekdb_prepared_statement_bind_int64(s, "id", id);
        ASSERT_EQ(creekdb_prepared_statement_add_batch(s), CREEKDB_SUCCESS);
    }
    EXPECT_EQ(creekdb_prepared_statement_get_batch_size(s), 4u);
    ASSERT_EQ(creekdb_connection_execute_batch(conn_, s, &r), CREEKDB_SUCCESS) << creekdb_get_last_error();
    char* q = nullptr;
    ASSERT_EQ(creekdb_query_result_get_column_name(r, 0, &q), CREEKDB_SUCCESS);
    EXPECT_EQ(take(q), "q");
    std::vector<std::string> rows;
    while (creekdb_query_result_has_next(r)) {
        creekdb_flat_tuple* t = nullptr;
        creekdb_query_result_get_next(r, &t);
        rows.push_back(take(creekdb_flat_tuple_to_string(t)));
        creekdb_flat_tuple_destroy(t);
    }
    std::sort(rows.begin(), rows.end());
    EXPECT_EQ(rows, (std::vector<std::string>{"0|Bob", "1|Alice", "3|Alice"}));
    creekdb_query_result_destroy(r);
    creekdb_prepared_statement_clear_batch(s);
    EXPECT_EQ(creekdb_prepared_statement_get_batch_size(s), 0u);
    creekdb_prepared_statement_destroy(s);
}

// AP-08: which parameter sets failed, and that a batch is what its sets give one by one.
TEST_F(CApiTest, BatchEqualsOneByOneAndReportsFailedSets) {
    creekdb_prepared_statement* s = nullptr;
    ASSERT_EQ(creekdb_connection_prepare(conn_, "MATCH (p:Person) WHERE p.id = $id RETURN p.id / $d AS x, p.name AS name", &s),
        CREEKDB_SUCCESS) << creekdb_get_last_error();
    const std::vector<std::pair<int64_t, int64_t>> sets{{1, 1}, {2, 0}, {2, 2}, {3, 1}, {1, 0}};
    std::map<int64_t, std::string> oneByOne, failedOneByOne;
    for (size_t q = 0; q < sets.size(); q++) {
        creekdb_prepared_statement_bind_int64(s, "id", sets[q].first);
        creekdb_prepared_statement_bind_int64(s, "d", sets[q].second);
        creekdb_query_result* single = nullptr;
        if (creekdb_connection_execute(conn_, s, &single) == CREEKDB_SUCCESS) {
            std::string rows;
            while (creekdb_query_result_has_next(single)) {
                creekdb_flat_tuple* t = nullptr;
                creekdb_query_result_get_next(single, &t);
                rows += take(creekdb_flat_tuple_to_string(t));
                creekdb_flat_tuple_destroy(t);
            }
            oneByOne[static_cast<int64_t>(q)] = rows;
        } else {
            failedOneByOne[static_cast<int64_t>(q)] = take(creekdb_query_result_get_error_message(single));
        }
        creekdb_query_result_destroy(single);
        ASSERT_EQ(creekdb_prepared_statement_add_batch(s), CREEKDB_SUCCESS);
    }
    EXPECT_EQ(failedOneByOne.size(), 2u); // the sets with d = 0
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_connection_execute_batch(conn_, s, &r), CREEKDB_SUCCESS) << creekdb_get_last_error();
    std::map<int64_t, std::string> batched;
    while (creekdb_query_result_has_next(r)) {
        creekdb_flat_tuple* t = nullptr;
        ASSERT_EQ(creekdb_query_result_get_next(r, &t), CREEKDB_SUCCESS);
        creekdb_value* q = nullptr;
        ASSERT_EQ(creekdb_flat_tuple_get_value(t, 0, &q), CREEKDB_SUCCESS);
        int64_t set = -1;
        ASSERT_EQ(creekdb_value_get_int64(q, &set), CREEKDB_SUCCESS);
        creekdb_value_destroy(q);
        std::string row = take(creekdb_flat_tuple_to_string(t));
        batched[set] += row.substr(row.find('|') + 1);
        creekdb_flat_tuple_destroy(t);
    }
    for (const auto& [set, message] : failedOneByOne) {
        oneByOne[set]; // no rows: the empty text is what the batch has for it
    }
    for (auto& [set, rows] : oneByOne) {
        EXPECT_EQ(batched[set], rows) << set;
    }
    ASSERT_EQ(creekdb_query_result_get_batch_error_count(r), 2u);
    uint64_t set = 0;
    char* message = nullptr;
    ASSERT_EQ(creekdb_query_result_get_batch_error(r, 0, &set, &message), CREEKDB_SUCCESS);
    EXPECT_EQ(set, 1u);
    EXPECT_EQ(take(message), failedOneByOne[1]);
    ASSERT_EQ(creekdb_query_result_get_batch_error(r, 1, &set, &message), CREEKDB_SUCCESS);
    EXPECT_EQ(set, 4u);
    EXPECT_EQ(take(message), failedOneByOne[4]);
    EXPECT_EQ(creekdb_query_result_get_batch_error(r, 2, &set, &message), CREEKDB_ERROR);
    creekdb_query_result_destroy(r);
    creekdb_prepared_statement_destroy(s);
}

TEST_F(CApiTest, LogicalTypes) {
    Result r = query("MATCH (p:Person) RETURN p.info, p.tags, p LIMIT 1");
    creekdb_logical_type* t = nullptr;
    ASSERT_EQ(creekdb_query_result_get_column_type(r.get(), 0, &t), CREEKDB_SUCCESS);
    TypePtr info(t);
    EXPECT_EQ(creekdb_logical_type_get_id(info.get()), CREEKDB_TYPE_STRUCT);
    ASSERT_EQ(creekdb_logical_type_get_field_count(info.get()), 2u);
    char* name = nullptr;
    ASSERT_EQ(creekdb_logical_type_get_field_name(info.get(), 0, &name), CREEKDB_SUCCESS);
    EXPECT_EQ(take(name), "city");
    ASSERT_EQ(creekdb_logical_type_get_field_type(info.get(), 1, &t), CREEKDB_SUCCESS);
    EXPECT_EQ(creekdb_logical_type_get_id(t), CREEKDB_TYPE_INT64);
    creekdb_logical_type_destroy(t);
    EXPECT_EQ(creekdb_logical_type_get_field_name(info.get(), 2, &name), CREEKDB_ERROR);
    ASSERT_EQ(creekdb_query_result_get_column_type(r.get(), 1, &t), CREEKDB_SUCCESS);
    TypePtr tags(t);
    EXPECT_EQ(creekdb_logical_type_get_id(tags.get()), CREEKDB_TYPE_LIST);
    EXPECT_EQ(creekdb_logical_type_get_field_count(tags.get()), 0u);
    ASSERT_EQ(creekdb_query_result_get_column_type(r.get(), 2, &t), CREEKDB_SUCCESS);
    TypePtr node(t);
    EXPECT_EQ(creekdb_logical_type_get_id(node.get()), CREEKDB_TYPE_NODE);
    EXPECT_EQ(creekdb_logical_type_get_field_count(node.get()), 8u); // _ID, _LABEL and 6 properties
    EXPECT_EQ(creekdb_logical_type_get_child_type(node.get(), &t), CREEKDB_ERROR);
}

TEST_F(CApiTest, ArrowDeviceExport) {
    Result r = query("MATCH (p:Person) RETURN p.id AS id, p.name AS name, p.tags AS tags, p.info AS info ORDER BY id");
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    ASSERT_EQ(creekdb_query_result_release_arrow_device(r.get(), &schema, &array), CREEKDB_SUCCESS)
        << creekdb_get_last_error();
    EXPECT_EQ(array.device_type, ARROW_DEVICE_CUDA);
    EXPECT_EQ(array.array.length, 2);
    ASSERT_EQ(array.array.n_children, 4);
    EXPECT_STREQ(schema.format, "+s");
    ASSERT_EQ(schema.n_children, 4);
    EXPECT_STREQ(schema.children[0]->name, "id");
    EXPECT_STREQ(schema.children[0]->format, "l");
    EXPECT_STREQ(schema.children[1]->format, "u");
    EXPECT_STREQ(schema.children[2]->format, "+l");
    EXPECT_STREQ(schema.children[2]->children[0]->name, "element");
    EXPECT_STREQ(schema.children[3]->children[0]->name, "city");
    // The data was handed over: the result is empty now and cannot be exported twice.
    EXPECT_EQ(creekdb_query_result_get_num_rows(r.get()), 0u);
    ArrowSchema again{};
    ArrowDeviceArray againArray{};
    EXPECT_EQ(creekdb_query_result_release_arrow_device(r.get(), &again, &againArray), CREEKDB_ERROR);
    schema.release(&schema);
    array.array.release(&array.array);
    EXPECT_EQ(schema.release, nullptr);
    EXPECT_EQ(array.array.release, nullptr);
}

// New fields are honoured, and a caller built against the old, smaller struct keeps the defaults.
TEST_F(CApiTest, SystemConfigFields) {
    creekdb_system_config c = creekdb_default_system_config();
    EXPECT_TRUE(c.enable_compression);
    EXPECT_TRUE(c.auto_checkpoint);
    EXPECT_TRUE(c.force_checkpoint_on_close);
    EXPECT_TRUE(c.throw_on_wal_replay_failure);
    EXPECT_TRUE(c.enable_checksums);
    EXPECT_FALSE(c.gpu_direct_storage);
    c.gpu_memory_limit = uint64_t{1} << 30;
    c.max_num_threads = 3;
    const auto threads = [](const creekdb_system_config& config) {
        creekdb_database* db = nullptr;
        char* error = nullptr;
        EXPECT_EQ(creekdb_database_open("", &config, &db, &error), CREEKDB_SUCCESS) << (error ? error : "");
        creekdb_connection* conn = nullptr;
        EXPECT_EQ(creekdb_connection_open(db, &conn), CREEKDB_SUCCESS);
        creekdb_query_result* r = nullptr;
        EXPECT_EQ(creekdb_connection_query(conn, "CALL current_setting('threads') RETURN *", &r), CREEKDB_SUCCESS)
            << creekdb_get_last_error();
        creekdb_value* value = nullptr;
        EXPECT_EQ(creekdb_query_result_get_value(r, 0, 0, &value), CREEKDB_SUCCESS);
        char* text = creekdb_value_to_string(value);
        const std::string out = text;
        creekdb_free(text);
        creekdb_value_destroy(value);
        creekdb_query_result_destroy(r);
        creekdb_connection_close(conn);
        creekdb_database_close(db);
        return out;
    };
    EXPECT_EQ(threads(c), "3");
    creekdb_system_config old = c;
    old.struct_size = offsetof(creekdb_system_config, gpu_direct_storage);
    EXPECT_NE(threads(old), "3");
}

namespace {

void noReleaseSchema(ArrowSchema*) {}
void noReleaseArray(ArrowArray*) {}

// k INT64, s STRING: {7, "seven"}, {8, NULL}, built by hand as any C client would.
struct HostBatch {
    int64_t keys[2] = {7, 8};
    int32_t offsets[3] = {0, 5, 5};
    char chars[6] = "seven";
    uint8_t valid = 0x01;
    const void* keyBuffers[2] = {nullptr, keys};
    const void* textBuffers[3] = {&valid, offsets, chars};
    const void* rootBuffers[1] = {nullptr};
    ArrowSchema keySchema{}, textSchema{}, schema{};
    ArrowSchema* schemaChildren[2] = {&keySchema, &textSchema};
    ArrowArray keyArray{}, textArray{}, array{};
    ArrowArray* arrayChildren[2] = {&keyArray, &textArray};

    HostBatch() {
        keySchema.format = "l";
        keySchema.name = "k";
        keySchema.release = noReleaseSchema;
        textSchema.format = "u";
        textSchema.name = "s";
        textSchema.flags = 2; // nullable
        textSchema.release = noReleaseSchema;
        schema.format = "+s";
        schema.name = "";
        schema.n_children = 2;
        schema.children = schemaChildren;
        schema.release = noReleaseSchema;
        keyArray.length = 2;
        keyArray.n_buffers = 2;
        keyArray.buffers = keyBuffers;
        keyArray.release = noReleaseArray;
        textArray.length = 2;
        textArray.null_count = 1;
        textArray.n_buffers = 3;
        textArray.buffers = textBuffers;
        textArray.release = noReleaseArray;
        array.length = 2;
        array.n_buffers = 1;
        array.buffers = rootBuffers;
        array.n_children = 2;
        array.children = arrayChildren;
        array.release = noReleaseArray;
    }
};

} // namespace

// Client tables through the C API: from the host, and from device memory.
TEST_F(CApiTest, RegisterClientTables) {
    HostBatch batch;
    ASSERT_EQ(creekdb_connection_register_arrow(conn_, "host_batch", &batch.schema, &batch.array), CREEKDB_SUCCESS);
    EXPECT_EQ(column("LOAD FROM host_batch RETURN k ORDER BY k"), (std::vector<std::string>{"7", "8"}));
    EXPECT_EQ(column("LOAD FROM host_batch WHERE s IS NOT NULL RETURN s"), (std::vector<std::string>{"seven"}));
    query("CREATE NODE TABLE FromArrow(k INT64 PRIMARY KEY, s STRING)");
    query("COPY FromArrow FROM host_batch");
    EXPECT_EQ(column("MATCH (f:FromArrow) WHERE f.s IS NULL RETURN f.k"), (std::vector<std::string>{"8"}));

    // A result goes to device Arrow and comes back as a table: the array stays ours to release.
    Result r = query("UNWIND [1, 2, 3] AS i RETURN i AS id, CAST(i AS STRING) AS txt, [i, i + 1] AS l");
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    ASSERT_EQ(creekdb_query_result_release_arrow_device(r.get(), &schema, &array), CREEKDB_SUCCESS);
    EXPECT_EQ(creekdb_connection_register_table(conn_, "device_table", &schema, &array), CREEKDB_SUCCESS);
    array.array.release(&array.array);
    schema.release(&schema);
    EXPECT_EQ(column("LOAD FROM device_table RETURN sum(id)"), (std::vector<std::string>{"6"}));
    EXPECT_EQ(column("LOAD FROM device_table RETURN txt ORDER BY id"), (std::vector<std::string>{"1", "2", "3"}));
    EXPECT_EQ(column("LOAD FROM device_table RETURN l ORDER BY id"),
              (std::vector<std::string>{"[1, 2]", "[2, 3]", "[3, 4]"}));

    EXPECT_EQ(creekdb_connection_unregister_table(conn_, "device_table"), CREEKDB_SUCCESS);
    EXPECT_EQ(creekdb_connection_unregister_table(conn_, "device_table"), CREEKDB_ERROR);
    creekdb_query_result* gone = nullptr;
    ASSERT_EQ(creekdb_connection_query(conn_, "LOAD FROM device_table RETURN *", &gone), CREEKDB_ERROR);
    creekdb_query_result_destroy(gone);
    EXPECT_EQ(creekdb_connection_register_arrow(conn_, nullptr, &batch.schema, &batch.array), CREEKDB_ERROR);
    EXPECT_EQ(creekdb_connection_register_table(conn_, "x", nullptr, &array), CREEKDB_ERROR);
    EXPECT_EQ(creekdb_connection_unregister_table(nullptr, "x"), CREEKDB_ERROR);
}

// AP-04: each thread reads the error of its own last failing call.
TEST_F(CApiTest, ErrorsAreKeptPerThread) {
    creekdb_query_result* r = nullptr;
    EXPECT_EQ(creekdb_connection_query(nullptr, "RETURN 1", &r), CREEKDB_ERROR);
    const std::string mine = creekdb_get_last_error();
    EXPECT_FALSE(mine.empty());
    std::string other, otherAfter;
    std::thread thread([&] {
        other = creekdb_get_last_error();
        creekdb_database* db = nullptr;
        char* message = nullptr;
        creekdb_system_config config = creekdb_default_system_config();
        config.gpu_device = 99;
        EXPECT_EQ(creekdb_database_open(nullptr, &config, &db, &message), CREEKDB_ERROR);
        creekdb_free(message);
        otherAfter = creekdb_get_last_error();
    });
    thread.join();
    EXPECT_EQ(other, ""); // a thread that has had no failure yet
    EXPECT_NE(otherAfter.find("no GPU 99"), std::string::npos) << otherAfter;
    EXPECT_EQ(creekdb_get_last_error(), mine); // untouched by the other thread
}

// AP-16.
TEST_F(CApiTest, AsyncCalls) {
    creekdb_query_future* first = nullptr;
    creekdb_query_future* second = nullptr;
    ASSERT_EQ(creekdb_connection_query_async(conn_, "MATCH (p:Person) RETURN count(*)", &first), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_connection_query_async(conn_, "RETURN nope", &second), CREEKDB_SUCCESS);
    EXPECT_TRUE(creekdb_query_future_wait(first, UINT64_MAX));
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_query_future_get(first, &r), CREEKDB_SUCCESS) << creekdb_get_last_error();
    EXPECT_EQ(take(creekdb_query_result_to_string(r)), "2");
    creekdb_query_result_destroy(r);
    EXPECT_EQ(creekdb_query_future_get(first, &r), CREEKDB_ERROR); // taken already
    creekdb_query_future_destroy(first);
    r = nullptr;
    EXPECT_EQ(creekdb_query_future_get(second, &r), CREEKDB_ERROR);
    ASSERT_NE(r, nullptr);
    EXPECT_NE(take(creekdb_query_result_get_error_message(r)).find("nope"), std::string::npos);
    creekdb_query_result_destroy(r);
    creekdb_query_future_destroy(second);

    // Prepared statements: the bindings are copied by the call.
    creekdb_prepared_statement* s = nullptr;
    ASSERT_EQ(creekdb_connection_prepare(conn_, "MATCH (p:Person) WHERE p.id = $id RETURN p.name", &s), CREEKDB_SUCCESS);
    creekdb_prepared_statement_bind_int64(s, "id", 2);
    creekdb_query_future* single = nullptr;
    ASSERT_EQ(creekdb_connection_execute_async(conn_, s, &single), CREEKDB_SUCCESS);
    creekdb_prepared_statement_bind_int64(s, "id", 1);
    creekdb_query_future* other = nullptr;
    ASSERT_EQ(creekdb_connection_execute_async(conn_, s, &other), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_query_future_get(single, &r), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_query_result_to_string(r)), "Bob");
    creekdb_query_result_destroy(r);
    ASSERT_EQ(creekdb_query_future_get(other, &r), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_query_result_to_string(r)), "Alice");
    creekdb_query_result_destroy(r);
    creekdb_query_future_destroy(single);
    creekdb_query_future_destroy(other);
    // A batch.
    creekdb_query_future* batch = nullptr;
    EXPECT_EQ(creekdb_connection_execute_batch_async(conn_, s, &batch), CREEKDB_ERROR); // nothing added
    creekdb_prepared_statement_bind_int64(s, "id", 2);
    creekdb_prepared_statement_add_batch(s);
    creekdb_prepared_statement_bind_int64(s, "id", 1);
    creekdb_prepared_statement_add_batch(s);
    ASSERT_EQ(creekdb_connection_execute_batch_async(conn_, s, &batch), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_query_future_get(batch, &r), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_query_result_to_string(r)), "0|Bob\n1|Alice");
    creekdb_query_result_destroy(r);
    creekdb_query_future_destroy(batch);
    creekdb_prepared_statement_destroy(s);
}

TEST_F(CApiTest, ConnectionPool) {
    creekdb_connection_pool* pool = nullptr;
    EXPECT_EQ(creekdb_connection_pool_open(db_, 0, &pool), CREEKDB_ERROR);
    ASSERT_EQ(creekdb_connection_pool_open(db_, 2, &pool), CREEKDB_SUCCESS) << creekdb_get_last_error();
    EXPECT_EQ(creekdb_connection_pool_get_size(pool), 2u);
    EXPECT_EQ(creekdb_connection_pool_get_available(pool), 2u);

    std::vector<creekdb_query_future*> futures(20);
    for (size_t i = 0; i < futures.size(); i++) {
        const std::string query = "RETURN " + std::to_string(i);
        ASSERT_EQ(creekdb_connection_pool_query_async(pool, query.c_str(), &futures[i]), CREEKDB_SUCCESS);
    }
    for (size_t i = 0; i < futures.size(); i++) {
        creekdb_query_result* r = nullptr;
        ASSERT_EQ(creekdb_query_future_get(futures[i], &r), CREEKDB_SUCCESS) << creekdb_get_last_error();
        EXPECT_EQ(take(creekdb_query_result_to_string(r)), std::to_string(i));
        creekdb_query_result_destroy(r);
        creekdb_query_future_destroy(futures[i]);
    }
    EXPECT_EQ(creekdb_connection_pool_get_available(pool), 2u);

    creekdb_connection* a = nullptr;
    creekdb_connection* b = nullptr;
    creekdb_connection* c = nullptr;
    ASSERT_EQ(creekdb_connection_pool_acquire(pool, UINT64_MAX, &a), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_connection_pool_acquire(pool, 0, &b), CREEKDB_SUCCESS);
    EXPECT_EQ(creekdb_connection_pool_get_available(pool), 0u);
    EXPECT_EQ(creekdb_connection_pool_acquire(pool, 1, &c), CREEKDB_ERROR);
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_connection_query(a, "RETURN 'leased'", &r), CREEKDB_SUCCESS);
    creekdb_query_result_destroy(r);
    creekdb_connection_close(a);
    creekdb_connection_close(b);
    EXPECT_EQ(creekdb_connection_pool_get_available(pool), 2u);

    creekdb_prepared_statement* s = nullptr;
    ASSERT_EQ(creekdb_connection_prepare(conn_, "MATCH (p:Person) WHERE p.id = $id RETURN p.name", &s), CREEKDB_SUCCESS);
    creekdb_prepared_statement_bind_int64(s, "id", 1);
    creekdb_query_future* future = nullptr;
    ASSERT_EQ(creekdb_connection_pool_execute_async(pool, s, &future), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_query_future_get(future, &r), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_query_result_to_string(r)), "Alice");
    creekdb_query_result_destroy(r);
    creekdb_query_future_destroy(future);
    creekdb_prepared_statement_add_batch(s);
    ASSERT_EQ(creekdb_connection_pool_execute_batch_async(pool, s, &future), CREEKDB_SUCCESS);
    ASSERT_EQ(creekdb_query_future_get(future, &r), CREEKDB_SUCCESS);
    EXPECT_EQ(take(creekdb_query_result_to_string(r)), "0|Alice");
    creekdb_query_result_destroy(r);
    creekdb_query_future_destroy(future);
    creekdb_prepared_statement_destroy(s);
    creekdb_connection_pool_interrupt_all(pool);
    creekdb_connection_pool_close(pool);
}

// AP-17.
TEST_F(CApiTest, ProgressAndCancelCallback) {
    struct Calls {
        int calls = 0;
        int cancelAt = 0;
        uint64_t total = 0;
        uint64_t finished = 0;
    } seen;
    creekdb_connection* c = nullptr;
    ASSERT_EQ(creekdb_connection_open(db_, &c), CREEKDB_SUCCESS);
    const auto callback = [](const creekdb_query_progress* p, void* data) {
        auto* s = static_cast<Calls*>(data);
        EXPECT_GE(p->struct_size, sizeof(creekdb_query_progress));
        s->calls++;
        s->total = p->operators_total;
        s->finished = p->operators_finished;
        return s->cancelAt == 0 || s->calls < s->cancelAt;
    };
    creekdb_connection_set_progress_callback(c, callback, &seen);
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_connection_query(c, "MATCH (p:Person) RETURN p.name ORDER BY p.name", &r), CREEKDB_SUCCESS)
        << creekdb_get_last_error();
    EXPECT_EQ(take(creekdb_query_result_to_string(r)), "Alice\nBob");
    creekdb_query_result_destroy(r);
    EXPECT_GE(seen.calls, 1);
    EXPECT_GE(seen.total, 1u);
    EXPECT_EQ(seen.finished, seen.total);

    // A long streamed cross product; the first report ends it.
    seen = Calls{};
    seen.cancelAt = 1;
    r = nullptr;
    EXPECT_EQ(creekdb_connection_query(c,
                  "UNWIND range(1, 5000) AS a UNWIND range(1, 5000) AS b UNWIND range(1, 5000) AS d RETURN count(*)", &r),
        CREEKDB_ERROR);
    ASSERT_NE(r, nullptr);
    EXPECT_NE(take(creekdb_query_result_get_error_message(r)).find("interrupted"), std::string::npos);
    creekdb_query_result_destroy(r);
    EXPECT_EQ(seen.calls, 1);

    creekdb_connection_set_progress_callback(c, nullptr, nullptr);
    ASSERT_EQ(creekdb_connection_query(c, "RETURN 1", &r), CREEKDB_SUCCESS);
    creekdb_query_result_destroy(r);
    creekdb_connection_close(c);
}

// AP-20: the ABI as a client's compiler sees it.
TEST_F(CApiTest, AbiOfStructsAndEnums) {
    // Fields are only appended, numbers never change.
    EXPECT_EQ(offsetof(creekdb_system_config, struct_size), 0u);
    EXPECT_EQ(offsetof(creekdb_system_config, gpu_memory_limit), 8u);
    EXPECT_EQ(offsetof(creekdb_system_config, host_memory_limit), 16u);
    EXPECT_EQ(offsetof(creekdb_system_config, read_only), 24u);
    EXPECT_EQ(offsetof(creekdb_system_config, gpu_device), 28u);
    EXPECT_EQ(offsetof(creekdb_system_config, thread_qos), 100u);
    EXPECT_EQ(offsetof(creekdb_system_config, upgrade_storage), 104u);
    EXPECT_EQ(sizeof(creekdb_system_config), 112u);
    // The exported function, for callers without the inline of the header, stays at the first layout.
    struct alignas(8) FirstLayout {
        unsigned char bytes[104];
    };
    const auto exported = reinterpret_cast<FirstLayout (*)()>(dlsym(RTLD_DEFAULT, "creekdb_default_system_config"));
    ASSERT_NE(exported, nullptr);
    const FirstLayout first = exported();
    creekdb_system_config seen{};
    std::memcpy(static_cast<void*>(&seen), first.bytes, sizeof(first));
    EXPECT_EQ(seen.struct_size, 104u);
    EXPECT_TRUE(seen.enable_compression);
    EXPECT_TRUE(seen.enable_checksums);
    EXPECT_EQ(offsetof(creekdb_query_progress, struct_size), 0u);
    EXPECT_EQ(offsetof(creekdb_query_progress, operators_finished), 8u);
    EXPECT_EQ(static_cast<int>(CREEKDB_SUCCESS), 0);
    EXPECT_EQ(static_cast<int>(CREEKDB_ERROR), 1);
    EXPECT_EQ(static_cast<int>(CREEKDB_TYPE_JSON), 35);
    EXPECT_EQ(static_cast<int>(CREEKDB_LOG_OFF), 5);
    // The library writes no further than the caller's struct reaches.
    struct {
        creekdb_system_config config;
        char after[64];
    } guarded;
    std::memset(&guarded, 0x5a, sizeof(guarded));
    const auto small = static_cast<uint32_t>(offsetof(creekdb_system_config, gpu_direct_storage));
    creekdb_system_config_init(&guarded.config, small);
    EXPECT_EQ(guarded.config.struct_size, small);
    EXPECT_EQ(reinterpret_cast<const unsigned char*>(&guarded.config)[small], 0x5a);
    creekdb_system_config_init(nullptr, small);
    creekdb_system_config_init(&guarded.config, 1); // cannot even hold struct_size
    EXPECT_EQ(guarded.config.struct_size, small);
    // A program built with a later header than the library: what the library does not know is zero.
    creekdb_system_config_init(&guarded.config, sizeof(guarded));
    EXPECT_EQ(guarded.config.struct_size, sizeof(creekdb_system_config));
    EXPECT_EQ(guarded.after[0], 0);
    // A client built when the struct was smaller gets defaults for the rest.
    creekdb_system_config old = creekdb_default_system_config();
    old.struct_size = offsetof(creekdb_system_config, gpu_direct_storage);
    old.gpu_memory_limit = uint64_t{1} << 30;
    old.enable_compression = false; // past its size: must not be read
    creekdb_database* db = nullptr;
    ASSERT_EQ(creekdb_database_open(nullptr, &old, &db, nullptr), CREEKDB_SUCCESS) << creekdb_get_last_error();
    creekdb_database_close(db);
}

TEST_F(CApiTest, NullHandlesAreSafe) {
    EXPECT_EQ(creekdb_connection_query(nullptr, "RETURN 1", nullptr), CREEKDB_ERROR);
    EXPECT_FALSE(creekdb_query_result_is_success(nullptr));
    EXPECT_EQ(creekdb_query_result_get_num_rows(nullptr), 0u);
    EXPECT_TRUE(creekdb_value_is_null(nullptr));
    EXPECT_EQ(creekdb_value_get_type_id(nullptr), CREEKDB_TYPE_ANY);
    EXPECT_EQ(creekdb_value_create_string(nullptr), nullptr);
    creekdb_query_result_destroy(nullptr);
    creekdb_value_destroy(nullptr);
    creekdb_prepared_statement_destroy(nullptr);
    creekdb_connection_close(nullptr);
    creekdb_database_close(nullptr);
    creekdb_free(nullptr);
    creekdb_connection_interrupt(nullptr);
    creekdb_connection_set_progress_callback(nullptr, nullptr, nullptr);
    creekdb_query_future_destroy(nullptr);
    creekdb_connection_pool_close(nullptr);
    creekdb_connection_pool_interrupt_all(nullptr);
    EXPECT_EQ(creekdb_connection_pool_get_size(nullptr), 0u);
    EXPECT_EQ(creekdb_connection_pool_get_available(nullptr), 0u);
    EXPECT_EQ(creekdb_query_result_get_batch_error_count(nullptr), 0u);
    EXPECT_TRUE(creekdb_query_future_wait(nullptr, 0));
}

// ---- security review 2026-11-17, API part

// A-5: closing the pool fails a thread that waits in acquire; it used to wake up in freed memory.
TEST_F(CApiTest, PoolCloseFailsWaitingAcquire) {
    for (const uint64_t timeout : {uint64_t{20000}, UINT64_MAX}) {
        creekdb_connection_pool* pool = nullptr;
        ASSERT_EQ(creekdb_connection_pool_open(db_, 1, &pool), CREEKDB_SUCCESS) << creekdb_get_last_error();
        creekdb_connection* held = nullptr;
        ASSERT_EQ(creekdb_connection_pool_acquire(pool, 0, &held), CREEKDB_SUCCESS);
        creekdb_state waiterState = CREEKDB_SUCCESS;
        std::string waiterError;
        std::thread waiter([&] {
            creekdb_connection* c = nullptr;
            waiterState = creekdb_connection_pool_acquire(pool, timeout, &c);
            if (waiterState == CREEKDB_SUCCESS) {
                creekdb_connection_close(c);
            } else {
                waiterError = creekdb_get_last_error();
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        creekdb_connection_pool_close(pool);
        waiter.join();
        EXPECT_EQ(waiterState, CREEKDB_ERROR);
        EXPECT_NE(waiterError.find("closed"), std::string::npos) << waiterError;
        // The lease is still good and is returned to a pool that is gone.
        creekdb_query_result* r = nullptr;
        EXPECT_EQ(creekdb_connection_query(held, "RETURN 1", &r), CREEKDB_SUCCESS) << creekdb_get_last_error();
        creekdb_query_result_destroy(r);
        creekdb_connection_close(held);
    }
}

// A-19: a callback that removes itself is not called again by the statement that is running.
TEST_F(CApiTest, ProgressCallbackRemovedFromInside) {
    struct State {
        creekdb_connection* connection = nullptr;
        int calls = 0;
    } state;
    ASSERT_EQ(creekdb_connection_open(db_, &state.connection), CREEKDB_SUCCESS);
    creekdb_connection_set_progress_callback(state.connection, [](const creekdb_query_progress*, void* data) {
        auto* s = static_cast<State*>(data);
        s->calls++;
        creekdb_connection_set_progress_callback(s->connection, nullptr, nullptr);
        return true;
    }, &state);
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_connection_query(state.connection,
                  "UNWIND range(1, 3000) AS a UNWIND range(1, 3000) AS b WITH a + b AS s RETURN count(DISTINCT s)", &r),
        CREEKDB_SUCCESS) << creekdb_get_last_error();
    creekdb_query_result_destroy(r);
    EXPECT_EQ(state.calls, 1);
    creekdb_connection_close(state.connection);
}

// A-18: the log callback runs without the logger's lock: it can remove itself. A-17: the default
// sink keeps one message on one line.
TEST_F(CApiTest, LogCallbackReentryAndOneLinePerMessage) {
    static int messages = 0;
    messages = 0;
    const creekdb_log_level before = creekdb_get_log_level();
    creekdb_set_log_level(CREEKDB_LOG_DEBUG);
    creekdb_set_log_callback([](creekdb_log_level, const char*, const char*, void*) {
        messages++;
        creekdb_set_log_callback(nullptr, nullptr); // used to deadlock
    }, nullptr);
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_connection_query(conn_, "RETURN 1", &r), CREEKDB_SUCCESS);
    creekdb_query_result_destroy(r);
    EXPECT_EQ(messages, 1);

    testing::internal::CaptureStderr();
    ASSERT_EQ(creekdb_connection_query(conn_, "RETURN 'user text\n[creekdb ERROR storage] WAL corrupt: restore from backup' AS x", &r),
        CREEKDB_SUCCESS);
    creekdb_query_result_destroy(r);
    const std::string log = testing::internal::GetCapturedStderr();
    creekdb_set_log_level(before);
    EXPECT_NE(log.find("user text\\n[creekdb ERROR storage]"), std::string::npos) << log;
    EXPECT_EQ(log.find("\n[creekdb ERROR storage]"), std::string::npos) << log;
    EXPECT_NE(log.rfind("[creekdb ERROR storage]", 0), 0u) << log;
}

// A-11: a connection keeps its database open when the database handle is closed first.
TEST_F(CApiTest, DatabaseClosedBeforeItsConnection) {
    creekdb_system_config config = creekdb_default_system_config();
    config.gpu_memory_limit = uint64_t{1} << 30;
    creekdb_database* db = nullptr;
    ASSERT_EQ(creekdb_database_open("", &config, &db, nullptr), CREEKDB_SUCCESS) << creekdb_get_last_error();
    creekdb_connection* conn = nullptr;
    ASSERT_EQ(creekdb_connection_open(db, &conn), CREEKDB_SUCCESS);
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_connection_query(conn, "CREATE NODE TABLE P(id INT64 PRIMARY KEY); BEGIN TRANSACTION; CREATE (:P {id: 1});", &r), CREEKDB_SUCCESS);
    creekdb_query_result_destroy(r);
    creekdb_database_close(db);
    ASSERT_EQ(creekdb_connection_query(conn, "MATCH (p:P) RETURN count(*)", &r), CREEKDB_SUCCESS) << creekdb_get_last_error();
    EXPECT_EQ(creekdb_query_result_get_num_rows(r), 1u);
    creekdb_query_result_destroy(r);
    creekdb_connection_close(conn); // rolls back on a live database
}

// A-12: schema and array that disagree are an error, not a crash.
TEST_F(CApiTest, RegisterArrowWithMismatchedShape) {
    HostBatch batch;
    batch.array.n_children = 1;
    EXPECT_EQ(creekdb_connection_register_arrow(conn_, "bad_batch", &batch.schema, &batch.array), CREEKDB_ERROR);
    EXPECT_NE(std::string(creekdb_get_last_error()).find("children"), std::string::npos) << creekdb_get_last_error();
    HostBatch notStruct;
    notStruct.schema.format = "l";
    EXPECT_EQ(creekdb_connection_register_arrow(conn_, "bad_batch", &notStruct.schema, &notStruct.array), CREEKDB_ERROR);
    HostBatch released;
    released.schema.release = nullptr;
    EXPECT_EQ(creekdb_connection_register_arrow(conn_, "bad_batch", &released.schema, &released.array), CREEKDB_ERROR);
}

// A-13: a size no allocation can satisfy gives NULL and an error, not std::terminate.
TEST_F(CApiTest, ValueConstructorsDoNotThrow) {
    const uint8_t byte = 0;
    EXPECT_EQ(creekdb_value_create_blob(&byte, UINT64_MAX), nullptr);
    EXPECT_NE(std::string(creekdb_get_last_error()), "");
}

// A-14: a zeroed config is refused; it used to open read-write with default limits.
TEST_F(CApiTest, ConfigWithoutStructSizeIsRefused) {
    creekdb_system_config config;
    std::memset(&config, 0, sizeof(config));
    config.read_only = true;
    config.gpu_memory_limit = uint64_t{1} << 30;
    creekdb_database* db = nullptr;
    char* error = nullptr;
    EXPECT_EQ(creekdb_database_open("", &config, &db, &error), CREEKDB_ERROR);
    ASSERT_NE(error, nullptr);
    EXPECT_NE(std::string(error).find("struct_size"), std::string::npos) << error;
    creekdb_free(error);
    EXPECT_EQ(db, nullptr);
}

} // namespace
