// End-to-end tests through creekdb::Connection: Cypher text -> parser -> binder -> planner -> GPU
// evaluation of the expression module's functions. Expected values are the reference shell's
// (semantically; text as Value::toString prints it). UNWIND puts values into columns so that the
// column paths of the kernels run, not only constant folding.

#include <gtest/gtest.h>

#include <sys/resource.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/reduction.hpp>

#include "expression/aggregate.h"
#include "expression/function_registry.h"
#include "creekdb/creekdb.h"

using namespace creekdb;

namespace {

class ExpressionE2E : public ::testing::Test {
protected:
    void SetUp() override {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        db = std::make_unique<Database>(":memory:", config);
        conn = std::make_unique<Connection>(db.get());
    }

    std::string q(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "<error>";
    }
    std::string err(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_FALSE(r->isSuccess()) << text;
        return r->getErrorMessage();
    }
    // Each pair: a RETURN expression list and its expected row text ('|' between columns).
    void check(const std::vector<std::pair<std::string, std::string>>& cases) {
        for (const auto& [expr, expected] : cases) {
            EXPECT_EQ(q("RETURN " + expr), expected) << "RETURN " << expr;
        }
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

TEST_F(ExpressionE2E, Arithmetic) {
    check({{"7 / 2, -7 / 2, -7 % 3, 7 % -3, 7.5 % 2, 2 ^ 3, 2 ^ -1, 5!", "3|-3|-1|1|1.5|8.0|0.5|120"},
        {"1 & 3, 1 | 2, 1 << 3, -16 >> 2, bitwise_xor(5, 3), bitwise_and(5, 3), bitwise_or(5, 3), "
         "bitshift_left(1, 2), bitshift_right(8, 2)",
            "1|3|8|-4|6|1|7|4|2"},
        {"abs(-3), abs(-3.5), ceil(2.1), ceiling(-2.5), floor(-2.5), round(2.567, 2), round(-2.5, 0), "
         "sign(-2.5), sign(0), sqrt(4), cbrt(27), even(2.5), factorial(20), negate(3)",
            "3|3.5|3.0|-2.0|-3.0|2.57|-3.0|-1|0|2.0|3.0|4.0|2432902008176640000|-3"},
        {"ln(1), log(100), log10(1000), log2(8), degrees(pi()), radians(180), pi(), pow(2, 10)",
            "0.0|2.0|3.0|3.0|180.0|3.141592653589793|3.141592653589793|1024.0"},
        {"sin(0), cos(0), tan(0), asin(0), acos(1), atan(0), atan2(0, 1), gamma(5), lgamma(1), "
         "cot(1) > 0.64",
            "0.0|1.0|0.0|0.0|0.0|0.0|0.0|24.0|0.0|true"},
        {"random() >= 0.0 AND random() < 1.0, setseed(0.5) IS NULL", "true|true"},
        {"1 + NULL, typeof(to_int8(1) + to_int16(1)), typeof(1 + 1.5)", "|INT16|DOUBLE"}});
    EXPECT_EQ(q("UNWIND [1, 2, NULL, -7] AS x RETURN x * 3 + 1, x % 2, abs(x)"),
        "4|1|1\n7|0|2\n||\n-20|-1|7");
    EXPECT_NE(err("RETURN 9223372036854775807 + 1").find("not within INT64 range"), std::string::npos);
    EXPECT_NE(err("RETURN 1 / 0").find("Divide by zero"), std::string::npos);
    EXPECT_NE(err("UNWIND [1, 0] AS x RETURN 10 % x").find("Modulo by zero"), std::string::npos);
    EXPECT_NE(err("RETURN abs(to_int8(-128))").find("absolute value"), std::string::npos);
}

TEST_F(ExpressionE2E, DecimalArithmeticIsExact) {
    check({{"CAST(0.1 AS DECIMAL(18, 2)) + CAST(0.2 AS DECIMAL(18, 2))", "0.3000"},
        {"CAST(1.5 AS DECIMAL(5, 2)) * CAST(2.3 AS DECIMAL(4, 1)), CAST(7.5 AS DECIMAL(5, 2)) % "
         "CAST(2 AS DECIMAL(4, 1)), CAST(1.25 AS DECIMAL(5, 2)) + 1",
            "3.450|1.50|2.2500"},
        {"CAST(CAST(2.5 AS DECIMAL(5, 1)) AS INT64), CAST(1.555 AS DECIMAL(5, 2))", "3|1.56"}});
}

// SPEC_DECISIONS E9: the types go past 38 digits, the values do not.
TEST_F(ExpressionE2E, DecimalProductAboveThirtyEightDigits) {
    EXPECT_EQ(q("UNWIND [CAST('100.00' AS DECIMAL(15, 2)), CAST('3.50' AS DECIMAL(15, 2))] AS p "
                "WITH p, CAST('0.05' AS DECIMAL(15, 2)) AS d, CAST('0.06' AS DECIMAL(15, 2)) AS t "
                "RETURN sum(p * (1 - d) * (1 + t))"),
        "104.2245000000");
    EXPECT_NE(err("UNWIND [CAST('10000000000000000000' AS DECIMAL(20, 0))] AS x RETURN x * x").find("not within DECIMAL(38, 0) range"),
        std::string::npos);
    EXPECT_NE(err("RETURN CAST(1 AS DECIMAL(38, 20)) * CAST(1 AS DECIMAL(38, 20))").find("scale 40"), std::string::npos);
}

TEST_F(ExpressionE2E, ComparisonLogicAndNulls) {
    check({{"1 = 1.0, 2 > 1, 'b' >= 'a', [1, 2] < [1, 3], {a: 1} = {a: 1}, 1 = '1', NULL = NULL",
               "true|true|true|true|true|true|"},
        {"equals(1, 1), not_equals(1, 2), greater_than(2, 1), greater_than_equals(2, 2), "
         "less_than(1, 2), less_than_equals(1, 1)",
            "true|true|true|true|true|true"},
        {"NULL AND false, NULL OR true, true XOR NULL, NOT NULL, NULL IS NULL, 1 IS NOT NULL", "false|true|||true|true"},
        {"CASE WHEN 1 > 2 THEN 'a' ELSE 'b' END, CASE 2 WHEN 1 THEN 'one' WHEN 2 THEN 'two' END, "
         "CASE WHEN false THEN 1 ELSE 2.5 END",
            "b|two|2"},
        {"coalesce(NULL, 2, 3), ifnull(NULL, 'a'), nullif(1, 1), nullif(1, 2), constant_or_null(1, NULL), "
         "count_if(true), count_if(3), typeof(1), typeof(NULL), typeof([1, 2.0])",
            "2|a||1||1|1|INT64|NULL|DOUBLE[]"}});
    EXPECT_EQ(q("UNWIND [true, false, NULL] AS a UNWIND [true, false, NULL] AS b RETURN a AND b, a OR b, a XOR b"),
        "true|true|false\nfalse|true|true\n|true|\nfalse|true|true\nfalse|false|false\nfalse||\n|true|\nfalse||\n||");
    EXPECT_EQ(q("UNWIND [1, 5, NULL] AS x RETURN CASE WHEN x > 2 THEN 'big' WHEN x IS NULL THEN 'none' ELSE 'small' END"),
        "small\nbig\nnone");
    EXPECT_NE(err("RETURN error('boom')").find("boom"), std::string::npos);
}

TEST_F(ExpressionE2E, Casts) {
    check({{"CAST(2.5 AS INT64), CAST(3.5 AS INT64), CAST('  3 ' AS INT64), CAST('1e3' AS DOUBLE), CAST('T' AS BOOL)",
               "2|4|3|1000.0|true"},
        {"to_int64('12'), to_int32(2.5), to_int16(7), to_int8(7), to_uint64(7), to_uint32(7), to_uint16(7), "
         "to_uint8(7), to_serial(7), to_int128(7), to_uint128(7), to_double(1), to_float(1.5), to_bool('false')",
            "12|2|7|7|7|7|7|7|7|7|7|1.0|1.5|false"},
        {"to_string(1.5), string(0.1 + 0.2), to_date('2020-01-02'), date('2020/1/5'), "
         "timestamp('2020-01-01T01:02:03Z'), to_interval('1 day 02:03:04'), interval('1.5 days'), duration('2 weeks')",
            "1.5|0.30000000000000004|2020-01-02|2020-01-05|2020-01-01 01:02:03|1 day 02:03:04|1 day 12:00:00|14 days"},
        {"to_uuid('A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'), uuid('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'), "
         "to_blob('ab'), blob('ab'), CAST(blob('\\\\xAA') AS STRING)",
            "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11|a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11|ab|ab|\\xAA"},
        {"CAST([1, NULL] AS STRING), CAST({a: 1, b: 'x'} AS STRING), CAST('[1, 2]' AS INT64[]), "
         "CAST('{a: 1}' AS STRUCT(a INT64)), cast('[1,2]', 'DOUBLE[]'), CAST(1e20 AS STRING)",
            "[1, ]|{a: 1, b: x}|[1, 2]|{a: 1}|[1.0, 2.0]|1e+20"}});
    EXPECT_NE(err("RETURN CAST(300 AS INT8)").find("not within INT8 range"), std::string::npos);
    EXPECT_NE(err("RETURN CAST('abc' AS INT64)").find("Could not convert"), std::string::npos);
    EXPECT_EQ(q("UNWIND ['1', '22', NULL] AS s RETURN CAST(s AS INT64) * 2"), "2\n44\n");
}

TEST_F(ExpressionE2E, DatesTimestampsIntervals) {
    check({{"date_part('year', date('2020-03-15')), datepart('month', date('2020-03-15')), "
            "date_part('millisecond', timestamp('2020-03-15 10:20:30.5')), date_part('day', interval('40 days'))",
               "2020|3|30500|40"},
        {"date_trunc('month', date('2020-03-15')), datetrunc('hour', timestamp('2020-03-15 10:20:30'))",
            "2020-03-01|2020-03-15 10:00:00"},
        {"dayname(date('2020-03-15')), monthname(date('2020-03-15')), last_day(date('2020-02-03')), "
         "make_date(2020, 2, 29), greatest(date('2020-01-01'), date('2021-01-01')), "
         "least(date('2020-01-01'), date('2021-01-01'))",
            "Sunday|March|2020-02-29|2020-02-29|2021-01-01|2020-01-01"},
        {"current_date() IS NOT NULL, current_timestamp() IS NOT NULL, century(timestamp('2020-01-01')), "
         "epoch_ms(1500), to_timestamp(1.5), to_epoch_ms(timestamp('1970-01-01 00:00:01.5'))",
            "true|true|21|1970-01-01 00:00:01.5|1970-01-01 00:00:01.5|1500"},
        {"to_years(2), to_months(3), to_days(4), to_hours(5), to_minutes(6), to_seconds(7), "
         "to_milliseconds(8), to_microseconds(9)",
            "2 years|3 months|4 days|05:00:00|00:06:00|00:00:07|00:00:00.008|00:00:00.000009"},
        {"date('2020-01-31') + interval('1 month'), date('2020-03-31') - interval('1 month'), "
         "date('2020-01-01') + 30, 30 + date('2020-01-01'), date('2020-03-01') - date('2020-01-01')",
            "2020-02-29|2020-02-29|2020-01-31|2020-01-31|60"},
        {"timestamp('2020-01-31 10:00:00') + interval('1 month 1 day 2 hours'), "
         "timestamp('2020-01-03 01:00:00') - timestamp('2020-01-01'), interval('1 day') - interval('2 hours'), "
         "interval('1 year 1 day 1 second') / 3",
            "2020-03-01 12:00:00|2 days 01:00:00|1 day -02:00:00|4 months 08:00:00.333333"}});
    EXPECT_NE(err("RETURN make_date(2021, 2, 29)").find("Date out of range"), std::string::npos);
    EXPECT_EQ(q("UNWIND [date('2020-01-31'), date('1969-12-31')] AS d RETURN d + interval('1 month'), dayname(d)"),
        "2020-02-29|Friday\n1970-01-31|Wednesday");
}

TEST_F(ExpressionE2E, Strings) {
    check({{"substring('héllo', 2, 3), substr('abc', 0, 2), left('héllo', 2), right('abc', -1), "
            "lpad('abc', 5, 'xy'), rpad('abc', 6, 'xy'), repeat('ab', 3), reverse('héllo')",
               "éll||hé|bc|xyabc|abcxyx|ababab|olléh"},
        {"upper('héllo'), ucase('a'), toupper('a'), lower('ÀBC'), lcase('A'), tolower('A'), "
         "initcap('hello wORLD'), trim('  a b  '), ltrim('  a '), rtrim(' a  ')",
            "HÉLLO|A|A|àbc|a|a|Hello world|a b|a | a"},
        {"concat('a', 'b', 1), concat('a', NULL), concat_ws('-', 'a', NULL, 'b'), 'a' + 'b'", "ab1|a|a-b|ab"},
        {"starts_with('abc', 'ab'), prefix('abc', 'b'), ends_with('abc', 'bc'), suffix('abc', ''), "
         "contains('abc', 'b'), 'abc' STARTS WITH 'a', 'abc' ENDS WITH 'c', 'abc' CONTAINS 'd', 'abc' =~ 'a.c'",
            "true|false|true|true|true|true|true|false|true"},
        {"regexp_full_match('abc', 'a.c'), regexp_matches('abc', '^b'), regexp_replace('aaa', 'a', 'b'), "
         "regexp_replace('aaa', 'a', 'b', 'g'), regexp_replace('abcabc', 'b(c)', 'X\\\\1')",
            "true|false|baa|bbb|aXcabc"},
        {"regexp_extract('abc123def', '[0-9]+'), regexp_extract('abc123', '([a-z]+)([0-9]+)', 2), "
         "regexp_extract_all('a1b22c333', '[0-9]+'), regexp_split_to_array('a1b22c', '[0-9]+')",
            "123|123|[1, 22, 333]|[a, b, c]"},
        {"string_split('a,b,,c', ','), str_split('abc', ''), string_to_array('a b', ' '), "
         "split_part('a,b,c', ',', 2), split_part('a,b,c', ',', 5)",
            "[a, b, c]|[a, b, c]|[a, b]|b|"},
        {"levenshtein('kitten', 'sitting'), array_extract('héllo', 2), size('héllo'), internal_id(1, 2), "
         "'abc'[2], 'abcdef'[2:4]",
            "3|é|5|1:2|b|bcd"}});
    EXPECT_EQ(q("UNWIND ['abc', 'xbz', NULL] AS s RETURN upper(s), s STARTS WITH 'a', s =~ '.b.', size(s)"),
        "ABC|true|true|3\nXBZ|false|true|3\n|||");
}

TEST_F(ExpressionE2E, Lists) {
    check({{"range(1, 5), range(5, 1, -2), [1, 2, 3][2], [1, 2, 3][-1], [1, 2, 3, 4][2:3], [1, 2, 3, 4][-2:], "
            "[1] + [2], 3 IN [1, NULL], 1 IN [1, NULL]",
               "[1, 2, 3, 4, 5]|[5, 3, 1]|2|3|[2, 3]|[3, 4]|[1, 2]|false|true"},
        {"list_extract([1, 2], 1), list_element([1, 2], 2), list_concat([1], [2]), list_cat([1], [2]), "
         "array_concat([1], [2]), array_cat([1], [2]), list_append([1], 2), array_append([1], 2), "
         "array_push_back([1], 2), list_prepend([1], 0), array_prepend([1], 0), array_push_front([1], 0)",
            "1|2|[1, 2]|[1, 2]|[1, 2]|[1, 2]|[1, 2]|[1, 2]|[1, 2]|[0, 1]|[0, 1]|[0, 1]"},
        {"list_position([1, 2, 3, 2], 2), list_indexof([1, 2], 5), array_position([1, 2], 2), "
         "array_indexof([1, 2], 2), list_contains([1, 2], 2), list_has([1, 2], 3), array_contains([1], 1), "
         "array_has([1], 2), list_has_all([1, 2, 3], [1, 3])",
            "2|0|2|2|true|false|true|false|true"},
        {"list_slice([1, 2, 3, 4], 2, 3), array_slice([1, 2, 3, 4], 0, 2), list_sort([3, 1, NULL, 2]), "
         "list_sort([3, 1, 2], 'DESC'), list_reverse_sort([3, 1, 2]), list_reverse([1, 2, NULL])",
            "[2, 3]|[1, 2]|[, 1, 2, 3]|[3, 2, 1]|[3, 2, 1]|[, 2, 1]"},
        {"list_sum([1, 2, NULL]), list_product([2, 3]), list_distinct([1, 1, NULL, 2]), list_unique([1, 1, 2]), "
         "list_any_value([NULL, 3]), size([1, 2, 3]), size([]), list_to_string(',', [1, NULL, 2])",
            "3|6|[1, 2]|2|3|3|0|1,2"},
        {"list_transform([1, 2, 3], x -> x * 2), list_filter([1, 2, 3, 4], x -> x % 2 = 0), "
         "list_reduce([1, 2, 3], (a, b) -> a * 10 + b), [x IN [1, 2, 3] WHERE x > 1 | x * 10]",
            "[2, 4, 6]|[2, 4]|123|[20, 30]"},
        {"all(x IN [1, 2, 3] WHERE x > 0), any(x IN [NULL, 1] WHERE x > 0), none(x IN [1, 2, 3] WHERE x > 2), "
         "single(x IN [1, 2, 3] WHERE x > 2), all(x IN [] WHERE x > 0)",
            "true|true|false|true|true"},
        {"list_concat([], ['x']), [[], [1]]", "[x]|[[], [1]]"}});
    EXPECT_NE(err("RETURN [1, 2, 3][5]").find("out of range"), std::string::npos);
    EXPECT_NE(err("RETURN list_reduce([], (a, b) -> a + b)").find("empty list"), std::string::npos);
    EXPECT_EQ(q("UNWIND [[1, 2], [], NULL] AS l RETURN size(l), list_transform(l, x -> x + 1), l[1:1]"),
        "2|[2, 3]|[1]\n0|[]|[]\n||");
}

TEST_F(ExpressionE2E, ArraysStructsMaps) {
    check({{"array_value(1, 2), array_cross_product(array_value(1.0, 2.0, 3.0), array_value(4.0, 5.0, 6.0))",
               "[1, 2]|[-3.0, 6.0, -3.0]"},
        {"array_cosine_similarity(array_value(1.0, 2.0), array_value(2.0, 4.0)), "
         "array_distance(array_value(1.0, 2.0), array_value(4.0, 6.0)), "
         "array_squared_distance(array_value(1.0, 2.0), array_value(4.0, 6.0)), "
         "array_inner_product(array_value(1.0, 2.0), array_value(4.0, 6.0)), "
         "array_dot_product(array_value(1.0, 2.0), array_value(4.0, 6.0))",
            "1.0|5.0|25.0|16.0|16.0"},
        {"{a: 1, b: 'x'}.b, struct_extract({a: 1, b: 'x'}, 'b'), {a: {b: [1]}}.a.b", "x|x|[1]"},
        {"map([1, 2], ['a', 'b']), map_extract(map([1, 2], ['a', 'b']), 2), element_at(map([1, 2], ['a', 'b']), 3), "
         "cardinality(map([1, 2], ['a', 'b'])), map_keys(map([1, 2], ['a', 'b'])), map_values(map([1, 2], ['a', 'b']))",
            "{1=a, 2=b}|[b]|[]|2|[1, 2]|[a, b]"}});
}

TEST_F(ExpressionE2E, HashesBlobsUuids) {
    check({{"hash(1), hash(-1), hash('abc'), hash('abcdefghi'), hash([1, 2]), hash({a: 1, b: 2}), hash(1.0)",
               "4717996019076358352|4939931809569846361|13131266495343169797|17021910626147666014|"
               "16499939440198084685|17862707166062454674|16276230387105642177"},
        {"md5('abc'), sha256('abc')",
            "900150983cd24fb0d6963f7d28e17f72|ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"octet_length(blob('\\\\xAA\\\\xBB')), octet_length(encode('héllo')), decode(encode('héllo'))", "2|6|héllo"},
        {"size(CAST(gen_random_uuid() AS STRING)), gen_random_uuid() = gen_random_uuid()", "36|false"}});
    EXPECT_EQ(q("UNWIND [1, NULL] AS x RETURN hash(x)"), "4717996019076358352\n18446744073709551615");
}

TEST_F(ExpressionE2E, Aggregates) {
    EXPECT_EQ(q("UNWIND [1, 2, NULL, 2] AS x RETURN count(x), count(*), sum(x), min(x), max(x), "
                "count(DISTINCT x), sum(DISTINCT x), avg(DISTINCT x)"),
        "3|4|5|1|2|2|3|1.5");
    EXPECT_EQ(q("UNWIND [1, 2] AS x WITH x WHERE x > 5 RETURN count(x), count(*), sum(x), min(x)"), "0|0||");
    EXPECT_EQ(q("UNWIND [1, 1, 2] AS k WITH k, CASE WHEN k = 1 THEN NULL ELSE 5 END AS v "
                "RETURN k, sum(v), count(v) ORDER BY k"),
        "1||0\n2|5|1");
    EXPECT_EQ(q("UNWIND ['b', 'a', NULL] AS x RETURN min(x), max(x), size(collect(x))"), "a|b|2");
}

TEST_F(ExpressionE2E, NodesRelsAndPaths) {
    q("CREATE NODE TABLE P(name STRING, age INT64, PRIMARY KEY(name))");
    q("CREATE REL TABLE K(FROM P TO P, w INT64)");
    q("CREATE (:P {name: 'a', age: 1}), (:P {name: 'b', age: 2})");
    q("MATCH (a:P {name: 'a'}), (b:P {name: 'b'}) CREATE (a)-[:K {w: 3}]->(b)");
    EXPECT_EQ(q("MATCH (a:P)-[r:K]->(b:P) RETURN offset(id(a)), offset(id(b)), label(a), labels(b), label(r), "
                "r.w, a = b, a = a, hash(id(a)) = hash(id(a))"),
        "0|1|P|P|K|3|false|true|true");
    EXPECT_EQ(q("MATCH (a:P) RETURN keys(a) LIMIT 1"), "[name, age]");
    EXPECT_EQ(q("MATCH (a:P)-[r:K]->(b:P) RETURN offset(id(start_node(r))), offset(id(end_node(r)))"), "0|1");
    // START_NODE / END_NODE are whole nodes, also for undirected patterns.
    EXPECT_EQ(q("MATCH (x:P)<-[r:K]-(y:P) RETURN start_node(r).name, end_node(r).name, start_node(r).age"), "a|b|1");
    EXPECT_EQ(q("MATCH (x:P)-[r:K]-(y:P) RETURN start_node(r).name, end_node(r).name, x.name ORDER BY x.name"),
        "a|b|a\na|b|b");
}

TEST_F(ExpressionE2E, PathValues) {
    q("CREATE NODE TABLE P(name STRING, age INT64, PRIMARY KEY(name))");
    q("CREATE REL TABLE K(FROM P TO P, w INT64)");
    q("CREATE (:P {name: 'a', age: 1}), (:P {name: 'b', age: 2}), (:P {name: 'c', age: 3})");
    q("MATCH (a:P {name: 'a'}), (b:P {name: 'b'}) CREATE (a)-[:K {w: 3}]->(b)");
    q("MATCH (a:P {name: 'b'}), (b:P {name: 'c'}) CREATE (a)-[:K {w: 4}]->(b)");
    EXPECT_EQ(q("MATCH p = (a:P {name: 'a'})-[r:K]->(b:P) RETURN p, length(p), is_trail(p), is_acyclic(p), "
                "properties(nodes(p), 'name'), properties(rels(p), 'w'), size(relationships(p))"),
        "{_NODES: [{_ID: 0:0, _LABEL: P, name: a, age: 1}, {_ID: 0:1, _LABEL: P, name: b, age: 2}], "
        "_RELS: [{_SRC: 0:0, _DST: 0:1, _ID: 1:0, _LABEL: K, w: 3}]}|1|true|true|[a, b]|[3]|1");
    EXPECT_EQ(q("MATCH p = (a:P {name: 'a'})-[r:K*1..2]->(b:P) RETURN length(p), properties(nodes(p), 'name'), "
                "is_trail(p), hash(p) = hash(p) ORDER BY length(p)"),
        "1|[a, b]|true|true\n2|[a, b, c]|true|true");
    EXPECT_EQ(q("MATCH p = (a:P {name: 'a'})-[r:K* WSHORTEST(w) 1..3]->(b:P {name: 'c'}) RETURN cost(p)"), "7.0");
}

TEST_F(ExpressionE2E, TypesInTables) {
    q("CREATE NODE TABLE Q(id SERIAL, d DECIMAL(10, 2), u UUID, f FLOAT[3], l STRING[], m MAP(STRING, INT64), "
      "s STRUCT(a INT64, b STRING), t TIMESTAMP, i INTERVAL, b BOOL, x INT8, PRIMARY KEY(id))");
    q("CREATE (:Q {d: 1.25, u: uuid('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'), f: [1.0, 2.0, 3.0], l: [], "
      "m: map(['k'], [1]), s: {a: 1, b: 'x'}, t: timestamp('2020-01-01 10:00:00'), i: interval('1 day'), "
      "b: true, x: 7})");
    q("CREATE (:Q {d: -0.5, l: ['a', NULL], b: false, x: -8})");
    EXPECT_EQ(q("MATCH (q:Q) RETURN q.id, q.d * 2, q.u, array_inner_product(q.f, q.f), size(q.l), "
                "map_extract(q.m, 'k'), q.s.b, q.t + q.i, NOT q.b, q.x * q.x ORDER BY q.id"),
        "0|2.5000|a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11|14.0|0|[1]|x|2020-01-02 10:00:00|false|49\n"
        "1|-1.0000|||2||||true|64");
    EXPECT_EQ(q("MATCH (q:Q) WHERE q.d > 0 AND q.l IS NOT NULL RETURN q.id"), "0");
    check({{"CAST(1 AS REAL), CAST(1 AS FLOAT4), CAST(1 AS FLOAT8), typeof(CAST(1 AS REAL)), typeof(CAST(1 AS FLOAT8))",
        "1.0|1.0|1.0|FLOAT|DOUBLE"}});
    q("CREATE NODE TABLE P(name STRING, age INT64, PRIMARY KEY(name))");
    q("CREATE (:P {name: 'a', age: 1})");
    EXPECT_EQ(q("MATCH (a:P) RETURN a.*"), "a|1");
}

TEST_F(ExpressionE2E, NewerTypes) {
    check({{"170141183460469231731687303715884105727, -170141183460469231731687303715884105728, "
            "typeof(170141183460469231731687303715884105727)",
               "170141183460469231731687303715884105727|-170141183460469231731687303715884105728|INT128"},
        {"CAST(160141183460469231731687303715884105727, 'INT128') + CAST(-7000000000000000000000000000000000000, 'INT128'), "
         "abs(CAST(-5, 'INT128')), to_int128(3) * to_int128(4) - 2, typeof(to_int128(1) + 1)",
            "153141183460469231731687303715884105727|5|10|INT128"},
        {"to_uint128(5), typeof(to_uint128(5)), CAST('340282366920938463463374607431768211455' AS UINT128)",
            "5|UINT128|340282366920938463463374607431768211455"},
        {"CAST('2020-01-01 01:02:03.123456789' AS TIMESTAMP_NS), CAST('2020-01-01 01:02:03.987' AS TIMESTAMP_MS), "
         "CAST('2020-01-01 01:02:03.5' AS TIMESTAMP_SEC), CAST('2020-01-01 01:02:03+02:00' AS TIMESTAMP_TZ), "
         "typeof(CAST('2020-01-01' AS TIMESTAMP_NS))",
            "2020-01-01 01:02:03.123456789|2020-01-01 01:02:03.987|2020-01-01 01:02:03|2019-12-31 23:02:03+00|TIMESTAMP_NS"},
        {"CAST('2020-01-01' AS TIMESTAMP_NS) < timestamp('2020-01-02'), date_part('year', CAST('2020-01-01' AS TIMESTAMP_NS)), "
         "CAST('2020-01-01' AS TIMESTAMP_MS) + interval('1 day'), CAST(CAST('2020-01-01 10:00:00' AS TIMESTAMP_NS) AS DATE)",
            "true|2020|2020-01-02 00:00:00|2020-01-01"},
        {"union_value(a := 1), union_tag(union_value(a := 1)), union_extract(union_value(a := 1), 'a'), "
         "typeof(union_value(a := 1)), hash(union_value(a := 1))",
            "1|a|1|UNION(a INT64)|11489440998606276176"}});
    EXPECT_NE(err("RETURN CAST(160141183460469231731687303715884105727, 'INT128') + "
                  "CAST(70000000000000000000000000000000000000, 'INT128')").find("INT128"),
        std::string::npos);
    q("CREATE NODE TABLE U(id SERIAL, u UNION(a INT64, b STRING), t TIMESTAMP_NS, h INT128, w UINT128, "
      "PRIMARY KEY(id))");
    q("CREATE (:U {u: union_value(a := 5), t: CAST('2020-01-01 01:02:03.123456789' AS TIMESTAMP_NS), "
      "h: 170141183460469231731687303715884105727, w: to_uint128(7)})");
    q("CREATE (:U {u: union_value(b := 'x')})");
    EXPECT_EQ(q("MATCH (x:U) RETURN x.id, x.u, union_tag(x.u), union_extract(x.u, 'a') + 1, x.t, x.h - 1, x.w "
                "ORDER BY x.id"),
        "0|5|a|6|2020-01-01 01:02:03.123456789|170141183460469231731687303715884105726|7\n1|x|b||||");
}

TEST_F(ExpressionE2E, StructPackAndBlobText) {
    check({{"struct_pack(a := 1, b := 'x'), struct_pack(a := 1).a", "{a: 1, b: x}|1"},
        {"encode('é')", R"(\xC3\xA9)"}});
}

TEST_F(ExpressionE2E, SequencesAndSeeds) {
    q("CREATE SEQUENCE s START 10 INCREMENT 3 MAXVALUE 20 CYCLE");
    EXPECT_EQ(q("UNWIND [1, 2, 3, 4, 5] AS x RETURN nextval('s')"), "10\n13\n16\n19\n1");
    EXPECT_EQ(q("RETURN currval('s')"), "1");
    // SETSEED makes RANDOM() reproducible; call sites and rows draw different numbers.
    q("RETURN setseed(0.25)");
    auto first = q("UNWIND range(1, 3) AS x RETURN random() AS a, random() AS b");
    q("RETURN setseed(0.25)");
    EXPECT_EQ(q("UNWIND range(1, 3) AS x RETURN random() AS a, random() AS b"), first);
    EXPECT_EQ(q("UNWIND range(1, 100) AS x WITH random() AS r RETURN count(DISTINCT r)"), "100");
}

TEST_F(ExpressionE2E, PeriodValues) {
    check({{"period(timestamp('2020-01-01'), timestamp('2020-02-01')), "
            "period(timestamp('2020-01-01'), timestamp('2020-02-01')) = period(timestamp('2020-01-01'), timestamp('2020-02-01')), "
            "period(timestamp('2020-01-01'), timestamp('2020-02-01')) < period(timestamp('2020-01-02'), timestamp('2020-02-01'))",
        "[2020-01-01 00:00:00, 2020-02-01 00:00:00)|true|true"}});
}

// An aggregate registered by another module runs through HashAggregate.
class SpanAggregate : public AggregateImpl {
    static std::unique_ptr<cudf::column> reduce(cudf::column_view v, cudf::column_view offsets, bool max) {
        cudf::device_span<cudf::size_type const> span(offsets.data<cudf::size_type>(),
            static_cast<size_t>(offsets.size()));
        auto agg = max ? cudf::make_max_aggregation<cudf::segmented_reduce_aggregation>()
                       : cudf::make_min_aggregation<cudf::segmented_reduce_aggregation>();
        return cudf::segmented_reduce(v, span, *agg, cudf::data_type{cudf::type_id::INT64},
            cudf::null_policy::EXCLUDE);
    }

public:
    std::vector<std::unique_ptr<cudf::column>> partial(const Expr&, cudf::column_view argument,
        cudf::column_view offsets) const override {
        std::vector<std::unique_ptr<cudf::column>> s;
        s.push_back(reduce(argument, offsets, false));
        s.push_back(reduce(argument, offsets, true));
        return s;
    }
    std::vector<std::unique_ptr<cudf::column>> merge(const Expr&, const std::vector<cudf::column_view>& states,
        cudf::column_view offsets) const override {
        std::vector<std::unique_ptr<cudf::column>> s;
        s.push_back(reduce(states[0], offsets, false));
        s.push_back(reduce(states[1], offsets, true));
        return s;
    }
    std::unique_ptr<cudf::column> finalize(const Expr&, std::vector<std::unique_ptr<cudf::column>> states) const override {
        return cudf::binary_operation(states[1]->view(), states[0]->view(), cudf::binary_operator::SUB,
            cudf::data_type{cudf::type_id::INT64});
    }
};

TEST_F(ExpressionE2E, NegativeIntervals) {
    // PostgreSQL writes negative intervals with a sign on each part.
    check({{"CAST('-1 days -02:00:00' AS INTERVAL)", "-1 day -02:00:00"},
        {"CAST('-1 days' AS INTERVAL)", "-1 day"},
        {"CAST('1 day -02:00:00' AS INTERVAL)", "1 day -02:00:00"},
        {"CAST('-02:00:00' AS INTERVAL)", "-02:00:00"},
        {"CAST('+3 days -1 month' AS INTERVAL)", "-1 month 3 days"},
        {"CAST('-1 year -2 months 3 days' AS INTERVAL)", "-1 year -2 months 3 days"},
        {"CAST('-1.5 days' AS INTERVAL)", "-1 day -12:00:00"},
        {"timestamp('2020-03-02') + CAST('-1 days -02:00:00' AS INTERVAL) = timestamp('2020-02-29 22:00:00')",
            "true"},
        {"CAST(CAST('-1 days -02:00:00' AS INTERVAL) AS STRING)", "-1 day -02:00:00"}});
    EXPECT_FALSE(err("RETURN CAST('- days' AS INTERVAL)").empty());
    EXPECT_EQ(q("UNWIND ['-2 days', '3 hours', '-00:00:01'] AS s RETURN CAST(s AS INTERVAL)"),
        "-2 days\n03:00:00\n-00:00:01");
}

// EE-11: constant subtrees are computed once; a literal next to a column is broadcast.
TEST_F(ExpressionE2E, ConstantFoldingAndBroadcast) {
    check({{"1 + 2 * 3", "7"}, {"upper('a') + 'b'", "Ab"}, {"list_sum([1, 2]) + 1", "4"}});
    EXPECT_EQ(q("UNWIND [1, 2, 3] AS x RETURN 2 * 3 + 1, x + (1 + 1), 'a' + 'b'"), "7|3|ab\n7|4|ab\n7|5|ab");
    EXPECT_EQ(q("UNWIND [1, 2, 3] AS x WITH x WHERE 1 + 1 = 2 RETURN x"), "1\n2\n3");
    EXPECT_EQ(q("UNWIND [1, 2, 3] AS x WITH x WHERE 1 + 1 = 3 RETURN x"), "");
    // The plan holds the folded literal.
    const auto plan = q("EXPLAIN UNWIND [1, 2] AS x RETURN x + (10 + 20) * 2");
    EXPECT_NE(plan.find("60"), std::string::npos) << plan;
    // A constant that fails is an error only when evaluated at run time, not while planning.
    EXPECT_NE(err("UNWIND [1] AS x RETURN x + 9223372036854775807 + 1").find("INT64"), std::string::npos);
    auto prepared = conn->prepare("UNWIND [1, 2] AS x RETURN x + $p * 2");
    ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
    auto result = conn->execute(prepared.get(), {{"p", Value(int64_t{5})}});
    ASSERT_TRUE(result->isSuccess()) << result->getErrorMessage();
    EXPECT_EQ(result->toString(), "11\n12");
}

// A constant list too long for a host Value stays on the device: folding range(1, 30000000) used to
// take 10 s and 10 GB of host memory while planning, with no way to interrupt it.
TEST_F(ExpressionE2E, HugeConstantListsAreNotFoldedOnTheHost) {
    const auto peakHostKb = [] {
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        return usage.ru_maxrss;
    };
    const auto before = peakHostKb();
    EXPECT_EQ(q("RETURN size(range(1, 30000000))"), "30000000");
    EXPECT_EQ(q("RETURN range(1, 30000000)[5]"), "5");
    EXPECT_EQ(q("UNWIND range(1, 30000000) AS x RETURN count(*), sum(x)"), "30000000|450000015000000");
    EXPECT_LT(peakHostKb() - before, 2 << 20) << "host memory peak grew by more than 2 GiB";
    // Next to rows of a table too: the constant is broadcast.
    EXPECT_EQ(q("UNWIND [1, 2] AS x RETURN x + size(range(1, 100000))"), "100001\n100002");
    EXPECT_EQ(q("UNWIND [1, 2] AS x RETURN size(range(1, 100000)) + list_sum(range(1, 100000))"),
        "5000150000\n5000150000");
    // Past the device limit the rest goes to host memory: an answer, not a failure while planning.
    EXPECT_EQ(q("UNWIND range(1, 300000000) AS x RETURN count(*)"), "300000000");
    // Short lists are still folded into the plan.
    const auto plan = q("EXPLAIN UNWIND range(1, 3) AS x RETURN x");
    EXPECT_EQ(plan.find("RANGE"), std::string::npos) << plan;
    // Lists of several rows and steps, with empty lists among them.
    EXPECT_EQ(q("UNWIND [1, 5, 9] AS x RETURN range(x, 6, 2)"), "[1, 3, 5]\n[5]\n[]");
    EXPECT_EQ(q("UNWIND [1, 5] AS x RETURN range(x, 0, -2), range(0, x)"), "[1]|[0, 1]\n[5, 3, 1]|[0, 1, 2, 3, 4, 5]");
}

// Past the device limit and the host limit too: a clean error that the database survives.
TEST_F(ExpressionE2E, HugeConstantListPastBothLimitsIsACleanError) {
    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    config.hostMemoryLimit = uint64_t{1} << 28;
    Database small(":memory:", config);
    Connection c(&small);
    const auto r = c.query("UNWIND range(1, 300000000) AS x RETURN count(*)");
    ASSERT_FALSE(r->isSuccess());
    EXPECT_NE(r->getErrorMessage().find("memory"), std::string::npos) << r->getErrorMessage();
    const auto after = c.query("UNWIND range(1, 1000) AS x RETURN count(*)");
    ASSERT_TRUE(after->isSuccess()) << after->getErrorMessage();
    EXPECT_EQ(after->toString(), "1000");
}

// EE-13: kernels record the first failing row; the host throws with that row's values, of the
// exception type the reference uses. NULL rows never fail.
TEST_F(ExpressionE2E, RuntimeErrorsReportFirstFailingRow) {
    const std::string big = "9223372036854775807";
    EXPECT_NE(err("UNWIND [1, NULL, " + big + ", " + big + " - 1, 7] AS x RETURN x + 10")
                  .find("Value " + big + " + 10"),
        std::string::npos);
    EXPECT_NE(err("UNWIND [1, 3000000000, 4000000000] AS x RETURN CAST(x AS INT32)").find("3000000000"),
        std::string::npos);
    EXPECT_NE(err("UNWIND ['1', NULL, 'abc', 'def'] AS s RETURN CAST(s AS INT64)").find("abc"),
        std::string::npos);
    EXPECT_NE(err("UNWIND [1, 0, 2] AS x RETURN 10 / x").find("Divide by zero"), std::string::npos);
    EXPECT_NE(err("UNWIND [1, 0, 2] AS x RETURN 10 % x").find("Modulo by zero"), std::string::npos);
    EXPECT_NE(err("UNWIND [NULL, 'first', 'second'] AS m RETURN error(m)").find("first"), std::string::npos);
    EXPECT_EQ(err("UNWIND [NULL, 'first', 'second'] AS m RETURN error(m)").find("second"), std::string::npos);
    // NULL rows and rows filtered out do not fail.
    EXPECT_EQ(q("UNWIND [NULL, 1] AS x RETURN x + 10"), "\n11");
    EXPECT_EQ(q("UNWIND [0, 1] AS x WITH x WHERE x <> 0 RETURN 10 / x"), "10");
    // A branch only fails on the rows that take it (S31).
    EXPECT_EQ(q("UNWIND [0, 1] AS x RETURN CASE WHEN x <> 0 THEN 10 / x ELSE 0 END"), "0\n10");
}

// DT-20: JSON documents are stored as text and parsed on the GPU.
TEST_F(ExpressionE2E, JsonType) {
    check({{"typeof(CAST('{\"a\": 1}' AS JSON)), CAST('{\"a\":  1}' AS JSON)", "JSON|{\"a\":  1}"},
        {"CAST(1 AS JSON), CAST([1, 2] AS JSON), CAST({a: 1} AS JSON), CAST(NULL AS JSON)", "1|[1,2]|{\"a\":1}|"},
        {"typeof(to_json(1)), typeof(json('{}')), typeof(json_extract('{\"a\": 1}', 'a'))", "JSON|JSON|JSON"},
        {"typeof(json_array(1)), typeof(json_object('a', 1)), typeof(json_merge_patch('{}', '{}'))", "JSON|JSON|JSON"},
        {"typeof(json_keys('{}')), typeof(json_type('{}')), typeof(json_valid('{}')), typeof(json_structure('{}'))",
            "STRING[]|STRING|BOOL|STRING"},
        {"CAST(to_json({a: 1}) AS STRING), typeof(CAST(to_json(1) AS STRING))", "{\"a\":1}|STRING"},
        {"CAST(to_json(1) AS INT64) + 1, CAST(CAST('[1, 2]' AS JSON) AS INT64[])", "2|[1, 2]"},
        {"to_json(1) = to_json(1), to_json(1) = '1', to_json(2) > to_json(1)", "true|true|true"},
        {"upper(to_json('a')), size(to_json([1, 2])), concat(to_json(1), 'x')", "\"A\"|5|1x"},
        {"[to_json(1), 'a'], CASE WHEN true THEN to_json(1) ELSE 'a' END", "[1, a]|1"},
        // A document inside a document is not quoted again.
        {"to_json(CAST('{\"a\": 1}' AS JSON)), json_array(to_json(1), 2)", "{\"a\": 1}|[1,2]"},
        {"json_extract(CAST('{\"a\": [1, 2]}' AS JSON), 'a'), json_array_length(to_json([1, 2, 3]))", "[1,2]|3"}});
    EXPECT_NE(err("RETURN CAST('not json' AS JSON)").find("Cannot convert not json to JSON"), std::string::npos);
    EXPECT_NE(err("UNWIND ['1', '{', '['] AS s RETURN CAST(s AS JSON)").find("Cannot convert { to JSON"), std::string::npos);
    EXPECT_EQ(q("UNWIND ['1', NULL, '[]'] AS s RETURN CAST(s AS JSON)"), "1\n\n[]");

    // As a property: text is validated, other values serialized, and it survives a checkpoint.
    q("CREATE NODE TABLE J(id INT64, j JSON, PRIMARY KEY(id))");
    q("CREATE (:J {id: 1, j: '{\"a\":  1}'})");
    q("CREATE (:J {id: 2, j: to_json([1])})");
    q("CREATE (:J {id: 3})");
    q("CREATE (:J {id: 4, j: 5})");
    EXPECT_FALSE(err("CREATE (:J {id: 5, j: 'nope'})").empty());
    EXPECT_EQ(q("MATCH (t:J) RETURN t.id, t.j, typeof(t.j), json_extract(t.j, 'a') ORDER BY t.id"),
        "1|{\"a\":  1}|JSON|1\n2|[1]|JSON|\n3||JSON|\n4|5|JSON|");
    q("MATCH (t:J) WHERE t.id = 4 SET t.j = '[true]'");
    q("CHECKPOINT");
    EXPECT_EQ(q("MATCH (t:J) WHERE t.j IS NOT NULL RETURN t.j ORDER BY t.id"), "{\"a\":  1}\n[1]\n[true]");
    EXPECT_EQ(q("MATCH (t:J) RETURN min(t.j), count(t.j)"), "[1]|3");
    auto r = conn->query("MATCH (t:J) WHERE t.id = 2 RETURN t.j");
    ASSERT_TRUE(r->isSuccess());
    EXPECT_EQ(r->getColumnTypes()[0].id(), TypeID::JSON);
    EXPECT_EQ(r->getValue(0, 0).str(), "[1]");
}

// DT-20: COPY validates documents.
TEST_F(ExpressionE2E, JsonCopy) {
    const auto dir = std::filesystem::temp_directory_path() / ("creekdb_json_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const auto good = (dir / "good.csv").string();
    {
        std::ofstream out(good);
        out << "id,j\n1,\"{\"\"a\"\": 1}\"\n2,[1]\n3,\n";
    }
    const auto bad = (dir / "bad.csv").string();
    {
        std::ofstream out(bad);
        out << "id,j\n1,nope\n";
    }
    q("CREATE NODE TABLE C(id INT64, j JSON, PRIMARY KEY(id))");
    q("COPY C FROM '" + good + "' (HEADER=true)");
    EXPECT_EQ(q("MATCH (c:C) RETURN c.id, c.j, json_extract(c.j, 'a') ORDER BY c.id"), "1|{\"a\": 1}|1\n2|[1]|\n3||");
    EXPECT_FALSE(err("COPY C FROM '" + bad + "' (HEADER=true)").empty());
    const auto written = (dir / "out.parquet").string();
    q("COPY (MATCH (c:C) RETURN c.id AS id, c.j AS j) TO '" + written + "'");
    q("CREATE NODE TABLE D(id INT64, j JSON, PRIMARY KEY(id))");
    q("COPY D FROM '" + written + "'");
    EXPECT_EQ(q("MATCH (d:D) WHERE d.id = 2 RETURN d.j, typeof(d.j)"), "[1]|JSON");
    std::filesystem::remove_all(dir);
}

// DT-06: strings are cuDF columns (offsets + characters); a low-cardinality column that the cache
// keeps under pressure stays resident dictionary-encoded and readers decode it on the fly.
TEST_F(ExpressionE2E, ResidentStringsStayDictionaryEncoded) {
    const auto dir = std::filesystem::temp_directory_path() / ("creekdb_dict_" + std::to_string(getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto csv = (dir / "t.csv").string();
    {
        std::ofstream out(csv);
        out << "id,s\n";
        const char* words[] = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"};
        for (int i = 0; i < 400000; i++) {
            out << i << ',';
            if (i % 11 != 0) {
                out << words[i % 8];
            }
            out << '\n';
        }
    }
    const std::vector<std::string> queries = {
        "MATCH (t:T) RETURN t.s, count(*) ORDER BY t.s",
        "MATCH (t:T) WHERE t.s = 'gamma' OR t.s STARTS WITH 'e' RETURN count(*), min(t.id), max(t.id)",
        "MATCH (t:T) RETURN sum(size(upper(t.s))), count(t.s), min(concat(t.s, 'x')), max(t.s)",
        "MATCH (t:T) WHERE t.id % 50000 = 0 RETURN t.id, t.s, upper(t.s) ORDER BY t.id",
    };
    const auto runAll = [&](Connection& c) {
        std::vector<std::string> out;
        for (const auto& text : queries) {
            auto r = c.query(text);
            EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
            out.push_back(r->isSuccess() ? r->toString() : "");
        }
        return out;
    };
    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    config.segmentSizeLog2 = 14;
    std::vector<std::string> expected;
    {
        Database database((dir / "db").string(), config);
        Connection c(&database);
        ASSERT_TRUE(c.query("CREATE NODE TABLE T(id INT64, s STRING, PRIMARY KEY(id))")->isSuccess());
        auto copied = c.query("COPY T FROM '" + csv + "' (HEADER=true)");
        ASSERT_TRUE(copied->isSuccess()) << copied->getErrorMessage();
        expected = runAll(c); // plain chunks: the cache has room
    }
    config.gpuCacheLimit = uint64_t{3} << 20; // about half of the plain data
    Database database((dir / "db").string(), config);
    Connection c(&database);
    EXPECT_EQ(runAll(c), expected);
    auto dictionary = c.query("CALL storage_info('T') WHERE column_name = 's' AND compression = 'DICT' RETURN count(*)");
    ASSERT_TRUE(dictionary->isSuccess()) << dictionary->getErrorMessage();
    EXPECT_NE(dictionary->toString(), "0") << "no string chunk stayed dictionary-encoded";
    // Reads of resident dictionaries, again.
    EXPECT_EQ(runAll(c), expected);
    std::filesystem::remove_all(dir);
}

TEST_F(ExpressionE2E, AggregatesThroughRegistry) {
    auto& registry = FunctionRegistry::instance();
    if (!registry.hasAggregate("E2E_SPAN")) {
        AggregateFunction f;
        f.name = "E2E_SPAN";
        f.params = {TypeID::INT64};
        f.result = TypeID::INT64;
        f.impl = std::make_shared<SpanAggregate>();
        registry.addAggregate(f);
    }
    EXPECT_EQ(q("UNWIND [1, 1, 2, 2, 2] AS k UNWIND [k * 10, k * 3] AS v RETURN k, e2e_span(v), sum(v), "
                "count(DISTINCT v) ORDER BY k"),
        "1|7|26|2\n2|14|78|2");
    EXPECT_EQ(q("UNWIND [1.5, 2.5, 1.5] AS x RETURN sum(DISTINCT x), avg(x), collect(DISTINCT x) = [1.5, 2.5] OR "
                "collect(DISTINCT x) = [2.5, 1.5]"),
        "4.0|1.8333333333333333|true");
    EXPECT_EQ(q("UNWIND [9223372036854775807, -1] AS x RETURN sum(x)"), "9223372036854775806");
    EXPECT_EQ(q("UNWIND [to_int128(1), to_int128(2)] AS x RETURN sum(x), typeof(sum(x))"), "3|INT128");
}

} // namespace
