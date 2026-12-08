// RL-04..RL-07: window functions through creekdb::Connection, answers worked out by hand.
// window_diff_test.cpp compares random queries with DuckDB.

#include <gtest/gtest.h>

#include <limits>
#include <random>
#include <unordered_map>
#include <string>
#include <vector>

#include "db_util.h"
#include "main/query_result_impl.h"

using namespace creekdb;
using namespace creekdb::qtest;

namespace {

using Rows = std::vector<std::string>;

class WindowTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        db = new Database(":memory:", testConfig());
        Connection c(db);
        for (const char* text : {
                 // Transactions of two accounts. Ties and a NULL amount in account 1.
                 "CREATE NODE TABLE Tx(id INT64, acct INT64, amt INT64, w DOUBLE, d DECIMAL(10,2), who STRING, t TIMESTAMP, "
                 "day DATE, PRIMARY KEY(id))",
                 "CREATE (:Tx {id: 1, acct: 1, amt: 10, w: 1.5, d: 1.10, who: 'a', t: TIMESTAMP '2026-01-01 00:00:00', day: DATE '2026-01-01'})",
                 "CREATE (:Tx {id: 2, acct: 1, amt: 20, w: 2.5, d: 2.20, who: 'b', t: TIMESTAMP '2026-01-02 00:00:00', day: DATE '2026-01-31'})",
                 "CREATE (:Tx {id: 3, acct: 1, amt: 20, w: 3.5, d: 3.30, who: 'c', t: TIMESTAMP '2026-01-02 12:00:00', day: DATE '2026-02-28'})",
                 "CREATE (:Tx {id: 4, acct: 1, amt: 30, w: 4.5, d: 4.40, who: 'd', t: TIMESTAMP '2026-01-05 00:00:00', day: DATE '2026-03-31'})",
                 "CREATE (:Tx {id: 5, acct: 1, who: 'e'})",
                 "CREATE (:Tx {id: 6, acct: 2, amt: 5, w: 0.5, d: 0.50, who: 'f', t: TIMESTAMP '2026-01-01 00:00:00', day: DATE '2026-01-01'})",
                 "CREATE (:Tx {id: 7, acct: 2, amt: 5, w: 0.25, d: 0.25, who: 'g', t: TIMESTAMP '2026-01-03 00:00:00', day: DATE '2026-01-03'})",
             }) {
            auto r = c.query(text);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
    }
    static void TearDownTestSuite() {
        delete db;
        db = nullptr;
    }
    void SetUp() override { conn = std::make_unique<Connection>(db); }

    Rows rows(const std::string& q) {
        auto r = conn->query(q);
        EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
        Rows out;
        if (!r->isSuccess()) {
            return out;
        }
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            std::string row;
            for (uint64_t j = 0; j < r->getNumColumns(); j++) {
                row += (j ? "|" : "") + r->getValue(i, j).toString();
            }
            out.push_back(row);
        }
        return out;
    }
    std::string text(const std::string& q) {
        auto r = conn->query(q);
        EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "";
    }
    void expectError(const std::string& q, const std::string& part) {
        auto r = conn->query(q);
        EXPECT_FALSE(r->isSuccess()) << q;
        EXPECT_NE(r->getErrorMessage().find(part), std::string::npos) << q << "\n" << r->getErrorMessage();
    }

    static Database* db;
    std::unique_ptr<Connection> conn;
};

Database* WindowTest::db = nullptr;

// ---- RL-04 ------------------------------------------------------------------------------------

TEST_F(WindowTest, Ranking) {
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.id, rank() OVER (PARTITION BY x.acct ORDER BY x.amt), "
                   "dense_rank() OVER (PARTITION BY x.acct ORDER BY x.amt), "
                   "row_number() OVER (PARTITION BY x.acct ORDER BY x.amt, x.id) ORDER BY x.id"),
        (Rows{"1|1|1|1", "2|2|2|2", "3|2|2|3", "4|4|3|4", "5|5|4|5", "6|1|1|1", "7|1|1|2"}));
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.id, percent_rank() OVER (PARTITION BY x.acct ORDER BY x.amt), "
                   "cume_dist() OVER (PARTITION BY x.acct ORDER BY x.amt) ORDER BY x.id"),
        (Rows{"1|0.0|0.2", "2|0.25|0.6", "3|0.25|0.6", "4|0.75|0.8", "5|1.0|1.0", "6|0.0|1.0", "7|0.0|1.0"}));
    // Sizes 3, 2: the first buckets take the remainder. More buckets than rows: one row each.
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, ntile(2) OVER (ORDER BY x.id), ntile(7) OVER (ORDER BY x.id) ORDER BY x.id"),
        (Rows{"1|1|1", "2|1|2", "3|1|3", "4|2|4", "5|2|5"}));
    expectError("MATCH (x:Tx) RETURN ntile(0) OVER (ORDER BY x.id)", "buckets");
}

// Peers: rows equal on the order keys rank alike, and without ORDER BY all rows of a partition are peers.
TEST_F(WindowTest, PeersWithoutOrderBy) {
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.acct, rank() OVER (PARTITION BY x.acct), dense_rank() OVER (PARTITION BY x.acct), "
                   "percent_rank() OVER (PARTITION BY x.acct), cume_dist() OVER (PARTITION BY x.acct), "
                   "count(*) OVER (PARTITION BY x.acct), sum(x.amt) OVER (PARTITION BY x.acct) ORDER BY x.id"),
        (Rows{"1|1|1|0.0|1.0|5|80", "1|1|1|0.0|1.0|5|80", "1|1|1|0.0|1.0|5|80", "1|1|1|0.0|1.0|5|80", "1|1|1|0.0|1.0|5|80",
            "2|1|1|0.0|1.0|2|10", "2|1|1|0.0|1.0|2|10"}));
    // Keeps arrival order: numbers follow an earlier ORDER BY.
    EXPECT_EQ(rows("MATCH (x:Tx) WITH x ORDER BY x.id DESC RETURN x.id, row_number() OVER () AS n ORDER BY n"),
        (Rows{"7|1", "6|2", "5|3", "4|4", "3|5", "2|6", "1|7"}));
}

TEST_F(WindowTest, NullIsTheLargestValue) {
    // Ascending: NULL last. Descending: NULL first, as in ORDER BY (SPEC_DECISIONS W1).
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, rank() OVER (ORDER BY x.amt), rank() OVER (ORDER BY x.amt DESC) ORDER BY x.id"),
        (Rows{"1|1|5", "2|2|3", "3|2|3", "4|4|2", "5|5|1"}));
    // NULL partition keys are one partition; NULLs are peers.
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.id >= 4 RETURN x.id, count(*) OVER (PARTITION BY x.amt), rank() OVER (PARTITION BY x.acct ORDER BY x.w) ORDER BY x.id"),
        (Rows{"4|1|1", "5|1|2", "6|2|2", "7|2|1"}));
}

// ---- RL-05 ------------------------------------------------------------------------------------

TEST_F(WindowTest, LagLead) {
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.id, lag(x.amt) OVER (PARTITION BY x.acct ORDER BY x.id), "
                   "lead(x.amt) OVER (PARTITION BY x.acct ORDER BY x.id) ORDER BY x.id"),
        (Rows{"1||20", "2|10|20", "3|20|30", "4|20|", "5|30|", "6||5", "7|5|"}));
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.id, lag(x.amt, 2, -1) OVER (PARTITION BY x.acct ORDER BY x.id), "
                   "lead(x.who, 3, 'none') OVER (ORDER BY x.id), lag(x.id, 0) OVER (ORDER BY x.id) ORDER BY x.id"),
        (Rows{"1|-1|d|1", "2|-1|e|2", "3|10|f|3", "4|20|g|4", "5|20|none|5", "6|-1|none|6", "7|-1|none|7"}));
    // The default's type widens the result.
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 2 RETURN lag(x.amt, 1, 0.5) OVER (ORDER BY x.id) ORDER BY x.id"), (Rows{"0.5", "5.0"}));
}

TEST_F(WindowTest, FirstLastNth) {
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, first_value(x.who) OVER (ORDER BY x.id), "
                   "last_value(x.who) OVER (ORDER BY x.id), nth_value(x.who, 2) OVER (ORDER BY x.id) ORDER BY x.id"),
        (Rows{"1|a|a|", "2|a|b|b", "3|a|c|b", "4|a|d|b", "5|a|e|b"}));
    // Default frame ends at the last peer: 20 and 20 see the later one.
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 AND x.id < 4 RETURN x.id, last_value(x.id) OVER (ORDER BY x.amt) ORDER BY x.id"),
        (Rows{"1|1", "2|3", "3|3"}));
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, first_value(x.id) OVER (ORDER BY x.id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING), "
                   "last_value(x.id) OVER (ORDER BY x.id ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING), "
                   "nth_value(x.id, 3) OVER (ORDER BY x.id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) ORDER BY x.id"),
        (Rows{"1|1|3|3", "2|1|4|4", "3|2|5|5", "4|3|5|", "5|4||"}));
    expectError("MATCH (x:Tx) RETURN nth_value(x.id, 0) OVER (ORDER BY x.id)", "NTH_VALUE");
}

// ---- RL-06 ------------------------------------------------------------------------------------

TEST_F(WindowTest, DefaultFrames) {
    // With ORDER BY: to the last peer. Without: the partition. NULL arguments are ignored; a frame
    // with nothing to sum is NULL, COUNT is 0.
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, sum(x.amt) OVER (ORDER BY x.amt), count(x.amt) OVER (ORDER BY x.amt), "
                   "count(*) OVER (ORDER BY x.amt), avg(x.amt) OVER (ORDER BY x.amt), min(x.amt) OVER (ORDER BY x.amt DESC), "
                   "max(x.who) OVER () ORDER BY x.id"),
        (Rows{"1|10|1|1|10.0|10|e", "2|50|3|3|16.666666666666668|20|e", "3|50|3|3|16.666666666666668|20|e", "4|80|4|4|20.0|30|e", "5|80|4|5|20.0||e"}));
}

TEST_F(WindowTest, RowsFrames) {
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, "
                   "sum(x.amt) OVER (ORDER BY x.id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING), "
                   "sum(x.amt) OVER (ORDER BY x.id ROWS UNBOUNDED PRECEDING), "
                   "sum(x.amt) OVER (ORDER BY x.id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING), "
                   "count(*) OVER (ORDER BY x.id ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING), "
                   "sum(x.amt) OVER (ORDER BY x.id ROWS BETWEEN 3 FOLLOWING AND 4 FOLLOWING), "
                   "max(x.amt) OVER (ORDER BY x.id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) ORDER BY x.id"),
        (Rows{"1|30|10|80|0|30|10", "2|50|30|70|1||20", "3|70|50|50|2||20", "4|50|80|30|2||30", "5|30|80||2||30"}));
    expectError("MATCH (x:Tx) RETURN sum(x.amt) OVER (ROWS BETWEEN x.id PRECEDING AND CURRENT ROW)", "constant or a parameter");
    expectError("MATCH (x:Tx) RETURN sum(x.amt) OVER (ROWS BETWEEN CURRENT ROW AND 1 PRECEDING)", "preceding");
    expectError("MATCH (x:Tx) RETURN sum(x.amt) OVER (ROWS UNBOUNDED FOLLOWING)", "UNBOUNDED FOLLOWING");
    auto p = conn->prepare("MATCH (x:Tx) RETURN sum(x.amt) OVER (ORDER BY x.id ROWS BETWEEN $n PRECEDING AND CURRENT ROW)");
    auto r = conn->execute(p.get(), {{"n", Value(int64_t{-1})}});
    EXPECT_FALSE(r->isSuccess());
    EXPECT_NE(r->getErrorMessage().find("negative"), std::string::npos) << r->getErrorMessage();
}

TEST_F(WindowTest, RangeOverNumbers) {
    // amt: 10 20 20 30 NULL. A NULL key's frame is its peers; other rows' bounded sides leave NULL
    // keys out; UNBOUNDED takes them in.
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, "
                   "count(*) OVER (ORDER BY x.amt RANGE BETWEEN 10 PRECEDING AND CURRENT ROW), "
                   "count(*) OVER (ORDER BY x.amt RANGE BETWEEN 5 FOLLOWING AND 10 FOLLOWING), "
                   "count(*) OVER (ORDER BY x.amt RANGE BETWEEN 10 FOLLOWING AND UNBOUNDED FOLLOWING), "
                   "count(*) OVER (ORDER BY x.amt DESC RANGE BETWEEN 10 PRECEDING AND 0 FOLLOWING), "
                   "sum(x.amt) OVER (ORDER BY x.amt RANGE BETWEEN UNBOUNDED PRECEDING AND 5 PRECEDING) ORDER BY x.id"),
        (Rows{"1|1|2|4|3|", "2|3|1|2|3|10", "3|3|1|2|3|10", "4|3|0|1|1|50", "5|1|1|1|1|80"}));
    // 0 PRECEDING is where CURRENT ROW and 0 FOLLOWING are: peers included (DuckDB 1.2.2 leaves them out).
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, count(*) OVER (ORDER BY x.amt RANGE BETWEEN UNBOUNDED PRECEDING AND 0 PRECEDING), "
                   "count(*) OVER (ORDER BY x.amt RANGE BETWEEN UNBOUNDED PRECEDING AND 0 FOLLOWING), count(*) OVER (ORDER BY x.amt) ORDER BY x.id"),
        (Rows{"1|1|1|1", "2|3|3|3", "3|3|3|3", "4|4|4|4", "5|5|5|5"}));
    // Over DOUBLE and DECIMAL keys; the offset's type widens the key.
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 AND x.id < 5 RETURN x.id, count(*) OVER (ORDER BY x.w RANGE BETWEEN 1.5 PRECEDING AND CURRENT ROW), "
                   "count(*) OVER (ORDER BY x.d RANGE BETWEEN 1.15 PRECEDING AND CURRENT ROW), "
                   "count(*) OVER (ORDER BY x.amt RANGE BETWEEN 9.5 PRECEDING AND CURRENT ROW) ORDER BY x.id"),
        (Rows{"1|1|1|1", "2|2|2|2", "3|2|2|2", "4|2|2|1"}));
    expectError("MATCH (x:Tx) RETURN count(*) OVER (ORDER BY x.amt, x.id RANGE BETWEEN 1 PRECEDING AND CURRENT ROW)", "exactly one ORDER BY");
    expectError("MATCH (x:Tx) RETURN count(*) OVER (ORDER BY x.who RANGE BETWEEN 1 PRECEDING AND CURRENT ROW)", "RANGE");
    expectError("MATCH (x:Tx) RETURN count(*) OVER (ORDER BY x.amt RANGE BETWEEN -1 PRECEDING AND CURRENT ROW)", "negative");
}

TEST_F(WindowTest, RangeOverTime) {
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 RETURN x.id, "
                   "count(*) OVER (ORDER BY x.t RANGE BETWEEN INTERVAL('1 day') PRECEDING AND CURRENT ROW), "
                   "sum(x.amt) OVER (ORDER BY x.t RANGE BETWEEN INTERVAL('36 hours') PRECEDING AND INTERVAL('12 hours') FOLLOWING), "
                   "count(*) OVER (ORDER BY x.t DESC RANGE BETWEEN CURRENT ROW AND INTERVAL('1 day') FOLLOWING) ORDER BY x.id"),
        (Rows{"1|1|10|1", "2|2|50|2", "3|2|50|2", "4|1|30|1", "5|1||1"}));
    // Months have no fixed length: DATE keys, calendar arithmetic. 03-31 minus a month is 02-28.
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 AND x.id < 5 RETURN x.id, "
                   "count(*) OVER (ORDER BY x.day RANGE BETWEEN INTERVAL('1 month') PRECEDING AND CURRENT ROW) ORDER BY x.id"),
        (Rows{"1|1", "2|2", "3|2", "4|2"}));
    expectError("MATCH (x:Tx) RETURN count(*) OVER (ORDER BY x.t RANGE BETWEEN 1 PRECEDING AND CURRENT ROW)", "INTERVAL");
}

// The aggregates' rules (OP-12, EE-34): exact integers, an overflow error beyond INT64, DECIMAL without
// DOUBLE, and a whole partition is GROUP BY to the bit.
TEST_F(WindowTest, SumsFollowTheAggregates) {
    EXPECT_EQ(rows("UNWIND [9007199254740993, 1, -9007199254740993, 2] AS v WITH v RETURN sum(v) OVER (ORDER BY v ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) ORDER BY v"),
        (Rows{"-9007199254740992", "-9007199254740990", "9007199254740996", "9007199254740995"}));
    // The running sum passes INT64 and comes back: only a frame's own sum counts.
    EXPECT_EQ(rows("UNWIND [9223372036854775807, 9223372036854775807, -9223372036854775807, -9223372036854775807] AS v "
                   "WITH v, row_number() OVER () AS i RETURN sum(v) OVER (ORDER BY i ROWS BETWEEN CURRENT ROW AND CURRENT ROW) ORDER BY i"),
        (Rows{"9223372036854775807", "9223372036854775807", "-9223372036854775807", "-9223372036854775807"}));
    expectError("UNWIND [9223372036854775807, 1] AS v RETURN sum(v) OVER ()", "INT64");
    expectError("UNWIND [9223372036854775807, 1] AS v RETURN sum(v) OVER (ORDER BY v ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)", "INT64");
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 1 AND x.id < 5 RETURN x.id, sum(x.d) OVER (ORDER BY x.id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) ORDER BY x.id"),
        (Rows{"1|1.10", "2|3.30", "3|5.50", "4|7.70"}));
    // Floats that do not add up the same way in any order.
    Connection c(db);
    std::string list = "[";
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> value(-1e9, 1e9);
    for (int i = 0; i < 2000; i++) {
        list += (i ? ", " : "") + std::to_string(value(rng)) + (i % 3 == 0 ? "e10" : "e-3");
    }
    list += "]";
    const auto base = "UNWIND " + list + " AS v WITH v, size(CAST(v AS STRING)) % 13 AS k ";
    auto whole = rows(base + "RETURN DISTINCT k, sum(v) OVER (PARTITION BY k), avg(v) OVER (PARTITION BY k) ORDER BY k");
    auto grouped = rows(base + "RETURN k, sum(v), avg(v) ORDER BY k");
    EXPECT_EQ(whole, grouped);
}

// A frame's float sum subtracts nothing: 1e300 long gone from the frame leaves no trace in it.
TEST_F(WindowTest, FloatFramesDoNotSubtract) {
    EXPECT_EQ(rows("UNWIND [1e300, 1.0, 1.0, 1.0] AS v WITH v, row_number() OVER () AS i "
                   "RETURN sum(v) OVER (ORDER BY i ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS s ORDER BY i"),
        (Rows{"1e+300", "1e+300", "2.0", "2.0"}));
}

// ---- RL-07 ------------------------------------------------------------------------------------

TEST_F(WindowTest, OverAggregates) {
    // Ranks of the groups: the spec's own example.
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.acct AS a, sum(x.amt) AS s, rank() OVER (ORDER BY sum(x.amt) DESC) AS r, "
                   "sum(sum(x.amt)) OVER () AS total, lag(count(*)) OVER (ORDER BY x.acct) AS before ORDER BY a"),
        (Rows{"1|80|1|90|", "2|10|2|90|5"}));
    // Over a key expression and a later ORDER BY reading the result.
    EXPECT_EQ(rows("MATCH (x:Tx) WITH x.acct % 2 AS odd, count(*) AS c RETURN odd, c, dense_rank() OVER (ORDER BY c) AS r ORDER BY r"),
        (Rows{"0|2|1", "1|5|2"}));
    expectError("MATCH (x:Tx) RETURN x.acct, sum(x.amt), rank() OVER (ORDER BY x.id)", "grouping keys");
}

TEST_F(WindowTest, InOrderByAndWith) {
    // Top row per account: the usual reason to want a window function in WITH.
    EXPECT_EQ(rows("MATCH (x:Tx) WITH x, row_number() OVER (PARTITION BY x.acct ORDER BY x.amt DESC, x.id) AS n WHERE n = 2 RETURN x.id ORDER BY x.id"),
        (Rows{"4", "7"}));
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.id ORDER BY rank() OVER (PARTITION BY x.acct ORDER BY x.id DESC), x.id LIMIT 3"),
        (Rows{"5", "7", "4"}));
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.id AS i, x.acct AS a ORDER BY sum(i) OVER (PARTITION BY a) DESC, i DESC LIMIT 2"),
        (Rows{"5|1", "4|1"}));
    // WHERE after WITH must see the window's rows; LIMIT must not cut them.
    EXPECT_EQ(rows("MATCH (x:Tx) WITH x, count(*) OVER () AS c WHERE x.acct = 2 RETURN x.id, c ORDER BY x.id"), (Rows{"6|7", "7|7"}));
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN count(*) OVER () AS c LIMIT 1"), (Rows{"7"}));
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN DISTINCT x.acct, count(*) OVER (PARTITION BY x.acct) ORDER BY x.acct"), (Rows{"1|5", "2|2"}));
    EXPECT_EQ(rows("MATCH (x:Tx) RETURN x.id, rank() OVER (ORDER BY x.id) + 1, CASE WHEN rank() OVER (ORDER BY x.id) = 1 THEN 'first' ELSE 'later' END ORDER BY x.id LIMIT 2"),
        (Rows{"1|2|first", "2|3|later"}));
}

// RL-01 and windows: in a correlated body each outer value is its own partition.
TEST_F(WindowTest, InSubqueries) {
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.id IN [1, 6] RETURN x.id, VALUE { MATCH (y:Tx) WHERE y.acct = x.acct "
                   "WITH y, row_number() OVER (ORDER BY y.id) AS n WHERE n = 2 RETURN y.id } ORDER BY x.id"),
        (Rows{"1|2", "6|7"}));
    EXPECT_EQ(rows("WITH top AS { MATCH (y:Tx) RETURN y.id AS id, rank() OVER (PARTITION BY y.acct ORDER BY y.id DESC) AS r } "
                   "LOAD FROM top WHERE r = 1 RETURN id ORDER BY id"),
        (Rows{"5", "7"}));
    expectError("MATCH (x:Tx) RETURN EXISTS { MATCH (y:Tx) WHERE rank() OVER (ORDER BY y.id) = 1 }", "Window functions");
}

// Whatever type comes in comes out; keys that are entities use their IDs.
TEST_F(WindowTest, OtherTypes) {
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 2 RETURN lag(x.t) OVER (ORDER BY x.id), first_value(x.day) OVER (ORDER BY x.id), "
                   "min(x.d) OVER (ORDER BY x.id), lead(x.d, 1, 9.5) OVER (ORDER BY x.id) ORDER BY x.id"),
        (Rows{"|2026-01-01|0.50|0.25", "2026-01-01 00:00:00|2026-01-01|0.25|9.5"}));
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 2 RETURN lag([x.id, x.acct]) OVER (ORDER BY x.id), first_value({a: x.id}) OVER (ORDER BY x.id) ORDER BY x.id"),
        (Rows{"|{a: 6}", "[6, 2]|{a: 6}"}));
    EXPECT_EQ(rows("MATCH (x:Tx) WHERE x.acct = 2 RETURN x.id, first_value(x) OVER (ORDER BY x).id, count(x) OVER (PARTITION BY x) ORDER BY x.id"),
        (Rows{"6|6|1", "7|6|1"}));
    EXPECT_EQ(rows("RETURN sum(NULL) OVER (), lag(NULL) OVER (), first_value(NULL) OVER ()"), (Rows{"||"}));
    // NaN is the largest number, as in the sort, in and out of frames.
    EXPECT_EQ(rows("UNWIND [1.0, CAST('nan' AS DOUBLE), 2.0] AS v WITH v RETURN min(v) OVER (ORDER BY v ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING), "
                   "max(v) OVER (ORDER BY v ROWS BETWEEN 1 PRECEDING AND CURRENT ROW), rank() OVER (ORDER BY v DESC), "
                   "count(*) OVER (ORDER BY v RANGE BETWEEN 0.5 PRECEDING AND CURRENT ROW) ORDER BY v"),
        (Rows{"1.0|1.0|3|1", "1.0|2.0|2|1", "2.0|nan|1|1"}));
}

TEST_F(WindowTest, WhereItIsAnError) {
    expectError("MATCH (x:Tx) WHERE rank() OVER (ORDER BY x.id) = 1 RETURN x.id", "Window functions");
    expectError("MATCH (x:Tx) WITH x WHERE rank() OVER (ORDER BY x.id) = 1 RETURN x.id", "Window functions");
    expectError("MATCH (x:Tx) RETURN sum(rank() OVER (ORDER BY x.id))", "aggregate");
    expectError("MATCH (x:Tx) RETURN sum(rank() OVER (ORDER BY x.id)) OVER ()", "nested");
    expectError("MATCH (x:Tx) RETURN rank() OVER (ORDER BY rank() OVER (ORDER BY x.id))", "nested");
    expectError("MATCH (x:Tx) RETURN rank() OVER (ORDER BY x.id) AS r ORDER BY sum(x.id) OVER (ORDER BY r)", "nested");
    expectError("MATCH (x:Tx) SET x.amt = rank() OVER (ORDER BY x.id)", "Window functions");
    expectError("MATCH (x:Tx) RETURN [v IN [1, 2] | rank() OVER (ORDER BY v)]", "Window functions");
    expectError("MATCH (x:Tx) RETURN rank()", "OVER");
    expectError("MATCH (x:Tx) RETURN upper(x.who) OVER ()", "not a window function");
    expectError("MATCH (x:Tx) RETURN count(DISTINCT x.id) OVER ()", "DISTINCT");
    expectError("MATCH (x:Tx) RETURN lag() OVER ()", "LAG");
    expectError("MATCH (x:Tx) RETURN DISTINCT x.id AS i ORDER BY rank() OVER (ORDER BY i)", "must be returned");
}

// OVER, PARTITION, ROWS, RANGE, PRECEDING, FOLLOWING and friends stay names.
TEST_F(WindowTest, KeywordsStayNames) {
    Connection c(db);
    for (const char* ddl : {"CREATE NODE TABLE rows(over INT64, partition INT64, range INT64, preceding INT64, following INT64, "
                            "unbounded INT64, current INT64, row INT64, PRIMARY KEY(over))",
             "CREATE (:rows {over: 1, partition: 2, range: 3, preceding: 4, following: 5, unbounded: 6, current: 7, row: 8})",
             "CREATE (:rows {over: 2, partition: 2, range: 1, preceding: 0, following: 0, unbounded: 0, current: 0, row: 0})"}) {
        auto r = c.query(ddl);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    }
    EXPECT_EQ(rows("MATCH (over:rows) WITH over AS rows, over.partition AS partition, over.range AS range WHERE rows.over = 1 "
                   "RETURN rows.over AS over, partition, range, range(1, 2) AS following"),
        (Rows{"1|2|3|[1, 2]"}));
    EXPECT_EQ(rows("MATCH (range:rows) RETURN range.over, rank() OVER (PARTITION BY range.partition ORDER BY range.range) AS over, "
                   "sum(range.preceding) OVER (ORDER BY range.over ROWS BETWEEN range(1, 2)[1] PRECEDING AND CURRENT ROW) AS rows ORDER BY over"),
        (Rows{"2|1|4", "1|2|4"}));
    auto r = c.query("DROP TABLE rows");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
}

TEST_F(WindowTest, SharesOneSortAndProfiles) {
    const auto two = "MATCH (x:Tx) RETURN x.id, rank() OVER (PARTITION BY x.acct ORDER BY x.amt), sum(x.amt) OVER (PARTITION BY x.acct ORDER BY x.amt), "
                     "lag(x.id) OVER (PARTITION BY x.acct ORDER BY x.amt), count(*) OVER (ORDER BY x.id)";
    auto plan = text(std::string("EXPLAIN ") + two);
    size_t windows = 0;
    for (auto at = plan.find("Window"); at != std::string::npos; at = plan.find("Window", at + 1)) {
        windows++;
    }
    EXPECT_EQ(windows, 2u) << plan;
    auto profile = text(std::string("PROFILE ") + two);
    EXPECT_NE(profile.find("Window"), std::string::npos) << profile;
    EXPECT_NE(text(std::string("EXPLAIN LOGICAL ") + two).find("WINDOW"), std::string::npos);
}

// RL-07: #q is one more partition key. Rows per set equal the single executions.
TEST_F(WindowTest, BatchEqualsOneByOne) {
    const char* queries[] = {
        "MATCH (x:Tx) WHERE x.acct = $a RETURN x.id, rank() OVER (ORDER BY x.amt), row_number() OVER (ORDER BY x.amt), "
        "sum(x.amt) OVER (ORDER BY x.id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING), sum(x.w) OVER (), lag(x.who, 1, 'none') OVER (ORDER BY x.id), "
        "cume_dist() OVER (ORDER BY x.amt), sum(x.w / 3) OVER (ORDER BY x.id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) ORDER BY x.id",
        "MATCH (x:Tx) WHERE x.id >= $a RETURN x.id, sum(x.amt) OVER (PARTITION BY x.acct ORDER BY x.id ROWS BETWEEN $a PRECEDING AND CURRENT ROW), "
        "count(*) OVER (ORDER BY x.amt RANGE BETWEEN $a PRECEDING AND CURRENT ROW), ntile($a) OVER (ORDER BY x.id) ORDER BY x.id",
        "MATCH (x:Tx) WHERE x.id > $a RETURN x.acct AS k, sum(x.amt) AS s, rank() OVER (ORDER BY sum(x.amt)) AS r ORDER BY k",
    };
    for (const auto* q : queries) {
        auto stmt = conn->prepare(q);
        ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
        std::vector<std::unordered_map<std::string, Value>> sets;
        for (int64_t a : {1, 2, 3}) {
            sets.push_back({{"a", Value(a)}});
        }
        auto batch = conn->executeBatch(stmt.get(), sets);
        ASSERT_TRUE(batch->isSuccess()) << q << "\n" << batch->getErrorMessage();
        std::vector<Rows> perSet(sets.size());
        for (uint64_t i = 0; i < batch->getNumRows(); i++) {
            std::string row;
            for (uint64_t j = 1; j < batch->getNumColumns(); j++) {
                row += (j > 1 ? "|" : "") + batch->getValue(i, j).toString();
            }
            perSet[static_cast<size_t>(batch->getValue(i, 0).template get<int64_t>())].push_back(row);
        }
        for (size_t s = 0; s < sets.size(); s++) {
            auto single = conn->execute(stmt.get(), sets[s]);
            ASSERT_TRUE(single->isSuccess()) << single->getErrorMessage();
            Rows expected;
            for (uint64_t i = 0; i < single->getNumRows(); i++) {
                std::string row;
                for (uint64_t j = 0; j < single->getNumColumns(); j++) {
                    row += (j ? "|" : "") + single->getValue(i, j).toString();
                }
                expected.push_back(row);
            }
            EXPECT_EQ(perSet[s], expected) << q << " set " << s;
        }
    }
}

// RL-07: at each instant, the snapshot's result; a window is per instant under SEQUENCED.
TEST_F(WindowTest, OverTemporalQueries) {
    Database temporal(":memory:", testConfig());
    Connection c(&temporal);
    auto run = [&](const std::string& q) {
        auto r = c.query(q);
        EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
        Rows out;
        if (r->isSuccess()) {
            for (uint64_t i = 0; i < r->getNumRows(); i++) {
                std::string row;
                for (uint64_t j = 0; j < r->getNumColumns(); j++) {
                    row += (j ? "|" : "") + r->getValue(i, j).toString();
                }
                out.push_back(row);
            }
        }
        return out;
    };
    run("CREATE NODE TABLE Acc(id INT64, bal INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("CREATE (:Acc {id: 1, bal: 10, vf: 0, vt: 10})");
    run("CREATE (:Acc {id: 2, bal: 20, vf: 5, vt: 15})");
    run("CREATE (:Acc {id: 3, bal: 30, vf: 0, vt: 20})");
    EXPECT_EQ(run("MATCH (a:Acc) AT VALID TIME 2 RETURN a.id, rank() OVER (ORDER BY a.bal DESC), sum(a.bal) OVER () ORDER BY a.id"),
        (Rows{"1|2|40", "3|1|40"}));
    EXPECT_EQ(run("MATCH (a:Acc) AT VALID TIME 7 RETURN a.id, rank() OVER (ORDER BY a.bal DESC), sum(a.bal) OVER () ORDER BY a.id"),
        (Rows{"1|3|60", "2|2|60", "3|1|60"}));
    // Per instant, then coalesced: account 3 ranks first in all of [0, 20); account 1 is second, then
    // third once account 2 appears; account 2 is second all its life.
    auto sequenced = run("SEQUENCED MATCH (a:Acc) RETURN _valid, a.id, rank() OVER (ORDER BY a.bal DESC) ORDER BY a.id, _valid");
    EXPECT_EQ(sequenced.size(), 4u);
    for (int t : {2, 7, 12, 17}) {
        auto snapshot = run("MATCH (a:Acc) AT VALID TIME " + std::to_string(t) + " RETURN a.id, rank() OVER (ORDER BY a.bal DESC) ORDER BY a.id");
        auto cut = run("SEQUENCED DURING PERIOD(" + std::to_string(t) + ", " + std::to_string(t + 1) +
                       ") MATCH (a:Acc) RETURN a.id, rank() OVER (ORDER BY a.bal DESC) ORDER BY a.id");
        ASSERT_EQ(cut.size(), snapshot.size()) << t;
        for (size_t i = 0; i < cut.size(); i++) {
            auto bar = cut[i].find('|');
            EXPECT_EQ(cut[i].substr(bar + 1), snapshot[i]) << t;
        }
    }
    // A SEQUENCED window over groups, in the same way.
    EXPECT_FALSE(run("SEQUENCED MATCH (a:Acc) RETURN a.id % 2 AS k, sum(a.bal) AS s, rank() OVER (ORDER BY sum(a.bal)) AS r ORDER BY k, _valid").empty());
}

// RL-07: past the budget it spills, and the rows do not change.
TEST_F(WindowTest, SpillsAtASmallBudget) {
    Database big(":memory:", testConfig());
    Connection c(&big);
    auto ok = [&](const std::string& q) {
        auto r = c.query(q);
        ASSERT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
    };
    ok("CREATE NODE TABLE T(id INT64, k INT64, x INT64, y DOUBLE, s STRING, PRIMARY KEY(id))");
    std::vector<std::vector<Value>> values;
    std::mt19937_64 rng(11);
    for (int64_t i = 0; i < 30000; i++) {
        const auto x = static_cast<int64_t>(rng() % 500);
        const auto k = static_cast<int64_t>(rng() % 40);
        values.push_back({Value(i), k == 0 ? Value::null(TypeID::INT64) : Value(k), x % 11 == 0 ? Value::null(TypeID::INT64) : Value(x),
            Value(static_cast<double>(x) / 8), Value("s" + std::to_string(x % 50))});
    }
    loadRows(big, "T", {TypeID::INT64, TypeID::INT64, TypeID::INT64, TypeID::DOUBLE, TypeID::STRING}, values);
    const char* queries[] = {
        // Keyed: whole partitions per range.
        "MATCH (t:T) RETURN t.id, rank() OVER (PARTITION BY t.k ORDER BY t.x), row_number() OVER (PARTITION BY t.k ORDER BY t.x), "
        "sum(t.x) OVER (PARTITION BY t.k), sum(t.y) OVER (PARTITION BY t.k ORDER BY t.x ROWS BETWEEN 2 PRECEDING AND 3 FOLLOWING), "
        "lag(t.s, 2, 'z') OVER (PARTITION BY t.k ORDER BY t.x), min(t.s) OVER (PARTITION BY t.k ORDER BY t.x), "
        "cume_dist() OVER (PARTITION BY t.k ORDER BY t.x) ORDER BY t.id",
        // One partition: sorted runs, everything across runs.
        "MATCH (t:T) RETURN t.id, row_number() OVER (ORDER BY t.x, t.id), rank() OVER (ORDER BY t.x), dense_rank() OVER (ORDER BY t.x), "
        "percent_rank() OVER (ORDER BY t.x), cume_dist() OVER (ORDER BY t.x), ntile(7) OVER (ORDER BY t.x, t.id), "
        "lag(t.id, 5) OVER (ORDER BY t.x, t.id), lead(t.id, 900, -1) OVER (ORDER BY t.x, t.id), "
        "first_value(t.id) OVER (ORDER BY t.x, t.id), last_value(t.id) OVER (ORDER BY t.x, t.id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING), "
        "nth_value(t.id, 3) OVER (ORDER BY t.x, t.id) ORDER BY t.id",
        "MATCH (t:T) RETURN t.id, sum(t.x) OVER (ORDER BY t.x), count(*) OVER (ORDER BY t.x), count(t.x) OVER (ORDER BY t.x), "
        "sum(t.x) OVER (ORDER BY t.id ROWS BETWEEN 1500 PRECEDING AND 1500 FOLLOWING), sum(t.x) OVER (), count(*) OVER (), "
        "min(t.x) OVER (ORDER BY t.id ROWS UNBOUNDED PRECEDING), max(t.s) OVER (ORDER BY t.id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING), "
        "max(t.x) OVER (ORDER BY t.x RANGE BETWEEN 3 PRECEDING AND 3 FOLLOWING), count(*) OVER (ORDER BY t.x RANGE BETWEEN 3 PRECEDING AND CURRENT ROW) ORDER BY t.id",
        // One partition, a few peer groups far larger than a run.
        "MATCH (t:T) RETURN t.id, rank() OVER (ORDER BY t.x % 3), dense_rank() OVER (ORDER BY t.x % 3), cume_dist() OVER (ORDER BY t.x % 3), "
        "sum(t.x) OVER (ORDER BY t.x % 3), count(*) OVER (ORDER BY t.x % 3 RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING), "
        "min(t.id) OVER (ORDER BY t.x % 3), first_value(t.k) OVER (ORDER BY t.x % 3, t.k, t.id) ORDER BY t.id",
    };
    for (const auto* q : queries) {
        auto expected = c.query(q);
        ASSERT_TRUE(expected->isSuccess()) << q << "\n" << expected->getErrorMessage();
        const auto answer = expected->toString();
        ok("CALL gpu_memory_limit=3000000");
        auto spilled = c.query(q);
        ASSERT_TRUE(spilled->isSuccess()) << q << "\n" << spilled->getErrorMessage();
        EXPECT_EQ(spilled->toString(), answer) << q;
        auto profile = c.query(std::string("PROFILE ") + q);
        ASSERT_TRUE(profile->isSuccess());
        EXPECT_NE(profile->toString().find("spilled to"), std::string::npos) << profile->toString();
        ok("CALL gpu_memory_limit=0");
    }
}

// Results do not depend on chunking or arrival: segments of 32 rows against the default.
TEST_F(WindowTest, SameAnswerWhateverTheChunks) {
    SystemConfig small = testConfig();
    small.segmentSizeLog2 = 5;
    Database a(":memory:", small);
    Database b(":memory:", testConfig());
    std::vector<std::vector<Value>> values;
    std::mt19937_64 rng(5);
    for (int64_t i = 0; i < 2000; i++) {
        const auto x = static_cast<int64_t>(rng() % 50);
        values.push_back({Value(i), Value(static_cast<int64_t>(rng() % 7)), x % 11 == 0 ? Value::null(TypeID::INT64) : Value(x),
            Value(static_cast<double>(x) * 1e15 / 3), Value("s" + std::to_string(x % 5))});
    }
    std::vector<std::vector<Value>> shuffled = values;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    Connection ca(&a), cb(&b);
    for (auto* c : {&ca, &cb}) {
        auto r = c->query("CREATE NODE TABLE T(id INT64, k INT64, x INT64, y DOUBLE, s STRING, PRIMARY KEY(id))");
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    }
    const std::vector<LogicalType> types{TypeID::INT64, TypeID::INT64, TypeID::INT64, TypeID::DOUBLE, TypeID::STRING};
    loadRows(a, "T", types, values);
    loadRows(b, "T", types, shuffled);
    // Ties on x on purpose: row numbers, floats and frames all see one order.
    for (const char* q : {
             "MATCH (t:T) RETURN t.id, row_number() OVER (PARTITION BY t.k ORDER BY t.x), sum(t.y) OVER (PARTITION BY t.k ORDER BY t.x ROWS BETWEEN 3 PRECEDING AND 1 FOLLOWING), "
             "sum(t.y) OVER (PARTITION BY t.k ORDER BY t.x), avg(t.y) OVER (PARTITION BY t.k), lag(t.id) OVER (PARTITION BY t.k ORDER BY t.x), ntile(3) OVER (ORDER BY t.x) ORDER BY t.id",
             "MATCH (t:T) WHERE t.x > 10 RETURN t.id, row_number() OVER (ORDER BY t.s), first_value(t.id) OVER (ORDER BY t.s), sum(t.y) OVER (ORDER BY t.s ROWS UNBOUNDED PRECEDING) ORDER BY t.id",
         }) {
        auto ra = ca.query(q);
        auto rb = cb.query(q);
        ASSERT_TRUE(ra->isSuccess()) << ra->getErrorMessage();
        ASSERT_TRUE(rb->isSuccess()) << rb->getErrorMessage();
        EXPECT_EQ(ra->toString(), rb->toString()) << q;
    }
}

} // namespace
