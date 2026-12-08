// Regressions for the defects logged as known_defect in issues/ledger.jsonl: valid queries that
// answered wrongly or failed. Expected answers come from the spec, DuckDB or a hand computation, as
// each test says.

#include <gtest/gtest.h>

#include <algorithm>

#include "db_util.h"
#include "processor/spill.h"

using namespace creekdb;
using namespace creekdb::qtest;

namespace {

void run(Connection& c, const std::string& text) {
    auto r = c.query(text);
    ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
}

using Rows = std::vector<std::string>;

Rows rows(Connection& c, const std::string& text) {
    auto r = c.query(text);
    EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    if (!r->isSuccess()) {
        return {};
    }
    auto out = resultRows(*r);
    std::sort(out.begin(), out.end());
    return out;
}

std::string errorOf(Connection& c, const std::string& text) {
    auto r = c.query(text);
    return r->isSuccess() ? "" : r->getErrorMessage();
}

// Every way of executing an expression has to give the same answer.
void withEachExpressionEngine(Connection& c, const std::function<void()>& body) {
    for (const char* jit : {"false", "true"}) {
        SCOPED_TRACE(std::string("gpu_jit ") + jit);
        run(c, std::string("CALL gpu_jit=") + jit);
        run(c, "CALL gpu_jit_threshold=0");
        body();
    }
}

class CaseByRows : public ::testing::Test {
protected:
    void SetUp() override {
        db = std::make_unique<Database>(":memory:", testConfig());
        c = std::make_unique<Connection>(db.get());
        run(*c, "CREATE NODE TABLE T(id INT64, x INT64, big INT64, s STRING, l INT64[], PRIMARY KEY(id))");
        run(*c, "CREATE (:T {id: 0, x: 0, big: 1, s: 'a', l: [1, 2]})");
        run(*c, "CREATE (:T {id: 1, x: 2, big: 300, s: 'b', l: [3]})");
        run(*c, "CREATE (:T {id: 2, x: 5, big: 2, s: NULL, l: NULL})");
        run(*c, "CREATE (:T {id: 3, x: NULL, big: 4, s: 'd', l: []})");
    }
    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> c;
};

// cuDF mixes validity bits into the hash of a nested value only when the table holds a NULL, so the same
// list landed in different partitions depending on what else was in its chunk, and a spilled DISTINCT
// returned it twice (found with CY-96).
TEST(SpillPartitionsTest, EqualNestedRowsMeetWhateverElseTheirChunkHolds) {
    Database db(":memory:", testConfig());
    (void)db;
    const auto type = LogicalType::list(TypeID::INT64);
    const auto list = Value::nested(type, {Value(int64_t{1}), Value(int64_t{2})});
    auto withNull = processor::makeColumn({list, Value::null(type)}, type);
    auto withoutNull = processor::makeColumn({list}, type);
    processor::SpillPartitions parts(16);
    parts.addHashed(cudf::table_view({withNull->view()}), {0});
    parts.addHashed(cudf::table_view({withoutNull->view()}), {0});
    int holding = 0;
    for (int p = 0; p < parts.size(); p++) {
        cudf::size_type rows = 0;
        for (const auto& piece : parts.pieces(p)) {
            rows += piece.numRows();
        }
        holding += rows == 2 || rows == 3 ? 1 : 0; // the two copies together, maybe with the NULL row
    }
    EXPECT_EQ(holding, 1);
}

} // namespace

// The ledger's query: WHEN true takes every row, so the ELSE never runs. The CAST of big to INT8 in
// that ELSE overflows on the row with 300.
TEST_F(CaseByRows, ConstantWhenSkipsTheOtherBranch) {
    withEachExpressionEngine(*c, [&] {
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN true THEN to_int8(t.id) ELSE t.big END"),
            (Rows{"0|0", "1|1", "2|2", "3|3"}));
    });
}

// DuckDB: SELECT CASE WHEN x <> 0 THEN 10 // x ELSE -1 END answers without an error, and so does
// PostgreSQL: a THEN runs only on the rows that take it.
TEST_F(CaseByRows, ThenRunsOnlyOnItsRows) {
    withEachExpressionEngine(*c, [&] {
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN t.x <> 0 THEN 10 / t.x ELSE -1 END"),
            (Rows{"0|-1", "1|5", "2|2", "3|-1"}));
        // ELSE: rows no WHEN took; NULL is not true.
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN t.x = 0 THEN -1 ELSE 10 / t.x END"),
            (Rows{"0|-1", "1|5", "2|2", "3|"}));
    });
}

// A later WHEN only sees the rows earlier ones did not take.
TEST_F(CaseByRows, LaterWhenRunsOnlyOnRowsLeft) {
    withEachExpressionEngine(*c, [&] {
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN t.x = 0 THEN 'zero' "
                           "WHEN 10 / t.x = 5 THEN 'two' WHEN t.x IS NULL THEN 'null' ELSE 'other' END"),
            (Rows{"0|zero", "1|two", "2|other", "3|null"}));
    });
}

// An error on a row that does reach the branch stays an error.
TEST_F(CaseByRows, ARowThatTakesTheBranchStillFails) {
    withEachExpressionEngine(*c, [&] {
        EXPECT_NE(errorOf(*c, "MATCH (t:T) RETURN CASE WHEN t.id < 2 THEN 10 / t.x ELSE 0 END").find("zero"),
            std::string::npos);
        EXPECT_NE(errorOf(*c, "MATCH (t:T) RETURN CASE WHEN t.id > 2 THEN 0 ELSE 10 / t.x END").find("zero"),
            std::string::npos);
    });
}

// The result types that do not fit one kernel: text, lists, structs.
TEST_F(CaseByRows, NestedAndTextResults) {
    withEachExpressionEngine(*c, [&] {
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN t.x <> 0 THEN t.s + string(10 / t.x) ELSE 'none' END"),
            (Rows{"0|none", "1|b5", "2|", "3|none"}));
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN t.x <> 0 THEN [10 / t.x] ELSE t.l END"),
            (Rows{"0|[1, 2]", "1|[5]", "2|[2]", "3|[]"}));
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN t.x <> 0 THEN {a: 10 / t.x, b: t.s} END"),
            (Rows{"0|", "1|{a: 5, b: b}", "2|{a: 2, b: }", "3|"}));
    });
}

// Inside a lambda the rows are list elements and the variable has to follow them.
TEST_F(CaseByRows, InsideALambda) {
    withEachExpressionEngine(*c, [&] {
        EXPECT_EQ(rows(*c, "RETURN list_transform([0, 2, 5], x -> CASE WHEN x <> 0 THEN 10 / x ELSE -1 END)"),
            (Rows{"[-1, 5, 2]"}));
        EXPECT_EQ(rows(*c, "MATCH (t:T) WHERE t.id = 0 RETURN list_transform([0, 2, 5], y -> "
                           "CASE WHEN y <> t.x THEN 10 / (y - t.x) ELSE t.big END)"),
            (Rows{"[1, 5, 2]"}));
    });
}

// One CASE inside another, over no rows and with all conditions constant.
TEST_F(CaseByRows, EdgeShapes) {
    withEachExpressionEngine(*c, [&] {
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN t.x IS NULL THEN 0 ELSE "
                           "CASE WHEN t.x <> 0 THEN 10 / t.x ELSE -1 END END"),
            (Rows{"0|-1", "1|5", "2|2", "3|0"}));
        EXPECT_EQ(rows(*c, "MATCH (t:T) WHERE t.id > 100 RETURN CASE WHEN t.x > 0 THEN to_int8(300) ELSE 1 END"), Rows{});
        EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN false THEN to_int8(300) ELSE t.x END"),
            (Rows{"0|0", "1|2", "2|5", "3|"}));
        EXPECT_EQ(rows(*c, "MATCH (t:T) WITH t WHERE t.id = 1 RETURN CASE WHEN t.x > 100 THEN to_int8(300) ELSE 7 END"),
            Rows{"7"});
    });
}

// A side effect happens only for rows that reach it, also when no branch fails.
TEST_F(CaseByRows, VolatileBranchRunsOnlyOnItsRows) {
    run(*c, "CREATE SEQUENCE seq START 1");
    EXPECT_EQ(rows(*c, "MATCH (t:T) RETURN t.id, CASE WHEN t.id = 2 THEN nextval('seq') ELSE 0 END"),
        (Rows{"0|0", "1|0", "2|1", "3|0"}));
    EXPECT_EQ(rows(*c, "RETURN nextval('seq')"), Rows{"2"});
}

// AVG of integers is the exact sum over the count, as in DuckDB:
//   SELECT avg(v) FROM (VALUES (9223372036854775807), (-9223372036854775808)) t(v)  ->  -0.5
TEST(AvgExact, IntegerSumDoesNotGoThroughDouble) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, g INT64, i64 INT64, i32 INT32, u64 UINT64, d DECIMAL(20,2), PRIMARY KEY(id))");
    run(c, "CREATE (:T {id: 1, g: 1, i64: 9223372036854775807, i32: 2147483647, u64: 18446744073709551615, "
           "d: CAST('90000000000000000.01' AS DECIMAL(20,2))})");
    run(c, "CREATE (:T {id: 2, g: 1, i64: -9223372036854775808, i32: 2147483647, u64: 18446744073709551615, "
           "d: CAST('0.02' AS DECIMAL(20,2))})");
    run(c, "CREATE (:T {id: 3, g: 2, i64: 9007199254740993, i32: 1, u64: 1, d: CAST('0.01' AS DECIMAL(20,2))})");
    run(c, "CREATE (:T {id: 4, g: 2, i64: 9007199254740994, i32: NULL, u64: NULL, d: NULL})");
    run(c, "CREATE (:T {id: 5, g: 3, i64: NULL, i32: NULL, u64: NULL, d: NULL})");
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN sum(a.i64), avg(a.i64)"), Rows{"-1|-0.5"});
    // Each as DuckDB 1.5 answers. The mean of 2^53 + 1 and 2^53 + 2 is 2^53 + 1.5, which rounds up to
    // 2^53 + 2; rounding the integer part and adding the rest would round it down to 2^53.
    EXPECT_EQ(rows(c, "MATCH (a:T) RETURN a.g, avg(a.i64), avg(a.i32), avg(a.u64), avg(a.d)"),
        (Rows{"1|-0.5|2147483647.0|18446744073709551616.0|4.5e+16",
            "2|9007199254740994.0|1.0|1.0|0.01", "3||||"}));
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN avg(DISTINCT a.i64)"), Rows{"-0.5"});
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id > 2 AND a.id < 5 RETURN avg(DISTINCT a.i64)"), Rows{"9007199254740994.0"});
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id = 5 RETURN avg(a.i64)"), Rows{""});
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id > 99 RETURN avg(a.i64)"), Rows{""});
    // The sum leaves INT64 on the way; only SUM's own result has to fit.
    EXPECT_EQ(rows(c, "UNWIND [9223372036854775807, 9223372036854775807] AS x RETURN avg(x)"),
        Rows{"9223372036854775808.0"});
    EXPECT_EQ(rows(c, "UNWIND [-3, -4] AS x RETURN avg(x)"), Rows{"-3.5"});
    EXPECT_EQ(rows(c, "UNWIND [1, 2, 2] AS x RETURN avg(x)"), Rows{"1.6666666666666667"});
    // Window frames too: the whole partition and a frame of its own, including the seeds of a slab.
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN avg(a.i64) OVER ()"), (Rows{"-0.5", "-0.5"}));
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN a.id, avg(a.i64) OVER (ORDER BY a.id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)"),
        (Rows{"1|9223372036854775808.0", "2|-0.5"}));
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN a.id, avg(a.d) OVER (ORDER BY a.id ROWS BETWEEN 1 FOLLOWING AND 1 FOLLOWING)"),
        (Rows{"1|0.02", "2|"}));
    // Floats still sum as DOUBLE, in their canonical order.
    EXPECT_EQ(rows(c, "UNWIND [1.5, 2.5] AS x RETURN avg(x)"), Rows{"2.0"});
}

// The labels of a later clause narrow the variable (decision S29).
TEST(LabelsOfTwoClauses, Intersect) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE NODE TABLE Q(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE R(FROM P TO Q, FROM Q TO P)");
    for (int i = 1; i <= 3; i++) {
        run(c, "CREATE (:P {id: " + std::to_string(i) + "})");
    }
    run(c, "CREATE (:Q {id: 1})");
    run(c, "CREATE (:Q {id: 7})");
    run(c, "MATCH (p:P {id: 1}), (q:Q {id: 7}) CREATE (p)-[:R]->(q)");
    EXPECT_EQ(rows(c, "MATCH (a:P) MATCH (a:Q) RETURN a.id"), Rows{});
    EXPECT_EQ(rows(c, "MATCH (a:P) MATCH (a:P) RETURN a.id"), (Rows{"1", "2", "3"}));
    EXPECT_EQ(rows(c, "MATCH (a:P:Q) MATCH (a:P) RETURN label(a), a.id"), (Rows{"P|1", "P|2", "P|3"}));
    EXPECT_EQ(rows(c, "MATCH (a:P:Q) MATCH (a:Q) RETURN label(a), a.id"), (Rows{"Q|1", "Q|7"}));
    EXPECT_EQ(rows(c, "MATCH (a) MATCH (a:Q) RETURN a.id"), (Rows{"1", "7"}));
    EXPECT_EQ(rows(c, "MATCH (a:Q) MATCH (a) RETURN a.id"), (Rows{"1", "7"}));
    EXPECT_EQ(rows(c, "MATCH (a:P), (a:Q) RETURN a.id"), Rows{});
    EXPECT_EQ(rows(c, "MATCH (a:P) WITH a MATCH (a:Q) RETURN a.id"), Rows{});
    EXPECT_EQ(rows(c, "MATCH (a:P)-[:R]->(b) MATCH (b:P) RETURN a.id"), Rows{});
    EXPECT_EQ(rows(c, "MATCH (a:P)-[:R]->(b) MATCH (b:Q) RETURN b.id"), Rows{"7"});
    EXPECT_EQ(rows(c, "OPTIONAL MATCH (a:P) MATCH (a:P) RETURN count(*)"), Rows{"3"});
    // A condition of its clause: an enclosing query and what ran before keep their rows.
    EXPECT_EQ(rows(c, "MATCH (a:P) WHERE EXISTS { MATCH (a:Q) } RETURN a.id"), Rows{});
    EXPECT_EQ(rows(c, "MATCH (a:P) WHERE NOT EXISTS { MATCH (a:Q) } RETURN a.id"), (Rows{"1", "2", "3"}));
    EXPECT_EQ(rows(c, "MATCH (a:P:Q) WITH a ORDER BY a.id, label(a) LIMIT 2 MATCH (a:Q) RETURN label(a), a.id"), Rows{"Q|1"});
    EXPECT_EQ(rows(c, "MATCH (a:P) OPTIONAL MATCH (a:Q)-[:R]->(b) RETURN a.id, b.id"), (Rows{"1|", "2|", "3|"}));
    // A rel table only the later label can start from: no answer, not an error.
    run(c, "CREATE REL TABLE S(FROM Q TO P)");
    run(c, "MATCH (q:Q {id: 7}), (p:P {id: 2}) CREATE (q)-[:S]->(p)");
    EXPECT_EQ(rows(c, "MATCH (a:P) MATCH (a:Q)-[:S]->(b) RETURN a.id"), Rows{});
    EXPECT_EQ(rows(c, "MATCH (a:P:Q) MATCH (a:Q)-[:S]->(b) RETURN a.id, b.id"), Rows{"7|2"});
    EXPECT_EQ(rows(c, "MATCH (a:Q) MATCH (a:Q)-[:S]->(b:P) RETURN a.id, b.id"), Rows{"7|2"});
    // A property only the other label has is an error, as for any table the variable cannot be.
    EXPECT_NE(errorOf(c, "MATCH (a:P) MATCH (a:Q) RETURN a.nothing").find("nothing"), std::string::npos);
}

// `x + 1 IN [...]` parses as `x + (1 IN [...])`; + of a number and a BOOL has no overload, in
// DuckDB too ("No function matches ... +(INTEGER, BOOLEAN)").
TEST(PlusOfNumberAndBool, IsABinderError) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, i8 INT8, b BOOL, PRIMARY KEY(id))");
    run(c, "CREATE (:T {id: 1, i8: 1, b: true})");
    for (const char* q : {"MATCH (t:T) RETURN t.id, t.i8 + 1 IN [1,2,3] AS v", "MATCH (t:T) RETURN t.i8 + t.b",
             "MATCH (t:T) RETURN t.b + t.i8", "MATCH (t:T) RETURN t.b + t.b", "RETURN 1 + true", "RETURN true + 1.5"}) {
        EXPECT_NE(errorOf(c, q).find("Binder"), std::string::npos) << q;
    }
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN (t.i8 + 1) IN [1,2,3]"), Rows{"true"});
    EXPECT_EQ(rows(c, "RETURN 'a' + 'b'"), Rows{"ab"});
}

// ACYCLIC on a chain with self-loops, by hand (CY-06: no node repeats, first and last excepted), for
// i -> i and i -> i + 1. From 0: 0->0 has no node in between; 0->0->0 and 0->0->1 repeat 0; 0->1->1
// repeats 1. That leaves 0->0, 0->1, 0->1->2, 0->1->2->3, one path to each end. The reference answers
// (0,0,3) (0,1,6) (0,2,4) (0,3,1), the number of walks: it does not apply ACYCLIC to self-loops (D6).
TEST(AcyclicOnSelfLoops, OnePathToEachEnd) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE K(FROM P TO P)");
    run(c, "COPY P FROM (UNWIND range(0, 29) AS x RETURN x)");
    run(c, "COPY K FROM (UNWIND range(0, 28) AS x RETURN x, x + 1)");
    run(c, "COPY K FROM (UNWIND range(0, 28) AS x RETURN x, x AS y)");
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r:K* ACYCLIC 1..3]->(b:P) WHERE a.id < 2 RETURN a.id, b.id, count(*)"),
        (Rows{"0|0|1", "0|1|1", "0|2|1", "0|3|1", "1|1|1", "1|2|1", "1|3|1", "1|4|1"}));
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r:K* 1..3]->(b:P) WHERE a.id = 0 RETURN b.id, count(*)"),
        (Rows{"0|3", "1|6", "2|4", "3|1"}));
}

// A column nobody reads is not computed, so its error is not raised (S30): DuckDB and PostgreSQL drop
// such a column too. Whoever reads the value gets the error.
TEST(UnreadColumn, IsNotComputed) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, x INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:P {id: 1, x: 7})");
    EXPECT_EQ(rows(c, "MATCH (a:P) WITH a.x / 0 AS y, a.id AS i WITH i RETURN i"), Rows{"1"});
    EXPECT_NE(errorOf(c, "MATCH (a:P) WITH a.x / 0 AS y, a.id AS i WITH i, y RETURN i, y").find("zero"), std::string::npos);
    EXPECT_NE(errorOf(c, "MATCH (a:P) WITH a.x / 0 AS y, a.id AS i WHERE y > 0 RETURN i").find("zero"), std::string::npos);
    // Without the optimizer every projected column is computed.
    run(c, "CALL enable_plan_optimizer=false");
    EXPECT_NE(errorOf(c, "MATCH (a:P) WITH a.x / 0 AS y, a.id AS i WITH i RETURN i").find("zero"), std::string::npos);
}

// The ledger's IC12 has the shape WITH collect(x) AS l MATCH ... WHERE list_contains(l, y). Here 70,000
// elements times 39,999 rows is more than the 2^31 elements of a cuDF list column.
TEST(ListFromAWith, IsNotCopiedToEveryRow) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE R(FROM T TO T)");
    run(c, "COPY T FROM (UNWIND range(1, 40000) AS x RETURN x, x % 7)");
    run(c, "COPY R FROM (UNWIND range(1, 39999) AS x RETURN x, x + 1)");
    const std::string list = "UNWIND range(5, 70004) AS x WITH collect(x) AS l ";
    EXPECT_EQ(rows(c, list + "MATCH (a:T)-[:R]->(b:T) WHERE list_contains(l, b.id) RETURN count(*)"), Rows{"39996"});
    EXPECT_EQ(rows(c, list + "MATCH (a:T)-[:R]->(b:T) WHERE b.id IN l RETURN count(*)"), Rows{"39996"});
    EXPECT_EQ(rows(c, list + "MATCH (a:T) WHERE list_contains(l, a.id) RETURN count(*)"), Rows{"39996"});
    // Other values of the aggregate come along; repeated elements count once, as in a filter.
    EXPECT_EQ(rows(c, "UNWIND [2, 2, 3, NULL] AS x WITH collect(x) AS l, count(x) AS n MATCH (a:T)-[:R]->(b:T) "
                      "WHERE list_contains(l, b.id) RETURN n, a.id, b.id"),
        (Rows{"3|1|2", "3|2|3"}));
    // A condition that reads the other values too stays a filter over the carried row.
    EXPECT_EQ(rows(c, "UNWIND [2, 3, 4] AS x WITH collect(x) AS l, count(x) AS n MATCH (a:T)-[:R]->(b:T) "
                      "WHERE list_contains(l, b.id) AND b.id > n RETURN a.id, b.id"),
        Rows{"3|4"});
    // y computed, and the same list named twice.
    EXPECT_EQ(rows(c, "UNWIND [3] AS x WITH collect(x) AS l MATCH (a:T)-[:R]->(b:T) WHERE list_contains(l, b.id + 1) RETURN b.id"),
        Rows{"2"});
    EXPECT_EQ(rows(c, "UNWIND [3] AS x WITH collect(x) AS l MATCH (a:T)-[:R]->(b:T) WHERE list_contains(l, a.id) AND list_contains(l, b.id) RETURN b.id"),
        Rows{});
    // A LIMIT right after keeps its meaning.
    EXPECT_EQ(rows(c, "UNWIND [2, 3] AS x WITH collect(x) AS l MATCH (a:T)-[:R]->(b:T) WHERE list_contains(l, b.id) RETURN 1 LIMIT 1"),
        Rows{"1"});
    // Same answers as the plain filter, when the list is still read later or the row is not alone.
    EXPECT_EQ(rows(c, "UNWIND [2, 3] AS x WITH collect(x) AS l MATCH (a:T)-[:R]->(b:T) WHERE list_contains(l, b.id) "
                      "RETURN size(l), a.id"),
        (Rows{"2|1", "2|2"}));
    EXPECT_EQ(rows(c, "UNWIND [1, 2] AS g UNWIND [2, 3] AS x WITH g, collect(x) AS l MATCH (a:T) WHERE list_contains(l, a.id) "
                      "RETURN g, a.id"),
        (Rows{"1|2", "1|3", "2|2", "2|3"}));
    EXPECT_EQ(rows(c, "UNWIND [2, 3] AS x WITH collect(x) AS l UNWIND [7, 7] AS u MATCH (a:T) WHERE list_contains(l, a.id) "
                      "RETURN u, a.id"),
        (Rows{"7|2", "7|2", "7|3", "7|3"}));
    // No element: no row, with a NULL list (collect of nothing), an empty one, and NULL in the list.
    EXPECT_EQ(rows(c, "UNWIND [2] AS x WITH collect(x) AS l MATCH (a:T) WHERE a.id < 0 WITH collect(a.id) AS m MATCH (b:T) "
                      "WHERE list_contains(m, b.id) RETURN count(*)"),
        Rows{"0"});
    EXPECT_EQ(rows(c, "UNWIND [NULL, 2] AS x WITH collect(x) AS l MATCH (a:T) WHERE NOT list_contains(l, a.id) AND a.id < 4 "
                      "RETURN a.id"),
        (Rows{"1", "3"}));
    // A constant list is one set too.
    std::string big = "[0";
    for (int i = 1; i < 60000; i++) {
        big += "," + std::to_string(i);
    }
    big += "]";
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE list_contains(" + big + ", a.id) RETURN count(*)"), Rows{"40000"});
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id IN [2, 3, NULL] RETURN a.id"), (Rows{"2", "3"}));
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN a.id, a.id IN [2, NULL]"), (Rows{"1|false", "2|true"}));
    EXPECT_EQ(rows(c, "RETURN NULL IN [2]"), Rows{""});
}

// A constant list too long for a host literal stays a device column, and 70,000 elements times 40,000
// rows do not fit in one list column: it is one set for all rows.
TEST(LongConstantList, IsOneSet) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, f DOUBLE, PRIMARY KEY(id))");
    run(c, "COPY T FROM (UNWIND range(1, 40000) AS x RETURN x, CASE WHEN x % 2 = 0 THEN x ELSE NULL END, CAST(x AS DOUBLE) AS f)");
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE list_contains(range(1, 70000), a.id) RETURN count(*)"), Rows{"40000"});
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id IN range(39999, 110000) RETURN a.id"), (Rows{"39999", "40000"}));
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE array_contains(range(39999, 110000), a.id) RETURN count(*)"), Rows{"2"});
    // NULL values, and the result as a value rather than a filter.
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN a.id, list_contains(range(2, 70000), a.v)"), (Rows{"1|", "2|true"}));
    // A value of a wider type: the list is cast first, and stays one row.
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE list_contains(range(39999, 110000), a.f) RETURN count(*)"), Rows{"2"});
    // Both sides constant, and no rows.
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN list_contains(range(1, 70000), 5)"), (Rows{"true", "true"}));
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 0 RETURN list_contains(range(1, 70000), a.id)"), Rows{});
    // Short ones, empty ones and NULL as before.
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN a.id IN []"), (Rows{"false", "false"}));
    EXPECT_EQ(rows(c, "MATCH (a:T) WHERE a.id < 3 RETURN a.id IN CAST(NULL AS INT64[])"), (Rows{"", ""}));
    // NaN: the same answer for the set as for lists row by row.
    EXPECT_EQ(rows(c, "UNWIND [0.0 / 0.0, 1.0] AS x WITH x, [0.0 / 0.0, 2.0] AS l WITH x, x IN l AS byRow "
                      "RETURN byRow = (x IN [0.0 / 0.0, 2.0])"),
        (Rows{"true", "true"}));
}

// std::stod throws on a subnormal result, and the query failed with its message, "stod".
TEST(DoubleLiteral, TakesTheWholeRange) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    EXPECT_EQ(rows(c, "RETURN 5e-324"), Rows{"5e-324"});
    EXPECT_EQ(rows(c, "RETURN 2.2250738585072014e-308"), Rows{"2.2250738585072014e-308"});
    EXPECT_EQ(rows(c, "RETURN 1.7976931348623157e308"), Rows{"1.7976931348623157e+308"});
    // Past the range the nearest value, as in DuckDB and the reference.
    EXPECT_EQ(rows(c, "RETURN 1e-999 = 0.0, 1e999 > 1.7976931348623157e308, -1e999 < -1.7976931348623157e308"), Rows{"true|true|true"});
    EXPECT_EQ(rows(c, "RETURN 1.5 + 5e-324 = 1.5"), Rows{"true"});
}

// CAST of text to a nested type, against the reference (cast_to_nested_types.test lines 84, 131, 137, 210).
TEST(TextToNested, MapKeysAndLoneQuotes) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    // A map's keys are not NULL and do not repeat, at any level, compared as values.
    for (const char* q : {"RETURN cast('{=43}', 'MAP(INT8, INT16)')", "RETURN cast('{NULL=1}', 'MAP(INT8, INT16)')",
             "RETURN cast('{1={=3}}', 'MAP(INT8, MAP(INT8, INT8))')", "RETURN cast('[{=1}]', 'MAP(INT8, INT8)[]')",
             "UNWIND ['{1=1}', '{=2}'] AS s RETURN cast(s, 'MAP(INT8, INT16)')"}) {
        EXPECT_NE(errorOf(c, q).find("Map does not allow null as key"), std::string::npos) << q;
    }
    for (const char* q : {"RETURN cast('{1=2,1=3}', 'MAP(INT8, INT16)')", "RETURN cast('{a=1, a =2}', 'MAP(STRING, INT64)')",
             "RETURN cast('{1.5=1,1.50=2}', 'MAP(DOUBLE, INT64)')", "RETURN cast('{[1]=1,[1]=2}', 'MAP(INT64[], INT64)')",
             "RETURN cast('{{1=2}=1,{1=2}=2}', 'MAP(MAP(INT64, INT64), INT64)')", "RETURN cast('{1={2=3,2=4}}', 'MAP(INT8, MAP(INT8, INT8))')",
             "UNWIND ['{1=1}', '{2=2,2=3}'] AS s RETURN cast(s, 'MAP(INT8, INT16)')"}) {
        EXPECT_NE(errorOf(c, q).find("Map does not allow duplicate keys"), std::string::npos) << q;
    }
    EXPECT_NE(errorOf(c, "RETURN cast('{a}', 'MAP(STRING, INT64)')").find("Cast failed"), std::string::npos);
    EXPECT_EQ(rows(c, "RETURN cast('{12=}', 'MAP(UINT32, UINT64)')"), Rows{"{12=}"});
    EXPECT_EQ(rows(c, "RETURN cast('{{1=2}=1, {1=3}=2}', 'MAP(MAP(INT64, INT64), INT64)')"), Rows{"{{1=2}=1, {1=3}=2}"});
    EXPECT_EQ(rows(c, "UNWIND ['{1=1}', NULL, '{}'] AS s RETURN cast(s, 'MAP(INT64, INT64)')"), (Rows{"", "{1=1}", "{}"}));
    // In a list a quote without a partner is a plain character, also where a value starts. Deeper down, and
    // in maps and structs, it is malformed.
    EXPECT_EQ(rows(c, "RETURN size(cast(\"[x', ,',6]\", 'STRING[]')), cast(\"[x', ,',6]\", 'STRING[]')[3]"), Rows{"4|'"});
    EXPECT_EQ(rows(c, "RETURN size(cast(\"['a,b]\", 'STRING[]')), size(cast('[\"a,b]', 'STRING[]')), size(cast(\"['a,b',c]\", 'STRING[]'))"), Rows{"2|2|2"});
    for (const char* q : {"RETURN cast(\"[[',1],[2]]\", 'STRING[][]')", "RETURN cast(\"{a='x,y}\", 'MAP(STRING, STRING)')",
             "RETURN cast(\"{a: 'x,b: 1}\", 'STRUCT(a STRING, b INT64)')"}) {
        EXPECT_NE(errorOf(c, q).find("Cast failed"), std::string::npos) << q;
    }
}

// tck/expressions/map/Map1.test Scenario4: fields that differ in case are two fields.
// Found by test/acid (2026-11-17), expected answers from the reference shell and by hand. S33: the items of one
// SET apply in order, on both write paths. It used to evaluate every value first, so the second assignment of a
// property read the old value and the first one was lost.
TEST(SetItems, ApplyInOrderOnBothWritePaths) {
    for (const char* threshold : {"0", "64"}) {
        SCOPED_TRACE(std::string("cpu_write_threshold ") + threshold);
        Database db(":memory:", testConfig());
        Connection c(&db);
        run(c, std::string("CALL cpu_write_threshold = ") + threshold);
        run(c, "CREATE NODE TABLE N(id INT64 PRIMARY KEY, v INT64, x INT64)");
        run(c, "CREATE (:N {id: 1, v: 10, x: 1}), (:N {id: 2, v: 100, x: 2})");
        EXPECT_EQ(rows(c, "MATCH (n:N) WHERE n.id = 1 SET n.v = n.v + 1, n.v = n.v * 2 RETURN n.v"), Rows{"22"});
        EXPECT_EQ(rows(c, "MATCH (n:N) WHERE n.id = 1 RETURN n.v"), Rows{"22"});
        // The reference: both end with the old x.
        EXPECT_EQ(rows(c, "MATCH (n:N) WHERE n.id = 1 SET n.v = n.x, n.x = n.v RETURN n.v, n.x"), Rows{"1|1"});
        // Many rows, and an item that reads another property written before it.
        EXPECT_EQ(rows(c, "MATCH (n:N) SET n.v = n.v + 1, n.x = n.v * 10, n.v = n.v + n.x RETURN n.id, n.v, n.x"),
            (Rows{"1|22|20", "2|1111|1010"}));
        EXPECT_EQ(rows(c, "MATCH (n:N) RETURN n.id, n.v, n.x"), (Rows{"1|22|20", "2|1111|1010"}));
    }
}

// S18, S34: a row of a MERGE that matches the node an earlier row of the same statement created reads what
// ON CREATE SET wrote. It used to read the node as it was before ON CREATE SET, all NULL, and write NULL + 1.
TEST(MergeSameNewKey, OnMatchReadsWhatOnCreateWrote) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE N(id INT64 PRIMARY KEY, v INT64, s STRING)");
    run(c, "CREATE REL TABLE E(FROM N TO N, w INT64, k INT64)");
    run(c, "UNWIND [60, 60, 61] AS x MERGE (n:N {id: x}) ON CREATE SET n.v = 1 ON MATCH SET n.v = n.v + 1");
    EXPECT_EQ(rows(c, "MATCH (n:N) RETURN n.id, n.v"), (Rows{"60|2", "61|1"}));
    // The matches do not accumulate from row to row (docs/cypher.md): 100 + 1, not 100 + 2.
    run(c, "UNWIND [70, 70, 70] AS x MERGE (n:N {id: x}) ON CREATE SET n.v = 100, n.s = 'new' "
           "ON MATCH SET n.v = n.v + 1, n.s = n.s + ' seen'");
    EXPECT_EQ(rows(c, "MATCH (n:N) WHERE n.id = 70 RETURN n.v, n.s"), Rows{"101|new seen"});
    // RETURN shows each row what its own branch wrote.
    EXPECT_EQ(rows(c, "UNWIND [80, 80] AS x MERGE (n:N {id: x}) ON CREATE SET n.v = 5 ON MATCH SET n.v = n.v * 3 RETURN n.v"),
        (Rows{"15", "5"}));
    // A key that is not the primary key takes the join path.
    run(c, "UNWIND ['a', 'a'] AS x MERGE (n:N {id: 90, s: x}) ON CREATE SET n.v = 7 ON MATCH SET n.v = n.v + 1");
    EXPECT_EQ(rows(c, "MATCH (n:N) WHERE n.id = 90 RETURN n.v, n.s"), Rows{"8|a"});
    // Relationships.
    run(c, "UNWIND [1, 1] AS x MATCH (a:N), (b:N) WHERE a.id = 60 AND b.id = 61 "
           "MERGE (a)-[e:E {w: x}]->(b) ON CREATE SET e.k = 10 ON MATCH SET e.k = e.k + 1");
    EXPECT_EQ(rows(c, "MATCH (:N)-[e:E]->(:N) RETURN e.w, e.k"), Rows{"1|11"});
}

TEST(StructFields, SpellingsThatDifferInCaseAreTwoFields) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    EXPECT_EQ(rows(c, "WITH {name: 'Mats', Name: 'Pontus'} AS map RETURN map.name, map.Name, map.nAMe"), Rows{"Mats|Pontus|Mats"});
    EXPECT_EQ(rows(c, "RETURN {a: 1, A: 2}"), Rows{"{a: 1, A: 2}"});
    EXPECT_NE(errorOf(c, "RETURN {a: 1, a: 2}").find("Found duplicate field a"), std::string::npos);
}

