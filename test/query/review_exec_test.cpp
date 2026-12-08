// Regressions found by reviewing the query optimisations: each case failed by returning wrong rows
// with an optimisation on, or across chunk boundaries, while the same query without it was right.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <thread>

#include <cudf/aggregation.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>

#include "common/gpu.h"
#include "db_util.h"
#include "processor/operator/semi_mask.h"

using namespace creekdb;
using namespace creekdb::qtest;

namespace {

SystemConfig tinySegments(uint32_t log2 = 1) {
    auto c = testConfig();
    c.segmentSizeLog2 = log2; // every scan gives many chunks
    return c;
}

void run(Connection& c, const std::string& text) {
    auto r = c.query(text);
    ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
}

std::vector<std::string> rows(Connection& c, const std::string& text) {
    auto r = c.query(text);
    EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    if (!r->isSuccess()) {
        return {};
    }
    auto out = resultRows(*r);
    std::sort(out.begin(), out.end());
    return out;
}

using Rows = std::vector<std::string>;

} // namespace

// A Projection hands out a fresh copy of each shared level per call, and frees it after. An operator
// above that remembered a level by address alone saw the next chunk's copy at the same address and
// reused what it computed for the previous chunk.
TEST(ReviewExec, CachesOverAncestorLevelsAreNotFooledByAReusedAddress) {
    Database db(":memory:", tinySegments());
    Connection c(&db);
    run(c, "CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE R(FROM N TO N)");
    run(c, "CREATE REL TABLE S(FROM N TO N)");
    run(c, "CREATE (:N {id:1}),(:N {id:2}),(:N {id:3}),(:N {id:4}),(:N {id:5}),(:N {id:6})");
    run(c, "MATCH (a:N {id:2}),(b:N {id:3}) CREATE (a)-[:R]->(b), (b)-[:S]->(a)");
    run(c, "MATCH (a:N {id:3}),(b:N {id:1}) CREATE (a)-[:R]->(b), (b)-[:S]->(a)");
    run(c, "MATCH (a:N {id:6}),(b:N {id:5}) CREATE (a)-[:R]->(b), (b)-[:S]->(a)");
    const Rows expected{"2|3", "3|1", "6|5"};
    const std::string cycle = "MATCH (a:N)-[:R]->(b:N)-[:S]->(a) RETURN a.id, b.id";
    EXPECT_EQ(rows(c, cycle), expected);
    // The same rows through a pure expression lifted to the ancestor level.
    EXPECT_EQ(rows(c, "MATCH (a:N)-[:R]->(b:N)-[:S]->(a) WITH a, b RETURN a.id, b.id"), expected);
    run(c, "CALL enable_wcoj=false");
    EXPECT_EQ(rows(c, cycle), expected);
}

namespace {

// A small graph with duplicate edges, self-loops, NULL properties and a rel table over two FROM-TO
// pairs.
void loadGraph(Connection& c) {
    run(c, "CREATE NODE TABLE P(id INT64, x INT64, s STRING, PRIMARY KEY(id))");
    run(c, "CREATE NODE TABLE Q(id INT64, x INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE K(FROM P TO P, w INT64)");
    run(c, "CREATE REL TABLE L(FROM P TO Q, FROM Q TO P, w INT64)");
    for (int i = 0; i < 12; i++) {
        std::string props = "id:" + std::to_string(i);
        if (i % 5 != 3) {
            props += ",x:" + std::to_string(i % 4);
        }
        if (i % 4 != 1) {
            props += ",s:'s" + std::to_string(i % 3) + "'";
        }
        run(c, "CREATE (:P {" + props + "})");
    }
    for (int i = 0; i < 6; i++) {
        run(c, "CREATE (:Q {id:" + std::to_string(i) + (i % 3 ? ",x:" + std::to_string(i % 4) : "") + "})");
    }
    const auto edge = [&](const std::string& from, int a, const std::string& type, const std::string& to, int b, int w) {
        run(c, "MATCH (a:" + from + " {id:" + std::to_string(a) + "}),(b:" + to + " {id:" + std::to_string(b) +
                   "}) CREATE (a)-[:" + type + " {w:" + std::to_string(w) + "}]->(b)");
    };
    int w = 0;
    for (const auto& [a, b] : std::vector<std::pair<int, int>>{{0, 1}, {0, 1}, {1, 2}, {2, 0}, {2, 0}, {0, 0}, {1, 1},
             {3, 4}, {4, 3}, {4, 5}, {5, 3}, {6, 7}, {7, 8}, {8, 6}, {9, 9}, {10, 11}, {2, 4}, {4, 2}, {1, 0}}) {
        edge("P", a, "K", "P", b, w++ % 5);
    }
    for (const auto& [a, b] : std::vector<std::pair<int, int>>{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {0, 1}}) {
        edge("P", a, "L", "Q", b, w++ % 3);
        edge("Q", b, "L", "P", (a + 1) % 12, w++ % 3);
    }
}

// The rows of a batch per query against one execution per parameter set.
void expectBatchLikeSingle(Connection& c, const std::string& query, const std::vector<Parameters>& sets) {
    SCOPED_TRACE(query);
    auto stmt = c.prepare(query);
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    std::map<int64_t, Rows> expected;
    for (size_t i = 0; i < sets.size(); i++) {
        auto r = c.execute(stmt.get(), sets[i]);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        auto one = resultRows(*r);
        std::sort(one.begin(), one.end());
        expected[static_cast<int64_t>(i)] = std::move(one);
    }
    auto batch = c.executeBatch(stmt.get(), sets);
    ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
    std::map<int64_t, Rows> actual;
    for (uint64_t i = 0; i < batch->getNumRows(); i++) {
        std::string s;
        for (uint64_t k = 1; k < batch->getNumColumns(); k++) {
            s += (k > 1 ? "|" : "") + batch->getValue(i, k).toString();
        }
        actual[batch->getValue(i, 0).get<int64_t>()].push_back(s);
    }
    for (auto& [q, one] : expected) {
        auto got = actual[q];
        std::sort(got.begin(), got.end());
        EXPECT_EQ(got, one) << "parameter set " << q;
    }
}

} // namespace

// One query's rows must not change what another query in the batch sees.
TEST(ReviewExec, BatchIsTheUnionOfSingleExecutions) {
    for (const uint32_t log2 : {20u, 2u}) {
        SCOPED_TRACE(log2);
        Database db(":memory:", tinySegments(log2));
        Connection c(&db);
        loadGraph(c);
        std::vector<Parameters> sets;
        for (int64_t p : {2, 2, 100, 1}) {
            sets.push_back({{"p", Value(p)}, {"q", Value((p + 1) % 4)}});
        }
        for (const char* query : {
                 // No correlation between the input and the pattern that reads the parameter.
                 "MATCH (a:P {id:$p}) OPTIONAL MATCH (b:Q {id:$q}) RETURN a.id, b.id",
                 "MATCH (a:P) WHERE a.id < 3 OPTIONAL MATCH (b:Q {id:$p}) RETURN a.id, b.id",
                 "MATCH (a:P) WHERE a.id < 3 OPTIONAL MATCH (b:Q) WHERE b.x = $q RETURN a.id, b.id",
                 "OPTIONAL MATCH (a:P {id:$p}) RETURN a.id",
                 "OPTIONAL MATCH (a:P {id:$p})-[:K]->(b:P) RETURN a.id, b.id, count(*)",
                 "OPTIONAL MATCH (a:P {id:$p}) OPTIONAL MATCH (b:Q {id:$q}) RETURN a.id, b.id",
                 "MATCH (a:P {id:$p}), (b:Q {id:$q}) RETURN a.id, b.id",
                 "MATCH (a:P), (b:Q) WHERE a.id = $p AND b.id = $q RETURN a.id, b.id",
                 "MATCH (a:P), (b:Q) WHERE a.id = $p RETURN count(*), sum(b.x)",
                 "MATCH (a:P) WHERE a.id = $p WITH a MATCH (b:P {id:$q}) RETURN a.id, b.id",
                 "MATCH (a:P) WHERE a.x = $q WITH count(*) AS c MATCH (b:P) WHERE b.id = c RETURN c, b.id",
                 "MATCH (a:P) WHERE a.x = $q WITH count(*) AS c RETURN c + $p AS z",
                 // Uncorrelated subqueries.
                 "MATCH (a:P) WHERE a.id < 3 AND EXISTS { MATCH (b:Q {id:$p}) } RETURN a.id",
                 "MATCH (a:P) WHERE a.id < 3 AND NOT EXISTS { MATCH (b:Q {id:$p}) } RETURN a.id",
                 "MATCH (a:P) WHERE a.id < 3 RETURN a.id, COUNT { MATCH (b:P)-[:K]->(d:P) WHERE b.id = $p } AS n",
                 "MATCH (a:P) WHERE a.id < 3 RETURN a.id, EXISTS { MATCH (b:P)-[:K]->(a) WHERE b.id = $p } AS n",
                 // Two parameters on two sides of a join.
                 "MATCH (a:P {id:$p})-[:K]->(b:P)<-[:K]-(d:P {id:$q}) RETURN b.id",
                 "MATCH (a:P)-[:K]->(b:P), (d:P)-[:K]->(e:P) WHERE a.id = $p AND d.id = $q AND b = e RETURN b.id",
                 "MATCH (a:P {id:$p})-[r1:K]->(b:P)-[r2:K]->(d:P)-[r3:K]->(a) RETURN b.id, d.id, r1.w, r2.w, r3.w",
                 "MATCH (a:P)-[r1:K]->(b:P)-[r2:K]->(a) WHERE b.x = $q RETURN a.id, b.id, r1.w, r2.w",
                 // Per query DISTINCT, grouping, order, cut.
                 "MATCH (a:P) WHERE a.x <= $q RETURN DISTINCT a.s",
                 "MATCH (a:P) RETURN DISTINCT a.s",
                 "MATCH (a:P) RETURN count(*), count(a.x), min(a.s)",
                 "MATCH (a:P) WHERE a.x <= $q WITH DISTINCT a.s AS s RETURN count(*)",
                 "MATCH (a:P) WHERE a.x <= $q WITH a.s AS s, count(*) AS n WHERE n > 1 RETURN s, n",
                 "MATCH (a:P) WHERE a.x <= $q RETURN a.s, count(DISTINCT a.x), sum(a.id)",
                 "MATCH (a:P) WHERE a.x <= $q RETURN a.id ORDER BY a.id DESC LIMIT 2",
                 "MATCH (a:P) WHERE a.x <= $q RETURN a.id ORDER BY a.id SKIP 1 LIMIT 2",
                 "MATCH (a:P) WHERE a.x <= $q RETURN a.id ORDER BY a.x * $p, a.id LIMIT 3",
                 "MATCH (a:P) WHERE a.x <= $q WITH a ORDER BY a.id LIMIT 2 MATCH (a)-[:K]->(b:P) RETURN a.id, b.id",
                 "MATCH (a:P) WHERE a.x <= $q WITH a ORDER BY a.id LIMIT 2 RETURN count(*)",
                 "MATCH (a:P) WHERE a.x <= $q WITH a.id AS i ORDER BY i SKIP 1 WITH i ORDER BY i DESC LIMIT 1 RETURN i",
                 "MATCH (a:P) WHERE a.id > $p WITH a ORDER BY a.id LIMIT 3 WITH a LIMIT 2 RETURN a.id ORDER BY a.id",
                 // Parameters alone.
                 "MATCH (a:P) WHERE $p > 1 RETURN a.id",
                 "MATCH (a:P) WHERE $p > 1 RETURN count(*)",
                 "MATCH (a:P)-[:K]->(b:P) WHERE $p > 1 AND a.x = $q RETURN a.id, b.id",
                 "MATCH (a:P {id:1}) RETURN $p AS v, a.id",
                 "MATCH (a:P) WHERE a.x = $q RETURN $p AS v, a.id",
                 "WITH $p AS v MATCH (a:P {id:v}) RETURN v, a.id",
                 "UNWIND range(0, $q) AS i RETURN i",
                 "UNWIND range(0, $q) AS i MATCH (a:P {id:i}) RETURN i, a.x",
                 "UNWIND [1, 2] AS i WITH i + $q AS j MATCH (a:P {id:j}) RETURN j, a.x",
                 "UNWIND [1, 2] AS i OPTIONAL MATCH (a:P {id:i + $q}) RETURN i, a.x",
                 // Union.
                 "MATCH (a:P {id:$p}) RETURN a.id AS v UNION ALL MATCH (b:Q {id:$q}) RETURN b.id AS v",
                 "MATCH (a:P) WHERE a.x <= $q RETURN a.x AS v UNION MATCH (b:Q) WHERE b.x <= $q RETURN b.x AS v",
                 "RETURN $p AS v UNION RETURN $q AS v",
                 "RETURN $p AS v UNION ALL RETURN $p AS v",
                 // Paths.
                 "MATCH (a:P {id:$p})-[:K*1..2]->(b:P) RETURN b.id",
                 "MATCH (a:P {id:$p})-[:K*1..2]->(b:P {id:$q}) RETURN count(*)",
                 "MATCH (a:P {id:$p})-[:K*1..2]->(b:P) RETURN count(*), count(DISTINCT b), sum(b.x)",
                 "MATCH (a:P {id:$p})-[:K]->(b:P) OPTIONAL MATCH (b)-[:K]->(d:P) WHERE d.x = $q RETURN b.id, d.id",
                 "MATCH (a:P) WHERE a.id = $p OPTIONAL MATCH (a)-[:K]->(b:P) WHERE b.x = $q RETURN count(b), count(*)",
             }) {
            expectBatchLikeSingle(c, query, sets);
        }
    }
}

// Parameter types other than INT64.
TEST(ReviewExec, BatchOfTypedParameters) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    loadGraph(c);
    run(c, "CREATE NODE TABLE D(id INT64, d DOUBLE, f FLOAT, i8 INT8, b BOOL, l INT64[], t DATE, PRIMARY KEY(id))");
    run(c, "CREATE (:D {id:1,d:1.5,f:2.5,i8:1,b:true,l:[1,2],t:date('2020-01-01')})");
    run(c, "CREATE (:D {id:2,d:2.5,f:0.5,i8:2,b:false,l:[3],t:date('2021-01-01')})");
    run(c, "CREATE (:D {id:3})");
    const auto D = [](double x) { return Value(x); };
    const std::vector<std::pair<const char*, std::vector<Parameters>>> cases = {
        {"RETURN $p AS v", {{{"p", D(1.5)}}, {{"p", D(2.25)}}}},
        {"RETURN $p + 1 AS v", {{{"p", D(1.5)}}, {{"p", D(2.25)}}}},
        {"RETURN $p AS v", {{{"p", Value("abc")}}, {{"p", Value("de")}}}},
        {"RETURN $p AS v", {{{"p", Value(true)}}, {{"p", Value(false)}}}},
        {"RETURN $p AS v", {{{"p", Value::null(TypeID::INT64)}}, {{"p", D(2.5)}}}},
        {"RETURN $p AS v", {{{"p", Value::null(TypeID::STRING)}}, {{"p", Value("x")}}}},
        {"MATCH (a:D) WHERE a.d > $p RETURN a.id", {{{"p", D(1.75)}}, {{"p", D(0.5)}}, {{"p", Value(int64_t{2})}}}},
        {"MATCH (a:D) WHERE a.f > $p RETURN a.id", {{{"p", D(1.75)}}, {{"p", D(0.25)}}}},
        {"MATCH (a:D) WHERE a.i8 > $p RETURN a.id", {{{"p", D(1.5)}}, {{"p", D(0.25)}}}},
        {"MATCH (a:D) WHERE a.id > $p RETURN a.id", {{{"p", D(1.5)}}, {{"p", D(0.25)}}}},
        {"MATCH (a:D) WHERE a.id = $p RETURN a.id", {{{"p", D(1.0)}}, {{"p", D(1.5)}}}},
        {"MATCH (a:D {id:$p}) RETURN a.id", {{{"p", D(1.0)}}, {{"p", D(2.5)}}}},
        {"MATCH (a:D) WHERE a.d = $p RETURN a.id", {{{"p", Value(int64_t{2})}}, {{"p", D(1.5)}}}},
        {"MATCH (a:D) WHERE a.b = $p RETURN a.id", {{{"p", Value(true)}}, {{"p", Value(false)}}}},
        {"MATCH (a:P) WHERE a.s = $p RETURN a.id", {{{"p", Value("s1")}}, {{"p", Value("s2")}}, {{"p", Value("")}}}},
        {"MATCH (a:P) WHERE a.s STARTS WITH $p RETURN a.id", {{{"p", Value("s")}}, {{"p", Value("x")}}}},
        {"MATCH (a:P) WHERE a.s = $p RETURN $p AS w, a.id", {{{"p", Value("s1")}}, {{"p", Value("s2")}}}},
        {"RETURN $p * 2 AS v, $p - $q AS w", {{{"p", D(1.5)}, {"q", D(1.0)}}, {{"p", D(2.5)}, {"q", D(0.5)}}}},
        {"RETURN CASE WHEN $p > 1 THEN 'big' ELSE 'small' END AS v", {{{"p", D(1.5)}}, {{"p", D(0.5)}}}},
        {"RETURN size($p) AS v", {{{"p", Value("abc")}}, {{"p", Value("de")}}}},
        {"RETURN $p = 'abc' AS v", {{{"p", Value("abc")}}, {{"p", Value("de")}}}},
        {"UNWIND [1.5, 2.5] AS x RETURN x + $p AS v", {{{"p", D(0.5)}}, {{"p", Value(int64_t{1})}}}},
        {"MATCH (a:D) RETURN a.id, a.d + $p AS v", {{{"p", D(0.5)}}, {{"p", Value(int64_t{1})}}}},
        {"MATCH (a:D) RETURN sum(a.d * $p) AS v", {{{"p", D(0.5)}}, {{"p", Value(int64_t{2})}}}},
    };
    for (const auto& [query, sets] : cases) {
        expectBatchLikeSingle(c, query, sets);
    }
}

// The cycle rewrite takes out renaming projections between the two extends: what is above them must
// still find its columns, and the renames of several projections compose.
TEST(ReviewExec, CycleRewriteAcrossRenames) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, x INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE K(FROM P TO P, w INT64)");
    run(c, "CREATE REL TABLE J(FROM P TO P, w INT64)");
    run(c, "CREATE (:P {id:1,x:1}),(:P {id:2,x:2}),(:P {id:3,x:0})");
    run(c, "MATCH (a:P {id:1}),(b:P {id:2}) CREATE (a)-[:K {w:5}]->(b), (b)-[:J {w:6}]->(a)");
    run(c, "MATCH (a:P {id:2}),(b:P {id:3}) CREATE (a)-[:K {w:7}]->(b), (b)-[:J {w:8}]->(a)");
    // A predicate over a computed name that cannot move below the projection.
    const std::string read = "MATCH (a:P)-[r:K]->(b:P) WITH a, b, r.w AS t WHERE t / 1 > 5 "
                             "MATCH (b)-[r2:J]->(a) RETURN a.id, b.id, t, r2.w";
    EXPECT_EQ(rows(c, read), Rows{"2|3|7|8"});
    // Two projections with a filter between: u is t is r.w.
    const std::string chained = "MATCH (a:P)-[r:K]->(b:P) WITH a, b, r.w AS t WHERE a.x / 1 > 0 WITH a, b, t AS u "
                                "MATCH (b)-[r2:J]->(a) RETURN a.id, b.id, u, r2.w";
    const Rows expected{"1|2|5|6", "2|3|7|8"};
    EXPECT_EQ(rows(c, chained), expected);
    // ... and swapped names.
    const std::string swapped = "MATCH (a:P)-[r:K]->(b:P) WITH a, b, r.w AS t, b.x AS y WHERE a.x / 1 > 0 "
                                "WITH a, b, y AS t, t AS y MATCH (b)-[r2:J]->(a) RETURN a.id, b.id, t, y, r2.w";
    EXPECT_EQ(rows(c, swapped), (Rows{"1|2|2|5|6", "2|3|0|7|8"}));
    run(c, "CALL enable_wcoj=false");
    EXPECT_EQ(rows(c, read), Rows{"2|3|7|8"});
    EXPECT_EQ(rows(c, chained), expected);
    EXPECT_EQ(rows(c, swapped), (Rows{"1|2|2|5|6", "2|3|0|7|8"}));
}

// A morsel worker tests a semi-mask on its own stream as soon as the mask says it is ready: the
// kernels that filled it, on the build side's stream, must have finished by then, or the worker
// drops rows whose bit is not set yet.
TEST(ReviewExec, SemiMaskIsCompleteWhenReady) {
    Database db(":memory:", testConfig());
    const int64_t n = int64_t{1} << 25;
    const auto probeRows = static_cast<cudf::size_type>(1 << 20);
    cudf::numeric_scalar<int64_t> start(0, true, gpu::stream());
    auto ids = cudf::sequence(static_cast<cudf::size_type>(n), start, gpu::stream());
    gpu::stream().sync();
    for (int round = 0; round < 30; round++) {
        processor::SemiMask mask;
        mask.allocate({{0, n}});
        gpu::stream().sync();
        std::atomic<bool> go{false};
        int64_t passed = -1;
        std::thread worker([&] {
            gpu::bindThread();
            while (!go.load()) {
            }
            auto probe = cudf::slice(ids->view(), {static_cast<cudf::size_type>(n) - probeRows,
                                                      static_cast<cudf::size_type>(n)})[0];
            auto keep = mask.test(probe);
            auto sum = cudf::reduce(keep->view(), *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                cudf::data_type{cudf::type_id::INT64}, gpu::stream());
            passed = static_cast<cudf::numeric_scalar<int64_t>*>(sum.get())->value(gpu::stream());
        });
        mask.add(ids->view());
        mask.finish();
        go = true;
        worker.join();
        EXPECT_EQ(passed, probeRows) << "round " << round;
    }
}

// OPTIONAL MATCH and subqueries run from the distinct outer values and join the result back on them.
// A NULL outer value finds its rows like any other: what the pattern says about it decides.
TEST(ReviewExec, CorrelationOnANullValue) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE K(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:K {id:1,v:1}),(:K {id:2}),(:K {id:3,v:3})");
    EXPECT_EQ(rows(c, "UNWIND [1,NULL] AS u OPTIONAL MATCH (b:K) WHERE u IS NULL AND b.id = 1 RETURN u, b.id"),
        (Rows{"1|", "|1"}));
    EXPECT_EQ(rows(c, "UNWIND [1,NULL,2] AS u OPTIONAL MATCH (b:K) WHERE b.id = coalesce(u, 3) RETURN u, b.id"),
        (Rows{"1|1", "2|2", "|3"}));
    EXPECT_EQ(rows(c, "UNWIND [1,NULL,2] AS u OPTIONAL MATCH (b:K) WHERE b.id = u RETURN u, b.id"),
        (Rows{"1|1", "2|2", "|"}));
    EXPECT_EQ(rows(c, "UNWIND [1,NULL] AS u RETURN u, EXISTS { MATCH (b:K) WHERE u IS NULL } AS e"),
        (Rows{"1|false", "|true"}));
    EXPECT_EQ(rows(c, "UNWIND [1,NULL] AS u RETURN u, COUNT { MATCH (b:K) WHERE u IS NULL } AS e"), (Rows{"1|0", "|3"}));
    EXPECT_EQ(rows(c, "UNWIND [1,NULL] AS u WITH u WHERE EXISTS { MATCH (b:K) WHERE u IS NULL } RETURN u"), Rows{""});
    EXPECT_EQ(rows(c, "UNWIND [1,NULL] AS u WITH u WHERE NOT EXISTS { MATCH (b:K) WHERE u IS NULL } RETURN u"), Rows{"1"});
    // The same as when the value comes with its node.
    EXPECT_EQ(rows(c, "MATCH (a:K) WITH a.v AS z OPTIONAL MATCH (b:K) WHERE z IS NULL AND b.id = 1 RETURN z, b.id"),
        (Rows{"1|", "3|", "|1"}));
    EXPECT_EQ(rows(c, "MATCH (a:K) OPTIONAL MATCH (b:K) WHERE a.v IS NULL AND b.id = 1 RETURN a.v, b.id"),
        (Rows{"1|", "3|", "|1"}));
    // Spilled joins partition NULLs together.
    run(c, "CALL gpu_memory_limit=1");
    EXPECT_EQ(rows(c, "UNWIND [1,NULL] AS u OPTIONAL MATCH (b:K) WHERE u IS NULL AND b.id = 1 RETURN u, b.id"),
        (Rows{"1|", "|1"}));
}

// `a = b` is false for NaN, in a filter and in the hash join the same predicate turns into.
TEST(ReviewExec, NanKeysOfAnInnerJoinMatchNothing) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, d DOUBLE, f FLOAT, PRIMARY KEY(id))");
    run(c, "CREATE (:T {id:1,d:1.5,f:1.5}),(:T {id:2,d:0.0/0.0,f:0.0/0.0}),(:T {id:3,d:0.0,f:0.0}),(:T {id:4,d:-0.0,f:-0.0}),(:T {id:5})");
    const Rows expected{"1|1", "3|3", "3|4", "4|3", "4|4"};
    EXPECT_EQ(rows(c, "MATCH (a:T), (b:T) WHERE a.d = b.d RETURN a.id, b.id"), expected);
    EXPECT_EQ(rows(c, "MATCH (a:T), (b:T) WHERE a.f = b.f RETURN a.id, b.id"), expected);
    EXPECT_EQ(rows(c, "MATCH (a:T), (b:T) WHERE a.f = b.d RETURN a.id, b.id"), expected);
    EXPECT_EQ(rows(c, "MATCH (a:T) WITH collect(a) AS l UNWIND l AS x UNWIND l AS y WITH x, y WHERE x.d = y.d RETURN x.id, y.id"),
        expected);
    run(c, "CALL gpu_memory_limit=1");
    EXPECT_EQ(rows(c, "MATCH (a:T), (b:T) WHERE a.d = b.d RETURN a.id, b.id"), expected);
}

TEST(ReviewExec, SkipPlusLimitBeyondInt64) {
    Database db(":memory:", tinySegments());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:P {id:1}),(:P {id:2}),(:P {id:3}),(:P {id:4}),(:P {id:5})");
    const std::string most = "9223372036854775807";
    EXPECT_EQ(rows(c, "MATCH (a:P) WITH a SKIP 1 LIMIT " + most + " RETURN count(*)"), Rows{"4"});
    EXPECT_EQ(rows(c, "MATCH (a:P) RETURN a.id ORDER BY a.id SKIP 3 LIMIT " + most), (Rows{"4", "5"}));
    EXPECT_EQ(rows(c, "MATCH (a:P) WITH a ORDER BY a.id SKIP " + most + " LIMIT 1 RETURN count(*)"), Rows{"0"});
    EXPECT_EQ(rows(c, "MATCH (a:P) WITH a ORDER BY a.id SKIP 1 LIMIT " + most + " RETURN count(*)"), Rows{"4"});
    // Per query, in a batch.
    auto stmt = c.prepare("MATCH (a:P) WITH a ORDER BY a.id SKIP $s LIMIT $n RETURN a.id");
    const std::vector<Parameters> sets = {{{"s", Value(int64_t{3})}, {"n", Value(INT64_MAX)}},
        {{"s", Value(int64_t{4})}, {"n", Value(INT64_MAX)}}};
    auto batch = c.executeBatch(stmt.get(), sets);
    ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
    EXPECT_EQ(batch->getNumRows(), 3u);
    auto unordered = c.prepare("MATCH (a:P) WITH a SKIP $s LIMIT 9223372036854775807 RETURN a.id");
    auto many = c.executeBatch(unordered.get(), {{{"s", Value(int64_t{3})}}, {{"s", Value(int64_t{4})}}});
    ASSERT_TRUE(many->isSuccess()) << many->getErrorMessage();
    EXPECT_EQ(many->getNumRows(), 3u);
}

// Several outer values read by the pattern's predicates: each one is part of the input and a key.
TEST(ReviewExec, CorrelationOnSeveralPlainValues) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE A(id INT64, x INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE R(FROM A TO A, w INT64)");
    run(c, "CREATE (:A {id:1,x:1}),(:A {id:2,x:2}),(:A {id:3,x:1})");
    run(c, "MATCH (a:A {id:1}),(b:A {id:2}) CREATE (a)-[:R {w:1}]->(b),(b)-[:R {w:2}]->(a)");
    EXPECT_EQ(rows(c, "MATCH (a:A) WITH a.x AS p, a.id AS q OPTIONAL MATCH (b:A) WHERE b.x = p AND b.id = q RETURN p, q, b.id"),
        (Rows{"1|1|1", "1|3|3", "2|2|2"}));
    EXPECT_EQ(rows(c, "UNWIND [1,2] AS p UNWIND [1,2] AS q RETURN p, q, EXISTS { MATCH (a:A) WHERE a.x = p AND a.id = q } AS e"),
        (Rows{"1|1|true", "1|2|false", "2|1|false", "2|2|true"}));
    EXPECT_EQ(rows(c, "UNWIND [1,2] AS p UNWIND [1,2] AS q RETURN p, q, COUNT { MATCH (a:A) WHERE a.x = p AND a.id >= q } AS e"),
        (Rows{"1|1|2", "1|2|1", "2|1|1", "2|2|1"}));
    EXPECT_EQ(rows(c, "MATCH (a:A)-[r0:R]->(b:A), (a)-[r1:R]->(d:A) OPTIONAL MATCH (a)-[r4:R]->(c:A) "
                      "WHERE r0.w = r1.w AND r1.w = 1 RETURN count(r4.w)"),
        Rows{"1"});
}

// Concurrent executions of one statement merge into a batch only if their connections would answer
// the same: the batch runs with the settings of its leader.
TEST(ReviewExec, ScheduledBatchesKeepEachConnectionsSettings) {
    Database db(":memory:", testConfig());
    {
        Connection c(&db);
        run(c, "CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
        run(c, "CREATE REL TABLE K(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
        run(c, "CREATE (:P {id:1}),(:P {id:2})");
        run(c, "MATCH (a:P {id:1}),(b:P {id:2}) CREATE (a)-[:K {w:1,vf:0,vt:10}]->(b),(a)-[:K {w:2,vf:10,vt:20}]->(b)");
    }
    const std::string query = "MATCH (a:P)-[r:K]->(b:P) WHERE a.id = $id RETURN r.w";
    for (int round = 0; round < 5; round++) {
        Rows answers[2];
        std::thread threads[2];
        for (int t = 0; t < 2; t++) {
            threads[t] = std::thread([&, t] {
                Connection c(&db);
                run(c, "CALL gpu_batch_window_ms = 300");
                run(c, "CALL gpu_max_batch = 2");
                run(c, std::string("CALL valid_time = ") + (t == 0 ? "5" : "15"));
                auto stmt = c.prepare(query);
                auto r = c.execute(stmt.get(), {{"id", Value(int64_t{1})}});
                ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
                answers[t] = resultRows(*r);
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        EXPECT_EQ(answers[0], Rows{"1"}) << "round " << round;
        EXPECT_EQ(answers[1], Rows{"2"}) << "round " << round;
    }
}

// A range predicate between two sides becomes a join that sorts one side; NaN sorts last there, but
// no comparison with NaN holds.
TEST(ReviewExec, RangeJoinTreatsNanLikeAFilter) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, d DOUBLE, PRIMARY KEY(id))");
    run(c, "CREATE (:T {id:1,d:1.5}),(:T {id:2,d:0.0/0.0}),(:T {id:3,d:2.5}),(:T {id:4})");
    const auto filtered = [&](const std::string& op) {
        // A cross product and a filter: CASE keeps the predicate out of the range join.
        return rows(c, "MATCH (a:T), (b:T) WITH a, b, CASE WHEN a.d " + op + " b.d THEN 1 ELSE 0 END AS m WHERE m = 1 RETURN a.id, b.id");
    };
    EXPECT_EQ(rows(c, "MATCH (a:T), (b:T) WHERE a.d < b.d RETURN a.id, b.id"), Rows{"1|3"});
    EXPECT_EQ(rows(c, "MATCH (a:T), (b:T) WHERE a.d > b.d RETURN a.id, b.id"), Rows{"3|1"});
    for (const char* op : {"<", "<=", ">", ">="}) {
        SCOPED_TRACE(op);
        EXPECT_EQ(rows(c, std::string("MATCH (a:T), (b:T) WHERE a.d ") + op + " b.d RETURN a.id, b.id"), filtered(op));
    }
    EXPECT_EQ(rows(c, "UNWIND [1.0, 0.0/0.0, NULL] AS v MATCH (b:T) WHERE b.d > v RETURN v, b.id"), (Rows{"1.0|1", "1.0|3"}));
    EXPECT_EQ(rows(c, "UNWIND [2.0, 0.0/0.0, NULL] AS v MATCH (b:T) WHERE b.d <= v RETURN v, b.id"), Rows{"2.0|1"});
}

// Review W2 (REVIEW_2026-11-10_exec) claimed that two relationship variables of one MATCH must bind
// distinct relationships (openCypher's relationship isomorphism). guide/01 defines plain Cypher
// semantics as exactly Kuzu's, and the oracle (kuzu-ref, run on this graph) keeps r1 = r2: pattern
// matching is homomorphic, relationships repeat; TRAIL is the way to ask for distinct ones
// (SPEC_DECISIONS Y1). Every expected row set below is the oracle's answer.
TEST(ReviewExec, RelationshipsOfOnePatternMayRepeatAsInTheOracle) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE K(FROM P TO P, w INT64)");
    run(c, "CREATE REL TABLE L(FROM P TO P)");
    run(c, "CREATE (a:P {id:0}), (b:P {id:1}), (c:P {id:2})");
    run(c, "MATCH (a:P {id:0}) CREATE (a)-[:K {w:1}]->(a)"); // self-loop
    run(c, "MATCH (a:P {id:0}), (b:P {id:1}) CREATE (a)-[:K {w:2}]->(b), (a)-[:K {w:3}]->(b), (b)-[:K {w:4}]->(a)");
    run(c, "MATCH (a:P {id:0}), (b:P {id:1}) CREATE (a)-[:L]->(b)");
    // Two hops: the self-loop walked twice (0|0|0|1|1) is a row.
    const Rows twoHops{"0|0|0|1|1", "0|0|1|1|2", "0|0|1|1|3", "0|1|0|2|4", "0|1|0|3|4", "1|0|0|4|1", "1|0|1|4|2",
        "1|0|1|4|3"};
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r1:K]->(b:P)-[r2:K]->(c:P) RETURN a.id, b.id, c.id, r1.w, r2.w"), twoHops);
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r1:K]->(b:P)-[r2:K]->(c:P) RETURN count(*)"), Rows{"8"});
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r1:K]->(b:P)-[r2:K]->(c:P) WHERE id(r1) <> id(r2) RETURN count(*)"), Rows{"7"});
    // Parallel edges between the same ends (the Intersect rewrite): every pair, r1 = r2 included,
    // in one pattern as in two MATCH clauses.
    const Rows pairs{"0|0|1|1", "0|1|2|2", "0|1|2|3", "0|1|3|2", "0|1|3|3", "1|0|4|4"};
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r1:K]->(b:P), (a)-[r2:K]->(b) RETURN a.id, b.id, r1.w, r2.w"), pairs);
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r1:K]->(b:P) MATCH (a)-[r2:K]->(b) RETURN a.id, b.id, r1.w, r2.w"), pairs);
    run(c, "CALL enable_wcoj=false");
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r1:K]->(b:P), (a)-[r2:K]->(b) RETURN a.id, b.id, r1.w, r2.w"), pairs);
    run(c, "CALL enable_wcoj=true");
    // Undirected: each edge seen from both ends.
    EXPECT_EQ(rows(c, "MATCH (a:P)-[r1:K]-(b:P)-[r2:K]-(c:P) WHERE a.id = 0 AND b.id = 0 "
                      "RETURN a.id, b.id, c.id, r1.w, r2.w"),
        (Rows{"0|0|0|1|1", "0|0|0|1|1", "0|0|0|1|1", "0|0|0|1|1", "0|0|1|1|2", "0|0|1|1|2", "0|0|1|1|3",
            "0|0|1|1|3", "0|0|1|1|4", "0|0|1|1|4"}));
    // OPTIONAL MATCH after the pattern: its relationship may repeat r1 or r2 too.
    EXPECT_EQ(rows(c, "MATCH (a:P {id:0})-[r1:K]->(b:P)-[r2:K]->(c:P) OPTIONAL MATCH (b)-[r3:K]->(d:P) "
                      "RETURN a.id, b.id, c.id, r1.w, r2.w, r3.w"),
        (Rows{"0|0|0|1|1|1", "0|0|0|1|1|2", "0|0|0|1|1|3", "0|0|1|1|2|1", "0|0|1|1|2|2", "0|0|1|1|2|3",
            "0|0|1|1|3|1", "0|0|1|1|3|2", "0|0|1|1|3|3", "0|1|0|2|4|4", "0|1|0|3|4|4"}));
    // Variable-length (WALK by default): the fixed hop and the path share edges.
    EXPECT_EQ(rows(c, "MATCH (a:P {id:0})-[r1:K]->(b:P)-[r2:K*1..2]->(c:P) "
                      "RETURN a.id, b.id, c.id, r1.w, length(r2)"),
        (Rows{"0|0|0|1|1", "0|0|0|1|2", "0|0|0|1|2", "0|0|0|1|2", "0|0|1|1|1", "0|0|1|1|1", "0|0|1|1|2",
            "0|0|1|1|2", "0|1|0|2|1", "0|1|0|2|2", "0|1|0|3|1", "0|1|0|3|2", "0|1|1|2|2", "0|1|1|2|2",
            "0|1|1|3|2", "0|1|1|3|2"}));
    EXPECT_EQ(rows(c, "MATCH (a:P {id:0})-[r1:K*1..2]->(b:P)-[r2:K*1..2]->(c:P) RETURN count(*)"), Rows{"48"});
}

// ARCH-H3: the session time zone, like the rest of a statement's thread-local context, lives on the
// connection's thread. Morsel workers (gpu_streams > 1) parsed CAST(<string> AS TIMESTAMP) in UTC while the
// same query on one stream used the session zone.
TEST(ReviewExec, MorselWorkersSeeTheStatementContext) {
    Database db(":memory:", tinySegments(10)); // 1024 rows per segment: several morsels
    Connection c(&db);
    run(c, "CREATE NODE TABLE N(id INT64, s STRING, PRIMARY KEY(id))");
    run(c, "UNWIND range(1, 8000) AS i CREATE (:N {id: i, s: '2024-01-01 08:00:00'})");
    run(c, "CALL timezone = 'Asia/Shanghai'");
    const std::string query =
        "MATCH (n:N) WHERE CAST(n.s AS TIMESTAMP) = timestamp('2024-01-01 00:00:00Z') RETURN count(*)";
    EXPECT_EQ(rows(c, query), Rows{"8000"});
    run(c, "CALL gpu_streams = 4");
    const auto plan = rows(c, "EXPLAIN " + query);
    std::string all;
    for (const auto& line : plan) all += line + "\n";
    EXPECT_NE(all.find("MorselDriver"), std::string::npos) << all;
    EXPECT_EQ(rows(c, query), Rows{"8000"});
    run(c, "CALL gpu_streams = 1");
}

// NEW-8: RANDOM() / GEN_RANDOM_UUID() under morsel workers (gpu_streams > 1) must not repeat one value sequence per
// worker, and SETSEED must not be written from several threads.
TEST(ReviewExec, RandomValuesDoNotRepeatAcrossMorselWorkers) {
    Database db(":memory:", tinySegments(10)); // 1024 rows per segment: several morsels
    Connection c(&db);
    run(c, "CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(1, 8000) AS i CREATE (:N {id: i})");
    run(c, "CALL gpu_streams = 4");
    const std::vector<std::string> queries = {
        "MATCH (n:N) RETURN count(DISTINCT gen_random_uuid())",
        "MATCH (n:N) RETURN count(DISTINCT random())",
        "MATCH (n:N) WITH n, random() AS r WHERE r >= 0 RETURN count(DISTINCT r)",
        "MATCH (n:N) WHERE random() >= 0 RETURN count(DISTINCT gen_random_uuid())",
    };
    for (const auto& q : queries) {
        std::string plan;
        for (const auto& line : rows(c, "EXPLAIN " + q)) plan += line + "\n";
        EXPECT_EQ(rows(c, q), Rows{"8000"}) << q << "\n" << plan;
    }
    // With a seed the values are the same run after run.
    run(c, "RETURN setseed(0.25)");
    const auto first = rows(c, "MATCH (n:N) RETURN n.id, random()");
    run(c, "RETURN setseed(0.25)");
    EXPECT_EQ(rows(c, "MATCH (n:N) RETURN n.id, random()"), first);
    run(c, "CALL gpu_streams = 1");
}
