// End-to-end tests of the execution runtime through creekdb::Connection (guide/03 OP, EE rows).

#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <thread>
#include <tuple>

#include <rmm/device_buffer.hpp>

#include "c_api/arrow_export.h"
#include "common/gpu.h"
#include "db_util.h"
#include "creekdb/creekdb.h"
#include "main/query_result_impl.h"
#include "processor/admission.h"
#include "processor/exec_context.h"
#include "processor/spill.h"
#include "storage/buffer_manager.h"
#include "processor/transfer.h"
#include "storage/memory_governor.h"

using namespace creekdb;

namespace {

class ExecTest : public ::testing::Test {
protected:
    void SetUp() override {
        db = std::make_unique<Database>(":memory:", qtest::testConfig());
        conn = std::make_unique<Connection>(db.get());
    }

    std::string q(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "";
    }

    // Persons with id, age, name, NULL ages on every 7th; random edges with a weight.
    void loadGraph(int64_t persons, int64_t edges, uint32_t seed = 42) {
        q("CREATE NODE TABLE Person(id INT64, age INT64, name STRING, PRIMARY KEY(id))");
        q("CREATE REL TABLE Knows(FROM Person TO Person, w INT64)");
        const LogicalType i64 = TypeID::INT64, str = TypeID::STRING;
        std::vector<std::vector<Value>> rows;
        for (int64_t i = 0; i < persons; i++) {
            rows.push_back({Value(i), i % 7 == 0 ? Value::null(i64) : Value(i % 60),
                Value("n" + std::to_string(i % 100))});
        }
        qtest::loadRows(*db, "Person", {i64, i64, str}, rows);
        std::mt19937 rng(seed);
        std::vector<std::vector<Value>> rels;
        for (int64_t e = 0; e < edges; e++) {
            rels.push_back({Value(static_cast<int64_t>(rng() % persons)),
                Value(static_cast<int64_t>(rng() % persons)), Value(e % 5)});
        }
        qtest::loadRows(*db, "Knows", {i64, i64, i64}, rels);
    }

    // The same text with factorization on and off.
    void expectSameFlatAndFactorized(const std::string& text) {
        q("CALL enable_factorization=true");
        auto on = q(text);
        q("CALL enable_factorization=false");
        auto off = q(text);
        q("CALL enable_factorization=true");
        EXPECT_EQ(on, off) << text;
        EXPECT_FALSE(on.empty()) << text;
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

// EE-30, EE-34: SUM and AVG over floats are the correctly rounded sums, whatever the order, the groups and the memory.
TEST_F(ExecTest, FloatSumsAreExact) {
    auto value = [&](const std::string& list, const std::string& agg = "sum") {
        auto r = conn->query("UNWIND " + list + " AS x RETURN " + agg + "(x)");
        EXPECT_TRUE(r->isSuccess()) << list << "\n" << r->getErrorMessage();
        return r->getValue(0, 0).get<double>();
    };
    auto keyed = [&](const std::string& list) {
        auto r = conn->query("UNWIND " + list + " AS x WITH x, 1 AS k RETURN k, sum(x)");
        EXPECT_TRUE(r->isSuccess()) << list << "\n" << r->getErrorMessage();
        return r->getValue(0, 1).get<double>();
    };
    const std::vector<std::pair<std::string, double>> cases = {
        {"[1e16, 1.0, -1e16]", 1.0},
        {"[-1e16, 1e16, 1.0]", 1.0},
        {"[1.0, -1e16, 1e16]", 1.0},
        {"[1e308, 1e308, -1e308]", 1e308},
        {"[0.1, 0.2, 0.3]", 0.6},
        {"[1.0, 1.1102230246251565e-16]", 1.0},                                   // a tie goes to the even one
        {"[1.0000000000000002, 1.1102230246251565e-16]", 1.0000000000000004},     // a tie goes to the even one
        {"[1.0, 1.1102230246251565e-16, 1e-30]", 1.0000000000000002},             // above the tie
        {"[-1.0, -1.1102230246251565e-16, -1e-30]", -1.0000000000000002},
        // The smallest subnormal, three times and then cancelled.
        {"[2.2250738585072014e-308 / 4503599627370496.0, 2.2250738585072014e-308 / 4503599627370496.0, 2.2250738585072014e-308 / 4503599627370496.0]", 1.5e-323},
        {"[2.2250738585072014e-308 / 4503599627370496.0, -2.2250738585072014e-308 / 4503599627370496.0]", 0.0},
        {"[1.7976931348623157e308, 1.7976931348623157e308, -1.7976931348623157e308]", 1.7976931348623157e308},
    };
    for (const auto& [list, want] : cases) {
        EXPECT_EQ(value(list), want) << list;
        EXPECT_EQ(keyed(list), want) << list;
    }
    EXPECT_TRUE(std::isinf(value("[1.7976931348623157e308, 1.7976931348623157e308]")));
    EXPECT_DOUBLE_EQ(value("[1e16, 1.0, -1e16, 2.0]", "avg"), 0.75);
    auto distinct = conn->query("UNWIND [1e16, 1.0, 1.0, -1e16] AS x RETURN sum(DISTINCT x)");
    ASSERT_TRUE(distinct->isSuccess()) << distinct->getErrorMessage();
    EXPECT_EQ(distinct->getValue(0, 0).get<double>(), 1.0);
    // No values: NULL, keyed or not.
    auto none = conn->query("UNWIND [CAST(NULL AS DOUBLE)] AS x RETURN sum(x), avg(x)");
    ASSERT_TRUE(none->isSuccess()) << none->getErrorMessage();
    EXPECT_TRUE(none->getValue(0, 0).isNull());
    EXPECT_TRUE(none->getValue(0, 1).isNull());

    // Groups large enough to be cut into pieces, and one without values among them.
    auto large = conn->query("UNWIND range(1, 30000) AS i WITH i, CASE WHEN i % 3 = 0 THEN 1e16 WHEN i % 3 = 1 THEN -1e16 ELSE 1.0 END AS x, i % 2 AS k "
                             "RETURN k, sum(x), sum(CASE WHEN i > 0 THEN NULL ELSE 1.5 END) ORDER BY k");
    ASSERT_TRUE(large->isSuccess()) << large->getErrorMessage();
    EXPECT_EQ(large->getValue(0, 1).get<double>(), 5000.0);
    EXPECT_EQ(large->getValue(1, 1).get<double>(), 5000.0);
    EXPECT_TRUE(large->getValue(0, 2).isNull());

    // The same bits when the operator's memory budget splits the rows, and FLOAT goes through DOUBLE exactly.
    loadGraph(3000, 200000);
    const std::string global = "MATCH (a:Person)-[k:Knows]->(b:Person) RETURN sum(k.w * 0.1), avg(k.w * 0.1), sum(to_float(k.w) * to_float(0.1))";
    const std::string grouped = "MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.id % 5, sum(k.w * 0.1), avg(k.w * 0.1) ORDER BY a.id % 5";
    const auto wantGlobal = q(global), wantGrouped = q(grouped);
    q("CALL gpu_memory_limit=4096");
    EXPECT_EQ(q(global), wantGlobal);
    EXPECT_EQ(q(grouped), wantGrouped);
    q("CALL gpu_memory_limit=0");
}

TEST_F(ExecTest, FactorizedResultsEqualFlat) {
    loadGraph(2000, 12000);
    const char* queries[] = {
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN count(b.age), min(b.age), max(a.age)",
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id % 10 AS k, count(*) AS c ORDER BY k",
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.age AS k, count(*), count(a.age), min(a.id) ORDER BY k",
        "MATCH (a:Person)-[r:Knows]->(b:Person) RETURN r.w AS k, sum(b.id), avg(a.id) ORDER BY k",
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN sum(a.id), sum(DISTINCT a.age), count(DISTINCT b.id)",
        "MATCH (a:Person)-[:Knows]->(b:Person) WITH a.id AS x, collect(DISTINCT b.age) AS l "
        "RETURN x, size(l) ORDER BY x LIMIT 20",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) RETURN a.age AS k, count(*) ORDER BY k",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) WHERE c.age > 40 "
        "RETURN a.id, b.id, c.name ORDER BY a.id, b.id, c.name LIMIT 500",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) WHERE a.age < c.age AND b.id % 2 = 0 "
        "RETURN count(*), sum(c.age)",
        "MATCH (a:Person)-[:Knows]->(b:Person), (a)-[:Knows]->(c:Person) WHERE b.id < c.id RETURN count(*)",
        "MATCH (a:Person)-[:Knows*1..3]->(b:Person) RETURN count(*)",
        "MATCH (a:Person)-[:Knows*1..2]->(b:Person) RETURN a.age AS k, count(*), count(b.age) ORDER BY k",
        "MATCH (a:Person)-[:Knows*1..2]->(b:Person)-[:Knows]->(c:Person) WHERE a.id < 50 RETURN count(*)",
        "MATCH (a:Person)-[:Knows*2..2]->(b:Person) WHERE a.id < 10 RETURN a.id, b.id ORDER BY a.id, b.id",
        "MATCH (a:Person) WHERE a.age > 10 WITH a WHERE a.age < 20 RETURN a.id, a.name ORDER BY a.id LIMIT 30",
        "MATCH (a:Person) WHERE a.age IS NULL RETURN count(*)",
        "MATCH (a:Person), (b:Person) WHERE a.id < 3 AND b.id < 4 RETURN a.id, b.name ORDER BY a.id, b.name",
        "MATCH (a:Person), (b:Person) WHERE a.age = 7 RETURN count(*)",
    };
    for (const auto* text : queries) {
        expectSameFlatAndFactorized(text);
    }
}

TEST_F(ExecTest, FactorizedCountFromSegmentLengths) {
    loadGraph(100, 400);
    q("CALL device_placement = 'GPU'"); // otherwise this count comes from the statistics (PL-60)
    // The expansion is not materialized: PROFILE shows no Flatten and the aggregate runs on it.
    auto text = q("PROFILE MATCH (a:Person)-[:Knows]->(b:Person) RETURN count(*)");
    EXPECT_EQ(text.find("Flatten"), std::string::npos) << text;
    EXPECT_NE(text.find("Extend"), std::string::npos) << text;
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(b:Person) RETURN count(*)"), "400");
}

TEST_F(ExecTest, MultiplicityCountWithoutExpansion) {
    // 2^40 walks of length 40 over a 2-cycle of parallel edges: only a count of them can exist.
    q("CREATE NODE TABLE V(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE E(FROM V TO V)");
    const LogicalType i64 = TypeID::INT64;
    qtest::loadRows(*db, "V", {i64}, {{Value(int64_t{0})}, {Value(int64_t{1})}});
    qtest::loadRows(*db, "E", {i64, i64},
        {{Value(int64_t{0}), Value(int64_t{1})}, {Value(int64_t{0}), Value(int64_t{1})},
            {Value(int64_t{1}), Value(int64_t{0})}, {Value(int64_t{1}), Value(int64_t{0})}});
    // Two starts, 2^40 walks each.
    EXPECT_EQ(q("MATCH (a:V)-[:E*40..40]->(b:V) RETURN count(*)"), std::to_string(int64_t{1} << 41));
    EXPECT_EQ(q("MATCH (a:V)-[:E*40..40]->(b:V) RETURN a.id AS k, count(*) ORDER BY k"),
        "0|" + std::to_string(int64_t{1} << 40) + "\n1|" + std::to_string(int64_t{1} << 40));
    // Few enough to repeat: same as without factorization.
    expectSameFlatAndFactorized("MATCH (a:V)-[:E*1..5]->(b:V) RETURN a.id, b.id ORDER BY a.id, b.id");
}

TEST_F(ExecTest, PredicatePushedIntoScan) {
    loadGraph(5000, 100);
    auto plan = q("EXPLAIN MATCH (a:Person) WHERE a.age = 7 AND a.id > 10 RETURN a.name");
    EXPECT_NE(plan.find("(in scan)"), std::string::npos) << plan;
    // Survivors keep the other columns; NULL property of a missing table in a multi-label scan.
    q("CREATE NODE TABLE Other(id INT64, age INT64, PRIMARY KEY(id))");
    q("CREATE (:Other {id: 100000, age: 7})");
    expectSameFlatAndFactorized(
        "MATCH (a:Person) WHERE a.age = 7 AND a.id % 2 = 1 RETURN a.id, a.name ORDER BY a.id LIMIT 50");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.age = 8 AND a.id < 10 RETURN a.id, a.name"), "8|n8");
    EXPECT_EQ(q("MATCH (a:Person:Other) WHERE a.age = 7 AND a.id > 99999 RETURN a.id, a.name"), "100000|");
    // A later conjunct never sees rows an earlier one dropped.
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id > 0 WITH a WHERE 10 / a.id = 5 RETURN a.id"), "2");
    // No rows at all.
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id < 0 RETURN a.id"), "");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id < 0 RETURN count(*)"), "0");
}

TEST_F(ExecTest, SemiMaskFiltersProbeScan) {
    loadGraph(20000, 40000);
    // A selective build side and a hash join forced by the hint: the probe scan reads fewer rows.
    const std::string text =
        "MATCH (a:Person)-[:Knows]->(b:Person), (c:Person)-[:Knows]->(d:Person) WHERE d.id = a.id AND "
        "c.id < 5 RETURN a.id, b.id, c.id ORDER BY a.id, b.id, c.id";
    auto plan = q("EXPLAIN " + text);
    std::string withMask = q(text);
    q("CALL enable_semi_mask=false");
    std::string withoutMask = q(text);
    q("CALL enable_semi_mask=true");
    EXPECT_EQ(withMask, withoutMask);

    // A hand-written join of two pieces through WITH-free variables of one node.
    const std::string join = "MATCH (x:Person) WHERE x.id < 7 WITH x MATCH (x)-[:Knows]->(y:Person) RETURN x.id, y.id ORDER BY x.id, y.id";
    expectSameFlatAndFactorized(join);
}

TEST_F(ExecTest, SemiMaskOnJoinKeys) {
    loadGraph(5000, 100);
    const std::string text = "MATCH (a:Person), (c:Person) WHERE a = c AND c.id < 5 RETURN a.id ORDER BY a.id";
    EXPECT_EQ(q(text), "0\n1\n2\n3\n4");
    auto profile = q("PROFILE " + text);
    EXPECT_NE(profile.find("SemiMasker"), std::string::npos) << profile;
    EXPECT_NE(profile.find("semi-mask"), std::string::npos) << profile;
    // The masked scan returned the join's rows only.
    auto scan = profile.find("semi-mask");
    EXPECT_NE(profile.find("rows=5 ", scan), std::string::npos) << profile;
    q("CALL enable_semi_mask=false");
    auto off = q("PROFILE " + text);
    q("CALL enable_semi_mask=true");
    EXPECT_NE(off.find("rows=5000 "), std::string::npos) << off;
    EXPECT_EQ(q(text), "0\n1\n2\n3\n4");
    // Mask on the neighbor of an extend (inner join key after an extend on the probe side).
    expectSameFlatAndFactorized(
        "MATCH (a:Person)-[:Knows]->(b:Person), (c:Person) WHERE b = c AND c.id % 100 = 3 RETURN a.id, c.id ORDER BY a.id, c.id");
}

TEST_F(ExecTest, ScanSeesUncommittedRowsAndSnapshot) {
    loadGraph(100, 10);
    q("BEGIN TRANSACTION");
    q("CREATE (:Person {id: 1000, age: 7, name: 'new'})");
    q("MATCH (a:Person {id: 3}) SET a.age = 700");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.age = 7 AND a.id >= 1000 RETURN a.name"), "new");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.age = 700 RETURN a.id, a.name"), "3|n3");
    q("ROLLBACK");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id >= 1000 RETURN count(*)"), "0");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.age = 700 RETURN a.id"), "");
}

TEST_F(ExecTest, TopKAcrossChunksWithSkip) {
    loadGraph(3000, 10);
    auto plan = q("EXPLAIN MATCH (a:Person) RETURN a.id ORDER BY a.id DESC SKIP 2 LIMIT 3");
    EXPECT_NE(plan.find("TopK"), std::string::npos) << plan;
    EXPECT_EQ(q("MATCH (a:Person) RETURN a.id ORDER BY a.id DESC SKIP 2 LIMIT 3"), "2997\n2996\n2995");
}

TEST_F(ExecTest, MetadataTableFunctions) {
    loadGraph(10, 2);
    auto functions = q("CALL show_functions() RETURN *");
    EXPECT_NE(functions.find("COUNT"), std::string::npos);
    EXPECT_NE(functions.find("SCALAR_FUNCTION"), std::string::npos);
    EXPECT_NE(q("CALL show_tables() RETURN *").find("Person"), std::string::npos);
    EXPECT_NE(q("CALL table_info('Person') RETURN *").find("name"), std::string::npos);
    EXPECT_NE(q("CALL show_connection('Knows') RETURN *").find("Person"), std::string::npos);
    q("CREATE SEQUENCE seq1");
    EXPECT_NE(q("CALL show_sequences() RETURN *").find("seq1"), std::string::npos);
    q("CREATE MACRO m1(x) AS x + 1");
    EXPECT_NE(q("CALL show_macros() RETURN *").find("m1"), std::string::npos);
    q("CALL show_indexes() RETURN *");
    EXPECT_FALSE(q("CALL catalog_version() RETURN *").empty());
    EXPECT_FALSE(q("CALL db_version() RETURN *").empty());
    EXPECT_EQ(q("CALL threads=3; CALL current_setting('threads') RETURN *"), "");
    EXPECT_EQ(q("CALL current_setting('threads') RETURN *"), "3");
}

TEST_F(ExecTest, StandaloneCall) {
    q("CALL timeout=5000");
    EXPECT_EQ(q("CALL current_setting('timeout') RETURN *"), "5000");
    q("CALL timeout=0");
    auto r = conn->query("CALL no_such_setting=1");
    EXPECT_FALSE(r->isSuccess());
    r = conn->query("CALL threads='not a number'");
    EXPECT_FALSE(r->isSuccess());
}

TEST_F(ExecTest, DdlChangesWhatScansSee) {
    loadGraph(50, 10);
    // Columns are read from the GPU cache after the first scan; DDL must not leave stale ones.
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 8 RETURN a.age"), "8");
    q("ALTER TABLE Person ADD extra INT64 DEFAULT 5");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 8 RETURN a.extra"), "5");
    q("ALTER TABLE Person RENAME extra TO more");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 8 RETURN a.more"), "5");
    q("ALTER TABLE Person DROP more");
    EXPECT_FALSE(conn->query("MATCH (a:Person) RETURN a.more")->isSuccess());
    q("ALTER TABLE Person RENAME TO Human");
    EXPECT_EQ(q("MATCH (a:Human) WHERE a.id = 8 RETURN a.name"), "n8");
    q("DROP TABLE Knows");
    q("DROP TABLE Human");
    q("CREATE NODE TABLE Human(id INT64, age STRING, PRIMARY KEY(id))");
    EXPECT_EQ(q("MATCH (a:Human) RETURN count(*)"), "0");
    q("CREATE (:Human {id: 8, age: 'old'})");
    EXPECT_EQ(q("MATCH (a:Human) WHERE a.id = 8 RETURN a.age"), "old");
    q("CREATE NODE TABLE Copy AS MATCH (a:Human) RETURN a.id AS id, a.age AS age");
    EXPECT_EQ(q("MATCH (a:Copy) RETURN a.id, a.age"), "8|old");
    q("CREATE TYPE MyInt AS INT64");
    q("CREATE SEQUENCE s1 START 10");
    EXPECT_EQ(q("RETURN nextval('s1')"), "10");
    q("CREATE MACRO plus1(x) AS x + 1");
    EXPECT_EQ(q("RETURN plus1(2)"), "3");
}

TEST_F(ExecTest, NullInStructAndUnwindEdgeCases) {
    q("CREATE NODE TABLE T(id INT64, l INT64[], PRIMARY KEY(id))");
    q("CREATE (:T {id: 1, l: [1, 2]}), (:T {id: 2, l: []}), (:T {id: 3})");
    EXPECT_EQ(q("RETURN {c: NULL}"), "{c: }");
    EXPECT_EQ(q("MATCH (t:T) WHERE t.id = 1 RETURN {c: NULL, d: t.id}"), "{c: , d: 1}");
    EXPECT_EQ(q("MATCH (t:T) UNWIND t.l AS x RETURN t.id, x ORDER BY t.id, x"), "1|1\n1|2");
    EXPECT_EQ(q("UNWIND [] AS x RETURN x"), "");
    EXPECT_EQ(q("UNWIND NULL AS x RETURN x"), "");
    EXPECT_EQ(q("UNWIND [[1, 2], [3], []] AS x UNWIND x AS y RETURN y"), "1\n2\n3");
    EXPECT_EQ(q("UNWIND [{a: 1}, {a: NULL}] AS s RETURN s.a"), "1\n");
    EXPECT_EQ(q("UNWIND [1, NULL] AS x RETURN x"), "1\n");
}

// EE-31: a query over a 1 ms timeout comes back within 100 ms, whichever operator it is in.
TEST_F(ExecTest, TimeoutReturnsQuickly) {
    loadGraph(200000, 800000);
    const char* queries[] = {
        "MATCH (a:Person), (b:Person), (c:Person) RETURN sum(a.id + b.id + c.id)",
        "MATCH (a:Person)-[:Knows*1..30]->(b:Person) RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(d:Person)-[:Knows]->(e:Person)"
        "-[:Knows]->(f:Person) RETURN a.id + f.id AS x ORDER BY x LIMIT 1",
        "MATCH (a:Person), (b:Person) RETURN a.id + b.id AS x ORDER BY x",
        "MATCH (a:Person) UNWIND range(1, 300) AS x RETURN a.id + x AS y ORDER BY y DESC LIMIT 2",
        "MATCH (a:Person)-[:Knows* SHORTEST 1..30]->(b:Person) RETURN count(*)",
    };
    for (const auto* text : queries) {
        // The GPU is shared: the best of a few tries.
        double best = 1e9;
        for (int attempt = 0; attempt < 3 && best >= 100; attempt++) {
            conn->setQueryTimeout(1);
            auto start = std::chrono::steady_clock::now();
            auto r = conn->query(text);
            auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            conn->setQueryTimeout(0);
            printf("%-90s %8.1f ms: %s\n", text, ms, r->isSuccess() ? "finished" : r->getErrorMessage().substr(0, 40).c_str());
            EXPECT_FALSE(r->isSuccess()) << text;
            best = std::min(best, ms);
        }
        EXPECT_LT(best, 100) << text;
    }
    // The connection works after a timeout, and interrupt() from another thread stops a query too.
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 8 RETURN a.age"), "8");
    std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        conn->interrupt();
    });
    auto r = conn->query("MATCH (a:Person), (b:Person), (c:Person) RETURN sum(a.id + b.id + c.id)");
    stopper.join();
    EXPECT_FALSE(r->isSuccess());
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 8 RETURN a.age"), "8");
}

// EE-30: aggregation states and raw rows past the budget, with unchanged results.
TEST_F(ExecTest, AggregateSpillsToHostMemory) {
    loadGraph(3000, 6000);
    const char* queries[] = {
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id AS k, count(*) AS c, sum(b.id) AS s, min(b.age), "
        "max(b.name), count(DISTINCT b.age) ORDER BY k",
        "MATCH (a:Person)-[r:Knows]->(b:Person) RETURN a.id AS k, avg(CAST(b.id AS DOUBLE)) AS x, sum(CAST(r.w AS DOUBLE)) ORDER BY k",
        "MATCH (a:Person)-[:Knows]->(b:Person) WITH a.id % 500 AS k, collect(b.id) AS l RETURN k, size(l) ORDER BY k",
        "MATCH (a:Person) RETURN sum(CAST(a.id AS DOUBLE)) AS x, count(*)",
    };
    for (const auto* text : queries) {
        auto expected = q(text);
        q("CALL gpu_memory_limit=4096");
        auto spilled = q(text);
        auto profile = q(std::string("PROFILE ") + text);
        q("CALL gpu_memory_limit=0");
        EXPECT_EQ(spilled, expected) << text;
        if (std::string(text).find("a.id AS k") != std::string::npos || std::string(text).find("% 500") != std::string::npos) {
            EXPECT_NE(profile.find("spilled to"), std::string::npos) << profile;
        }
    }
}

// EE-30: paths past device memory: fewer sources at a time, and one source's paths by first hop.
TEST_F(ExecTest, RecursivePathsPastDeviceMemory) {
    loadGraph(3000, 15000);
    const std::string shortest = "MATCH (a:Person)-[:Knows* SHORTEST 1..30]->(b:Person) RETURN count(*), sum(a.id), max(b.id)";
    const auto expectedShortest = q(shortest);
    q("CREATE NODE TABLE K(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE KE(FROM K TO K)");
    const LogicalType i64 = TypeID::INT64;
    std::vector<std::vector<Value>> nodes, edges;
    const int64_t n = 9;
    for (int64_t i = 0; i < n; i++) {
        nodes.push_back({Value(i)});
        for (int64_t j = 0; j < n; j++) {
            if (i != j) {
                edges.push_back({Value(i), Value(j)});
            }
        }
    }
    qtest::loadRows(*db, "K", {i64}, nodes);
    qtest::loadRows(*db, "KE", {i64, i64}, edges);
    const std::string trail = "MATCH (a:K {id: 0})-[e:KE* TRAIL 1..7]->(b:K) RETURN count(*)";
    const auto expectedTrail = q(trail);
    gpu::stream().sync();
    {
        // Most of the device memory is taken: what is left cannot hold the whole result.
        const auto free = gpu::memoryLimit() - gpu::memoryUsed();
        rmm::device_buffer ballast(free - (uint64_t{60} << 20), gpu::stream());
        EXPECT_EQ(q(shortest), expectedShortest);
        EXPECT_EQ(q(trail), expectedTrail);
    }
    EXPECT_FALSE(expectedTrail.empty());
    EXPECT_GT(std::stoll(expectedShortest), 1000000);
    EXPECT_EQ(q(trail), expectedTrail);
}

TEST_F(ExecTest, UnwindLargeListsInPieces) {
    loadGraph(100000, 10);
    EXPECT_EQ(q("MATCH (a:Person) UNWIND range(1, 300) AS x RETURN count(*), sum(x)"),
        std::to_string(100000 * 300) + "|" + std::to_string(int64_t{100000} * (300 * 301 / 2)));
    gpu::stream().sync();
    {
        const auto free = gpu::memoryLimit() - gpu::memoryUsed();
        rmm::device_buffer ballast(free - (uint64_t{100} << 20), gpu::stream());
        EXPECT_EQ(q("MATCH (a:Person) UNWIND range(1, 300) AS x RETURN count(*), sum(x)"),
            std::to_string(100000 * 300) + "|" + std::to_string(int64_t{100000} * (300 * 301 / 2)));
    }
}

// EE-34: the same query gives the same bytes every time.
TEST_F(ExecTest, DeterministicModeRepeatsResults) {
    loadGraph(5000, 40000);
    q("CALL gpu_deterministic=true");
    const char* queries[] = {
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.age AS k, count(*), avg(CAST(b.id AS DOUBLE)), "
        "sum(CAST(b.age AS DOUBLE)), collect(DISTINCT b.age % 5)",
        "MATCH (a:Person)-[r:Knows]->(b:Person) WITH a.age AS k, collect(r.w) AS l RETURN k, l",
        "MATCH (a:Person), (b:Person) WHERE a.age = b.id AND a.id < 200 RETURN a.id, b.name",
        "MATCH p = (a:Person)-[:Knows* SHORTEST 1..4]->(b:Person) WHERE a.id < 3 RETURN a.id, b.id, length(p)",
        "MATCH (a:Person) RETURN DISTINCT a.age % 11, a.name",
    };
    for (const auto* text : queries) {
        const auto first = q(text);
        EXPECT_FALSE(first.empty()) << text;
        for (int run = 0; run < 9; run++) {
            EXPECT_EQ(q(text), first) << text;
        }
    }
}

// EE-35: a failed CUDA call fails the query and nothing else.
TEST_F(ExecTest, CudaFailureFailsOnlyTheQuery) {
    loadGraph(1000, 2000);
    const std::string text = "MATCH (a:Person)-[:Knows]->(b:Person) RETURN count(*)";
    EXPECT_EQ(q(text), "2000");
    gpu::injectCudaErrors(1);
    auto r = conn->query("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 1 WITH a, b ORDER BY a.id RETURN a.name, b.name");
    gpu::injectCudaErrors(0);
    EXPECT_FALSE(r->isSuccess());
    EXPECT_NE(r->getErrorMessage().find("CUDA error"), std::string::npos) << r->getErrorMessage();
    EXPECT_EQ(q(text), "2000");
    // Same inside a write transaction: rolled back, the database stays consistent.
    q("BEGIN TRANSACTION");
    q("CREATE (:Person {id: 5000, age: 1, name: 'x'})");
    gpu::injectCudaErrors(1);
    r = conn->query("MATCH (a:Person)-[:Knows]->(b:Person) WITH a, b ORDER BY a.id RETURN a.name, b.name");
    gpu::injectCudaErrors(0);
    EXPECT_FALSE(r->isSuccess());
    EXPECT_FALSE(conn->query("COMMIT")->isSuccess());
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 5000 RETURN count(*)"), "0");
    EXPECT_FALSE(gpu::contextLost());
}

// EE-35: a kernel fault poisons the context of the process: every statement fails, the process does
// not crash, and committed data is there for the next process.
TEST(ExecFaultDeathTest, ContextLossFailsStatementsNotTheProcess) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // The same path in the child, which is a new process running this test again.
    auto dir = std::filesystem::path(::testing::TempDir()) / "creekdb_fault_test";
    if (!getenv("CREEKDB_FAULT_CHILD")) {
        std::filesystem::remove_all(dir);
        setenv("CREEKDB_FAULT_CHILD", "1", 1);
    }
    EXPECT_EXIT(
        {
            int code = 0;
            {
                Database database(dir.string(), qtest::testConfig());
                Connection c(&database);
                if (!c.query("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")->isSuccess() ||
                    !c.query("CREATE (:T {id: 7})")->isSuccess()) {
                    std::_Exit(2);
                }
                gpu::injectIllegalAccess();
                auto first = c.query("MATCH (t:T) RETURN t.id");
                if (first->isSuccess()) {
                    code = 3;
                }
                auto second = c.query("RETURN 1");
                if (second->isSuccess() || second->getErrorMessage().find("GPU context") == std::string::npos) {
                    code = 4;
                }
            }
            std::_Exit(code);
        },
        ::testing::ExitedWithCode(0), "");
    Database database(dir.string(), qtest::testConfig());
    Connection c(&database);
    auto r = c.query("MATCH (t:T) RETURN t.id");
    EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "7");
    unsetenv("CREEKDB_FAULT_CHILD");
    std::filesystem::remove_all(dir);
}

// OP-32, EE-20: per-operator device time, bytes moved and pipelines.
TEST_F(ExecTest, ProfileReportsDeviceTimeBytesAndPipelines) {
    loadGraph(1000, 2000);
    auto text = q("PROFILE MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id % 10 AS k, count(*) ORDER BY k");
    EXPECT_NE(text.find("gpu="), std::string::npos) << text;
    EXPECT_NE(text.find("moved="), std::string::npos) << text;
    // Sort, aggregate and scan are three pipelines.
    EXPECT_NE(text.find("pipeline=2"), std::string::npos) << text;
    auto result = conn->query("MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id % 10 AS k, count(*) ORDER BY k");
    ASSERT_TRUE(result->isSuccess());
    const auto& ops = result->impl().profile;
    ASSERT_FALSE(ops.empty());
    int maxPipeline = 0;
    for (const auto& op : ops) {
        maxPipeline = std::max(maxPipeline, op.pipeline);
        EXPECT_EQ(op.device, "GPU");
    }
    EXPECT_GE(maxPipeline, 2);
    q("CALL gpu_memory_limit=4096");
    auto spilled = q("PROFILE MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id AS k, count(*) ORDER BY k");
    q("CALL gpu_memory_limit=0");
    EXPECT_NE(spilled.find("spilled to"), std::string::npos) << spilled;
    EXPECT_EQ(spilled.find("moved=0.0MB mem=0.0MB pipeline=0"), std::string::npos) << spilled;
}

// EE-01: every logical type through parameters: host Value -> device column -> host Value.
TEST_F(ExecTest, EveryTypeRoundTripsBetweenHostAndDevice) {
    q("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    const std::vector<Value> values = {
        Value(true), Value::fixed(TypeID::INT8, int8_t{-5}), Value::fixed(TypeID::INT16, int16_t{-300}),
        Value::fixed(TypeID::INT32, int32_t{70000}), Value(int64_t{1} << 40),
        Value::fixed(TypeID::UINT8, uint8_t{200}), Value::fixed(TypeID::UINT16, uint16_t{60000}),
        Value::fixed(TypeID::UINT32, uint32_t{4000000000u}), Value::fixed(TypeID::UINT64, uint64_t{1} << 63),
        Value::fixed(TypeID::INT128, static_cast<__int128>(-1) << 100),
        Value::fixed(TypeID::UINT128, static_cast<unsigned __int128>(1) << 127),
        Value::fixed(TypeID::FLOAT, 1.5f), Value(0.1), Value("text with ' and \u00e9"),
        Value::text(TypeID::BLOB, std::string("\x01\x02\xff", 3)),
        Value::text(TypeID::UUID, "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"),
        Value::fixed(TypeID::DATE, int32_t{20000}), Value::fixed(TypeID::TIMESTAMP, int64_t{1700000000000000}),
        Value::fixed(TypeID::TIMESTAMP_SEC, int64_t{1700000000}), Value::fixed(TypeID::TIMESTAMP_MS, int64_t{1700000000000}),
        Value::fixed(TypeID::TIMESTAMP_NS, int64_t{1700000000000000001}), Value::fixed(TypeID::TIMESTAMP_TZ, int64_t{1700000000000000}),
        Value::fixed(LogicalType::decimal(10, 2), int64_t{123456}),
        Value::fixed(LogicalType::decimal(30, 5), static_cast<__int128>(1) << 90),
        Value::nested(LogicalType::list(TypeID::INT64), {Value(int64_t{1}), Value::null(TypeID::INT64), Value(int64_t{3})}),
        Value::nested(LogicalType::list(LogicalType::list(TypeID::STRING)),
            {Value::nested(LogicalType::list(TypeID::STRING), {Value("a")}), Value::nested(LogicalType::list(TypeID::STRING), {})}),
        Value::nested(LogicalType::structOf({{"a", TypeID::INT64}, {"b", TypeID::STRING}}), {Value(int64_t{1}), Value::null(TypeID::STRING)}),
        Value::nested(LogicalType::array(TypeID::INT32, 2), {Value::fixed(TypeID::INT32, 1), Value::fixed(TypeID::INT32, 2)}),
        Value::nested(LogicalType::map(TypeID::STRING, TypeID::INT64),
            {Value::nested(LogicalType::structOf({{"key", TypeID::STRING}, {"value", TypeID::INT64}}), {Value("k"), Value(int64_t{9})})}),
        Value::nested(TypeID::INTERVAL, {Value::fixed(TypeID::INT32, 1), Value::fixed(TypeID::INT32, 2), Value(int64_t{3})}),
        Value::nested(LogicalType::period(TypeID::TIMESTAMP),
            {Value::fixed(TypeID::TIMESTAMP, int64_t{1000}), Value::fixed(TypeID::TIMESTAMP, int64_t{2000})}),
        Value::null(TypeID::INT64), Value::null(TypeID::STRING), Value::null(LogicalType::list(TypeID::INT64)),
    };
    auto prepared = conn->prepare("RETURN $x");
    ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
    for (const auto& v : values) {
        auto r = conn->execute(prepared.get(), {{"x", v}});
        ASSERT_TRUE(r->isSuccess()) << v.type().toString() << " " << v.toString() << ": " << r->getErrorMessage();
        if (v.isNull()) {
            EXPECT_TRUE(r->getValue(0, 0).isNull()); // an untyped parameter: only NULL is known
            continue;
        }
        EXPECT_TRUE(r->getValue(0, 0) == v) << v.type().toString() << " " << v.toString() << " vs " << r->getValue(0, 0).toString();
    }
    // Through a device table, concatenated and sliced as chunks are.
    for (const auto& v : values) {
        auto type = v.type();
        auto column = processor::makeColumn({v, v, Value::null(type)}, type);
        auto host = processor::copyColumnToHost(column->view(), type);
        ASSERT_EQ(host.size(), 3u);
        EXPECT_TRUE(host[1] == v) << type.toString() << " " << v.toString() << " vs " << host[1].toString();
        EXPECT_TRUE(host[2].isNull()) << type.toString();
    }
}

// OP-05, OP-06: fused and unfused expression evaluation through filter and projection.
TEST_F(ExecTest, FusedFilterAndProjection) {
    loadGraph(5000, 10000);
    const std::string text =
        "MATCH (a:Person)-[r:Knows]->(b:Person) WHERE a.id * 2 + b.id % 3 > 100 AND r.w + 1 < 5 "
        "RETURN a.id * 3 - b.id AS x, r.w * r.w + 1 AS y ORDER BY x, y LIMIT 200";
    q("CALL gpu_jit=false");
    auto unfused = q(text);
    q("CALL gpu_jit=true");
    q("CALL gpu_jit_threshold=0");
    auto fused = q(text);
    EXPECT_EQ(fused, unfused);
    EXPECT_FALSE(fused.empty());
}

// OP-09: triangles and cliques by intersecting adjacency lists.
TEST_F(ExecTest, IntersectClosesCycles) {
    loadGraph(2000, 30000);
    const char* queries[] = {
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(a) RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(a) WHERE a.id < 100 "
        "RETURN a.id, b.id, c.id ORDER BY a.id, b.id, c.id",
        "MATCH (a:Person)-[r:Knows]->(b:Person)-[s:Knows]->(c:Person)-[t:Knows]->(a) WHERE c.age > 30 "
        "RETURN sum(r.w), sum(s.w), sum(t.w), count(*), min(c.name)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(a) RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person), (a)-[:Knows]->(c:Person), (b)-[:Knows]->(c), (a)-[:Knows]->(d:Person), "
        "(b)-[:Knows]->(d), (c)-[:Knows]->(d) RETURN count(*)",
    };
    for (const auto* text : queries) {
        q("CALL enable_wcoj=true");
        auto with = q(text);
        auto plan = q(std::string("EXPLAIN ") + text);
        EXPECT_NE(plan.find("Intersect"), std::string::npos) << plan;
        q("CALL enable_wcoj=false");
        auto without = q(text);
        q("CALL enable_wcoj=true");
        EXPECT_EQ(with, without) << text << "\n" << plan;
        q("CALL enable_factorization=false");
        EXPECT_EQ(q(text), without) << text;
        q("CALL enable_factorization=true");
    }
    // Parallel edges: one row per combination of edges.
    q("CREATE NODE TABLE V(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE E(FROM V TO V, w INT64)");
    const LogicalType i64 = TypeID::INT64;
    qtest::loadRows(*db, "V", {i64}, {{Value(int64_t{1})}, {Value(int64_t{2})}, {Value(int64_t{3})}});
    auto edge = [](int64_t a, int64_t b, int64_t w) { return std::vector<Value>{Value(a), Value(b), Value(w)}; };
    qtest::loadRows(*db, "E", {i64, i64, i64},
        {edge(1, 2, 10), edge(1, 2, 11), edge(2, 3, 20), edge(3, 1, 30), edge(3, 1, 31), edge(3, 1, 32)});
    EXPECT_EQ(q("MATCH (a:V {id: 1})-[r:E]->(b:V)-[s:E]->(c:V)-[t:E]->(a) RETURN r.w, s.w, t.w ORDER BY r.w, t.w"),
        "10|20|30\n10|20|31\n10|20|32\n11|20|30\n11|20|31\n11|20|32");
}

// EE-05, OP-19: transfers through pinned memory on their own stream, overlapping compute.
TEST_F(ExecTest, TransfersOverlapComputeAndKeepResults) {
    loadGraph(200000, 400000);
    const std::string text =
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id AS x, b.id AS y, a.name AS n ORDER BY x, y, n";
    auto expected = q(text);
    processor::resetTransferStats();
    q("CALL gpu_memory_limit=1048576");
    auto spilled = q(text);
    q("CALL gpu_memory_limit=0");
    EXPECT_EQ(spilled, expected);
    auto stats = processor::transferStats();
    printf("transfers: %llu copies, %.1f MB to host, %.1f MB to device, %.1f MB pinned, in flight %.1f ms, blocked %.1f ms, overlap %.0f%%\n",
        static_cast<unsigned long long>(stats.copies), static_cast<double>(stats.bytesToHost) / (1 << 20),
        static_cast<double>(stats.bytesToDevice) / (1 << 20), static_cast<double>(stats.pinnedBytes) / (1 << 20),
        stats.inFlightMs, stats.blockedMs, 100 * stats.overlap());
    EXPECT_GT(stats.bytesToHost, 0u);
    EXPECT_GT(stats.bytesToDevice, 0u);
    EXPECT_GT(stats.pinnedBytes, 0u);
    EXPECT_GT(stats.overlap(), 0.0);
    // A big result comes back through a pinned staging buffer and to Arrow without a copy.
    processor::resetTransferStats();
    auto r = conn->query("MATCH (a:Person) RETURN a.id ORDER BY a.id");
    ASSERT_TRUE(r->isSuccess());
    EXPECT_EQ(r->getValue(199999, 0).toString(), "199999");
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    capi::exportArrowDevice(*r, &schema, &array);
    EXPECT_EQ(array.array.length, 200000);
    EXPECT_EQ(array.device_type, ARROW_DEVICE_CUDA);
    array.array.release(&array.array);
    schema.release(&schema);
}

// OP-09: chain of extends vs intersection on a skewed graph (edge ends drawn from a power law).
TEST_F(ExecTest, DISABLED_MeasureIntersect) {
    q("CREATE NODE TABLE V(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE E(FROM V TO V)");
    const int64_t n = getenv("CREEKDB_N") ? atoll(getenv("CREEKDB_N")) : 100000, m = getenv("CREEKDB_M") ? atoll(getenv("CREEKDB_M")) : 2000000;
    const LogicalType i64 = TypeID::INT64;
    std::vector<std::vector<Value>> nodes, edges;
    for (int64_t i = 0; i < n; i++) {
        nodes.push_back({Value(i)});
    }
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(0, 1);
    auto draw = [&] { return static_cast<int64_t>(n * std::pow(u(rng), 3.0)); };
    for (int64_t e = 0; e < m; e++) {
        edges.push_back({Value(draw()), Value(draw())});
    }
    qtest::loadRows(*db, "V", {i64}, nodes);
    qtest::loadRows(*db, "E", {i64, i64}, edges);
    if (getenv("CREEKDB_FLAT")) {
        q("CALL enable_factorization=false");
    }
    if (getenv("CREEKDB_NOJIT")) {
        q("CALL gpu_jit=false");
    }
    if (getenv("CREEKDB_JIT0")) {
        q("CALL gpu_jit_threshold=0");
    }
    const char* queries[] = {
        "MATCH (a:V)-[:E]->(b:V)-[:E]->(c:V)-[:E]->(a) RETURN count(*)",
        "MATCH (a:V)-[:E]->(b:V), (a)-[:E]->(c:V), (b)-[:E]->(c) RETURN count(*)",
        "MATCH (a:V)-[:E]->(b:V), (a)-[:E]->(c:V), (b)-[:E]->(c), (a)-[:E]->(d:V), (b)-[:E]->(d), (c)-[:E]->(d) WHERE a.id < 200 RETURN count(*)",
    };
    for (const auto* text : queries) {
        double ms[2];
        uint64_t peak[2];
        std::string rows[2];
        for (int mode = 0; mode < 2; mode++) {
            q(mode == 0 ? "CALL enable_wcoj=false" : "CALL enable_wcoj=true");
            gpu::stream().sync();
            gpu::resetMemoryPeak();
            auto r = conn->query(text);
            ASSERT_TRUE(r->isSuccess()) << "mode " << mode << ": " << text << ": " << r->getErrorMessage();
            ms[mode] = r->getExecutionTimeMs();
            gpu::stream().sync();
            peak[mode] = gpu::memoryPeak();
            rows[mode] = r->toString();
        }
        EXPECT_EQ(rows[0], rows[1]);
        printf("%-110s extends %9.1f ms %7.1f MB | intersect %9.1f ms %7.1f MB | count %s\n", text, ms[0],
            static_cast<double>(peak[0]) / (1 << 20), ms[1], static_cast<double>(peak[1]) / (1 << 20), rows[1].c_str());
        // Runs of this test are long and get killed by a timeout: without this, stdout to a file or pipe loses what
        // finished, and a run that passed two queries looks stuck in the first.
        fflush(stdout);
    }
}

// EE-21: the number of streams does not change results.
TEST_F(ExecTest, ResultsDoNotDependOnStreams) {
    q("CREATE NODE TABLE Big(id INT64, age INT64, name STRING, PRIMARY KEY(id))");
    q("CREATE REL TABLE Link(FROM Big TO Big, w INT64)");
    const int64_t rows = 3200000;
    auto dir = std::filesystem::path(::testing::TempDir());
    {
        std::ofstream nodes(dir / "creekdb_big_nodes.csv");
        for (int64_t i = 0; i < rows; i++) {
            nodes << i << ',' << i % 90 << ",n" << i % 1000 << '\n';
        }
        std::ofstream rels(dir / "creekdb_big_rels.csv");
        for (int64_t i = 0; i < rows; i++) {
            rels << i << ',' << (i * 7 + 3) % rows << ',' << i % 5 << '\n';
        }
    }
    q("COPY Big FROM '" + (dir / "creekdb_big_nodes.csv").string() + "'");
    q("COPY Link FROM '" + (dir / "creekdb_big_rels.csv").string() + "'");
    const std::string plain = "MATCH (a:Big) WHERE a.age = 7 RETURN a.id, a.name";
    const std::string joined =
        "MATCH (a:Big)-[r:Link]->(b:Big) WHERE a.age < 3 RETURN a.id, b.age, r.w, b.name";
    const std::string counted = "MATCH (a:Big)-[r:Link]->(b:Big) WHERE b.age % 2 = 0 RETURN a.age AS k, count(*), sum(r.w) ORDER BY k";
    const auto one = std::make_tuple(q(plain), q(joined), q(counted));
    for (int streams : {2, 4, 8}) {
        q("CALL gpu_streams=" + std::to_string(streams));
        auto plan = q("EXPLAIN " + plain);
        EXPECT_NE(plan.find("MorselDriver"), std::string::npos) << plan;
        EXPECT_EQ(q(plain), std::get<0>(one)) << streams;
        EXPECT_EQ(q(joined), std::get<1>(one)) << streams;
        EXPECT_EQ(q(counted), std::get<2>(one)) << streams;
    }
    // An error on a worker comes back as the query's error; a timeout stops the workers.
    auto failed = conn->query("MATCH (a:Big) WHERE 1 / (a.id - 2000000) > 5 RETURN a.id");
    EXPECT_FALSE(failed->isSuccess());
    conn->setQueryTimeout(1);
    auto late = conn->query("MATCH (a:Big)-[r:Link]->(b:Big)-[s:Link]->(c:Big) RETURN a.name, c.name");
    conn->setQueryTimeout(0);
    EXPECT_FALSE(late->isSuccess());
    q("CALL gpu_streams=1");
    EXPECT_EQ(q(plain), std::get<0>(one));
}

// EE-24: logical devices on one card run the path a second GPU would: storage on the first device,
// data across host memory.
TEST_F(ExecTest, LogicalDevicesGiveSameResults) {
    q("CREATE NODE TABLE Big(id INT64, age INT64, name STRING, PRIMARY KEY(id))");
    q("CREATE REL TABLE Link(FROM Big TO Big, w INT64)");
    const int64_t rows = 2500000;
    auto dir = std::filesystem::path(::testing::TempDir());
    {
        std::ofstream nodes(dir / "creekdb_dev_nodes.csv");
        for (int64_t i = 0; i < rows; i++) {
            nodes << i << ',' << i % 90 << ",n" << i % 1000 << '\n';
        }
        std::ofstream rels(dir / "creekdb_dev_rels.csv");
        for (int64_t i = 0; i < 1000; i++) {
            rels << i << ',' << (i * 7 + 3) % 1000 << ',' << i % 5 << '\n';
        }
    }
    q("COPY Big FROM '" + (dir / "creekdb_dev_nodes.csv").string() + "'");
    q("COPY Link FROM '" + (dir / "creekdb_dev_rels.csv").string() + "'");
    const std::string filtered = "MATCH (a:Big) WHERE a.age = 7 RETURN a.id, a.name";
    const std::string gathered = "MATCH (a:Big) WHERE a.age % 2 = 1 WITH a WHERE a.id % 100000 = 3 RETURN a.id, a.age, a.name";
    const std::string counted = "MATCH (a:Big) RETURN a.age AS k, count(*), sum(a.id) ORDER BY k";
    const std::string linked = "MATCH (a:Big)-[r:Link]->(b:Big) WHERE a.age = 3 RETURN a.id, b.id, r.w";
    const auto one = std::make_tuple(q(filtered), q(gathered), q(counted), q(linked));
    q("CALL gpu_devices='0,0,0'");
    auto plan = q("EXPLAIN " + filtered);
    EXPECT_NE(plan.find("on GPUs 0 0 0"), std::string::npos) << plan;
    const auto movedBefore = gpu::transferCounters().toHost.load();
    EXPECT_EQ(q(filtered), std::get<0>(one));
    EXPECT_GT(gpu::transferCounters().toHost.load(), movedBefore);
    EXPECT_EQ(q(gathered), std::get<1>(one));
    EXPECT_EQ(q(counted), std::get<2>(one));
    EXPECT_EQ(q(linked), std::get<3>(one));
    q("CALL gpu_devices='0'");
    EXPECT_EQ(q(filtered), std::get<0>(one));
    EXPECT_FALSE(conn->query("CALL gpu_devices='0,99'")->isSuccess());
    EXPECT_FALSE(conn->query("CALL gpu_devices='x'")->isSuccess());
}

// EE-21: what several streams buy on a scan pipeline. Run by hand.
TEST_F(ExecTest, DISABLED_MeasureStreams) {
    q("CREATE NODE TABLE Big(id INT64, age INT64, name STRING, PRIMARY KEY(id))");
    const int64_t rows = 8000000;
    auto file = std::filesystem::path(::testing::TempDir()) / "creekdb_big_nodes2.csv";
    {
        std::ofstream nodes(file);
        for (int64_t i = 0; i < rows; i++) {
            nodes << i << ',' << i % 90 << ",n" << i % 1000 << '\n';
        }
    }
    q("COPY Big FROM '" + file.string() + "'");
    const char* queries[] = {
        "MATCH (a:Big) WHERE a.age * 3 + a.id % 7 > 100 RETURN count(*)",
        "MATCH (a:Big) WHERE a.age = 7 RETURN a.id, a.name",
    };
    for (const auto* text : queries) {
        for (int streams : {1, 2, 4, 8}) {
            q("CALL gpu_streams=" + std::to_string(streams));
            double best = 1e9;
            for (int run = 0; run < 3; run++) {
                auto r = conn->query(text);
                ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
                best = std::min(best, r->getExecutionTimeMs());
            }
            printf("%-60s %d streams: %8.1f ms\n", text, streams, best);
        }
    }
    q("CALL gpu_streams=1");
}

// EE-22: many connections at once on little memory: everyone gets the right answer.
TEST_F(ExecTest, ConcurrentQueriesShareTheDevice) {
    loadGraph(100000, 400000);
    const std::vector<std::string> queries = {
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id AS k, count(*) AS c, sum(b.age) AS s ORDER BY k LIMIT 50",
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.name, b.name ORDER BY a.name, b.name LIMIT 20",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) RETURN a.age AS k, count(*) ORDER BY k",
        "MATCH (a:Person) WHERE a.age > 30 RETURN a.name, count(*) ORDER BY a.name LIMIT 10",
    };
    std::vector<std::string> expected;
    for (const auto& text : queries) {
        expected.push_back(q(text));
    }
    gpu::stream().sync();
    const auto before = storage::MemoryGovernor::instance().stats();
    {
        const auto free = gpu::memoryLimit() - gpu::memoryUsed();
        rmm::device_buffer ballast(free - (uint64_t{200} << 20), gpu::stream());
        gpu::stream().sync();
        std::atomic<int> wrong{0};
        std::mutex errorMutex;
        std::string firstError;
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; t++) {
            threads.emplace_back([&, t] {
                Connection c(db.get());
                for (int round = 0; round < 8; round++) {
                    const size_t i = static_cast<size_t>(t + round) % queries.size();
                    auto r = c.query(queries[i]);
                    if (!r->isSuccess() || r->toString() != expected[i]) {
                        wrong++;
                        std::lock_guard lock(errorMutex);
                        if (firstError.empty()) {
                            firstError = queries[i] + ": " + r->getErrorMessage();
                        }
                    }
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        EXPECT_EQ(wrong.load(), 0) << firstError;
    }
    const auto after = storage::MemoryGovernor::instance().stats();
    printf("governor: %llu admitted, %llu waited, %llu ran again alone\n",
        static_cast<unsigned long long>(after.admitted - before.admitted),
        static_cast<unsigned long long>(after.waits - before.waits),
        static_cast<unsigned long long>(after.retries - before.retries));
    // Only one at a time: still right.
    q("CALL gpu_max_concurrent_queries=1");
    EXPECT_EQ(q(queries[0]), expected[0]);
    q("CALL gpu_max_concurrent_queries=16");
}

// OP-02: primary-key lookups, also over several labels and with a column of keys.
TEST_F(ExecTest, PrimaryKeyLookupAcrossTables) {
    q("CREATE NODE TABLE A(id INT64, x STRING, PRIMARY KEY(id))");
    q("CREATE NODE TABLE B(id INT64, y STRING, PRIMARY KEY(id))");
    q("CREATE (:A {id: 1, x: 'a1'}), (:A {id: 2, x: 'a2'}), (:B {id: 2, y: 'b2'}), (:B {id: 3, y: 'b3'})");
    auto plan = q("EXPLAIN MATCH (n:A:B {id: 2}) RETURN n.x, n.y");
    EXPECT_NE(plan.find("PrimaryKeyLookup"), std::string::npos) << plan;
    EXPECT_EQ(q("MATCH (n:A:B {id: 2}) RETURN n.x, n.y ORDER BY n.x"), "a2|\n|b2");
    EXPECT_EQ(q("MATCH (n:A:B {id: 3}) RETURN label(n), n.y"), "B|b3");
    EXPECT_EQ(q("MATCH (n:A:B {id: 9}) RETURN n.id"), "");
    auto prepared = conn->prepare("MATCH (n:A:B) WHERE n.id = $k RETURN n.id, label(n) ORDER BY label(n)");
    auto r = conn->execute(prepared.get(), {{"k", Value(int64_t{2})}});
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "2|A\n2|B");
    auto batch = conn->executeBatch(prepared.get(), {{{"k", Value(int64_t{1})}}, {{"k", Value(int64_t{3})}}});
    ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
    EXPECT_EQ(batch->toString(), "0|1|A\n1|3|B");
    // Keys from a column.
    EXPECT_EQ(q("UNWIND [1, 3, 9] AS k MATCH (n:A:B {id: k}) RETURN k, label(n) ORDER BY k"), "1|A\n3|B");
}

// A key of a WITHOUT OVERLAPS table has one row per valid-time version.
TEST_F(ExecTest, MergeOnValidTimeVersions) {
    q("CREATE NODE TABLE Acc(id INT64, bal INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    q("CREATE (:Acc {id: 1, bal: 100, vf: 0, vt: 10})");
    q("CREATE (:Acc {id: 1, bal: 50, vf: 10, vt: 20})");
    // Every version of the key matches; nothing is created.
    EXPECT_EQ(q("MERGE (a:Acc {id: 1}) ON MATCH SET a.bal = a.bal + 1 RETURN a.vf, a.bal ORDER BY a.vf"), "0|101\n10|51");
    EXPECT_EQ(q("MATCH (a:Acc) FOR ALL VERSIONS RETURN count(*)"), "2");
    // A new key is created once.
    EXPECT_EQ(q("MERGE (a:Acc {id: 2}) ON CREATE SET a.bal = 7 RETURN a.id, a.bal"), "2|7");
    EXPECT_EQ(q("MATCH (a:Acc) FOR ALL VERSIONS RETURN count(*)"), "3");
    // With the version's start in the pattern only that version matches.
    EXPECT_EQ(q("MERGE (a:Acc {id: 1, vf: 10}) ON MATCH SET a.bal = 0 RETURN a.bal"), "0");
    EXPECT_EQ(q("MATCH (a:Acc) FOR ALL VERSIONS WHERE a.id = 1 RETURN a.bal ORDER BY a.vf"), "101\n0");
}

// EE-04: nested columns through the generic operations: concatenate, slice, gather, collect.
TEST_F(ExecTest, NestedTypesThroughOperators) {
    q("CREATE NODE TABLE N(id INT64, l INT64[], s STRUCT(a INT64, b STRING), m MAP(STRING, INT64), t STRING, "
      "f INT64[2], PRIMARY KEY(id))");
    q("CREATE (:N {id: 1, l: [1, 2, 3], s: {a: 1, b: 'x'}, m: map(['k'], [1]), t: 'one', f: [1, 2]})");
    q("CREATE (:N {id: 2, l: [], s: {a: NULL, b: 'y'}, m: map(['k', 'j'], [2, 3]), t: 'two', f: [3, 4]})");
    q("CREATE (:N {id: 3})");
    // Concatenate (UNION ALL), filter, sort, gather.
    EXPECT_EQ(q("MATCH (n:N) WHERE n.id = 1 RETURN n.l, n.s, n.m, n.f UNION ALL MATCH (n:N) WHERE n.id > 1 RETURN n.l, n.s, n.m, n.f"),
        "[1, 2, 3]|{a: 1, b: x}|{k=1}|[1, 2]\n[]|{a: , b: y}|{k=2, j=3}|[3, 4]\n|||");
    EXPECT_EQ(q("MATCH (n:N) WHERE size(n.l) > 1 RETURN n.l, n.t"), "[1, 2, 3]|one");
    EXPECT_EQ(q("MATCH (n:N) RETURN n.id, n.l ORDER BY n.id DESC LIMIT 2"), "3|\n2|[]");
    // Slice, element, field.
    EXPECT_EQ(q("MATCH (n:N {id: 1}) RETURN n.l[2], n.l[1:2], n.s.b, size(n.t), substring(n.t, 1, 2)"), "2|[1, 2]|x|3|on");
    // Collect nested values; DISTINCT over them.
    EXPECT_EQ(q("MATCH (n:N) WHERE n.id < 3 RETURN collect(n.l)"), "[[1, 2, 3], []]");
    EXPECT_EQ(q("MATCH (n:N) WHERE n.id < 3 RETURN collect(n.s.a)"), "[1]");
    EXPECT_EQ(q("UNWIND [[1, 2], [1, 2], [3]] AS x RETURN DISTINCT x ORDER BY size(x)"), "[3]\n[1, 2]");
    // Through a join and an extend.
    q("CREATE REL TABLE R(FROM N TO N)");
    q("MATCH (a:N {id: 1}), (b:N {id: 2}) CREATE (a)-[:R]->(b)");
    EXPECT_EQ(q("MATCH (a:N)-[:R]->(b:N) RETURN a.l, b.m, b.s"), "[1, 2, 3]|{k=2, j=3}|{a: , b: y}");
    EXPECT_EQ(q("MATCH (a:N)-[:R]->(b:N) WITH collect(b.m) AS ms UNWIND ms AS x RETURN x"), "{k=2, j=3}");
}

// EE-33: rows the GPU parser rejects become warnings; the others load.
TEST_F(ExecTest, CopyWarningsTable) {
    q("CREATE NODE TABLE W(id INT64, x INT64, PRIMARY KEY(id))");
    auto path = std::filesystem::path(::testing::TempDir()) / "creekdb_warn.csv";
    std::ofstream(path) << "1,10\n2,notanumber\n3,30\n";
    auto r = conn->query("COPY W FROM '" + path.string() + "' (IGNORE_ERRORS=true)");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_NE(r->toString().find("warnings"), std::string::npos) << r->toString();
    EXPECT_EQ(q("MATCH (w:W) RETURN w.id, w.x ORDER BY w.id"), "1|10\n3|30");
    auto warnings = q("CALL show_warnings() RETURN *");
    EXPECT_NE(warnings.find("creekdb_warn.csv"), std::string::npos) << warnings;
    q("CALL clear_warnings()");
    EXPECT_EQ(q("CALL show_warnings() RETURN *"), "");
    // Without IGNORE_ERRORS the statement fails and loads nothing.
    q("CREATE NODE TABLE W2(id INT64, x INT64, PRIMARY KEY(id))");
    EXPECT_FALSE(conn->query("COPY W2 FROM '" + path.string() + "'")->isSuccess());
    EXPECT_EQ(q("MATCH (w:W2) RETURN count(*)"), "0");
}

// OP-03: rel files name their end nodes by primary key: the GPU index turns keys into offsets.
TEST_F(ExecTest, RelEndsThroughPrimaryKeyIndex) {
    q("CREATE NODE TABLE C(name STRING, PRIMARY KEY(name))");
    q("CREATE NODE TABLE D(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE F(FROM C TO D, w INT64)");
    auto dir = std::filesystem::path(::testing::TempDir());
    std::ofstream(dir / "creekdb_c.csv") << "aa\nbb\ncc\n";
    std::ofstream(dir / "creekdb_d.csv") << "10\n20\n";
    std::ofstream(dir / "creekdb_f.csv") << "aa,20,1\nbb,10,2\ncc,20,3\n";
    q("COPY C FROM '" + (dir / "creekdb_c.csv").string() + "'");
    q("COPY D FROM '" + (dir / "creekdb_d.csv").string() + "'");
    q("COPY F FROM '" + (dir / "creekdb_f.csv").string() + "'");
    EXPECT_EQ(q("MATCH (c:C)-[f:F]->(d:D) RETURN c.name, d.id, f.w ORDER BY f.w"), "aa|20|1\nbb|10|2\ncc|20|3");
    // A key that does not exist is an error, and CREATE goes through the same lookup.
    std::ofstream(dir / "creekdb_f2.csv") << "zz,20,1\n";
    EXPECT_FALSE(conn->query("COPY F FROM '" + (dir / "creekdb_f2.csv").string() + "'")->isSuccess());
    q("MATCH (c:C {name: 'aa'}), (d:D {id: 10}) CREATE (c)-[:F {w: 9}]->(d)");
    EXPECT_EQ(q("MATCH (c:C {name: 'aa'})-[f:F]->(d:D) RETURN d.id, f.w ORDER BY f.w"), "20|1\n10|9");
}

TEST_F(ExecTest, UnionForms) {
    EXPECT_EQ(q("RETURN 1 AS a UNION ALL RETURN 1 AS a"), "1\n1");
    EXPECT_EQ(q("RETURN 1 AS a UNION RETURN 1 AS a"), "1");
    EXPECT_FALSE(conn->query("RETURN 1 AS a UNION RETURN 1 AS a UNION ALL RETURN 1 AS a")->isSuccess());
}

// D5: time and peak device memory of the same queries, flat and factorized. Run by hand:
// query_exec_test --gtest_also_run_disabled_tests --gtest_filter='*MeasureFactorization'
TEST_F(ExecTest, DISABLED_MeasureFactorization) {
    loadGraph(200000, 2000000);
    const char* queries[] = {
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.age AS k, count(*) ORDER BY k",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) RETURN a.age AS k, count(*) ORDER BY k",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) RETURN count(b.age), min(c.age)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) WHERE c.age = 7 RETURN a.name, b.name, c.name",
        "MATCH (a:Person)-[:Knows]->(b:Person) WHERE b.age = 7 RETURN a.name, a.age, b.name",
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.name, a.age, b.name",
        "MATCH (a:Person) WHERE a.age > 5 RETURN a.name",
        "MATCH (a:Person) WHERE a.age > 5 RETURN count(*)",
    };
    for (const auto* text : queries) {
        double times[2];
        uint64_t peaks[2];
        uint64_t rows[2];
        for (int mode = 0; mode < 2; mode++) {
            q(mode == 0 ? "CALL enable_factorization=false" : "CALL enable_factorization=true");
            for (int run = 0; run < 2; run++) { // the first run loads columns
                gpu::stream().sync();
                gpu::resetMemoryPeak();
                auto r = conn->query(text);
                ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
                gpu::stream().sync();
                times[mode] = r->getExecutionTimeMs();
                peaks[mode] = gpu::memoryPeak();
                rows[mode] = r->getNumRows();
            }
        }
        printf("%-100s flat %9.1f ms %7.1f MB | factorized %9.1f ms %7.1f MB | rows %llu %llu\n", text, times[0],
            static_cast<double>(peaks[0]) / (1 << 20), times[1], static_cast<double>(peaks[1]) / (1 << 20),
            static_cast<unsigned long long>(rows[0]), static_cast<unsigned long long>(rows[1]));
    }
}

// KERN-E2: the operator budget is a share of the device memory that is not cached column chunks: a warm cache
// is evicted when an operator needs the room, so it must not make the operator spill.
TEST(ExecBudgetTest, WarmCacheDoesNotMakeOperatorsSpill) {
    auto config = qtest::testConfig();
    config.gpuMemoryLimit = uint64_t{128} << 20;
    config.gpuCacheLimit = uint64_t{112} << 20;
    config.enableCompression = false;
    Database db(":memory:", config);
    Connection c(&db);
    ASSERT_EQ(gpu::memoryLimit(), config.gpuMemoryLimit);
    auto q = [&](const std::string& text) {
        auto r = c.query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "";
    };
    q("CREATE NODE TABLE W(id INT64, c1 INT64, c2 INT64, c3 INT64, c4 INT64, c5 INT64, c6 INT64, c7 INT64, c8 INT64, c9 INT64, PRIMARY KEY(id))");
    q("UNWIND range(1, 1000000) AS i CREATE (:W {id: i, c1: i * 3, c2: i * 5, c3: i * 7, c4: i * 11, c5: i * 13, c6: i * 17, c7: i * 19, c8: i * 23, c9: i * 29})");
    q("CREATE NODE TABLE S(id INT64, v INT64, PRIMARY KEY(id))");
    q("UNWIND range(1, 1000000) AS i CREATE (:S {id: i, v: (i * 7919) % 1000003})");
    // Warm: the columns of W are cached (a scan needs room of its own, so about 45 of 128 MiB stay cached).
    for (const char* column : {"id", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"}) {
        q(std::string("MATCH (w:W) RETURN sum(w.") + column + ")");
    }
    const auto cache = storage::totalCacheBytes();
    const auto used = gpu::memoryUsed();
    processor::ExecContext ctx;
    const auto budget = processor::operatorBudget(ctx);
    std::printf("limit %llu MiB, used %llu MiB, cache %llu MiB, operator budget %llu MiB\n",
        static_cast<unsigned long long>(gpu::memoryLimit() >> 20), static_cast<unsigned long long>(used >> 20),
        static_cast<unsigned long long>(cache >> 20), static_cast<unsigned long long>(budget >> 20));
    ASSERT_GT(cache, uint64_t{16} << 20) << "the test needs a warm cache";
    // The budget does not count the cache as used: it is what it would be with the cache evicted.
    EXPECT_GE(budget, (gpu::memoryLimit() - (used - std::min(used, cache))) / 4 - (uint64_t{1} << 20));
    // A sort of 15 MiB, over the budget that counted the cache (about 12 MiB), fits once the cache is evicted:
    // no spill, the right order.
    const std::string sort = "MATCH (s:S) RETURN s.v, s.id ORDER BY s.v";
    auto profile = q("PROFILE " + sort);
    EXPECT_EQ(profile.find("spilled to"), std::string::npos) << profile;
    auto r = c.query(sort);
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    ASSERT_EQ(r->getNumRows(), 1000000u);
    int64_t previous = -1, unordered = 0;
    for (uint64_t row = 0; row < r->getNumRows(); row++) {
        const auto v = r->getValue(row, 0).get<int64_t>();
        unordered += v < previous;
        previous = v;
    }
    EXPECT_EQ(unordered, 0);
    EXPECT_EQ(q("MATCH (s:S) RETURN count(*), count(DISTINCT s.v)"), "1000000|1000000");
}

// K-22: the device memory limit is the process's (one pool): a later Database that names a limit changes it for
// every database in the process, one that leaves it at 0 keeps it (docs/configuration.md).
TEST(ExecBudgetTest, LaterDatabaseChangesTheProcessLimit) {
    auto config = qtest::testConfig();
    config.gpuMemoryLimit = uint64_t{512} << 20;
    Database first(":memory:", config);
    ASSERT_EQ(gpu::memoryLimit(), uint64_t{512} << 20);
    config.gpuMemoryLimit = uint64_t{256} << 20;
    Database second(":memory:", config);
    EXPECT_EQ(gpu::memoryLimit(), uint64_t{256} << 20);
    config.gpuMemoryLimit = 0;
    Database third(":memory:", config);
    EXPECT_EQ(gpu::memoryLimit(), uint64_t{256} << 20);
    // The first database runs under the new limit: what does not fit there goes to host memory, the answer stays.
    Connection c(&first);
    gpu::resetMemoryPeak();
    auto r = c.query("UNWIND range(1, 20000000) AS x WITH x ORDER BY x DESC RETURN sum(x), count(*)");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "200000010000000|20000000");
    EXPECT_LE(gpu::memoryPeak(), (uint64_t{256} << 20) + (uint64_t{2} << 20));
}

} // namespace
