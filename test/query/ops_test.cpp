// Operations rows of guide/11 §4: OPS-04 query history and slow-query log, OPS-05 plan cache,
// OPS-06 resource management, SC-03 schema inference on import.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <set>
#include <vector>
#include <thread>

#include <rmm/device_buffer.hpp>

#include "common/gpu.h"
#include "db_util.h"
#include "creekdb/exception.h"
#include "processor/admission.h"
#include "storage/memory_governor.h"
#include "creekdb/creekdb.h"

using namespace creekdb;
namespace fs = std::filesystem;

namespace {

fs::path scratch(const std::string& name) {
    // Per process: several test runs on one machine must not share the slow-query log files.
    auto dir = fs::path(::testing::TempDir()) / ("creekdb_ops_test_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    return dir / name;
}

std::string fileText(const fs::path& path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

size_t lines(const std::string& text) {
    return static_cast<size_t>(std::count(text.begin(), text.end(), '\n'));
}

} // namespace

class OpsTest : public ::testing::Test {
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
    std::string err(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_FALSE(r->isSuccess()) << text;
        return r->getErrorMessage();
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

// ---- OPS-04

// Every statement is in the history with its time, rows and error; slow ones are marked.
TEST_F(OpsTest, QueryHistoryAndSlowQueries) {
    q("CALL slow_query_threshold_ms = 1000000000");
    q("UNWIND range(1, 5) AS x RETURN x");
    err("RETURN 1 / 'a'");
    q("CALL slow_query_threshold_ms = 0"); // every statement is slow from here on
    q("UNWIND range(1, 3) AS x RETURN x");
    EXPECT_EQ(q("CALL QUERY_HISTORY() WHERE query STARTS WITH 'UNWIND' RETURN query, rows, success, slow ORDER BY query"),
        "UNWIND range(1, 3) AS x RETURN x|3|true|true\nUNWIND range(1, 5) AS x RETURN x|5|true|false");
    EXPECT_EQ(q("CALL QUERY_HISTORY() WHERE NOT success RETURN query, error IS NOT NULL"), "RETURN 1 / 'a'|true");
    EXPECT_EQ(q("CALL QUERY_HISTORY() WHERE ms < 0 OR start IS NULL RETURN count(*)"), "0");
    q("CALL CLEAR_QUERY_HISTORY()");
    EXPECT_EQ(q("CALL QUERY_HISTORY() RETURN query"), "CALL CLEAR_QUERY_HISTORY()");
}

// History past its size drops the oldest; the slow-query log writes a shape once, and at its limit moves
// to <file>.1, dropping what that held.
TEST_F(OpsTest, OldRecordsAreDroppedPastTheLimit) {
    q("CALL query_history_size = 3");
    for (const char* name : {"aa", "bb", "cc", "dd", "ee"}) {
        q(std::string("RETURN 1 AS ") + name);
    }
    EXPECT_EQ(q("CALL QUERY_HISTORY() RETURN query"), "RETURN 1 AS cc\nRETURN 1 AS dd\nRETURN 1 AS ee");

    const auto log = scratch("slow.jsonl");
    for (const auto& p : {log, fs::path(log.string() + ".1"), fs::path(log.string() + ".seen")}) {
        fs::remove(p);
    }
    setenv("CREEKDB_SLOW_QUERY_LOG_MAX_MB", "0.002", 1); // about 2 KB
    q("CALL slow_query_log = '" + log.string() + "'");
    q("CALL slow_query_threshold_ms = 0");
    q("RETURN 'first' AS x");
    q("RETURN 'second' AS x"); // the same shape: not written again
    const auto first = fileText(log);
    EXPECT_NE(first.find("\"query\":\"RETURN 'first' AS x\""), std::string::npos) << first;
    // The CALL that set the threshold ran under the old one. A shape is written once per power of two of
    // its time, so 'second' is written only when it fell in another bucket than 'first' (NEW-3: on a busy
    // GPU one took 3.4 ms and the other 0.3 ms).
    auto bucketOf = [](const std::string& line) {
        const auto at = line.find("\"ms\":");
        const double ms = at == std::string::npos ? 0 : std::stod(line.substr(at + 5));
        return ms < 1 ? 0 : 1 + static_cast<int>(std::log2(ms));
    };
    std::vector<std::string> records;
    std::istringstream in(first);
    for (std::string line; std::getline(in, line);) {
        if (!line.empty()) records.push_back(line);
    }
    ASSERT_GE(records.size(), 1u) << first;
    ASSERT_LE(records.size(), 2u) << first;
    if (records.size() == 2) {
        EXPECT_NE(records[1].find("second"), std::string::npos) << first;
        EXPECT_NE(bucketOf(records[0]), bucketOf(records[1])) << first;
    }
    // Distinct shapes until the file rotated twice: the first records are gone from both files.
    std::string names = "abcdefghijklmnopqrstuvwxyz";
    for (char a : names) {
        q(std::string("RETURN 1 AS col_") + a + a);
    }
    const auto current = fileText(log), older = fileText(log.string() + ".1");
    EXPECT_LE(current.size(), 2100u);
    EXPECT_LE(older.size(), 2100u);
    EXPECT_GT(lines(older), 0u);
    EXPECT_EQ((current + older).find("first"), std::string::npos);
    EXPECT_NE(current.find("col_zz"), std::string::npos) << current;
    q("CALL slow_query_threshold_ms = -1");
    unsetenv("CREEKDB_SLOW_QUERY_LOG_MAX_MB");
}

// ---- OPS-05

class PlanCacheTest : public OpsTest {
protected:
    void SetUp() override {
        OpsTest::SetUp();
        q("CREATE NODE TABLE Person(id INT64, name STRING, age INT64, PRIMARY KEY(id))");
        q("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)");
        q("UNWIND range(0, 199) AS i CREATE (:Person {id: i, name: 'p' + CAST(i AS STRING), age: i % 50})");
        q("MATCH (a:Person), (b:Person) WHERE b.id = (a.id * 7 + 3) % 200 OR b.id = (a.id + 1) % 200 "
          "CREATE (a)-[:Knows {since: a.id % 13}]->(b)");
    }
    // hits|plans|cached of the statement in SHOW_PLAN_CACHE.
    std::string cacheOf(const std::string& text) {
        auto p = conn->prepare("CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN hits, plans, cached ORDER BY hits DESC");
        auto result = conn->execute(p.get(), {{"q", Value(text)}});
        EXPECT_TRUE(result->isSuccess()) << result->getErrorMessage();
        return result->toString();
    }
    std::string reasonOf(const std::string& text) {
        auto p = conn->prepare("CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN reason");
        auto result = conn->execute(p.get(), {{"q", Value(text)}});
        return result->toString();
    }
};

// The second execution reuses the plan: prepared statements with new values, and plain queries.
TEST_F(PlanCacheTest, SecondExecutionDoesNotPlanAgain) {
    const std::string text = "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 30 RETURN b.age % 5 AS k, count(*) AS c ORDER BY k";
    const auto first = q(text);
    EXPECT_EQ(cacheOf(text), "0|1|true");
    EXPECT_EQ(q(text), first);
    EXPECT_EQ(q(text), first);
    EXPECT_EQ(cacheOf(text), "2|1|true");

    const std::string lookup = "MATCH (a:Person {id: $id})-[:Knows]->(b:Person) RETURN b.id ORDER BY b.id";
    auto prepared = conn->prepare(lookup);
    for (int64_t id : {5, 6, 199, 7}) {
        auto r = conn->execute(prepared.get(), {{"id", Value(id)}});
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        auto a = (id * 7 + 3) % 200, b = (id + 1) % 200;
        EXPECT_EQ(r->toString(), std::to_string(std::min(a, b)) + "\n" + std::to_string(std::max(a, b))) << id;
    }
    EXPECT_EQ(cacheOf(lookup), "3|1|true");
    // Another parameter type is another entry.
    auto r = conn->execute(prepared.get(), {{"id", Value::fixed(LogicalType(TypeID::INT32), int32_t{5})}});
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(cacheOf(lookup), "3|1|true\n0|1|true");
}

// New rows (statistics) and DDL give a new plan, and the answers follow the table.
TEST_F(PlanCacheTest, PlanIsRebuiltAfterTheTableChanges) {
    const std::string count = "MATCH (a:Person) WHERE a.age < 3 RETURN count(*)";
    EXPECT_EQ(q(count), "12");
    EXPECT_EQ(q(count), "12");
    EXPECT_EQ(cacheOf(count), "1|1|true");
    // A GPU write, from another connection (settings are part of the cache key). A small write takes the CPU
    // path (CW-01), whose merge keeps the plan on purpose (SPEC_DECISIONS CW6, CwriteTest.PlanCacheSurvivesDeltaMerges).
    {
        Connection gpu(db.get());
        ASSERT_TRUE(gpu.query("CALL cpu_write_threshold = 0")->isSuccess());
        ASSERT_TRUE(gpu.query("CREATE (:Person {id: 1000, name: 'new', age: 1})")->isSuccess());
    }
    EXPECT_EQ(q(count), "13");
    EXPECT_EQ(cacheOf(count), "1|2|true");

    const std::string star = "MATCH (a:Person) WHERE a.id = 1000 RETURN a.*";
    EXPECT_EQ(q(star), "1000|new|1");
    EXPECT_EQ(q(star), "1000|new|1");
    q("ALTER TABLE Person ADD score INT64 DEFAULT 7");
    EXPECT_EQ(q(star), "1000|new|1|7");
    EXPECT_EQ(cacheOf(star), "1|2|true");
    // A table dropped and created again under the same name.
    const std::string city = "MATCH (c:City) RETURN c.name ORDER BY c.name";
    q("CREATE NODE TABLE City(name STRING, PRIMARY KEY(name))");
    q("CREATE (:City {name: 'a'})");
    EXPECT_EQ(q(city), "a");
    q("DROP TABLE City");
    q("CREATE NODE TABLE City(code INT64, name STRING, PRIMARY KEY(code))");
    q("CREATE (:City {code: 1, name: 'b'})");
    EXPECT_EQ(q(city), "b");
    // Inside a transaction that changed the catalog nothing is cached or reused.
    q("BEGIN TRANSACTION");
    q("ALTER TABLE City ADD x INT64 DEFAULT 3");
    EXPECT_EQ(q("MATCH (c:City) RETURN c.x"), "3");
    q("ROLLBACK");
    EXPECT_NE(err("MATCH (c:City) RETURN c.x").find("x"), std::string::npos);
}

// KERN-O1: a GPU write to a table the plan does not read keeps the plan; one to a table it reads does not.
TEST_F(PlanCacheTest, WritesToOtherTablesKeepThePlan) {
    q("CREATE NODE TABLE City(name STRING, pop INT64, PRIMARY KEY(name))");
    q("CREATE (:City {name: 'a', pop: 1})");
    const std::string count = "MATCH (a:Person) WHERE a.age < 3 RETURN count(*)";
    EXPECT_EQ(q(count), "12");
    EXPECT_EQ(q(count), "12");
    EXPECT_EQ(cacheOf(count), "1|1|true");
    Connection gpu(db.get());
    ASSERT_TRUE(gpu.query("CALL cpu_write_threshold = 0")->isSuccess()); // the GPU write path
    ASSERT_TRUE(gpu.query("CREATE (:City {name: 'b', pop: 2})")->isSuccess());
    ASSERT_TRUE(gpu.query("MATCH (c:City) SET c.pop = c.pop + 1")->isSuccess());
    EXPECT_EQ(q(count), "12");
    EXPECT_EQ(cacheOf(count), "2|1|true"); // still the first plan
    ASSERT_TRUE(gpu.query("MATCH (a:Person {id: 0}) SET a.age = 40")->isSuccess());
    EXPECT_EQ(q(count), "11");
    EXPECT_EQ(cacheOf(count), "2|2|true"); // Person changed: planned again
}

// Cached plans give what fresh plans give, run after run: early stops (LIMIT), joins with semi-masks,
// intersections, outer joins, unions, DISTINCT, node values.
TEST_F(PlanCacheTest, CachedPlansGiveTheSameRows) {
    const char* queries[] = {
        "MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id, b.id LIMIT 3",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) WHERE a.id < 20 RETURN a.id, c.id ORDER BY a.id, c.id LIMIT 7",
        "MATCH (a:Person)-[:Knows]->(b:Person), (a)-[:Knows]->(c:Person), (b)-[:Knows]->(c) RETURN count(*)",
        "MATCH (a:Person) WHERE a.age = 3 OPTIONAL MATCH (a)-[:Knows]->(b:Person) WHERE b.age > 40 RETURN a.id, b.id ORDER BY a.id, b.id",
        "MATCH (a:Person) WHERE a.age = 1 RETURN a.id AS x UNION ALL MATCH (b:Person) WHERE b.age = 2 RETURN b.id AS x",
        "MATCH (a:Person)-[k:Knows]->(b:Person) RETURN DISTINCT k.since ORDER BY k.since DESC",
        "MATCH (a:Person) WHERE a.id IN [3, 4] RETURN a ORDER BY a.id",
        "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 45 WITH b, count(*) AS c WHERE c > 0 RETURN b.age, sum(c) ORDER BY b.age LIMIT 4",
        "MATCH (a:Person), (b:Person) WHERE a.id < 3 AND b.id < 2 RETURN a.id, b.id ORDER BY a.id, b.id",
        "MATCH (a:Person)-[:Knows*1..2]->(b:Person) WHERE a.id = 1 RETURN count(*)",
        "UNWIND [1, 2, 3] AS x RETURN x * 2",
        "MATCH (a:Person) RETURN a.id ORDER BY a.id SKIP 3 LIMIT 2",
    };
    std::vector<std::string> fresh;
    q("CALL plan_cache_size = 0");
    for (const char* text : queries) {
        fresh.push_back(q(text));
    }
    q("CALL plan_cache_size = 256");
    for (int run = 0; run < 3; run++) {
        for (size_t i = 0; i < std::size(queries); i++) {
            EXPECT_EQ(q(queries[i]), fresh[i]) << "run " << run << ": " << queries[i];
        }
    }
    // Reused unless something in the plan keeps it from running twice, and then the reason says what.
    EXPECT_EQ(cacheOf(queries[0]), "2|1|true");
    EXPECT_EQ(cacheOf(queries[2]), "2|1|true");
    EXPECT_EQ(cacheOf(queries[3]), "2|1|true"); // OPTIONAL MATCH: a shared table
    EXPECT_EQ(cacheOf(queries[10]), "2|1|true"); // UNWIND
    EXPECT_EQ(cacheOf(queries[9]), "2|1|true"); // RecursiveExtend (KERN-O4)
    // Table functions compute their rows when bound (the first run makes the statement's own entry).
    reasonOf("CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN reason");
    EXPECT_NE(reasonOf("CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN reason").find("is not kept"), std::string::npos);
    // Connections running the same statement at once: one has the plan, the others plan their own.
    std::vector<std::thread> threads;
    std::atomic<int> wrong{0};
    for (int t = 0; t < 4; t++) {
        threads.emplace_back([&] {
            Connection c(db.get());
            for (int run = 0; run < 10; run++) {
                for (size_t i : {size_t{1}, size_t{3}, size_t{7}}) {
                    auto r = c.query(queries[i]);
                    wrong += !r->isSuccess() || r->toString() != fresh[i];
                }
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    EXPECT_EQ(wrong.load(), 0);
}

// Review M7 (REVIEW_2026-11-10_storage) suspected that the reason a statement was not reusable stays
// with it across catalog versions. It does not: take() hands out a fresh lease when the version
// changed and give() stores the recomputed reason. A statement whose binding reads a parameter's
// value (a table function argument) is not kept; once the catalog changes it is planned again, and
// a plan with an index lookup is kept (KERN-O4) until the index is dropped.
TEST_F(PlanCacheTest, ReasonGoesWithTheCatalogVersion) {
    const std::string text = "MATCH (a:Person) WHERE a.age = 7 RETURN count(*)";
    q("CREATE INDEX FOR (p:Person) ON (p.age)");
    EXPECT_EQ(q(text), "4");
    EXPECT_EQ(q(text), "4");
    EXPECT_NE(q("EXPLAIN " + text).find("IndexLookup"), std::string::npos);
    EXPECT_EQ(reasonOf(text), "");
    EXPECT_EQ(cacheOf(text), "1|1|true");
    q("DROP INDEX Person_age_index");
    EXPECT_EQ(q(text), "4");
    EXPECT_EQ(q(text), "4");
    EXPECT_EQ(reasonOf(text), "");
    EXPECT_EQ(cacheOf(text), "2|2|true");
}

// ---- KERN-O3, KERN-O4: prepared and batched statements, and the operators added to the reuse list.

namespace {

std::string rowsOf(QueryResult& r) {
    EXPECT_TRUE(r.isSuccess()) << r.getErrorMessage();
    return r.isSuccess() ? r.toString() : "error: " + r.getErrorMessage();
}

} // namespace

class PlanReuseTest : public PlanCacheTest {
protected:
    // The statement on a connection that caches nothing: what a fresh plan answers.
    std::string fresh(const std::string& text, const Parameters& params) {
        Connection c(db.get());
        EXPECT_TRUE(c.query("CALL plan_cache_size = 0")->isSuccess());
        auto p = c.prepare(text);
        auto r = c.execute(p.get(), params);
        return rowsOf(*r);
    }
    // Runs the prepared statement with each parameter set, checking every answer against a fresh plan.
    void runAll(const std::string& text, const std::vector<Parameters>& sets) {
        auto p = conn->prepare(text);
        ASSERT_TRUE(p->isSuccess()) << p->getErrorMessage();
        for (size_t i = 0; i < sets.size(); i++) {
            auto r = conn->execute(p.get(), sets[i]);
            EXPECT_EQ(rowsOf(*r), fresh(text, sets[i])) << text << "\nset " << i;
        }
    }
    // hits|plans|cached once every set ran: planned once, reused after.
    std::string reused(size_t sets) { return std::to_string(sets - 1) + "|1|true"; }
};

// (d) LIMIT / SKIP parameters are read when the plan runs: one plan for every value, also a first value of 0
// (which used to plan an empty result) and SKIP alone.
TEST_F(PlanReuseTest, LimitAndSkipParametersReadAtRunTime) {
    const std::string topk = "MATCH (a:Person) RETURN a.id ORDER BY a.id SKIP $s LIMIT $k";
    auto p = conn->prepare(topk);
    const std::vector<std::pair<int64_t, int64_t>> windows = {{0, 0}, {0, 3}, {5, 2}, {198, 5}, {1, 1}};
    for (auto [skip, limit] : windows) {
        auto r = conn->execute(p.get(), {{"s", Value(skip)}, {"k", Value(limit)}});
        std::string expected;
        for (int64_t i = skip; i < std::min<int64_t>(200, skip + limit); i++) {
            expected += (expected.empty() ? "" : "\n") + std::to_string(i);
        }
        EXPECT_EQ(rowsOf(*r), expected) << skip << " " << limit;
    }
    EXPECT_EQ(cacheOf(topk), reused(windows.size()));
    // LIMIT without ORDER BY (pushed below the projection, PL-22), starting at 0.
    const std::string first = "MATCH (a:Person) WHERE a.age < 10 RETURN a.name LIMIT $k";
    auto f = conn->prepare(first);
    for (int64_t k : {0, 4, 1, 40, 100}) {
        auto r = conn->execute(f.get(), {{"k", Value(k)}});
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        EXPECT_EQ(r->getNumRows(), static_cast<uint64_t>(std::min<int64_t>(k, 40))) << k;
    }
    EXPECT_EQ(cacheOf(first), reused(5));
    // SKIP alone, first 0.
    const std::string skipOnly = "MATCH (a:Person) RETURN a.id ORDER BY a.id SKIP $s";
    auto s = conn->prepare(skipOnly);
    for (int64_t skip : {0, 197, 200}) {
        auto r = conn->execute(s.get(), {{"s", Value(skip)}});
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        EXPECT_EQ(r->getNumRows(), static_cast<uint64_t>(200 - skip)) << skip;
    }
    EXPECT_EQ(cacheOf(skipOnly), reused(3));
    // A bad value fails the execution, as it did at planning.
    auto bad = conn->execute(p.get(), {{"s", Value(int64_t{0})}, {"k", Value(int64_t{-1})}});
    EXPECT_FALSE(bad->isSuccess());
    EXPECT_NE(bad->getErrorMessage().find("non-negative"), std::string::npos) << bad->getErrorMessage();
    // Also next to a constant LIMIT 0, which plans nothing to read but still checks the parameter.
    const std::string none = "MATCH (a:Person) RETURN a.id SKIP $s LIMIT 0";
    auto z = conn->prepare(none);
    EXPECT_EQ(conn->execute(z.get(), {{"s", Value(int64_t{2})}})->getNumRows(), 0u);
    auto negative = conn->execute(z.get(), {{"s", Value(int64_t{-1})}});
    EXPECT_FALSE(negative->isSuccess());
    EXPECT_NE(negative->getErrorMessage().find("non-negative"), std::string::npos) << negative->getErrorMessage();
    // Counts of every integer type.
    const std::vector<std::pair<Value, uint64_t>> counts = {
        {Value::fixed(LogicalType(TypeID::INT8), int8_t{2}), 2}, {Value::fixed(LogicalType(TypeID::INT16), int16_t{3}), 3},
        {Value::fixed(LogicalType(TypeID::UINT8), uint8_t{4}), 4}, {Value::fixed(LogicalType(TypeID::UINT16), uint16_t{1}), 1},
        {Value::fixed(LogicalType(TypeID::UINT64), uint64_t{5}), 5},
        {Value::fixed(LogicalType(TypeID::UINT64), ~uint64_t{0}), 200}};
    for (int round = 0; round < 2; round++) { // planning, then the cached plan
        for (const auto& [k, n] : counts) {
            auto r = conn->execute(p.get(), {{"s", Value(int64_t{0})}, {"k", k}});
            ASSERT_TRUE(r->isSuccess()) << k.toString() << ": " << r->getErrorMessage();
            EXPECT_EQ(r->getNumRows(), n) << k.toString();
        }
    }
    auto tiny = conn->execute(p.get(), {{"s", Value::fixed(LogicalType(TypeID::INT8), int8_t{-3})}, {"k", Value(int64_t{1})}});
    EXPECT_FALSE(tiny->isSuccess());
}

// (a) and (c): a prepared index lookup plans once and answers each value, also after a write the plan
// survives (a small write: CPU path, CW6).
TEST_F(PlanReuseTest, IndexLookupRunsAgainWithOtherKeysAndData) {
    q("CREATE INDEX FOR (p:Person) ON (p.age)");
    const std::string text = "MATCH (a:Person) WHERE a.age = $age RETURN a.id ORDER BY a.id";
    const std::string range = "MATCH (a:Person) WHERE a.age >= $lo AND a.age < $hi RETURN count(*)";
    auto p = conn->prepare("EXPLAIN " + text);
    auto plan = conn->execute(p.get(), {{"age", Value(int64_t{3})}});
    ASSERT_NE(rowsOf(*plan).find("IndexLookup"), std::string::npos) << plan->toString();
    std::vector<Parameters> sets;
    for (int64_t age : {3, 7, 49, 50, 0}) {
        sets.push_back({{"age", Value(age)}});
    }
    runAll(text, sets);
    EXPECT_EQ(cacheOf(text), reused(sets.size()));
    runAll(range, {{{"lo", Value(int64_t{3})}, {"hi", Value(int64_t{4})}}, {{"lo", Value(int64_t{0})}, {"hi", Value(int64_t{5})}}});
    q("CREATE (:Person {id: 500, name: 'n', age: 7})");
    auto r = conn->prepare(text);
    EXPECT_EQ(rowsOf(*conn->execute(r.get(), {{"age", Value(int64_t{7})}})), "7\n57\n107\n157\n500");
    EXPECT_EQ(cacheOf(text), reused(sets.size() + 1));
}

// (c) var-length and shortest paths: the graph is built from the execution's data, the source from its
// parameters; a rel created after the plan was made is seen.
TEST_F(PlanReuseTest, RecursivePathsRunAgainWithOtherSourcesAndData) {
    const std::string varLength = "MATCH (a:Person {id: $id})-[:Knows*1..3]->(b:Person) RETURN count(*), count(DISTINCT b)";
    const std::string shortest =
        "MATCH (a:Person)-[e:Knows* SHORTEST 1..8]->(b:Person) WHERE a.id = $a AND b.id = $b RETURN length(e)";
    const std::string filtered =
        "MATCH (a:Person {id: $id})-[:Knows*1..3 (r, n | WHERE r.since < $since)]->(b:Person) RETURN count(*)";
    std::vector<Parameters> ids, pairs, masks;
    for (int64_t id : {0, 5, 199, 42}) {
        ids.push_back({{"id", Value(id)}});
        pairs.push_back({{"a", Value(id)}, {"b", Value((id * 3 + 11) % 200)}});
        masks.push_back({{"id", Value(id)}, {"since", Value(id % 13)}});
    }
    runAll(varLength, ids);
    runAll(shortest, pairs);
    runAll(filtered, masks);
    EXPECT_EQ(cacheOf(varLength), reused(ids.size()));
    EXPECT_EQ(cacheOf(shortest), reused(pairs.size()));
    EXPECT_EQ(cacheOf(filtered), reused(masks.size()));
    // A new rel: the cached plans see it.
    q("MATCH (a:Person {id: 0}), (b:Person {id: 150}) CREATE (a)-[:Knows {since: 0}]->(b)");
    runAll(varLength, {ids[0]});
    runAll(shortest, {{{"a", Value(int64_t{0})}, {"b", Value(int64_t{150})}}});
    auto p = conn->prepare(shortest);
    EXPECT_EQ(rowsOf(*conn->execute(p.get(), {{"a", Value(int64_t{0})}, {"b", Value(int64_t{150})}})), "1");
    EXPECT_EQ(cacheOf(varLength), reused(ids.size() + 1));
}

// A cached recursive plan holds no device memory between runs: the graph it built (a unified topology over
// several rel tables, masks) is dropped when the run ends, as it would be with the plan.
TEST_F(PlanReuseTest, CachedRecursivePlanHoldsNoDeviceMemory) {
    q("CREATE NODE TABLE Town(id INT64, PRIMARY KEY(id))");
    q("UNWIND range(0, 49) AS i CREATE (:Town {id: i})");
    q("CREATE REL TABLE LivesIn(FROM Person TO Town)");
    q("MATCH (a:Person), (t:Town) WHERE t.id = a.id % 50 CREATE (a)-[:LivesIn]->(t)");
    q("CALL CLEAR_PLAN_CACHE()");
    const std::string text = "MATCH (a:Person {id: $id})-[e*1..3 (r, n | WHERE n.id >= $lo)]->(b) RETURN count(*)";
    runAll(text, {{{"id", Value(int64_t{1})}, {"lo", Value(int64_t{0})}},
                     {{"id", Value(int64_t{7})}, {"lo", Value(int64_t{20})}},
                     {{"id", Value(int64_t{9})}, {"lo", Value(int64_t{3})}}});
    EXPECT_EQ(cacheOf(text), reused(3));
    gpu::stream().sync();
    const auto held = gpu::memoryUsed();
    q("CALL CLEAR_PLAN_CACHE()");
    gpu::stream().sync();
    const auto cleared = gpu::memoryUsed();
    EXPECT_EQ(held, cleared) << "bytes the cached plan kept: " << static_cast<int64_t>(held - cleared);
}

// (c) AT VALID TIME $t over an adjacency list (ValidTimeExtend): the time is read per execution.
TEST_F(PlanReuseTest, ValidTimeExtendRunsAgainWithOtherTimes) {
    q("CREATE REL TABLE Held(FROM Person TO Person, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    q("UNWIND range(0, 299) AS i MATCH (a:Person {id: i % 20}), (b:Person {id: (i * 7 + 3) % 20}) "
      "CREATE (a)-[:Held {w: i, vf: i % 50, vt: CASE WHEN i % 9 = 0 THEN NULL ELSE i % 50 + i % 11 + 1 END}]->(b)");
    const std::string text = "MATCH (a:Person {id: 4})-[k:Held]->(b:Person) AT VALID TIME $t RETURN b.id, k.w ORDER BY k.w";
    auto p = conn->prepare("EXPLAIN " + text);
    auto plan = conn->execute(p.get(), {{"t", Value(int64_t{12})}});
    ASSERT_NE(rowsOf(*plan).find("ValidTimeExtend"), std::string::npos) << plan->toString();
    std::vector<Parameters> sets;
    for (int64_t t : {12, 40, 3, 60}) {
        sets.push_back({{"t", Value(t)}});
        const auto filter = "MATCH (a:Person {id: 4})-[k:Held]->(b:Person) WHERE k.vf + 0 <= " + std::to_string(t) +
                            " AND (k.vt IS NULL OR " + std::to_string(t) + " < k.vt + 0) RETURN b.id, k.w ORDER BY k.w";
        auto r = conn->execute(conn->prepare(text).get(), sets.back());
        EXPECT_EQ(rowsOf(*r), q(filter)) << t;
    }
    // KERN-O6: 40 reuses the plan of 12; for t = 3 an estimate of the valid-time conditions leaves the class
    // of that plan (with hysteresis), so it plans again; 60 stays within the classes of 3's plan and reuses it.
    EXPECT_EQ(cacheOf(text), "2|2|true");
}

// (c) TEMPORAL paths (TemporalExtend): start time and source per execution.
TEST_F(PlanReuseTest, TemporalExtendRunsAgainWithOtherStartTimes) {
    q("CREATE REL TABLE Sent(FROM Person TO Person, ts INT64, EVENT TIME (ts))");
    q("UNWIND range(0, 399) AS i MATCH (a:Person {id: i % 40}), (b:Person {id: (i * 7 + 1) % 40}) "
      "CREATE (a)-[:Sent {ts: i % 37}]->(b)");
    const std::string text =
        "MATCH (a:Person {id: $id})-[e:Sent* TEMPORAL FROM $t 1..3]->(b) RETURN b.id ORDER BY b.id";
    auto p = conn->prepare("EXPLAIN " + text);
    auto plan = conn->execute(p.get(), {{"id", Value(int64_t{0})}, {"t", Value(int64_t{0})}});
    ASSERT_NE(rowsOf(*plan).find("TemporalExtend"), std::string::npos) << plan->toString();
    std::vector<Parameters> sets;
    for (auto [id, t] : std::vector<std::pair<int64_t, int64_t>>{{0, 0}, {0, 20}, {3, 5}, {17, 30}}) {
        sets.push_back({{"id", Value(id)}, {"t", Value(t)}});
    }
    runAll(text, sets);
    EXPECT_EQ(cacheOf(text), reused(sets.size()));
}

// (b) executeBatch of the same text reuses its plan; batches of other sizes in the same class too, each
// with its own parameter table and one row per set from a per-set aggregate (KERN-O3).
TEST_F(PlanReuseTest, BatchesReuseTheirPlan) {
    const std::string text = "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id RETURN count(*) AS c, min(b.id) AS m";
    auto p = conn->prepare(text);
    auto batchOf = [&](const std::vector<int64_t>& ids) {
        std::vector<Parameters> sets;
        std::string expected;
        for (size_t i = 0; i < ids.size(); i++) {
            sets.push_back({{"id", Value(ids[i])}});
            const auto single = fresh(text, sets.back());
            expected += (i ? "\n" : "") + std::to_string(i) + "|" + single;
        }
        auto r = conn->executeBatch(p.get(), sets);
        EXPECT_EQ(rowsOf(*r), expected);
    };
    batchOf({1, 2, 3, 4, 5});
    batchOf({9, 8, 7, 6, 300}); // 300 does not exist: count 0
    EXPECT_EQ(cacheOf(text), "1|1|true");
    batchOf({10, 11, 12, 13, 14, 15, 16, 17, 18}); // 9 sets: the same size class
    EXPECT_EQ(cacheOf(text), "2|1|true");
    batchOf({1, 2}); // another class: another entry
    EXPECT_EQ(cacheOf(text), "2|1|true\n0|1|true");
    // Per-set rows and LIMIT per set from a parameter column.
    const std::string rows = "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id RETURN b.id ORDER BY b.id LIMIT $k";
    auto r = conn->prepare(rows);
    for (int round = 0; round < 2; round++) {
        std::vector<Parameters> sets = {{{"id", Value(int64_t{4 + round})}, {"k", Value(int64_t{1})}},
            {{"id", Value(int64_t{20 + round})}, {"k", Value(int64_t{2})}}};
        std::string expected;
        for (size_t i = 0; i < sets.size(); i++) {
            std::stringstream single(fresh(rows, sets[i]));
            for (std::string line; std::getline(single, line);) {
                expected += (expected.empty() ? "" : "\n") + std::to_string(i) + "|" + line;
            }
        }
        EXPECT_EQ(rowsOf(*conn->executeBatch(r.get(), sets)), expected) << round;
    }
    EXPECT_EQ(cacheOf(rows), "1|1|true");
}

// ---- OPS-06

namespace {

// Holds a MemoryGovernor ticket on its own thread (the governor counts per thread) until release().
class HeldTicket {
public:
    HeldTicket(uint64_t reserve, bool alone) {
        thread_ = std::thread([this, reserve, alone] {
            gpu::bindThread();
            auto& g = storage::MemoryGovernor::instance();
            auto ticket = alone ? g.admitAlone(nullptr) : g.admit(nullptr, reserve);
            {
                std::unique_lock lock(mutex_);
                held_ = true;
                changed_.notify_all();
                changed_.wait(lock, [&] { return released_; });
            }
        });
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return held_; });
    }
    ~HeldTicket() { release(); }
    void release() {
        {
            std::lock_guard lock(mutex_);
            released_ = true;
        }
        changed_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool held_ = false, released_ = false;
};

void waitUntil(const std::function<bool()>& condition) {
    for (int i = 0; i < 5000 && !condition(); i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

} // namespace

// A statement that needs more device memory than its quota fails cleanly; one whose quota cannot be had
// now waits (and its timeout runs while it waits); one whose quota can never be had is refused at once.
TEST_F(OpsTest, QueryOverItsQuotaIsRejectedOrQueued) {
    const char* big = "UNWIND range(1, 4000000) AS x RETURN sum(x)"; // a list of 32 MB on the device
    q("CALL query_memory_quota = " + std::to_string(4 << 20));
    const auto before = gpu::memoryUsed();
    auto message = err(big);
    EXPECT_NE(message.find("query_memory_quota"), std::string::npos) << message;
    EXPECT_LE(gpu::memoryUsed(), before + (1 << 20)); // nothing left behind
    EXPECT_EQ(q("UNWIND range(1, 1000) AS x RETURN sum(x)"), "500500");
    q("CALL query_memory_quota = " + std::to_string(256 << 20));
    EXPECT_EQ(q(big), "8000002000000");

    // Quotas are reserved: with 700 MiB held elsewhere, 512 MiB does not fit the 1 GiB device limit.
    {
        HeldTicket other(700ull << 20, false);
        q("CALL query_memory_quota = " + std::to_string(512 << 20));
        conn->setQueryTimeout(200);
        message = err("RETURN 1");
        EXPECT_NE(message.find("waiting to start"), std::string::npos) << message;
        EXPECT_EQ(storage::MemoryGovernor::instance().stats().waiting, 0u);
        // It waits, then runs once the other statement ends.
        conn->setQueryTimeout(0);
        std::thread releaser([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            other.release();
        });
        EXPECT_EQ(q("RETURN 2"), "2");
        releaser.join();
    }
    message = err("CALL query_memory_quota = -5");
    message = err("CALL query_memory_quota = " + std::to_string(4ull << 30));
    EXPECT_NE(message.find("device memory limit"), std::string::npos) << message;
    q("CALL query_memory_quota = 0");
}

// Audit X-4: what a statement builds for everybody (a topology, a key index, row versions, the chunks its write
// stores) is the database's memory, not the statement's: a statement behaves the same under its quota whether
// it is the first to need the structure or finds it built, and nothing stays charged once it and its result are gone.
TEST_F(OpsTest, QuotaDoesNotChargeSharedStructures) {
    const auto path = scratch("quota_shared_db");
    fs::remove_all(path);
    const int nodes = 100000, edges = 700000; // a CSR and CSC of 24 MiB
    const auto people = scratch("quota_p.csv"), knows = scratch("quota_k.csv");
    {
        std::ofstream p(people), k(knows);
        for (int i = 0; i < nodes; i++) {
            p << i << "\n";
        }
        for (int e = 0; e < edges; e++) {
            k << e % nodes << "," << (static_cast<int64_t>(e) * 7919 + 13) % nodes << "\n";
        }
    }
    {
        Database build(path.string(), qtest::testConfig());
        Connection c(&build);
        for (const auto& text : {std::string("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))"), std::string("CREATE REL TABLE K(FROM P TO P)"),
                 "COPY P FROM '" + people.string() + "'", "COPY K FROM '" + knows.string() + "'"}) {
            auto r = c.query(text);
            ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        }
    }
    const std::string oneHop = "MATCH (a:P)-[:K]->(b:P) WHERE a.id < 100 RETURN count(*)";
    const auto run = [](Connection& c, const std::string& text) {
        auto r = c.query(text);
        return r->isSuccess() ? r->toString() : "ERROR " + r->getErrorMessage();
    };
    {
        // Cold: this statement is the one that builds the topology.
        Database cold(path.string(), qtest::testConfig());
        Connection c(&cold);
        ASSERT_TRUE(c.query("CALL query_memory_quota = 16777216")->isSuccess());
        EXPECT_EQ(run(c, oneHop), "700");
        EXPECT_EQ(run(c, oneHop), "700"); // warm
        EXPECT_EQ(run(c, "MATCH (p:P {id: 4242}) RETURN p.id"), "4242");
    }
    // The account itself: after each statement and its result are gone, none of it is still charged.
    Database again(path.string(), qtest::testConfig());
    Connection c(&again);
    ASSERT_TRUE(c.query("CREATE NODE TABLE S(id INT64, x INT64, s STRING, PRIMARY KEY(id))")->isSuccess());
    ASSERT_TRUE(c.query("CREATE REL TABLE L(FROM S TO S, w INT64)")->isSuccess());
    ASSERT_TRUE(c.query("CREATE NODE TABLE V(id INT64, e FLOAT[2], t STRING, PRIMARY KEY(id))")->isSuccess());
    for (const char* text : {"MATCH (a:P)-[:K]->(b:P) WHERE a.id < 100 RETURN count(*)", "MATCH (a:P)<-[:K]-(b:P) WHERE a.id < 100 RETURN count(*)",
             "MATCH (p:P {id: 4242}) RETURN p.id", "UNWIND range(1, 20000) AS i CREATE (:S {id: i, x: i, s: 'row'})",
             "MATCH (n:S {id: 77}) RETURN n.x", "MATCH (n:S) SET n.x = n.x + 1", "MATCH (n:S) WHERE n.id % 2 = 0 DELETE n",
             "MATCH (a:S), (b:S) WHERE b.id = a.id + 2 AND a.id < 2001 CREATE (a)-[:L {w: a.id}]->(b)",
             "MATCH (a:S)-[l:L]->(b:S) RETURN count(*)", "MATCH (a:S)-[l:L]->(b:S) WHERE a.id < 100 DELETE l", "CHECKPOINT",
             "MATCH (a:S)-[l:L]->(b:S) RETURN count(*)", "UNWIND range(1, 2000) AS i CREATE (:V {id: i, e: [CAST(i AS FLOAT), 1.0], t: 'word' + CAST(i % 7 AS STRING)})",
             "CALL CREATE_VECTOR_INDEX('V', 'vx', 'e', metric := 'l2')", "CALL QUERY_VECTOR_INDEX('V', 'vx', [3.0, 1.0], 2) RETURN node.id ORDER BY node.id",
             "CALL CREATE_FTS_INDEX('V', 'fx', ['t'])", "CALL QUERY_FTS_INDEX('V', 'fx', 'word3') RETURN count(*)"}) {
        auto account = std::make_shared<gpu::QueryMemoryAccount>(uint64_t{1} << 40);
        {
            gpu::QueryMemoryScope scope(account);
            auto r = c.query(text);
            ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        }
        EXPECT_EQ(account->used(), 0u) << "still charged to a statement that is over: " << text;
    }
}

// Audit C-2: a CUDA failure inside admission (it asks the pool how much is in use) used to end in "Resource
// deadlock avoided" and left the statement counted as waiting, so every statement of lower priority waited for
// good. And no wait to start outlasts a lost GPU context (EE-35): the statements it waits for may never end.
TEST_F(OpsTest, AdmissionSurvivesCudaFailuresAndALostContext) {
    auto& governor = storage::MemoryGovernor::instance();
    struct Restore {
        ~Restore() {
            gpu::injectCudaErrors(0);
            gpu::injectContextLoss(false);
            processor::QueryAdmission::instance().setMaxConcurrent(16);
        }
    } restore;
    {
        HeldTicket other(0, false); // a statement is running: admission looks at the pool
        gpu::injectCudaErrors(1000000);
        auto message = err("RETURN 1");
        gpu::injectCudaErrors(0);
        EXPECT_EQ(message.find("Resource deadlock"), std::string::npos) << message;
        EXPECT_NE(message.find("CUDA error"), std::string::npos) << message;
        EXPECT_EQ(governor.stats().waiting, 0u);
        q("CALL query_priority = 'LOW'");
        conn->setQueryTimeout(2000);
        EXPECT_EQ(q("RETURN 2"), "2"); // nothing of higher priority is waiting
        conn->setQueryTimeout(0);
    }
    const auto lostIn = [&](const std::function<void()>& wait) {
        std::thread loser([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            gpu::injectContextLoss(true);
        });
        const auto start = std::chrono::steady_clock::now();
        std::string message;
        try {
            wait();
            message = "returned";
        } catch (const std::exception& e) {
            message = e.what();
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        loser.join();
        EXPECT_NE(message.find("GPU context of this process was lost"), std::string::npos) << message;
        EXPECT_LT(ms, 1000);
        return message;
    };
    {
        // Waiting for memory: 700 MiB reserved elsewhere, 512 MiB wanted.
        HeldTicket other(700ull << 20, false);
        q("CALL query_memory_quota = " + std::to_string(512 << 20));
        std::string waiter;
        lostIn([&] {
            auto r = conn->query("RETURN 1");
            waiter = r->isSuccess() ? "the statement ran" : r->getErrorMessage();
            throw RuntimeException(waiter);
        });
        EXPECT_EQ(waiter, gpu::contextLostReason());
        EXPECT_EQ(governor.stats().waiting, 0u);
        // Every later statement names the lost context at once, a LOW priority one too.
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; i++) {
            EXPECT_EQ(err("RETURN 3"), gpu::contextLostReason());
        }
        const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
        EXPECT_LT(seconds.count(), 0.5);
        EXPECT_THROW(governor.admit(nullptr), RuntimeException);
        gpu::injectContextLoss(false);
        // Waiting to run alone.
        lostIn([&] { governor.admitAlone(nullptr); });
        gpu::injectContextLoss(false);
    }
    {
        // Waiting for a place among the running queries.
        auto& admission = processor::QueryAdmission::instance();
        admission.setMaxConcurrent(1);
        processor::ExecContext running, waiting;
        auto ticket = admission.enter(running);
        lostIn([&] { admission.enter(waiting); });
        EXPECT_EQ(admission.waiting(), 0);
        EXPECT_THROW(admission.enter(waiting), RuntimeException);
        gpu::injectContextLoss(false);
    }
    processor::QueryAdmission::instance().setMaxConcurrent(16);
    q("CALL query_memory_quota = 0");
    q("CALL query_priority = 'NORMAL'");
    EXPECT_EQ(q("RETURN 4"), "4");
    // A result that was complete before the loss: what was not read yet gives the reason, not the copy's CUDA error.
    auto result = conn->query("UNWIND range(1, 5) AS x RETURN x");
    ASSERT_TRUE(result->isSuccess());
    gpu::injectContextLoss(true);
    try {
        result->toString();
        ADD_FAILURE() << "a result on the device was read after the context was lost";
    } catch (const std::exception& e) {
        EXPECT_EQ(std::string(e.what()), "Runtime error: " + gpu::contextLostReason());
    }
    gpu::injectContextLoss(false);
    EXPECT_EQ(result->toString(), "1\n2\n3\n4\n5");
}

// Audit m-5: every thread the engine starts has a name (common/thread_name.h), so a thread seen spinning or stuck
// can be told apart in top -H, /proc/<pid>/task/*/comm or a debugger.
TEST_F(OpsTest, EngineThreadsAreNamed) {
    const auto path = scratch("thread_names_db");
    fs::remove_all(path);
    std::set<std::string> seen;
    std::mutex seenMutex;
    std::atomic<bool> stop{false};
    std::thread watcher([&] {
        while (!stop) {
            for (const auto& task : fs::directory_iterator("/proc/self/task")) {
                std::ifstream in(task.path() / "comm");
                std::string name;
                std::getline(in, name);
                std::lock_guard lock(seenMutex);
                seen.insert(name);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });
    // The watcher samples: a worker that lives for a millisecond can fall between two samples. The statements
    // are repeated until every expected name was seen, for at most 20 seconds.
    const std::vector<std::string> expected{"creek-async", "creek-merge", "creek-morsel-0", "creek-morsel-1"};
    const auto allSeen = [&] {
        std::lock_guard lock(seenMutex);
        return std::all_of(expected.begin(), expected.end(), [&](const std::string& n) { return seen.count(n) > 0; });
    };
    {
        auto config = qtest::testConfig();
        config.segmentSizeLog2 = 16; // several segments: morsels for the workers
        Database disk(path.string(), config);
        Connection c(&disk);
        const auto run = [&](const std::string& text) {
            auto r = c.query(text);
            ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        };
        run("CREATE NODE TABLE P(id INT64, x INT64, PRIMARY KEY(id))");
        run("UNWIND range(1, 400000) AS i CREATE (:P {id: i, x: i % 97})");
        run("CALL gpu_streams = 4");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        do {
            for (int i = 0; i < 20; i++) {
                run("MATCH (p:P) WHERE p.x = 7 RETURN p.id, p.x");
            }
            auto later = c.queryAsync("RETURN 1");
            ASSERT_TRUE(later.get()->isSuccess());
        } while (!allSeen() && std::chrono::steady_clock::now() < deadline);
    }
    stop = true;
    watcher.join();
    std::string all;
    for (const auto& name : seen) {
        all += name + " ";
    }
    for (const auto& name : expected) {
        EXPECT_TRUE(seen.count(name)) << name << " not among: " << all;
    }
    std::cout << "threads seen: " << all << "\n";
}

// Audit L-2: the device pool kept what it once took from the driver, so an idle process held up to its limit of a
// shared card. Once no statement has run for the idle delay the pool goes back to what is in use, and closing the
// database gives back the rest at once. The default limit leaves room for what sits outside the pool.
TEST_F(OpsTest, IdlePoolGoesBackToTheDriver) {
    struct Restore {
        ~Restore() { gpu::setIdleTrimDelay(1000); }
    } restore;
    const uint64_t block = uint64_t{64} << 20; // the pool takes and gives back whole blocks
    const char* big = "UNWIND range(1, 30000000) AS x RETURN sum(x)"; // a list of 240 MB on the device
    gpu::setIdleTrimDelay(0); // never
    EXPECT_EQ(q(big), "450000015000000");
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto kept = gpu::memoryReserved();
    EXPECT_GT(kept, gpu::memoryUsed() + (uint64_t{200} << 20)) << "the pool keeps what the statement used";
    gpu::setIdleTrimDelay(100);
    EXPECT_EQ(q("RETURN 1"), "1"); // a statement ends: idle from here
    waitUntil([&] { return gpu::memoryReserved() <= gpu::memoryUsed() + block; });
    EXPECT_LE(gpu::memoryReserved(), gpu::memoryUsed() + block);
    std::cout << "pool held " << (kept >> 20) << " MiB after the statement, " << (gpu::memoryReserved() >> 20) << " MiB once idle with "
              << (gpu::memoryUsed() >> 20) << " MiB in use\n";
    // Not while statements keep coming: the next one finds the memory in the pool.
    gpu::setIdleTrimDelay(400);
    EXPECT_EQ(q(big), "450000015000000");
    for (int i = 0; i < 12; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        EXPECT_EQ(q("RETURN 1"), "1");
    }
    EXPECT_GT(gpu::memoryReserved(), gpu::memoryUsed() + (uint64_t{200} << 20));
    // Closing gives it back at once.
    gpu::setIdleTrimDelay(0);
    conn.reset();
    db.reset();
    EXPECT_LE(gpu::memoryReserved(), gpu::memoryUsed() + block);

    // The default limit: 80% of what is free less the allowance for the context and modules; half the budget when
    // next to nothing is free.
    EXPECT_EQ(gpu::defaultMemoryLimit(uint64_t{20} << 30), (uint64_t{16} << 30) - gpu::CONTEXT_ALLOWANCE);
    EXPECT_EQ(gpu::defaultMemoryLimit(uint64_t{500} << 20), uint64_t{200} << 20);
}

// Audit m-1: an allocation that fails inside a thrust algorithm of libcudf comes back as a CUDA error ("CUDA error
// encountered at: .../reduce.cuh:55: 2 cudaErrorMemoryAllocation"), not as std::bad_alloc. The statement ran out of
// device memory all the same: it runs again alone (GM-12) instead of failing. The error is raised here by a user
// function, the first time it is called.
TEST_F(OpsTest, CudaAllocationErrorRunsTheStatementAgainAlone) {
    auto calls = std::make_shared<std::atomic<int>>(0);
    conn->createScalarFunction("flaky", {TypeID::INT64}, TypeID::INT64, [calls](const std::vector<Value>& args) -> Value {
        if (calls->fetch_add(1) <= 0) {
            throw std::runtime_error("CUDA error encountered at: cudf/detail/algorithms/reduce.cuh:55: 2 cudaErrorMemoryAllocation out of memory");
        }
        return args[0];
    });
    const auto before = storage::MemoryGovernor::instance().stats().retries;
    EXPECT_EQ(q("RETURN flaky(41) + 1"), "42");
    EXPECT_EQ(storage::MemoryGovernor::instance().stats().retries, before + 1);
    // Any other CUDA error fails the statement as before.
    *calls = 0;
    conn->createScalarFunction("broken", {TypeID::INT64}, TypeID::INT64, [](const std::vector<Value>&) -> Value {
        throw std::runtime_error("CUDA error encountered at: x.cu:1: 700 cudaErrorIllegalAddress");
    });
    EXPECT_NE(err("RETURN broken(1)").find("cudaErrorIllegalAddress"), std::string::npos);
    EXPECT_EQ(storage::MemoryGovernor::instance().stats().retries, before + 1);
    // GPU-B7: the retry of a statement that needs little does not wait for every other statement to end: it runs
    // beside one that keeps running, with twice its peak reserved.
    {
        HeldTicket other(0, false);
        *calls = 0;
        const auto alone = storage::MemoryGovernor::instance().stats().retriesAlone;
        conn->setQueryTimeout(3000);
        EXPECT_EQ(q("UNWIND range(1, 100000) AS x WITH x WHERE flaky(x) > 0 RETURN sum(x)"), "5000050000");
        conn->setQueryTimeout(0);
        EXPECT_EQ(storage::MemoryGovernor::instance().stats().retries, before + 2);
        EXPECT_EQ(storage::MemoryGovernor::instance().stats().retriesAlone, alone);
    }
    // One that needs more than half the device limit still waits to run alone, and new statements wait behind it.
    {
        HeldTicket other(0, false);
        auto& governor = storage::MemoryGovernor::instance();
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        auto check = [&] {
            if (std::chrono::steady_clock::now() > until) {
                throw TimeoutException("waited");
            }
        };
        EXPECT_THROW(governor.admitRetry(check, gpu::memoryLimit()), TimeoutException);
        // A small one gets in beside the running statement at once, keeping its quota reserved.
        const auto reservedBefore = governor.stats().reserved;
        auto ticket = governor.admitRetry(nullptr, gpu::memoryLimit() / 2, uint64_t{64} << 20);
        EXPECT_EQ(governor.stats().running, 2u);
        EXPECT_EQ(governor.stats().reserved, reservedBefore + (uint64_t{64} << 20));
        // Nested in a statement of the same thread, a retry does not wait for itself.
        auto nested = governor.admitAlone(nullptr);
        auto nestedRetry = governor.admitRetry(nullptr, gpu::memoryLimit());
        EXPECT_EQ(governor.stats().running, 2u);
    }
    // A retry beside the others that runs out of memory again runs once more, alone.
    {
        *calls = -1; // the first two calls fail
        const auto stats = storage::MemoryGovernor::instance().stats();
        EXPECT_EQ(q("UNWIND range(1, 100000) AS x WITH x WHERE flaky(x) > 0 RETURN sum(x)"), "5000050000");
        EXPECT_EQ(storage::MemoryGovernor::instance().stats().retries, stats.retries + 2);
        EXPECT_EQ(storage::MemoryGovernor::instance().stats().retriesAlone, stats.retriesAlone + 1);
    }
}

// GPU-B7 review: what an allocation costs with the statement's memory account (no quota) and without one, and the
// wall time of small statements. Run by hand: --gtest_also_run_disabled_tests --gtest_filter='*MeasureAllocationPath'.
TEST_F(OpsTest, DISABLED_MeasureAllocationPath) {
    using Clock = std::chrono::steady_clock;
    constexpr int N = 200000;
    auto pairs = [&] {
        std::vector<rmm::device_buffer> live;
        live.reserve(8);
        const auto start = Clock::now();
        for (int i = 0; i < N; i++) {
            live.emplace_back(256, gpu::stream());
            if (live.size() == 8) {
                live.clear();
            }
        }
        live.clear();
        gpu::stream().sync();
        return std::chrono::duration<double, std::nano>(Clock::now() - start).count() / N;
    };
    pairs(); // warm the pool
    const double bare = pairs();
    double counted = 0;
    {
        gpu::QueryMemoryScope scope(std::make_shared<gpu::QueryMemoryAccount>(UINT64_MAX));
        counted = pairs();
    }
    double quota = 0;
    {
        gpu::QueryMemoryScope scope(std::make_shared<gpu::QueryMemoryAccount>(uint64_t{1} << 30));
        quota = pairs();
    }
    q("CREATE NODE TABLE P(id INT64, v INT64, PRIMARY KEY(id))");
    q("UNWIND range(1, 1000) AS i CREATE (:P {id: i, v: i})");
    for (int i = 0; i < 200; i++) {
        q("MATCH (p:P) WHERE p.id = " + std::to_string(i + 1) + " RETURN p.v");
    }
    const auto start = Clock::now();
    constexpr int STATEMENTS = 2000;
    for (int i = 0; i < STATEMENTS; i++) {
        q("MATCH (p:P) WHERE p.id = " + std::to_string(i % 1000 + 1) + " RETURN p.v + 1");
    }
    const double perStatement = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / STATEMENTS;
    std::printf("allocation+free of 256 B: %.0f ns bare, %.0f ns with a no-quota account, %.0f ns with a quota; "
                "small statement: %.1f us\n", bare, counted, quota, perStatement);
}

// Audit m-2: a CHECKPOINT that runs out of device memory has left no trace, and like any statement it runs once
// more, alone and with the cache emptied. One failed allocation used to fail it.
TEST_F(OpsTest, CheckpointOutOfMemoryRunsAgainAlone) {
    const auto path = scratch("checkpoint_retry_db");
    fs::remove_all(path);
    struct Restore {
        ~Restore() { gpu::injectAllocationFailures(0, 0); }
    } restore;
    const auto before = storage::MemoryGovernor::instance().stats().retries;
    int64_t rows = 0;
    {
        Database disk(path.string(), qtest::testConfig());
        Connection c(&disk);
        ASSERT_TRUE(c.query("CREATE NODE TABLE S(id INT64, x INT64, s STRING, PRIMARY KEY(id))")->isSuccess());
        for (int64_t skip : {0, 1, 2, 3, 5, 8, 13, 21}) {
            auto w = c.query("UNWIND range(" + std::to_string(rows + 1) + ", " + std::to_string(rows + 5000) + ") AS i CREATE (:S {id: i, x: i % 7, s: 'row'})");
            ASSERT_TRUE(w->isSuccess()) << w->getErrorMessage();
            rows += 5000;
            gpu::injectAllocationFailures(1, skip);
            auto r = c.query("CHECKPOINT");
            gpu::injectAllocationFailures(0, 0);
            EXPECT_TRUE(r->isSuccess()) << "allocation " << skip << " of the checkpoint failed: " << r->getErrorMessage();
        }
    }
    EXPECT_GT(storage::MemoryGovernor::instance().stats().retries, before);
    Database again(path.string(), qtest::testConfig());
    Connection c(&again);
    auto r = c.query("MATCH (n:S) RETURN count(*), sum(n.x)");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    int64_t sum = 0;
    for (int64_t i = 1; i <= rows; i++) {
        sum += i % 7;
    }
    EXPECT_EQ(r->toString(), std::to_string(rows) + "|" + std::to_string(sum));
}

// A statement past its timeout stops and leaves nothing: its writes are rolled back, its memory freed, the
// connection works.
TEST_F(OpsTest, QueryPastItsTimeoutIsCancelledCleanly) {
    q("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE Log(id INT64, n INT64, PRIMARY KEY(id))");
    q("UNWIND range(1, 300) AS i CREATE (:P {id: i})");
    const auto before = gpu::memoryUsed();
    const char* write = "MATCH (a:P), (b:P), (c:P) WITH sum(a.id * b.id + c.id) AS n CREATE (:Log {id: 1, n: n})";
    // Waiting to start: a statement that runs alone holds the device.
    {
        HeldTicket alone(0, true);
        conn->setQueryTimeout(100);
        auto message = err(write);
        EXPECT_NE(message.find("timeout"), std::string::npos) << message;
    }
    // While running.
    conn->setQueryTimeout(1);
    auto r = conn->query(write);
    conn->setQueryTimeout(0);
    if (r->isSuccess()) {
        GTEST_SKIP() << "the statement finished within 1 ms";
    }
    EXPECT_NE(r->getErrorMessage().find("timeout"), std::string::npos) << r->getErrorMessage();
    EXPECT_EQ(q("MATCH (l:Log) RETURN count(*)"), "0");
    EXPECT_LE(gpu::memoryUsed(), before + (1 << 20));
    EXPECT_EQ(q("MATCH (a:P) RETURN count(*)"), "300");
}

// Statements waiting to start go by priority.
TEST_F(OpsTest, HigherPriorityStartsFirst) {
    EXPECT_NE(err("CALL query_priority = 'urgent'").find("LOW, NORMAL or HIGH"), std::string::npos);
    auto& governor = storage::MemoryGovernor::instance();
    std::vector<std::string> order;
    std::mutex orderMutex;
    {
        HeldTicket alone(0, true);
        auto waiter = [&](const std::string& name, int priority) {
            return std::thread([&, name, priority] {
                auto ticket = governor.admit(nullptr, 0, priority);
                std::lock_guard lock(orderMutex);
                order.push_back(name);
            });
        };
        auto low = waiter("low", 0);
        waitUntil([&] { return governor.stats().waiting == 1; });
        auto high = waiter("high", 2);
        waitUntil([&] { return governor.stats().waiting == 2; });
        alone.release();
        low.join();
        high.join();
    }
    EXPECT_EQ(order, (std::vector<std::string>{"high", "low"}));
    // Through a connection: the setting reaches admission.
    const auto highBefore = governor.stats().admittedByPriority[2];
    q("CALL query_priority = 'high'");
    EXPECT_EQ(q("RETURN 1"), "1");
    EXPECT_EQ(governor.stats().admittedByPriority[2], highBefore + 1);
    q("CALL query_priority = 'NORMAL'");
}

// ---- SC-03

namespace {
fs::path writeText(const std::string& name, const std::string& text) {
    auto path = scratch(name);
    std::ofstream(path) << text;
    return path;
}
} // namespace

// Types inferred from a sample of CSV, JSON and Parquet files, widened for a table; the CREATE statement
// runs and the file loads into the table.
TEST_F(OpsTest, InferredSchemaIsRight) {
    const auto people = writeText("people.csv",
        "id,name,score,active,born,seen,tags,odd name\n"
        "1,Alice,1.5,true,2001-02-03,2020-01-01 10:00:00,\"[1,2]\",x\n"
        "2,Bob,2.25,false,1999-12-31,2021-06-30 23:59:59,[3],y\n"
        "3,,,true,,,[],z\n");
    EXPECT_EQ(q("CALL INFER_SCHEMA('" + people.string() + "') RETURN column_name, column_type"),
        "id|INT64\nname|STRING\nscore|DECIMAL(18, 2)\nactive|BOOL\nborn|DATE\nseen|TIMESTAMP\ntags|INT64[]\nodd name|STRING");
    const auto create = q("CALL INFER_CREATE('" + people.string() + "', 'Person') RETURN statement");
    EXPECT_EQ(create, "CREATE NODE TABLE Person(id INT64, name STRING, score DECIMAL(18, 2), active BOOL, born DATE, "
                      "seen TIMESTAMP, tags INT64[], `odd name` STRING, PRIMARY KEY(id))");
    q(create);
    q("COPY Person FROM '" + people.string() + "' (header = true)");
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.score > 2 RETURN p.name, p.score, p.born, size(p.tags), p.`odd name`"),
        "Bob|2.25|1999-12-31|1|y");

    const auto knows = writeText("knows.csv", "from,to,since\n1,2,2010\n2,3,2011\n");
    const auto rel = q("CALL INFER_CREATE('" + knows.string() + "', 'Knows', from := 'Person', to := 'Person') RETURN statement");
    EXPECT_EQ(rel, "CREATE REL TABLE Knows(FROM Person TO Person, since INT64)");
    q(rel);
    q("COPY Knows FROM '" + knows.string() + "' (header = true)");
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.id, b.id, k.since ORDER BY a.id"), "1|2|2010\n2|3|2011");

    // JSON lines: the reader's narrow integers widen; the sample is parsed on the GPU.
    const auto json = writeText("items.jsonl",
        "{\"id\": 1, \"label\": \"a\", \"price\": 2.5, \"ok\": true, \"tags\": [1, 2], \"info\": {\"w\": 3}}\n"
        "{\"id\": 300, \"label\": \"b\", \"price\": 1, \"ok\": false, \"tags\": [], \"info\": {\"w\": 4}}\n");
    EXPECT_EQ(q("CALL INFER_SCHEMA('" + json.string() + "') RETURN column_name, column_type, file_type"),
        "id|INT64|UINT16\nlabel|STRING|STRING\nprice|DOUBLE|DOUBLE\nok|BOOL|BOOL\ntags|INT64[]|UINT8[]\n"
        "info|STRUCT(w INT64)|STRUCT(w UINT8)");
    const auto item = q("CALL INFER_CREATE('" + json.string() + "', 'Item', primary_key := 'label') RETURN statement");
    EXPECT_EQ(item, "CREATE NODE TABLE Item(id INT64, label STRING, price DOUBLE, ok BOOL, tags INT64[], "
                    "info STRUCT(w INT64), PRIMARY KEY(label))");
    q(item);
    q("COPY Item FROM '" + json.string() + "'");
    EXPECT_EQ(q("MATCH (i:Item) RETURN i.label, i.id, i.info.w ORDER BY i.label"), "a|1|3\nb|300|4");

    // Parquet: the footer's types.
    const auto parquet = scratch("typed.parquet");
    q("COPY (RETURN CAST(7 AS INT32) AS i, CAST(1.5 AS FLOAT) AS f, DATE('2020-02-02') AS d, 'text' AS s) TO '" +
      parquet.string() + "'");
    EXPECT_EQ(q("CALL INFER_SCHEMA('" + parquet.string() + "') RETURN column_name, column_type, file_type"),
        "i|INT64|INT32\nf|DOUBLE|FLOAT\nd|DATE|DATE\ns|STRING|STRING");

    // Creating the table directly: CREATE ... AS LOAD FROM keeps the reader's types, the first column is the key.
    q("CREATE NODE TABLE Typed AS LOAD FROM '" + parquet.string() + "' RETURN *");
    EXPECT_EQ(q("CALL TABLE_INFO('Typed') RETURN name, type, `primary key`"), "i|INT32|true\nf|FLOAT|false\nd|DATE|false\ns|STRING|false");
    EXPECT_NE(err("CALL INFER_CREATE('" + people.string() + "', 'X', primary_key := 'nope') RETURN *").find("nope"),
        std::string::npos);
}

#include "main/query_result_impl.h"
TEST_F(OpsTest, DISABLED_MeasureCompileSplit) {
    q("CREATE NODE TABLE Person(id INT64, name STRING, age INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)");
    q("UNWIND range(0, 999) AS i CREATE (:Person {id: i, name: 'p' + CAST(i AS STRING), age: i % 80})");
    q("MATCH (a:Person), (b:Person) WHERE b.id = (a.id * 7 + 3) % 1000 CREATE (a)-[:Knows {since: a.id}]->(b)");
    const char* queries[] = {
        "MATCH (a:Person) WHERE a.id = 5 RETURN a.name",
        "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 30 RETURN b.age, count(*) ORDER BY b.age LIMIT 5",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(d:Person) WHERE a.age < 10 RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person), (a)-[:Knows]->(c:Person), (b)-[:Knows]->(c) RETURN count(*)",
    };
    for (const char* text : queries) {
        double parse = 0, bind = 0, plan = 0, exec = 0;
        const int n = 30;
        for (int i = 0; i < n + 3; i++) {
            auto r = conn->query(text);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
            if (i >= 3) {
                parse += r->impl().parseMs; bind += r->impl().bindMs; plan += r->impl().planMs; exec += r->impl().executionMs;
            }
        }
        printf("parse %.3f bind %.3f plan %.3f exec %.3f ms: %s\n", parse / n, bind / n, plan / n, exec / n, text);
    }
}

// KERN-O6, T-a09b7570, T-449c0956: a range estimate reads the planning execution's parameter values; the
// cached plan is planned again only when another execution's values fall in another estimate class. Run
// first with a selective value (index), then with one matching most rows: planned again as a scan, with
// estimates (the projection's too) from the new value; a value of the same class reuses the plan, and so do
// values just across a class line (hysteresis). A plan that cannot be kept (a batch's range join) keeps its
// reason only for its class: a later batch of another class is cached again.
TEST_F(PlanReuseTest, ParameterEstimatesReplanOnClassChange) {
    q("CREATE INDEX FOR (p:Person) ON (p.age)");
    const std::string text = "MATCH (a:Person) WHERE a.age > $x RETURN a.id ORDER BY a.id";
    auto p = conn->prepare(text);
    struct Step {
        int64_t x;
        bool index;
        std::string cache; // hits|plans|cached after it
        int64_t planned;   // the value the plan was made for
    };
    const std::vector<Step> steps = {
        {47, true, "0|1|true", 47},  // 4%: index
        {45, true, "1|1|true", 47},  // 8%: same class, reused
        {2, false, "1|2|true", 2},   // 94%: planned again, a scan
        {5, false, "2|2|true", 2},   // 88%: reused
        {48, true, "2|3|true", 48},  // 2%: index again
        // Hysteresis: around the 10% line (43: 12%, 44: 10%, 47: 4%) the plan of class (1%, 10%] stays up to 20%.
        {43, true, "3|3|true", 48},
        {44, true, "4|3|true", 48},
        {47, true, "5|3|true", 48},
        {43, true, "6|3|true", 48},
    };
    for (const auto& step : steps) {
        auto r = conn->execute(p.get(), {{"x", Value(step.x)}});
        EXPECT_EQ(rowsOf(*r), fresh(text, {{"x", Value(step.x)}})) << step.x;
        bool index = false, scan = false;
        double projected = -1, below = -1;
        for (const auto& op : r->impl().profile) {
            index = index || op.name == "IndexLookup";
            scan = scan || op.name == "ScanTable";
            if (op.name == "Projection" && projected < 0) {
                projected = op.estimatedRows;
            }
            if (op.name == "IndexLookup" || op.name == "ScanTable") {
                below = op.estimatedRows;
            }
        }
        EXPECT_EQ(index, step.index) << step.x;
        EXPECT_EQ(scan, !step.index) << step.x;
        // Estimates come from the value the plan was made for: 200 rows over ages 0..49.
        EXPECT_NEAR(below, 200.0 * static_cast<double>(49 - step.planned) / 49, 1.0) << step.x;
        EXPECT_NEAR(projected, below, 1.0) << step.x;
        EXPECT_EQ(cacheOf(text), step.cache) << step.x;
    }
    auto replans = conn->prepare("CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN replans");
    EXPECT_EQ(rowsOf(*conn->execute(replans.get(), {{"q", Value(text)}})), "2");
    // Batches too: a batch of selective values, then one of values matching most rows.
    auto sets = [](std::initializer_list<int64_t> xs) {
        std::vector<Parameters> out;
        for (auto x : xs) {
            out.push_back({{"x", Value(x)}});
        }
        return out;
    };
    for (const auto& batch : {sets({47, 48, 46, 47}), sets({1, 2, 3, 0}), sets({2, 1, 0, 3}), sets({48, 47, 46, 48}),
             sets({47, 46, 48, 47})}) {
        auto r = conn->executeBatch(p.get(), batch);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        uint64_t expected = 0;
        for (const auto& set : batch) {
            expected += static_cast<uint64_t>(4 * (49 - set.at("x").get<int64_t>()));
        }
        EXPECT_EQ(r->getNumRows(), expected);
    }
    // The batch's entry (keyed apart): planned for the first batch (an index probe per set), planned again for
    // the second (a range join, not kept), the third plans too (same class: the reason stands), the fourth is
    // selective again: planned and kept, the fifth reuses it.
    auto batched = conn->prepare(
        "CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN hits, plans, replans, cached ORDER BY plans DESC, hits");
    EXPECT_EQ(rowsOf(*conn->execute(batched.get(), {{"q", Value(text)}})), "1|4|2|true\n6|3|2|true");
}
