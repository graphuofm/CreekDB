// PL-51 / PL-53: a batch of N parameter sets returns exactly the union of the N single
// executions (with q = the index of the parameter set), for every query shape the planner batches.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <thread>

#include "db_util.h"
#include "creekdb/workload_replay.h"
#include "main/query_result_impl.h"

using namespace creekdb;
using namespace creekdb::qtest;

namespace {

constexpr int64_t PEOPLE = 200;
constexpr int64_t CITIES = 10;

// Runs `query` once per parameter set and once as a batch; checks that the batch rows of q
// equal the single rows of set q (in order when `ordered`, else as multisets). Returns the names of the
// batch plan's operators, one per line.
std::string checkBatchOn(Database* db, const std::string& query, const std::vector<Parameters>& sets, bool ordered,
    bool someRows = true) {
    Connection conn(db);
    auto stmt = conn.prepare(query);
    EXPECT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    if (!stmt->isSuccess()) {
        return "";
    }
    std::map<int64_t, std::vector<std::string>> expected;
    size_t total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < sets.size(); i++) {
        auto r = conn.execute(stmt.get(), sets[i]);
        EXPECT_TRUE(r->isSuccess()) << query << "\n" << r->getErrorMessage();
        if (!r->isSuccess()) {
            return "";
        }
        expected[static_cast<int64_t>(i)] = resultRows(*r);
        total += r->getNumRows();
    }
    auto t1 = std::chrono::steady_clock::now();
    auto batch = conn.executeBatch(stmt.get(), sets);
    auto t2 = std::chrono::steady_clock::now();
    std::printf("  %zu single executions %.1f ms, one batch %.1f ms\n", sets.size(),
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        std::chrono::duration<double, std::milli>(t2 - t1).count());
    EXPECT_TRUE(batch->isSuccess()) << query << "\n" << batch->getErrorMessage();
    if (!batch->isSuccess()) {
        return "";
    }
    EXPECT_EQ(batch->getColumnNames().at(0), "q");
    EXPECT_EQ(batch->getNumRows(), total) << query;
    std::map<int64_t, std::vector<std::string>> actual;
    for (uint64_t i = 0; i < batch->getNumRows(); i++) {
        auto q = batch->getValue(i, 0).get<int64_t>();
        std::string s;
        for (uint64_t c = 1; c < batch->getNumColumns(); c++) {
            s += (c > 1 ? "|" : "") + batch->getValue(i, c).toString();
        }
        actual[q].push_back(s);
    }
    for (auto& [q, rows] : expected) {
        auto got = actual[q];
        if (!ordered) {
            std::sort(rows.begin(), rows.end());
            std::sort(got.begin(), got.end());
        }
        EXPECT_EQ(got, rows) << query << "\nparameter set " << q;
    }
    if (someRows) {
        EXPECT_GT(total, 0u) << "query returns nothing for every set: " << query;
    }
    std::string ops;
    for (const auto& op : batch->impl().profile) {
        ops += op.name + " " + op.details + "\n";
    }
    return ops;
}

class BatchTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        db = new Database(":memory:", testConfig());
        Connection conn(db);
        for (const char* ddl : {"CREATE NODE TABLE Person(id INT64, name STRING, age INT64, PRIMARY KEY(id))",
                 "CREATE NODE TABLE City(id INT64, name STRING, PRIMARY KEY(id))",
                 "CREATE REL TABLE Knows(FROM Person TO Person, since INT64)",
                 "CREATE REL TABLE LivesIn(FROM Person TO City)"}) {
            auto r = conn.query(ddl);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
        std::mt19937_64 rng(42);
        std::vector<std::vector<Value>> people, cities, knows, lives;
        for (int64_t i = 0; i < PEOPLE; i++) {
            auto age = static_cast<int64_t>(18 + rng() % 60);
            people.push_back({Value(i), Value("p" + std::to_string(i)),
                i % 17 == 0 ? Value::null(TypeID::INT64) : Value(age)});
        }
        for (int64_t i = 0; i < CITIES; i++) {
            cities.push_back({Value(i), Value("c" + std::to_string(i))});
        }
        for (int64_t e = 0; e < 4 * PEOPLE; e++) {
            // Skewed: low ids have more friends; some people have none.
            auto a = static_cast<int64_t>(rng() % (PEOPLE / 2)) * (e % 3 == 0 ? 1 : 2) % PEOPLE;
            auto b = static_cast<int64_t>(rng() % PEOPLE);
            knows.push_back({Value(a), Value(b), Value(static_cast<int64_t>(2000 + rng() % 25))});
        }
        for (int64_t i = 0; i < PEOPLE; i++) {
            if (i % 5 != 4) {
                lives.push_back({Value(i), Value(static_cast<int64_t>(rng() % CITIES))});
            }
        }
        const LogicalType I = TypeID::INT64, S = TypeID::STRING;
        loadRows(*db, "Person", {I, S, I}, people);
        loadRows(*db, "City", {I, S}, cities);
        loadRows(*db, "Knows", {I, I, I}, knows);
        loadRows(*db, "LivesIn", {I, I}, lives);
    }
    static void TearDownTestSuite() {
        delete db;
        db = nullptr;
    }

    void checkBatch(const std::string& query, const std::vector<Parameters>& sets, bool ordered) {
        checkBatchOn(db, query, sets, ordered);
    }

    std::vector<Parameters> idSets(size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<Parameters> sets;
        for (size_t i = 0; i < n; i++) {
            // Includes ids that do not exist.
            sets.push_back({{"id", Value(static_cast<int64_t>(rng() % (PEOPLE + 20)))}});
        }
        return sets;
    }

    static Database* db;
};

Database* BatchTest::db = nullptr;

} // namespace

TEST_F(BatchTest, PointLookupOneHop) {
    checkBatch("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = $id RETURN b.id, b.age, k.since",
        idSets(64, 1), false);
}

TEST_F(BatchTest, GlobalAggregateHasOneRowPerQuery) {
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id RETURN count(*) AS c, "
               "sum(b.age) AS s, min(b.id) AS m",
        idSets(64, 2), true);
}

TEST_F(BatchTest, GroupedAggregateAndOrder) {
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person)-[:LivesIn]->(c:City) WHERE a.id = $id "
               "RETURN c.name, count(*) AS n ORDER BY n DESC, c.name",
        idSets(48, 3), true);
}

TEST_F(BatchTest, RangeParametersTopK) {
    std::mt19937_64 rng(4);
    std::vector<Parameters> sets;
    for (int i = 0; i < 40; i++) {
        auto lo = static_cast<int64_t>(18 + rng() % 50);
        sets.push_back({{"lo", Value(lo)}, {"hi", Value(lo + static_cast<int64_t>(rng() % 10))}});
    }
    checkBatch("MATCH (a:Person) WHERE a.age >= $lo AND a.age < $hi RETURN a.id, a.age "
               "ORDER BY a.age DESC, a.id SKIP 1 LIMIT 3",
        sets, true);
}

TEST_F(BatchTest, OptionalMatch) {
    checkBatch("MATCH (a:Person) WHERE a.id = $id OPTIONAL MATCH (a)-[:LivesIn]->(c:City) "
               "RETURN a.name, c.name",
        idSets(64, 5), false);
}

TEST_F(BatchTest, ExistsAndCountSubqueries) {
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id AND "
               "EXISTS { MATCH (b)-[:LivesIn]->(:City) } RETURN b.id, COUNT { MATCH (b)-[:Knows]->(:Person) } AS f",
        idSets(48, 6), false);
}

TEST_F(BatchTest, DistinctWithAndParametersInReturn) {
    std::mt19937_64 rng(7);
    std::vector<Parameters> sets;
    for (int i = 0; i < 40; i++) {
        sets.push_back({{"id", Value(static_cast<int64_t>(rng() % PEOPLE))},
            {"tag", Value("t" + std::to_string(i % 7))}});
    }
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id WITH DISTINCT b "
               "RETURN b.age % 10 AS d, $tag AS tag",
        sets, false);
}

TEST_F(BatchTest, NoTableAtAll) {
    std::vector<Parameters> sets;
    for (int64_t i = 0; i < 20; i++) {
        sets.push_back({{"x", Value(i * 3)}});
    }
    checkBatch("RETURN $x + 1 AS y, $x * $x AS z", sets, true);
    checkBatch("UNWIND [1, 2, 3] AS v RETURN v + $x AS w ORDER BY w", sets, true);
}

TEST_F(BatchTest, LimitWithoutOrderIsPerQuery) {
    // Without ORDER BY the rows a LIMIT keeps are unspecified: check the counts per query.
    Connection conn(db);
    auto stmt = conn.prepare("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id RETURN b.id LIMIT 2");
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    auto sets = idSets(40, 8);
    auto batch = conn.executeBatch(stmt.get(), sets);
    ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
    std::map<int64_t, uint64_t> perQuery;
    for (uint64_t i = 0; i < batch->getNumRows(); i++) {
        perQuery[batch->getValue(i, 0).get<int64_t>()]++;
    }
    for (size_t q = 0; q < sets.size(); q++) {
        auto single = conn.execute(stmt.get(), sets[q]);
        ASSERT_TRUE(single->isSuccess());
        EXPECT_EQ(perQuery[static_cast<int64_t>(q)], single->getNumRows()) << "q = " << q;
    }
}

// A batch of which no parameter set has a row: cudf::split gives one part for an empty table, not one
// per set, so the sets after the first used to read past the parts (segfault or
// std::bad_array_new_length, whenever concurrent requests that find nothing met in a batch).
TEST_F(BatchTest, SchedulerBatchWithoutRows) {
    constexpr int THREADS = 8;
    const std::string query = "MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = $id RETURN b.id, k.since";
    std::vector<std::string> errors(THREADS);
    std::vector<uint64_t> rows(THREADS, 1);
    std::vector<std::thread> threads;
    const auto before = db->impl().batchScheduler().stats();
    for (int t = 0; t < THREADS; t++) {
        threads.emplace_back([&, t] {
            Connection conn(db);
            conn.query("CALL gpu_batch_window_ms = 500");
            auto stmt = conn.prepare(query);
            auto r = conn.execute(stmt.get(), {{"id", Value(int64_t{-1000 - t})}});
            if (!r->isSuccess()) {
                errors[t] = r->getErrorMessage();
                return;
            }
            rows[t] = r->getNumRows();
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    for (int t = 0; t < THREADS; t++) {
        EXPECT_EQ(errors[t], "");
        EXPECT_EQ(rows[t], 0u);
    }
    const auto after = db->impl().batchScheduler().stats();
    EXPECT_LT(after.batches - before.batches, static_cast<uint64_t>(THREADS)) << "no two requests shared a batch";
}

// PL-50: concurrent execute() calls of one statement within gpu_batch_window_ms are run as
// batches; every caller gets exactly its own rows.
TEST_F(BatchTest, SchedulerBatchesConcurrentExecutions) {
    const std::string query =
        "MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = $id RETURN b.id, k.since ORDER BY b.id, k.since";
    auto sets = idSets(48, 9);
    std::vector<std::vector<std::string>> expected(sets.size());
    {
        Connection conn(db);
        auto stmt = conn.prepare(query);
        for (size_t i = 0; i < sets.size(); i++) {
            auto r = conn.execute(stmt.get(), sets[i]);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
            expected[i] = resultRows(*r);
        }
    }
    auto before = db->impl().batchScheduler().stats();
    constexpr int THREADS = 8;
    std::vector<std::vector<std::string>> actual(sets.size());
    std::vector<std::string> errors(THREADS);
    std::vector<std::thread> threads;
    for (int t = 0; t < THREADS; t++) {
        threads.emplace_back([&, t] {
            Connection conn(db);
            auto r0 = conn.query("CALL gpu_batch_window_ms = 30");
            auto stmt = conn.prepare(query);
            for (size_t i = static_cast<size_t>(t); i < sets.size(); i += THREADS) {
                auto r = conn.execute(stmt.get(), sets[i]);
                if (!r->isSuccess()) {
                    errors[t] = r->getErrorMessage();
                    return;
                }
                actual[i] = resultRows(*r);
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    for (const auto& e : errors) {
        EXPECT_EQ(e, "");
    }
    for (size_t i = 0; i < sets.size(); i++) {
        EXPECT_EQ(actual[i], expected[i]) << "request " << i;
    }
    auto after = db->impl().batchScheduler().stats();
    EXPECT_EQ(after.requests - before.requests, sets.size());
    EXPECT_LT(after.batches - before.batches, sets.size()) << "no two requests shared a batch";
    std::printf("  %llu requests in %llu batches (largest %llu)\n",
        static_cast<unsigned long long>(after.requests - before.requests),
        static_cast<unsigned long long>(after.batches - before.batches),
        static_cast<unsigned long long>(after.largestBatch));
}

TEST_F(BatchTest, ParameterSkipLimitAndErrorIsolation) {
    std::mt19937_64 rng(11);
    std::vector<Parameters> sets;
    for (int i = 0; i < 30; i++) {
        sets.push_back({{"id", Value(static_cast<int64_t>(rng() % 40))}, {"s", Value(static_cast<int64_t>(i % 3))},
            {"l", Value(static_cast<int64_t>(1 + i % 4))}});
    }
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id RETURN b.id ORDER BY b.id SKIP $s LIMIT $l",
        sets, true);
    // One parameter set fails alone (integer division by zero); the others still return their rows.
    Connection conn(db);
    auto stmt = conn.prepare("MATCH (a:Person) WHERE a.id = $id RETURN a.id / $d AS x");
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    std::vector<Parameters> mixed{{{"id", Value(int64_t{10})}, {"d", Value(int64_t{2})}},
        {{"id", Value(int64_t{11})}, {"d", Value(int64_t{0})}},
        {{"id", Value(int64_t{12})}, {"d", Value(int64_t{3})}}};
    auto r = conn.executeBatch(stmt.get(), mixed);
    if (r->isSuccess()) {
        EXPECT_EQ(r->toString(), "0|5\n2|4");
        EXPECT_EQ(r->impl().batchErrors.size(), 1u);
        EXPECT_EQ(r->impl().batchSetsRerun, 3u);
        EXPECT_TRUE(r->impl().batchErrors.count(1));
    } else {
        // Division by zero may yield NULL instead of an error; then there is nothing to isolate.
        FAIL() << r->getErrorMessage();
    }
}

// AP-08: a set without a parameter of the statement fails alone, with the error a single execution
// gives; the other sets answer. (Batches used to bind NULL for the missing parameter.)
TEST_F(BatchTest, MissingParameterFailsItsSetOnly) {
    Connection conn(db);
    auto stmt = conn.prepare("MATCH (a:Person) WHERE a.id = $id RETURN a.id AS x");
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    std::vector<Parameters> sets{{{"id", Value(int64_t{10})}}, {{"ID", Value(int64_t{11})}}, {{"id", Value(int64_t{12})}}};
    auto r = conn.executeBatch(stmt.get(), sets);
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "0|10\n2|12");
    ASSERT_EQ(r->impl().batchErrors.size(), 1u);
    EXPECT_NE(r->impl().batchErrors.at(1).find("Parameter id not found"), std::string::npos)
        << r->impl().batchErrors.at(1);
    // Every set lacks it: the batch fails, each set with the error.
    std::vector<Parameters> none{{{"ID", Value(int64_t{1})}}, {{"ID", Value(int64_t{2})}}};
    auto all = conn.executeBatch(stmt.get(), none);
    EXPECT_FALSE(all->isSuccess());
    EXPECT_NE(all->getErrorMessage().find("Parameter id not found"), std::string::npos) << all->getErrorMessage();
    EXPECT_EQ(all->impl().batchErrors.size(), 2u);
}

// PL-51: batch invariance over the query shapes of the language: the rows of parameter set q are
// the rows of a single execution with set q.
TEST_F(BatchTest, InvarianceAcrossShapes) {
    auto ids = idSets(32, 21);
    std::vector<Parameters> ages;
    std::mt19937_64 rng(22);
    for (int i = 0; i < 24; i++) {
        ages.push_back({{"age", Value(static_cast<int64_t>(18 + rng() % 60))}, {"id", Value(static_cast<int64_t>(rng() % PEOPLE))}});
    }
    // Patterns: both directions, undirected, cycles, two parameters, property of the rel.
    checkBatch("MATCH (a:Person)<-[k:Knows]-(b:Person) WHERE a.id = $id RETURN b.id, k.since", ids, false);
    checkBatch("MATCH (a:Person)-[:Knows]-(b:Person) WHERE a.id = $id RETURN count(*)", ids, true);
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(a) WHERE a.id = $id RETURN b.id", ids, false);
    checkBatch("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = $id AND k.since > 2010 RETURN b.id", ids, false);
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person)-[:LivesIn]->(c:City) WHERE a.id = $id AND b.age > $age RETURN c.name", ages, false);
    // Scans with a parameter that is not a key.
    checkBatch("MATCH (a:Person) WHERE a.age = $age RETURN a.id", ages, false);
    checkBatch("MATCH (a:Person) WHERE a.age > $age RETURN count(*), min(a.id)", ages, true);
    // WITH chains, aggregation in the middle, ORDER BY / LIMIT in WITH.
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id WITH b, count(*) AS c MATCH (b)-[:LivesIn]->(d:City) "
               "RETURN d.name, sum(c)", ids, false);
    checkBatch("MATCH (a:Person) WHERE a.age > $age WITH a ORDER BY a.id LIMIT 3 MATCH (a)-[:Knows]->(b:Person) RETURN a.id, b.id", ages, false);
    checkBatch("MATCH (a:Person) WHERE a.id = $id WITH a.age + 1 AS x RETURN x * 2 AS y", ids, false);
    // DISTINCT, UNWIND, UNION, CASE, a list parameter's elements.
    checkBatch("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id RETURN DISTINCT b.age", ids, false);
    checkBatch("MATCH (a:Person) WHERE a.id = $id UNWIND [a.age, a.age + 1] AS x RETURN x", ids, false);
    checkBatch("MATCH (a:Person) WHERE a.id = $id RETURN a.name AS n UNION ALL MATCH (b:City) WHERE b.id = $id RETURN b.name AS n", ids, false);
    checkBatch("MATCH (a:Person) WHERE a.id = $id RETURN a.name AS n UNION MATCH (b:City) WHERE b.id = $id RETURN b.name AS n", ids, false);
    checkBatch("MATCH (a:Person) WHERE a.id = $id RETURN CASE WHEN a.age > 40 THEN 'old' ELSE 'young' END AS c", ids, false);
    // OPTIONAL MATCH with a predicate on a parameter, EXISTS with one, a uniform aggregate over nothing.
    checkBatch("MATCH (a:Person) WHERE a.id = $id OPTIONAL MATCH (a)-[:Knows]->(b:Person) WHERE b.age > $age RETURN a.id, b.id", ages, false);
    checkBatch("MATCH (a:Person) WHERE a.id = $id AND EXISTS { MATCH (a)-[:Knows]->(b:Person) WHERE b.age > $age } RETURN a.id", ages, false);
    checkBatch("MATCH (a:Person) WHERE a.age > $age OPTIONAL MATCH (a)-[:LivesIn]->(c:City) RETURN count(c.id), count(*)", ages, true);
    // Paths: variable length and shortest, from a parameter's node. Parameters inside recursive
    // predicates cannot be one mask: the batch runs set by set and still returns the same rows.
    checkBatch("MATCH (a:Person)-[:Knows*1..2]->(b:Person) WHERE a.id = $id RETURN b.id", ids, false);
    checkBatch("MATCH (a:Person)-[e:Knows* SHORTEST 1..3]->(b:Person) WHERE a.id = $id RETURN b.id, length(e)", ids, false);
    checkBatch("MATCH (a:Person)-[e:Knows*1..2 (r, n | WHERE n.age > $age)]->(b:Person) WHERE a.id = $id RETURN b.id", ages, false);
}

// PL-52: all sets of a batch read one snapshot, with writers running, also when a failing set makes
// the batch run set by set.
TEST_F(BatchTest, OneSnapshotPerBatch) {
    Database database(":memory:", testConfig());
    Connection setup(&database);
    ASSERT_TRUE(setup.query("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))")->isSuccess());
    ASSERT_TRUE(setup.query("UNWIND range(1, 100) AS i CREATE (:N {id: i})")->isSuccess());
    std::atomic<bool> stop{false};
    std::atomic<int64_t> next{1000};
    std::thread writer([&] {
        Connection conn(&database);
        while (!stop) {
            auto id = next++;
            auto r = conn.query("CREATE (:N {id: " + std::to_string(id) + "})");
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
    });
    Connection conn(&database);
    auto ok = conn.prepare("MATCH (n:N) WHERE n.id > $low RETURN count(*)");
    auto div = conn.prepare("MATCH (n:N) WHERE n.id > 0 RETURN count(*) + 1 / $d");
    ASSERT_TRUE(ok->isSuccess() && div->isSuccess()) << div->getErrorMessage();
    std::vector<Parameters> same(32, Parameters{{"low", Value(int64_t{-1})}});
    // One set fails: the others run alone, one after the other, while the writer commits.
    std::vector<Parameters> oneBad;
    for (int i = 0; i < 16; i++) {
        oneBad.push_back({{"d", Value(int64_t{i == 8 ? 0 : 1})}});
    }
    for (int round = 0; round < 5; round++) {
        auto r = conn.executeBatch(ok.get(), same);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        ASSERT_EQ(r->getNumRows(), same.size());
        for (uint64_t i = 1; i < r->getNumRows(); i++) {
            EXPECT_EQ(r->getValue(i, 1).get<int64_t>(), r->getValue(0, 1).get<int64_t>());
        }
        auto f = conn.executeBatch(div.get(), oneBad);
        ASSERT_TRUE(f->isSuccess()) << f->getErrorMessage();
        ASSERT_EQ(f->getNumRows(), oneBad.size() - 1);
        EXPECT_EQ(f->impl().batchErrors.size(), 1u);
        for (uint64_t i = 1; i < f->getNumRows(); i++) {
            EXPECT_EQ(f->getValue(i, 1).get<int64_t>(), f->getValue(0, 1).get<int64_t>()) << "round " << round;
        }
    }
    stop = true;
    writer.join();
    EXPECT_GT(next.load(), 1000);
}

// PL-50: every request executes exactly once, waits at most window + execution, a full queue goes
// without waiting for the window, statements queue apart, a failing set fails its request only.
TEST_F(BatchTest, SchedulerGuarantees) {
    const std::string query = "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $id RETURN count(*)";
    constexpr int THREADS = 16;
    const int64_t windowMs = 60;
    auto runThreads = [&](const std::string& text, int64_t window, int64_t maxBatch, std::vector<double>& waits,
                          std::vector<std::string>& answers, std::vector<Parameters> sets) {
        std::vector<std::thread> threads;
        waits.assign(sets.size(), 0);
        answers.assign(sets.size(), "");
        std::vector<std::unique_ptr<Connection>> connections;
        std::vector<std::unique_ptr<PreparedStatement>> statements;
        for (size_t t = 0; t < sets.size(); t++) {
            connections.push_back(std::make_unique<Connection>(db));
            ASSERT_TRUE(connections[t]->query("CALL gpu_batch_window_ms = " + std::to_string(window))->isSuccess());
            ASSERT_TRUE(connections[t]->query("CALL gpu_max_batch = " + std::to_string(maxBatch))->isSuccess());
            statements.push_back(connections[t]->prepare(text));
        }
        for (size_t t = 0; t < sets.size(); t++) {
            threads.emplace_back([&, t] {
                auto start = std::chrono::steady_clock::now();
                auto r = connections[t]->execute(statements[t].get(), sets[t]);
                waits[t] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                answers[t] = r->isSuccess() ? r->toString() : "error: " + r->getErrorMessage();
            });
        }
        for (auto& th : threads) {
            th.join();
        }
    };
    auto sets = idSets(THREADS, 31);
    std::vector<std::string> expected;
    {
        Connection conn(db);
        auto stmt = conn.prepare(query);
        for (const auto& s : sets) {
            expected.push_back(conn.execute(stmt.get(), s)->toString());
        }
    }
    std::vector<double> waits;
    std::vector<std::string> answers;
    auto before = db->impl().batchScheduler().stats();
    runThreads(query, windowMs, 65536, waits, answers, sets);
    auto after = db->impl().batchScheduler().stats();
    EXPECT_EQ(answers, expected);
    EXPECT_EQ(after.requests - before.requests, sets.size()); // exactly once
    EXPECT_LE(after.batches - before.batches, 4u);
    // A request's wait is the window, the batches before it and its own execution.
    for (auto w : waits) {
        EXPECT_LT(w, 2.0 * static_cast<double>(windowMs) + 1000) << "waited " << w << " ms";
    }
    // A full queue departs at once: with a long window and maxBatch = the number of requests, the
    // wait is nowhere near the window.
    runThreads(query, 30000, THREADS, waits, answers, sets);
    EXPECT_EQ(answers, expected);
    for (auto w : waits) {
        EXPECT_LT(w, 15000) << "waited " << w << " ms";
    }
    // A set that fails alone fails only its request.
    const std::string division = "MATCH (a:Person) WHERE a.id = 10 RETURN a.id / $d AS x";
    std::vector<Parameters> mixed;
    for (int i = 0; i < 8; i++) {
        mixed.push_back({{"d", Value(int64_t{i == 3 ? 0 : 2})}});
    }
    runThreads(division, 40, 65536, waits, answers, mixed);
    for (size_t i = 0; i < mixed.size(); i++) {
        if (i == 3) {
            EXPECT_NE(answers[i].find("error"), std::string::npos) << answers[i];
        } else {
            EXPECT_EQ(answers[i], "5");
        }
    }
    // Different statements do not share a batch; writes never join one.
    Connection conn(db);
    ASSERT_TRUE(conn.query("CALL gpu_batch_window_ms = 20")->isSuccess());
    auto r1 = conn.prepare("MATCH (a:Person) WHERE a.id = $id RETURN a.id");
    auto r2 = conn.prepare("MATCH (a:Person) WHERE a.id = $id RETURN a.name");
    EXPECT_EQ(conn.execute(r1.get(), {{"id", Value(int64_t{7})}})->toString(), "7");
    EXPECT_EQ(conn.execute(r2.get(), {{"id", Value(int64_t{7})}})->toString(), "p7");
}

// PL-54: a log replayed with and without batching: same rows, a latency distribution, batches.
TEST_F(BatchTest, WorkloadReplay) {
    auto path = std::filesystem::path(::testing::TempDir()) / "creekdb_workload.tsv";
    {
        std::ofstream log(path);
        log << "# arrival ms, statement, parameters\n";
        for (int i = 0; i < 60; i++) {
            log << i << "\tMATCH (a:Person)-[:Knows]->(b:Person)\\nWHERE a.id = $id RETURN b.id\tid=" << i % PEOPLE << "\n";
        }
        log << "61\tMATCH (a:Person) WHERE a.name = $n RETURN a.id\tn='p7'\n";
        log << "62\tRETURN $x + 1.5 AS y\tx=1\n";
        log << "63\tRETURN $f AS y\tf=null\n";
        log << "64\tRETURN nope\n";
    }
    auto entries = readWorkloadLog(path.string());
    ASSERT_EQ(entries.size(), 64u);
    EXPECT_EQ(entries[0].statement.find('\n'), std::string("MATCH (a:Person)-[:Knows]->(b:Person)").size());
    EXPECT_EQ(entries[60].parameters.at("n").str(), "p7");
    std::vector<uint64_t> expected;
    {
        Connection conn(db);
        for (const auto& e : entries) {
            auto stmt = conn.prepare(e.statement);
            expected.push_back(stmt->isSuccess() ? conn.execute(stmt.get(), e.parameters)->getNumRows() : 0);
        }
    }
    for (int64_t window : {int64_t{0}, int64_t{8}}) {
        ReplayOptions options;
        options.connections = 32;
        options.batchWindowMs = window;
        auto report = replayWorkload(*db, entries, options);
        std::printf("  window %lld: %s\n", static_cast<long long>(window), report.toString().c_str());
        ASSERT_EQ(report.requests.size(), entries.size());
        EXPECT_EQ(report.failed, 1u); // RETURN nope
        for (size_t i = 0; i < entries.size(); i++) {
            EXPECT_EQ(report.requests[i].rows, expected[i]) << i;
            EXPECT_GE(report.requests[i].latencyMs, 0);
        }
        EXPECT_FALSE(report.requests[63].success);
        EXPECT_FALSE(report.requests[63].error.empty());
        EXPECT_LE(report.p50Ms, report.p90Ms);
        EXPECT_LE(report.p90Ms, report.p99Ms);
        EXPECT_LE(report.p99Ms, report.maxMs);
        EXPECT_GT(report.throughput, 0);
        if (window > 0) {
            EXPECT_LT(report.batches, 60u) << "no two requests shared a batch";
            EXPECT_GT(report.batches, 0u);
        }
    }
    // A bad log says where.
    {
        std::ofstream log(path);
        log << "x\tRETURN 1\n";
    }
    EXPECT_THROW(readWorkloadLog(path.string()), RuntimeException);
    EXPECT_THROW(readWorkloadLog("/no/such/log"), RuntimeException);
}

// Point-to-point path queries of one batch share the search of a start node: the recursive extend gets
// each parameter set's end node and returns the rows for that node only. Before, every set got a row
// per reachable node (sets x reachable rows, then a filter), which made 1000 same-source queries slower
// as a batch than one by one.
TEST_F(BatchTest, PointToPointPathsShareTheSearch) {
    std::vector<Parameters> targets, pairs;
    for (int64_t i = 0; i < PEOPLE; i++) {
        targets.push_back({{"b", Value(i)}});
        pairs.push_back({{"a", Value(i % 5)}, {"b", Value((i * 7 + 3) % PEOPLE)}});
    }
    pairs.push_back({{"a", Value(int64_t{1})}, {"b", Value(int64_t{-5})}}); // no such node
    for (const std::string q : {
             "MATCH (x:Person)-[e:Knows* SHORTEST 1..30]->(y:Person) WHERE x.id = 0 AND y.id = $b RETURN length(e)",
             "MATCH (x:Person)-[e:Knows* ALL SHORTEST 1..30]->(y:Person) WHERE x.id = 0 AND y.id = $b RETURN length(e), count(*)",
             "MATCH (x:Person)-[e:Knows* WSHORTEST(since)]->(y:Person) WHERE x.id = 0 AND y.id = $b RETURN cost(e), length(e)",
             "MATCH (x:Person)-[e:Knows* ALL WSHORTEST(since)]->(y:Person) WHERE x.id = 0 AND y.id = $b RETURN cost(e), count(*)",
             "MATCH (x:Person)-[e:Knows*1..2]->(y:Person) WHERE x.id = 0 AND y.id = $b RETURN count(*)",
             "MATCH (y:Person)<-[e:Knows* SHORTEST 1..30]-(x:Person) WHERE x.id = 0 AND y.id = $b RETURN length(e), y.name",
             "MATCH p = (x:Person)-[e:Knows* ALL SHORTEST 1..30]->(y:Person) WHERE x.id = 0 AND y.id = $b RETURN length(p), size(nodes(p))"}) {
        checkBatch(q, targets, false);
    }
    for (const std::string q : {
             "MATCH (x:Person)-[e:Knows* SHORTEST 1..30]->(y:Person) WHERE x.id = $a AND y.id = $b RETURN length(e)",
             "MATCH (x:Person)-[e:Knows* WSHORTEST(since)]->(y:Person) WHERE x.id = $a AND y.id = $b RETURN cost(e)",
             "MATCH (x:Person)-[e:Knows* ALL WSHORTEST(since) 1..6]->(y:Person) WHERE x.id = $a AND y.id = $b RETURN cost(e), count(*)",
             "MATCH (x:Person)-[e:Knows*2..3]->(y:Person) WHERE x.id = $a AND y.id = $b RETURN count(*)"}) {
        checkBatch(q, pairs, false);
    }
    // The operator returns one row per answered set, in the batch and alone.
    Connection conn(db);
    for (const std::string q : {
             "MATCH (x:Person)-[e:Knows* SHORTEST 1..30]->(y:Person) WHERE x.id = 0 AND y.id = $b RETURN length(e)",
             "MATCH (x:Person)-[e:Knows* WSHORTEST(since)]->(y:Person) WHERE x.id = 0 AND y.id = $b RETURN cost(e)"}) {
        auto stmt = conn.prepare(q);
        ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
        auto extendRows = [&](QueryResult& r) {
            int64_t rows = -1;
            for (const auto& op : r.impl().profile) {
                if (op.name == "RecursiveExtend") {
                    rows = static_cast<int64_t>(op.rows);
                    EXPECT_NE(op.details.find(" to y._ID"), std::string::npos) << op.details;
                }
            }
            return rows;
        };
        auto batch = conn.executeBatch(stmt.get(), targets);
        ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
        EXPECT_EQ(extendRows(*batch), static_cast<int64_t>(batch->getNumRows())) << q;
        EXPECT_LE(batch->getNumRows(), targets.size());
        EXPECT_GT(batch->getNumRows(), targets.size() / 2); // most people are reachable from 0
        auto one = conn.execute(stmt.get(), targets[5]);
        ASSERT_TRUE(one->isSuccess()) << one->getErrorMessage();
        EXPECT_EQ(extendRows(*one), 1) << q;
    }
}

// KERN-O8 / E8: a batch stopped by its timeout is not re-run set by set (each set used to get the whole
// timeout again, up to N times it). Counted in the query history: the batch's statement only, no single
// executions after it.
TEST_F(BatchTest, TimedOutBatchIsNotRerunSetBySet) {
    Connection conn(db);
    const std::string query = "MATCH (a:Person), (b:Person) WHERE a.id % 7 <> $id % 7 AND b.age > a.age "
                              "RETURN count(*) AS o8";
    auto stmt = conn.prepare(query);
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    std::vector<Parameters> sets;
    for (int64_t i = 0; i < 16; i++) {
        sets.push_back({{"id", Value(i)}});
    }
    auto history = [&] {
        auto h = conn.query("CALL QUERY_HISTORY() RETURN query");
        EXPECT_TRUE(h->isSuccess()) << h->getErrorMessage();
        int64_t n = 0;
        for (uint64_t i = 0; h->isSuccess() && i < h->getNumRows(); i++) {
            n += h->getValue(i, 0).toString() == query;
        }
        return n;
    };
    ASSERT_TRUE(conn.query("CALL CLEAR_QUERY_HISTORY()")->isSuccess());
    ASSERT_TRUE(conn.query("CALL timeout = 1")->isSuccess());
    auto r = conn.executeBatch(stmt.get(), sets);
    ASSERT_TRUE(conn.query("CALL timeout = 0")->isSuccess());
    // Before KERN-O8 the batch timed out, then every set ran alone with a fresh 1 ms and the call succeeded.
    // (Should the batch itself finish within 1 ms, it succeeds without a fallback: still one statement.)
    if (!r->isSuccess()) {
        EXPECT_NE(r->getErrorMessage().find("timeout"), std::string::npos) << r->getErrorMessage();
    }
    EXPECT_EQ(r->impl().batchSetsRerun, 0u);
    EXPECT_EQ(history(), 1) << "the timed-out batch ran again set by set";
    // An error of one set still re-runs the sets one by one (ParameterSkipLimitAndErrorIsolation).
}


namespace {

// KERN-O7: a node table with a primary key, a secondary index and NULLs in the indexed property; rels.
// `segmentLog2` > 0: segments of 2^segmentLog2 rows (zone maps).
std::unique_ptr<Database> indexedDatabase(uint32_t segmentLog2 = 0) {
    auto config = testConfig();
    config.segmentSizeLog2 = segmentLog2;
    auto db = std::make_unique<Database>(":memory:", config);
    Connection c(db.get());
    for (const char* s : {"CREATE NODE TABLE P(id INT64, age INT64, v INT64, name STRING, PRIMARY KEY(id))",
             "CREATE REL TABLE K(FROM P TO P, w INT64)", "CREATE INDEX FOR (p:P) ON (p.age)",
             // 640 people; age = id % 10 except every 13th (NULL); v = id (ascending: one range per segment).
             "UNWIND range(0, 639) AS i CREATE (:P {id: i, age: CASE WHEN i % 13 = 0 THEN NULL ELSE i % 10 END, "
             "v: i, name: 'n' + CAST(i AS STRING)})",
             "MATCH (a:P), (b:P) WHERE b.id = (a.id * 7 + 3) % 640 OR b.id = (a.id * 11 + 1) % 640 "
             "CREATE (a)-[:K {w: a.id % 5}]->(b)"}) {
        auto r = c.query(s);
        EXPECT_TRUE(r->isSuccess()) << s << "\n" << r->getErrorMessage();
    }
    return db;
}

std::vector<Parameters> keySets(std::initializer_list<std::optional<int64_t>> keys) {
    std::vector<Parameters> sets;
    int64_t n = 1;
    for (const auto& k : keys) {
        sets.push_back({{"k", k ? Value(*k) : Value::null(TypeID::INT64)}, {"n", Value(n)}});
        n = n % 3 + 1;
    }
    return sets;
}

} // namespace

// KERN-O7: `n.p = $k` on an indexed property probes the index once for every parameter set (IndexLookup over
// the parameter table) instead of scanning the table and joining; each set's rows equal its solo run, with
// keys repeated across sets, a NULL key (matches nothing) and a key no row has.
TEST(BatchIndexTest, SecondaryIndexLookupPerSet) {
    auto db = indexedDatabase();
    const auto sets = keySets({3, 7, 3, std::nullopt, 42, 0, 7});
    auto ops = checkBatchOn(db.get(), "MATCH (a:P) WHERE a.age = $k RETURN a.id, a.name", sets, false);
    EXPECT_NE(ops.find("IndexLookup"), std::string::npos) << ops;
    EXPECT_EQ(ops.find("ScanTable"), std::string::npos) << ops;
    // The cached batched plan, for other keys (and a batch size of the same size class).
    checkBatchOn(db.get(), "MATCH (a:P) WHERE a.age = $k RETURN a.id, a.name", keySets({1, 1, 9, std::nullopt, 2, -5, 4}),
        false);
    // Per-set ORDER BY ... LIMIT $n above the lookup, through a rel.
    ops = checkBatchOn(db.get(),
        "MATCH (a:P)-[k:K]->(b:P) WHERE a.age = $k RETURN b.id, a.id, k.w ORDER BY b.id DESC, a.id LIMIT $n", sets, true);
    EXPECT_NE(ops.find("IndexLookup"), std::string::npos) << ops;
    EXPECT_NE(ops.find("TopK #q"), std::string::npos) << ops; // per parameter set
    // An equality on the index and another conjunct on the same node.
    ops = checkBatchOn(db.get(), "MATCH (a:P) WHERE a.age = $k AND a.v > 300 RETURN a.v ORDER BY a.v LIMIT 4", sets, true);
    EXPECT_NE(ops.find("IndexLookup"), std::string::npos) << ops;
}

TEST(BatchIndexTest, PrimaryKeyLookupPerSet) {
    auto db = indexedDatabase();
    const auto sets = keySets({5, 5, std::nullopt, 9999, 638, 0});
    auto ops = checkBatchOn(db.get(), "MATCH (a:P) WHERE a.id = $k RETURN a.age, a.name", sets, false);
    EXPECT_NE(ops.find("PrimaryKeyLookup"), std::string::npos) << ops;
    ops = checkBatchOn(db.get(), "MATCH (a:P)-[:K]->(b:P) WHERE a.id = $k RETURN b.id ORDER BY b.id LIMIT $n", sets, true);
    EXPECT_NE(ops.find("PrimaryKeyLookup"), std::string::npos) << ops;
}

// KERN-O7: zone maps prune with a batch's parameters: segments no parameter set's value can match are not
// read (min/max over the sets), and no row is lost.
TEST(BatchIndexTest, ZoneMapsWithBatchParameters) {
    auto db = indexedDatabase(6); // 10 segments of 64 rows, v ascending
    auto segmentsRead = [](const std::string& ops) {
        auto at = ops.find("segments ");
        return at == std::string::npos ? std::string("?") : ops.substr(at + 9, ops.find_first_of(" ]\n", at + 9) - at - 9);
    };
    std::vector<Parameters> ranges{{{"lo", Value(int64_t{3})}, {"hi", Value(int64_t{10})}},
        {{"lo", Value(int64_t{20})}, {"hi", Value(int64_t{70})}}, {{"lo", Value::null(TypeID::INT64)}, {"hi", Value(int64_t{5})}},
        {{"lo", Value(int64_t{60})}, {"hi", Value(int64_t{64})}}};
    auto ops = checkBatchOn(db.get(), "MATCH (t:P) WHERE t.v >= $lo AND t.v < $hi RETURN t.id, t.v", ranges, false);
    EXPECT_EQ(segmentsRead(ops), "2/10") << ops; // v < 70 at most: segments 0 and 1
    std::vector<Parameters> keys{{{"k", Value(int64_t{5})}}, {{"k", Value(int64_t{130})}}, {{"k", Value::null(TypeID::INT64)}},
        {{"k", Value(int64_t{100})}}};
    ops = checkBatchOn(db.get(), "MATCH (t:P) WHERE t.v = $k RETURN t.id", keys, false);
    EXPECT_EQ(segmentsRead(ops), "3/10") << ops; // 5 <= v <= 130: segments 0..2
    // Only NULLs: nothing to prune by, nothing matches.
    std::vector<Parameters> nulls{{{"k", Value::null(TypeID::INT64)}}, {{"k", Value::null(TypeID::INT64)}}};
    checkBatchOn(db.get(), "MATCH (t:P) WHERE t.v = $k RETURN t.id", nulls, false, false);
}

// KERN-O9: zone maps for `column op $p` of single runs. The scan reads the execution's value when it
// chooses segments, so a cached plan prunes for each execution's value and answers like the literal form.
TEST(BatchIndexTest, ZoneMapsWithSingleRunParameters) {
    auto db = indexedDatabase(6); // 10 segments of 64 rows, v ascending
    Connection conn(db.get());
    auto run = [&](const std::string& text, const Parameters& params, std::string& segments) {
        auto stmt = conn.prepare(text);
        EXPECT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
        auto r = conn.execute(stmt.get(), params);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        segments = "?";
        for (const auto& op : r->impl().profile) {
            if (auto at = op.details.find("segments "); op.name == "ScanTable" && at != std::string::npos) {
                segments = op.details.substr(at + 9, op.details.find_first_of(" ]\n", at + 9) - at - 9);
            }
        }
        auto rows = resultRows(*r);
        std::sort(rows.begin(), rows.end());
        return rows;
    };
    struct Case {
        std::string parameterized, literal;
        Parameters params;
        std::string segments;
    };
    const std::string eq = "MATCH (t:P) WHERE t.v = $k RETURN t.id, t.name";
    const std::string range = "MATCH (t:P) WHERE $lo <= t.v AND t.v < $hi RETURN t.id, t.v";
    const std::string orOf = "MATCH (t:P) WHERE t.v < $a OR t.v >= $b RETURN t.id";
    const std::vector<Case> cases = {
        {eq, "MATCH (t:P) WHERE t.v = 5 RETURN t.id, t.name", {{"k", Value(int64_t{5})}}, "1/10"},
        // The same plan again (cached), another value: other segments.
        {eq, "MATCH (t:P) WHERE t.v = 300 RETURN t.id, t.name", {{"k", Value(int64_t{300})}}, "1/10"},
        {eq, "MATCH (t:P) WHERE t.v = 9999 RETURN t.id, t.name", {{"k", Value(int64_t{9999})}}, "0/10"},
        {eq, "MATCH (t:P) WHERE t.v = NULL RETURN t.id, t.name", {{"k", Value::null(TypeID::INT64)}}, "10/10"},
        {range, "MATCH (t:P) WHERE 130 <= t.v AND t.v < 200 RETURN t.id, t.v",
            {{"lo", Value(int64_t{130})}, {"hi", Value(int64_t{200})}}, "2/10"},
        {range, "MATCH (t:P) WHERE 0 <= t.v AND t.v < 700 RETURN t.id, t.v",
            {{"lo", Value(int64_t{0})}, {"hi", Value(int64_t{700})}}, "10/10"},
        {orOf, "MATCH (t:P) WHERE t.v < 3 OR t.v >= 630 RETURN t.id", {{"a", Value(int64_t{3})}, {"b", Value(int64_t{630})}}, "2/10"},
    };
    for (const auto& c : cases) {
        std::string segments, literalSegments;
        auto got = run(c.parameterized, c.params, segments);
        auto want = run(c.literal, {}, literalSegments);
        EXPECT_EQ(got, want) << c.parameterized;
        EXPECT_EQ(segments, c.segments) << c.parameterized;
        if (!c.params.begin()->second.isNull()) {
            EXPECT_EQ(segments, literalSegments) << c.literal;
        }
    }
    // 5, 300, 9999: one plan, two reuses (the NULL value is another parameter type: its own entry).
    auto hits = conn.query("CALL SHOW_PLAN_CACHE() WHERE query = '" + eq + "' RETURN hits ORDER BY hits DESC LIMIT 1");
    ASSERT_TRUE(hits->isSuccess()) << hits->getErrorMessage();
    EXPECT_EQ(hits->toString(), "2") << "the equality plan was not reused";
}

// KERN-O7: a parameter in a recursive pattern's predicate cannot be batched. The batch fails while it is
// planned and runs set by set (the answer is each set's); later batches of the statement go set by set at
// once instead of failing to plan again.
TEST(BatchIndexTest, UnbatchableStatementGoesSetBySetAtOnce) {
    auto db = indexedDatabase();
    const std::string query = "MATCH (a:P)-[:K*1..2 (r, n | WHERE r.w >= $k)]->(b:P) WHERE a.id = $k RETURN b.id";
    std::vector<Parameters> sets;
    for (int64_t k : {1, 2, 3, 1}) {
        sets.push_back({{"k", Value(k)}});
    }
    Connection conn(db.get());
    ASSERT_TRUE(conn.query("CALL CLEAR_QUERY_HISTORY()")->isSuccess());
    checkBatchOn(db.get(), query, sets, false); // solo runs, then the batch
    auto batchRuns = [&] {
        auto h = conn.query("CALL QUERY_HISTORY() RETURN query, parameters");
        EXPECT_TRUE(h->isSuccess()) << h->getErrorMessage();
        int64_t n = 0;
        for (uint64_t i = 0; h->isSuccess() && i < h->getNumRows(); i++) {
            n += h->getValue(i, 0).toString() == query && h->getValue(i, 1).toString() == "4 parameter sets";
        }
        return n;
    };
    EXPECT_EQ(batchRuns(), 1);
    checkBatchOn(db.get(), query, sets, false);
    EXPECT_EQ(batchRuns(), 1) << "the second batch tried to plan again";
    // A catalog change (the batch's snapshot sees a new version): the next batch tries batching again.
    ASSERT_TRUE(conn.query("CREATE INDEX FOR (p:P) ON (p.v)")->isSuccess());
    checkBatchOn(db.get(), query, sets, false);
    EXPECT_EQ(batchRuns(), 2) << "the memo outlived a catalog change";
}
