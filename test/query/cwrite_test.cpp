// CW-01..CW-05 (guide/14): the CPU write path, end to end through Connection.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <filesystem>
#include <functional>
#include <random>
#include <thread>

#include <pthread.h>
#include <unistd.h>

#include "common/gpu.h"
#include "db_util.h"
#include "storage/column_util.h"
#include "storage/delta_store.h"
#include "storage/inplace_write.h"
#include "storage/storage_manager.h"

using namespace creekdb;
using namespace creekdb::qtest;
namespace fs = std::filesystem;

namespace {

class CwriteTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() / ("creekdb_cwrite_" + std::to_string(getpid()) + "_" +
                                               ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }
    static void run(Connection& c, const std::string& text) {
        auto r = c.query(text);
        ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    }
    static std::string error(Connection& c, const std::string& text) {
        auto r = c.query(text);
        return r->isSuccess() ? "" : r->getErrorMessage();
    }
    static std::string rows(Connection& c, const std::string& text) {
        auto r = c.query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        if (!r->isSuccess()) {
            return "<error>";
        }
        auto all = resultRows(*r);
        std::sort(all.begin(), all.end());
        std::string out;
        for (const auto& row : all) {
            out += (out.empty() ? "" : "\n") + row;
        }
        return out;
    }
    static void schema(Connection& c) {
        run(c, "CREATE NODE TABLE Person(id INT64, name STRING, age INT64, score DOUBLE, PRIMARY KEY(id))");
        run(c, "CREATE NODE TABLE City(name STRING, pop INT64, PRIMARY KEY(name))");
        run(c, "CREATE REL TABLE Knows(FROM Person TO Person, since INT64)");
    }
    // The same writes on two databases: one with the CPU path, one with every write on the GPU.
    static const std::vector<std::string>& writes() {
        static const std::vector<std::string> w = {
            "CREATE (:Person {id: 1, name: 'a', age: 30, score: 1.5})",
            "CREATE (:Person {id: 2, name: 'b', age: 40})",
            "CREATE (:Person {id: 3, name: 'c', age: 50, score: 2.5})",
            "CREATE (:City {name: 'x', pop: 10})",
            "MATCH (p:Person {id: 2}) SET p.age = p.age + 1, p.name = 'bb'",
            "MATCH (p:Person) WHERE p.id = 3 SET p.score = NULL",
            "MERGE (p:Person {id: 4}) ON CREATE SET p.name = 'new' ON MATCH SET p.name = 'old'",
            "MERGE (p:Person {id: 4}) ON CREATE SET p.name = 'new' ON MATCH SET p.name = 'old'",
            "MATCH (a:Person {id: 1}), (b:Person {id: 2}) CREATE (a)-[:Knows {since: 2020}]->(b)",
            "MATCH (a:Person {id: 1}) CREATE (c:Person {id: 5, name: 'd'}), (a)-[:Knows]->(c)",
            "MATCH (c:City {name: 'x'}) SET c.pop = c.pop * 2",
            "MATCH (c:City {name: 'x'}) WHERE c.pop > 100 SET c.pop = 0",
            "MATCH (c:City {name: 'y'}) SET c.pop = 7",
            "CREATE (:City {name: 'z', pop: 1})",
            "MATCH (c:City {name: 'z'}) DELETE c",
        };
        return w;
    }
    // Review 3, A-W1: writes whose RETURN fails. Nothing of them may stay, on either path.
    static const std::vector<std::string>& failingReturns() {
        static const std::vector<std::string> w = {
            "CREATE (a:Person {id: 60, age: 0}) RETURN 10 / a.age",
            "MATCH (p:Person {id: 1}) SET p.age = p.age - 30 RETURN 10 / p.age",
            "MATCH (p:Person {id: 1}) SET p.age = 5 RETURN 9223372036854775807 + p.age",
            "MERGE (p:Person {id: 61}) ON CREATE SET p.age = 0 RETURN 100 % p.age",
            "MERGE (p:Person {id: 1}) ON MATCH SET p.age = 0 RETURN 100 / p.age",
            "MATCH (p:Person {id: 1}) SET p.age = 300 RETURN CAST(p.age AS INT8)",
            "MATCH (a:Person {id: 1}) CREATE (c:Person {id: 62, age: 0}), (a)-[:Knows]->(c) RETURN 1 / c.age",
            "MATCH (c:City {name: 'x'}) SET c.pop = 0 RETURN c.name, 7 / c.pop",
        };
        return w;
    }
    static std::string dump(Connection& c) {
        return rows(c, "MATCH (p:Person) RETURN p.id, p.name, p.age, p.score") + "\n--\n" +
               rows(c, "MATCH (c:City) RETURN c.name, c.pop") + "\n--\n" +
               rows(c, "MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.id, b.id, k.since");
    }
    fs::path dir_;
};

// CW-01: the same writes through both paths give the same results and the same errors.
TEST_F(CwriteTest, BothPathsAgree) {
    std::string cpu, gpu, cpuErrors, gpuErrors;
    for (int path = 0; path < 2; path++) {
        Database db((dir_ / (path ? "cpu" : "gpu")).string(), testConfig());
        Connection c(&db);
        if (!path) {
            run(c, "CALL cpu_write_threshold = 0");
        }
        schema(c);
        for (const auto& w : writes()) {
            run(c, w);
        }
        EXPECT_EQ(error(c, "CREATE (:Person {id: 1, name: 'dup'})"),
            "Runtime error: Found duplicated primary key value 1, which violates the uniqueness constraint of the "
            "primary key column.");
        EXPECT_EQ(error(c, "CREATE (:Person {id: NULL})"),
            "Runtime error: Found NULL, which violates the non-null constraint of the primary key column.");
        EXPECT_EQ(error(c, "MATCH (p:Person {id: 1}) SET p.id = 9"),
            "Binder error: Cannot set property id in table Person because it is used as primary key.");
        EXPECT_EQ(error(c, "MATCH (p:Person {id: 1}) SET p.age = 9223372036854775807 + p.age"),
            "Overflow error: Value 9223372036854775807 + 30 is not within INT64 range.");
        EXPECT_EQ(rows(c, "MATCH (p:Person {id: 2}) SET p.age = p.age + 1 RETURN p.name, p.age"), "bb|42");
        // A-W1: a failing RETURN fails the statement before anything is committed, with the same text.
        const auto beforeFailing = dump(c);
        for (const auto& w : failingReturns()) {
            const auto e = error(c, w);
            EXPECT_NE(e, "") << w;
            (path ? cpuErrors : gpuErrors) += e + "\n";
        }
        EXPECT_EQ(dump(c), beforeFailing) << (path ? "CPU path" : "GPU path");
        (path ? cpu : gpu) = dump(c);
        if (path) {
            auto stats = db.impl().storage().delta()->stats();
            EXPECT_GE(stats.commits, writes().size() - 2); // the failing ones and the misses commit nothing
            EXPECT_EQ(stats.conflicts, 0u);
        }
    }
    EXPECT_EQ(cpu, gpu);
    EXPECT_EQ(cpuErrors, gpuErrors);
    EXPECT_NE(cpu.find("2|bb|42"), std::string::npos);
    EXPECT_NE(cpu.find("4|old"), std::string::npos);
}

// Review 3, A-W1: RETURN is evaluated before the commit. A statement whose RETURN fails commits nothing on the CPU
// path (it used to report the error with the row already durable); a retry gets the same error, not "duplicated
// primary key"; and the outcome is the GPU path's, also when a constraint (I4) is violated in the same statement.
TEST_F(CwriteTest, FailingReturnCommitsNothing) {
    std::string outcomes[2];
    for (int path = 0; path < 2; path++) {
        Database db((dir_ / (path ? "cpu" : "gpu")).string(), testConfig());
        Connection c(&db);
        if (!path) {
            run(c, "CALL cpu_write_threshold = 0");
        }
        run(c, "CREATE NODE TABLE T(id INT64, v INT64, u INT64, PRIMARY KEY(id))");
        run(c, "CREATE CONSTRAINT tu FOR (t:T) REQUIRE t.u IS UNIQUE");
        run(c, "CREATE (:T {id: 2, v: 5, u: 2})");
        const auto commits = db.impl().storage().delta()->stats().commits;
        const auto walBefore = db.impl().storage().walBytes();
        auto& out = outcomes[path];
        for (const std::string text : {
                 "CREATE (a:T {id: 1, v: 0}) RETURN 10 / a.v",
                 "CREATE (a:T {id: 1, v: 0}) RETURN 10 / a.v", // the retry: the same error
                 "MATCH (a:T {id: 2}) SET a.v = a.v - 5 RETURN 10 / a.v",
                 "CREATE (a:T {id: 3, v: 0, u: 2}) RETURN 10 / a.v", // RETURN and UNIQUE both fail
                 "CREATE (a:T {id: 2, v: 0}) RETURN 10 / a.v",       // RETURN and the primary key both fail
                 "MATCH (a:T {id: 2}) SET a.v = 127 RETURN CAST(a.v + 1 AS INT8)",
             }) {
            const auto e = error(c, text);
            EXPECT_NE(e, "") << text;
            out += text + " -> " + e + "\n";
        }
        EXPECT_EQ(db.impl().storage().delta()->stats().commits, commits) << "a failed statement committed";
        EXPECT_EQ(db.impl().storage().walBytes(), walBefore) << "a failed statement wrote to the WAL";
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN t.id, t.v, t.u"), "2|5|2");
        // RETURN of a new node's internal ID and of written values still works (IDs are final after the commit).
        out += rows(c, "CREATE (a:T {id: 7, v: 4}) RETURN id(a), a.v + 1, 8 / a.v") + "\n";
        out += rows(c, "MATCH (a:T {id: 7}) RETURN id(a)") + "\n";
        out += rows(c, "MATCH (t:T) RETURN t.id, t.v, t.u") + "\n";
    }
    EXPECT_EQ(outcomes[1], outcomes[0]);
    EXPECT_NE(outcomes[1].find("Divide by zero"), std::string::npos) << outcomes[1];
}

// Review 3, A-M3 (OP-27: ON CREATE and ON MATCH run separately): an expression of the MERGE branch a row does not
// take is not evaluated, so it cannot fail the statement; and a CREATE that creates nothing evaluates nothing. The
// GPU path used to evaluate both branches over every row and a node CREATE's constants without rows, so the outcome
// of a statement depended on the path it took (whether a GPU writer held the gate).
TEST_F(CwriteTest, MergeBranchesRunSeparatelyOnBothPaths) {
    std::string outcomes[2];
    for (int path = 0; path < 2; path++) {
        Database db((dir_ / (path ? "cpu" : "gpu")).string(), testConfig());
        Connection c(&db);
        if (!path) {
            run(c, "CALL cpu_write_threshold = 0");
        }
        run(c, "CREATE NODE TABLE P(id INT64, a INT32, b INT64, PRIMARY KEY(id))");
        run(c, "CREATE (:P {id: 4, a: 1, b: 1})");
        auto& out = outcomes[path];
        const auto step = [&](const std::string& text) {
            auto r = c.query(text);
            out += text + " -> ";
            if (!r->isSuccess()) {
                out += "ERROR " + r->getErrorMessage();
            } else {
                for (const auto& row : resultRows(*r)) {
                    out += row + "; ";
                }
            }
            out += "\n   " + rows(c, "MATCH (p:P) RETURN p.id, p.a, p.b") + "\n";
            return r->isSuccess();
        };
        // The branch not taken would fail: the statement succeeds.
        EXPECT_TRUE(step("MERGE (p:P {id: 4}) ON CREATE SET p.a = 3000000000 ON MATCH SET p.a = p.a + 1"));
        EXPECT_TRUE(step("MERGE (p:P {id: 5}) ON CREATE SET p.a = 5 ON MATCH SET p.a = 3000000000"));
        EXPECT_TRUE(step("MERGE (p:P {id: 4}) ON CREATE SET p.b = 10 / 0 ON MATCH SET p.a = p.a + 1 RETURN p.a, p.b"));
        EXPECT_TRUE(step("MERGE (p:P {id: 4}) ON CREATE SET p.a = p.id * 3000000000 ON MATCH SET p.b = p.b + 1"));
        EXPECT_TRUE(step("MERGE (p:P {id: 6}) ON CREATE SET p.a = 7 ON MATCH SET p.b = 10 / (p.id - 6) RETURN p.a, p.b"));
        // The branch taken fails: the statement fails and writes nothing.
        EXPECT_FALSE(step("MERGE (p:P {id: 4}) ON CREATE SET p.a = 1 ON MATCH SET p.a = 3000000000"));
        EXPECT_FALSE(step("MERGE (p:P {id: 7}) ON CREATE SET p.b = 10 / 0 ON MATCH SET p.a = 1"));
        EXPECT_FALSE(step("MERGE (p:P {id: 6}) ON CREATE SET p.a = 7 ON MATCH SET p.b = 10 / (p.id - 6)"));
        // Nothing to create or set: nothing is evaluated.
        EXPECT_TRUE(step("MATCH (p:P {id: 999}) CREATE (:P {id: 1000, a: 3000000000})"));
        EXPECT_TRUE(step("MATCH (p:P {id: 999}) CREATE (:P {id: 1000, b: 10 / 0})"));
        EXPECT_TRUE(step("MATCH (p:P {id: 999}) SET p.a = 3000000000"));
        EXPECT_TRUE(step("MATCH (p:P {id: 999}) MERGE (q:P {id: 1000}) ON CREATE SET q.a = 3000000000"));
        EXPECT_FALSE(step("MATCH (p:P {id: 4}) CREATE (:P {id: 1000, a: 3000000000})"));
        // Several rows, both branches in one statement (the GPU path on both databases: UNWIND). Each row is
        // evaluated by its own branch only: 100 / (k - 4) would fail for the matched row 4, 100 / (k - 5) for 5.
        EXPECT_TRUE(step("UNWIND [4, 5, 8] AS k MERGE (p:P {id: k}) ON CREATE SET p.a = 100 / (k - 4), p.b = k "
                         "ON MATCH SET p.a = 100 / (k - 6), p.b = p.b + k RETURN p.id, p.a, p.b"));
        EXPECT_FALSE(step("UNWIND [4, 9] AS k MERGE (p:P {id: k}) ON CREATE SET p.a = 10 / 0 ON MATCH SET p.b = 7"));
        EXPECT_TRUE(step("UNWIND [4] AS k MERGE (p:P {id: k}) ON CREATE SET p.a = 10 / 0 ON MATCH SET p.b = 7"));
    }
    EXPECT_EQ(outcomes[1], outcomes[0]);
    EXPECT_NE(outcomes[0].find("8|25|8"), std::string::npos) << outcomes[0];
}

// CW-01: constraints (I4) are checked on the CPU path too, with the GPU path's messages.
TEST_F(CwriteTest, ConstraintsOnBothPaths) {
    for (int path = 0; path < 2; path++) {
        Database db((dir_ / (path ? "cpu" : "gpu")).string(), testConfig());
        Connection c(&db);
        if (!path) {
            run(c, "CALL cpu_write_threshold = 0");
        }
        run(c, "CREATE NODE TABLE M(id INT64, email STRING, age INT64, PRIMARY KEY(id))");
        run(c, "CREATE CONSTRAINT u FOR (m:M) REQUIRE m.email IS UNIQUE");
        run(c, "CREATE CONSTRAINT nn FOR (m:M) REQUIRE m.age IS NOT NULL");
        run(c, "CREATE CONSTRAINT ck FOR (m:M) REQUIRE CHECK (m.age >= 0)");
        run(c, "CREATE (:M {id: 1, email: 'a@x', age: 1})");
        EXPECT_EQ(error(c, "CREATE (:M {id: 2, email: 'a@x', age: 1})"),
            "Runtime error: Found duplicated value a@x of M(email), which violates the uniqueness constraint u.");
        EXPECT_EQ(error(c, "CREATE (:M {id: 2, email: 'b@x'})"),
            "Runtime error: Found NULL in M.age, which violates the NOT NULL constraint nn.");
        EXPECT_EQ(error(c, "CREATE (:M {id: 2, email: 'b@x', age: -1})"),
            "Runtime error: A row of M violates the CHECK constraint ck: m.age >= 0.");
        run(c, "CREATE (:M {id: 2, email: 'b@x', age: 2})");
        EXPECT_EQ(error(c, "MATCH (m:M {id: 2}) SET m.email = 'a@x'"),
            "Runtime error: Found duplicated value a@x of M(email), which violates the uniqueness constraint u.");
        run(c, "MATCH (m:M {id: 1}) SET m.email = 'c@x'");
        run(c, "MATCH (m:M {id: 2}) SET m.email = 'a@x'"); // free again
        EXPECT_EQ(error(c, "MATCH (m:M {id: 2}) SET m.age = -5"),
            "Runtime error: A row of M violates the CHECK constraint ck: m.age >= 0.");
        EXPECT_EQ(rows(c, "MATCH (m:M) RETURN m.id, m.email, m.age"), "1|c@x|1\n2|a@x|2");
    }
}

// CW-02: writers racing for one seat: exactly one succeeds. CW-05: the host index agrees with the GPU index.
TEST_F(CwriteTest, OneSeatOneWinner) {
    Database db(dir_.string(), testConfig());
    {
        Connection c(&db);
        run(c, "CREATE NODE TABLE Seat(id INT64, owner STRING, PRIMARY KEY(id))");
        run(c, "CREATE NODE TABLE Ticket(id INT64, seat INT64, PRIMARY KEY(id))");
        run(c, "CREATE CONSTRAINT ts FOR (t:Ticket) REQUIRE t.seat IS UNIQUE");
        for (int s = 0; s < 8; s++) {
            run(c, "CREATE (:Seat {id: " + std::to_string(s) + "})");
        }
    }
    constexpr int threads = 6, rounds = 20;
    std::atomic<int> successes{0}, conflicts{0}, duplicates{0}, barrier{0}, retriedFailures{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; t++) {
        workers.emplace_back([&, t] {
            Connection c(&db);
            // KERN-B8: odd connections run a statement that lost a conflict again (the default), and then find the
            // seat sold; even ones report the conflict at once.
            const bool retries = t % 2 == 1;
            if (!retries) {
                c.query("CALL write_wait_timeout = 0");
            }
            for (int r = 0; r < rounds; r++) {
                barrier++;
                while (barrier.load() < (r + 1) * threads) {
                    std::this_thread::yield();
                }
                const auto seat = std::to_string(r % 8);
                // Buy seat r: a SET on the seat row (first committer wins) plus a ticket whose UNIQUE seat
                // makes a second sale a conflict even without the row.
                auto res = c.query("MATCH (s:Seat {id: " + seat + "}) WHERE s.owner IS NULL SET s.owner = 'w" +
                                   std::to_string(t) + "' CREATE (:Ticket {id: " + std::to_string(r * threads + t) +
                                   ", seat: " + seat + "}) RETURN s.id");
                if (!res->isSuccess() && retries) {
                    retriedFailures++;
                }
                if (res->isSuccess()) {
                    successes += res->getNumRows() > 0 ? 1 : 0; // no row: someone owned the seat already
                } else if (res->getErrorMessage().find("Retry the transaction") != std::string::npos) {
                    conflicts++;
                } else if (res->getErrorMessage().find("uniqueness") != std::string::npos) {
                    duplicates++;
                } else {
                    ADD_FAILURE() << res->getErrorMessage();
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    Connection c(&db);
    // Every seat sold once: 8 seats, 20 rounds, round r sells seat r % 8 if nobody has it yet.
    EXPECT_EQ(rows(c, "MATCH (s:Seat) WHERE s.owner IS NOT NULL RETURN count(*)"), "8");
    EXPECT_EQ(rows(c, "MATCH (t:Ticket) RETURN count(*)"), "8");
    EXPECT_EQ(rows(c, "MATCH (t:Ticket) RETURN count(DISTINCT t.seat)"), "8");
    EXPECT_EQ(successes.load(), 8);
    EXPECT_GT(conflicts.load() + duplicates.load(), 0);
    EXPECT_EQ(retriedFailures.load(), 0);
    // CW-05: the host primary-key index of Ticket agrees with the GPU index.
    auto& storage = db.impl().storage();
    const auto table = storage.catalog()->getTable("Ticket").id;
    auto host = storage.delta()->hostPrimaryKeys(table);
    std::sort(host.begin(), host.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    auto txn = storage.beginReadOnly();
    auto ids = txn->readSegment(table, 0, {storage::ID_COLUMN, txn->catalog().getTable(table).primaryKey});
    auto offsets = processor::copyColumnToHost(ids.table->view().column(0), TypeID::INTERNAL_ID);
    auto keys = processor::copyColumnToHost(ids.table->view().column(1), TypeID::INT64);
    ASSERT_EQ(host.size(), offsets.size());
    for (size_t i = 0; i < host.size(); i++) {
        EXPECT_EQ(host[i].second, storage::offsetOf(offsets[i].get<int64_t>()));
        EXPECT_EQ(host[i].first, *storage::encodeKey({keys[i]}));
    }
    storage.commit(*txn);
}

// CW-02: random concurrent increments equal some serial order: the sum of successful increments.
TEST_F(CwriteTest, ConcurrentIncrementsAreSerializable) {
    Database db(dir_.string(), testConfig());
    {
        Connection c(&db);
        run(c, "CREATE NODE TABLE Counter(id INT64, n INT64, PRIMARY KEY(id))");
        for (int i = 0; i < 4; i++) {
            run(c, "CREATE (:Counter {id: " + std::to_string(i) + ", n: 0})");
        }
    }
    constexpr int threads = 5, ops = 40;
    std::atomic<int> applied{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; t++) {
        workers.emplace_back([&, t] {
            Connection c(&db);
            std::mt19937 rng(static_cast<unsigned>(t));
            for (int i = 0; i < ops; i++) {
                const auto id = std::to_string(rng() % 4);
                auto res = c.query("MATCH (x:Counter {id: " + id + "}) SET x.n = x.n + 1");
                if (res->isSuccess()) {
                    applied++;
                } else {
                    ASSERT_NE(res->getErrorMessage().find("Retry the transaction"), std::string::npos)
                        << res->getErrorMessage();
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    Connection c(&db);
    EXPECT_EQ(rows(c, "MATCH (x:Counter) RETURN sum(x.n)"), std::to_string(applied.load()));
    EXPECT_GT(applied.load(), 0);
}

// CW-03: every acknowledged commit survives a crash; commits share syncs.
TEST_F(CwriteTest, GroupCommitAndRecovery) {
    {
        Database db(dir_.string(), testConfig());
        Connection c(&db);
        run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
        auto& storage = db.impl().storage();
        const auto syncsBefore = storage.walSyncs();
        constexpr int threads = 8, each = 25;
        std::vector<std::thread> workers;
        for (int t = 0; t < threads; t++) {
            workers.emplace_back([&, t] {
                Connection w(&db);
                for (int i = 0; i < each; i++) {
                    auto r = w.query("CREATE (:T {id: " + std::to_string(t * each + i) + ", v: " + std::to_string(t) + "})");
                    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        const auto syncs = storage.walSyncs() - syncsBefore;
        const auto stats = storage.delta()->stats();
        EXPECT_EQ(stats.commits, 200u);
        EXPECT_EQ(stats.walBatches, syncs);
        EXPECT_LT(syncs, 200u) << "every commit synced on its own";
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*), sum(t.v)"), "200|700");
        run(c, "CALL force_checkpoint_on_close = false");
        // Acknowledged commits are in the log: the process could die here.
    }
    {
        Database db(dir_.string(), testConfig());
        Connection c(&db);
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*), sum(t.v)"), "200|700");
        run(c, "CREATE (:T {id: 1000, v: 1})");
        EXPECT_EQ(rows(c, "MATCH (t:T {id: 1000}) RETURN t.v"), "1");
    }
}

// CW-04: GPU queries read the delta under one snapshot; results agree before and after a merge.
TEST_F(CwriteTest, QueriesSeeTheDeltaBeforeAndAfterMerge) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CALL delta_merge_interval_ms = 0"); // merges only when a reader needs one
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    for (int i = 0; i < 50; i++) {
        run(c, "CREATE (:T {id: " + std::to_string(i) + ", v: " + std::to_string(i) + "})");
    }
    run(c, "MATCH (t:T {id: 7}) SET t.v = 700");
    run(c, "MATCH (t:T {id: 8}) DELETE t");
    auto& storage = db.impl().storage();
    const auto before = rows(c, "MATCH (t:T) RETURN t.id, t.v");
    const auto merges = storage.delta()->stats().merges;
    EXPECT_GE(merges, 1u); // the read merged
    storage.mergeDelta();
    const auto after = rows(c, "MATCH (t:T) RETURN t.id, t.v");
    EXPECT_EQ(before, after);
    EXPECT_NE(after.find("7|700"), std::string::npos);
    EXPECT_EQ(after.find("8|8"), std::string::npos);
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), "49");
    // A mix of GPU and CPU writes: a GPU write (many rows) after CPU writes, then CPU writes again.
    run(c, "MATCH (t:T) WHERE t.id < 10 SET t.v = t.v + 1000");
    run(c, "MATCH (t:T {id: 7}) SET t.v = t.v + 1");
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 7}) RETURN t.v"), "1701");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v >= 1000 RETURN count(*)"), "9");
    // The secondary index catches up from the change log (I2).
    run(c, "CREATE INDEX iv FOR (t:T) ON (t.v)");
    run(c, "CREATE (:T {id: 60, v: 60})");
    run(c, "MATCH (t:T {id: 60}) SET t.v = 61");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v = 61 RETURN t.id"), "60");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v = 60 RETURN t.id"), "");
    // CW-04: a reader's snapshot is consistent while writers run.
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        Connection w(&db);
        for (int i = 0; i < 200 && !stop; i++) {
            auto r = w.query("MATCH (a:T {id: 1}), (b:T {id: 2}) SET a.v = a.v + 1, b.v = b.v - 1");
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
    });
    for (int i = 0; i < 30; i++) {
        EXPECT_EQ(rows(c, "MATCH (a:T {id: 1}), (b:T {id: 2}) RETURN a.v + b.v"), "2003");
    }
    stop = true;
    writer.join();
}

// CW-04 (review 3, A-W2): a reader sees every commit acknowledged before it began, also while a GPU writer or a
// checkpoint waits at the gate for a running CPU transaction. The reader used to skip the merge as soon as the
// writer had the slot ("its gate drained the delta"), which is only true after the writer's own merge.
TEST_F(CwriteTest, ReaderSeesAcknowledgedCommitsWhileTheGateIsClosing) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CALL delta_merge_interval_ms = 0"); // nobody merges but the reader (or the writer at the gate)
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:T {id: 0, v: 0})");
    auto& storage = db.impl().storage();
    for (int round = 0; round < 2; round++) { // 0: a GPU writer waits at the gate, 1: a checkpoint
        // A CPU transaction that stays open: whoever closes the gate waits for it.
        auto open = storage.beginCpuWrite(storage.catalog());
        ASSERT_TRUE(open);
        const auto id = std::to_string(100 + round);
        run(c, "CREATE (:T {id: " + id + ", v: 1})"); // acknowledged, not merged
        std::atomic<bool> closerDone{false};
        std::string closerError;
        std::thread closer([&] {
            try {
                if (round == 0) {
                    auto txn = storage.beginWrite(std::chrono::seconds(30));
                    storage.rollback(*txn);
                } else {
                    storage.checkpoint();
                }
            } catch (const std::exception& e) {
                closerError = e.what();
            }
            closerDone = true;
        });
        // Until the closer holds the slot and waits at the gate: a CPU transaction can no longer begin (writer) or
        // would wait (checkpoint; not tried here).
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        EXPECT_FALSE(closerDone.load()) << "the closer did not wait for the open CPU transaction";
        EXPECT_EQ(rows(c, "MATCH (t:T {id: " + id + "}) RETURN count(*)"), "1") << "round " << round;
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), std::to_string(2 + round)) << "round " << round;
        open->rollback();
        closer.join();
        EXPECT_EQ(closerError, "");
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), std::to_string(2 + round));
    }
}

// Review 3, A-L2 (CW-05): after a GPU write the host key indexes are brought up to date from the table's change
// log; they used to be loaded again, whole, by the next CPU write. What they hold must equal a fresh load.
TEST_F(CwriteTest, HostIndexFollowsGpuWrites) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, u INT64, v INT64, PRIMARY KEY(id))");
    run(c, "CREATE CONSTRAINT tu FOR (t:T) REQUIRE t.u IS UNIQUE");
    run(c, "UNWIND range(0, 199) AS i CREATE (:T {id: i, u: i + 1000, v: 0})"); // GPU path
    auto& storage = db.impl().storage();
    auto& delta = *storage.delta();
    const auto table = storage.catalog()->getTable("T").id;
    using Keys = std::vector<std::pair<std::string, uint64_t>>;
    const auto sorted = [](Keys k) {
        std::sort(k.begin(), k.end());
        return k;
    };
    // The maintained indexes against indexes loaded from the table.
    const auto check = [&](const std::string& after) {
        const auto pk = sorted(delta.hostPrimaryKeys(table)), unique = sorted(delta.hostUniqueKeys(table, "tu"));
        const auto loads = delta.stats().indexLoads;
        storage.mergeDelta(); // the table holds everything: the control can be loaded from it
        delta.dropIndexesForTests(table);
        EXPECT_EQ(pk, sorted(delta.hostPrimaryKeys(table))) << "primary keys after " << after;
        EXPECT_EQ(unique, sorted(delta.hostUniqueKeys(table, "tu"))) << "UNIQUE keys after " << after;
        EXPECT_EQ(delta.stats().indexLoads, loads + 2) << "the control was not loaded from the table";
        return pk.size();
    };
    run(c, "MATCH (t:T {id: 5}) SET t.v = 1"); // CPU path: loads both indexes
    EXPECT_EQ(check("the first load"), 200u);
    const auto loads = delta.stats().indexLoads;
    const auto catchUps = delta.stats().indexCatchUps;
    const std::vector<std::string> gpuWrites = {
        "MATCH (t:T) WHERE t.id < 10 SET t.v = t.v + 1",                        // no key column
        "MATCH (t:T) WHERE t.id >= 20 AND t.id < 30 SET t.u = t.u + 5000",      // the UNIQUE column
        "MATCH (t:T) WHERE t.id >= 40 AND t.id < 50 DELETE t",                  // deletes
        "UNWIND range(300, 320) AS i CREATE (:T {id: i, u: i + 1000, v: 0})",   // inserts
        "UNWIND range(40, 44) AS i CREATE (:T {id: i, u: i + 9000, v: 7})",     // deleted keys again, new offsets
        "MATCH (t:T) WHERE t.id >= 300 AND t.id < 305 SET t.u = NULL",          // out of the UNIQUE index
        "MATCH (t:T) WHERE t.id >= 310 DELETE t",
    };
    size_t step = 0;
    for (const auto& w : gpuWrites) {
        run(c, w);
        // CPU writes between them: the delta's own entries and the caught-up ones live in the same index.
        const auto id = std::to_string(500 + step);
        run(c, "CREATE (:T {id: " + id + ", u: " + id + ", v: 0})");
        run(c, "MATCH (t:T {id: " + id + "}) SET t.u = t.u + 100000");
        if (step % 2) {
            run(c, "MATCH (t:T {id: " + id + "}) DELETE t");
        }
        const auto before = delta.stats().indexLoads;
        EXPECT_EQ(before, loads + 2 * step) << "an index was loaded whole after: " << w; // only check()'s controls
        check(w);
        step++;
    }
    EXPECT_GE(delta.stats().indexCatchUps, catchUps + 2 * gpuWrites.size());
    // What the indexes answer, through statements: a key deleted on the GPU is free, one inserted is taken; a
    // UNIQUE value moved away is free, the value moved to is taken.
    EXPECT_EQ(error(c, "CREATE (:T {id: 45, u: 1, v: 0})"), "");
    EXPECT_NE(error(c, "CREATE (:T {id: 41, u: 2, v: 0})").find("duplicated primary key"), std::string::npos);
    EXPECT_EQ(error(c, "CREATE (:T {id: 600, u: 1020, v: 0})"), "");
    EXPECT_NE(error(c, "CREATE (:T {id: 601, u: 6021, v: 0})").find("uniqueness constraint tu"), std::string::npos);
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 305}) SET t.v = 9 RETURN t.u"), "1305");
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 312}) SET t.v = 9 RETURN t.u"), "");
    // DDL ends the change log: the indexes are loaded again, and a new constraint gets its index.
    run(c, "ALTER TABLE T ADD w INT64 DEFAULT 3");
    run(c, "CREATE CONSTRAINT tv FOR (t:T) REQUIRE t.w IS NOT NULL");
    run(c, "MATCH (t:T {id: 5}) SET t.v = 2");
    check("ALTER TABLE");
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 5}) RETURN t.v, t.w"), "2|3");
    // cpu_write_index_rows: a table past it gets no host index; its small writes run on the GPU.
    run(c, "CALL cpu_write_index_rows = 10");
    run(c, "MATCH (t:T) WHERE t.id < 3 SET t.v = t.v + 1"); // GPU write: the indexes are stale
    const auto commits = delta.stats().commits;
    const auto loadsBefore = delta.stats().indexLoads;
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 5}) SET t.v = 77 RETURN t.v"), "77");
    EXPECT_EQ(delta.stats().commits, commits) << "the statement took the CPU path";
    EXPECT_EQ(delta.stats().indexLoads, loadsBefore);
    run(c, "CALL cpu_write_index_rows = 33554432");
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 5}) SET t.v = 78 RETURN t.v"), "78");
    EXPECT_EQ(delta.stats().commits, commits + 1);
}

// Review 3, A-H1: a key index is read from the GPU outside the delta's lock. While one table's index loads, writes to
// other tables go on (they stalled 1.1 to 1.5 s at 2M rows); writers of the same table wait, with a deadline.
TEST_F(CwriteTest, IndexLoadDoesNotStallOtherTables) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE Big(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "CREATE NODE TABLE Small(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 99) AS i CREATE (:Big {id: i, v: 0})");
    run(c, "CREATE (:Small {id: 0, v: 0})");
    run(c, "MATCH (s:Small {id: 0}) SET s.v = 1"); // Small's index is loaded
    auto& storage = db.impl().storage();
    auto& delta = *storage.delta();
    const auto big = storage.catalog()->getTable("Big").id;
    std::mutex m;
    std::condition_variable cv;
    bool loading = false, release = false;
    delta.setIndexLoadHookForTests([&](catalog::table_id_t table) {
        if (table != big) {
            return;
        }
        std::unique_lock lock(m);
        loading = true;
        cv.notify_all();
        cv.wait(lock, [&] { return release; });
    });
    std::string loaderError = "not run";
    std::thread loader([&] {
        Connection w(&db);
        loaderError = error(w, "MATCH (b:Big {id: 5}) SET b.v = 1");
    });
    {
        std::unique_lock lock(m);
        ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(20), [&] { return loading; }));
    }
    // Big's index is being loaded (the hook holds the load): Small is written at its usual speed.
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; i++) {
        run(c, "MATCH (s:Small {id: 0}) SET s.v = s.v + 1");
    }
    EXPECT_EQ(rows(c, "MATCH (s:Small {id: 0}) RETURN s.v"), "6");
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    EXPECT_LT(ms, 2000.0) << "writes to another table waited for the index load";
    EXPECT_EQ(delta.stats().unmergedRows + delta.stats().mergedRows > 0, true);
    // A second writer of Big waits for the load, not for ever.
    delta.setIndexWaitForTests(std::chrono::milliseconds(100));
    EXPECT_NE(error(c, "MATCH (b:Big {id: 6}) SET b.v = 1").find("Timeout waiting for the host key index of table Big"),
        std::string::npos);
    // The statement's own timeout counts while it waits (A-M4).
    delta.setIndexWaitForTests(std::chrono::seconds(60));
    run(c, "CALL timeout = 150");
    EXPECT_NE(error(c, "MATCH (b:Big {id: 6}) SET b.v = 1").find("timeout"), std::string::npos);
    run(c, "CALL timeout = 0");
    {
        std::lock_guard lock(m);
        release = true;
    }
    cv.notify_all();
    loader.join();
    EXPECT_EQ(loaderError, "");
    delta.setIndexLoadHookForTests(nullptr);
    run(c, "MATCH (b:Big {id: 6}) SET b.v = 2");
    EXPECT_EQ(rows(c, "MATCH (b:Big) WHERE b.v > 0 RETURN b.id, b.v"), "5|1\n6|2");
}

// Review 3, A-L1: DROP TABLE frees the table's host state (key index, cached rows); it stayed for good.
TEST_F(CwriteTest, DroppedTablesFreeTheirHostState) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    auto& delta = *db.impl().storage().delta();
    run(c, "CREATE NODE TABLE Keep(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:Keep {id: 0, v: 0})");
    const auto tables = delta.stats().hostTables;
    for (int round = 0; round < 3; round++) {
        run(c, "CREATE NODE TABLE Gone(id INT64, v INT64, PRIMARY KEY(id))");
        run(c, "UNWIND range(0, 999) AS i CREATE (:Gone {id: i, v: 0})");
        run(c, "MATCH (g:Gone {id: 5}) SET g.v = 1"); // loads the index, caches the row
        EXPECT_EQ(delta.stats().hostTables, tables + 1);
        EXPECT_GE(delta.stats().cachedRows, 1u);
        run(c, "DROP TABLE Gone");
        EXPECT_EQ(delta.stats().hostTables, tables) << "round " << round;
        run(c, "MATCH (k:Keep {id: 0}) SET k.v = k.v + 1");
    }
    EXPECT_EQ(rows(c, "MATCH (k:Keep) RETURN k.v"), "3");
}

// Review 3, A-L3: the unmerged delta is bounded (delta_max_unmerged_rows). At the limit a writer merges first; when
// the merge fails the statement takes the GPU path, which reports why. Nothing is acknowledged past the limit.
TEST_F(CwriteTest, UnmergedDeltaIsBounded) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    auto& storage = db.impl().storage();
    auto& delta = *storage.delta();
    run(c, "CALL delta_merge_interval_ms = 0"); // nobody merges in the background
    run(c, "CALL delta_max_unmerged_rows = 8");
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    uint64_t most = 0;
    for (int i = 0; i < 50; i++) {
        run(c, "CREATE (:T {id: " + std::to_string(i) + ", v: 1})");
        most = std::max(most, delta.stats().unmergedRows);
    }
    EXPECT_LE(most, 8u);
    EXPECT_GE(most, 4u) << "the delta was merged before the limit";
    EXPECT_GE(delta.stats().commits, 50u);
    EXPECT_GE(delta.stats().merges, 5u);
    // Merges fail: at the limit statements fail with the merge's error (the GPU path's gate merges first) instead
    // of piling up in host memory.
    storage.setMergeHookForTests([] { throw RuntimeException("injected: no device memory for the merge"); });
    int acknowledged = 0;
    std::string firstError;
    for (int i = 100; i < 140; i++) {
        const auto e = error(c, "CREATE (:T {id: " + std::to_string(i) + ", v: 1})");
        acknowledged += e.empty();
        if (!e.empty() && firstError.empty()) {
            firstError = e;
        }
        EXPECT_LE(delta.stats().unmergedRows, 8u);
    }
    EXPECT_LE(acknowledged, 8);
    EXPECT_NE(firstError.find("injected: no device memory for the merge"), std::string::npos) << firstError;
    storage.setMergeHookForTests(nullptr);
    run(c, "CREATE (:T {id: 200, v: 1})");
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), std::to_string(50 + acknowledged + 1));
}

// Review 3, A-M1 (guide/14 CW-02: "the same as some serial order"): a commit also fails when a row the statement
// read, and did not write, changed after its snapshot. Under snapshot isolation alone both statements below
// committed (write skew: nobody on call).
TEST_F(CwriteTest, NoWriteSkew) {
    Database db(dir_.string(), testConfig());
    Connection a(&db), b(&db), c(&db);
    run(c, "CREATE NODE TABLE D(id INT64, oncall INT64, PRIMARY KEY(id))");
    auto& storage = db.impl().storage();
    // Deterministic, through the storage API: two transactions on one snapshot read both rows, each writes one.
    run(c, "CREATE (:D {id: 1, oncall: 1})");
    run(c, "CREATE (:D {id: 2, oncall: 1})");
    storage.mergeDelta();
    {
        const auto table = storage.catalog()->getTable("D").id;
        auto t1 = storage.beginCpuWrite(storage.catalog());
        auto t2 = storage.beginCpuWrite(storage.catalog());
        ASSERT_TRUE(t1 && t2);
        const auto p = *t1->lookupKey(table, Value(int64_t{1})), q = *t1->lookupKey(table, Value(int64_t{2}));
        auto r1 = t1->readRows(table, {p, q});
        auto r2 = t2->readRows(table, {p, q});
        auto off = *r1[0];
        off[1] = Value(int64_t{0});
        t1->update(table, p, off);
        auto off2 = *r2[1];
        off2[1] = Value(int64_t{0});
        t2->update(table, q, off2);
        t1->commit();
        try {
            t2->commit();
            ADD_FAILURE() << "both committed: write skew";
        } catch (const TransactionException& e) {
            EXPECT_NE(std::string(e.what()).find("read by this transaction"), std::string::npos) << e.what();
            EXPECT_NE(std::string(e.what()).find("Retry the transaction."), std::string::npos) << e.what();
        }
        // A transaction that only read a row someone changed, and writes elsewhere, fails too; one that read
        // nothing of it does not.
        auto t3 = storage.beginCpuWrite(storage.catalog());
        auto t4 = storage.beginCpuWrite(storage.catalog());
        (void)t3->readRows(table, {q});
        t4->update(table, q, off2);
        t4->commit();
        t3->insert(table, {Value(int64_t{3}), Value(int64_t{1})});
        EXPECT_THROW(t3->commit(), TransactionException);
    }
    EXPECT_EQ(rows(c, "MATCH (d:D) RETURN d.id, d.oncall"), "1|0\n2|0");
    // Through statements, racing: each goes off call only if the other stays on call. At least one stays.
    int skew = 0;
    for (int round = 0; round < 30; round++) {
        const auto x = std::to_string(10 + 2 * round), y = std::to_string(11 + 2 * round);
        run(c, "CREATE (:D {id: " + x + ", oncall: 1})");
        run(c, "CREATE (:D {id: " + y + ", oncall: 1})");
        const auto statement = [&](const std::string& me) {
            return "MATCH (p:D {id: " + x + "}), (q:D {id: " + y + "}) WHERE p.oncall + q.oncall >= 2 SET " + me + ".oncall = 0";
        };
        std::thread t1([&] { (void)a.query(statement("p")); });
        std::thread t2([&] { (void)b.query(statement("q")); });
        t1.join();
        t2.join();
        skew += rows(c, "MATCH (p:D) WHERE p.id IN [" + x + ", " + y + "] RETURN sum(p.oncall)") == "0";
    }
    EXPECT_EQ(skew, 0);
}

// Review 3, A-M6: a commit that fails after it installed the versions of its first table takes them back; they
// had a commit time and no WAL record, and showed with the next durable commit.
TEST_F(CwriteTest, FailedCommitInstallsNothing) {
    std::string before;
    {
        Database db(dir_.string(), testConfig());
        Connection c(&db);
        run(c, "CALL delta_merge_interval_ms = 0");
        run(c, "CREATE NODE TABLE A(id INT64, v INT64, PRIMARY KEY(id))");
        run(c, "CREATE NODE TABLE B(id INT64, v INT64, PRIMARY KEY(id))");
        run(c, "CREATE (:A {id: 1, v: 1})");
        run(c, "CREATE (:B {id: 1, v: 1})");
        auto& storage = db.impl().storage();
        auto& delta = *storage.delta();
        const auto tableB = storage.catalog()->getTable("B").id;
        delta.setCommitHookForTests([&](catalog::table_id_t table) {
            if (table == tableB) {
                throw RuntimeException("injected: the commit failed between two tables");
            }
        });
        const auto commits = delta.stats().commits;
        // A is installed first (lower table id), then B fails.
        EXPECT_NE(error(c, "MATCH (a:A {id: 1}), (b:B {id: 1}) SET a.v = 100, b.v = 100 CREATE (:A {id: 2, v: 2})")
                      .find("injected"), std::string::npos);
        delta.setCommitHookForTests(nullptr);
        EXPECT_EQ(delta.stats().commits, commits);
        run(c, "CREATE (:B {id: 3, v: 3})"); // the next durable commit: nothing of the failed one shows
        EXPECT_EQ(rows(c, "MATCH (a:A) RETURN a.id, a.v"), "1|1");
        EXPECT_EQ(rows(c, "MATCH (b:B) RETURN b.id, b.v"), "1|1\n3|3");
        run(c, "CREATE (:A {id: 2, v: 22})"); // the key and the offset of the failed insert are free
        EXPECT_EQ(rows(c, "MATCH (a:A) RETURN a.id, a.v"), "1|1\n2|22");
        before = rows(c, "MATCH (a:A) RETURN a.id, a.v") + "/" + rows(c, "MATCH (b:B) RETURN b.id, b.v");
        run(c, "CALL force_checkpoint_on_close = false");
    }
    Database db(dir_.string(), testConfig()); // WAL replay
    Connection c(&db);
    EXPECT_EQ(rows(c, "MATCH (a:A) RETURN a.id, a.v") + "/" + rows(c, "MATCH (b:B) RETURN b.id, b.v"), before);
}

// Review 3, A-M2 / A-M4 (CW11): a small write waits a moment for a GPU writer's gate instead of failing at once
// ("only one write transaction") or turning into a GPU writer itself; it still fails when the writer stays (an
// explicit transaction). While a checkpoint holds the gate it waits, within the statement's timeout.
TEST_F(CwriteTest, SmallWritesWaitBrieflyForTheGate) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:T {id: 0, v: 0})");
    auto& storage = db.impl().storage();
    auto& delta = *storage.delta();
    // A GPU writer for 40 ms: the small write goes through, on the CPU path.
    {
        auto writer = storage.beginWrite();
        std::thread ender([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            storage.rollback(*writer);
        });
        const auto commits = delta.stats().commits;
        EXPECT_EQ(error(c, "MATCH (t:T {id: 0}) SET t.v = t.v + 1"), "");
        EXPECT_EQ(delta.stats().commits, commits + 1);
        ender.join();
    }
    // A writer that stays: the same error as before, after the gate wait (no wait for the GPU writer: KERN-B8's
    // write_wait_timeout is 0 here).
    run(c, "CALL write_wait_timeout = 0");
    {
        auto writer = storage.beginWrite();
        const auto start = std::chrono::steady_clock::now();
        EXPECT_NE(error(c, "MATCH (t:T {id: 0}) SET t.v = t.v + 1").find("Only one write transaction"), std::string::npos);
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        EXPECT_GE(ms, 90.0);
        EXPECT_LT(ms, 5000.0);
        storage.rollback(*writer);
    }
    // A checkpoint holds the gate: the statement's timeout counts while it waits (it waited without a limit).
    delta.closeGate(true);
    run(c, "CALL timeout = 150");
    const auto start = std::chrono::steady_clock::now();
    EXPECT_NE(error(c, "MATCH (t:T {id: 0}) SET t.v = t.v + 1").find("timeout"), std::string::npos);
    const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    EXPECT_LT(waited, 5000.0);
    run(c, "CALL timeout = 0");
    std::thread opener([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        delta.openGate(true);
    });
    EXPECT_EQ(error(c, "MATCH (t:T {id: 0}) SET t.v = t.v + 1"), ""); // waits for the checkpoint
    opener.join();
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 0}) RETURN t.v"), "2");
}

// CW6 (plan cache, O2): merges of CPU writes keep cached plans; a GPU write still throws them away.
TEST_F(CwriteTest, PlanCacheSurvivesDeltaMerges) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    for (int i = 0; i < 20; i++) {
        run(c, "CREATE (:T {id: " + std::to_string(i) + ", v: " + std::to_string(i) + "})");
    }
    const std::string q = "MATCH (t:T) WHERE t.v > 5 RETURN count(*)";
    auto hits = [&] {
        auto p = c.prepare("CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN hits");
        auto r = c.execute(p.get(), {{"q", Value(q)}});
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        if (r->getNumRows() == 0) {
            return int64_t{-1};
        }
        const Value v = r->getValue(0, 0);
        return v.get<int64_t>();
    };
    EXPECT_EQ(rows(c, q), "14");
    EXPECT_EQ(rows(c, q), "14");
    const auto before = hits();
    EXPECT_GE(before, 1) << "the second run did not hit the cache";
    auto& storage = db.impl().storage();
    for (int i = 20; i < 30; i++) {
        run(c, "CREATE (:T {id: " + std::to_string(i) + ", v: " + std::to_string(i) + "})"); // CPU path
    }
    run(c, "MATCH (t:T {id: 3}) SET t.v = 300");
    storage.mergeDelta();
    EXPECT_EQ(rows(c, q), "25"); // the merged rows are read (ids 6..29 and id 3 with v = 300)...
    EXPECT_EQ(hits(), before + 1) << "...with the cached plan";
    run(c, "MATCH (t:T) WHERE t.id < 100 SET t.v = t.v + 1000"); // a GPU write: a new plan version
    EXPECT_EQ(rows(c, q), "30");
    EXPECT_EQ(hits(), before + 1) << "a GPU write must invalidate the plan";
}

// KERN-O2: merges keep the data version (CW6), but a table that grew by more than a factor of two through
// the CPU path is planned again; growth within the factor keeps the plan.
TEST_F(CwriteTest, PlanCacheReplansAfterLargeGrowth) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    auto insert = [&](int from, int to) {
        for (int i = from; i < to; i++) {
            run(c, "CREATE (:T {id: " + std::to_string(i) + ", v: " + std::to_string(i) + "})"); // CPU path
        }
        db.impl().storage().mergeDelta();
    };
    insert(0, 4);
    const std::string q = "MATCH (t:T) WHERE t.v >= 0 RETURN count(*)";
    auto plans = [&] {
        auto p = c.prepare("CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN plans");
        auto r = c.execute(p.get(), {{"q", Value(q)}});
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        return r->getNumRows() == 0 ? int64_t{-1} : r->getValue(0, 0).get<int64_t>();
    };
    EXPECT_EQ(rows(c, q), "4");
    EXPECT_EQ(rows(c, q), "4");
    EXPECT_EQ(plans(), 1);
    insert(4, 7); // 4 -> 7 rows: within a factor of two
    EXPECT_EQ(rows(c, q), "7");
    EXPECT_EQ(plans(), 1);
    insert(7, 12); // 4 -> 12 rows
    EXPECT_EQ(rows(c, q), "12");
    EXPECT_EQ(plans(), 2);
    EXPECT_EQ(rows(c, q), "12");
    EXPECT_EQ(plans(), 2);
}

// KERN-O11 / GPU-A4: a small write does not make the next plan recompute statistics. The merge folds the
// written rows into the chunk statistics on the host and the planner keeps its estimates while the rows
// changed stay below the rows they were made over. Zone maps stay exact or conservative: new minima, maxima
// and NULLs written by the CPU path are found.
TEST_F(CwriteTest, SmallWritesKeepPlannerStatistics) {
    auto config = testConfig();
    config.segmentSizeLog2 = 6; // 64 rows per segment: several segments, zone maps prune
    Database db(dir_.string(), config);
    Connection c(&db);
    auto& storage = db.impl().storage();
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, s STRING, d DOUBLE, PRIMARY KEY(id))");
    run(c, "CREATE NODE TABLE U(id INT64, x INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 199) AS i CREATE (:T {id: i, v: i % 50, s: 'k' + CAST(i % 13 AS STRING), d: i * 0.5})");
    run(c, "UNWIND range(0, 9) AS i CREATE (:U {id: i})");
    storage.mergeDelta();
    // Plans that read the statistics of v, s, d (ranges, NULLs) and the distinct values of v.
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v > 40 AND t.s < 'k5' AND t.d < 50.0 RETURN count(*)"), "9");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v = 7 RETURN count(*)"), "4");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.s IS NULL RETURN count(*)"), "0");
    EXPECT_EQ(rows(c, "MATCH (u:U) WHERE u.x IS NOT NULL RETURN u.id"), ""); // every x NULL: pruned
    const auto before = storage::statisticsPasses();
    run(c, "CREATE (:T {id: 1000, v: 77, s: 'zz', d: 1000000.0})"); // CPU path: appended to the tail
    run(c, "MATCH (t:T {id: 3}) SET t.v = -5, t.s = NULL");          // CPU path: an update
    run(c, "MATCH (u:U {id: 4}) SET u.x = 9");                        // the first value of an all-NULL column
    storage.mergeDelta();
    // New statements, planned again, over the same columns.
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v > 60 RETURN t.id"), "1000");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v < 0 RETURN t.id, t.v"), "3|-5");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.s IS NULL RETURN t.id"), "3");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.d > 1000.0 RETURN t.id"), "1000");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v = 8 RETURN count(*)"), "4");
    EXPECT_EQ(rows(c, "MATCH (u:U) WHERE u.x IS NOT NULL RETURN u.id"), "4");
    EXPECT_EQ(rows(c, "MATCH (u:U) WHERE u.x > 5 RETURN u.id"), "4");
    EXPECT_EQ(storage::statisticsPasses(), before) << "a small write made planning recompute statistics";
    // Deletes and updates that move the bounds back: results stay right.
    run(c, "MATCH (t:T {id: 1000}) DELETE t");
    run(c, "MATCH (t:T {id: 3}) SET t.v = 3, t.s = 'k3'");
    storage.mergeDelta();
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v > 60 RETURN t.id"), "");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v < 0 RETURN t.id"), "");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.s IS NULL RETURN t.id"), "");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v = 3 RETURN count(*)"), "4");
    // A GPU-path write of many rows: the estimates are recomputed once the rows changed reach the table's.
    run(c, "UNWIND range(2000, 2399) AS i CREATE (:T {id: i, v: 500, s: 'q', d: 0.0})");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v >= 500 RETURN count(*)"), "400");
    EXPECT_GT(storage::statisticsPasses(), before);
}

// Review of KERN-O11: CALL functions show the data's statistics, not the bounds small writes fold in.
TEST_F(CwriteTest, StatisticsFunctionsStayExactAfterSmallWrites) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    auto& storage = db.impl().storage();
    run(c, "CREATE NODE TABLE T(a INT64, s STRING, v INT64, PRIMARY KEY(a))");
    run(c, "CREATE REL TABLE R(FROM T TO T, since INT64)");
    run(c, "CREATE (:T {a: 1, s: 'x', v: 1})"); // separate statements: two appends on the CPU path
    run(c, "CREATE (:T {a: 2, s: 'x', v: 100})");
    storage.mergeDelta();
    EXPECT_EQ(rows(c, "CALL stats_info('T') RETURN cardinality, a_distinct_count, s_distinct_count"), "2|2|1");
    const std::string maxV = "CALL storage_info('T') WHERE column_name = 'v' RETURN max";
    EXPECT_EQ(rows(c, maxV), "100");
    run(c, "MATCH (t:T {a: 2}) SET t.v = 5"); // narrows the max
    storage.mergeDelta();
    EXPECT_EQ(rows(c, maxV), "5");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v > 50 RETURN count(*)"), "0");
    run(c, "MATCH (a:T {a: 1}), (b:T {a: 2}) CREATE (a)-[:R {since: 7}]->(b)");
    run(c, "MATCH (a:T {a: 2}), (b:T {a: 1}) CREATE (a)-[:R]->(b)");
    storage.mergeDelta();
    const std::string nulls = "CALL stats_info('R') WHERE `column name` = 'since' RETURN `null count`";
    EXPECT_EQ(rows(c, nulls), "1");
    run(c, "MATCH (:T {a: 2})-[r:R]->(:T {a: 1}) SET r.since = 3");
    storage.mergeDelta();
    EXPECT_EQ(rows(c, nulls), "0");
}

// EE-35 with the CPU write path: on a lost GPU context nothing waits forever. The context is marked lost by a
// test hook (no fault on the shared GPU); a merge hook that blocks stands for a CUDA call that never returns.
TEST_F(CwriteTest, LostContextDoesNotBlockClosing) {
    struct Restore {
        ~Restore() { gpu::injectContextLoss(false); }
    } restore;
    using Clock = std::chrono::steady_clock;
    const auto secondsSince = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    // 1. The merge thread is idle: no merge attempts on the lost context, statements fail at once, closing is quick.
    {
        auto db = std::make_unique<Database>((dir_ / "a").string(), testConfig());
        auto connection = std::make_unique<Connection>(db.get());
        auto& c = *connection;
        run(c, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
        run(c, "CALL delta_merge_interval_ms = 1");
        run(c, "CALL force_checkpoint_on_close = false");
        // The merge thread works on the GPU once, so that it is one that must not end on a lost context.
        run(c, "CREATE (:T {id: 0})");
        for (int i = 0; i < 200 && db->impl().storage().delta()->stats().merges == 0; i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ASSERT_GE(db->impl().storage().delta()->stats().merges, 1u);
        std::atomic<int> attempts{0};
        db->impl().storage().setMergeHookForTests([&] { attempts++; });
        const auto parkedBefore = gpu::parkedThreads();
        gpu::injectContextLoss(true);
        // Not through a statement (they fail before they start): a commit straight into the delta.
        auto& storage = db->impl().storage();
        auto txn = storage.beginCpuWrite(storage.catalog());
        ASSERT_TRUE(txn);
        txn->insert(storage.catalog()->getTable("T").id, {Value(int64_t{1})});
        txn->commit();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        EXPECT_EQ(attempts.load(), 0) << "the merge thread worked on a lost context";
        EXPECT_NE(error(c, "MATCH (t:T) RETURN t.id").find("GPU context"), std::string::npos);
        EXPECT_THROW(storage.mergeDelta(), RuntimeException);
        EXPECT_EQ(attempts.load(), 0);
        connection.reset();
        const auto start = Clock::now();
        db.reset();
        EXPECT_LT(secondsSince(start), 1.5);
        // Its stream can never drain: the thread did not end (it would never finish exiting), it is parked, and
        // closing did not join it.
        EXPECT_EQ(gpu::parkedThreads(), parkedBefore + 1);
    }
    gpu::injectContextLoss(false);
    {
        Database db((dir_ / "a").string(), testConfig());
        Connection c(&db);
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN t.id"), "0\n1"); // the commits were in the WAL
    }
    // 2. The merge thread is stuck inside a merge when the context is lost: readers and closing do not wait for it.
    struct Stuck {
        std::mutex m;
        std::condition_variable cv;
        bool entered = false, release = false, left = false;
    };
    auto stuck = std::make_shared<Stuck>();
    {
        auto db = std::make_unique<Database>((dir_ / "b").string(), testConfig());
        auto connection = std::make_unique<Connection>(db.get());
        auto& c = *connection;
        run(c, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
        run(c, "CALL force_checkpoint_on_close = false");
        auto& storage = db->impl().storage();
        storage.setMergeHookForTests([stuck] {
            std::unique_lock lock(stuck->m);
            stuck->entered = true;
            stuck->cv.notify_all();
            stuck->cv.wait(lock, [&] { return stuck->release; });
            stuck->left = true;
            stuck->cv.notify_all();
            throw RuntimeException("CUDA error (simulated): the call failed after all");
        });
        run(c, "CREATE (:T {id: 2})"); // the merge thread takes it and blocks in the hook
        {
            std::unique_lock lock(stuck->m);
            ASSERT_TRUE(stuck->cv.wait_for(lock, std::chrono::seconds(20), [&] { return stuck->entered; }));
        }
        gpu::injectContextLoss(true);
        auto start = Clock::now();
        EXPECT_THROW(storage.mergeDelta(), RuntimeException); // does not wait for the stuck merge
        EXPECT_NE(error(c, "MATCH (t:T) RETURN t.id").find("GPU context"), std::string::npos);
        EXPECT_LT(secondsSince(start), 1.0);
        connection.reset();
        start = Clock::now();
        db.reset(); // gives the thread 2 s, then goes on without it
        EXPECT_LT(secondsSince(start), 10.0);
        EXPECT_GE(secondsSince(start), 1.5);
    }
    {
        // The stuck call fails at last: the abandoned thread ends without the manager.
        std::unique_lock lock(stuck->m);
        stuck->release = true;
        stuck->cv.notify_all();
        ASSERT_TRUE(stuck->cv.wait_for(lock, std::chrono::seconds(20), [&] { return stuck->left; }));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    gpu::injectContextLoss(false);
    Database db((dir_ / "b").string(), testConfig());
    Connection c(&db);
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN t.id"), "2");
}

// Review 3, C-H1 (CW15): a client thread that ran a statement can be joined after the context is lost. It was
// parked at its exit (CW9), so the join never returned. The loss is injected: CUDA stays healthy, and once the loss
// is taken back the process works as before, which shows that ending a thread without the runtime's per-thread
// clean-up leaves the process usable.
TEST_F(CwriteTest, ClientThreadEndsAfterContextLoss) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 99) AS i CREATE (:T {id: i, v: i})");
    const auto ended = gpu::threadsEndedWithoutCleanup();
    const auto parked = gpu::parkedThreads();
    std::mutex m;
    std::condition_variable cv;
    bool ran = false, go = false;
    // A plain pthread: it is joined with a deadline, which std::thread cannot do.
    std::function<void()> body = [&] {
        {
            Connection w(&db);
            EXPECT_EQ(rows(w, "MATCH (t:T) WHERE t.v > 10 RETURN count(*)"), "89"); // on the GPU, on this thread
            run(w, "MATCH (t:T {id: 1}) SET t.v = 100");
        }
        std::unique_lock lock(m);
        ran = true;
        cv.notify_all();
        cv.wait(lock, [&] { return go; });
    };
    pthread_t worker{};
    ASSERT_EQ(pthread_create(&worker, nullptr, [](void* f) -> void* {
        (*static_cast<std::function<void()>*>(f))();
        return nullptr;
    }, &body), 0);
    {
        std::unique_lock lock(m);
        cv.wait(lock, [&] { return ran; });
    }
    gpu::injectContextLoss(true);
    {
        std::lock_guard lock(m);
        go = true;
    }
    cv.notify_all();
    timespec deadline{};
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 10;
    const int rc = pthread_timedjoin_np(worker, nullptr, &deadline);
    EXPECT_NE(error(c, "MATCH (t:T) RETURN count(*)").find("The GPU context of this process was lost"), std::string::npos);
    gpu::injectContextLoss(false);
    ASSERT_EQ(rc, 0) << "the join of a client thread did not return after the context loss";
    EXPECT_EQ(gpu::threadsEndedWithoutCleanup(), ended + 1);
    EXPECT_EQ(gpu::parkedThreads(), parked);
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 1}) RETURN t.v"), "100");
    run(c, "MATCH (t:T) WHERE t.id < 5 SET t.v = t.v + 1");
    EXPECT_EQ(rows(c, "MATCH (t:T) WHERE t.v > 10 RETURN count(*)"), "90");
}

// CW-05: a host point lookup is far below a GPU round trip.
TEST_F(CwriteTest, HostLookupLatency) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    for (int i = 0; i < 100; i++) {
        run(c, "CREATE (:T {id: " + std::to_string(i) + ", v: 0})");
    }
    auto& storage = db.impl().storage();
    auto txn = storage.beginCpuWrite(storage.catalog());
    ASSERT_TRUE(txn);
    const auto table = storage.catalog()->getTable("T").id;
    txn->lookupKey(table, Value(int64_t{5})); // loads the index
    const auto start = std::chrono::steady_clock::now();
    constexpr int n = 10000;
    size_t found = 0;
    for (int i = 0; i < n; i++) {
        found += txn->lookupKey(table, Value(static_cast<int64_t>(i % 150))).has_value();
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / n;
    txn->rollback();
    EXPECT_EQ(found, 66u * 100 + 100); // 66 full periods of 150 ids (100 hits each), then ids 0..99
    EXPECT_LT(us, 3.5) << "a host lookup took " << us << " us; a GPU round trip is 3.5 us idle";
    GTEST_LOG_(INFO) << "host primary-key lookup: " << us << " us";
}

// KERN-B8 / KERN-F8: auto-commit writes from several connections on one row and one table all succeed. A CPU-path
// write that loses a write conflict runs again after a backoff; a GPU-path write waits for the writer
// (write_wait_timeout) instead of failing with "Only one write transaction". Before, 15-30% failed.
TEST_F(CwriteTest, ConcurrentAutoCommitWritesRetry) {
    Database db(dir_.string(), testConfig());
    {
        Connection c(&db);
        run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
        run(c, "CREATE (:T {id: 0, v: 0})");
    }
    constexpr int CONNECTIONS = 6, INCREMENTS = 12, INSERTS = 4;
    std::atomic<int> failures{0};
    std::mutex errorsMutex;
    std::string firstError;
    std::vector<std::thread> threads;
    for (int k = 0; k < CONNECTIONS; k++) {
        threads.emplace_back([&, k] {
            Connection c(&db);
            c.query("CALL write_wait_timeout = 30000"); // a slow shared GPU must not make the test flaky
            if (k % 2 == 1) {
                c.query("CALL cpu_write_threshold = 0"); // every write of this one on the GPU path
            }
            auto one = [&](const std::string& text) {
                auto r = c.query(text);
                if (!r->isSuccess()) {
                    failures++;
                    std::lock_guard lock(errorsMutex);
                    if (firstError.empty()) {
                        firstError = text + ": " + r->getErrorMessage();
                    }
                }
            };
            for (int i = 0; i < INCREMENTS; i++) {
                one("MATCH (t:T {id: 0}) SET t.v = t.v + 1");
                if (i < INSERTS) {
                    one("CREATE (:T {id: " + std::to_string(1 + k * INSERTS + i) + ", v: 0})");
                }
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    EXPECT_EQ(failures.load(), 0) << firstError;
    Connection c(&db);
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 0}) RETURN t.v"), std::to_string(CONNECTIONS * INCREMENTS));
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), std::to_string(1 + CONNECTIONS * INSERTS));
}

// G-8 / KERN-B8: an explicit write transaction idle past idle_in_transaction_timeout is rolled back by the writer
// waiting for it; its connection's next statement fails with a clear error and its writes are gone. Without a
// waiter, its own next statement after the timeout finds it expired.
TEST_F(CwriteTest, IdleWriteTransactionIsRolledBack) {
    Database db(dir_.string(), testConfig());
    Connection a(&db), b(&db);
    run(a, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(a, "CALL idle_in_transaction_timeout = 300"); // for the database
    run(a, "BEGIN TRANSACTION");
    run(a, "CREATE (:T {id: 100, v: 1})");
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(error(b, "CREATE (:T {id: 101, v: 1})"), ""); // waits for the writer, which times out
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    EXPECT_GE(ms, 250.0);
    EXPECT_LT(ms, 4000.0);
    EXPECT_NE(error(a, "MATCH (t:T) RETURN count(*)").find("idle_in_transaction_timeout"), std::string::npos);
    EXPECT_EQ(rows(a, "MATCH (t:T) RETURN t.id"), "101"); // a is out of its transaction; id 100 is gone
    EXPECT_NE(error(a, "COMMIT").find("No active transaction"), std::string::npos);
    // No waiter: the connection's own next statement after the timeout.
    run(a, "BEGIN TRANSACTION");
    run(a, "CREATE (:T {id: 102, v: 1})");
    std::this_thread::sleep_for(std::chrono::milliseconds(450));
    EXPECT_NE(error(a, "CREATE (:T {id: 103, v: 1})").find("idle_in_transaction_timeout"), std::string::npos);
    // ROLLBACK after the timeout asks for what already happened: it succeeds; COMMIT (above) reports it.
    run(a, "BEGIN TRANSACTION");
    run(a, "CREATE (:T {id: 104, v: 1})");
    std::this_thread::sleep_for(std::chrono::milliseconds(450));
    EXPECT_EQ(error(a, "ROLLBACK"), "");
    EXPECT_NE(error(a, "ROLLBACK").find("No active transaction"), std::string::npos);
    // A busy transaction is not idle: statements within the timeout keep it alive past it.
    run(a, "BEGIN TRANSACTION");
    for (int i = 0; i < 4; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        run(a, "CREATE (:T {id: " + std::to_string(200 + i) + ", v: 1})");
    }
    run(a, "COMMIT");
    // An INT64_MAX timeout means never (it once overflowed into "already expired").
    run(a, "CALL idle_in_transaction_timeout = 9223372036854775807");
    run(a, "BEGIN TRANSACTION");
    run(a, "CREATE (:T {id: 300, v: 1})");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    run(a, "CREATE (:T {id: 301, v: 1})");
    run(a, "COMMIT");
    EXPECT_EQ(rows(b, "MATCH (t:T) RETURN count(*)"), "7");
}

// KERN-B8: inside or at the start of an explicit transaction the client still sees the conflict: BEGIN waits at
// most write_wait_timeout for the writer and fails with the same text, and nothing is retried for it. An
// auto-commit write gives up after the same bound, with the same text.
TEST_F(CwriteTest, ExplicitTransactionConflictStillFails) {
    Database db(dir_.string(), testConfig());
    Connection a(&db), b(&db);
    run(a, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(a, "CREATE (:T {id: 0, v: 0})");
    run(a, "BEGIN TRANSACTION");
    run(a, "MATCH (t:T {id: 0}) SET t.v = 1");
    run(b, "CALL write_wait_timeout = 200");
    auto start = std::chrono::steady_clock::now();
    EXPECT_NE(error(b, "BEGIN TRANSACTION").find("Only one write transaction"), std::string::npos);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    EXPECT_GE(ms, 150.0);
    EXPECT_LT(ms, 3000.0);
    start = std::chrono::steady_clock::now();
    EXPECT_NE(error(b, "MATCH (t:T {id: 0}) SET t.v = 2").find("Only one write transaction"), std::string::npos);
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    EXPECT_LT(ms, 3000.0);
    run(a, "COMMIT");
    EXPECT_EQ(rows(b, "MATCH (t:T) RETURN t.v"), "1");
}

// KERN-B1: a write of a few rows into a big chunk writes into the chunk's buffers instead of copying it, on the GPU
// path and in the merge of the CPU path. A reader whose snapshot predates the write (an open read transaction,
// AS OF SYSTEM TIME) still sees the old values, rebuilt from the new chunk; new snapshots see the new ones.
TEST_F(CwriteTest, SmallWritesDoNotCopyChunks) {
    Database db(dir_.string(), testConfig());
    Connection w(&db), r(&db), fresh(&db);
    run(w, "CALL delta_merge_interval_ms = 0"); // merges when a GPU statement needs them
    run(w, "CREATE NODE TABLE T(id INT64, v INT64, s STRING, d DOUBLE, PRIMARY KEY(id))");
    run(w, "CALL cpu_write_threshold = 0");
    run(w, "UNWIND range(0, 19999) AS i CREATE (:T {id: i, v: i, s: 'r'})");
    run(w, "CREATE (:T {id: 30000, v: 0, s: 'grow', d: 1.0})"); // gives the tail chunks spare capacity
    const std::string chunkBytes = std::to_string(20000 * 8);
    auto check = [&](const std::string& path, int64_t newId, int64_t updated) {
        SCOPED_TRACE(path);
        run(r, "BEGIN TRANSACTION READ ONLY");
        const auto before = rows(r, "MATCH (t:T) RETURN count(*), sum(t.v), count(t.d)");
        const auto row = "MATCH (t:T {id: " + std::to_string(updated) + "}) RETURN t.v, t.d";
        EXPECT_EQ(rows(r, row), std::to_string(updated) + "|");
        const auto stats = storage::chunkWriteStats();
        run(w, "CREATE (:T {id: " + std::to_string(newId) + ", v: 5, s: 'new', d: 2.5})");
        run(w, "MATCH (t:T {id: " + std::to_string(updated) + "}) SET t.v = -1, t.d = 0.5");
        // A new snapshot sees the writes (and on the CPU path its read merges them).
        EXPECT_EQ(rows(fresh, row), "-1|0.5");
        EXPECT_EQ(rows(fresh, "MATCH (t:T {id: " + std::to_string(newId) + "}) RETURN t.v, t.s, t.d"),
            "5|new|2.5");
        const auto after = storage::chunkWriteStats();
        // id, v, s, d appended; v and d updated: all in place, nothing copied.
        EXPECT_GE(after.inPlace - stats.inPlace, 6u);
        EXPECT_EQ(after.copiedBytes - stats.copiedBytes, 0u) << "a one-row write copied chunks";
        // The open transaction still reads its snapshot: rebuilt from the newer chunks.
        EXPECT_EQ(rows(r, "MATCH (t:T) RETURN count(*), sum(t.v), count(t.d)"), before);
        EXPECT_EQ(rows(r, row), std::to_string(updated) + "|");
        EXPECT_GT(storage::chunkWriteStats().rebuilds, after.rebuilds);
        run(r, "COMMIT");
        EXPECT_EQ(rows(r, row), "-1|0.5");
    };
    check("GPU path", 40000, 7);
    run(w, "CALL cpu_write_threshold = 64");
    check("CPU path", 40001, 8);
    EXPECT_EQ(rows(fresh, "MATCH (t:T) RETURN count(*), sum(t.v), count(t.d), count(t.s)"),
        "20003|199989993|5|20003");
    // A rolled-back GPU write took over the committed chunks' buffers: the committed rows read back unchanged, and
    // the next write starts from them.
    run(w, "CALL cpu_write_threshold = 0");
    run(w, "BEGIN TRANSACTION");
    run(w, "CREATE (:T {id: 40002, v: 100, s: 'gone'})");
    run(w, "MATCH (t:T {id: 9}) SET t.v = 1000, t.d = 9.5");
    run(w, "ROLLBACK");
    EXPECT_EQ(rows(fresh, "MATCH (t:T) RETURN count(*), sum(t.v), count(t.d), count(t.s)"),
        "20003|199989993|5|20003");
    EXPECT_EQ(rows(fresh, "MATCH (t:T {id: 9}) RETURN t.v, t.d"), "9|");
    run(w, "CREATE (:T {id: 40003, v: 1, s: 'after'})");
    run(w, "MATCH (t:T {id: 9}) SET t.v = 10");
    EXPECT_EQ(rows(fresh, "MATCH (t:T) WHERE t.id >= 40000 OR t.id = 9 RETURN t.id, t.v, t.s"),
        "40000|5|new\n40001|5|new\n40003|1|after\n9|10|r");

    // AS OF SYSTEM TIME on a system-versioned table, after in-place writes to its main chunks.
    run(w, "CALL cpu_write_threshold = 0");
    run(w, "CREATE NODE TABLE V(id INT64, x INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run(w, "UNWIND range(0, 1999) AS i CREATE (:V {id: i, x: i})");
    run(w, "CREATE (:V {id: 5000, x: 0})");
    const auto at = std::to_string(db.impl().storage().lastCommitTs());
    run(w, "MATCH (n:V {id: 3}) SET n.x = 33");
    run(w, "CREATE (:V {id: 5001, x: 1})");
    EXPECT_EQ(rows(fresh, "MATCH (n:V {id: 3}) RETURN n.x"), "33");
    EXPECT_EQ(rows(fresh, "MATCH (n:V {id: 3}) AS OF SYSTEM TIME " + at + " RETURN n.x"), "3");
    EXPECT_EQ(rows(fresh, "MATCH (n:V) AS OF SYSTEM TIME " + at + " RETURN count(*), sum(n.x)"), "2001|1999000");
}

// KERN-B1 review: chains of hand-overs. A reader open across several in-place writes (the same offset twice,
// another offset, an append) rebuilds its rows by applying the undos in order, also when the newer chunks were
// evicted first. During 1000 one-row updates the chain is cut every MAX_HANDOVER_CHAIN writes (a copy), so an
// old snapshot keeps at most that many newer chunks and undos alive; releasing it does not recurse through them.
TEST_F(CwriteTest, HandOverChainsStayBounded) {
    Database db(dir_.string(), testConfig());
    Connection w(&db), r(&db), fresh(&db);
    auto& buffers = db.impl().storage().bufferManager();
    run(w, "CALL delta_merge_interval_ms = 0");
    run(w, "CALL cpu_write_threshold = 0");
    run(w, "CREATE NODE TABLE T(id INT64, v INT64, d DOUBLE, PRIMARY KEY(id))");
    run(w, "UNWIND range(0, 1999) AS i CREATE (:T {id: i, v: i})");
    run(w, "CREATE (:T {id: 5000, v: 0, d: 1.5})"); // gives the tail chunks spare capacity
    const std::string some = "MATCH (t:T) WHERE t.id < 3 OR t.id >= 5000 RETURN t.id, t.v, t.d";
    const std::string before = "0|0|\n1|1|\n2|2|\n5000|0|1.5";
    const std::string after = "0|0|\n1|20|0.5\n2|30|2.5\n5000|0|1.5\n5001|40|3.5";
    run(r, "BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(rows(r, some), before);
    const auto s0 = storage::chunkWriteStats();
    run(w, "MATCH (t:T {id: 1}) SET t.v = 10, t.d = 0.5");
    run(w, "MATCH (t:T {id: 1}) SET t.v = 20");
    run(w, "MATCH (t:T {id: 2}) SET t.v = 30, t.d = 2.5");
    run(w, "CREATE (:T {id: 5001, v: 40, d: 3.5})");
    EXPECT_GE(storage::chunkWriteStats().inPlace - s0.inPlace, 8u);
    EXPECT_GT(buffers.stats().undoBytes, 0u);
    buffers.shrinkTo(0); // the newer chunks leave the GPU before the reader rebuilds from them
    EXPECT_EQ(rows(r, some), before);
    EXPECT_EQ(rows(r, "MATCH (t:T) RETURN count(*), sum(t.v), count(t.d)"), "2001|1999000|1");
    EXPECT_EQ(rows(fresh, some), after);
    run(r, "COMMIT");
    EXPECT_EQ(rows(r, some), after);

    run(r, "BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(rows(r, "MATCH (t:T {id: 7}) RETURN t.v"), "7");
    const auto s1 = storage::chunkWriteStats();
    constexpr int UPDATES = 1000;
    for (int i = 0; i < UPDATES; i++) {
        run(w, "MATCH (t:T {id: 7}) SET t.v = " + std::to_string(100 + i));
    }
    const auto s2 = storage::chunkWriteStats();
    EXPECT_GE(s2.copied - s1.copied, static_cast<uint64_t>(UPDATES / (storage::MAX_HANDOVER_CHAIN + 1)));
    EXPECT_GE(s2.inPlace - s1.inPlace, static_cast<uint64_t>(UPDATES / 2));
    EXPECT_LT(buffers.stats().undoBytes, uint64_t{1} << 16) << "undos of a long chain kept alive";
    EXPECT_EQ(rows(r, "MATCH (t:T {id: 7}) RETURN t.v"), "7");
    EXPECT_EQ(rows(r, "MATCH (t:T) RETURN count(*), sum(t.v)"), "2002|1999087");
    EXPECT_EQ(rows(fresh, "MATCH (t:T {id: 7}) RETURN t.v"), std::to_string(100 + UPDATES - 1));
    run(r, "COMMIT");
    EXPECT_EQ(rows(r, "MATCH (t:T) RETURN count(*), sum(t.v)"),
        "2002|" + std::to_string(1999087 - 7 + 100 + UPDATES - 1));
}

// KERN-B1 review: the same row written twice before one in-place scatter (twice in one statement on the GPU path;
// two CPU commits folded by one merge): new snapshots see the last value, an old snapshot the original one.
TEST_F(CwriteTest, SameRowWrittenTwiceInPlace) {
    Database db(dir_.string(), testConfig());
    Connection w(&db), r(&db), fresh(&db);
    run(w, "CALL delta_merge_interval_ms = 0");
    run(w, "CALL cpu_write_threshold = 0");
    run(w, "CREATE NODE TABLE T(id INT64, v INT64, d DOUBLE, PRIMARY KEY(id))");
    run(w, "UNWIND range(0, 1999) AS i CREATE (:T {id: i, v: i})");
    run(w, "CREATE (:T {id: 5000, v: 0, d: 1.5})");
    run(r, "BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(rows(r, "MATCH (t:T {id: 4}) RETURN t.v, t.d"), "4|");
    const auto s0 = storage::chunkWriteStats();
    run(w, "MATCH (t:T {id: 4}) UNWIND [1, 2] AS i SET t.v = 10 + i, t.d = i + 0.5");
    EXPECT_GE(storage::chunkWriteStats().inPlace - s0.inPlace, 2u);
    EXPECT_EQ(rows(fresh, "MATCH (t:T {id: 4}) RETURN t.v, t.d"), "12|2.5");
    EXPECT_EQ(rows(r, "MATCH (t:T {id: 4}) RETURN t.v, t.d"), "4|");
    run(r, "COMMIT");

    run(w, "CALL cpu_write_threshold = 64");
    run(r, "BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(rows(r, "MATCH (t:T {id: 5}) RETURN t.v, t.d"), "5|");
    const auto s1 = storage::chunkWriteStats();
    run(w, "MATCH (t:T {id: 5}) SET t.v = 21, t.d = 0.5");
    run(w, "MATCH (t:T {id: 5}) SET t.v = 22, t.d = NULL");
    run(w, "MATCH (t:T {id: 5}) SET t.v = 23");
    EXPECT_EQ(rows(fresh, "MATCH (t:T {id: 5}) RETURN t.v, t.d"), "23|"); // merges the three commits
    EXPECT_GE(storage::chunkWriteStats().inPlace - s1.inPlace, 1u);
    EXPECT_EQ(rows(r, "MATCH (t:T {id: 5}) RETURN t.v, t.d"), "5|");
    EXPECT_EQ(rows(r, "MATCH (t:T) RETURN sum(t.v), count(t.d)"), "1999008|2");
    run(r, "COMMIT");
    EXPECT_EQ(rows(r, "MATCH (t:T) RETURN sum(t.v), count(t.d)"), "1999026|2");
}

} // namespace
