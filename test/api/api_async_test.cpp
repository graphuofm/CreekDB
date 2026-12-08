// AP-16 (async calls, connection pool) and AP-17 (progress and cancel callbacks).
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <future>
#include <mutex>
#include <set>
#include <thread>

#include "creekdb/diagnostics.h"
#include "creekdb/creekdb.h"
#include "test_util.h"

using namespace creekdb;
using apitest::config;
using apitest::contains;
using apitest::error;
using apitest::rows;
using apitest::TempDir;

namespace {

using Clock = std::chrono::steady_clock;
using ResultFuture = std::future<std::unique_ptr<QueryResult>>;

// Far too long to finish while a test waits: 3000^3 rows, a cross product that is streamed.
const char* LONG_QUERY = "MATCH (a:Big), (b:Big), (c:Big) RETURN sum(a.id + b.id + c.id) AS s";

void createBigTable(Connection& c, const std::string& directory) {
    const std::string file = directory + "/big.csv";
    {
        std::ofstream out(file);
        for (int i = 0; i < 3000; i++) {
            out << i << "\n";
        }
    }
    rows(c, "CREATE NODE TABLE Big(id INT64 PRIMARY KEY)");
    rows(c, "COPY Big FROM '" + file + "' (HEADER = false)");
    EXPECT_EQ(rows(c, "MATCH (b:Big) RETURN count(*)"), "3000");
}

double msSince(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Waits with a bound, so that a hang is a failure instead of a stuck test.
std::unique_ptr<QueryResult> waitResult(ResultFuture& future) {
    if (future.wait_for(std::chrono::seconds(120)) != std::future_status::ready) {
        ADD_FAILURE() << "the query did not finish within two minutes";
        std::abort(); // the threads of the test are stuck in the query
    }
    return future.get();
}

// A query that really runs when its first progress call arrives.
class RunningSignal {
public:
    bool operator()(const QueryProgress&) {
        {
            std::lock_guard lock(mutex_);
            running_ = true;
        }
        changed_.notify_all();
        return true;
    }
    bool wait() {
        std::unique_lock lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(60), [&] { return running_; });
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool running_ = false;
};

} // namespace

// ---- AP-16: async calls of one connection

TEST(ApiAsync, FuturesInOrderOfTheCalls) {
    Database db(":memory:", config());
    Connection c(&db);
    auto create = c.queryAsync("CREATE NODE TABLE T(id INT64 PRIMARY KEY)");
    std::vector<ResultFuture> inserts;
    for (int i = 0; i < 20; i++) {
        inserts.push_back(c.queryAsync("CREATE (:T {id: " + std::to_string(i) + "})"));
    }
    auto count = c.queryAsync("MATCH (t:T) RETURN count(*) AS n, sum(t.id) AS s");
    // A synchronous call on the connection takes its turn behind them.
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), "20");
    EXPECT_TRUE(waitResult(create)->isSuccess());
    for (auto& insert : inserts) {
        auto r = waitResult(insert);
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
    }
    // The values are read on this thread, a query ran them on another.
    auto r = waitResult(count);
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->getValue(0, 0).get<int64_t>(), 20);
    EXPECT_EQ(r->getValue(0, 1).get<int64_t>(), 190);
}

TEST(ApiAsync, ErrorsArriveInTheResult) {
    Database db(":memory:", config());
    Connection c(&db);
    auto syntax = c.queryAsync("THIS IS NOT CYPHER");
    auto scope = c.queryAsync("RETURN nope");
    auto fine = c.queryAsync("RETURN 1 AS x");
    auto first = waitResult(syntax);
    EXPECT_FALSE(first->isSuccess());
    auto second = waitResult(scope);
    EXPECT_FALSE(second->isSuccess());
    EXPECT_TRUE(contains(second->getErrorMessage(), "nope")) << second->getErrorMessage();
    EXPECT_EQ(waitResult(fine)->toString(), "1");
}

TEST(ApiAsync, PreparedStatementsAndBatches) {
    Database db(":memory:", config());
    Connection c(&db);
    rows(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY, name STRING)");
    rows(c, "CREATE (:T {id: 1, name: 'one'}); CREATE (:T {id: 2, name: 'two'})");
    auto statement = c.prepare("MATCH (t:T) WHERE t.id = $id RETURN t.name");
    ASSERT_TRUE(statement->isSuccess()) << statement->getErrorMessage();
    auto one = c.executeAsync(statement.get(), {{"id", Value(int64_t{2})}});
    auto batch = c.executeBatchAsync(statement.get(), {{{"id", Value(int64_t{2})}}, {{"id", Value(int64_t{1})}}});
    EXPECT_EQ(waitResult(one)->toString(), "two");
    EXPECT_EQ(waitResult(batch)->toString(), "0|two\n1|one");
}

TEST(ApiAsync, InterruptStopsTheRunningCallAndTheQueuedOnes) {
    TempDir dir("interrupt");
    Database db(":memory:", config());
    Connection c(&db);
    createBigTable(c, dir.path);
    RunningSignal signal;
    c.setProgressHandler(std::ref(signal));
    const auto start = Clock::now();
    auto running = c.queryAsync(LONG_QUERY);
    auto queued = c.queryAsync("RETURN 1");
    ASSERT_TRUE(signal.wait());
    c.interrupt();
    auto stopped = waitResult(running);
    EXPECT_FALSE(stopped->isSuccess());
    EXPECT_TRUE(contains(stopped->getErrorMessage(), "interrupted")) << stopped->getErrorMessage();
    auto notStarted = waitResult(queued);
    EXPECT_FALSE(notStarted->isSuccess());
    EXPECT_TRUE(contains(notStarted->getErrorMessage(), "interrupted")) << notStarted->getErrorMessage();
    EXPECT_LT(msSince(start), 60000);
    // A call made after the interrupt runs, of every kind.
    auto after = c.queryAsync("RETURN 2");
    EXPECT_EQ(waitResult(after)->toString(), "2");
    EXPECT_EQ(rows(c, "RETURN 3"), "3");
    auto statement = c.prepare("RETURN $x AS x");
    ASSERT_TRUE(statement->isSuccess());
    EXPECT_EQ(c.execute(statement.get(), {{"x", Value(int64_t{4})}})->toString(), "4");
    auto executed = c.executeAsync(statement.get(), {{"x", Value(int64_t{5})}});
    EXPECT_EQ(waitResult(executed)->toString(), "5");
    EXPECT_EQ(c.executeBatch(statement.get(), {{{"x", Value(int64_t{6})}}})->toString(), "0|6");
}

// An interrupt with nothing running stops nothing later.
TEST(ApiAsync, InterruptWithNothingRunningReachesNothing) {
    Database db(":memory:", config());
    Connection c(&db);
    c.interrupt();
    EXPECT_EQ(rows(c, "RETURN 1"), "1");
    auto statement = c.prepare("RETURN $x AS x");
    c.interrupt();
    EXPECT_EQ(c.execute(statement.get(), {{"x", Value(int64_t{2})}})->toString(), "2");
    c.interrupt();
    EXPECT_EQ(c.executeBatch(statement.get(), {{{"x", Value(int64_t{3})}}})->toString(), "0|3");
    // An async call asked for before the interrupt is in its reach, one asked for after is not.
    auto before = c.queryAsync("RETURN 4");
    c.interrupt();
    auto r = waitResult(before);
    if (!r->isSuccess()) {
        EXPECT_TRUE(contains(r->getErrorMessage(), "interrupted")) << r->getErrorMessage();
    }
    auto later = c.queryAsync("RETURN 5");
    EXPECT_EQ(waitResult(later)->toString(), "5");
}

TEST(ApiAsync, ClosingTheConnectionEndsItsCalls) {
    TempDir dir("close");
    Database db(":memory:", config());
    ResultFuture running, queued;
    {
        Connection c(&db);
        createBigTable(c, dir.path);
        RunningSignal signal;
        c.setProgressHandler(std::ref(signal));
        running = c.queryAsync(LONG_QUERY);
        queued = c.queryAsync("RETURN 1");
        ASSERT_TRUE(signal.wait());
    }
    EXPECT_FALSE(waitResult(running)->isSuccess());
    auto notStarted = waitResult(queued);
    EXPECT_FALSE(notStarted->isSuccess());
    Connection other(&db);
    EXPECT_EQ(rows(other, "MATCH (b:Big) RETURN count(*)"), "3000");
}

// ---- AP-16: connection pool

TEST(ApiPool, RunsOnSeveralConnectionsAtOnce) {
    // A host function is a CPU fallback, on purpose here: not for the shared ledger of ctest.
    TempDir ledger("poolledger");
    setIssueLedgerPath(ledger.path + "/issues.jsonl");
    Database db(":memory:", config());
    // Each call waits inside the query until all three are inside: with less than three running at
    // once this returns -1 instead of 1.
    std::mutex mutex;
    std::condition_variable everyone;
    int inside = 0;
    {
        Connection c(&db);
        c.createScalarFunction(
            "all_three_inside", {TypeID::INT64}, TypeID::INT64,
            [&](const std::vector<Value>&) {
                std::unique_lock lock(mutex);
                inside++;
                everyone.notify_all();
                const bool all = everyone.wait_for(lock, std::chrono::seconds(30), [&] { return inside >= 3; });
                return Value(int64_t{all ? 1 : -1});
            });
    }
    ConnectionPool pool(&db, 3);
    EXPECT_EQ(pool.size(), 3u);
    EXPECT_EQ(pool.available(), 3u);
    std::vector<ResultFuture> futures;
    for (int i = 0; i < 3; i++) {
        futures.push_back(pool.queryAsync("UNWIND [" + std::to_string(i) + "] AS x RETURN all_three_inside(x) AS r"));
    }
    for (auto& future : futures) {
        auto r = waitResult(future);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        EXPECT_EQ(r->toString(), "1");
    }
    // A connection is back in the pool by the time its future is ready.
    EXPECT_EQ(pool.available(), 3u);
    EXPECT_EQ(pool.waiting(), 0u);
    setIssueLedgerPath("");
}

static std::string setting(Connection& c, const std::string& name) {
    return c.query("CALL current_setting('" + name + "') RETURN *")->toString();
}

// G-3 (review of 2026-11-17): what a lease sets is gone when it goes back. Settings of the database or the
// process cannot be "gone", so a lease cannot change them; a connection of the program's own can, and every
// connection then reads the value that is in force.
TEST(ApiPool, LeaseCannotChangeDatabaseSettings) {
    Database db(":memory:", config());
    Connection own(&db);
    const auto all = [](Connection& c) {
        std::string out;
        for (const char* name : {"auto_checkpoint", "checkpoint_threshold", "threads", "log_level", "gpu_memory_limit"}) {
            out += setting(c, name) + "|";
        }
        return out;
    };
    const auto before = all(own);
    ConnectionPool pool(&db, 2);
    {
        auto lease = pool.acquire();
        for (const char* statement : {"CALL log_level = 'off'", "CALL gpu_memory_limit = 4096", "CALL threads = 1",
                 "CALL auto_checkpoint = false", "CALL checkpoint_threshold = 9000000000000000000",
                 "CALL force_checkpoint_on_close = false", "CALL spill_to_disk = false", "CALL delta_merge_interval_ms = 0",
                 "CALL delta_max_unmerged_rows = 1", "CALL cpu_write_index_rows = 0",
                 "CALL gpu_max_concurrent_queries = 1000000"}) {
            auto r = lease->query(statement);
            EXPECT_FALSE(r->isSuccess()) << statement;
            EXPECT_NE(r->getErrorMessage().find("belongs to the database"), std::string::npos) << r->getErrorMessage();
        }
        // Session settings are the lease's to change, and do not outlive it.
        EXPECT_TRUE(lease->query("CALL timeout = 1234")->isSuccess());
        EXPECT_EQ(setting(*lease, "timeout"), "1234");
    }
    {
        auto lease = pool.acquire();
        EXPECT_EQ(setting(*lease, "timeout"), "0");
        EXPECT_FALSE(lease->query("CALL auto_checkpoint = false")->isSuccess()); // also after a reset
    }
    EXPECT_EQ(all(own), before);
    // A connection of the program's own changes the database, and no connection reads a stale value.
    Connection other(&db);
    rows(own, "CALL auto_checkpoint = false");
    rows(own, "CALL gpu_memory_limit = 123456789");
    EXPECT_EQ(setting(other, "auto_checkpoint"), "false");
    EXPECT_EQ(setting(other, "gpu_memory_limit"), "123456789");
    EXPECT_EQ(setting(*pool.acquire(), "auto_checkpoint"), "false");
    rows(own, "CALL auto_checkpoint = true");
    rows(own, "CALL gpu_memory_limit = 0");
}

// G-17: gpu_max_concurrent_queries is the process's limit. Every statement of every session used to write its
// own session's value over it, so any session running a query undid what another had set.
TEST(ApiPool, MaxConcurrentQueriesIsNotOverwrittenByOtherSessions) {
    Database db(":memory:", config());
    Connection a(&db), b(&db);
    rows(a, "CALL gpu_max_concurrent_queries = 3");
    rows(b, "UNWIND [1, 2, 3] AS x RETURN sum(x)"); // a statement of a session that never set it
    EXPECT_EQ(setting(a, "gpu_max_concurrent_queries"), "3");
    EXPECT_EQ(setting(b, "gpu_max_concurrent_queries"), "3");
    Connection later(&db);
    rows(later, "RETURN 1");
    EXPECT_EQ(setting(later, "gpu_max_concurrent_queries"), "3");
    rows(a, "CALL gpu_max_concurrent_queries = 16");
    EXPECT_EQ(setting(b, "gpu_max_concurrent_queries"), "16");
}

TEST(ApiPool, MoreCallsThanConnectionsAllGetExactResults) {
    Database db(":memory:", config());
    Connection c(&db);
    rows(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY, v INT64)");
    for (int i = 0; i < 100; i++) {
        rows(c, "CREATE (:T {id: " + std::to_string(i) + ", v: " + std::to_string(i * i) + "})");
    }
    ConnectionPool pool(&db, 4);
    auto statement = c.prepare("MATCH (t:T) WHERE t.id = $id RETURN t.v");
    ASSERT_TRUE(statement->isSuccess());
    // Several threads call the pool at once, with plain queries and one shared prepared statement.
    std::vector<std::thread> threads;
    std::atomic<int> wrong{0};
    for (int t = 0; t < 4; t++) {
        threads.emplace_back([&, t] {
            std::vector<std::pair<ResultFuture, int64_t>> futures;
            for (int i = 0; i < 100; i++) {
                const int64_t id = (i * 7 + t) % 100;
                if (i % 2 == 0) {
                    futures.emplace_back(pool.executeAsync(statement.get(), {{"id", Value(id)}}), id * id);
                } else {
                    futures.emplace_back(pool.queryAsync("MATCH (t:T) WHERE t.id = " + std::to_string(id) + " RETURN t.v"), id * id);
                }
            }
            for (auto& [future, expected] : futures) {
                auto r = waitResult(future);
                if (!r->isSuccess() || r->getNumRows() != 1 || r->getValue(0, 0).get<int64_t>() != expected) {
                    wrong++;
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    EXPECT_EQ(wrong, 0);
    EXPECT_EQ(pool.available(), 4u);
    auto batch = pool.executeBatchAsync(statement.get(), {{{"id", Value(int64_t{3})}}, {{"id", Value(int64_t{4})}}});
    EXPECT_EQ(waitResult(batch)->toString(), "0|9\n1|16");
}

TEST(ApiPool, ReadersDuringWritesSeeCommittedCounts) {
    Database db(":memory:", config());
    {
        Connection c(&db);
        rows(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY)");
    }
    ConnectionPool pool(&db, 4);
    std::atomic<bool> done{false};
    std::thread writer([&] {
        auto lease = pool.acquire();
        for (int i = 0; i < 100; i++) {
            auto r = lease->query("CREATE (:T {id: " + std::to_string(i) + "})");
            EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
        done = true;
    });
    int64_t last = 0;
    while (!done) {
        auto future = pool.queryAsync("MATCH (t:T) RETURN count(*) AS n, count(DISTINCT t.id) AS d");
        auto r = waitResult(future);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        const auto n = r->getValue(0, 0).get<int64_t>();
        EXPECT_EQ(n, r->getValue(0, 1).get<int64_t>());
        EXPECT_GE(n, last); // commits only add rows
        last = n;
    }
    writer.join();
    auto future = pool.queryAsync("MATCH (t:T) RETURN count(*)");
    EXPECT_EQ(waitResult(future)->toString(), "100");
}

TEST(ApiPool, LeasesAreExclusiveAndWait) {
    Database db(":memory:", config());
    ConnectionPool pool(&db, 2);
    EXPECT_THROW(ConnectionPool(&db, 0), Exception);
    auto first = pool.acquire();
    auto second = pool.tryAcquire();
    ASSERT_TRUE(second.has_value());
    EXPECT_NE(first.get(), second->get());
    EXPECT_EQ(pool.available(), 0u);
    EXPECT_FALSE(pool.tryAcquire().has_value());
    const auto start = Clock::now();
    EXPECT_FALSE(pool.tryAcquire(std::chrono::milliseconds(50)).has_value());
    EXPECT_GE(msSince(start), 49);
    EXPECT_EQ(pool.waiting(), 0u);

    // A waiter gets the connection given back; moved leases stay one lease.
    std::promise<Connection*> got;
    std::thread waiter([&] {
        auto lease = pool.acquire();
        got.set_value(lease.get());
    });
    while (pool.waiting() == 0) {
        std::this_thread::yield();
    }
    Connection* const given = first.get();
    ConnectionPool::Lease moved = std::move(first);
    EXPECT_FALSE(first);
    EXPECT_EQ(moved.get(), given);
    moved.release();
    EXPECT_EQ(got.get_future().get(), given);
    waiter.join();

    // An async call needs a free connection, too.
    auto waits = pool.queryAsync("RETURN 7");
    EXPECT_EQ(waitResult(waits)->toString(), "7");
    second->release();
    EXPECT_EQ(pool.available(), 2u);
}

// What a client set on a lease does not reach the next one.
TEST(ApiPool, AConnectionGoesBackLikeNew) {
    Database db(":memory:", config());
    {
        Connection c(&db);
        rows(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY)");
    }
    ConnectionPool pool(&db, 1);
    Connection* same = nullptr;
    {
        auto lease = pool.acquire();
        same = lease.get();
        rows(*lease, "CALL timezone = 'Asia/Tokyo'");
        rows(*lease, "CALL var_length_extend_max_depth = 5");
        EXPECT_EQ(rows(*lease, "CALL current_setting('var_length_extend_max_depth') RETURN *"), "5");
        rows(*lease, "BEGIN TRANSACTION");
        rows(*lease, "CREATE (:T {id: 1})");
    }
    {
        auto lease = pool.acquire();
        EXPECT_EQ(lease.get(), same);
        EXPECT_EQ(rows(*lease, "CALL current_setting('var_length_extend_max_depth') RETURN *"), "30");
        EXPECT_EQ(rows(*lease, "CALL current_setting('timezone') RETURN *"), "UTC");
        EXPECT_EQ(rows(*lease, "MATCH (t:T) RETURN count(*)"), "0"); // rolled back
        rows(*lease, "BEGIN TRANSACTION"); // there is no transaction left open on it
        rows(*lease, "ROLLBACK");
    }
    // A pool's async call in the same way; it may also leave a transaction open.
    auto begin = pool.queryAsync("BEGIN TRANSACTION; CREATE (:T {id: 2})");
    EXPECT_TRUE(waitResult(begin)->isSuccess());
    auto count = pool.queryAsync("MATCH (t:T) RETURN count(*)");
    EXPECT_EQ(waitResult(count)->toString(), "0");
    // A lease given up with async calls still queued waits for them.
    {
        auto lease = pool.acquire();
        rows(*lease, "CREATE (:T {id: 3})");
        lease->queryAsync("CREATE (:T {id: 4})");
        lease->queryAsync("CREATE (:T {id: 5})");
    }
    auto after = pool.queryAsync("MATCH (t:T) RETURN count(*)");
    EXPECT_EQ(waitResult(after)->toString(), "3");
}

TEST(ApiPool, ClosingThePoolEndsItsCalls) {
    TempDir dir("poolclose");
    Database db(":memory:", config());
    {
        Connection c(&db);
        createBigTable(c, dir.path);
    }
    std::vector<ResultFuture> futures;
    const auto start = Clock::now();
    {
        ConnectionPool pool(&db, 2);
        for (int i = 0; i < 6; i++) {
            futures.push_back(pool.queryAsync(LONG_QUERY));
        }
        EXPECT_EQ(pool.waiting(), 4u);
        // Let them get going, then the pool goes away.
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    int failed = 0;
    for (auto& future : futures) {
        ASSERT_EQ(future.wait_for(std::chrono::seconds(0)), std::future_status::ready); // the destructor waited
        auto r = future.get();
        EXPECT_FALSE(r->isSuccess());
        EXPECT_TRUE(contains(r->getErrorMessage(), "interrupted")) << r->getErrorMessage();
        failed++;
    }
    EXPECT_EQ(failed, 6);
    EXPECT_LT(msSince(start), 60000);
    Connection c(&db);
    EXPECT_EQ(rows(c, "RETURN 1"), "1");
}

TEST(ApiPool, InterruptAllLeavesThePoolUsable) {
    TempDir dir("poolinterrupt");
    Database db(":memory:", config());
    {
        Connection c(&db);
        createBigTable(c, dir.path);
    }
    ConnectionPool pool(&db, 2);
    std::vector<ResultFuture> futures;
    for (int i = 0; i < 4; i++) {
        futures.push_back(pool.queryAsync(LONG_QUERY));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    pool.interruptAll();
    for (auto& future : futures) {
        auto r = waitResult(future);
        EXPECT_FALSE(r->isSuccess());
        EXPECT_TRUE(contains(r->getErrorMessage(), "interrupted")) << r->getErrorMessage();
    }
    EXPECT_EQ(pool.available(), 2u);
    auto after = pool.queryAsync("RETURN 1");
    EXPECT_EQ(waitResult(after)->toString(), "1");
}

// ---- AP-17

TEST(ApiProgress, HandlerSeesAPlanRunWithoutAnySetting) {
    Database db(":memory:", config());
    Connection c(&db);
    rows(c, "CREATE NODE TABLE P(id INT64 PRIMARY KEY, age INT64)");
    rows(c, "CREATE REL TABLE K(FROM P TO P)");
    for (int i = 0; i < 10; i++) {
        rows(c, "CREATE (:P {id: " + std::to_string(i) + ", age: " + std::to_string(i % 3) + "})");
    }
    rows(c, "MATCH (a:P), (b:P) WHERE a.id <> b.id CREATE (a)-[:K]->(b)");
    std::vector<QueryProgress> calls;
    c.setProgressHandler([&](const QueryProgress& p) {
        calls.push_back(p);
        return true;
    });
    EXPECT_EQ(rows(c, "MATCH (a:P)-[:K]->(b:P) RETURN a.age AS age, count(*) AS n ORDER BY age"), "0|36\n1|27\n2|27");
    ASSERT_GE(calls.size(), 2u);
    for (size_t i = 1; i < calls.size(); i++) {
        EXPECT_GE(calls[i].operatorsFinished, calls[i - 1].operatorsFinished);
        EXPECT_EQ(calls[i].operatorsTotal, calls[0].operatorsTotal);
        EXPECT_GE(calls[i].rowsProduced, calls[i - 1].rowsProduced);
        EXPECT_GE(calls[i].elapsedMs, calls[i - 1].elapsedMs);
    }
    EXPECT_GE(calls[0].operatorsTotal, 2u);
    EXPECT_EQ(calls.back().operatorsFinished, calls.back().operatorsTotal);
    EXPECT_GE(calls.back().rowsProduced, 90u); // the 90 rows of the join at least
    // Removing it stops the calls.
    c.setProgressHandler(nullptr);
    const size_t before = calls.size();
    rows(c, "MATCH (a:P) RETURN count(*)");
    EXPECT_EQ(calls.size(), before);
}

TEST(ApiProgress, CancelFromTheCallbackStopsALongQueryMidway) {
    TempDir dir("cancel");
    Database db(":memory:", config());
    Connection c(&db);
    createBigTable(c, dir.path);
    std::atomic<int> calls{0};
    uint64_t rowsWhenCanceled = 0;
    c.setProgressHandler([&](const QueryProgress& p) {
        if (++calls == 5) {
            rowsWhenCanceled = p.rowsProduced;
            return false;
        }
        return true;
    });
    const auto start = Clock::now();
    auto r = c.query(LONG_QUERY);
    const double ms = msSince(start);
    EXPECT_FALSE(r->isSuccess());
    EXPECT_TRUE(contains(r->getErrorMessage(), "interrupted")) << r->getErrorMessage();
    EXPECT_EQ(calls, 5); // it stopped right there
    EXPECT_GT(rowsWhenCanceled, 0u);
    EXPECT_LT(ms, 30000);
    // The connection works, and a canceled query does not stop the next one.
    c.setProgressHandler(nullptr);
    EXPECT_EQ(rows(c, "MATCH (b:Big) RETURN sum(b.id)"), "4498500");
}

TEST(ApiProgress, InterruptFromAnotherThreadStopsALongQueryMidway) {
    TempDir dir("interruptquery");
    Database db(":memory:", config());
    Connection c(&db);
    createBigTable(c, dir.path);
    std::promise<void> running;
    bool first = true;
    c.setProgressHandler([&](const QueryProgress&) {
        if (first) {
            first = false;
            running.set_value();
        }
        return true;
    });
    std::thread stopper([&] {
        running.get_future().wait();
        c.interrupt();
    });
    const auto start = Clock::now();
    auto r = c.query(LONG_QUERY);
    stopper.join();
    EXPECT_FALSE(r->isSuccess());
    EXPECT_TRUE(contains(r->getErrorMessage(), "interrupted")) << r->getErrorMessage();
    EXPECT_LT(msSince(start), 30000);
    c.setProgressHandler(nullptr);
    EXPECT_EQ(rows(c, "MATCH (b:Big) RETURN count(*)"), "3000");
}

TEST(ApiProgress, ACallbackThatThrowsCancels) {
    Database db(":memory:", config());
    Connection c(&db);
    c.setProgressHandler([](const QueryProgress&) -> bool { throw std::runtime_error("no"); });
    // The plan runs, and is canceled by the first call. A warning goes to the log.
    setLogLevel(LogLevel::Off);
    auto r = c.query("UNWIND range(1, 1000000) AS x WITH x WHERE x > 0 RETURN count(*)");
    setLogLevel(LogLevel::Warn);
    EXPECT_FALSE(r->isSuccess());
    c.setProgressHandler(nullptr);
    EXPECT_EQ(rows(c, "RETURN 1"), "1");
}

// COPY has no plan: the callback still runs and can stop it.
TEST(ApiProgress, CancelStopsACopy) {
    TempDir dir("copy");
    const std::string file = dir.path + "/lines.csv";
    {
        std::ofstream out(file);
        for (int i = 0; i < 3000000; i++) {
            out << i << "," << i * 3 << ",some padding text for the row\n";
        }
    }
    Database db(":memory:", config());
    Connection c(&db);
    rows(c, "CREATE NODE TABLE L(id INT64 PRIMARY KEY, x INT64, s STRING)");
    int calls = 0;
    c.setProgressHandler([&](const QueryProgress& p) {
        EXPECT_EQ(p.operatorsTotal, 0u);
        calls++;
        return false;
    });
    // Blocks are small enough that the check runs before the file is through.
    auto r = c.query("COPY L FROM '" + file + "' (HEADER = false)");
    if (calls == 0) {
        GTEST_SKIP() << "the copy finished before the first report";
    }
    EXPECT_FALSE(r->isSuccess());
    EXPECT_TRUE(contains(r->getErrorMessage(), "interrupted")) << r->getErrorMessage();
    c.setProgressHandler(nullptr);
    // The failed copy left nothing behind.
    EXPECT_EQ(rows(c, "MATCH (l:L) RETURN count(*)"), "0");
    EXPECT_EQ(rows(c, "COPY L FROM '" + file + "' (HEADER = false)"), "3000000 tuples have been copied to the L table.");
}
