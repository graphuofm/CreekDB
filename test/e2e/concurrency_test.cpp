// TS-C: concurrency and crash tests through the client API (several Connections on one Database).
// Built only with -DCREEKDB_ENGINE_TESTS=ON.
//
// The workload keeps invariants that every consistent snapshot satisfies:
//   - Account(id, balance): transfers move money between accounts, so sum(balance) is constant;
//   - Meta(id, seq) and Log(id) nodes: every write transaction increments seq and creates one Log
//     node (plus one sentinel Log node), so count(Log) = seq + 1 in every snapshot, and seq never
//     decreases for one reader.
// A reader that sees a broken invariant saw a state that no serial order of the transactions
// produces (TS-C01).
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

#include "creekdb_session.h"
#include "process.h"

namespace fs = std::filesystem;
using namespace creekdb;
using namespace creekdb::check;

namespace {

constexpr int ACCOUNTS = 64;
constexpr int64_t START_BALANCE = 1000;
constexpr int64_t TOTAL = ACCOUNTS * START_BALANCE;

std::string tempDir(const std::string& name) {
    return uniquePath(fs::temp_directory_path().string(), "creekdb_tsc_" + name + "_", "");
}

void setup(Connection& c) {
    auto must = [&](const std::string& q) {
        auto r = c.query(q);
        ASSERT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
    };
    must("CREATE NODE TABLE Account(id INT64, balance INT64, PRIMARY KEY(id))");
    must("CREATE NODE TABLE Meta(id INT64, seq INT64, PRIMARY KEY(id))");
    must("CREATE NODE TABLE Log(id INT64, PRIMARY KEY(id))");
    must("UNWIND range(0, " + std::to_string(ACCOUNTS - 1) + ") AS i CREATE (:Account {id: i, balance: " +
         std::to_string(START_BALANCE) + "})");
    must("CREATE (:Meta {id: 0, seq: 0})");
    // A sentinel Log node, so that the snapshot query needs no OPTIONAL MATCH.
    must("CREATE (:Log {id: 0})");
}

// One write transaction: a transfer plus the seq / Log bookkeeping. Returns false if it failed
// (e.g. a write-write conflict), in which case it must have been rolled back.
bool transfer(Connection& c, int seq, std::mt19937_64& rng) {
    int a = static_cast<int>(rng() % ACCOUNTS), b = static_cast<int>(rng() % ACCOUNTS);
    int64_t amount = static_cast<int64_t>(rng() % 50);
    auto ok = [&](const std::string& q) { return c.query(q)->isSuccess(); };
    if (!ok("BEGIN TRANSACTION")) {
        return false;
    }
    bool good = ok("MATCH (x:Account {id: " + std::to_string(a) + "}) SET x.balance = x.balance - " +
                   std::to_string(amount)) &&
                ok("MATCH (x:Account {id: " + std::to_string(b) + "}) SET x.balance = x.balance + " +
                   std::to_string(amount)) &&
                ok("MATCH (m:Meta {id: 0}) SET m.seq = m.seq + 1") &&
                ok("CREATE (:Log {id: " + std::to_string(seq) + "})");
    if (good && ok("COMMIT")) {
        return true;
    }
    c.query("ROLLBACK");
    return false;
}

struct Snapshot {
    int64_t total = -1, seq = -1, logs = -1;
    std::string error;
};

// Integer results may come back as any integer type (sum of INT64 can widen).
int64_t asInt(const Value& v) {
    __int128 x = -1;
    parseInteger(v.toString(), x);
    return static_cast<int64_t>(x);
}

Snapshot readSnapshot(Connection& c) {
    // One statement, so one snapshot.
    auto r = c.query("MATCH (a:Account) WITH sum(a.balance) AS total MATCH (m:Meta {id: 0}) "
                     "MATCH (l:Log) RETURN total, m.seq, count(l) - 1");
    Snapshot s;
    if (r->isSuccess() && r->getNumRows() == 1) {
        s.total = asInt(r->getValue(0, 0));
        s.seq = asInt(r->getValue(0, 1));
        s.logs = asInt(r->getValue(0, 2));
    } else if (!r->isSuccess()) {
        s.error = r->getErrorMessage();
    }
    return s;
}

} // namespace

// TS-C01: one writer, several readers; every reader snapshot is consistent and seq is monotonic.
TEST(ConcurrencyTest, SnapshotReadersOneWriter) {
    SystemConfig config;
    config.gpuMemoryLimit = testGpuMemoryLimit();
    Database db("", config);
    {
        Connection c(&db);
        setup(c);
    }
    std::atomic<bool> stop{false};
    std::atomic<int> committed{0};
    std::thread writer([&] {
        Connection c(&db);
        std::mt19937_64 rng(1);
        for (int i = 1; i <= 300; i++) {
            if (transfer(c, committed.load() + 1, rng)) {
                committed++;
            }
        }
        stop = true;
    });
    std::vector<std::thread> readers;
    std::atomic<int> violations{0}, reads{0};
    std::string firstViolation;
    std::mutex m;
    for (int r = 0; r < 3; r++) {
        readers.emplace_back([&] {
            Connection c(&db);
            int64_t lastSeq = 0;
            while (!stop) {
                Snapshot s = readSnapshot(c);
                reads++;
                if (s.total != TOTAL || s.seq != s.logs || s.seq < lastSeq) {
                    std::lock_guard lock(m);
                    if (violations++ == 0) {
                        firstViolation = s.error + " total " + std::to_string(s.total) + " seq " + std::to_string(s.seq) +
                                         " logs " + std::to_string(s.logs) + " previous seq " +
                                         std::to_string(lastSeq);
                    }
                }
                lastSeq = std::max(lastSeq, s.seq);
            }
        });
    }
    writer.join();
    for (auto& t : readers) {
        t.join();
    }
    EXPECT_EQ(violations.load(), 0) << firstViolation;
    EXPECT_GT(reads.load(), 0);
    Connection c(&db);
    Snapshot s = readSnapshot(c);
    EXPECT_EQ(s.total, TOTAL);
    EXPECT_EQ(s.seq, committed.load());
    EXPECT_EQ(s.logs, committed.load());
}

// TS-C02: checkpoints while a long query runs; the long query's answer is still consistent.
TEST(ConcurrencyTest, CheckpointDuringLongQuery) {
    std::string dir = tempDir("ckpt");
    SystemConfig config;
    config.gpuMemoryLimit = testGpuMemoryLimit();
    {
        Database db(dir, config);
        {
            Connection c(&db);
            setup(c);
        }
        std::atomic<bool> stop{false};
        std::thread writer([&] {
            Connection c(&db);
            std::mt19937_64 rng(2);
            int seq = 0;
            for (int i = 0; i < 200; i++) {
                if (transfer(c, seq + 1, rng)) {
                    seq++;
                }
                if (i % 20 == 0) {
                    c.query("CHECKPOINT");
                }
            }
            stop = true;
        });
        Connection reader(&db);
        int bad = 0, runs = 0;
        while (!stop) {
            // A deliberately heavier query: a cross product over accounts, same invariant.
            auto r = reader.query("MATCH (a:Account), (b:Account) RETURN sum(a.balance)");
            runs++;
            if (!r->isSuccess() || asInt(r->getValue(0, 0)) != TOTAL * ACCOUNTS) {
                bad++;
            }
        }
        writer.join();
        EXPECT_EQ(bad, 0) << "of " << runs << " long queries";
    }
    // The database reopens with the invariant intact.
    {
        Database db(dir, config);
        Connection c(&db);
        Snapshot s = readSnapshot(c);
        EXPECT_EQ(s.total, TOTAL);
        EXPECT_EQ(s.seq, s.logs);
    }
    removeAll(dir);
}

// TS-C03: a batch (executeBatch) reads one snapshot even while writes commit.
TEST(ConcurrencyTest, BatchSnapshotUnderWrites) {
    SystemConfig config;
    config.gpuMemoryLimit = testGpuMemoryLimit();
    Database db("", config);
    {
        Connection c(&db);
        setup(c);
    }
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        Connection c(&db);
        std::mt19937_64 rng(3);
        int seq = 0;
        for (int i = 0; i < 300; i++) {
            if (transfer(c, seq + 1, rng)) {
                seq++;
            }
        }
        stop = true;
    });
    Connection reader(&db);
    auto prepared = reader.prepare("MATCH (a:Account) WHERE a.id = $id RETURN a.balance");
    ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
    std::vector<Parameters> sets;
    for (int i = 0; i < ACCOUNTS; i++) {
        sets.push_back({{"id", Value(static_cast<int64_t>(i))}});
    }
    int bad = 0, batches = 0;
    while (!stop) {
        auto r = reader.executeBatch(prepared.get(), sets);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        int64_t total = 0;
        for (uint64_t row = 0; row < r->getNumRows(); row++) {
            total += asInt(r->getValue(row, 1));
        }
        batches++;
        bad += total != TOTAL || r->getNumRows() != ACCOUNTS;
    }
    writer.join();
    EXPECT_EQ(bad, 0) << "of " << batches << " batches saw a mixed state";
}

// TS-C04: the process is killed at random points of a write workload; after reopening, the
// database holds exactly a prefix of the committed transactions, at least all that were
// acknowledged before the kill. Every database access happens in a re-executed copy of this
// binary (CREEKDB_TSC_MODE = setup / work / check), so no process forks after initializing CUDA.
TEST(ConcurrencyTest, CrashRecoveryPrefix) {
    SystemConfig config;
    config.gpuMemoryLimit = testGpuMemoryLimit();
    if (const char* mode = std::getenv("CREEKDB_TSC_MODE")) {
        const std::string dir = std::getenv("CREEKDB_TSC_DIR");
        Database db(dir, config);
        Connection c(&db);
        if (std::string(mode) == "setup") {
            setup(c);
            std::exit(::testing::Test::HasFailure() ? 1 : 0);
        }
        if (std::string(mode) == "check") {
            const int64_t acknowledged = std::atoll(std::getenv("CREEKDB_TSC_ACK"));
            Snapshot s = readSnapshot(c);
            bool ok = s.total == TOTAL && s.seq == s.logs && s.seq >= acknowledged &&
                      s.seq <= acknowledged + 1;
            std::fprintf(stderr, "total %lld seq %lld logs %lld acknowledged %lld\n",
                static_cast<long long>(s.total), static_cast<long long>(s.seq),
                static_cast<long long>(s.logs), static_cast<long long>(acknowledged));
            std::exit(ok ? 0 : 1);
        }
        // work: transactions until killed, each acknowledged after COMMIT returned.
        int seq = static_cast<int>(readSnapshot(c).seq);
        std::mt19937_64 rng(static_cast<uint64_t>(getpid()));
        std::ofstream ack(dir + ".ack", std::ios::app);
        while (true) {
            if (transfer(c, seq + 1, rng)) {
                seq++;
                ack << seq << std::endl;
            }
        }
    }
    char self[4096];
    ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    ASSERT_GT(n, 0);
    self[n] = 0;
    const std::string dir = tempDir("crash");
    // Starts a copy of this test binary in the given mode.
    auto spawn = [&](const char* mode, const std::string& ack) {
        pid_t pid = fork();
        if (pid == 0) {
            setenv("CREEKDB_TSC_MODE", mode, 1);
            setenv("CREEKDB_TSC_DIR", dir.c_str(), 1);
            setenv("CREEKDB_TSC_ACK", ack.c_str(), 1);
            execl(self, self, "--gtest_filter=ConcurrencyTest.CrashRecoveryPrefix", nullptr);
            _exit(127);
        }
        return pid;
    };
    auto exitCode = [](pid_t pid) {
        int status = 0;
        waitpid(pid, &status, 0);
        return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    };
    ASSERT_EQ(exitCode(spawn("setup", "0")), 0) << "setup failed";
    std::mt19937_64 rng(4);
    // The ack file persists across rounds: its last line is the highest commit acknowledged so far
    // (a worker killed before its first commit adds nothing).
    removeAll(dir + ".ack");
    for (int round = 0; round < 5; round++) {
        pid_t worker = spawn("work", "0");
        std::this_thread::sleep_for(std::chrono::milliseconds(1500 + rng() % 2000));
        kill(worker, SIGKILL);
        exitCode(worker);
        int64_t acknowledged = 0;
        {
            std::ifstream ack(dir + ".ack");
            for (int64_t v; ack >> v;) {
                acknowledged = v;
            }
        }
        EXPECT_EQ(exitCode(spawn("check", std::to_string(acknowledged))), 0)
            << "round " << round << ": the recovered database is not a committed prefix (acknowledged "
            << acknowledged << ")";
    }
    removeAll(dir);
    removeAll(dir + ".ack");
}
