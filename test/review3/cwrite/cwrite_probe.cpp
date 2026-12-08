// Review 3 (2026-11-10): probes of the CPU write path (CW-01..CW-06) through Connection.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <thread>

#include <unistd.h>

#include "common/gpu.h"
#include "db_util.h"
#include "storage/delta_store.h"
#include "storage/storage_manager.h"

using namespace creekdb;
using namespace creekdb::qtest;
namespace fs = std::filesystem;

namespace {

class Review3Cwrite : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() / ("creekdb_review3_cw_" + std::to_string(getpid()) + "_" +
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
    fs::path dir_;
};

// A-W1 (fixed, was: RETURN is evaluated after the commit on the CPU path): an error in RETURN fails the statement
// before anything is committed, as on the GPU path. See also CwriteTest.FailingReturnCommitsNothing.
TEST_F(Review3Cwrite, A_ReturnErrorAfterCommit) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    // GPU path: the statement fails and nothing is written.
    run(c, "CALL cpu_write_threshold = 0");
    auto gpuError = error(c, "CREATE (a:T {id: 1, v: 0}) RETURN 10 / a.v");
    EXPECT_NE(gpuError, "") << "expected a division by zero";
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), "0");
    // CPU path: the same error, and nothing is written either.
    run(c, "CALL cpu_write_threshold = 64");
    const auto commitsBefore = db.impl().storage().delta()->stats().commits;
    auto cpuError = error(c, "CREATE (a:T {id: 1, v: 0}) RETURN 10 / a.v");
    EXPECT_EQ(cpuError, gpuError);
    RecordProperty("gpu_error", gpuError);
    RecordProperty("cpu_error", cpuError);
    std::cout << "GPU path: " << gpuError << "\nCPU path: " << cpuError << "\n";
    EXPECT_EQ(db.impl().storage().delta()->stats().commits, commitsBefore) << "the failed statement committed";
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), "0");
    // The client's retry gets the same error, not "duplicated primary key".
    EXPECT_EQ(error(c, "CREATE (a:T {id: 1, v: 0}) RETURN 10 / a.v"), gpuError);
    // Same for SET: the failed statement's change is not there.
    run(c, "CREATE (:T {id: 2, v: 5})");
    EXPECT_NE(error(c, "MATCH (a:T {id: 2}) SET a.v = a.v - 5 RETURN 10 / a.v"), "");
    EXPECT_EQ(rows(c, "MATCH (t:T {id: 2}) RETURN t.v"), "5");
}

// A-W2 (fixed): a reader that starts while a GPU writer (or a checkpoint) waits at the gate for running CPU
// transactions used to skip the merge (mergeDeltaImpl: "its gate drained the delta") and read a state without
// acknowledged CPU commits. Now every acknowledged create is visible to the next read.
TEST_F(Review3Cwrite, A_StaleReadWhileWriterWaitsAtGate) {
    Database db(dir_.string(), testConfig());
    {
        Connection c(&db);
        run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
        run(c, "CREATE NODE TABLE N(id INT64, v INT64, PRIMARY KEY(id))");
        run(c, "CREATE NODE TABLE G(id INT64, v INT64, PRIMARY KEY(id))");
        for (int i = 0; i < 4; i++) {
            run(c, "CREATE (:G {id: " + std::to_string(i) + ", v: 0})");
        }
    }
    std::atomic<bool> stop{false};
    std::atomic<int> gpuWrites{0};
    std::vector<std::thread> noise;
    for (int t = 0; t < 3; t++) {
        noise.emplace_back([&, t] {
            Connection c(&db);
            for (int i = 0; !stop; i++) {
                (void)c.query("CREATE (:N {id: " + std::to_string(t * 1000000 + i) + ", v: 1})");
            }
        });
    }
    std::thread gpuWriter([&] {
        Connection c(&db);
        while (!stop) {
            // Not found by key: the GPU path, which closes the gate.
            if (c.query("MATCH (g:G) WHERE g.v >= 0 SET g.v = g.v + 1")->isSuccess()) {
                gpuWrites++;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
    });
    int acked = 0, stale = 0, laterVisible = 0;
    {
        Connection c(&db);
        // REVIEW3_STALE_SECONDS: a longer run (about 30 acknowledged creates a second here: one WAL sync each).
        const char* seconds = std::getenv("REVIEW3_STALE_SECONDS");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds ? std::atoi(seconds) : 8);
        for (int i = 0; std::chrono::steady_clock::now() < deadline; i++) {
            const auto id = std::to_string(i);
            if (!c.query("CREATE (:T {id: " + id + ", v: 1})")->isSuccess()) {
                continue; // the gate was closed and the GPU path found the writer busy
            }
            acked++;
            auto r = c.query("MATCH (t:T {id: " + id + "}) RETURN count(*)");
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
            if (r->getValue(0, 0).toString() != "1") {
                stale++;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                laterVisible += rows(c, "MATCH (t:T {id: " + id + "}) RETURN count(*)") == "1";
            }
        }
    }
    stop = true;
    for (auto& t : noise) {
        t.join();
    }
    gpuWriter.join();
    std::cout << "acknowledged creates: " << acked << ", not visible to the next read of the same connection: " << stale
              << " (visible 100 ms later: " << laterVisible << "), GPU writes meanwhile: " << gpuWrites.load() << "\n";
    RecordProperty("acked", acked);
    RecordProperty("stale_reads", stale);
    EXPECT_GT(acked, 0);
    EXPECT_EQ(laterVisible, stale) << "a commit was lost, not just late";
    EXPECT_EQ(stale, 0) << "A-W2: an acknowledged commit was not visible to the next read";
}

// A-M1 (fixed; the name is the review's): snapshot isolation alone allowed write skew (CW2), while guide/14 CW-02
// promises "equal to some serial order". A commit now also fails when a row it read changed (CW10).
TEST_F(Review3Cwrite, WriteSkewIsPossible) {
    Database db(dir_.string(), testConfig());
    {
        Connection c(&db);
        run(c, "CREATE NODE TABLE D(id INT64, oncall INT64, PRIMARY KEY(id))");
    }
    int skew = 0, rounds = 0;
    Connection a(&db), b(&db), c(&db);
    for (int round = 0; round < 40; round++) {
        const auto x = std::to_string(2 * round), y = std::to_string(2 * round + 1);
        run(c, "CREATE (:D {id: " + x + ", oncall: 1})");
        run(c, "CREATE (:D {id: " + y + ", oncall: 1})");
        // Each goes off call only if the other stays on call: serially, at least one stays.
        const auto statement = [&](const std::string& me) {
            return "MATCH (p:D {id: " + x + "}), (q:D {id: " + y + "}) WHERE p.oncall + q.oncall >= 2 SET " + me + ".oncall = 0";
        };
        std::thread t1([&] { (void)a.query(statement("p")); });
        std::thread t2([&] { (void)b.query(statement("q")); });
        t1.join();
        t2.join();
        rounds++;
        skew += rows(c, "MATCH (p:D) WHERE p.id IN [" + x + ", " + y + "] RETURN sum(p.oncall)") == "0";
    }
    std::cout << "write skew (both went off call) in " << skew << " of " << rounds << " rounds\n";
    RecordProperty("write_skew_rounds", skew);
    EXPECT_EQ(skew, 0);
}

// CW-01 "both paths share one set of semantics": random small writes run on two databases, one with the CPU path
// and one with every write on the GPU; every statement must give the same rows or the same error, and the tables
// must be equal. RETURN expressions that can fail are part of it since A-W1 was fixed.
class Fuzz {
public:
    explicit Fuzz(unsigned seed) : rng_(seed) {}
    std::string next() {
        switch (pick(27)) {
        case 0:
        case 1: return "CREATE (:P {id: " + id() + props() + "})";
        case 2: return "MATCH (p:P {id: " + id() + "}) SET p.a = p.a + " + num() + ret("p.a, p.s");
        case 3: return "MATCH (p:P {id: " + id() + "}) WHERE p.a > " + num() + " SET p.b = p.b * 1.5" + ret("p.b");
        case 4: return "MERGE (p:P {id: " + id() + "}) ON CREATE SET p.a = " + small() + " ON MATCH SET p.a = p.a + 1" + ret("p.a, p.n");
        case 5: return "MATCH (p:P {id: " + id() + "}), (q:Q {name: " + name() + "}) CREATE (p)-[:R {w: " + num() + "}]->(q)";
        case 6: return "MATCH (x:P {id: " + id() + "}), (y:P {id: " + id() + "}) CREATE (x)-[:KP {w: " + dbl() + "}]->(y)";
        case 7: return "MATCH (x:P {id: " + id() + "}) CREATE (y:P {id: " + id() + ", a: x.a, s: x.s}), (x)-[:KP]->(y)";
        case 8: return "CREATE (:Z {id: " + id() + ", v: " + num() + ", s: " + str() + "})";
        case 9: return "MATCH (z:Z {id: " + id() + "}) DELETE z";
        case 10: return "MATCH (z:Z {id: " + id() + "}) SET z.v = z.v * " + num() + ", z.s = " + str() + ret("z.v, z.s");
        case 11: return "MERGE (z:Z {id: " + id() + "}) ON MATCH SET z.v = z.v - 1 ON CREATE SET z.v = 0, z.s = " + str();
        case 12: return "MATCH (p:P {id: " + id() + "}) SET p.sm = p.sm + " + num() + ", p.uu = p.uu - " + small() + ret("p.sm, p.uu");
        case 13: return "MATCH (p:P {id: " + id() + "}) SET p.k = p.k - " + small() + ret("p.k");
        case 14: return "MATCH (p:P {id: " + id() + "}) SET p.n = " + (pick(3) == 0 ? std::string("NULL") : num());
        case 15: return "MATCH (p:P {id: " + id() + "}) SET p.u = " + small() + ret("p.u");
        case 16: return "MATCH (p:P {id: " + id() + "}) WHERE p.s < 'm' OR p.f SET p.f = NOT p.f" + ret("p.f, p.s IS NULL");
        case 17: return "CREATE (:Q {name: " + name() + ", x: " + num() + "})";
        case 18: return "MATCH (q:Q {name: " + name() + "}) SET q.x = q.x + 1" + ret("q.x, q.name");
        case 19: return "MATCH (p:P {id: " + id() + "}) WHERE NOT (p.a IS NULL) AND p.b <> " + dbl() + " SET p.s = " + str() + ", p.a = -p.a" + ret("p.a, -p.b, p.a % 3, p.b - 0.5");
        case 20: return "MATCH (p:P {id: " + id() + "}) SET p.a = p.a * 100000, p.b = p.b / 0.0" + ret("p.b");
        // Added with the fixes of A-W1 and A-M3: RETURNs that fail, MERGE branches that fail when not taken,
        // CREATE values that cannot be evaluated when nothing is created.
        case 21: return "MATCH (p:P {id: " + id() + "}) SET p.a = p.a - " + small() + " RETURN 100 / p.a, p.a";
        case 22: return "CREATE (p:P {id: " + id() + ", a: " + small() + ", sm: " + small() + "}) RETURN 7 % p.sm, 10 / p.a";
        case 23: return "MERGE (p:P {id: " + id() + "}) ON CREATE SET p.a = " + num() + ", p.sm = 100 / " + small() +
                        " ON MATCH SET p.sm = p.sm + " + num() + ", p.a = 100 / " + small() + ret("p.a, p.sm");
        case 24: return "MATCH (x:P {id: " + id() + "}) CREATE (y:P {id: " + id() + ", a: " + num() + ", sm: " + num() + ", k: 10 / " + small() + "})";
        case 25: return "MERGE (p:P {id: " + id() + "}) ON MATCH SET p.k = p.k / (p.id - " + id() + ") ON CREATE SET p.k = 10 / (p.id - " + id() + ")" + ret("p.k, 9 / p.k");
        default: return "MATCH (x:P {id: " + id() + "}), (y:P {id: " + id() + "}) SET x.a = y.a, y.a = x.a, x.s = y.s" + ret("x.a, y.a, x.s");
        }
    }

private:
    std::mt19937 rng_;
    unsigned pick(unsigned n) { return rng_() % n; }
    std::string id() { return std::to_string(pick(12)); }
    std::string small() { return std::to_string(pick(6)); }
    std::string num() {
        static const char* v[] = {"0", "1", "2", "-3", "7", "100", "127", "-128", "255", "40000", "2147483647", "3000000000", "-1"};
        return v[pick(13)];
    }
    std::string dbl() {
        static const char* v[] = {"0.0", "1.5", "-2.25", "1e300", "0.1"};
        return v[pick(5)];
    }
    std::string str() {
        static const char* v[] = {"'a'", "'b'", "''", "'zz'", "NULL", "'m'", "'\xC3\xA9t\xC3\xA9'", "'a b'"};
        return v[pick(8)];
    }
    std::string name() {
        static const char* v[] = {"'x'", "'y'", "''", "'z'"};
        return v[pick(4)];
    }
    std::string ret(const std::string& what) { return pick(2) ? " RETURN " + what : std::string(); }
    std::string props() {
        std::string out;
        if (pick(4)) out += ", a: " + (pick(8) == 0 ? std::string("NULL") : num());
        if (pick(3)) out += ", b: " + dbl();
        if (pick(3)) out += ", s: " + str();
        if (pick(3)) out += std::string(", f: ") + (pick(2) ? "true" : "false");
        if (pick(3)) out += ", u: " + small();
        if (pick(5) == 0) out += ", n: " + (pick(4) == 0 ? std::string("NULL") : num());
        if (pick(3)) out += ", k: " + small();
        if (pick(3)) out += ", sm: " + small();
        if (pick(3)) out += ", uu: " + small();
        return out;
    }
};

TEST_F(Review3Cwrite, BothPathsAgreeOnRandomWrites) {
    constexpr int statements = 1200;
    uint64_t cpuCommits = 0;
    int differences = 0;
    for (unsigned seed = 1; seed <= 3; seed++) {
        Database gpuDb((dir_ / ("gpu" + std::to_string(seed))).string(), testConfig());
        auto cpuDbOwner = std::make_unique<Database>((dir_ / ("cpu" + std::to_string(seed))).string(), testConfig());
        auto& cpuDb = *cpuDbOwner;
        Connection g(&gpuDb);
        auto cOwner = std::make_unique<Connection>(&cpuDb);
        auto& c = *cOwner;
        run(g, "CALL cpu_write_threshold = 0");
        for (auto* conn : {&g, &c}) {
            run(*conn, "CREATE NODE TABLE P(id INT64 PRIMARY KEY, a INT32, b DOUBLE, s STRING, f BOOL, u INT64 UNIQUE, "
                       "n INT64 NOT NULL DEFAULT 7, k INT16 CHECK (k >= 0), sm INT8, uu UINT8)");
            run(*conn, "CREATE NODE TABLE Q(name STRING PRIMARY KEY, x INT64)");
            run(*conn, "CREATE NODE TABLE Z(id INT64 PRIMARY KEY, v INT64, s STRING UNIQUE)");
            run(*conn, "CREATE REL TABLE R(FROM P TO Q, w INT64)");
            run(*conn, "CREATE REL TABLE KP(FROM P TO P, w DOUBLE)");
        }
        const auto dump = [&](Connection& conn) {
            return rows(conn, "MATCH (p:P) RETURN p.id, p.a, p.b, p.s, p.f, p.u, p.n, p.k, p.sm, p.uu") + "\n--\n" +
                   rows(conn, "MATCH (q:Q) RETURN q.name, q.x") + "\n--\n" + rows(conn, "MATCH (z:Z) RETURN z.id, z.v, z.s") +
                   "\n--\n" + rows(conn, "MATCH (p:P)-[r:R]->(q:Q) RETURN p.id, q.name, r.w") + "\n--\n" +
                   rows(conn, "MATCH (x:P)-[r:KP]->(y:P) RETURN x.id, y.id, r.w");
        };
        const auto outcome = [&](Connection& conn, const std::string& text) {
            auto r = conn.query(text);
            if (!r->isSuccess()) {
                return "ERROR " + r->getErrorMessage();
            }
            auto all = resultRows(*r);
            std::string out = std::to_string(r->getNumColumns()) + " columns";
            for (const auto& row : all) {
                out += "\n" + row;
            }
            return out;
        };
        Fuzz fuzz(seed);
        for (int i = 0; i < statements && differences < 10; i++) {
            const auto text = fuzz.next();
            const auto a = outcome(g, text), b = outcome(c, text);
            if (a != b) {
                differences++;
                ADD_FAILURE() << "seed " << seed << " statement " << i << ": " << text << "\nGPU path: " << a << "\nCPU path: " << b;
            }
            if (i % 50 == 49) {
                const auto da = dump(g), db = dump(c);
                if (da != db) {
                    differences++;
                    ADD_FAILURE() << "seed " << seed << " after statement " << i << " (" << text << ") the tables differ\nGPU path:\n"
                                  << da << "\nCPU path:\n" << db;
                    break;
                }
            }
        }
        EXPECT_EQ(dump(g), dump(c));
        cpuCommits += cpuDb.impl().storage().delta()->stats().commits;
        // Recovery replays the CPU commits' WAL records into the same tables.
        const auto before = dump(c);
        run(c, "CALL force_checkpoint_on_close = false");
        cOwner.reset();
        cpuDbOwner.reset();
        Database reopened((dir_ / ("cpu" + std::to_string(seed))).string(), testConfig());
        Connection r(&reopened);
        EXPECT_EQ(dump(r), before) << "seed " << seed << ": the tables after WAL replay differ";
    }
    std::cout << "CPU-path commits: " << cpuCommits << " of " << 3 * statements << " statements\n";
    EXPECT_GT(cpuCommits, 300u);
}

// A-M3 (fixed): MERGE ... ON CREATE SET <constant that does not fit> on a row that exists. The GPU path used to fail
// the statement (it evaluated both branches over every row), the CPU path only evaluates the branch it takes. Both
// now run each branch over its own rows (OP-27). See CwriteTest.MergeBranchesRunSeparatelyOnBothPaths.
TEST_F(Review3Cwrite, A_MergeUntakenBranchDisagrees) {
    Database db(dir_.string(), testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64 PRIMARY KEY, a INT32)");
    run(c, "CREATE (:P {id: 4, a: 1})");
    const std::string merge = "MERGE (p:P {id: 4}) ON CREATE SET p.a = 3000000000 ON MATCH SET p.a = p.a + 1";
    run(c, "CALL cpu_write_threshold = 0");
    EXPECT_EQ(error(c, merge), "");
    EXPECT_EQ(rows(c, "MATCH (p:P {id: 4}) RETURN p.a"), "2");
    run(c, "CALL cpu_write_threshold = 64");
    EXPECT_EQ(error(c, merge), "");
    EXPECT_EQ(rows(c, "MATCH (p:P {id: 4}) RETURN p.a"), "3");
}

// CW-02 / CW-04 invariants under a mixed load: transfers on the CPU path, GPU-path writes and checkpoints closing the
// gate, account creation and deletion, readers. The sum never changes, for any reader, and survives WAL replay.
TEST_F(Review3Cwrite, BankTransfersKeepTheSum) {
    auto config = testConfig();
    config.checkpointThreshold = 48 << 10; // auto-checkpoints every few hundred commits
    std::string before;
    int64_t touches = 0;
    {
        Database db(dir_.string(), config);
        constexpr int accounts = 16;
        {
            Connection c(&db);
            run(c, "CREATE NODE TABLE Acct(id INT64 PRIMARY KEY, bal INT64, touch INT64)");
            run(c, "CREATE INDEX ib FOR (a:Acct) ON (a.bal)");
            for (int i = 0; i < accounts; i++) {
                run(c, "CREATE (:Acct {id: " + std::to_string(i) + ", bal: 1000, touch: 0})");
            }
            // No mergeDelta() here any more (A-W2 fixed): readers merge what a waiting writer has not.
        }
        const auto started = std::chrono::steady_clock::now();
        std::atomic<bool> stop{false};
        std::atomic<int> transfers{0}, conflicts{0}, busy{0}, gpuWrites{0}, checkpoints{0}, reads{0}, badReads{0}, created{0}, deleted{0};
        std::mutex errorsMutex;
        std::set<std::string> unexpected;
        const auto note = [&](const std::string& e) {
            if (e.find("Retry the transaction") != std::string::npos) {
                conflicts++;
            } else if (e.find("Only one write transaction") != std::string::npos || e.find("Timeout waiting") != std::string::npos) {
                busy++;
            } else {
                std::lock_guard lock(errorsMutex);
                unexpected.insert(e);
            }
        };
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; t++) {
            threads.emplace_back([&, t] {
                Connection c(&db);
                std::mt19937 rng(static_cast<unsigned>(100 + t));
                while (!stop) {
                    const int x = static_cast<int>(rng() % accounts);
                    int y = static_cast<int>(rng() % accounts);
                    if (x == y) {
                        y = (y + 1) % accounts;
                    }
                    const auto k = std::to_string(1 + rng() % 5);
                    auto r = c.query("MATCH (a:Acct {id: " + std::to_string(x) + "}), (b:Acct {id: " + std::to_string(y) +
                                     "}) SET a.bal = a.bal - " + k + ", b.bal = b.bal + " + k);
                    if (r->isSuccess()) {
                        transfers++;
                    } else {
                        note(r->getErrorMessage());
                    }
                }
            });
        }
        threads.emplace_back([&] { // empty accounts come and go: the sum stays
            Connection c(&db);
            std::mt19937 rng(7);
            for (int i = 0; !stop; i++) {
                const auto id = std::to_string(1000 + rng() % 40);
                auto r = c.query(i % 2 ? "MATCH (a:Acct {id: " + id + "}) WHERE a.bal = 0 DELETE a"
                                       : "MERGE (a:Acct {id: " + id + "}) ON CREATE SET a.bal = 0, a.touch = 0");
                if (r->isSuccess()) {
                    (i % 2 ? deleted : created)++;
                } else {
                    note(r->getErrorMessage());
                }
            }
        });
        threads.emplace_back([&] { // GPU path: not found by key
            Connection c(&db);
            while (!stop) {
                auto r = c.query("MATCH (a:Acct) WHERE a.id < 100 SET a.touch = a.touch + 1");
                if (r->isSuccess()) {
                    gpuWrites++;
                } else {
                    note(r->getErrorMessage());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        });
        threads.emplace_back([&] {
            Connection c(&db);
            while (!stop) {
                auto r = c.query("CHECKPOINT");
                if (r->isSuccess()) {
                    checkpoints++;
                } else {
                    note(r->getErrorMessage());
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(60));
            }
        });
        for (int t = 0; t < 2; t++) {
            threads.emplace_back([&, t] {
                Connection c(&db);
                while (!stop) {
                    // Per row, so that a wrong sum shows which row is wrong.
                    auto r = c.query(t ? "MATCH (a:Acct) RETURN a.id, a.bal, a.touch" : "MATCH (a:Acct) WHERE a.id < 100 RETURN a.id, a.bal, a.touch");
                    if (!r->isSuccess()) {
                        note(r->getErrorMessage());
                        continue;
                    }
                    reads++;
                    int64_t sum = 0;
                    std::set<std::string> touchValues;
                    std::string all;
                    for (uint64_t row = 0; row < r->getNumRows(); row++) {
                        const Value bal = r->getValue(row, 1);
                        sum += bal.isNull() ? 0 : bal.get<int64_t>();
                        const auto id = r->getValue(row, 0).toString();
                        if (id.size() < 4) {
                            touchValues.insert(r->getValue(row, 2).toString());
                        }
                        all += id + ":" + bal.toString() + ":" + r->getValue(row, 2).toString() + " ";
                    }
                    if (sum != 16000 || touchValues.size() != 1 || (t == 0 && r->getNumRows() != 16)) {
                        if (badReads++ < 4) {
                            ADD_FAILURE() << "at " << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                                          << " s a reader saw sum " << sum << " in " << r->getNumRows() << " rows: " << all;
                        }
                    }
                }
            });
        }
        std::atomic<int> indexChecks{0};
        threads.emplace_back([&] { // one snapshot: the row a key lookup finds is found by the secondary index too
            Connection c(&db);
            for (int i = 0; !stop; i++) {
                const auto id = std::to_string(i % accounts);
                if (!c.query("BEGIN TRANSACTION READ ONLY")->isSuccess()) {
                    continue;
                }
                auto r = c.query("MATCH (a:Acct {id: " + id + "}) RETURN a.bal");
                if (r->isSuccess() && r->getNumRows() == 1) {
                    const auto bal = r->getValue(0, 0).toString();
                    auto viaIndex = c.query("MATCH (a:Acct) WHERE a.bal = " + bal + " RETURN a.id");
                    bool found = false;
                    for (uint64_t row = 0; viaIndex->isSuccess() && row < viaIndex->getNumRows(); row++) {
                        found |= viaIndex->getValue(row, 0).toString() == id;
                    }
                    indexChecks++;
                    if (!found && badReads++ < 4) {
                        ADD_FAILURE() << "account " << id << " has bal " << bal << " but the index lookup on bal does not return it"
                                      << (viaIndex->isSuccess() ? "" : ": " + viaIndex->getErrorMessage());
                    }
                }
                (void)c.query("COMMIT");
            }
        });
        std::this_thread::sleep_for(std::chrono::seconds(8));
        stop = true;
        for (auto& t : threads) {
            t.join();
        }
        Connection c(&db);
        std::cout << "index checks " << indexChecks << ", transfers " << transfers << ", conflicts " << conflicts << ", writer busy " << busy << ", GPU writes " << gpuWrites
                  << ", checkpoints " << checkpoints << ", created " << created << ", deleted " << deleted << ", reads " << reads
                  << ", bad reads " << badReads << "\n";
        for (const auto& e : unexpected) {
            ADD_FAILURE() << "unexpected error: " << e;
        }
        EXPECT_GT(transfers.load(), 10); // the gate is closed most of the time by the GPU writer and the checkpoints
        EXPECT_EQ(rows(c, "MATCH (a:Acct) RETURN sum(a.bal)"), "16000");
        EXPECT_EQ(rows(c, "MATCH (a:Acct) WHERE a.id < 100 RETURN count(*), min(a.touch), max(a.touch)"),
            "16|" + std::to_string(gpuWrites.load()) + "|" + std::to_string(gpuWrites.load()));
        touches = gpuWrites.load();
        // I2: the secondary index caught up with every merge: an index lookup equals a scan.
        auto r = c.query("MATCH (a:Acct) RETURN DISTINCT a.bal");
        ASSERT_TRUE(r->isSuccess());
        for (const auto& bal : resultRows(*r)) {
            EXPECT_EQ(rows(c, "MATCH (a:Acct) WHERE a.bal = " + bal + " RETURN a.id"),
                rows(c, "MATCH (a:Acct) WHERE a.bal + 0 = " + bal + " RETURN a.id"))
                << "bal " << bal;
        }
        // CW-05: the host key index holds exactly the live keys, and finds each row.
        auto& storage = db.impl().storage();
        const auto table = storage.catalog()->getTable("Acct").id;
        std::set<std::string> hostKeys, gpuKeys;
        for (const auto& [key, offset] : storage.delta()->hostPrimaryKeys(table)) {
            EXPECT_TRUE(hostKeys.insert(key).second) << "a key is live twice in the host index";
        }
        r = c.query("MATCH (a:Acct) RETURN a.id");
        ASSERT_TRUE(r->isSuccess());
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            const Value v = r->getValue(i, 0);
            gpuKeys.insert(*storage::encodeKey({v}));
            const auto id = v.toString();
            run(c, "MATCH (a:Acct {id: " + id + "}) SET a.touch = " + id); // CPU path, by the host index
        }
        EXPECT_EQ(hostKeys, gpuKeys);
        EXPECT_EQ(rows(c, "MATCH (a:Acct) WHERE a.touch <> a.id RETURN count(*)"), "0");
        before = rows(c, "MATCH (a:Acct) RETURN a.id, a.bal, a.touch");
        run(c, "CALL force_checkpoint_on_close = false");
    }
    Database db(dir_.string(), config);
    Connection c(&db);
    EXPECT_EQ(rows(c, "MATCH (a:Acct) RETURN a.id, a.bal, a.touch"), before);
    (void)touches;
}

// CW-02 / CW-05: a UNIQUE value and a primary key taken by concurrent writers on both paths.
TEST_F(Review3Cwrite, UniqueKeysUnderRaces) {
    Database db(dir_.string(), testConfig());
    {
        Connection c(&db);
        run(c, "CREATE NODE TABLE U(id INT64 PRIMARY KEY, email STRING UNIQUE, n INT64)");
    }
    std::atomic<bool> stop{false};
    std::atomic<int> ok{0}, duplicate{0}, conflict{0}, busy{0};
    std::mutex errorsMutex;
    std::set<std::string> unexpected;
    std::vector<std::thread> threads;
    for (int t = 0; t < 6; t++) {
        threads.emplace_back([&, t] {
            Connection c(&db);
            if (t == 5) {
                (void)c.query("CALL cpu_write_threshold = 0"); // this one always writes on the GPU
            }
            std::mt19937 rng(static_cast<unsigned>(t + 1));
            while (!stop) {
                const auto id = std::to_string(rng() % 24);
                const auto email = "'m" + std::to_string(rng() % 12) + "'";
                std::string q;
                switch (rng() % 5) {
                case 0:
                case 1: q = "CREATE (:U {id: " + id + ", email: " + email + ", n: " + std::to_string(t) + "})"; break;
                case 2: q = "MATCH (u:U {id: " + id + "}) SET u.email = " + email; break;
                case 3: q = "MATCH (u:U {id: " + id + "}) DELETE u"; break;
                default: q = "MERGE (u:U {id: " + id + "}) ON CREATE SET u.email = " + email + " ON MATCH SET u.n = u.n + 1"; break;
                }
                auto r = c.query(q);
                if (r->isSuccess()) {
                    ok++;
                    continue;
                }
                const auto e = r->getErrorMessage();
                if (e.find("Retry the transaction") != std::string::npos) {
                    conflict++;
                } else if (e.find("uniqueness constraint") != std::string::npos) {
                    duplicate++;
                } else if (e.find("Only one write transaction") != std::string::npos) {
                    busy++;
                } else {
                    std::lock_guard lock(errorsMutex);
                    unexpected.insert(q + " -> " + e);
                }
            }
        });
    }
    Connection c(&db);
    int checks = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (std::chrono::steady_clock::now() < deadline) {
        // One snapshot: no id twice, no email twice.
        auto r = c.query("MATCH (u:U) RETURN count(*), count(DISTINCT u.id), count(u.email), count(DISTINCT u.email)");
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        EXPECT_EQ(r->getValue(0, 0).toString(), r->getValue(0, 1).toString()) << "a primary key twice";
        EXPECT_EQ(r->getValue(0, 2).toString(), r->getValue(0, 3).toString()) << "a UNIQUE value twice";
        checks++;
    }
    stop = true;
    for (auto& t : threads) {
        t.join();
    }
    std::cout << "ok " << ok << ", duplicate " << duplicate << ", conflicts " << conflict << ", writer busy " << busy << ", checks "
              << checks << "\n";
    for (const auto& e : unexpected) {
        ADD_FAILURE() << "unexpected error: " << e;
    }
    auto& storage = db.impl().storage();
    const auto table = storage.catalog()->getTable("U").id;
    std::set<std::string> hostKeys, gpuKeys;
    for (const auto& [key, offset] : storage.delta()->hostPrimaryKeys(table)) {
        EXPECT_TRUE(hostKeys.insert(key).second);
    }
    auto r = c.query("MATCH (u:U) RETURN u.id");
    ASSERT_TRUE(r->isSuccess());
    for (uint64_t i = 0; i < r->getNumRows(); i++) {
        const Value v = r->getValue(i, 0);
        gpuKeys.insert(*storage::encodeKey({v}));
    }
    EXPECT_EQ(hostKeys, gpuKeys);
    // The UNIQUE index (I2) agrees with a scan after all those merges.
    for (int m = 0; m < 12; m++) {
        const auto email = "'m" + std::to_string(m) + "'";
        EXPECT_EQ(rows(c, "MATCH (u:U) WHERE u.email = " + email + " RETURN u.id"),
            rows(c, "MATCH (u:U) WHERE u.email + '' = " + email + " RETURN u.id"));
    }
    const auto before = rows(c, "MATCH (u:U) RETURN u.id, u.email, u.n");
    run(c, "CALL force_checkpoint_on_close = false");
}

// CW6: cached plans are kept across merges of CPU writes. A plan made when the tables were empty or small must
// still read every row after the tables grew over several segments through the CPU path.
TEST_F(Review3Cwrite, CachedPlansReadMergedRows) {
    auto config = testConfig();
    config.segmentSizeLog2 = 4; // 16 rows a segment
    Database db(dir_.string(), config);
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY, v INT64, s STRING)");
    run(c, "CREATE REL TABLE E(FROM T TO T, w INT64)");
    run(c, "CREATE INDEX iv FOR (t:T) ON (t.v)");
    // The FTS index is created once the table has rows: on an empty table it ends the process
    // (process_probe.cpp, C_FtsIndexOnEmptyTableCrashes).
    run(c, "CREATE (:T {id: 100000, v: 1000, s: 'seed row'})");
    run(c, "CALL CREATE_FTS_INDEX('T', 'fx', ['s'])");
    const std::vector<std::string> queries = {
        "MATCH (t:T) RETURN count(*)",
        "MATCH (t:T) WHERE t.v > 5 RETURN t.id",
        "MATCH (t:T) RETURN t.id ORDER BY t.id DESC LIMIT 3",
        "MATCH (a:T)-[:E]->(b:T) RETURN a.id, b.id",
        "MATCH (a:T)-[:E]->(b:T)-[:E]->(x:T) RETURN count(*)",
        "MATCH (t:T {id: 150}) RETURN t.v",
        "MATCH (a:T), (b:T) WHERE a.v = b.id RETURN count(*)",
        "MATCH (t:T) RETURN t.v % 3, count(*)",
        "MATCH (t:T) WHERE t.v = 77 RETURN t.id",
        "MATCH (t:T) RETURN DISTINCT t.v % 5",
        "MATCH (a:T)<-[e:E]-(b:T) WHERE e.w > 10 RETURN a.id, sum(e.w)",
        "CALL QUERY_FTS_INDEX('T', 'fx', 'word7') RETURN count(*)",
    };
    const auto hitsOf = [&](const std::string& q) {
        auto p = c.prepare("CALL SHOW_PLAN_CACHE() WHERE query = $q RETURN hits");
        auto r = c.execute(p.get(), {{"q", Value(q)}});
        if (!r->isSuccess() || r->getNumRows() == 0) {
            return int64_t{-1};
        }
        const Value v = r->getValue(0, 0);
        return v.get<int64_t>();
    };
    int grown = 0;
    const auto grow = [&](int n) {
        for (int i = 0; i < n; i++, grown++) {
            const auto id = std::to_string(grown);
            run(c, "CREATE (:T {id: " + id + ", v: " + std::to_string(grown % 100) + ", s: 'word" + std::to_string(grown % 10) + " text'})");
            if (grown > 0) {
                run(c, "MATCH (a:T {id: " + id + "}), (b:T {id: " + std::to_string(grown / 2) + "}) CREATE (a)-[:E {w: " + id + "}]->(b)");
            }
        }
    };
    int reused = 0;
    for (int step = 0; step < 4; step++) {
        // Empty tables first, then 5, 40 and 200 rows: each step's plans are run again after the next growth.
        std::map<std::string, int64_t> before;
        for (const auto& q : queries) {
            (void)rows(c, q);
            (void)rows(c, q);
            before[q] = hitsOf(q);
        }
        const auto commits = db.impl().storage().delta()->stats().commits;
        grow(step == 0 ? 5 : step == 1 ? 35 : 160);
        ASSERT_GT(db.impl().storage().delta()->stats().commits, commits) << "the writes did not take the CPU path";
        for (const auto& q : queries) {
            const auto cached = rows(c, q);
            reused += hitsOf(q) > before[q];
            // The same query as another text gets a new plan.
            EXPECT_EQ(cached, rows(c, q + " /* " + std::to_string(step) + " */")) << "step " << step << ": " << q;
        }
    }
    std::cout << "runs that reused a plan made before the growth: " << reused << " of " << 4 * queries.size() << "\n";
    EXPECT_GT(reused, 0);
    EXPECT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), "361"); // 5 + 35 + 160 + 160 and the seed row
    EXPECT_EQ(rows(c, "MATCH (a:T)-[:E]->(b:T) RETURN count(*)"), "359");
}

// CW3: a group whose WAL write fails is rolled back as a whole (DeltaStore::undoPending). The log is made to fail
// with maxDBSize: large commits stop fitting first, small ones go on for a while, so failed groups and good ones
// alternate. Every thread owns its keys, so the table must equal exactly what was acknowledged.
TEST_F(Review3Cwrite, FailedGroupCommitsLeaveNoTrace) {
    {
        Database db(dir_.string(), testConfig());
        Connection c(&db);
        run(c, "CREATE NODE TABLE F(id INT64 PRIMARY KEY, v INT64, tag STRING UNIQUE, pad STRING)");
        run(c, "CREATE (:F {id: 999999, v: 0, tag: 'first', pad: 'x'})");
    }
    uint64_t bytes = 0;
    for (const auto& f : fs::recursive_directory_iterator(dir_)) {
        bytes += f.is_regular_file() ? f.file_size() : 0;
    }
    auto config = testConfig();
    config.autoCheckpoint = false;
    config.maxDBSize = bytes + (256 << 10);
    constexpr int threads = 6;
    std::vector<std::map<int64_t, int64_t>> model(threads); // id -> v of the rows each thread was told exist
    std::string before;
    {
        Database db(dir_.string(), config);
        std::atomic<int> ok{0}, full{0}, group{0};
        std::mutex errorsMutex;
        std::set<std::string> unexpected;
        std::vector<std::thread> workers;
        const std::string pad(1500, 'p');
        for (int t = 0; t < threads; t++) {
            workers.emplace_back([&, t] {
                Connection c(&db);
                std::mt19937 rng(static_cast<unsigned>(t + 11));
                auto& mine = model[t];
                int failures = 0;
                for (int i = 0; i < 4000 && failures < 150; i++) {
                    const int64_t id = t * 1000 + static_cast<int64_t>(rng() % 30);
                    const auto sid = std::to_string(id);
                    std::string q;
                    int kind = static_cast<int>(rng() % 4);
                    if (!mine.count(id)) {
                        kind = 0;
                    }
                    switch (kind) {
                    case 0:
                        if (mine.count(id)) {
                            continue;
                        }
                        q = "CREATE (:F {id: " + sid + ", v: 1, tag: 't" + sid + "', pad: '" + (rng() % 2 ? pad : std::string("s")) + "'})";
                        break;
                    case 1: q = "MATCH (f:F {id: " + sid + "}) SET f.v = f.v + 1"; break;
                    case 2: q = "MATCH (f:F {id: " + sid + "}) SET f.tag = 'u" + sid + "_" + std::to_string(i) + "', f.v = f.v + 1"; break;
                    default: q = "MATCH (f:F {id: " + sid + "}) DELETE f"; break;
                    }
                    auto r = c.query(q);
                    if (r->isSuccess()) {
                        ok++;
                        if (kind == 0) {
                            mine[id] = 1;
                        } else if (kind == 3) {
                            mine.erase(id);
                        } else {
                            mine[id]++;
                        }
                        continue;
                    }
                    failures++;
                    const auto e = r->getErrorMessage();
                    if (e.find("maxDBSize") != std::string::npos) {
                        full++;
                    } else if (e.find("could not be written to the WAL") != std::string::npos) {
                        group++;
                    } else {
                        std::lock_guard lock(errorsMutex);
                        unexpected.insert(q.substr(0, 80) + " -> " + e);
                    }
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        std::cout << "acknowledged " << ok << ", failed as the group's leader (maxDBSize) " << full
                  << ", failed with their group " << group << "\n";
        for (const auto& e : unexpected) {
            ADD_FAILURE() << "unexpected error: " << e;
        }
        EXPECT_GT(full.load(), 0);
        Connection c(&db);
        std::string expected = "999999|0";
        std::vector<std::string> lines{"999999|0"};
        for (const auto& mine : model) {
            for (const auto& [id, v] : mine) {
                lines.push_back(std::to_string(id) + "|" + std::to_string(v));
            }
        }
        std::sort(lines.begin(), lines.end());
        expected.clear();
        for (const auto& l : lines) {
            expected += (expected.empty() ? "" : "\n") + l;
        }
        EXPECT_EQ(rows(c, "MATCH (f:F) RETURN f.id, f.v"), expected);
        EXPECT_EQ(rows(c, "MATCH (f:F) RETURN count(*) - count(DISTINCT f.tag)"), "0");
        auto& storage = db.impl().storage();
        const auto table = storage.catalog()->getTable("F").id;
        std::set<std::string> hostKeys, gpuKeys;
        for (const auto& [key, offset] : storage.delta()->hostPrimaryKeys(table)) {
            EXPECT_TRUE(hostKeys.insert(key).second);
        }
        auto r = c.query("MATCH (f:F) RETURN f.id");
        ASSERT_TRUE(r->isSuccess());
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            const Value v = r->getValue(i, 0);
            gpuKeys.insert(*storage::encodeKey({v}));
        }
        EXPECT_EQ(hostKeys, gpuKeys);
        before = rows(c, "MATCH (f:F) RETURN f.id, f.v, f.tag");
        run(c, "CALL force_checkpoint_on_close = false");
    }
    config.maxDBSize = 0;
    Database db(dir_.string(), config);
    Connection c(&db);
    EXPECT_EQ(rows(c, "MATCH (f:F) RETURN f.id, f.v, f.tag"), before) << "WAL replay brought back or lost a commit";
}

} // namespace
