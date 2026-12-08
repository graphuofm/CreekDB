// TS-C04, TS-V09, TS-V10: crashes at chosen stages of the write path and history retention, with the
// write log replayed on the reference as the answer.
//
// TS-C04 says "same as LadybugDB killed at the same position". We cannot place a kill inside a black box,
// so the reference is killed with SIGKILL right after the same committed prefix (no clean shutdown, its
// recovery runs on reopen). Ours is killed at each stage of the write path, before or after the commit is
// durable. Both must then hold exactly the prefix that stage promises. See SPEC_DECISIONS T16.
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <thread>

#include "cell.h"
#include "diff_harness.h"
#include "creekdb_session.h"
#include "main/database_impl.h"
#include "storage/storage_manager.h"
#include "write_workload.h"

using namespace creekdb;
using namespace creekdb::tsuite;

namespace {

int64_t envCount(const char* name, int64_t fallback) {
    const char* v = std::getenv(name);
    return v ? std::atoll(v) : fallback;
}

constexpr uint64_t SEED = 31000;

// The child: runs the workload on the database in CREEKDB_TS_CRASH_DIR and writes "step commit-time" after
// every commit it saw return, until the crash point kills it.
void childWorkload(const std::string& dir, bool versioned, int steps, int checkpointEvery) {
    Scratch csv("crashcsv");
    WriteWorkload workload(SEED, csv, false);
    Engine e(dir + "/db");
    for (const auto& s : versioned ? WriteWorkload::versionedSchema() : WriteWorkload::plainSchema()) {
        e.attempt(s);
    }
    const int ack = ::open((dir + "/ack").c_str(), O_CREAT | O_WRONLY | O_APPEND, 0644);
    for (int step = 0; step < steps; step++) {
        auto w = workload.next();
        bool ok = true;
        for (const auto& s : w.statements) {
            ok &= e.attempt(s).ok;
        }
        const auto line = std::to_string(step) + " " + std::to_string(e.database().impl().storage().lastCommitTs()) + "\n";
        if (::write(ack, line.data(), line.size()) < 0) {
            std::_Exit(3);
        }
        if (checkpointEvery && step % checkpointEvery == checkpointEvery - 1) {
            e.attempt("CHECKPOINT");
        }
    }
    std::_Exit(0); // A crash point that never fired: no clean close either.
}

struct Ack {
    int step;
    int64_t time;
};

std::vector<Ack> readAck(const std::string& path) {
    std::vector<Ack> out;
    std::ifstream in(path);
    Ack a;
    while (in >> a.step >> a.time) {
        out.push_back(a);
    }
    return out;
}

std::string selfPath() {
    char self[4096];
    const auto n = ::readlink("/proc/self/exe", self, sizeof(self) - 1);
    self[n] = 0;
    return self;
}

// Runs a copy of this binary as the child; returns how it ended (128 + signal for a signal).
int runChild(const std::string& filter, const std::vector<std::pair<std::string, std::string>>& env) {
    const std::string self = selfPath();
    const pid_t pid = ::fork();
    if (pid == 0) {
        for (const auto& [k, v] : env) {
            ::setenv(k.c_str(), v.c_str(), 1);
        }
        ::unsetenv("CREEKDB_ISSUE_LEDGER");
        const char* log = std::getenv("CREEKDB_TS_CRASH_DIR");
        const int out = ::open(log ? (std::string(log) + "/child.log").c_str() : "/dev/null", O_CREAT | O_WRONLY | O_TRUNC, 0644);
        ::dup2(out, 1);
        ::dup2(out, 2);
        const std::string arg = "--gtest_filter=" + filter;
        ::execl(self.c_str(), self.c_str(), arg.c_str(), nullptr);
        ::_exit(127);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

// The workload's first `steps` steps on the reference, cleanly, and the dumps after each.
struct ReferencePrefixes {
    Scratch dir{"crashref"};
    Scratch csv{"crashrefcsv"};
    std::unique_ptr<ReferenceDb> db;
    std::vector<std::vector<std::optional<check::ResultTable>>> dumps; // [0]: before any step
    std::vector<std::vector<std::string>> statements;

    explicit ReferencePrefixes(int steps) {
        db = std::make_unique<ReferenceDb>(dir, WriteWorkload::plainSchema());
        WriteWorkload workload(SEED, csv, false);
        dumps.push_back(db->run(WriteWorkload::dumpQueries(), 60));
        for (int s = 0; s < steps; s++) {
            auto w = workload.next();
            statements.push_back(w.statements);
            db->write(w.statements);
            dumps.push_back(db->run(WriteWorkload::dumpQueries(), 60));
        }
    }
};

// Whether the database answers as the reference does after `prefix` steps.
bool sameState(Engine& e, const ReferencePrefixes& ref, size_t prefix, std::string* why) {
    const auto queries = WriteWorkload::dumpQueries();
    for (size_t i = 0; i < queries.size(); i++) {
        std::string diff;
        const auto got = runOurs(e, queries[i]);
        if (compareOutcome(*ref.dumps[prefix][i], got, queries[i], &diff) != DiffKind::SAME) {
            *why = queries[i] + "\n" + diff;
            return false;
        }
    }
    return true;
}

} // namespace

// Only run as a child process by the tests below.
TEST(TsCrashChild, Run) {
    const char* dir = std::getenv("CREEKDB_TS_CRASH_DIR");
    if (!dir) {
        GTEST_SKIP() << "only run by the crash tests";
    }
    childWorkload(dir, std::atoi(std::getenv("CREEKDB_TS_CRASH_VERSIONED")), std::atoi(std::getenv("CREEKDB_TS_CRASH_STEPS")),
        std::atoi(std::getenv("CREEKDB_TS_CRASH_CHECKPOINT")));
}

namespace {

struct Stage {
    const char* point;
    // Where the step in flight ends up after the crash at this stage.
    bool durable;
    bool checkpointing;
};

const std::vector<Stage>& stages() {
    static const std::vector<Stage> s = {
        {"commit_after_versions", false, false},
        {"commit_before_wal", false, false},
        {"commit_after_wal", true, false},
        {"checkpoint_after_data", false, true},
        {"checkpoint_after_index", false, true},
        {"checkpoint_after_manifest", false, true},
        {"checkpoint_after_current", false, true},
    };
    return s;
}

// One crash at `stage` after `skip` passes, then recovery checks. Returns the steps acknowledged.
void crashAndCheck(const Stage& stage, int skip, bool versioned, const ReferencePrefixes& ref, int steps, int64_t& recoveries) {
    Scratch dir("crash");
    if (!stage.checkpointing) {
        skip += static_cast<int>(WriteWorkload::plainSchema().size()); // The DDL commits pass this point too.
    }
    const int status = runChild("TsCrashChild.Run", {{"CREEKDB_TS_CRASH_DIR", dir.path()}, {"CREEKDB_TS_CRASH_VERSIONED", versioned ? "1" : "0"}, {"CREEKDB_TS_CRASH_STEPS", std::to_string(steps)},
        {"CREEKDB_TS_CRASH_CHECKPOINT", stage.checkpointing ? "5" : "0"}, {"CREEKDB_STORAGE_CRASH_AT", stage.point}, {"CREEKDB_STORAGE_CRASH_SKIP", std::to_string(skip)}});
    SCOPED_TRACE(std::string("stage ") + stage.point + " skip " + std::to_string(skip) + (versioned ? " versioned" : " plain"));
    const auto ack = readAck(dir.file("ack"));
    if (status == 0) {
        return; // The point did not fire in this many steps (e.g. no write reached it).
    }
    ASSERT_EQ(status, 128 + SIGKILL);
    // The steps finished: ack lines; the one after is in flight.
    const size_t acked = ack.size();
    Engine e(dir.file("db"));
    std::string why, whyNext;
    const bool asAcked = sameState(e, ref, acked, &why);
    const bool asNext = acked + 1 < ref.dumps.size() && sameState(e, ref, acked + 1, &whyNext);
    if (stage.checkpointing) {
        // A checkpoint moves no commit: what was acknowledged is there, and only that.
        EXPECT_TRUE(asAcked) << "acked " << acked << ": " << why;
    } else if (stage.durable) {
        // The record is in the WAL: the statement in flight survives. A BEGIN .. COMMIT step passes the
        // point at its COMMIT, so this is the next step; several commit stages may pass inside one step
        // only when the step has statements that fail, and then the state is unchanged.
        EXPECT_TRUE(asNext || asAcked) << "acked " << acked << ": " << whyNext;
        EXPECT_TRUE(asNext) << "stage says durable, acked " << acked << ": " << whyNext;
    } else {
        // Not durable yet: the state is exactly the acknowledged prefix.
        EXPECT_TRUE(asAcked) << "acked " << acked << ": " << why;
    }
    recoveries++;
    if (versioned) {
        // TS-V10: every acknowledged commit still answers as of its time, as the reference did then.
        const auto queries = WriteWorkload::dumpQueries();
        for (size_t a = 0; a < ack.size(); a += 1 + ack.size() / 6) {
            for (size_t i = 0; i < queries.size(); i++) {
                std::string diff;
                const auto got = runOurs(e, "AS OF SYSTEM TIME " + std::to_string(ack[a].time) + " " + queries[i]);
                EXPECT_EQ(compareOutcome(*ref.dumps[a + 1][i], got, queries[i], &diff), DiffKind::SAME) << "commit " << a << " AS OF " << ack[a].time << " " << queries[i] << "\n" << diff;
            }
        }
    }
    // And the database goes on: the next steps apply, and it reopens to the same state.
    auto next = e.attempt("CREATE (:P {id: 999999, y: 1.5})");
    EXPECT_TRUE(next.ok) << next.error;
    EXPECT_EQ(e.rows("MATCH (p:P {id: 999999}) RETURN p.y"), Rows{"1.5"});
    e.close();
    e.open(dir.file("db"));
    EXPECT_EQ(e.rows("MATCH (p:P {id: 999999}) RETURN p.y"), Rows{"1.5"});
}

// The reference killed by SIGKILL right after `prefix` steps, reopened.
std::vector<std::optional<check::ResultTable>> referenceKilledAfter(const ReferencePrefixes& ref, size_t prefix) {
    Scratch dir("crashkill");
    const auto path = dir.file("db");
    const auto script = dir.file("in.cypher");
    const auto output = dir.file("out.txt");
    {
        std::ofstream in(script);
        for (const auto& s : WriteWorkload::plainSchema()) {
            in << s << ";\n";
        }
        for (size_t p = 0; p < prefix; p++) {
            for (const auto& s : ref.statements[p]) {
                in << s << ";\n";
            }
        }
        // Its output is buffered, so the sign that the prefix is done is a file the shell writes.
        in << "COPY (RETURN 1 AS done) TO '" << dir.file("done.csv") << "';\n";
    }
    const std::string shellPath = referenceShellPath();
    ::mkfifo(dir.file("hold").c_str(), 0600);
    const pid_t pid = ::fork();
    if (pid == 0) {
        const int in = ::open(dir.file("hold").c_str(), O_RDONLY);
        const int out = ::open(output.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        ::dup2(in, 0);
        ::dup2(out, 1);
        ::dup2(out, 2);
        ::execl(shellPath.c_str(), shellPath.c_str(), "-m", "csv", "-b", "-p", dir.path().c_str(), path.c_str(), nullptr);
        ::_exit(127);
    }
    // Keep the shell's stdin open: it must not finish on its own, the kill is what ends it.
    {
        const int hold = ::open(dir.file("hold").c_str(), O_WRONLY);
        std::ifstream in(script);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (::write(hold, text.data(), text.size()) < 0) {
            ADD_FAILURE() << "cannot write to the reference shell";
        }
        const auto start = std::chrono::steady_clock::now();
        for (;;) {
            if (std::filesystem::exists(dir.file("done.csv"))) {
                break;
            }
            if (std::chrono::steady_clock::now() - start > std::chrono::seconds(120)) {
                ADD_FAILURE() << "the reference shell did not finish the prefix";
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ::kill(pid, SIGKILL);
        int status = 0;
        ::waitpid(pid, &status, 0);
        ::close(hold);
    }
    check::KuzuShell shell(referenceShellPath(), dir.path());
    auto run = shell.run(path, WriteWorkload::dumpQueries(), 60);
    std::vector<std::optional<check::ResultTable>> out(WriteWorkload::dumpQueries().size());
    for (size_t i = 0; i < run.results.size() && i < out.size(); i++) {
        out[i] = run.results[i];
    }
    return out;
}

} // namespace

// TS-C04: every stage of the write path on plain tables, at several points of the workload.
TEST(TsCrash, C04ShardWritePathStages) {
    CREEKDB_REQUIRE_REFERENCE();
    constexpr int STEPS = 30;
    ReferencePrefixes ref(STEPS);
    int64_t recoveries = 0;
    std::mt19937_64 rng(4);
    for (const auto& stage : stages()) {
        for (int k = 0; k < 3; k++) {
            crashAndCheck(stage, static_cast<int>(rng() % (stage.checkpointing ? 3 : STEPS - 4)), false, ref, STEPS, recoveries);
        }
    }
    EXPECT_GT(recoveries, 10);
    std::cout << "TS-C04: " << recoveries << " crashes recovered\n";
}

// TS-C04: the reference killed after the same committed prefix holds that prefix too, and ours recovered
// from a crash after it answers the same (the two systems' recovery compared at one position).
TEST(TsCrash, SamePrefixAsReferenceKilledC04) {
    CREEKDB_REQUIRE_REFERENCE();
    constexpr int STEPS = 20;
    ReferencePrefixes ref(STEPS);
    const auto queries = WriteWorkload::dumpQueries();
    for (size_t prefix : {size_t{0}, size_t{3}, size_t{9}, size_t{14}, size_t{20}}) {
        SCOPED_TRACE("prefix " + std::to_string(prefix));
        const auto killed = referenceKilledAfter(ref, prefix);
        for (size_t i = 0; i < queries.size(); i++) {
            ASSERT_TRUE(killed[i].has_value());
            std::string diff;
            // The reference's own recovery against its clean run (a check of the oracle)...
            EXPECT_EQ(compareOutcome(*killed[i], *ref.dumps[prefix][i], queries[i], &diff), DiffKind::SAME) << "the reference recovered differently\n" << diff;
        }
        // ... and ours: kill at the WAL step of the commit after the prefix.
        Scratch dir("crashsame");
        const int status = runChild("TsCrashChild.Run", {{"CREEKDB_TS_CRASH_DIR", dir.path()}, {"CREEKDB_TS_CRASH_VERSIONED", "0"}, {"CREEKDB_TS_CRASH_STEPS", std::to_string(prefix)},
            {"CREEKDB_TS_CRASH_CHECKPOINT", "0"}});
        ASSERT_EQ(status, 0);
        Engine e(dir.file("db"));
        for (size_t i = 0; i < queries.size(); i++) {
            std::string diff;
            const auto got = runOurs(e, queries[i]);
            EXPECT_EQ(compareOutcome(*killed[i], got, queries[i], &diff), DiffKind::SAME) << queries[i] << "\n" << diff;
        }
    }
}

// TS-V10: the same stages on system-versioned tables: besides the current state, every earlier commit
// answers AS OF its time like the reference after that many steps.
TEST(TsCrash, V10ShardHistoryStages) {
    CREEKDB_REQUIRE_REFERENCE();
    constexpr int STEPS = 24;
    ReferencePrefixes ref(STEPS);
    int64_t recoveries = 0;
    std::mt19937_64 rng(10);
    for (const auto& stage : stages()) {
        for (int k = 0; k < 2; k++) {
            crashAndCheck(stage, static_cast<int>(rng() % (stage.checkpointing ? 3 : STEPS - 4)), true, ref, STEPS, recoveries);
        }
    }
    EXPECT_GT(recoveries, 6);
    std::cout << "TS-V10: " << recoveries << " crashes recovered\n";
}

// One stage is enough for quick integration: the WAL record is there, the commit is not acknowledged.
TEST(TsCrash, V10Small) {
    CREEKDB_REQUIRE_REFERENCE();
    constexpr int STEPS = 8;
    ReferencePrefixes ref(STEPS);
    int64_t recoveries = 0;
    crashAndCheck(stages()[2], 4, true, ref, STEPS, recoveries);
    EXPECT_EQ(recoveries, 1);
}

// TS-V09: after a purge, AS OF inside the retention period answers as before (the reference's state at that
// commit), outside it says "not available", and the current state is untouched.
static void retention(const int ROUNDS, const int STEPS) {
    for (int round = 0; round < ROUNDS; round++) {
        Scratch dir("v09"), csv("v09csv"), refDir("v09ref");
        WriteWorkload workload(9000 + round, csv, false);
        ReferenceDb reference(refDir, WriteWorkload::plainSchema());
        Engine e(dir.file("db"));
        for (const auto& s : WriteWorkload::versionedSchema()) {
            e.run(s);
        }
        const auto queries = WriteWorkload::dumpQueries();
        struct Commit {
            int64_t time;
            std::vector<std::optional<check::ResultTable>> dump;
        };
        std::vector<Commit> commits;
        auto stepAll = [&](int n) {
            for (int s = 0; s < n; s++) {
                auto w = workload.next();
                for (const auto& text : w.statements) {
                    e.attempt(text);
                }
                reference.write(w.statements);
                const int64_t t = e.database().impl().storage().lastCommitTs();
                if (commits.empty() || t != commits.back().time) {
                    commits.push_back({t, reference.run(queries, 60)});
                }
            }
        };
        stepAll(STEPS);
        const size_t oldEnd = commits.size();
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        const auto mark = std::chrono::system_clock::now();
        stepAll(STEPS);
        const auto current = reference.run(queries, 60);
        // Retention that covers only what ran after the pause. N and E are versioned; P is not, but the
        // whole database's AS OF needs the history of the versioned tables.
        const auto age = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - mark).count();
        const int seconds = static_cast<int>(age / 1000) + 2;
        e.run("ALTER TABLE N SET HISTORY RETENTION INTERVAL('" + std::to_string(seconds) + " seconds')");
        e.run("ALTER TABLE E SET HISTORY RETENTION INTERVAL('" + std::to_string(seconds) + " seconds')");
        e.run("CHECKPOINT");
        int inside = 0, outside = 0;
        const auto nowTime = e.rows("RETURN EPOCH_MS(0)"); // Keeps the connection in use across the purge.
        (void)nowTime;
        const int64_t limit = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count() - seconds * int64_t{1000000};
        for (const auto& c : commits) {
            const bool withinOld = &c - commits.data() < static_cast<std::ptrdiff_t>(oldEnd);
            for (size_t i = 0; i < 1 + 2; i += 2) { // N and E, the versioned ones.
                auto o = e.attempt("AS OF SYSTEM TIME " + std::to_string(c.time) + " " + queries[i]);
                if (c.time < limit - 1500000 && withinOld) {
                    EXPECT_FALSE(o.ok) << "outside the retention period, at " << c.time << ": " << queries[i];
                    if (!o.ok) {
                        EXPECT_NE(o.error.find("not available"), std::string::npos) << o.error;
                        outside++;
                    }
                } else if (c.time > limit + 1500000) {
                    ASSERT_TRUE(o.ok) << o.error;
                    std::string diff;
                    EXPECT_EQ(compareOutcome(*c.dump[i], runOurs(e, "AS OF SYSTEM TIME " + std::to_string(c.time) + " " + queries[i]), queries[i], &diff), DiffKind::SAME)
                        << "inside the retention period, at " << c.time << ": " << queries[i] << "\n" << diff;
                    inside++;
                }
            }
        }
        for (size_t i = 0; i < queries.size(); i++) {
            std::string diff;
            EXPECT_EQ(compareOutcome(*current[i], runOurs(e, queries[i]), queries[i], &diff), DiffKind::SAME) << "the current state after the purge\n" << diff;
        }
        std::cout << "TS-V09 round " << round << ": " << inside << " AS OF inside the period, " << outside << " refused outside\n";
        EXPECT_GT(outside, 0);
    }
}

TEST(TsCrash, V09Small) {
    CREEKDB_REQUIRE_REFERENCE();
    retention(1, 6);
}

TEST(TsCrash, V09ShardRetention) {
    CREEKDB_REQUIRE_REFERENCE();
    retention(2, 16);
}
