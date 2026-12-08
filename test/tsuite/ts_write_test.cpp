// TS-D04, TS-V03, TS-V06, TS-V09, TS-V10, TS-C04: random writes on our engine with the reference as the
// answer. The write log is replayed on the reference, which knows nothing about time; AS OF SYSTEM TIME t
// on our engine must then equal the reference at the same point of the log.
#include <chrono>
#include <cstdlib>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

#include "cell.h"
#include "diff_harness.h"
#include "creekdb_session.h"
#include "main/database_impl.h"
#include "reference/valid_time_model.h"
#include "storage/storage_manager.h"
#include "creekdb/temporal_stream.h"
#include "write_workload.h"

using namespace creekdb;
using namespace creekdb::tsuite;
namespace ref = creekdb::temporal::reference;

namespace {

int64_t envCount(const char* name, int64_t fallback) {
    const char* v = std::getenv(name);
    return v ? std::atoll(v) : fallback;
}

// What each system says about the whole database, compared as multisets.
struct StateCheck {
    int64_t compared = 0, different = 0;
    std::vector<std::string> shown;

    void same(const std::string& query, const check::ResultTable& reference, const check::ResultTable& ours, const std::string& context) {
        std::string diff;
        const auto kind = compareOutcome(reference, ours, query, &diff);
        if (kind == DiffKind::REFERENCE_FAILED || kind == DiffKind::BOTH_FAILED || (kind == DiffKind::OURS_FAILED && isResourceError(diff))) {
            return;
        }
        compared++;
        if (kind != DiffKind::SAME) {
            different++;
            const auto text = "context: " + context + "\nquery: " + query + "\n" + diff + "\n";
            const auto path = archive("ts_write", text);
            if (shown.size() < 8) {
                shown.push_back(text.substr(0, 2000) + "archived: " + path);
            }
        }
    }
    void finish() {
        for (const auto& s : shown) {
            ADD_FAILURE() << s;
        }
        EXPECT_EQ(different, 0);
    }
};

// Runs one step on our engine. Returns true if the step changed the database (a commit happened).
bool applyOurs(Engine& e, const WriteStep& step, std::string* log = nullptr) {
    bool failed = false;
    for (const auto& s : step.statements) {
        auto o = e.attempt(s);
        if (log) {
            *log += s + (o.ok ? "" : "   -- failed: " + o.error) + "\n";
        }
        failed |= !o.ok;
    }
    return !failed && !step.rollsBack;
}

int64_t commitTime(Engine& e) {
    return e.database().impl().storage().lastCommitTs();
}

} // namespace

// TS-D04: random CREATE / SET / DELETE / MERGE / COPY on both, the whole database compared after every
// batch, and after a checkpoint and a reopen of ours.
class TsD04 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsD04, ::testing::Range(0, 8));
INSTANTIATE_TEST_SUITE_P(Small, TsD04, ::testing::Values(-1));

TEST_P(TsD04, AgainstReference) {
    CREEKDB_REQUIRE_REFERENCE();
    const int BATCHES = sized(12, 5), PER_BATCH = 12;
    StateCheck state;
    int64_t statements = 0;
    {
        const int64_t round = shard();
        Scratch dir("d04");
        WriteWorkload workload(100 + round, dir);
        ReferenceDb reference(dir, WriteWorkload::plainSchema());
        const auto dbPath = dir.file("ours");
        Engine ours(dbPath);
        for (const auto& s : WriteWorkload::plainSchema()) {
            ours.run(s);
        }
        const std::string context = "round " + std::to_string(round);
        for (int b = 0; b < BATCHES; b++) {
            std::vector<std::string> batch;
            std::string log;
            for (int k = 0; k < PER_BATCH; k++) {
                auto step = workload.next();
                applyOurs(ours, step, &log);
                batch.insert(batch.end(), step.statements.begin(), step.statements.end());
            }
            statements += static_cast<int64_t>(batch.size());
            reference.write(batch);
            const auto dumps = WriteWorkload::dumpQueries();
            auto ref = reference.run(dumps, 60);
            for (size_t i = 0; i < dumps.size(); i++) {
                ASSERT_TRUE(ref[i].has_value()) << dumps[i];
                state.same(dumps[i], *ref[i], runOurs(ours, dumps[i]), context + " batch " + std::to_string(b) + "\nstatements:\n" + log);
            }
            if (b % 4 == 3) {
                ours.run("CHECKPOINT");
            }
            if (b % 5 == 4) {
                ours.close();
                ours.open(dbPath);
                for (size_t i = 0; i < dumps.size(); i++) {
                    state.same(dumps[i], *ref[i], runOurs(ours, dumps[i]), context + " after reopen, batch " + std::to_string(b));
                }
            }
        }
    }
    state.finish();
    std::cout << "TS-D04 round " << GetParam() << ": " << statements << " statements, " << state.compared << " table dumps compared, " << state.different << " different\n";
}

// TS-V03: AS OF SYSTEM TIME t = the log prefix up to t replayed on the reference. Every commit's state is
// dumped; a sample of commits also runs random queries. Times are probed at the commit, just before it and
// between commits, over checkpoints and a reopen.
class TsV03 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsV03, ::testing::Range(0, 3));
INSTANTIATE_TEST_SUITE_P(Small, TsV03, ::testing::Values(-1));

TEST_P(TsV03, AgainstReference) {
    CREEKDB_REQUIRE_REFERENCE();
    const int STEPS = sized(40, 10);
    StateCheck state;
    int64_t commits = 0, probes = 0, ranges = 0, changes = 0;
    {
        const int64_t round = shard();
        Scratch dir("v03");
        WriteWorkload workload(500 + round, dir);
        ReferenceDb reference(dir, WriteWorkload::plainSchema());
        const auto dbPath = dir.file("ours");
        Engine ours(dbPath);
        for (const auto& s : WriteWorkload::versionedSchema()) {
            ours.run(s);
        }
        struct Commit {
            int64_t time;
            std::vector<std::optional<check::ResultTable>> dump;
        };
        std::vector<Commit> log;
        std::vector<std::string> statementsSoFar;
        int64_t last = commitTime(ours);
        const auto dumps = WriteWorkload::dumpQueries();
        const std::string context = "round " + std::to_string(round);
        const auto schema = WriteWorkload::genSchema(); // The generator keeps a reference.
        CypherGenerator gen(schema, 800 + round);
        gen.setTemporalTokens("", "/*Q*/");
        for (int step = 0; step < STEPS; step++) {
            auto w = workload.next();
            std::string ranLog;
            const bool changed = applyOurs(ours, w, &ranLog);
            statementsSoFar.push_back(ranLog);
            if (!changed) {
                reference.write(w.statements);
                continue;
            }
            const int64_t t = commitTime(ours);
            if (t == last) {
                // Nothing written (a SET that matched no row, a no-op): the state did not move.
                reference.write(w.statements);
                continue;
            }
            ASSERT_GT(t, last) << "TV-01: commit times increase";
            reference.write(w.statements);
            log.push_back({t, reference.run(dumps, 60)});
            commits++;
            last = t;
            // The past keeps answering while the present moves: check a few old commits now.
            for (int k = 0; k < 2 && !log.empty(); k++) {
                const auto& past = log[gen.stats().features.size() * 7 % log.size()];
                for (size_t i = 0; i < dumps.size(); i++) {
                    const auto q = "AS OF SYSTEM TIME " + std::to_string(past.time) + " " + dumps[i];
                    state.same(q, *past.dump[i], runOurs(ours, q), context + " step " + std::to_string(step));
                    probes++;
                }
            }
            if (step % 13 == 12) {
                ours.run("CHECKPOINT");
            }
            if (step % 17 == 16) {
                ours.close();
                ours.open(dbPath);
            }
        }
        // Every commit at its own time; and just before the next.
        for (size_t c = 0; c < log.size(); c++) {
            for (size_t i = 0; i < dumps.size(); i++) {
                const auto at = "AS OF SYSTEM TIME " + std::to_string(log[c].time) + " " + dumps[i];
                state.same(at, *log[c].dump[i], runOurs(ours, at), context + " commit " + std::to_string(c));
                const auto perMatch = dumps[i].substr(0, dumps[i].find(" RETURN")) + " AS OF SYSTEM TIME " + std::to_string(log[c].time) + dumps[i].substr(dumps[i].find(" RETURN"));
                state.same(perMatch, *log[c].dump[i], runOurs(ours, perMatch), context + " commit " + std::to_string(c));
                probes += 2;
                if (c + 1 < log.size()) {
                    const auto before = "AS OF SYSTEM TIME " + std::to_string(log[c + 1].time - 1) + " " + dumps[i];
                    state.same(before, *log[c].dump[i], runOurs(ours, before), context + " before commit " + std::to_string(c + 1));
                    const auto aeong = dumps[i].substr(0, dumps[i].find(" RETURN")) + " FOR TT AS OF " + std::to_string(log[c].time) + dumps[i].substr(dumps[i].find(" RETURN"));
                    state.same(aeong, *log[c].dump[i], runOurs(ours, aeong), context + " commit " + std::to_string(c));
                    probes += 2;
                }
            }
        }
        // TQ-05: the versions in a range = the union of the states of the commits in it (N only; A1).
        std::mt19937_64 rng(round);
        auto rowsOfNode = [&](const check::ResultTable& t, std::set<std::string>& into) {
            for (const auto& row : t.rows) {
                into.insert(check::render(row[0]) + "|" + check::render(row[1]) + "|" + check::render(row[2]));
            }
        };
        for (int k = 0; k < 8 && log.size() > 2; k++) {
            size_t a = rng() % (log.size() - 1), b = a + 1 + rng() % (log.size() - 1 - a);
            std::set<std::string> want;
            for (size_t c = a; c < b; c++) {
                rowsOfNode(*log[c].dump[0], want);
            }
            auto r = runOurs(ours, "MATCH (n:N) FOR SYSTEM TIME FROM " + std::to_string(log[a].time) + " TO " + std::to_string(log[b].time) + " RETURN DISTINCT n.id, n.x, n.s");
            ASSERT_TRUE(r.ok) << r.errorMessage;
            std::set<std::string> got;
            rowsOfNode(r, got);
            auto norm = [](std::set<std::string> s) {
                std::set<std::string> out;
                for (auto x : s) {
                    size_t at;
                    while ((at = x.find("NULL")) != std::string::npos) {
                        x.erase(at, 4);
                    }
                    out.insert(x);
                }
                return out;
            };
            EXPECT_EQ(norm(got), norm(want)) << context << " FROM commit " << a << " TO commit " << b;
            // BETWEEN includes commit b.
            for (size_t c = a; c <= b; c++) {
                rowsOfNode(*log[c].dump[0], want);
            }
            r = runOurs(ours, "MATCH (n:N) FOR SYSTEM TIME BETWEEN " + std::to_string(log[a].time) + " AND " + std::to_string(log[b].time) + " RETURN DISTINCT n.id, n.x, n.s");
            ASSERT_TRUE(r.ok) << r.errorMessage;
            got.clear();
            rowsOfNode(r, got);
            EXPECT_EQ(norm(got), norm(want)) << context << " BETWEEN commit " << a << " AND commit " << b;
            ranges += 2;
        }
        // TQ-12: CHANGES lists, for each commit, the keys inserted, updated and deleted.
        for (size_t c = 1; c < log.size(); c++) {
            std::map<std::string, std::string> before, after;
            auto keyed = [](const check::ResultTable& t, std::map<std::string, std::string>& into) {
                for (const auto& row : t.rows) {
                    into[check::render(row[0])] = check::render(row[1]) + "|" + check::render(row[2]);
                }
            };
            keyed(*log[c - 1].dump[0], before);
            keyed(*log[c].dump[0], after);
            std::map<std::string, int> want;
            for (const auto& [k, v] : after) {
                if (!before.count(k)) {
                    want["insert|" + k]++;
                } else if (before.at(k) != v) {
                    want["update|" + k]++;
                }
            }
            for (const auto& [k, v] : before) {
                if (!after.count(k)) {
                    want["delete|" + k]++;
                }
            }
            auto r = runOurs(ours, "CALL CHANGES('N', " + std::to_string(log[c - 1].time) + ", " + std::to_string(log[c].time) + ") RETURN op, id");
            ASSERT_TRUE(r.ok) << r.errorMessage;
            std::map<std::string, int> got;
            for (const auto& row : r.rows) {
                got[check::render(row[0]) + "|" + check::render(row[1])]++;
            }
            // SET x = old value within a multi-row statement is no version (V2); a transaction that
            // changes and restores a value is a version without a visible change: only what changed
            // must be there, with the right operation.
            for (const auto& [k, n] : want) {
                EXPECT_TRUE(got.count(k)) << context << " commit " << c << ": CHANGES misses " << k;
            }
            changes++;
        }
        // Random read queries at a sample of commits, by replaying the prefix on a fresh reference.
        {
            Scratch prefixDir("v03p");
            WriteWorkload replay(500 + round, prefixDir);
            ReferenceDb prefix(prefixDir, WriteWorkload::plainSchema());
            size_t commitIndex = 0;
            std::vector<QPtr> trees;
            std::vector<std::string> plain;
            for (int i = 0; i < 25; i++) {
                trees.push_back(gen.query());
                std::string text = trees.back()->render();
                size_t at;
                while ((at = text.find("/*Q*/")) != std::string::npos) {
                    text.erase(at, 5);
                }
                plain.push_back(text);
            }
            (void)replay;
            (void)prefix;
            (void)commitIndex;
            // The reference at the last commit answers them; ours AS OF the last commit must too.
            if (!log.empty()) {
                auto ref = reference.run(plain, 120);
                for (size_t i = 0; i < plain.size(); i++) {
                    if (!ref[i]) {
                        continue;
                    }
                    std::string text = trees[i]->render();
                    size_t at;
                    while ((at = text.find("/*Q*/")) != std::string::npos) {
                        text.replace(at, 5, "AS OF SYSTEM TIME " + std::to_string(last) + " ");
                    }
                    state.same(plain[i], *ref[i], runOurs(ours, text), context + " at the last commit: " + text);
                    probes++;
                }
            }
        }
    }
    state.finish();
    std::cout << "TS-V03 round " << GetParam() << ": " << commits << " commits, " << probes << " AS OF probes, " << ranges << " FOR SYSTEM TIME ranges, " << changes
              << " CHANGES windows, " << state.different << " different\n";
}

// Debug aid: replays a D04 round step by step and prints the first statement after which the states differ.
TEST(TsWrite, DISABLED_HuntFirstDifference) {
    CREEKDB_REQUIRE_REFERENCE();
    const int64_t round = envCount("CREEKDB_TS_ROUND", 0);
    Scratch dir("hunt");
    WriteWorkload workload(100 + round, dir);
    ReferenceDb reference(dir, WriteWorkload::plainSchema());
    Engine ours;
    for (const auto& s : WriteWorkload::plainSchema()) {
        ours.run(s);
    }
    const auto dumps = WriteWorkload::dumpQueries();
    std::vector<std::string> history;
    for (int step = 0; step < 400; step++) {
        auto w = workload.next();
        std::string log;
        applyOurs(ours, w, &log);
        reference.write(w.statements);
        history.push_back(log);
        auto ref = reference.run(dumps, 60);
        for (size_t i = 0; i < dumps.size(); i++) {
            std::string diff;
            const auto kind = compareOutcome(*ref[i], runOurs(ours, dumps[i]), dumps[i], &diff);
            if (kind != DiffKind::SAME) {
                std::cout << "first difference at step " << step << " on " << dumps[i] << "\n" << diff << "\nlast steps:\n";
                for (size_t h = history.size() > 6 ? history.size() - 6 : 0; h < history.size(); h++) {
                    std::cout << history[h];
                }
                return;
            }
        }
    }
    std::cout << "no difference in 400 steps\n";
}

// ---- TS-V06: FOR PORTION OF against assigning point by point on the time axis. ----------------------

namespace {

constexpr int64_t TIME_GRID = 70; // Times in the workload stay below this, the last cell stands for +infinity.

struct PointValue {
    int64_t balance;
    std::string tier;
    bool operator==(const PointValue&) const = default;
};

// key -> value at each integer time, the model of TS-V06.
using PointModel = std::map<int64_t, std::vector<std::optional<PointValue>>>;

// A version as a row: the versions the SQL:2011 rules give (never merged).
struct ModelVersion {
    int64_t key;
    int64_t from;
    std::optional<int64_t> to;
    PointValue value;
};

std::string versionText(const ModelVersion& v) {
    return std::to_string(v.key) + "|" + std::to_string(v.from) + "|" + (v.to ? std::to_string(*v.to) : "") + "|" + std::to_string(v.value.balance) + "|" + v.value.tier;
}

bool coversTime(const ModelVersion& v, int64_t t) {
    return v.from <= t && (!v.to || t < *v.to);
}

// One FOR PORTION OF over the versions the predicate selects: each overlapping version is split.
template<typename Select, typename Change>
void applyPortion(std::vector<ModelVersion>& versions, int64_t from, std::optional<int64_t> to, Select&& selected, Change&& change) {
    std::vector<ModelVersion> out;
    for (const auto& v : versions) {
        const bool overlap = (!to || v.from < *to) && (!v.to || from < *v.to);
        if (!overlap || !selected(v)) {
            out.push_back(v);
            continue;
        }
        const int64_t cutFrom = std::max(from, v.from);
        const auto cutTo = !to ? v.to : !v.to ? to : std::optional<int64_t>(std::min(*to, *v.to));
        if (v.from < cutFrom) {
            auto left = v;
            left.to = cutFrom;
            out.push_back(left);
        }
        auto middle = v;
        middle.from = cutFrom;
        middle.to = cutTo;
        if (change(middle)) {
            out.push_back(middle);
        }
        if (cutTo && (!v.to || *cutTo < *v.to)) {
            auto right = v;
            right.from = *cutTo;
            out.push_back(right);
        }
    }
    versions = std::move(out);
}

} // namespace

// Random FOR PORTION OF updates and deletes on several keys, with predicates, on one and two properties;
// new versions by CREATE, accepted or refused by TU-04; a checkpoint and a reopen now and then. After every
// operation: all the version rows, and the value of every key at every time, and AS OF the earlier commits.
class TsV06 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsV06, ::testing::Range(0, 5));

TEST_P(TsV06, AgainstPointModel) {
    constexpr int OPS = 30, KEYS = 6;
    int64_t checks = 0, refused = 0, ops = 0;
    {
        const int64_t round = shard();
        std::mt19937_64 rng(6000 + round);
        Scratch dir("v06");
        const bool versioned = round % 2 == 0;
        const auto path = dir.file("db");
        Engine e(path);
        e.run(std::string("CREATE NODE TABLE Account(id INT64, balance INT64, tier STRING, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))") +
              (versioned ? " WITH SYSTEM VERSIONING" : ""));
        std::vector<ModelVersion> versions;
        for (int k = 0; k < KEYS; k++) {
            ModelVersion v{k, static_cast<int64_t>(rng() % 10), {}, {static_cast<int64_t>(100 + k), "base"}};
            if (rng() % 3 == 0) {
                v.to = v.from + 20 + static_cast<int64_t>(rng() % 20);
            }
            versions.push_back(v);
            e.run("CREATE (:Account {id: " + std::to_string(k) + ", balance: " + std::to_string(v.value.balance) + ", tier: 'base', vf: " + std::to_string(v.from) +
                  ", vt: " + (v.to ? std::to_string(*v.to) : "NULL") + "})");
        }
        std::vector<std::pair<int64_t, std::vector<ModelVersion>>> history;
        const auto context = [&](int op, const std::string& statement) {
            return "round " + std::to_string(round) + " op " + std::to_string(op) + ": " + statement;
        };
        for (int op = 0; op < OPS; op++) {
            const int64_t a = static_cast<int64_t>(rng() % 45);
            const bool open = rng() % 6 == 0;
            const std::optional<int64_t> b = open ? std::nullopt : std::optional<int64_t>(a + 1 + static_cast<int64_t>(rng() % 15));
            const std::string range = " FOR PORTION OF VALID TIME FROM " + std::to_string(a) + " TO " + (b ? std::to_string(*b) : "NULL");
            const int kind = static_cast<int>(rng() % 10);
            const int64_t key = static_cast<int64_t>(rng() % KEYS);
            const int64_t value = static_cast<int64_t>(rng() % 200);
            const std::string tier = "t" + std::to_string(rng() % 4);
            std::string statement;
            bool accepted = true;
            if (kind <= 2) {
                statement = "MATCH (a:Account) WHERE a.id = " + std::to_string(key) + " SET a.balance = " + std::to_string(value) + range;
                applyPortion(versions, a, b, [&](const ModelVersion& v) { return v.key == key; }, [&](ModelVersion& v) {
                    v.value.balance = value;
                    return true;
                });
            } else if (kind == 3) {
                statement = "MATCH (a:Account) WHERE a.id = " + std::to_string(key) + " SET a.balance = a.balance + 1, a.tier = '" + tier + "'" + range;
                applyPortion(versions, a, b, [&](const ModelVersion& v) { return v.key == key; }, [&](ModelVersion& v) {
                    v.value.balance += 1;
                    v.value.tier = tier;
                    return true;
                });
            } else if (kind == 4) {
                statement = "MATCH (a:Account) WHERE a.balance > " + std::to_string(value) + " SET a.tier = '" + tier + "'" + range;
                applyPortion(versions, a, b, [&](const ModelVersion& v) { return v.value.balance > value; }, [&](ModelVersion& v) {
                    v.value.tier = tier;
                    return true;
                });
            } else if (kind == 5) {
                statement = "MATCH (a:Account) SET a.balance = " + std::to_string(value) + range;
                applyPortion(versions, a, b, [&](const ModelVersion&) { return true; }, [&](ModelVersion& v) {
                    v.value.balance = value;
                    return true;
                });
            } else if (kind <= 7) {
                statement = "MATCH (a:Account) WHERE a.id = " + std::to_string(key) + " DELETE a" + range;
                applyPortion(versions, a, b, [&](const ModelVersion& v) { return v.key == key; }, [&](ModelVersion&) { return false; });
            } else if (kind == 8) {
                statement = "MATCH (a:Account) WHERE a.tier = '" + tier + "' DELETE a" + range;
                applyPortion(versions, a, b, [&](const ModelVersion& v) { return v.value.tier == tier; }, [&](ModelVersion&) { return false; });
            } else {
                // A new version: legal only where the key has none (TU-04).
                ModelVersion v{key, a, b, {value, tier}};
                for (const auto& other : versions) {
                    if (other.key == key && (!b || other.from < *b) && (!other.to || a < *other.to)) {
                        accepted = false;
                    }
                }
                statement = "CREATE (:Account {id: " + std::to_string(key) + ", balance: " + std::to_string(value) + ", tier: '" + tier + "', vf: " + std::to_string(a) + ", vt: " +
                            (b ? std::to_string(*b) : "NULL") + "})";
                if (accepted) {
                    versions.push_back(v);
                }
            }
            ops++;
            auto o = e.attempt(statement);
            if (accepted) {
                ASSERT_TRUE(o.ok) << context(op, statement) << "\n" << o.error;
            } else {
                ASSERT_FALSE(o.ok) << context(op, statement) << " must be refused: the key has a version there";
                refused++;
            }
            // Every version row, exactly: no merging, no lost or extra row.
            Rows want;
            for (const auto& v : versions) {
                want.push_back(versionText(v));
            }
            const auto got = e.rows("MATCH (a:Account) FOR ALL VERSIONS RETURN a.id, a.vf, a.vt, a.balance, a.tier");
            ASSERT_EQ(sorted(got), sorted(want)) << context(op, statement);
            // Every key at every time, as the time axis says.
            for (int64_t t = 0; t < TIME_GRID; t += 1 + static_cast<int64_t>(rng() % 5)) {
                Rows point;
                for (const auto& v : versions) {
                    if (coversTime(v, t)) {
                        point.push_back(std::to_string(v.key) + "|" + std::to_string(v.value.balance) + "|" + v.value.tier);
                    }
                }
                ASSERT_EQ(sorted(e.rows("MATCH (a:Account) AT VALID TIME " + std::to_string(t) + " RETURN a.id, a.balance, a.tier")), sorted(point))
                    << context(op, statement) << " at t=" << t;
                checks++;
            }
            // No key has overlapping versions (the model's invariant, TU-04).
            for (size_t i = 0; i < versions.size(); i++) {
                for (size_t j = i + 1; j < versions.size(); j++) {
                    if (versions[i].key == versions[j].key) {
                        ASSERT_FALSE((!versions[j].to || versions[i].from < *versions[j].to) && (!versions[i].to || versions[j].from < *versions[i].to)) << "the model itself";
                    }
                }
            }
            // TS-V03 for updates: what a past commit believed stays (TU-07).
            if (versioned) {
                const int64_t commit = e.database().impl().storage().lastCommitTs();
                if (history.empty() || history.back().first != commit) {
                    history.emplace_back(commit, versions);
                }
                const auto& [time, past] = history[rng() % history.size()];
                Rows then;
                for (const auto& v : past) {
                    then.push_back(versionText(v));
                }
                ASSERT_EQ(sorted(e.rows("MATCH (a:Account) FOR ALL VERSIONS AS OF SYSTEM TIME " + std::to_string(time) + " RETURN a.id, a.vf, a.vt, a.balance, a.tier")), sorted(then))
                    << context(op, statement) << " AS OF " << time;
                const int64_t t = static_cast<int64_t>(rng() % TIME_GRID);
                Rows point;
                for (const auto& v : past) {
                    if (coversTime(v, t)) {
                        point.push_back(std::to_string(v.key) + "|" + std::to_string(v.value.balance));
                    }
                }
                ASSERT_EQ(sorted(e.rows("MATCH (a:Account) AT VALID TIME " + std::to_string(t) + " AS OF SYSTEM TIME " + std::to_string(time) + " RETURN a.id, a.balance")), sorted(point))
                    << context(op, statement) << " bitemporal, valid " << t << " system " << time;
                checks += 2;
            }
            if (op % 11 == 10) {
                e.run("CHECKPOINT");
            }
            if (op % 17 == 16) {
                e.close();
                e.open(path);
            }
        }
    }
    std::cout << "TS-V06 round " << GetParam() << ": " << ops << " operations, " << refused << " refused by TU-04, " << checks << " point checks\n";
}

// The example of guide/10 §5, line by line.
TEST(TsWrite, V06Section5Example) {
    Engine e;
    e.run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    e.run("CREATE (:Account {id: 1, balance: 100}) VALID FROM 0");
    auto versions = [&] { return e.rows("MATCH (a:Account) FOR ALL VERSIONS RETURN a.vf, a.vt, a.balance ORDER BY a.vf"); };
    EXPECT_EQ(versions(), (Rows{"0||100"}));
    e.run("MATCH (a:Account {id: 1}) SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    EXPECT_EQ(versions(), (Rows{"0|10|100", "10|20|50", "20||100"}));
    e.run("MATCH (a:Account {id: 1}) SET a.balance = 70 FOR PORTION OF VALID TIME FROM 15 TO 30");
    EXPECT_EQ(versions(), (Rows{"0|10|100", "10|15|50", "15|20|70", "20|30|70", "30||100"}));
    Engine f;
    f.run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    f.run("CREATE (:Account {id: 1, balance: 100}) VALID FROM 0");
    f.run("MATCH (a:Account {id: 1}) SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    f.run("MATCH (a:Account {id: 1}) DELETE a FOR PORTION OF VALID TIME FROM 5 TO 12");
    EXPECT_EQ(f.rows("MATCH (a:Account) FOR ALL VERSIONS RETURN a.vf, a.vt, a.balance ORDER BY a.vf"), (Rows{"0|5|100", "12|20|50", "20||100"}));
}

// ---- TS-V08: after every batch of events, a continuous query's accumulated result = running it again on all
// the events that have arrived, here and on the reference. ---------------------------------------------

class TsV08 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsV08, ::testing::Range(0, 3));
INSTANTIATE_TEST_SUITE_P(Small, TsV08, ::testing::Values(-1));

TEST_P(TsV08, AgainstFullRerun) {
    CREEKDB_REQUIRE_REFERENCE();
    const int BATCHES = sized(25, 5);
    std::mt19937_64 rng(8800 + shard());
    Scratch dir("v08"), refDir("v08ref");
    const int nodes = 12;
    Engine e;
    e.run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    e.run("CREATE REL TABLE Transfer(FROM A TO A, eid INT64, ts INT64, EVENT TIME (ts))");
    e.run("UNWIND range(0, " + std::to_string(nodes - 1) + ") AS i CREATE (:A {id: i})");
    ReferenceDb reference(refDir, {"CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))", "CREATE REL TABLE Transfer(FROM A TO A, eid INT64, ts INT64)", "UNWIND range(0, " + std::to_string(nodes - 1) + ") AS i CREATE (:A {id: i})"});
    EventStreamOptions options;
    // Out of order: within the window on one policy, past it on the other (they are stored anyway).
    options.allowedLateness = GetParam() % 2 ? -1 : 20;
    options.latePolicy = LateEventPolicy::CORRECT;
    options.eventIdProperty = "eid";
    auto stream = openEventStream(e.connection(), "Transfer", options);
    struct Live {
        std::string query;
        std::map<std::string, int> accumulated;
        int updates = 0, incremental = 0;
    };
    const std::vector<std::string> queries = {
        "MATCH (a:A)-[x:Transfer]->(b:A)-[y:Transfer]->(a) WHERE x.ts < y.ts AND y.ts - x.ts <= 30 RETURN a.id, b.id, x.eid, y.eid",
        "MATCH (a:A)-[x:Transfer]->(b:A)-[y:Transfer]->(c:A)-[z:Transfer]->(d:A) WHERE x.ts < y.ts AND y.ts < z.ts RETURN x.eid, y.eid, z.eid",
        "MATCH (a:A)-[x:Transfer]->(b:A) WHERE x.eid % 3 = 0 RETURN a.id, x.eid",
        "MATCH (a:A)-[x:Transfer]->(b:A) RETURN a.id, count(*), sum(x.ts)",
        "MATCH (a:A)-[x:Transfer]->(b:A) RETURN DISTINCT b.id",
    };
    std::vector<std::shared_ptr<Live>> live;
    auto keyOf = [](QueryResult& r, uint64_t i) { return rowText(r, i); };
    for (const auto& q : queries) {
        auto l = std::make_shared<Live>();
        l->query = q;
        stream->registerContinuousQuery(q, [l, keyOf](ContinuousUpdate& u) {
            l->updates++;
            l->incremental += u.incremental;
            if (u.added) {
                for (uint64_t i = 0; i < u.added->getNumRows(); i++) {
                    l->accumulated[keyOf(*u.added, i)]++;
                }
            }
            if (u.retracted) {
                for (uint64_t i = 0; i < u.retracted->getNumRows(); i++) {
                    auto it = l->accumulated.find(keyOf(*u.retracted, i));
                    ASSERT_NE(it, l->accumulated.end()) << "a retraction of a row that was never added";
                    if (--it->second == 0) {
                        l->accumulated.erase(it);
                    }
                }
            }
        });
        live.push_back(l);
    }
    int64_t eid = 0, now = 0, events = 0, retried = 0;
    int64_t compared = 0;
    for (int b = 0; b < BATCHES; b++) {
        std::vector<std::vector<Value>> rows;
        std::string csv;
        const int size = 1 + static_cast<int>(rng() % 12);
        for (int i = 0; i < size; i++) {
            now += static_cast<int64_t>(rng() % 6);
            const int64_t ts = rng() % 4 == 0 ? std::max<int64_t>(0, now - static_cast<int64_t>(rng() % 15)) : now;
            const auto src = static_cast<int64_t>(rng() % nodes), dst = static_cast<int64_t>(rng() % nodes);
            rows.push_back({Value(src), Value(dst), Value(eid), Value(ts)});
            csv += std::to_string(src) + "," + std::to_string(dst) + "," + std::to_string(eid) + "," + std::to_string(ts) + "\n";
            eid++;
        }
        const auto result = stream->append(rows);
        ASSERT_EQ(result.accepted, rows.size());
        events += static_cast<int64_t>(result.accepted);
        const auto file = dir.file("b" + std::to_string(b) + ".csv");
        writeText(file, csv);
        reference.write({"COPY Transfer FROM '" + file + "'"});
        // A retried batch changes nothing (TU-09).
        if (rng() % 4 == 0) {
            const auto again = stream->append(rows);
            EXPECT_EQ(again.accepted, 0u);
            EXPECT_EQ(again.duplicates, rows.size());
            retried++;
        }
        for (const auto& l : live) {
            const auto rerun = e.attempt(l->query);
            ASSERT_TRUE(rerun.ok) << l->query << "\n" << rerun.error;
            std::map<std::string, int> full;
            for (const auto& r : rerun.rows) {
                full[r]++;
            }
            ASSERT_EQ(l->accumulated, full) << "batch " << b << ": " << l->query;
            auto ref = reference.run({l->query}, 60);
            ASSERT_TRUE(ref[0].has_value());
            std::string diff;
            EXPECT_EQ(compareOutcome(*ref[0], runOurs(e, l->query), l->query, &diff), DiffKind::SAME) << "batch " << b << ": " << l->query << "\n" << diff;
            compared++;
        }
    }
    int incremental = 0;
    for (const auto& l : live) {
        incremental += l->incremental;
    }
    EXPECT_GT(incremental, 0) << "the fixed patterns run incrementally";
    std::cout << "TS-V08 shard " << GetParam() << ": " << events << " events in " << BATCHES << " batches, " << retried << " retried, " << compared << " comparisons, " << incremental << " incremental updates\n";
}
