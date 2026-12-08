// TS-T01..T06 and TS-V04: the temporal path queries through creekdb::Connection against R1.
#include <chrono>
#include <cmath>
#include <numeric>

#include "path_sweep.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::tsuite;
using creekdb::temporal::testing::randomGraph;

namespace {

constexpr auto OUT = PathDirection::OUT;
constexpr auto IN = PathDirection::IN;

// Every vertex at every time in [lo, hi]: one call is one batch of all of them.
std::vector<SeedParams> allSeeds(const ref::TemporalGraph& g, int64_t lo, int64_t hi, int64_t deadlineAfter,
    int64_t delta, int64_t window) {
    std::vector<SeedParams> s;
    for (int32_t v = 0; v < g.numVertices; v++) {
        for (int64_t t = lo; t <= hi; t++) {
            s.push_back({v, t, t + deadlineAfter, delta, window});
        }
    }
    return s;
}

} // namespace

// TS-T01: all ten queries on G0..G3, every vertex, tau0 in [-1, 11], both directions, strict and
// non-strict, a range of parameters.
namespace {

// One fixture in one load style; together 8360 calls, about 830 s on a busy GPU, so eight tests.
void t01Fixture(int gi, bool eventTime, const std::vector<int64_t>& params = {0, 1, 3, 5, 9}) {
    const ref::TemporalGraph fixtures[] = {ref::fixtureG0(), ref::fixtureG1(), ref::fixtureG2(), ref::fixtureG3()};
    const auto& g = fixtures[gi];
    Failures failures("ts_t01");
    int64_t compared = 0;
    {
        {
            Scratch dir("t01");
            Engine e;
            loadTemporalGraph(e, dir, g, LoadStyle{eventTime});
            PathSweep sweep(e, g, eventTime ? "Transfer" : "TG", failures,
                "G" + std::to_string(gi) + (eventTime ? " event time" : " projected"));
            for (int64_t param : params) {
                const auto seeds = allSeeds(g, -1, 11, param, param, param);
                for (auto dir2 : {OUT, IN}) {
                    for (bool strict : {true, false}) {
                        for (auto rule : {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::WAIT, TimeRule::BWD, TimeRule::BWD_WINDOW}) {
                            sweep.reach(seeds, rule, dir2, strict);
                        }
                        for (auto rule : {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::BWD}) {
                            for (int32_t k : {0, 1, 2, 3, 6}) {
                                sweep.khop(seeds, rule, dir2, strict, k);
                            }
                        }
                        sweep.reachWait(seeds, dir2, strict);
                        for (int32_t k : {1, 2, 4, 6}) {
                            sweep.count(seeds, TimeRule::FWD, dir2, strict, k);
                            sweep.count(seeds, TimeRule::DEADLINE, dir2, strict, k);
                            sweep.count(seeds, TimeRule::WAIT, dir2, strict, k);
                        }
                        for (auto fanouts : {std::vector<int32_t>{1}, {2}, {2, 2}, {1, 1}, {3, 2, 1}}) {
                            sweep.sample(seeds, fanouts, dir2, strict, ref::SampleOrder::LAST);
                            sweep.sample(seeds, fanouts, dir2, strict, ref::SampleOrder::FIRST);
                        }
                        sweep.walk(seeds, 3, TimeRule::FWD, dir2, strict, 42);
                        sweep.walk(seeds, 5, TimeRule::DEADLINE, dir2, strict, 7);
                        for (int32_t v = 0; v < g.numVertices; v++) {
                            sweep.series(v, {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, param, dir2, strict);
                        }
                    }
                    sweep.asof(seeds, dir2);
                }
                for (bool strict : {true, false}) {
                    for (int32_t k : {1, 2, 3, 4, 6}) {
                        sweep.cycle(seeds, k, strict);
                    }
                }
                sweep.triangles(seeds);
            }
            compared += sweep.compared();
            EXPECT_EQ(sweep.skipped(), 0);
        }
    }
    EXPECT_EQ(failures.count(), 0);
    std::cout << "TS-T01 G" << gi << (eventTime ? " event time: " : " projected: ") << compared << " calls compared, " << failures.count() << " different\n";
}

} // namespace

TEST(TsPaths, T01Small) { t01Fixture(1, false, {3}); }
TEST(TsPaths, T01ShardG0Projected) { t01Fixture(0, false); }
TEST(TsPaths, T01ShardG0EventTime) { t01Fixture(0, true); }
TEST(TsPaths, T01ShardG1Projected) { t01Fixture(1, false); }
TEST(TsPaths, T01ShardG1EventTime) { t01Fixture(1, true); }
TEST(TsPaths, T01ShardG2Projected) { t01Fixture(2, false); }
TEST(TsPaths, T01ShardG2EventTime) { t01Fixture(2, true); }
TEST(TsPaths, T01ShardG3Projected) { t01Fixture(3, false); }
TEST(TsPaths, T01ShardG3EventTime) { t01Fixture(3, true); }

namespace {

std::vector<SeedParams> randomSeeds(std::mt19937_64& rng, const ref::TemporalGraph& g, int maxQ) {
    std::vector<SeedParams> s;
    const int n = 1 + static_cast<int>(rng() % maxQ);
    for (int q = 0; q < n; q++) {
        SeedParams p;
        p.v = static_cast<int32_t>(rng() % g.numVertices);
        p.t0 = static_cast<int64_t>(rng() % 23) - 1;
        p.deadline = p.t0 + static_cast<int64_t>(rng() % 15);
        p.delta = static_cast<int64_t>(rng() % 7);
        p.window = static_cast<int64_t>(rng() % 9);
        s.push_back(p);
    }
    return s;
}

template<typename T>
T choose(std::mt19937_64& rng, std::initializer_list<T> xs) {
    return *(xs.begin() + rng() % xs.size());
}

// One round of all the queries with random parameters.
void randomRound(PathSweep& sweep, std::mt19937_64& rng, const ref::TemporalGraph& g) {
    const auto dir = [&] { return rng() % 2 ? OUT : IN; };
    const auto strict = [&] { return rng() % 4 != 0; };
    auto s = randomSeeds(rng, g, 8);
    for (auto rule : {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::WAIT, TimeRule::BWD, TimeRule::BWD_WINDOW}) {
        sweep.reach(s, rule, dir(), strict());
    }
    sweep.khop(s, choose(rng, {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::BWD}), dir(), strict(),
        static_cast<int32_t>(rng() % 6));
    sweep.reachWait(s, dir(), strict());
    sweep.cycle(s, 1 + static_cast<int32_t>(rng() % 5), strict());
    std::vector<int32_t> fanouts(1 + rng() % 3);
    for (auto& f : fanouts) {
        f = 1 + static_cast<int32_t>(rng() % 3);
    }
    sweep.sample(s, fanouts, dir(), strict(), choose(rng, {ref::SampleOrder::LAST, ref::SampleOrder::FIRST}));
    sweep.sampleRandom(s, fanouts, dir(), strict(), choose(rng, {temporal::Policy::UNIFORM, temporal::Policy::UNIFORM_NR}),
        static_cast<int64_t>(rng() >> 1));
    sweep.walk(s, 1 + static_cast<int32_t>(rng() % 6), choose(rng, {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::BWD}),
        dir(), strict(), static_cast<int64_t>(rng() >> 1));
    std::vector<int64_t> times;
    for (const auto& p : s) {
        times.push_back(p.t0);
    }
    sweep.series(s[0].v, times, static_cast<int64_t>(rng() % 12), dir(), strict());
    sweep.count(s, choose(rng, {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::WAIT}), dir(), strict(),
        1 + static_cast<int32_t>(rng() % 5));
    sweep.triangles(s);
    sweep.asof(s, dir());
}

} // namespace

// TS-T02: 1000 random small graphs x all queries x random parameters, through the whole engine. The
// graphs load by COPY in several ways: projected or EVENT TIME, whole or in two parts with a query in
// between (the temporal topology is then extended), now and then on disk with a checkpoint and a
// reopen. Different graphs are archived.
class TsT02 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsT02, ::testing::Range(0, 5));
INSTANTIATE_TEST_SUITE_P(Small, TsT02, ::testing::Values(-1));

TEST_P(TsT02, AgainstR1) {
    const int GRAPHS = sized(40, 2); // 5 shards: 200 graphs (spec 1000, lead decision 2026-11-02).
    Failures failures("ts_t02");
    std::mt19937_64 rng(20261102 + shard());
    int64_t compared = 0, skipped = 0, edges = 0, selfLoops = 0;
    for (int iter = 0; iter < GRAPHS && failures.count() < 50; iter++) {
        const auto g = randomGraph(rng, 20, 60, 20);
        edges += static_cast<int64_t>(g.edges.size());
        for (const auto& x : g.edges) {
            selfLoops += x.src == x.dst;
        }
        LoadStyle style;
        style.eventTime = rng() % 2;
        style.split = rng() % 3 == 0 && !g.edges.empty() ? static_cast<int>(rng() % g.edges.size()) : 0;
        Scratch dir("t02");
        const bool onDisk = iter % 16 == 7;
        Engine e(onDisk ? dir.file("db") : ":memory:");
        loadTemporalGraph(e, dir, g, style);
        if (onDisk) {
            e.run("CHECKPOINT");
            e.close();
            e.open(dir.file("db"));
            if (!style.eventTime) {
                // Projections are per database object, not persistent.
                e.run("CALL PROJECT_TEMPORAL_GRAPH('TG', ['Account'], ['Transfer'], 'ts', 'w')");
            }
        }
        PathSweep sweep(e, g, style.eventTime ? "Transfer" : "TG", failures,
            "graph " + std::to_string(iter) + " seed " + std::to_string(20261102 + shard()) + " eventTime=" + std::to_string(style.eventTime) +
                " split=" + std::to_string(style.split) + " disk=" + std::to_string(onDisk));
        for (int round = 0; round < 2; round++) {
            randomRound(sweep, rng, g);
        }
        compared += sweep.compared();
        skipped += sweep.skipped();
    }
    EXPECT_EQ(failures.count(), 0);
    EXPECT_LT(skipped, 12);
    std::cout << "TS-T02 shard " << GetParam() << ": " << GRAPHS << " graphs, " << edges << " edges (" << selfLoops << " self loops), " << compared
              << " calls compared, " << skipped << " skipped by the R1 walk limit, " << failures.count() << " different\n";
}

namespace {

// Rows of a call as (q, rest of the row).
std::map<int64_t, Rows> byQuery(const Rows& rows) {
    std::map<int64_t, Rows> m;
    for (const auto& r : rows) {
        const auto bar = r.find('|');
        m[std::stoll(r.substr(0, bar))].push_back(bar == std::string::npos ? "" : r.substr(bar + 1));
    }
    for (auto& [q, v] : m) {
        std::sort(v.begin(), v.end());
    }
    return m;
}

using TimeMap = std::map<int64_t, int64_t>;

// (node key) -> first time column of the rest of the row.
TimeMap nodeTimes(const Rows& rest) {
    TimeMap m;
    for (const auto& r : rest) {
        const auto a = r.find('|');
        const auto b = r.find('|', a + 1);
        m[std::stoll(r.substr(0, a))] = std::stoll(r.substr(a + 1, b - a - 1));
    }
    return m;
}

std::map<int64_t, Rows> shiftQueries(const std::map<int64_t, Rows>& m, const std::vector<int>& perm) {
    std::map<int64_t, Rows> out;
    for (const auto& [q, rows] : m) {
        out[perm[q]] = rows;
    }
    return out;
}

// Calls of the metamorphic checks: {function text with %S for the seed list, column list}.
struct CallShape {
    std::string call;
    std::string returns;
};

std::string withSeeds(const CallShape& c, const std::string& graph, const std::string& seeds) {
    return "CALL " + c.call.substr(0, c.call.find("%G")) + "'" + graph + "'" + ", seeds := " + seeds +
           c.call.substr(c.call.find("%G") + 2) + ") RETURN " + c.returns;
}

const std::vector<CallShape>& deterministicCalls() {
    static const std::vector<CallShape> calls = {
        {"T_REACH(%G, mode := 'FWD'", "q, node.id, arrival, hops"},
        {"T_REACH(%G, mode := 'DEADLINE'", "q, node.id, arrival, hops"},
        {"T_REACH(%G, mode := 'WAIT'", "q, node.id, arrival, hops"},
        {"T_REACH(%G, mode := 'BWD', dir := 'IN'", "q, node.id, arrival, hops"},
        {"T_REACH(%G, mode := 'BWD_WINDOW', dir := 'IN'", "q, node.id, arrival, hops"},
        {"T_KHOP(%G, k := 3", "q, node.id, arrival, hops"},
        {"T_CYCLE(%G, k := 4", "q, return_time, hops"},
        {"T_SAMPLE_RECENT(%G, fanouts := [2, 2]", "q, layer, node.id, tau, nbr.id, t, rel.eid"},
        {"T_COUNT_PATHS(%G, k := 3", "q, node.id, count"},
        {"T_TRIANGLES(%G", "q, b.id, c.id, t1, t2, t3, r1.eid, r2.eid, r3.eid"},
        {"T_ASOF(%G, dir := 'OUT'", "q, nbr.id, t, rel.eid"},
        {"T_FASTEST(%G", "q, node.id, duration, departure, arrival, hops"},
        {"T_SHORTEST(%G", "q, node.id, hops, arrival"},
        {"T_WSHORTEST(%G", "q, node.id, cost, arrival, hops"},
    };
    return calls;
}

// Loads a graph into a fresh engine.
struct LoadedEngine {
    Scratch dir{"t03"};
    Engine engine;
    LoadedEngine(const ref::TemporalGraph& g, bool eventTime) { loadTemporalGraph(engine, dir, g, LoadStyle{eventTime}); }
};

} // namespace

// TS-T03: the metamorphic relations, through the engine, with no oracle but the engine itself.
//   batch invariance: a batch = its queries one by one;
//   seed permutation; duplicated seeds;
//   time shift: all times + c shifts arrivals by c, everything else stays (queries without randomness);
//   adding edges: reachability only grows, earliest arrivals only get earlier, path counts only grow;
//   strict is a subset of non-strict; k hops are a subset of k + 1 hops.
class TsT03 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsT03, ::testing::Range(0, 4));
INSTANTIATE_TEST_SUITE_P(Small, TsT03, ::testing::Values(-1));

TEST_P(TsT03, MetamorphicRelations) {
    const int GRAPHS = sized(10, 1); // 4 shards: 40 graphs.
    std::mt19937_64 rng(31337 + shard());
    int64_t checks = 0;
    for (int iter = 0; iter < GRAPHS; iter++) {
        SCOPED_TRACE("graph " + std::to_string(iter));
        auto g = randomGraph(rng, 20, 60, 20);
        const bool eventTime = rng() % 2;
        const std::string graph = eventTime ? "Transfer" : "TG";
        LoadedEngine base(g, eventTime);
        auto seeds = randomSeeds(rng, g, sized(10, 3));
        const int numQ = static_cast<int>(seeds.size());

        // Batch invariance, permutation and duplication.
        std::vector<int> perm(numQ);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<SeedParams> permuted(numQ), doubled;
        for (int q = 0; q < numQ; q++) {
            permuted[perm[q]] = seeds[q];
        }
        for (int q = 0; q < numQ; q++) {
            doubled.push_back(seeds[q]);
            doubled.push_back(seeds[q]);
        }
        for (const auto& c : deterministicCalls()) {
            const auto batch = byQuery(base.engine.rows(withSeeds(c, graph, seedList(seeds))));
            for (int q = 0; q < numQ; q++) {
                const auto alone = byQuery(base.engine.rows(withSeeds(c, graph, seedList({seeds[q]}))));
                const Rows want = batch.count(q) ? batch.at(q) : Rows{};
                const Rows got = alone.count(0) ? alone.at(0) : Rows{};
                ASSERT_EQ(got, want) << "batch invariance, query " << q << ": " << withSeeds(c, graph, seedList(seeds));
            }
            ASSERT_EQ(byQuery(base.engine.rows(withSeeds(c, graph, seedList(permuted)))), shiftQueries(batch, perm))
                << "permutation: " << withSeeds(c, graph, seedList(permuted));
            std::map<int64_t, Rows> twice;
            for (const auto& [q, rows] : batch) {
                twice[2 * q] = rows;
                twice[2 * q + 1] = rows;
            }
            ASSERT_EQ(byQuery(base.engine.rows(withSeeds(c, graph, seedList(doubled)))), twice)
                << "duplicates: " << withSeeds(c, graph, seedList(doubled));
            checks += 3;
        }

        // Batch invariance with randomness: q is the identity of a query (guide/01 §9, SPEC_DECISIONS
        // T15), so running other seeds around query q must not change q's walk or samples.
        std::vector<SeedParams> others = randomSeeds(rng, g, 10);
        others.resize(numQ, seeds[0]);
        for (const std::string call :
            {"T_WALK('" + graph + "', length := 4, rng_seed := 99, seeds := ",
                "T_SAMPLE_RECENT('" + graph + "', fanouts := [2, 2], policy := 'UNIFORM', rng_seed := 99, seeds := ",
                "T_SAMPLE_RECENT('" + graph + "', fanouts := [2, 2], policy := 'UNIFORM_NR', rng_seed := 99, seeds := ",
                "T_SAMPLE_RECENT('" + graph + "', fanouts := [2, 2], policy := 'EXP', lambda := 0.5, rng_seed := 99, seeds := "}) {
            const std::string tail = call.rfind("T_WALK", 0) == 0 ? ") RETURN q, step, node.id, t, rel.eid" :
                                                                    ") RETURN q, layer, node.id, tau, nbr.id, t, rel.eid";
            const auto batch = byQuery(base.engine.rows("CALL " + call + seedList(seeds) + tail));
            for (int q = 0; q < numQ; q++) {
                auto mixed = others;
                mixed[q] = seeds[q];
                const auto got = byQuery(base.engine.rows("CALL " + call + seedList(mixed) + tail));
                ASSERT_EQ(got.count(q) ? got.at(q) : Rows{}, batch.count(q) ? batch.at(q) : Rows{})
                    << "the neighbours in the batch changed query " << q << ": " << call << seedList(seeds);
                checks++;
            }
        }

        // Time shift.
        const int64_t shift = (rng() % 2 ? 1 : -1) * static_cast<int64_t>(1 + rng() % 100000);
        auto shifted = g;
        for (auto& x : shifted.edges) {
            x.t += shift;
        }
        auto shiftedSeeds = seeds;
        for (auto& p : shiftedSeeds) {
            p.t0 += shift;
            p.deadline += shift;
        }
        LoadedEngine moved(shifted, eventTime);
        const std::vector<std::pair<CallShape, std::vector<int>>> timeCols = {
            // Columns (after q) holding times.
            {{"T_REACH(%G, mode := 'FWD'", "q, node.id, arrival, hops"}, {1}},
            {{"T_REACH(%G, mode := 'DEADLINE'", "q, node.id, arrival, hops"}, {1}},
            {{"T_REACH(%G, mode := 'WAIT'", "q, node.id, arrival, hops"}, {1}},
            {{"T_REACH(%G, mode := 'BWD', dir := 'IN'", "q, node.id, arrival, hops"}, {1}},
            {{"T_REACH(%G, mode := 'BWD_WINDOW', dir := 'IN'", "q, node.id, arrival, hops"}, {1}},
            {{"T_KHOP(%G, k := 3", "q, node.id, arrival, hops"}, {1}},
            {{"T_CYCLE(%G, k := 4", "q, return_time, hops"}, {0}},
            {{"T_SAMPLE_RECENT(%G, fanouts := [2, 2]", "q, layer, node.id, tau, nbr.id, t, rel.eid"}, {2, 4}},
            {{"T_COUNT_PATHS(%G, k := 3", "q, node.id, count"}, {}},
            {{"T_TRIANGLES(%G", "q, b.id, c.id, t1, t2, t3, r1.eid, r2.eid, r3.eid"}, {2, 3, 4}},
            {{"T_ASOF(%G, dir := 'OUT'", "q, nbr.id, t, rel.eid"}, {1}},
            {{"T_FASTEST(%G", "q, node.id, duration, departure, arrival, hops"}, {2, 3}},
            {{"T_SHORTEST(%G", "q, node.id, hops, arrival"}, {2}},
            {{"T_WSHORTEST(%G", "q, node.id, cost, arrival, hops"}, {2}},
        };
        for (const auto& [c, cols] : timeCols) {
            auto want = byQuery(base.engine.rows(withSeeds(c, graph, seedList(seeds))));
            auto got = byQuery(moved.engine.rows(withSeeds(c, graph, seedList(shiftedSeeds))));
            for (auto& [q, rows] : want) {
                for (auto& r : rows) {
                    std::vector<std::string> parts;
                    std::stringstream ss(r);
                    for (std::string x; std::getline(ss, x, '|');) {
                        parts.push_back(x);
                    }
                    for (int col : cols) {
                        parts[col] = std::to_string(std::stoll(parts[col]) + shift);
                    }
                    r.clear();
                    for (size_t i = 0; i < parts.size(); i++) {
                        r += (i ? "|" : "") + parts[i];
                    }
                }
                std::sort(rows.begin(), rows.end());
            }
            ASSERT_EQ(got, want) << "time shift " << shift << ": " << withSeeds(c, graph, seedList(seeds));
            checks++;
        }

        // Adding edges: the reference row of every old vertex can only improve.
        auto more = g;
        for (int i = 0; i < 10; i++) {
            more.edges.push_back({static_cast<int32_t>(rng() % g.numVertices), static_cast<int32_t>(rng() % g.numVertices),
                static_cast<int64_t>(rng() % 21), static_cast<int64_t>(more.edges.size()), 1.0});
        }
        LoadedEngine bigger(more, eventTime);
        const CallShape earliest{"T_REACH(%G, mode := 'DEADLINE'", "q, node.id, arrival, hops"};
        auto before = byQuery(base.engine.rows(withSeeds(earliest, graph, seedList(seeds))));
        auto after = byQuery(bigger.engine.rows(withSeeds(earliest, graph, seedList(seeds))));
        for (auto& [q, rows] : before) {
            auto old = nodeTimes(rows), now = nodeTimes(after.at(q));
            for (auto& [v, t] : old) {
                ASSERT_TRUE(now.count(v)) << "adding edges lost a vertex";
                ASSERT_LE(now.at(v), t) << "adding edges delayed an arrival";
            }
        }
        const CallShape counts{"T_COUNT_PATHS(%G, k := 3", "q, node.id, count"};
        before = byQuery(base.engine.rows(withSeeds(counts, graph, seedList(seeds))));
        after = byQuery(bigger.engine.rows(withSeeds(counts, graph, seedList(seeds))));
        for (auto& [q, rows] : before) {
            auto old = nodeTimes(rows), now = nodeTimes(after.at(q));
            for (auto& [v, c] : old) {
                ASSERT_GE(now.at(v), c) << "adding edges lowered a path count";
            }
        }

        // Strict is a subset of non-strict; k hops are a subset of k + 1 hops.
        for (const std::string mode : {"FWD", "DEADLINE"}) {
            const CallShape strict{"T_REACH(%G, mode := '" + mode + "', strict := true", "q, node.id, arrival, hops"};
            const CallShape loose{"T_REACH(%G, mode := '" + mode + "', strict := false", "q, node.id, arrival, hops"};
            auto a = byQuery(base.engine.rows(withSeeds(strict, graph, seedList(seeds))));
            auto b = byQuery(base.engine.rows(withSeeds(loose, graph, seedList(seeds))));
            for (auto& [q, rows] : a) {
                auto ta = nodeTimes(rows), tb = nodeTimes(b.at(q));
                for (auto& [v, t] : ta) {
                    ASSERT_TRUE(tb.count(v)) << "strict reached what non-strict did not";
                    ASSERT_LE(tb.at(v), t) << "non-strict arrived later than strict";
                }
            }
            for (int32_t k = 0; k < 6; k++) {
                const CallShape ka{"T_KHOP(%G, mode := '" + mode + "', k := " + std::to_string(k), "q, node.id, arrival, hops"};
                const CallShape kb{"T_KHOP(%G, mode := '" + mode + "', k := " + std::to_string(k + 1), "q, node.id, arrival, hops"};
                auto x = byQuery(base.engine.rows(withSeeds(ka, graph, seedList(seeds))));
                auto y = byQuery(base.engine.rows(withSeeds(kb, graph, seedList(seeds))));
                for (auto& [q, rows] : x) {
                    auto tx = nodeTimes(rows), ty = nodeTimes(y.at(q));
                    for (auto& [v, t] : tx) {
                        ASSERT_TRUE(ty.count(v)) << "k hops reached what k + 1 hops did not";
                        ASSERT_LE(ty.at(v), t) << "k + 1 hops arrived later than k hops";
                    }
                }
            }
            checks += 7;
        }
    }
    std::cout << "TS-T03 shard " << GetParam() << ": " << GRAPHS << " graphs, " << checks << " relations checked\n";
}

// TS-T04, guide/04 §6.3: every illegal cell's counterexample, and the legal cells.
//   The engine answers the correct column through the Cypher surface. It refuses illegal plans; the
//   wrong answers (the "错误实现" column) come from the reference interpreter running them unchecked.
TEST(TsPaths, T04LegalityTable) {
    using Times = std::map<int32_t, int64_t>;
    Engine e0, e1, e2, e3;
    Scratch d0("t04"), d1("t04"), d2("t04"), d3("t04");
    const auto g0 = ref::fixtureG0(), g1 = ref::fixtureG1(), g2 = ref::fixtureG2(), g3 = ref::fixtureG3();
    loadTemporalGraph(e0, d0, g0, LoadStyle{true});
    loadTemporalGraph(e1, d1, g1, LoadStyle{true});
    loadTemporalGraph(e2, d2, g2, LoadStyle{true});
    loadTemporalGraph(e3, d3, g3, LoadStyle{true});
    auto times = [](Engine& e, const std::string& call) {
        Times t;
        for (const auto& r : e.rows(call + " RETURN node.id, arrival")) {
            const auto bar = r.find('|');
            t[static_cast<int32_t>(keyVertex(std::stoll(r.substr(0, bar))))] = std::stoll(r.substr(bar + 1));
        }
        return t;
    };
    auto key = [](int v) { return std::to_string(vertexKey(v)); };
    // Correct answers of §6.3, through the engine.
    EXPECT_EQ(times(e1, "CALL T_REACH_WAIT('Transfer', seeds := [{v: " + key(0) + ", t0: 0, delta: 3}], dir := 'OUT')"),
        (Times{{0, 0}, {1, 1}, {2, 2}, {3, 6}}));
    EXPECT_EQ(times(e0, "CALL T_REACH('Transfer', seeds := [{v: " + key(3) + ", t0: 6, window: 3}], mode := 'BWD_WINDOW', dir := 'IN')"),
        (Times{{3, 6}, {1, 5}, {2, 3}, {0, 1}}));
    EXPECT_EQ(times(e0, "CALL T_REACH('Transfer', seeds := [{v: " + key(0) + ", t0: 0}], mode := 'FWD', dir := 'OUT')"),
        (Times{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 6}}));
    EXPECT_EQ(times(e0, "CALL T_REACH('Transfer', seeds := [{v: " + key(0) + ", t0: 9}], mode := 'BWD', dir := 'IN')"),
        (Times{{0, 9}, {1, 5}, {2, 3}, {3, 8}, {4, 2}}));
    EXPECT_EQ(e3.rows("CALL T_COUNT_PATHS('Transfer', seeds := [{v: " + key(0) + ", t0: 0}], k := 3) RETURN node.id, count ORDER BY node.id"),
        (Rows{key(1) + "|1", key(2) + "|1", key(3) + "|2", key(4) + "|1"}));
    // L4: non-strict COUNT without k is refused, and terminates when k is given (G2, QY-08 example 2).
    {
        auto o = e2.attempt("CALL T_COUNT_PATHS('Transfer', seeds := [{v: " + key(0) + ", t0: 5}], strict := false) RETURN node.id, count");
        EXPECT_FALSE(o.ok) << "non-strict COUNT without k must be refused";
        EXPECT_EQ(sorted(e2.rows("CALL T_COUNT_PATHS('Transfer', seeds := [{v: " + key(0) +
                                 ", t0: 5}], k := 3, strict := false) RETURN node.id, count")),
            sorted(Rows{key(0) + "|1", key(1) + "|2"}));
        EXPECT_EQ(sorted(e2.rows("CALL T_COUNT_PATHS('Transfer', seeds := [{v: " + key(0) +
                                 ", t0: 5}], k := 6, strict := false) RETURN node.id, count")),
            sorted(Rows{key(0) + "|3", key(1) + "|3"}));
        // Strict from tau0 = 4 with k = 3: only v1, once.
        EXPECT_EQ(e2.rows("CALL T_COUNT_PATHS('Transfer', seeds := [{v: " + key(0) + ", t0: 4}], k := 3) RETURN node.id, count"),
            (Rows{key(1) + "|1"}));
        // Strict COUNT may go without k.
        EXPECT_EQ(e2.rows("CALL T_COUNT_PATHS('Transfer', seeds := [{v: " + key(0) + ", t0: 4}]) RETURN node.id, count"),
            (Rows{key(1) + "|1"}));
    }
    // The illegal plans: the checker refuses each, and running them anyway gives the wrong answers.
    using namespace creekdb::temporal;
    auto midMerge = [](TimeRule rule, PathDirection dir, Agg agg, int64_t param) {
        Step s{dir, rule, true, std::nullopt, std::nullopt};
        if (rule != TimeRule::FWD && rule != TimeRule::BWD) {
            s.param = Param::constant(param);
        }
        Plan p;
        p.ops = {fix({expand(s)}, MergeSpec{KEY_Q | KEY_V, agg})};
        return p;
    };
    auto wrong = [](const Plan& p, const ref::TemporalGraph& g, int32_t v, int64_t t0) {
        SeedTable seeds;
        seeds.add(v, t0);
        EXPECT_THROW(ref::runReference(p, ref::SegmentIndex(g), seeds), PlannerException);
        Times m;
        for (const auto& r : ref::runReference(p, ref::SegmentIndex(g), seeds, nullptr, false)) {
            m[r.v] = r.tau;
        }
        return m;
    };
    EXPECT_EQ(wrong(midMerge(TimeRule::WAIT, OUT, Agg::MIN_T, 3), g1, 0, 0), (Times{{0, 0}, {1, 1}, {2, 2}}));
    EXPECT_EQ(wrong(midMerge(TimeRule::BWD_WINDOW, IN, Agg::MAX_T, 3), g0, 3, 6), (Times{{3, 6}, {1, 5}, {2, 3}}));
    EXPECT_EQ(wrong(midMerge(TimeRule::FWD, OUT, Agg::MAX_T, 0), g0, 0, 0), (Times{{0, 8}, {1, 1}, {2, 4}, {3, 5}, {4, 7}}));
    EXPECT_EQ(wrong(midMerge(TimeRule::BWD, IN, Agg::MIN_T, 0), g0, 0, 9), (Times{{0, 1}, {1, 2}, {2, 3}, {3, 8}, {4, 2}}));
    // COUNT with the middle key (q, v): v4 counted twice on G3.
    {
        Plan p = planCountPaths(TimeRule::FWD, OUT, 3);
        std::get<LayeredOp>(p.ops[0].node).merge->keys = KEY_Q | KEY_V;
        SeedTable seeds;
        seeds.add(0, 0);
        EXPECT_THROW(ref::runReference(p, ref::SegmentIndex(g3), seeds), PlannerException);
        int64_t v4 = 0;
        for (const auto& r : ref::runReference(p, ref::SegmentIndex(g3), seeds, nullptr, false)) {
            if (r.v == 4) {
                v4 = r.a;
            }
        }
        EXPECT_EQ(v4, 2);
    }
    // The pruned paths under WAIT and BWD_WINDOW are refused through Cypher (TO-04, T13).
    for (const std::string fn : {"T_FASTEST", "T_SHORTEST", "T_WSHORTEST"}) {
        for (const std::string mode : {"WAIT", "BWD_WINDOW"}) {
            auto o = e0.attempt("CALL " + fn + "('Transfer', seeds := [{v: " + key(0) + ", t0: 0, delta: 3, window: 3}], mode := '" + mode +
                                "') RETURN node.id");
            EXPECT_FALSE(o.ok) << fn << " " << mode << " must be refused";
        }
    }
}

// The legal cells: FWD and DEADLINE with MIN_T, BWD with MAX_T, every vertex of G0..G3, tau0 in
// [-1, 11], strict and non-strict, through the engine, against the brute force.
TEST(TsPaths, T04ShardLegalCells) {
    Failures failures("ts_t04");
    int gi = 0;
    for (const auto& g : {ref::fixtureG0(), ref::fixtureG1(), ref::fixtureG2(), ref::fixtureG3()}) {
        Scratch dir("t04");
        Engine e;
        loadTemporalGraph(e, dir, g, LoadStyle{true});
        PathSweep sweep(e, g, "Transfer", failures, "G" + std::to_string(gi++));
        for (int64_t after : {0, 2, 4, 8, 12}) {
            const auto seeds = allSeeds(g, -1, 11, after, after, after);
            for (bool strict : {true, false}) {
                for (auto dir2 : {OUT, IN}) {
                    sweep.reach(seeds, TimeRule::FWD, dir2, strict);
                    sweep.reach(seeds, TimeRule::DEADLINE, dir2, strict);
                    sweep.reach(seeds, TimeRule::BWD, dir2, strict);
                }
            }
        }
    }
    EXPECT_EQ(failures.count(), 0);
}

// guide/04 §6.3: the Pareto pruning (FASTEST, SHORTEST, WSHORTEST) on 3000 random graphs: exact under
// the monotone rules through the engine, and really wrong under WAIT and BWD_WINDOW (the counts in the
// spec are 39 and 139 graphs for the brute force written there; the refusal is what the engine owes).
class TsT04 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsT04, ::testing::Range(0, 5));

TEST_P(TsT04, ParetoLegality) {
    constexpr int GRAPHS = 600; // 5 shards: 3000 graphs.
    Failures failures("ts_t04_pareto");
    std::mt19937_64 rng(777001 + shard());
    int64_t compared = 0, skipped = 0, wrongFastest = 0, wrongFewest = 0;
    for (int iter = 0; iter < GRAPHS && failures.count() < 50; iter++) {
        const auto g = randomGraph(rng, 12, 30, 15);
        Scratch dir("pareto");
        // Engine calls on a twentieth of the graphs (each call costs a database); the pruned reference on all.
        const bool throughEngine = iter % 20 == 0;
        auto seeds = randomSeeds(rng, g, 4);
        const auto weighted = [&] {
            auto x = g;
            for (auto& edge : x.edges) {
                edge.w = 1 + static_cast<double>(rng() % 5);
            }
            return x;
        }();
        if (throughEngine) {
            Engine e;
            loadTemporalGraph(e, dir, weighted, LoadStyle{rng() % 2 == 0});
            const std::string graph = e.attempt("CALL T_VALIDATE('Transfer') RETURN count(*)").ok ? "Transfer" : "TG";
            PathSweep sweep(e, weighted, graph, failures, "graph " + std::to_string(iter));
            for (auto rule : {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::BWD}) {
                const auto dirNow = rng() % 2 ? OUT : IN;
                const bool strict = rng() % 3 != 0;
                sweep.fastest(seeds, rule, dirNow, strict);
                sweep.shortest(seeds, rule, dirNow, strict);
                sweep.cheapest(seeds, rule, dirNow, strict);
            }
            compared += sweep.compared();
            skipped += sweep.skipped();
        }
        // The illegal cells: the same pruning under WAIT and BWD_WINDOW gives wrong answers somewhere.
        for (const auto& p : seeds) {
            try {
                bool badFast = false, badFew = false;
                for (auto rule : {TimeRule::WAIT, TimeRule::BWD_WINDOW}) {
                    const ref::PathRule r{rule, true, p.param(rule), rule == TimeRule::WAIT ? OUT : IN};
                    badFast |= ref::fastestPruned(g, r, {p.v, p.t0}) != ref::fastestPaths(g, r, {p.v, p.t0});
                    badFew |= ref::fewestHopsPruned(g, r, {p.v, p.t0}) != ref::fewestHopPaths(g, r, {p.v, p.t0});
                }
                wrongFastest += badFast;
                wrongFewest += badFew;
                if (badFast || badFew) {
                    break;
                }
            } catch (const std::runtime_error&) {
                skipped++;
            }
        }
    }
    EXPECT_EQ(failures.count(), 0);
    EXPECT_GT(wrongFastest, 0) << "the illegal cell must have counterexamples";
    EXPECT_GT(wrongFewest, 0) << "the illegal cell must have counterexamples";
    std::cout << "TS-T04 Pareto: " << GRAPHS << " graphs, " << compared << " engine calls, " << skipped << " skipped; "
              << "pruning under WAIT / BWD_WINDOW wrong on " << wrongFastest << " (fastest) and " << wrongFewest
              << " (fewest hops) graphs\n";
}

