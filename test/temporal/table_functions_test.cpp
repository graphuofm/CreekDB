// The ten temporal table functions on the GPU: every example of guide/01 §11 (TS-T01) and 1000
// random graphs x all queries x random parameters against R1 (TS-T02).
#include <map>
#include <random>
#include <set>

#include <cudf/column/column_view.hpp>

#include "creekdb/exception.h"
#include "gpu_test_util.h"
#include "temporal/queries.h"
#include "temporal/table_functions.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalTableFunctionTest : public GpuTest {};

constexpr auto OUT = PathDirection::OUT;
constexpr auto IN = PathDirection::IN;

// Column c of the result as int64 values (INT32 / INT64 / BOOL8).
std::vector<int64_t> col(const TableResult& r, int c) {
    auto v = r.table->view().column(c);
    std::vector<int64_t> out(v.size());
    if (v.type().id() == cudf::type_id::INT32) {
        auto h = toHost(v.data<int32_t>(), v.size());
        std::copy(h.begin(), h.end(), out.begin());
    } else {
        out = toHost(v.data<int64_t>(), v.size());
    }
    return out;
}

// Rows of the result as tuples of int64, sorted (EC-10: no output order is guaranteed).
std::vector<std::vector<int64_t>> rowsOf(const TableResult& r) {
    std::vector<std::vector<int64_t>> cols;
    for (int c = 0; c < r.table->num_columns(); ++c) {
        cols.push_back(col(r, c));
    }
    std::vector<std::vector<int64_t>> rows(r.table->num_rows());
    for (size_t i = 0; i < rows.size(); ++i) {
        for (auto& c : cols) {
            rows[i].push_back(c[i]);
        }
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

using Rows = std::vector<std::vector<int64_t>>;

SeedTable seeds1(int32_t v, int64_t tau, std::vector<std::pair<const char*, int64_t>> params = {}) {
    SeedTable s = oneSeed(v, tau);
    for (auto& [n, x] : params) {
        s.setParamAll(n, x);
    }
    return s;
}

} // namespace

TEST_F(TemporalTableFunctionTest, QY01KHop) {
    auto g = deviceGraph(ref::fixtureG0());
    auto r = tKHop(g, uploadSeeds(seeds1(0, 0), 5), 2);
    EXPECT_EQ(r.names, (std::vector<std::string>{"q", "node", "arrival", "hops"}));
    EXPECT_EQ(rowsOf(r), (Rows{{0, 0, 0, 0}, {0, 1, 1, 1}, {0, 2, 2, 2}, {0, 3, 5, 2}, {0, 4, 6, 2}}));
}

// guide/01 §1: one call, three queries; the same vertex at two times is two queries.
TEST_F(TemporalTableFunctionTest, QY02ReachBatchOfThree) {
    auto g0 = ref::fixtureG0();
    auto g = deviceGraph(g0);
    SeedTable s;
    s.add(0, 0);
    s.add(0, 3);
    s.add(4, 1);
    s.setParam("deadline", {5, 8, 7});
    auto r = tReach(g, uploadSeeds(s, 5), PathOptions{TimeRule::DEADLINE});
    Rows expect;
    for (int32_t q = 0; q < 3; ++q) {
        for (auto& a : ref::bestArrival(g0, ref::PathRule{TimeRule::DEADLINE, true, s.params[0][q], OUT},
                 ref::Seed{s.v[q], s.tau[q]}, -1)) {
            expect.push_back({q, a.v, a.time, a.hops});
        }
    }
    std::sort(expect.begin(), expect.end());
    EXPECT_EQ(rowsOf(r), expect);
    // The spec's column: D = 5 from (0, 0).
    Rows q0;
    for (auto& row : expect) {
        if (row[0] == 0) {
            q0.push_back(row);
        }
    }
    EXPECT_EQ(q0, (Rows{{0, 0, 0, 0}, {0, 1, 1, 1}, {0, 2, 2, 2}, {0, 3, 3, 3}}));
    // FWD.
    auto fwd = tReach(g, uploadSeeds(seeds1(0, 0), 5));
    EXPECT_EQ(rowsOf(fwd), (Rows{{0, 0, 0, 0}, {0, 1, 1, 1}, {0, 2, 2, 2}, {0, 3, 3, 3}, {0, 4, 6, 2}}));
}

TEST_F(TemporalTableFunctionTest, QY03ReachWait) {
    auto g = deviceGraph(ref::fixtureG1());
    auto r = tReachWait(g, uploadSeeds(seeds1(0, 0, {{"delta", 3}}), 4), OUT);
    EXPECT_EQ(rowsOf(r), (Rows{{0, 0, 0, 0}, {0, 1, 1, 1}, {0, 2, 2, 1}, {0, 3, 6, 3}}));
}

TEST_F(TemporalTableFunctionTest, QY04Cycle) {
    auto g = deviceGraph(ref::fixtureG0());
    auto s = uploadSeeds(seeds1(0, 0, {{"deadline", 10}}), 5);
    EXPECT_EQ(rowsOf(tCycle(g, s, 4)), (Rows{{0, 8, 3}}));
    EXPECT_EQ(rowsOf(tCycle(g, s, 2)), Rows{});
}

TEST_F(TemporalTableFunctionTest, QY05SampleRecent) {
    auto g = deviceGraph(ref::fixtureG0());
    auto s = uploadSeeds(seeds1(3, 9), 5);
    auto r = tSampleRecent(g, s, {2, 2});
    EXPECT_EQ(r.names, (std::vector<std::string>{"q", "layer", "node", "tau", "nbr", "t", "rel"}));
    EXPECT_EQ(rowsOf(r), (Rows{{0, 1, 3, 9, 1, 5, 3}, {0, 1, 3, 9, 2, 3, 4}, {0, 2, 1, 5, 0, 1, 0},
                             {0, 2, 2, 3, 1, 2, 2}}));
    EXPECT_EQ(rowsOf(tSampleRecent(g, s, {1, 1})), (Rows{{0, 1, 3, 9, 1, 5, 3}, {0, 2, 1, 5, 0, 1, 0}}));
}

// TS-T06: the bit-exact walk vectors of QY-06.
TEST_F(TemporalTableFunctionTest, QY06WalkTestVector) {
    auto g = deviceGraph(ref::fixtureG0());
    SeedTable s;
    for (int q = 0; q < 4; ++q) {
        s.add(0, 0);
    }
    s.setParamAll("rng_seed", 42);
    auto r = tWalk(g, uploadSeeds(s, 5), 3);
    EXPECT_EQ(rowsOf(r), (Rows{{0, 1, 1, 1, 0}, {0, 2, 2, 2, 2}, {0, 3, 4, 6, 5}, {1, 1, 2, 4, 1},
                             {1, 2, 4, 6, 5}, {2, 1, 2, 4, 1}, {2, 2, 4, 6, 5}, {3, 1, 1, 1, 0},
                             {3, 2, 2, 2, 2}, {3, 3, 4, 6, 5}}));
}

// TS-T05: 10^6 walks of length 2 from (0, 0) on G0 follow 1/4, 1/4, 1/2.
TEST_F(TemporalTableFunctionTest, QY06WalkDistribution) {
    auto g = deviceGraph(ref::fixtureG0());
    constexpr int N = 1'000'000;
    SeedTable s;
    for (int q = 0; q < N; ++q) {
        s.add(0, 0);
    }
    s.setParamAll("rng_seed", 42);
    auto r = tWalk(g, uploadSeeds(s, 5), 2);
    auto q = col(r, 0), step = col(r, 1), node = col(r, 2);
    std::vector<int32_t> first(N, -1), second(N, -1);
    for (size_t i = 0; i < q.size(); ++i) {
        (step[i] == 1 ? first : second)[q[i]] = static_cast<int32_t>(node[i]);
    }
    std::map<std::pair<int, int>, int64_t> freq;
    for (int i = 0; i < N; ++i) {
        freq[{first[i], second[i]}]++;
    }
    const std::map<std::pair<int, int>, double> expected{{{1, 2}, 0.25}, {{1, 3}, 0.25}, {{2, 4}, 0.5}};
    ASSERT_EQ(freq.size(), 3u);
    double chi2 = 0;
    for (auto& [path, p] : expected) {
        const double e = p * N;
        chi2 += (freq[path] - e) * (freq[path] - e) / e;
    }
    EXPECT_LT(chi2, 13.82);
}

// QY-07, and "time is the batch axis": 8760 times in one call equal 8760 separate calls.
TEST_F(TemporalTableFunctionTest, QY07ReachSeries) {
    auto g0 = ref::fixtureG0();
    auto g = deviceGraph(g0);
    EXPECT_EQ(rowsOf(tReachSeries(g, 0, {0, 3}, 5)), (Rows{{0, 3}, {1, 2}}));
    std::vector<int64_t> times;
    for (int64_t h = -10; h < 8750; ++h) {
        times.push_back(h % 13);
    }
    auto batch = rowsOf(tReachSeries(g, 0, times, 4));
    EXPECT_EQ(batch, [&] {
        Rows expect;
        for (auto& r : ref::reachSeries(g0, OUT, true, 0, times, 4)) {
            expect.push_back({r.q, r.count});
        }
        return expect;
    }());
}

TEST_F(TemporalTableFunctionTest, QY08CountPaths) {
    auto g0 = deviceGraph(ref::fixtureG0());
    EXPECT_EQ(rowsOf(tCountPaths(g0, uploadSeeds(seeds1(0, 0), 5), 3)),
        (Rows{{0, 0, 1}, {0, 1, 1}, {0, 2, 2}, {0, 3, 2}, {0, 4, 3}}));
    auto g3 = deviceGraph(ref::fixtureG3());
    EXPECT_EQ(rowsOf(tCountPaths(g3, uploadSeeds(seeds1(0, 0), 5), 3)),
        (Rows{{0, 1, 1}, {0, 2, 1}, {0, 3, 2}, {0, 4, 1}}));
    auto g2 = deviceGraph(ref::fixtureG2());
    PathOptions loose{TimeRule::FWD, OUT, false};
    EXPECT_EQ(rowsOf(tCountPaths(g2, uploadSeeds(seeds1(0, 5), 2), 3, loose)), (Rows{{0, 0, 1}, {0, 1, 2}}));
    EXPECT_EQ(rowsOf(tCountPaths(g2, uploadSeeds(seeds1(0, 5), 2), 6, loose)), (Rows{{0, 0, 3}, {0, 1, 3}}));
    EXPECT_EQ(rowsOf(tCountPaths(g2, uploadSeeds(seeds1(0, 4), 2), 3)), (Rows{{0, 1, 1}}));
    // L4: non-strict counting without k is refused.
    EXPECT_THROW(tCountPaths(g2, uploadSeeds(seeds1(0, 5), 2), -1, loose), PlannerException);
}

// EC-12: path counts saturate and the result says so. A layered DAG with 2 parallel edges per
// layer has 2^L paths; L = 70 overflows int64.
TEST_F(TemporalTableFunctionTest, CountSaturation) {
    std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
    for (int32_t l = 0; l < 70; ++l) {
        edges.emplace_back(l, l + 1, l + 1);
        edges.emplace_back(l, l + 1, l + 1);
    }
    auto g = deviceGraph(ref::makeTemporalGraph(71, edges));
    auto r = tCountPaths(g, uploadSeeds(seeds1(0, 0), 71), 70);
    EXPECT_TRUE(r.saturated);
    auto rows = rowsOf(r);
    EXPECT_EQ(rows[61][2], int64_t{1} << 62); // vertex 62
    EXPECT_EQ(rows.back()[2], INT64_MAX);
    auto small = tCountPaths(g, uploadSeeds(seeds1(0, 0), 71), 10);
    EXPECT_FALSE(small.saturated);
}

TEST_F(TemporalTableFunctionTest, QY09Triangles) {
    auto g = deviceGraph(ref::fixtureG0());
    auto tri = [&](int32_t a, int64_t delta) {
        return rowsOf(tTriangles(g, uploadSeeds(seeds1(a, -1, {{"delta", delta}}), 5)));
    };
    EXPECT_EQ(tri(0, 10), (Rows{{0, 1, 3, 1, 5, 8, 0, 3, 7}}));
    EXPECT_EQ(tri(0, 5), Rows{});
    EXPECT_EQ(tri(4, 5), (Rows{{0, 0, 2, 2, 4, 6, 8, 1, 5}}));
    for (int32_t a : {1, 2, 3}) {
        EXPECT_EQ(tri(a, 10), Rows{});
    }
}

TEST_F(TemporalTableFunctionTest, QY10AsOf) {
    auto g = deviceGraph(ref::fixtureG0());
    auto s = uploadSeeds(seeds1(3, 9, {{"window", 5}}), 5);
    EXPECT_EQ(rowsOf(tAsOf(g, s, IN)), (Rows{{0, 1, 5, 3}}));
    EXPECT_EQ(rowsOf(tAsOf(g, s, OUT)), (Rows{{0, 0, 8, 7}, {0, 4, 7, 6}}));
}

// TP-03: latest departure is BWD reachability backwards from the target.
TEST_F(TemporalTableFunctionTest, TP03LatestDeparture) {
    auto g = deviceGraph(ref::fixtureG0());
    auto latest = [&](int32_t target, int64_t by) {
        auto r = rowsOf(tReach(g, uploadSeeds(seeds1(target, by), 5), PathOptions{TimeRule::BWD, IN}));
        for (auto& row : r) {
            if (row[1] == 0) {
                return row[2];
            }
        }
        return int64_t{-1};
    };
    EXPECT_EQ(latest(4, 7), 4);
    EXPECT_EQ(latest(3, 8), 1);
}

// TP-08.
TEST_F(TemporalTableFunctionTest, TP08TemporalReachable) {
    auto g = deviceGraph(ref::fixtureG0());
    SeedTable s;
    s.add(0, 0);
    s.add(0, 0);
    s.add(0, 0);
    s.add(1, 4);
    s.setParam("target", {3, 4, 4, 0});
    s.setParam("deadline", {3, 5, 6, 8});
    auto c = temporalReachable(g, uploadSeeds(s, 5));
    auto h = toHost(reinterpret_cast<const uint8_t*>(c->view().data<bool>()), 4);
    EXPECT_EQ(h, (std::vector<uint8_t>{1, 0, 1, 1}));
}

// EC-01, EC-03, EC-07, EC-09, EC-13.
TEST_F(TemporalTableFunctionTest, EdgeCases) {
    auto g = deviceGraph(ref::fixtureG0());
    // EC-01: an empty batch.
    SeedTable none;
    auto empty = tReach(g, uploadSeeds(none, 5));
    EXPECT_EQ(empty.table->num_rows(), 0);
    // EC-03: no out edges after tau.
    EXPECT_EQ(rowsOf(tKHop(g, uploadSeeds(seeds1(4, 6), 5), 3)), (Rows{{0, 4, 6, 0}}));
    // EC-07: tau0 = INT64_MIN reaches everything a FWD walk can.
    auto all = rowsOf(tReach(g, uploadSeeds(seeds1(0, INT64_MIN), 5)));
    EXPECT_EQ(all.size(), 5u);
    // EC-13: BWD from INT64_MIN only has the seed.
    EXPECT_EQ(rowsOf(tReach(g, uploadSeeds(seeds1(0, INT64_MIN), 5), PathOptions{TimeRule::BWD, IN})),
        (Rows{{0, 0, INT64_MIN, 0}}));
    // EC-09: identical seeds give identical answers.
    SeedTable twice;
    twice.add(1, 0);
    twice.add(1, 0);
    auto rows = rowsOf(tReach(g, uploadSeeds(twice, 5)));
    Rows a, b;
    for (auto r : rows) {
        const auto q = r[0];
        r[0] = 0;
        (q == 0 ? a : b).push_back(r);
    }
    EXPECT_EQ(a, b);
    // EC-08: delta = INT64_MAX saturates instead of wrapping.
    EXPECT_EQ(rowsOf(tReachWait(g, uploadSeeds(seeds1(0, 0, {{"delta", INT64_MAX}}), 5), OUT)),
        rowsOf(tReach(g, uploadSeeds(seeds1(0, 0), 5))));
}

// TS-T02: 1000 random graphs (n <= 20, m <= 60, times in [0, 20], many ties, 10% self loops,
// 10% duplicates) x all ten queries x random parameters, a batch of random seeds per graph, GPU vs
// R1. Graphs that fail are written to the scratch log for replay.
namespace {

// One shard of the sweep: graphs [250 * shard, 250 * shard + 250) of the seeded sequence.
void randomGraphsVsR1(int shard) {
    std::mt19937_64 rng(20261102 + shard);
    int64_t compared = 0, skipped = 0;
    for (int iter = 250 * shard; iter < 250 * (shard + 1); ++iter) {
        auto g = randomGraph(rng, 20, 60, 20);
        auto dg = deviceGraph(g);
        const int32_t numQ = 1 + static_cast<int32_t>(rng() % 8);
        SeedTable s;
        for (int32_t q = 0; q < numQ; ++q) {
            s.add(static_cast<int32_t>(rng() % g.numVertices), static_cast<int64_t>(rng() % 23) - 1);
        }
        std::vector<int64_t> deadline, delta, window;
        for (int32_t q = 0; q < numQ; ++q) {
            deadline.push_back(s.tau[q] + static_cast<int64_t>(rng() % 15));
            delta.push_back(static_cast<int64_t>(rng() % 6));
            window.push_back(static_cast<int64_t>(rng() % 8));
        }
        s.setParam("deadline", deadline);
        s.setParam("delta", delta);
        s.setParam("window", window);
        s.setParamAll("rng_seed", static_cast<int64_t>(rng()));
        auto ds = uploadSeeds(s, g.numVertices);
        const bool strict = rng() % 4 != 0;
        const int32_t k = 1 + static_cast<int32_t>(rng() % 4);
        const auto dir = rng() % 2 ? OUT : IN;
        SCOPED_TRACE("graph " + std::to_string(iter));
        try {
            // R1 per query.
            Rows khop, reach, wait, latest, window_, cycle, sample, walk, count, tri, asof;
            for (int32_t q = 0; q < numQ; ++q) {
                const ref::Seed seed{s.v[q], s.tau[q]};
                for (auto& a : ref::bestArrival(g, ref::PathRule{TimeRule::FWD, strict, 0, dir}, seed, k)) {
                    khop.push_back({q, a.v, a.time, a.hops});
                }
                for (auto& a : ref::bestArrival(g, ref::PathRule{TimeRule::DEADLINE, strict, deadline[q], dir}, seed, -1)) {
                    reach.push_back({q, a.v, a.time, a.hops});
                }
                for (auto& a : ref::bestArrival(g, ref::PathRule{TimeRule::WAIT, strict, delta[q], dir}, seed, -1)) {
                    wait.push_back({q, a.v, a.time, a.hops});
                }
                for (auto& a : ref::bestArrival(g, ref::PathRule{TimeRule::BWD, strict, 0, dir}, seed, -1)) {
                    latest.push_back({q, a.v, a.time, a.hops});
                }
                for (auto& a : ref::bestArrival(g, ref::PathRule{TimeRule::BWD_WINDOW, strict, window[q], dir}, seed, -1)) {
                    window_.push_back({q, a.v, a.time, a.hops});
                }
                if (auto c = ref::temporalCycle(g, ref::PathRule{TimeRule::DEADLINE, strict, deadline[q], OUT}, seed, k)) {
                    cycle.push_back({q, c->returnTime, c->hops});
                }
                for (auto& r : ref::layeredSample(g, ref::PathRule{TimeRule::BWD, strict, 0, dir}, seed, {2, 3}, ref::SampleOrder::LAST)) {
                    sample.push_back({q, r.layer, r.v, r.tau, r.u, r.t, r.eid});
                }
                for (auto& r : ref::randomWalk(g, ref::PathRule{TimeRule::FWD, strict, 0, OUT}, seed, q, 5, s.params[3][q])) {
                    walk.push_back({q, r.step, r.v, r.t, r.eid});
                }
                for (auto& r : ref::countPaths(g, ref::PathRule{TimeRule::FWD, strict, 0, dir}, seed, k).rows) {
                    count.push_back({q, r.v, r.count});
                }
                for (auto& r : ref::temporalTriangles(g, seed.v, seed.tau0, delta[q])) {
                    tri.push_back({q, r.b, r.c, r.t1, r.t2, r.t3, r.e1, r.e2, r.e3});
                }
                for (auto& r : ref::asofNeighbors(g, dir, seed, window[q])) {
                    asof.push_back({q, r.u, r.t, r.eid});
                }
            }
            for (auto* rows : {&khop, &reach, &wait, &latest, &window_, &cycle, &sample, &walk, &count, &tri, &asof}) {
                std::sort(rows->begin(), rows->end());
            }
            const PathOptions o{TimeRule::FWD, dir, strict};
            ASSERT_EQ(rowsOf(tKHop(dg, ds, k, o)), khop);
            ASSERT_EQ(rowsOf(tReach(dg, ds, PathOptions{TimeRule::DEADLINE, dir, strict})), reach);
            ASSERT_EQ(rowsOf(tReachWait(dg, ds, dir, strict)), wait);
            ASSERT_EQ(rowsOf(tReach(dg, ds, PathOptions{TimeRule::BWD, dir, strict})), latest);
            ASSERT_EQ(rowsOf(tReach(dg, ds, PathOptions{TimeRule::BWD_WINDOW, dir, strict})), window_);
            ASSERT_EQ(rowsOf(tCycle(dg, ds, k, strict)), cycle);
            ASSERT_EQ(rowsOf(tSampleRecent(dg, ds, {2, 3}, dir, Policy::LAST, strict)), sample);
            ASSERT_EQ(rowsOf(tWalk(dg, ds, 5, TimeRule::FWD, OUT, strict)), walk);
            ASSERT_EQ(rowsOf(tCountPaths(dg, ds, k, o)), count);
            ASSERT_EQ(rowsOf(tTriangles(dg, ds)), tri);
            ASSERT_EQ(rowsOf(tAsOf(dg, ds, dir)), asof);
            // QY-07 on this graph: the seed vertex of query 0 at every seed time.
            std::vector<int64_t> times(s.tau.begin(), s.tau.end());
            Rows series;
            for (auto& r : ref::reachSeries(g, dir, strict, s.v[0], times, 7)) {
                series.push_back({r.q, r.count});
            }
            ASSERT_EQ(rowsOf(tReachSeries(dg, s.v[0], times, 7, dir, strict)), series);
            compared += numQ;
        } catch (const std::runtime_error& e) {
            ASSERT_NE(std::string(e.what()).find("WALK_LIMIT"), std::string::npos) << e.what();
            ++skipped;
        }
    }
    EXPECT_LT(skipped, 10);
    std::cout << "TS-T02 shard " << shard << ": " << compared
              << " queries x 12 functions compared, " << skipped
              << " graphs skipped (R1 walk limit)\n";
}

} // namespace

TEST_F(TemporalTableFunctionTest, RandomGraphsVsR1Shard0) {
    randomGraphsVsR1(0);
}
TEST_F(TemporalTableFunctionTest, RandomGraphsVsR1Shard1) {
    randomGraphsVsR1(1);
}
TEST_F(TemporalTableFunctionTest, RandomGraphsVsR1Shard2) {
    randomGraphsVsR1(2);
}
TEST_F(TemporalTableFunctionTest, RandomGraphsVsR1Shard3) {
    randomGraphsVsR1(3);
}

// ARCH-R4 review: the fused kernel's dense state (13 bytes per (query, vertex)) stays within 64 MB. Before,
// up to 2^26 states (about 870 MB) were allowed: a batch's seed lists in one call could exceed the 1 GiB
// process limit where each set alone needed a few MB. Past the budget the frontier operators answer.
TEST_F(TemporalTableFunctionTest, FusedKernelStateStaysWithinBudget) {
    constexpr int32_t V = 100000;
    auto g = deviceGraph(ref::makeTemporalGraph(V, {{0, 1, 1}, {1, 2, 2}, {2, 3, 3}}));
    auto seedsOf = [&](int n) {
        SeedTable s;
        for (int i = 0; i < n; ++i) {
            s.add(0, 0);
        }
        return uploadSeeds(s, V);
    };
    PathOptions on;
    on.exec.fuse = FuseKernels::ON;
    EXPECT_TRUE(fusedApplies(g, seedsOf(40), on));   // 4 M states, 52 MB
    EXPECT_FALSE(fusedApplies(g, seedsOf(60), on));  // 6 M states, 78 MB (allowed before)
    // Both paths give the same rows.
    auto fused = tReach(g, seedsOf(40), on);
    auto big = tReach(g, seedsOf(60), on);
    EXPECT_EQ(fused.table->num_rows() / 40, big.table->num_rows() / 60);
    EXPECT_EQ(fused.table->num_rows() % 40, 0);
}
