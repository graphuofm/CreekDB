#include <cmath>
#include <map>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "reference/r1.h"

using namespace creekdb::temporal;
using namespace creekdb::temporal::reference;

namespace {

constexpr auto OUT = PathDirection::OUT;
constexpr auto IN = PathDirection::IN;

PathRule fwd(PathDirection dir = OUT, bool strict = true) {
    return PathRule{TimeRule::FWD, strict, 0, dir};
}
PathRule deadline(int64_t d, PathDirection dir = OUT) {
    return PathRule{TimeRule::DEADLINE, true, d, dir};
}
PathRule wait(int64_t delta, PathDirection dir = OUT) {
    return PathRule{TimeRule::WAIT, true, delta, dir};
}
PathRule bwd(PathDirection dir = IN) {
    return PathRule{TimeRule::BWD, true, 0, dir};
}
PathRule bwdWindow(int64_t w, PathDirection dir = IN) {
    return PathRule{TimeRule::BWD_WINDOW, true, w, dir};
}

// {v: time} view of an arrival result.
std::map<int32_t, int64_t> times(const std::vector<ArrivalRow>& rows) {
    std::map<int32_t, int64_t> result;
    for (auto& r : rows) {
        result[r.v] = r.time;
    }
    return result;
}

std::map<int32_t, int64_t> counts(const CountResult& c) {
    std::map<int32_t, int64_t> result;
    for (auto& r : c.rows) {
        result[r.v] = r.count;
    }
    return result;
}

} // namespace

TEST(TemporalR1Test, FixtureSegmentOrder) {
    // ST-T1: G0's out-CSR row_ptr is [0, 2, 4, 6, 8, 9].
    auto g = fixtureG0();
    std::vector<size_t> rowPtr{0};
    for (int32_t v = 0; v < g.numVertices; ++v) {
        rowPtr.push_back(rowPtr.back() + g.segment(v, OUT).size());
    }
    EXPECT_EQ(rowPtr, (std::vector<size_t>{0, 2, 4, 6, 8, 9}));
}

// QY-01, G0, seed (0, 0), k = 2, FWD, OUT.
TEST(TemporalR1Test, QY01TemporalKHop) {
    auto rows = bestArrival(fixtureG0(), fwd(), Seed{0, 0}, 2);
    EXPECT_EQ(rows, (std::vector<ArrivalRow>{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 5, 2}, {4, 6, 2}}));
}

// QY-02, G0, seed (0, 0), OUT, FWD and DEADLINE D = 5.
TEST(TemporalR1Test, QY02EarliestArrival) {
    auto g = fixtureG0();
    EXPECT_EQ(bestArrival(g, fwd(), Seed{0, 0}, -1),
        (std::vector<ArrivalRow>{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {4, 6, 2}}));
    EXPECT_EQ(bestArrival(g, deadline(5), Seed{0, 0}, -1),
        (std::vector<ArrivalRow>{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}}));
    // A k-hop answer cannot be obtained by truncating QY-02 (QY-01 note): v3 is reached at 3
    // with 3 hops, but at 5 within 2 hops.
    EXPECT_EQ(times(bestArrival(g, fwd(), Seed{0, 0}, 2))[3], 5);
}

// QY-03, G1, seed (0, 0), WAIT delta = 3, OUT. A merge on (q, v) in the middle would miss v3.
TEST(TemporalR1Test, QY03LongestWaitReachability) {
    EXPECT_EQ(bestArrival(fixtureG1(), wait(3), Seed{0, 0}, -1),
        (std::vector<ArrivalRow>{{0, 0, 0}, {1, 1, 1}, {2, 2, 1}, {3, 6, 3}}));
}

// QY-04, G0, seed (0, 0), D = 10.
TEST(TemporalR1Test, QY04TemporalCycle) {
    auto g = fixtureG0();
    EXPECT_EQ(temporalCycle(g, deadline(10), Seed{0, 0}, 4), (CycleRow{8, 3}));
    EXPECT_FALSE(temporalCycle(g, deadline(10), Seed{0, 0}, 2).has_value());
}

// QY-05, G0, seed (3, 9), IN, BWD, LAST.
TEST(TemporalR1Test, QY05RecentNeighborSampling) {
    auto g = fixtureG0();
    auto rows = layeredSample(g, bwd(), Seed{3, 9}, {2, 2}, SampleOrder::LAST);
    std::sort(rows.begin(), rows.end());
    EXPECT_EQ(rows, (std::vector<SampleRow>{{1, 3, 9, 1, 5, 3}, {1, 3, 9, 2, 3, 4},
                        {2, 1, 5, 0, 1, 0}, {2, 2, 3, 1, 2, 2}}));
    rows = layeredSample(g, bwd(), Seed{3, 9}, {1, 1}, SampleOrder::LAST);
    EXPECT_EQ(rows, (std::vector<SampleRow>{{1, 3, 9, 1, 5, 3}, {2, 1, 5, 0, 1, 0}}));
}

// QY-06 example 2: bit-exact walks for q = 0..3, G0, seed (q, 0, 0), L = 3, rng_seed = 42.
TEST(TemporalR1Test, QY06WalkTestVector) {
    auto g = fixtureG0();
    const std::vector<std::vector<WalkRow>> expected{
        {{1, 1, 1, 0}, {2, 2, 2, 2}, {3, 4, 6, 5}},
        {{1, 2, 4, 1}, {2, 4, 6, 5}},
        {{1, 2, 4, 1}, {2, 4, 6, 5}},
        {{1, 1, 1, 0}, {2, 2, 2, 2}, {3, 4, 6, 5}},
    };
    for (int64_t q = 0; q < 4; ++q) {
        EXPECT_EQ(randomWalk(g, fwd(), Seed{0, 0}, q, 3, 42), expected[q]) << "q=" << q;
    }
}

// QY-06 example 1: exact distribution, and the frequencies of 2 * 10^5 counter-based walks
// against it (chi-square with 2 degrees of freedom, p > 0.001 <=> statistic < 13.82).
TEST(TemporalR1Test, QY06WalkDistribution) {
    auto g = fixtureG0();
    auto dist = walkDistribution(g, fwd(), Seed{0, 0}, 2);
    const std::map<std::vector<int32_t>, double> expected{
        {{0, 1, 2}, 0.25}, {{0, 1, 3}, 0.25}, {{0, 2, 4}, 0.5}};
    ASSERT_EQ(dist.size(), expected.size());
    for (auto& [path, p] : expected) {
        EXPECT_DOUBLE_EQ(dist[path], p);
    }
    constexpr int64_t N = 200'000;
    std::map<std::vector<int32_t>, int64_t> freq;
    for (int64_t q = 0; q < N; ++q) {
        std::vector<int32_t> path{0};
        for (auto& row : randomWalk(g, fwd(), Seed{0, 0}, q, 2, 42)) {
            path.push_back(row.v);
        }
        freq[path]++;
    }
    double chi2 = 0;
    for (auto& [path, p] : expected) {
        const double e = p * N;
        chi2 += (freq[path] - e) * (freq[path] - e) / e;
    }
    EXPECT_EQ(freq.size(), expected.size());
    EXPECT_LT(chi2, 13.82);
}

// QY-07, G0, v = 0, window = 5.
TEST(TemporalR1Test, QY07ReachSeries) {
    EXPECT_EQ(reachSeries(fixtureG0(), OUT, true, 0, {0, 3}, 5),
        (std::vector<SeriesRow>{{0, 3}, {1, 2}}));
}

// QY-08 example 1 (G0) and the L3 / L4 traps (G3, G2).
TEST(TemporalR1Test, QY08PathCounting) {
    EXPECT_EQ(counts(countPaths(fixtureG0(), fwd(), Seed{0, 0}, 3)),
        (std::map<int32_t, int64_t>{{0, 1}, {1, 1}, {2, 2}, {3, 2}, {4, 3}}));
    EXPECT_EQ(counts(countPaths(fixtureG3(), fwd(), Seed{0, 0}, 3)),
        (std::map<int32_t, int64_t>{{1, 1}, {2, 1}, {3, 2}, {4, 1}}));
    auto g2 = fixtureG2();
    EXPECT_EQ(counts(countPaths(g2, fwd(OUT, false), Seed{0, 5}, 3)),
        (std::map<int32_t, int64_t>{{0, 1}, {1, 2}}));
    EXPECT_EQ(counts(countPaths(g2, fwd(OUT, false), Seed{0, 5}, 6)),
        (std::map<int32_t, int64_t>{{0, 3}, {1, 3}}));
    EXPECT_EQ(counts(countPaths(g2, fwd(), Seed{0, 4}, 3)), (std::map<int32_t, int64_t>{{1, 1}}));
    EXPECT_THROW(countPaths(g2, fwd(OUT, false), Seed{0, 5}, -1), std::invalid_argument);
}

// QY-09, G0, tau0 = -1.
TEST(TemporalR1Test, QY09TemporalTriangles) {
    auto g = fixtureG0();
    EXPECT_EQ(temporalTriangles(g, 0, -1, 10),
        (std::vector<TriangleRow>{{1, 3, 1, 5, 8, 0, 3, 7}}));
    EXPECT_TRUE(temporalTriangles(g, 0, -1, 5).empty());
    for (int64_t delta : {10, 5}) {
        EXPECT_EQ(temporalTriangles(g, 4, -1, delta),
            (std::vector<TriangleRow>{{0, 2, 2, 4, 6, 8, 1, 5}}));
        for (int32_t a : {1, 2, 3}) {
            EXPECT_TRUE(temporalTriangles(g, a, -1, delta).empty());
        }
    }
}

// QY-10, G0, v = 3, T = 9, W = 5.
TEST(TemporalR1Test, QY10AsofNeighbors) {
    auto g = fixtureG0();
    EXPECT_EQ(asofNeighbors(g, IN, Seed{3, 9}, 5), (std::vector<NeighborRow>{{1, 5, 3}}));
    EXPECT_EQ(asofNeighbors(g, OUT, Seed{3, 9}, 5),
        (std::vector<NeighborRow>{{0, 8, 7}, {4, 7, 6}}));
}

// Spec 01 §10 BWD_WINDOW trap and the "correct answer" column of spec 04 §6.3.
TEST(TemporalR1Test, LegalityCounterexampleAnswers) {
    auto g0 = fixtureG0();
    EXPECT_EQ(bestArrival(g0, bwdWindow(3), Seed{3, 6}, -1),
        (std::vector<ArrivalRow>{{0, 1, 3}, {1, 5, 1}, {2, 3, 1}, {3, 6, 0}}));
    EXPECT_EQ(times(bestArrival(fixtureG1(), wait(3), Seed{0, 0}, -1)),
        (std::map<int32_t, int64_t>{{0, 0}, {1, 1}, {2, 2}, {3, 6}}));
    EXPECT_EQ(times(bestArrival(g0, fwd(), Seed{0, 0}, -1)),
        (std::map<int32_t, int64_t>{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 6}}));
    EXPECT_EQ(times(bestArrival(g0, bwd(), Seed{0, 9}, -1)),
        (std::map<int32_t, int64_t>{{0, 9}, {1, 5}, {2, 3}, {3, 8}, {4, 2}}));
}

// Spec 10 §4: four kinds of temporal path from v0 on G0, departure after time 0.
TEST(TemporalR1Test, TP0205FourPathKinds) {
    auto g = fixtureG0();
    auto earliest = times(bestArrival(g, fwd(), Seed{0, 0}, -1));
    EXPECT_EQ(earliest, (std::map<int32_t, int64_t>{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 6}}));

    std::map<int32_t, int64_t> fastest;
    for (auto& row : fastestPaths(g, fwd(), Seed{0, 0})) {
        fastest[row.v] = row.duration;
    }
    EXPECT_EQ(fastest, (std::map<int32_t, int64_t>{{0, 7}, {1, 0}, {2, 0}, {3, 2}, {4, 2}}));

    EXPECT_EQ(fewestHopPaths(g, fwd(), Seed{0, 0}),
        (std::vector<FewestHopsRow>{{0, 0, 0}, {1, 1, 1}, {2, 1, 4}, {3, 2, 5}, {4, 2, 6}}));
}

// TP-03: latest departure from v0 is the BWD rule run backwards from the target.
TEST(TemporalR1Test, TP03LatestDeparture) {
    auto g = fixtureG0();
    EXPECT_EQ(times(bestArrival(g, bwd(), Seed{4, 7}, -1))[0], 4);
    EXPECT_EQ(times(bestArrival(g, bwd(), Seed{3, 8}, -1))[0], 1);
}

// TP-06 with unit weights coincides with fewest hops.
TEST(TemporalR1Test, TP06UnitWeightsMatchFewestHops) {
    auto g = fixtureG0();
    auto cheapest = cheapestPaths(g, fwd(), Seed{0, 0});
    auto fewest = fewestHopPaths(g, fwd(), Seed{0, 0});
    ASSERT_EQ(cheapest.size(), fewest.size());
    for (size_t i = 0; i < fewest.size(); ++i) {
        EXPECT_EQ(cheapest[i].v, fewest[i].v);
        EXPECT_EQ(cheapest[i].cost, fewest[i].hops);
        EXPECT_EQ(cheapest[i].arrival, fewest[i].arrival);
    }
}

// TP-07, interval availability fixture G4 of spec 10 §4.
TEST(TemporalR1Test, TP07IntervalAvailability) {
    auto g4 = [](int64_t d) {
        return std::vector<IntervalEdge>{{0, 1, 1, 3, d}, {1, 2, 0, 2, d}, {1, 2, 5, 8, d},
            {0, 2, 6, 9, d}};
    };
    auto arrive = [&](int64_t t0, int64_t d) {
        return times(intervalEarliestArrival(3, g4(d), Seed{0, t0}));
    };
    EXPECT_EQ(arrive(0, 0), (std::map<int32_t, int64_t>{{0, 0}, {1, 1}, {2, 1}}));
    EXPECT_EQ(arrive(2, 0), (std::map<int32_t, int64_t>{{0, 2}, {1, 2}, {2, 5}}));
    EXPECT_EQ(arrive(4, 0), (std::map<int32_t, int64_t>{{0, 4}, {2, 6}}));
    EXPECT_EQ(arrive(0, 1), (std::map<int32_t, int64_t>{{0, 0}, {1, 2}, {2, 6}}));
}

// Self-consistency of the enumerator on random small graphs with many equal timestamps: with
// strict forward rules no walk is longer than the number of distinct times, so a k-hop query with
// k = m must equal the unbounded one; the non-strict answer is never later than the strict one.
TEST(TemporalR1Test, RandomGraphConsistency) {
    std::mt19937_64 rng(7);
    for (int iter = 0; iter < 500; ++iter) {
        const int32_t n = 2 + rng() % 11;
        const int32_t m = rng() % 31;
        std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
        for (int32_t i = 0; i < m; ++i) {
            edges.emplace_back(rng() % n, rng() % n, static_cast<int64_t>(rng() % 8));
        }
        auto g = makeTemporalGraph(n, edges);
        const Seed seed{static_cast<int32_t>(rng() % n), static_cast<int64_t>(rng() % 3) - 1};
        for (auto rule : {fwd(), deadline(4), fwd(IN)}) {
            EXPECT_EQ(bestArrival(g, rule, seed, m), bestArrival(g, rule, seed, -1));
            auto nonStrict = rule;
            nonStrict.strict = false;
            auto strictTimes = times(bestArrival(g, rule, seed, -1));
            auto looseTimes = times(bestArrival(g, nonStrict, seed, -1));
            for (auto& [v, t] : strictTimes) {
                ASSERT_TRUE(looseTimes.contains(v));
                EXPECT_LE(looseTimes[v], t);
            }
        }
    }
}
