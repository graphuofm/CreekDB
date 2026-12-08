// guide/04 §6.3, last two rows of the first table, and guide/10 §4: Pareto pruning of fastest and
// fewest-hop paths is exact for FWD / DEADLINE (and the mirrored BWD) and wrong for WAIT /
// BWD_WINDOW, checked against R1 on 3000 random graphs.
#include <iostream>
#include <random>

#include <gtest/gtest.h>

#include "reference/pareto_reference.h"
#include "temporal_test_util.h"

using namespace creekdb::temporal;
using namespace creekdb::temporal::reference;
using creekdb::temporal::testing::randomGraph;

namespace {

constexpr auto OUT = PathDirection::OUT;
constexpr auto IN = PathDirection::IN;

struct Tally {
    int graphs = 0;
    int fastestWrong = 0;
    int fewestWrong = 0;
    int cheapestWrong = 0;
};

Tally sweep(TimeRule rule, PathDirection dir, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Tally t;
    while (t.graphs < 3000) {
        auto g = randomGraph(rng, 10, 25, 12);
        for (auto& e : g.edges) {
            e.w = static_cast<double>(rng() % 4);
        }
        const Seed s{static_cast<int32_t>(rng() % g.numVertices), static_cast<int64_t>(rng() % 12) - 1};
        const int64_t param = rule == TimeRule::DEADLINE ? s.tau0 + 2 + static_cast<int64_t>(rng() % 10) :
                                                          1 + static_cast<int64_t>(rng() % 4);
        const PathRule r{rule, rng() % 4 != 0, param, dir};
        try {
            t.fastestWrong += fastestPruned(g, r, s) != fastestPaths(g, r, s);
            t.fewestWrong += fewestHopsPruned(g, r, s) != fewestHopPaths(g, r, s);
            t.cheapestWrong += cheapestPruned(g, r, s) != cheapestPaths(g, r, s);
            ++t.graphs;
        } catch (const std::runtime_error&) {
            // R1 walk limit: draw another graph.
        }
    }
    return t;
}

} // namespace

// The spec examples of guide/10 §4 through the pruned algorithms.
TEST(TemporalParetoRefTest, SpecExamples) {
    auto g = fixtureG0();
    const PathRule fwd{TimeRule::FWD, true, 0, OUT};
    std::map<int32_t, int64_t> fastest;
    for (auto& r : fastestPruned(g, fwd, Seed{0, 0})) {
        fastest[r.v] = r.duration;
    }
    EXPECT_EQ(fastest, (std::map<int32_t, int64_t>{{0, 7}, {1, 0}, {2, 0}, {3, 2}, {4, 2}}));
    EXPECT_EQ(fewestHopsPruned(g, fwd, Seed{0, 0}),
        (std::vector<FewestHopsRow>{{0, 0, 0}, {1, 1, 1}, {2, 1, 4}, {3, 2, 5}, {4, 2, 6}}));
    EXPECT_EQ(fastestPruned(g, fwd, Seed{0, 0}), fastestPaths(g, fwd, Seed{0, 0}));
    EXPECT_EQ(cheapestPruned(g, fwd, Seed{0, 0}), cheapestPaths(g, fwd, Seed{0, 0}));
}

TEST(TemporalParetoRefTest, LegalForMonotoneRules) {
    for (auto [rule, dir] : {std::pair{TimeRule::FWD, OUT}, std::pair{TimeRule::DEADLINE, OUT},
             std::pair{TimeRule::FWD, IN}, std::pair{TimeRule::BWD, IN}}) {
        auto t = sweep(rule, dir, 100 + static_cast<int>(rule) * 7 + static_cast<int>(dir));
        EXPECT_EQ(t.graphs, 3000);
        EXPECT_EQ(t.fastestWrong, 0) << "rule " << int(rule);
        EXPECT_EQ(t.fewestWrong, 0) << "rule " << int(rule);
        EXPECT_EQ(t.cheapestWrong, 0) << "rule " << int(rule);
    }
}

TEST(TemporalParetoRefTest, IllegalForWaitAndWindow) {
    for (auto [rule, dir] : {std::pair{TimeRule::WAIT, OUT}, std::pair{TimeRule::BWD_WINDOW, IN}}) {
        auto t = sweep(rule, dir, 200 + static_cast<int>(rule));
        std::cout << (rule == TimeRule::WAIT ? "WAIT" : "BWD_WINDOW") << ": of " << t.graphs
                  << " random graphs, Pareto pruning is wrong on " << t.fastestWrong
                  << " (fastest), " << t.fewestWrong << " (fewest hops), " << t.cheapestWrong
                  << " (cheapest)\n";
        EXPECT_GT(t.fastestWrong, 0);
        EXPECT_GT(t.fewestWrong, 0);
    }
}
