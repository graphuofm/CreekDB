#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "reference/valid_time_model.h"

using namespace creekdb::temporal;
using namespace creekdb::temporal::reference;

namespace {

constexpr int64_t INF = PERIOD_POS_INF;

// The valid-time social graph of spec 10 §3.
ValidTimeGraph socialGraph() {
    ValidTimeGraph g;
    g.nodes = {{"Alice", {0, INF}}, {"Bob", {0, 8}}, {"Carol", {3, INF}}, {"Dan", {5, INF}}};
    g.rels = {{0, 1, {1, 6}}, {0, 2, {4, INF}}, {0, 3, {5, 9}}, {1, 2, {3, 8}}};
    return g;
}

} // namespace

// TQ-01: MATCH (a:Person {name:'Alice'})-[:Knows]->(b) AT VALID TIME t RETURN b.name.
TEST(TemporalValidTimeTest, SnapshotExample) {
    auto g = socialGraph();
    using Names = std::vector<std::string>;
    EXPECT_EQ(g.neighborsAt(0, 2), (Names{"Bob"}));
    EXPECT_EQ(g.neighborsAt(0, 5), (Names{"Bob", "Carol", "Dan"}));
    EXPECT_EQ(g.neighborsAt(0, 7), (Names{"Carol", "Dan"}));
    EXPECT_EQ(g.neighborsAt(0, 10), (Names{"Carol"}));
}

// TQ-08: SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*).
TEST(TemporalValidTimeTest, SequencedCountExample) {
    auto g = socialGraph();
    const std::vector<StepRow> expected{{{0, 1}, 0}, {{1, 3}, 1}, {{3, 4}, 2}, {{4, 5}, 3},
        {{5, 6}, 4}, {{6, 8}, 3}, {{8, 9}, 2}, {{9, 12}, 1}};
    EXPECT_EQ(sequencedRelCountPointwise(g, {0, 12}), expected);
    EXPECT_EQ(sequencedRelCountSweep(g, {0, 12}), expected);
}

// TQ-11: TEMPORAL_DIFF(..., 2, 7).
TEST(TemporalValidTimeTest, DiffExample) {
    EXPECT_EQ(temporalRelDiff(socialGraph(), 2, 7),
        (std::vector<DiffRow>{{0, -1}, {1, 1}, {2, 1}, {3, 1}}));
}

// TS-V02 in miniature: on random valid-time graphs the sweep line equals the pointwise definition.
TEST(TemporalValidTimeTest, SweepMatchesPointwiseRandom) {
    std::mt19937_64 rng(11);
    auto randomPeriod = [&]() {
        const int64_t a = rng() % 15;
        const int64_t len = 1 + rng() % 10;
        return period_t{a, rng() % 4 == 0 ? INF : a + len};
    };
    for (int iter = 0; iter < 500; ++iter) {
        ValidTimeGraph g;
        const int n = 1 + rng() % 5;
        for (int i = 0; i < n; ++i) {
            g.nodes.push_back({"n" + std::to_string(i), randomPeriod()});
        }
        const int m = rng() % 8;
        for (int i = 0; i < m; ++i) {
            g.rels.push_back({static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n),
                randomPeriod()});
        }
        const period_t window{static_cast<int64_t>(rng() % 5), 10 + static_cast<int64_t>(rng() % 15)};
        ASSERT_EQ(sequencedRelCountSweep(g, window), sequencedRelCountPointwise(g, window));
    }
}

// Spec 10 §5 example: FOR PORTION OF updates and deletes on Account 1's balance.
TEST(TemporalValidTimeTest, ForPortionOfExample) {
    const std::vector<Version> initial{{{0, INF}, 100}};
    auto afterFirst = updateForPortionOf(initial, {10, 20}, 50);
    EXPECT_EQ(afterFirst, (std::vector<Version>{{{0, 10}, 100}, {{10, 20}, 50}, {{20, INF}, 100}}));
    auto afterSecond = updateForPortionOf(afterFirst, {15, 30}, 70);
    EXPECT_EQ(afterSecond, (std::vector<Version>{{{0, 10}, 100}, {{10, 15}, 50}, {{15, 20}, 70},
                               {{20, 30}, 70}, {{30, INF}, 100}}));
    EXPECT_EQ(deleteForPortionOf(afterFirst, {5, 12}),
        (std::vector<Version>{{{0, 5}, 100}, {{12, 20}, 50}, {{20, INF}, 100}}));
}

// TS-V06: random sequences of FOR PORTION OF updates and deletes against a point-by-point model.
// Versions also stay sorted and non-overlapping (WITHOUT OVERLAPS).
TEST(TemporalValidTimeTest, ForPortionOfRandomAgainstPointModel) {
    constexpr int64_t HORIZON = 40; // points >= HORIZON stand for the unbounded tail
    std::mt19937_64 rng(5);
    for (int iter = 0; iter < 300; ++iter) {
        std::vector<Version> versions{{{0, INF}, 0}};
        std::vector<int64_t> model(HORIZON + 1, 0);
        std::vector<bool> present(HORIZON + 1, true);
        for (int op = 0; op < 8; ++op) {
            const int64_t a = rng() % HORIZON;
            const int64_t b = rng() % 5 == 0 ? INF : a + 1 + rng() % (HORIZON - a);
            const period_t portion{a, b};
            if (rng() % 3 == 0) {
                versions = deleteForPortionOf(versions, portion);
                for (int64_t t = a; t <= HORIZON; ++t) {
                    present[t] = present[t] && !(t < b);
                }
            } else {
                const int64_t value = 1 + rng() % 100;
                versions = updateForPortionOf(versions, portion, value);
                for (int64_t t = a; t <= HORIZON && t < b; ++t) {
                    if (present[t]) {
                        model[t] = value;
                    }
                }
            }
            for (size_t i = 0; i + 1 < versions.size(); ++i) {
                ASSERT_LE(versions[i].valid.end, versions[i + 1].valid.start);
            }
            for (int64_t t = 0; t <= HORIZON; ++t) {
                int64_t value = 0;
                const bool found = valueAt(versions, t, value);
                ASSERT_EQ(found, static_cast<bool>(present[t])) << "t=" << t;
                if (found) {
                    ASSERT_EQ(value, model[t]) << "t=" << t;
                }
            }
        }
    }
}
