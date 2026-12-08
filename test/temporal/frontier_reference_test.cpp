// The frontier algebra on the CPU (guide/01 §5-§8): the plans of the ten queries reproduce every
// example of guide/01 and agree with R1; the legality checker and the illegal plans reproduce both
// columns of guide/04 §6.3; the rewrites of guide/04 §6.2 keep results.
#include <gtest/gtest.h>

#include "creekdb/exception.h"
#include "temporal/queries.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
using namespace creekdb::temporal::reference;

namespace {

constexpr auto OUT = PathDirection::OUT;
constexpr auto IN = PathDirection::IN;

std::vector<FrontierRow> run(const Plan& plan, const TemporalGraph& g, const SeedTable& seeds,
    bool check = true, ExecStats* stats = nullptr) {
    return runReference(plan, SegmentIndex(g), seeds, stats, check);
}

SeedTable seedWith(int32_t v, int64_t tau, const char* param = nullptr, int64_t value = 0) {
    SeedTable s = oneSeed(v, tau);
    if (param) {
        s.setParamAll(param, value);
    }
    return s;
}

// fix(expand(dir, rule), merge[(q,v), agg]) with the parameter as a constant.
Plan midMergePlan(TimeRule rule, PathDirection dir, Agg agg, int64_t param = 0, bool strict = true) {
    Step s{dir, rule, strict, std::nullopt, std::nullopt};
    if (rule == TimeRule::DEADLINE || rule == TimeRule::WAIT || rule == TimeRule::BWD_WINDOW) {
        s.param = Param::constant(param);
    }
    Plan p;
    p.ops = {fix({expand(s)}, MergeSpec{KEY_Q | KEY_V, agg})};
    return p;
}

Plan countPlan(uint8_t midKeys, bool strict, std::optional<int32_t> k) {
    Plan p;
    p.semiring = Semiring::COUNT;
    p.ops = {layered({expand(Step{OUT, TimeRule::FWD, strict, std::nullopt, std::nullopt})},
                 MergeSpec{midKeys, Agg::SUM_A},
                 k ? std::optional{Operand::constant(*k)} : std::nullopt, 50),
        select({cmp(Operand::row(Col::HOP), CmpOp::GT, Operand::constant(0))}),
        merge(KEY_Q | KEY_V, Agg::SUM_A)};
    return p;
}

bool legal(const Plan& p, const SeedSchema& schema = {}) {
    return checkPlan(p, schema).empty();
}

bool violates(const Plan& p, const std::string& rule, const SeedSchema& schema = {}) {
    for (auto& v : checkPlan(p, schema)) {
        if (v.rule == rule) {
            return true;
        }
    }
    return false;
}

std::vector<TemporalGraph> fixtures() {
    return {fixtureG0(), fixtureG1(), fixtureG2(), fixtureG3()};
}

} // namespace

// ---- The ten queries on the spec examples (guide/01 §11) ------------------------------------

TEST(TemporalFrontierRefTest, QY01KHop) {
    auto rows = run(planKHop(TimeRule::FWD, OUT, 2), fixtureG0(), oneSeed(0, 0));
    EXPECT_EQ(arrivalsOf(rows, 0),
        (std::vector<ArrivalRow>{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 5, 2}, {4, 6, 2}}));
}

TEST(TemporalFrontierRefTest, QY02Reach) {
    auto g = fixtureG0();
    EXPECT_EQ(arrivalsOf(run(planReach(TimeRule::FWD, OUT), g, oneSeed(0, 0)), 0),
        (std::vector<ArrivalRow>{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {4, 6, 2}}));
    EXPECT_EQ(arrivalsOf(run(planReach(TimeRule::DEADLINE, OUT), g, seedWith(0, 0, "deadline", 5)), 0),
        (std::vector<ArrivalRow>{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}}));
}

TEST(TemporalFrontierRefTest, QY03ReachWait) {
    auto rows = run(planReachWait(TimeRule::WAIT, OUT), fixtureG1(), seedWith(0, 0, "delta", 3));
    EXPECT_EQ(arrivalsOf(rows, 0),
        (std::vector<ArrivalRow>{{0, 0, 0}, {1, 1, 1}, {2, 2, 1}, {3, 6, 3}}));
}

TEST(TemporalFrontierRefTest, QY04Cycle) {
    auto g = fixtureG0();
    auto rows = run(planCycle(4), g, seedWith(0, 0, "deadline", 10));
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0].tau, 8);
    EXPECT_EQ(rows[0].hop, 3);
    EXPECT_TRUE(run(planCycle(2), g, seedWith(0, 0, "deadline", 10)).empty());
}

TEST(TemporalFrontierRefTest, QY05SampleRecent) {
    auto g = fixtureG0();
    EXPECT_EQ(sampleRowsOf(run(planSampleRecent({2, 2}), g, oneSeed(3, 9)), 0),
        (std::vector<SampleRow>{{1, 3, 9, 1, 5, 3}, {1, 3, 9, 2, 3, 4}, {2, 1, 5, 0, 1, 0},
            {2, 2, 3, 1, 2, 2}}));
    EXPECT_EQ(sampleRowsOf(run(planSampleRecent({1, 1}), g, oneSeed(3, 9)), 0),
        (std::vector<SampleRow>{{1, 3, 9, 1, 5, 3}, {2, 1, 5, 0, 1, 0}}));
}

TEST(TemporalFrontierRefTest, QY06WalkTestVector) {
    SeedTable seeds;
    for (int q = 0; q < 4; ++q) {
        seeds.add(0, 0);
    }
    seeds.setParamAll("rng_seed", 42);
    auto rows = run(planWalk(3), fixtureG0(), seeds);
    const std::vector<std::vector<WalkRow>> expected{
        {{1, 1, 1, 0}, {2, 2, 2, 2}, {3, 4, 6, 5}},
        {{1, 2, 4, 1}, {2, 4, 6, 5}},
        {{1, 2, 4, 1}, {2, 4, 6, 5}},
        {{1, 1, 1, 0}, {2, 2, 2, 2}, {3, 4, 6, 5}},
    };
    for (int q = 0; q < 4; ++q) {
        EXPECT_EQ(walkRowsOf(rows, q), expected[q]) << "q=" << q;
    }
}

TEST(TemporalFrontierRefTest, QY07ReachSeries) {
    auto rows = run(planReachSeries(), fixtureG0(), seriesSeeds(0, {0, 3}, 5));
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0].q, 0);
    EXPECT_EQ(rows[0].a, 3);
    EXPECT_EQ(rows[1].q, 1);
    EXPECT_EQ(rows[1].a, 2);
}

TEST(TemporalFrontierRefTest, QY08CountPaths) {
    EXPECT_EQ(countsOf(run(planCountPaths(TimeRule::FWD, OUT, 3), fixtureG0(), oneSeed(0, 0))),
        (std::map<int32_t, int64_t>{{0, 1}, {1, 1}, {2, 2}, {3, 2}, {4, 3}}));
    EXPECT_EQ(countsOf(run(planCountPaths(TimeRule::FWD, OUT, 3), fixtureG3(), oneSeed(0, 0))),
        (std::map<int32_t, int64_t>{{1, 1}, {2, 1}, {3, 2}, {4, 1}}));
    auto g2 = fixtureG2();
    EXPECT_EQ(countsOf(run(planCountPaths(TimeRule::FWD, OUT, 3, false), g2, oneSeed(0, 5))),
        (std::map<int32_t, int64_t>{{0, 1}, {1, 2}}));
    EXPECT_EQ(countsOf(run(planCountPaths(TimeRule::FWD, OUT, 6, false), g2, oneSeed(0, 5))),
        (std::map<int32_t, int64_t>{{0, 3}, {1, 3}}));
    EXPECT_EQ(countsOf(run(planCountPaths(TimeRule::FWD, OUT, 3), g2, oneSeed(0, 4))),
        (std::map<int32_t, int64_t>{{1, 1}}));
    // Strict counting without k is legal and terminates; it also counts the 4-hop paths
    // 0->1->2->3->0 and 0->1->2->3->4. A strict walk on G0 has at most 9 edges.
    std::map<int32_t, int64_t> all;
    for (auto& r : countPaths(fixtureG0(), PathRule{}, Seed{0, 0}, 9).rows) {
        all[r.v] = r.count;
    }
    EXPECT_EQ(all, (std::map<int32_t, int64_t>{{0, 2}, {1, 1}, {2, 2}, {3, 2}, {4, 4}}));
    EXPECT_EQ(countsOf(run(planCountPaths(TimeRule::FWD, OUT, -1), fixtureG0(), oneSeed(0, 0))), all);
}

TEST(TemporalFrontierRefTest, QY09Triangles) {
    auto g = fixtureG0();
    auto tri = [&](int32_t a, int64_t delta) {
        SeedTable s = seedWith(a, -1, "delta", delta);
        return triangleRowsOf(run(planTriangles(), g, s), 0);
    };
    EXPECT_EQ(tri(0, 10), (std::vector<TriangleRow>{{1, 3, 1, 5, 8, 0, 3, 7}}));
    EXPECT_TRUE(tri(0, 5).empty());
    for (int64_t delta : {10, 5}) {
        EXPECT_EQ(tri(4, delta), (std::vector<TriangleRow>{{0, 2, 2, 4, 6, 8, 1, 5}}));
        for (int32_t a : {1, 2, 3}) {
            EXPECT_TRUE(tri(a, delta).empty());
        }
    }
}

TEST(TemporalFrontierRefTest, QY10AsOf) {
    auto g = fixtureG0();
    auto s = seedWith(3, 9, "window", 5);
    EXPECT_EQ(neighborRowsOf(run(planAsOf(IN), g, s), 0), (std::vector<NeighborRow>{{1, 5, 3}}));
    EXPECT_EQ(neighborRowsOf(run(planAsOf(OUT), g, s), 0),
        (std::vector<NeighborRow>{{0, 8, 7}, {4, 7, 6}}));
}

// ---- guide/04 §6.3 ---------------------------------------------------------------------------

// PL-T1 / PL-T2 / PL-T3 / PL-T4 / PL-T6: the verdicts of both tables.
TEST(TemporalFrontierRefTest, Section63CheckerVerdicts) {
    for (bool strict : {true, false}) {
        EXPECT_TRUE(legal(midMergePlan(TimeRule::FWD, OUT, Agg::MIN_T, 0, strict)));
        EXPECT_TRUE(legal(midMergePlan(TimeRule::DEADLINE, OUT, Agg::MIN_T, 5, strict)));
        EXPECT_TRUE(legal(midMergePlan(TimeRule::BWD, IN, Agg::MAX_T, 0, strict)));
        for (auto agg : {Agg::MIN_T, Agg::MAX_T}) {
            EXPECT_TRUE(violates(midMergePlan(TimeRule::WAIT, OUT, agg, 3, strict), "L2"));
            EXPECT_TRUE(violates(midMergePlan(TimeRule::BWD_WINDOW, IN, agg, 3, strict), "L2"));
        }
        EXPECT_TRUE(violates(midMergePlan(TimeRule::FWD, OUT, Agg::MAX_T, 0, strict), "L2"));
        EXPECT_TRUE(violates(midMergePlan(TimeRule::DEADLINE, OUT, Agg::MAX_T, 5, strict), "L2"));
        EXPECT_TRUE(violates(midMergePlan(TimeRule::BWD, IN, Agg::MIN_T, 0, strict), "L2"));
    }
    // COUNT annotations and merge keys.
    EXPECT_TRUE(legal(countPlan(KEY_Q | KEY_V | KEY_TAU, true, 3)));
    EXPECT_TRUE(legal(countPlan(KEY_Q | KEY_V | KEY_TAU, true, std::nullopt)));
    EXPECT_TRUE(legal(countPlan(KEY_Q | KEY_V | KEY_TAU, false, 3)));
    EXPECT_TRUE(violates(countPlan(KEY_Q | KEY_V | KEY_TAU, false, std::nullopt), "L4"));
    for (bool strict : {true, false}) {
        for (auto k : {std::optional<int32_t>{3}, std::optional<int32_t>{}}) {
            EXPECT_TRUE(violates(countPlan(KEY_Q | KEY_V, strict, k), "L3"));
        }
    }
    // L1: a merge without q.
    Plan noQ = midMergePlan(TimeRule::FWD, OUT, Agg::MIN_T);
    std::get<FixOp>(noQ.ops[0].node).merge.keys = KEY_V;
    EXPECT_TRUE(violates(noQ, "L1"));
    // PL-T6: parameters must exist.
    EXPECT_TRUE(violates(planReach(TimeRule::DEADLINE, OUT), "PARAM"));
    EXPECT_TRUE(legal(planReach(TimeRule::DEADLINE, OUT), SeedSchema{{"deadline"}}));
    EXPECT_TRUE(violates(planWalk(3), "PARAM"));
    Step noParam{OUT, TimeRule::WAIT, true, std::nullopt, std::nullopt};
    Plan missing;
    missing.ops = {expand(noParam)};
    EXPECT_TRUE(violates(missing, "PARAM"));
    // The ten query plans are legal.
    const SeedSchema all{{"deadline", "delta", "window", "rng_seed"}};
    for (auto& p : {planKHop(TimeRule::FWD, OUT, 2), planReach(TimeRule::FWD, OUT),
             planReachWait(TimeRule::WAIT, OUT), planCycle(4), planSampleRecent({2, 2}),
             planWalk(3), planReachSeries(), planCountPaths(TimeRule::FWD, OUT, 3),
             planTriangles(), planAsOf(IN), planReachWait(TimeRule::BWD_WINDOW, IN),
             planReach(TimeRule::BWD, IN), planKHop(TimeRule::BWD, IN, 3)}) {
        EXPECT_TRUE(legal(p, all)) << toString(p);
    }
    EXPECT_THROW(requireLegal(midMergePlan(TimeRule::WAIT, OUT, Agg::MIN_T, 3), {}),
        PlannerException);
}

// TS-T04: the counterexample of every illegal cell gives exactly the "wrong implementation"
// answer, and the legal plan the correct one.
TEST(TemporalFrontierRefTest, Section63Counterexamples) {
    auto g0 = fixtureG0();
    auto g1 = fixtureG1();
    using Times = std::map<int32_t, int64_t>;
    // WAIT + mid MIN_T: G1, seed (0, 0), delta = 3, OUT.
    EXPECT_EQ(timesOf(run(planReachWait(TimeRule::WAIT, OUT), g1, seedWith(0, 0, "delta", 3))),
        (Times{{0, 0}, {1, 1}, {2, 2}, {3, 6}}));
    EXPECT_EQ(timesOf(run(midMergePlan(TimeRule::WAIT, OUT, Agg::MIN_T, 3), g1, oneSeed(0, 0), false)),
        (Times{{0, 0}, {1, 1}, {2, 2}}));
    // BWD_WINDOW + mid MAX_T: G0, seed (3, 6), W = 3, IN.
    EXPECT_EQ(timesOf(run(planReachWait(TimeRule::BWD_WINDOW, IN), g0, seedWith(3, 6, "window", 3))),
        (Times{{3, 6}, {1, 5}, {2, 3}, {0, 1}}));
    EXPECT_EQ(timesOf(run(midMergePlan(TimeRule::BWD_WINDOW, IN, Agg::MAX_T, 3), g0, oneSeed(3, 6),
                  false)),
        (Times{{3, 6}, {1, 5}, {2, 3}}));
    // FWD + MAX_T: G0, seed (0, 0), OUT.
    EXPECT_EQ(timesOf(run(planReach(TimeRule::FWD, OUT), g0, oneSeed(0, 0))),
        (Times{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 6}}));
    EXPECT_EQ(timesOf(run(midMergePlan(TimeRule::FWD, OUT, Agg::MAX_T), g0, oneSeed(0, 0), false)),
        (Times{{0, 8}, {1, 1}, {2, 4}, {3, 5}, {4, 7}}));
    // BWD + MIN_T: G0, seed (0, 9), IN.
    EXPECT_EQ(timesOf(run(planReach(TimeRule::BWD, IN), g0, oneSeed(0, 9))),
        (Times{{0, 9}, {1, 5}, {2, 3}, {3, 8}, {4, 2}}));
    EXPECT_EQ(timesOf(run(midMergePlan(TimeRule::BWD, IN, Agg::MIN_T), g0, oneSeed(0, 9), false)),
        (Times{{0, 1}, {1, 2}, {2, 3}, {3, 8}, {4, 2}}));
    // COUNT with mid key (q, v): G3, seed (0, 0), k = 3.
    auto g3 = fixtureG3();
    EXPECT_EQ(countsOf(run(countPlan(KEY_Q | KEY_V | KEY_TAU, true, 3), g3, oneSeed(0, 0)))[4], 1);
    EXPECT_EQ(countsOf(run(countPlan(KEY_Q | KEY_V, true, 3), g3, oneSeed(0, 0), false))[4], 2);
    // Non-strict COUNT without k: G2, seed (0, 5) never empties its layers.
    ExecStats stats;
    run(countPlan(KEY_Q | KEY_V | KEY_TAU, false, std::nullopt), fixtureG2(), oneSeed(0, 5), false,
        &stats);
    EXPECT_FALSE(stats.terminated);
    EXPECT_EQ(stats.iterations, 50);
    // With k it terminates.
    run(countPlan(KEY_Q | KEY_V | KEY_TAU, false, 6), fixtureG2(), oneSeed(0, 5), true, &stats);
    EXPECT_TRUE(stats.terminated);
}

// Legal cells: FWD and DEADLINE with MIN_T, BWD with MAX_T, strict and non-strict, on every vertex
// of G0..G3 and every tau0 in [-1, 11], agree with R1 (plus WAIT and BWD_WINDOW via the final-only
// merge plan).
TEST(TemporalFrontierRefTest, Section63LegalCellsExhaustive) {
    int compared = 0;
    for (auto& g : fixtures()) {
        SegmentIndex index(g);
        for (int32_t v = 0; v < g.numVertices; ++v) {
            for (int64_t tau0 = -1; tau0 <= 11; ++tau0) {
                for (bool strict : {true, false}) {
                    struct Case {
                        TimeRule rule;
                        PathDirection dir;
                        int64_t param;
                    };
                    for (auto c : {Case{TimeRule::FWD, OUT, 0}, Case{TimeRule::FWD, IN, 0},
                             Case{TimeRule::DEADLINE, OUT, tau0 + 4},
                             Case{TimeRule::DEADLINE, OUT, 8}, Case{TimeRule::BWD, IN, 0},
                             Case{TimeRule::BWD, OUT, 0}, Case{TimeRule::WAIT, OUT, 3},
                             Case{TimeRule::WAIT, IN, 2}, Case{TimeRule::BWD_WINDOW, IN, 3},
                             Case{TimeRule::BWD_WINDOW, OUT, 2}}) {
                        SeedTable s = oneSeed(v, tau0);
                        s.setParamAll("deadline", c.param);
                        s.setParamAll("delta", c.param);
                        s.setParamAll("window", c.param);
                        const Plan p = isMonotoneRule(c.rule) ?
                                           planReach(c.rule, c.dir, strict) :
                                           planReachWait(c.rule, c.dir, strict);
                        const PathRule r{c.rule, strict, c.param, c.dir};
                        ASSERT_EQ(arrivalsOf(runReference(p, index, s), 0),
                            bestArrival(g, r, Seed{v, tau0}, -1))
                            << toString(p) << " v=" << v << " tau0=" << tau0;
                        ++compared;
                    }
                }
            }
        }
    }
    EXPECT_EQ(compared, (5 + 4 + 2 + 5) * 13 * 2 * 10);
}

// ---- Random graphs: every query plan vs R1 (TS-T02 on the CPU reference) ----------------------

TEST(TemporalFrontierRefTest, RandomGraphsAllQueriesVsR1) {
    std::mt19937_64 rng(2026);
    int skipped = 0;
    for (int iter = 0; iter < 300; ++iter) {
        auto g = randomGraph(rng, 12, 30, 12);
        SegmentIndex index(g);
        const int32_t numQ = 1 + static_cast<int32_t>(rng() % 6);
        SeedTable s;
        std::vector<int64_t> deadline, delta, window;
        for (int32_t q = 0; q < numQ; ++q) {
            s.add(static_cast<int32_t>(rng() % g.numVertices), static_cast<int64_t>(rng() % 14) - 1);
            deadline.push_back(s.tau[q] + static_cast<int64_t>(rng() % 10));
            delta.push_back(static_cast<int64_t>(rng() % 5));
            window.push_back(static_cast<int64_t>(rng() % 6));
        }
        s.setParam("deadline", deadline);
        s.setParam("delta", delta);
        s.setParam("window", window);
        s.setParamAll("rng_seed", static_cast<int64_t>(rng()));
        const bool strict = rng() % 3 != 0;
        const int32_t k = 1 + static_cast<int32_t>(rng() % 4);
        try {
            for (auto dir : {OUT, IN}) {
                auto khop = runReference(planKHop(TimeRule::FWD, dir, k, strict), index, s);
                auto reach = runReference(planReach(TimeRule::DEADLINE, dir, strict), index, s);
                auto wait = runReference(planReachWait(TimeRule::WAIT, dir, strict), index, s);
                auto bwd = runReference(planReach(TimeRule::BWD, dir, strict), index, s);
                auto win = runReference(planReachWait(TimeRule::BWD_WINDOW, dir, strict), index, s);
                auto asof = runReference(planAsOf(dir), index, s);
                for (int32_t q = 0; q < numQ; ++q) {
                    const Seed seed{s.v[q], s.tau[q]};
                    ASSERT_EQ(arrivalsOf(khop, q),
                        bestArrival(g, PathRule{TimeRule::FWD, strict, 0, dir}, seed, k));
                    ASSERT_EQ(arrivalsOf(reach, q),
                        bestArrival(g, PathRule{TimeRule::DEADLINE, strict, deadline[q], dir}, seed, -1));
                    ASSERT_EQ(arrivalsOf(wait, q),
                        bestArrival(g, PathRule{TimeRule::WAIT, strict, delta[q], dir}, seed, -1));
                    ASSERT_EQ(arrivalsOf(bwd, q),
                        bestArrival(g, PathRule{TimeRule::BWD, strict, 0, dir}, seed, -1));
                    ASSERT_EQ(arrivalsOf(win, q),
                        bestArrival(g, PathRule{TimeRule::BWD_WINDOW, strict, window[q], dir}, seed, -1));
                    ASSERT_EQ(neighborRowsOf(asof, q), asofNeighbors(g, dir, seed, window[q]));
                }
            }
            auto cyc = runReference(planCycle(k, strict), index, s);
            auto cnt = runReference(planCountPaths(TimeRule::FWD, OUT, k, strict), index, s);
            auto smp = runReference(planSampleRecent({2, 1, 3}, IN, TimeRule::BWD, strict), index, s);
            auto walk = runReference(planWalk(4, TimeRule::FWD, OUT, strict), index, s);
            auto tri = runReference(planTriangles(), index, s);
            for (int32_t q = 0; q < numQ; ++q) {
                const Seed seed{s.v[q], s.tau[q]};
                auto expectCycle =
                    temporalCycle(g, PathRule{TimeRule::DEADLINE, strict, deadline[q], OUT}, seed, k);
                std::optional<CycleRow> gotCycle;
                for (auto& r : cyc) {
                    if (r.q == q) {
                        gotCycle = CycleRow{r.tau, r.hop};
                    }
                }
                ASSERT_EQ(gotCycle, expectCycle);
                std::map<int32_t, int64_t> expectCount;
                for (auto& r : countPaths(g, PathRule{TimeRule::FWD, strict, 0, OUT}, seed, k).rows) {
                    expectCount[r.v] = r.count;
                }
                ASSERT_EQ(countsOf(cnt, q), expectCount);
                ASSERT_EQ(sampleRowsOf(smp, q),
                    [&] {
                        auto rows = layeredSample(g, PathRule{TimeRule::BWD, strict, 0, IN}, seed,
                            {2, 1, 3}, SampleOrder::LAST);
                        std::sort(rows.begin(), rows.end());
                        return rows;
                    }());
                ASSERT_EQ(walkRowsOf(walk, q),
                    randomWalk(g, PathRule{TimeRule::FWD, strict, 0, OUT}, seed, q, 4, s.params[3][q]));
                ASSERT_EQ(triangleRowsOf(tri, q), temporalTriangles(g, seed.v, seed.tau0, delta[q]));
            }
        } catch (const std::runtime_error& e) {
            // R1 gives up on graphs with more than WALK_LIMIT walks.
            ASSERT_NE(std::string(e.what()).find("WALK_LIMIT"), std::string::npos) << e.what();
            ++skipped;
        }
    }
    EXPECT_LT(skipped, 10);
}

// L7 / EC-09: a batch equals its queries run one by one, duplicates included.
TEST(TemporalFrontierRefTest, BatchInvariance) {
    std::mt19937_64 rng(77);
    for (int iter = 0; iter < 50; ++iter) {
        auto g = randomGraph(rng, 10, 25, 10);
        SegmentIndex index(g);
        SeedTable batch;
        for (int q = 0; q < 8; ++q) {
            if (q > 0 && rng() % 4 == 0) {
                batch.add(batch.v[q - 1], batch.tau[q - 1]);
            } else {
                batch.add(static_cast<int32_t>(rng() % g.numVertices), static_cast<int64_t>(rng() % 10));
            }
        }
        batch.setParamAll("delta", 3);
        batch.setParamAll("rng_seed", 9);
        // (Walks are excluded: their random keys contain q, so a lone run is a different walk.)
        for (auto& plan : {planReachWait(TimeRule::WAIT, OUT), planKHop(TimeRule::FWD, OUT, 3),
                 planSampleRecent({2, 2}, IN), planCountPaths(TimeRule::FWD, OUT, 3)}) {
            auto all = runReference(plan, index, batch);
            for (int q = 0; q < 8; ++q) {
                SeedTable single = oneSeed(batch.v[q], batch.tau[q]);
                single.setParamAll("delta", 3);
                single.setParamAll("rng_seed", 9);
                auto alone = runReference(plan, index, single);
                std::vector<FrontierRow> mine;
                for (auto r : all) {
                    if (r.q == q) {
                        mine.push_back(r);
                    }
                }
                ASSERT_EQ(mine.size(), alone.size());
                for (size_t i = 0; i < mine.size(); ++i) {
                    ASSERT_EQ(std::tie(mine[i].v, mine[i].tau, mine[i].hop, mine[i].e, mine[i].a),
                        std::tie(alone[i].v, alone[i].tau, alone[i].hop, alone[i].e, alone[i].a));
                }
            }
        }
    }
}

// ---- Rewrites (guide/04 §6.2) ---------------------------------------------------------------

TEST(TemporalFrontierRefTest, RewritesKeepResults) {
    std::mt19937_64 rng(5);
    for (int iter = 0; iter < 200; ++iter) {
        auto g = randomGraph(rng, 12, 30, 12);
        SegmentIndex index(g);
        SeedTable s;
        for (int q = 0; q < 4; ++q) {
            s.add(static_cast<int32_t>(rng() % g.numVertices), static_cast<int64_t>(rng() % 12) - 1);
        }
        s.setParamAll("deadline", 9);
        s.setParamAll("delta", 3);
        const bool strict = rng() % 2;
        // PL-T10: final-only merge on a monotone rule becomes an early merge.
        for (auto [rule, dir] : {std::pair{TimeRule::FWD, OUT}, std::pair{TimeRule::BWD, IN},
                 std::pair{TimeRule::DEADLINE, IN}}) {
            Plan late = planReachWait(rule, dir, strict);
            Plan early = late;
            ASSERT_EQ(earlyMerge(early), 1);
            ASSERT_TRUE(legal(early, s.schema()));
            ASSERT_EQ(std::get<FixOp>(early.ops[0].node).merge.keys, KEY_Q | KEY_V);
            auto a = runReference(late, index, s);
            auto b = runReference(early, index, s);
            for (int q = 0; q < 4; ++q) {
                ASSERT_EQ(arrivalsOf(a, q), arrivalsOf(b, q));
            }
        }
        Plan wait = planReachWait(TimeRule::WAIT, OUT, strict);
        EXPECT_EQ(earlyMerge(wait), 0);
        // PL-T11: select(tau <= deadline) after FWD reachability is pushed into the expand.
        Plan fwd = planReach(TimeRule::FWD, OUT, strict);
        fwd.ops.push_back(select({cmp(Operand::row(Col::TAU), CmpOp::LE, Operand::query("deadline"))}));
        Plan pushed = fwd;
        ASSERT_EQ(pushDeadline(pushed), 1);
        auto a = runReference(fwd, index, s);
        auto b = runReference(pushed, index, s);
        auto c = runReference(planReach(TimeRule::DEADLINE, OUT, strict), index, s);
        for (int q = 0; q < 4; ++q) {
            ASSERT_EQ(arrivalsOf(a, q), arrivalsOf(b, q));
            if (s.tau[q] <= 9) {
                ASSERT_EQ(arrivalsOf(b, q), arrivalsOf(c, q));
            }
        }
        // ... and into WAIT (which has no deadline form).
        Plan waitDl = planReachWait(TimeRule::WAIT, OUT, strict);
        waitDl.ops.push_back(select({cmp(Operand::row(Col::TAU), CmpOp::LT, Operand::query("deadline"))}));
        Plan waitPushed = waitDl;
        ASSERT_EQ(pushDeadline(waitPushed), 0); // the select follows the final merge, not the loop
        // PL-T12: final-only merge repairs the illegal plans and keeps legal ones.
        Plan bad = midMergePlan(TimeRule::WAIT, OUT, Agg::MIN_T, 3, strict);
        ASSERT_FALSE(legal(bad));
        ASSERT_EQ(finalOnlyMerge(bad), 1);
        ASSERT_TRUE(legal(bad));
        auto fixed = runReference(bad, index, s);
        for (int q = 0; q < 4; ++q) {
            ASSERT_EQ(arrivalsOf(fixed, q),
                bestArrival(g, PathRule{TimeRule::WAIT, strict, 3, OUT}, Seed{s.v[q], s.tau[q]}, -1));
        }
    }
}

// PL-T5: a dedupe is inserted in front of every sample that needs one.
TEST(TemporalFrontierRefTest, SampleDedupeInserted) {
    Plan p;
    p.ops = {expand(queryStep(TimeRule::FWD, OUT)),
        sample(queryStep(TimeRule::FWD, OUT), Policy::LAST, 2)};
    EXPECT_TRUE(violates(p, "L6", SeedSchema{{"rng_seed"}}));
    EXPECT_EQ(insertSampleDedupe(p), 1);
    EXPECT_EQ(p.ops.size(), 3u);
    EXPECT_TRUE(legal(p, SeedSchema{{"rng_seed"}}));
    EXPECT_EQ(insertSampleDedupe(p), 0);
    // A walk without its dedupe gets one inside the loop body.
    Plan walk;
    walk.ops = {layered({sample(queryStep(TimeRule::FWD, OUT), Policy::UNIFORM, 1)}, std::nullopt,
        Operand::constant(3))};
    EXPECT_TRUE(violates(walk, "L6", SeedSchema{{"rng_seed"}}));
    EXPECT_EQ(insertSampleDedupe(walk), 1);
    EXPECT_TRUE(legal(walk, SeedSchema{{"rng_seed"}}));
    // Duplicated inputs: without the dedupe the same row is sampled twice (L6).
    auto g = fixtureG0();
    SeedTable s = oneSeed(0, 0);
    // Layers 2 and 3 both reach (v4, 6): 0 -> 2 -> 4 and 0 -> 1 -> 2 -> 4.
    Plan dup;
    dup.ops = {layered({expand(queryStep(TimeRule::FWD, OUT))}, std::nullopt, Operand::constant(3)),
        sample(queryStep(TimeRule::BWD, OUT), Policy::FIRST, 1, Operand::constant(1))};
    auto withDup = run(dup, g, s, false);
    insertSampleDedupe(dup);
    auto deduped = run(dup, g, s);
    EXPECT_GT(withDup.size(), deduped.size());
}

// TM-10: lastActive reports the last round each query took part in.
TEST(TemporalFrontierRefTest, RoundsPerQuery) {
    SeedTable s;
    s.add(0, 0); // reaches v4 after 3 rounds: 0 -> 1 -> 2 -> 3 is the deepest improvement
    s.add(4, 6); // no out edge after 6 in G0
    ExecStats stats;
    run(planReach(TimeRule::FWD, OUT), fixtureG0(), s, true, &stats);
    EXPECT_EQ(stats.lastActive[0], 3);
    EXPECT_EQ(stats.lastActive[1], 0);
    EXPECT_EQ(stats.iterations, 4);
}
