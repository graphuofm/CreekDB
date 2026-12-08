// GPU frontier operators and plans (guide/03 TM-01..TM-12) against the CPU frontier reference,
// row by row, and the ten query plans against R1 (TS-T01, TS-T02, TS-T03).
#include <chrono>
#include <random>
#include <set>

#include "creekdb/exception.h"
#include "gpu_test_util.h"
#include "processor/chunk_util.h"
#include "reference/r1.h"
#include "temporal/queries.h"
#include "temporal/table_functions.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalGpuFrontierTest : public GpuTest {};

constexpr auto OUT = PathDirection::OUT;
constexpr auto IN = PathDirection::IN;
constexpr TimeRule RULES[] = {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::WAIT, TimeRule::BWD,
    TimeRule::BWD_WINDOW};

// A graph on host and device with per-query parameters on both sides.
struct Fixture {
    ref::TemporalGraph host;
    ref::SegmentIndex index;
    TemporalGraph device;
    SeedTable seeds;
    DeviceSeeds dseeds;

    Fixture(ref::TemporalGraph g, SeedTable s)
        : host(std::move(g)), index(host), device(deviceGraph(host)), seeds(std::move(s)),
          dseeds(uploadSeeds(seeds, host.numVertices)) {}

    OpContext ctx(bool* saturated = nullptr, bool grouped = false) const {
        return OpContext{&device, &dseeds, grouped, saturated};
    }
};

SeedTable randomSeeds(std::mt19937_64& rng, int32_t n, int32_t numQ, int64_t maxT) {
    SeedTable s;
    std::vector<int64_t> deadline, delta, window, k, seed;
    for (int32_t q = 0; q < numQ; ++q) {
        s.add(static_cast<int32_t>(rng() % n), static_cast<int64_t>(rng() % (maxT + 3)) - 1);
        deadline.push_back(s.tau[q] + static_cast<int64_t>(rng() % (maxT / 2 + 2)));
        delta.push_back(static_cast<int64_t>(rng() % 5));
        window.push_back(static_cast<int64_t>(rng() % 6));
        k.push_back(static_cast<int64_t>(rng() % 4));
        seed.push_back(static_cast<int64_t>(rng()));
    }
    s.setParam("deadline", deadline);
    s.setParam("delta", delta);
    s.setParam("window", window);
    s.setParam("k", k);
    s.setParam("rng_seed", seed);
    return s;
}

// Random frontier rows with many ties: few distinct (v, tau), repeated edges, extreme times.
std::vector<ref::FrontierRow> randomRows(std::mt19937_64& rng, const ref::TemporalGraph& g,
    int32_t numQ, int64_t count, int64_t maxT, FrontierLayout l) {
    std::vector<ref::FrontierRow> rows;
    for (int64_t i = 0; i < count; ++i) {
        ref::FrontierRow r;
        r.q = static_cast<int32_t>(rng() % numQ);
        r.v = static_cast<int32_t>(rng() % g.numVertices);
        const auto x = rng() % 20;
        r.tau = x == 0 ? INT64_MIN : x == 1 ? INT64_MAX : static_cast<int64_t>(rng() % (maxT + 3)) - 1;
        r.hop = static_cast<int32_t>(rng() % 3);
        r.e = g.edges.empty() || rng() % 4 == 0 ? -1 : g.edges[rng() % g.edges.size()].eid;
        r.a = l.annotation ? 1 + static_cast<int64_t>(rng() % 3) : 1;
        if (l.parent) {
            r.pv = static_cast<int32_t>(rng() % g.numVertices);
            r.ptau = static_cast<int64_t>(rng() % 5);
        }
        for (int s = 0; s < NUM_SLOTS; ++s) {
            if ((l.slots >> s) & 1) {
                r.slot[s] = static_cast<int64_t>(rng() % 7);
            }
        }
        rows.push_back(r);
    }
    return rows;
}

Step randomStep(std::mt19937_64& rng, TimeRule rule, PathDirection dir) {
    Step s = queryStep(rule, dir, rng() % 3 != 0);
    if (rng() % 4 == 0) {
        // A clip from a query column, or a per-row parameter.
        s.clip = Param::query("deadline");
    }
    if (rule == TimeRule::DEADLINE && rng() % 4 == 0) {
        s.param = Param{Operand::row(Col::SLOT0), Operand::query("delta")};
    }
    return s;
}

} // namespace

// TM-01: columns stay aligned through concat, slice and gather; the table has one column each.
TEST_F(TemporalGpuFrontierTest, FrontierStructure) {
    std::mt19937_64 rng(1);
    auto g = ref::fixtureG0();
    const FrontierLayout l{true, true, 0b101};
    auto rows = randomRows(rng, g, 3, 50, 10, l);
    auto f = deviceFrontier(rows, l);
    EXPECT_EQ(diffRows(hostRows(f), rows, l), "");
    auto a = f.slice(0, 20);
    auto b = f.slice(20, 50);
    auto c = Frontier::concat({&a, &b}, l);
    EXPECT_EQ(diffRows(hostRows(c), rows, l), "");
    std::vector<int64_t> perm{49, 0, 7, 7, 3};
    auto gathered = f.gather(toDevice(perm));
    std::vector<ref::FrontierRow> expect;
    for (auto p : perm) {
        expect.push_back(rows[p]);
    }
    EXPECT_EQ(diffRows(hostRows(gathered), expect, l), "");
    auto table = f.toTable();
    EXPECT_EQ(table->num_columns(), 5 + 1 + 2 + 2);
    EXPECT_EQ(table->num_rows(), 50);
    EXPECT_EQ(f.columnNames().back(), "p3");
    Frontier empty(0, l);
    EXPECT_EQ(Frontier::concat({&empty, &a}, l).size(), 20);
}

// TM-02: 3 seeds on G0 give 3 rows; unknown vertices are reported with their position (EC-02).
TEST_F(TemporalGpuFrontierTest, Seeds) {
    SeedTable s;
    s.add(0, 1000);
    s.add(0, 2000);
    s.add(4, 1000);
    s.setParam("deadline", {1500, 2500, 1500});
    auto d = uploadSeeds(s, 5);
    auto f = seedFrontier(d, FrontierLayout{true, false, 0});
    auto rows = hostRows(f);
    ASSERT_EQ(rows.size(), 3u);
    EXPECT_EQ(diffRows(rows, ref::seedRows(s), f.layout()), "");
    SeedTable bad = s;
    bad.v[2] = 5;
    try {
        uploadSeeds(bad, 5);
        FAIL();
    } catch (const RuntimeException& e) {
        EXPECT_NE(std::string(e.what()).find("seed 2"), std::string::npos) << e.what();
    }
    // From a cuDF table.
    auto table = f.toTable(); // q, v, tau, hop, e, a
    auto fromTable = seedsFromTable(table->view(), {"q", "v", "tau", "hop", "e", "a"}, "v", "tau", 5);
    EXPECT_EQ(fromTable.numQueries, 3);
    EXPECT_NE(fromTable.param("hop"), nullptr);
    EXPECT_EQ(toHost(fromTable.tau), (std::vector<int64_t>{1000, 2000, 1000}));
}

// TM-03 / TM-04: expand equals the reference row by row for all five rules, both modes, both
// directions, clips and per-row parameters.
TEST_F(TemporalGpuFrontierTest, ExpandMatchesReference) {
    std::mt19937_64 rng(11);
    for (int iter = 0; iter < 60; ++iter) {
        auto g = randomGraph(rng, 15, 80, 15);
        Fixture fx(g, randomSeeds(rng, g.numVertices, 5, 15));
        const FrontierLayout l{rng() % 2 == 0, rng() % 2 == 0, 0b1};
        auto rows = randomRows(rng, fx.host, 5, static_cast<int64_t>(rng() % 200), 15, l);
        auto in = deviceFrontier(rows, l);
        for (auto rule : RULES) {
            for (auto dir : {OUT, IN}) {
                const ExpandOp op{randomStep(rng, rule, dir), true};
                for (bool grouped : {false, true}) {
                    auto out = expandOp(in, op, fx.ctx(nullptr, grouped));
                    auto expect = ref::referenceExpand(rows, op, fx.index, fx.seeds);
                    ASSERT_EQ(diffRows(hostRows(out), expect, l), "") << "rule " << int(rule);
                    ASSERT_EQ(expandCount(in, op, fx.ctx()), static_cast<int64_t>(expect.size()));
                }
            }
        }
    }
}

// TM-06.
TEST_F(TemporalGpuFrontierTest, SelectMatchesReference) {
    std::mt19937_64 rng(12);
    for (int iter = 0; iter < 40; ++iter) {
        auto g = randomGraph(rng, 10, 40, 10);
        Fixture fx(g, randomSeeds(rng, g.numVertices, 4, 10));
        const FrontierLayout l{true, true, 0b11};
        auto rows = randomRows(rng, fx.host, 4, 300, 10, l);
        auto in = deviceFrontier(rows, l);
        for (int c = 0; c < 10; ++c) {
            SelectOp op;
            const int n = 1 + static_cast<int>(rng() % 3);
            for (int i = 0; i < n; ++i) {
                const Col cols[] = {Col::V, Col::TAU, Col::HOP, Col::E, Col::A, Col::PV, Col::SLOT1};
                const Operand rhs[] = {Operand::constant(static_cast<int64_t>(rng() % 6)),
                    Operand::query("seed_v"), Operand::query("deadline"), Operand::query("seed_tau"),
                    Operand::row(Col::PTAU)};
                op.all.push_back(cmp(Operand::row(cols[rng() % 7]), static_cast<CmpOp>(rng() % 6),
                    rhs[rng() % 5]));
            }
            auto out = selectOp(in, op, fx.ctx());
            ASSERT_EQ(diffRows(hostRows(out), ref::referenceSelect(rows, op, fx.seeds), l), "");
        }
    }
}

// TM-07: every key set and agg, with ties everywhere; output order and representatives equal.
TEST_F(TemporalGpuFrontierTest, MergeMatchesReference) {
    std::mt19937_64 rng(13);
    for (int iter = 0; iter < 60; ++iter) {
        auto g = randomGraph(rng, 8, 30, 6);
        Fixture fx(g, randomSeeds(rng, g.numVertices, 3, 6));
        const FrontierLayout l{true, rng() % 2 == 0, 0};
        auto rows = randomRows(rng, fx.host, 3, static_cast<int64_t>(rng() % 400), 6, l);
        auto in = deviceFrontier(rows, l);
        for (int keys : {KEY_Q | KEY_V, KEY_Q | KEY_V | KEY_TAU, int(KEY_Q), KEY_Q | KEY_TAU}) {
            for (auto agg : {Agg::MIN_T, Agg::MAX_T, Agg::SUM_A, Agg::ANY, Agg::COUNT}) {
                const MergeSpec spec{static_cast<uint8_t>(keys), agg};
                bool sat = false;
                auto out = mergeOp(in, spec, fx.ctx(&sat));
                auto expect = ref::referenceMerge(rows, spec);
                ASSERT_EQ(diffRows(hostRows(out), expect, l), "")
                    << "keys " << int(keys) << " agg " << int(agg);
            }
        }
    }
}

// EC-12: sums saturate at INT64_MAX and are flagged.
TEST_F(TemporalGpuFrontierTest, MergeSaturates) {
    Fixture fx(ref::fixtureG0(), oneSeed(0, 0));
    const FrontierLayout l{true, false, 0};
    std::vector<ref::FrontierRow> rows(3);
    for (auto& r : rows) {
        r.a = INT64_MAX / 2 + 1;
    }
    bool sat = false;
    auto out = mergeOp(deviceFrontier(rows, l), MergeSpec{KEY_Q | KEY_V, Agg::SUM_A}, fx.ctx(&sat));
    EXPECT_TRUE(sat);
    EXPECT_EQ(hostRows(out)[0].a, INT64_MAX);
}

// TM-08: LAST, FIRST, UNIFORM, UNIFORM_NR bit-exact against the reference (including fanouts);
// EXP agrees except where the device and host exp() round differently, which the statistical test
// below covers.
TEST_F(TemporalGpuFrontierTest, SampleMatchesReference) {
    std::mt19937_64 rng(14);
    int64_t expRows = 0, expSame = 0;
    for (int iter = 0; iter < 60; ++iter) {
        auto g = randomGraph(rng, 10, 60, 12);
        Fixture fx(g, randomSeeds(rng, g.numVertices, 4, 12));
        const FrontierLayout l{false, true, 0};
        auto rows = randomRows(rng, fx.host, 4, static_cast<int64_t>(rng() % 100), 12, l);
        auto in = deviceFrontier(rows, l);
        for (auto policy : {Policy::LAST, Policy::FIRST, Policy::UNIFORM, Policy::UNIFORM_NR,
                 Policy::EXP}) {
            for (auto rule : RULES) {
                SampleOp op{randomStep(rng, rule, rng() % 2 ? OUT : IN), policy,
                    static_cast<int32_t>(rng() % 6), {}, 0.3, Operand::query("rng_seed"), true};
                if (rng() % 3 == 0) {
                    op.fanouts = {2, 0, 3};
                }
                auto out = hostRows(sampleOp(in, op, fx.ctx()));
                auto expect = ref::referenceSample(rows, op, fx.index, fx.seeds);
                if (policy == Policy::EXP) {
                    ASSERT_EQ(out.size(), expect.size());
                    expRows += static_cast<int64_t>(out.size());
                    for (size_t i = 0; i < out.size(); ++i) {
                        expSame += out[i].e == expect[i].e;
                    }
                    continue;
                }
                ASSERT_EQ(diffRows(out, expect, l), "") << "policy " << int(policy);
            }
        }
    }
    EXPECT_GE(expSame, expRows * 99 / 100);
}

// Review W5: with TIMESTAMP data (microseconds) and a lambda meant per second every absolute weight
// exp(-lambda * |t - tau|) underflows to 0; the draw must still almost surely take the nearest
// candidate, under FWD (ascending distances) and BWD (descending), per row and in closed form.
TEST_F(TemporalGpuFrontierTest, SampleExpMicrosecondsFavoursNearest) {
    constexpr int64_t SECOND = 1'000'000;
    std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
    for (int t = 1; t <= 6; ++t) {
        edges.emplace_back(0, t, t * SECOND);
    }
    auto g = ref::makeTemporalGraph(7, edges);
    constexpr int N = 20000;
    for (bool closedForm : {false, true}) {
        for (auto rule : {TimeRule::FWD, TimeRule::BWD}) {
            SeedTable s;
            for (int q = 0; q < N; ++q) {
                s.add(0, rule == TimeRule::FWD ? 0 : 7 * SECOND);
            }
            s.setParamAll("rng_seed", 5);
            Fixture fx(g, s);
            const FrontierLayout l{false, true, 0};
            auto in = seedFrontier(fx.dseeds, l);
            SampleOp op{queryStep(rule, OUT), Policy::EXP, 1, {}, 0.5, Operand::query("rng_seed"), true, closedForm};
            auto rows = hostRows(sampleOp(in, op, fx.ctx()));
            ASSERT_EQ(rows.size(), static_cast<size_t>(N));
            const int32_t nearest = rule == TimeRule::FWD ? 1 : 6;
            int64_t hits = 0;
            for (auto& r : rows) {
                hits += r.v == nearest;
            }
            EXPECT_EQ(hits, N) << "closed form " << closedForm << " rule " << static_cast<int>(rule);
        }
    }
    // The closed form at a moderate rate under BWD (weights growing along the segment) follows the
    // same exact weights as the per-row draw.
    for (bool closedForm : {false, true}) {
        SeedTable s;
        for (int q = 0; q < N; ++q) {
            s.add(0, 7 * SECOND);
        }
        s.setParamAll("rng_seed", 11);
        Fixture fx(g, s);
        const FrontierLayout l{false, true, 0};
        auto in = seedFrontier(fx.dseeds, l);
        const double lambda = 0.4 / static_cast<double>(SECOND);
        SampleOp op{queryStep(TimeRule::BWD, OUT), Policy::EXP, 1, {}, lambda, Operand::query("rng_seed"), true, closedForm};
        auto rows = hostRows(sampleOp(in, op, fx.ctx()));
        std::vector<int64_t> freq(7, 0);
        for (auto& r : rows) {
            freq[r.v]++;
        }
        double total = 0, chi2 = 0;
        std::vector<double> w(7, 0);
        for (int t = 1; t <= 6; ++t) {
            w[t] = std::exp(-0.4 * (7 - t));
            total += w[t];
        }
        for (int t = 1; t <= 6; ++t) {
            const double e = N * w[t] / total;
            chi2 += (freq[t] - e) * (freq[t] - e) / e;
        }
        EXPECT_LT(chi2, 20.52) << "closed form " << closedForm; // 5 degrees of freedom, p > 0.001
    }
}

// TS-T05: EXP(k, lambda) frequencies against the exact weights; UNIFORM_NR never repeats and is
// uniform over subsets' members.
TEST_F(TemporalGpuFrontierTest, SampleStatistics) {
    // One vertex with 6 out edges at t = 1..6, queried from tau = 0.
    std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
    for (int t = 1; t <= 6; ++t) {
        edges.emplace_back(0, t, t);
    }
    auto g = ref::makeTemporalGraph(7, edges);
    constexpr int N = 200000;
    SeedTable s;
    for (int q = 0; q < N; ++q) {
        s.add(0, 0);
    }
    s.setParamAll("rng_seed", 99);
    Fixture fx(g, s);
    const FrontierLayout l{false, true, 0};
    auto in = seedFrontier(fx.dseeds, l);
    const double lambda = 0.4;
    SampleOp exp{queryStep(TimeRule::FWD, OUT), Policy::EXP, 1, {}, lambda, Operand::query("rng_seed"), true};
    auto rows = hostRows(sampleOp(in, exp, fx.ctx()));
    ASSERT_EQ(rows.size(), static_cast<size_t>(N));
    std::vector<double> w(7, 0);
    double total = 0;
    for (int t = 1; t <= 6; ++t) {
        w[t] = std::exp(-lambda * t);
        total += w[t];
    }
    std::vector<int64_t> freq(7, 0);
    for (auto& r : rows) {
        freq[r.v]++;
    }
    double chi2 = 0;
    for (int t = 1; t <= 6; ++t) {
        const double e = N * w[t] / total;
        chi2 += (freq[t] - e) * (freq[t] - e) / e;
    }
    EXPECT_LT(chi2, 20.52); // 5 degrees of freedom, p > 0.001
    // UNIFORM_NR(3) of 6: every vertex appears with probability 1/2, never twice per query.
    SampleOp nr{queryStep(TimeRule::FWD, OUT), Policy::UNIFORM_NR, 3, {}, 0, Operand::query("rng_seed"), true};
    rows = hostRows(sampleOp(in, nr, fx.ctx()));
    ASSERT_EQ(rows.size(), static_cast<size_t>(3 * N));
    std::fill(freq.begin(), freq.end(), 0);
    for (size_t i = 0; i < rows.size(); i += 3) {
        ASSERT_EQ(rows[i].q, rows[i + 2].q);
        ASSERT_LT(rows[i].e, rows[i + 1].e);
        ASSERT_LT(rows[i + 1].e, rows[i + 2].e);
        for (int j = 0; j < 3; ++j) {
            freq[rows[i + j].v]++;
        }
    }
    chi2 = 0;
    for (int t = 1; t <= 6; ++t) {
        const double e = N / 2.0;
        chi2 += (freq[t] - e) * (freq[t] - e) / e;
    }
    EXPECT_LT(chi2, 20.52);
}

// TM-09 / TM-10 / TS-T01: the ten query plans on G0..G3 and random graphs, GPU = CPU reference row
// by row (hence = R1, see frontier_reference_test), with per-query rounds.
TEST_F(TemporalGpuFrontierTest, PlansMatchReference) {
    std::mt19937_64 rng(15);
    int plans = 0;
    for (int iter = 0; iter < 120; ++iter) {
        auto g = iter < 4 ? std::vector<ref::TemporalGraph>{ref::fixtureG0(), ref::fixtureG1(),
                                ref::fixtureG2(), ref::fixtureG3()}[iter] :
                            randomGraph(rng, 20, 60, 20);
        Fixture fx(g, randomSeeds(rng, g.numVertices, 1 + static_cast<int32_t>(rng() % 40), 20));
        const bool strict = rng() % 3 != 0;
        const int32_t k = 1 + static_cast<int32_t>(rng() % 4);
        std::vector<Plan> all;
        for (auto dir : {OUT, IN}) {
            all.push_back(planKHop(TimeRule::FWD, dir, k, strict));
            all.push_back(planKHop(TimeRule::BWD, dir, k, strict));
            all.push_back(planReach(TimeRule::FWD, dir, strict));
            all.push_back(planReach(TimeRule::DEADLINE, dir, strict));
            all.push_back(planReach(TimeRule::BWD, dir, strict));
            all.push_back(planReachWait(TimeRule::WAIT, dir, strict));
            all.push_back(planReachWait(TimeRule::BWD_WINDOW, dir, strict));
            all.push_back(planAsOf(dir));
            all.push_back(planSampleRecent({2, 1, 3}, dir, TimeRule::BWD, strict));
            all.push_back(planSampleRecent({3, 2}, dir, TimeRule::FWD, strict, Policy::UNIFORM_NR));
        }
        all.push_back(planCycle(k, strict));
        all.push_back(planWalk(4, TimeRule::FWD, OUT, strict));
        all.push_back(planReachSeries(OUT, strict));
        all.push_back(planCountPaths(TimeRule::FWD, OUT, k, strict));
        all.push_back(planCountPaths(TimeRule::WAIT, IN, k, strict));
        all.push_back(planTriangles());
        if (strict) {
            all.push_back(planCountPaths(TimeRule::FWD, OUT, -1, true));
        }
        // Per-query k.
        Plan perQueryK = planKHop(TimeRule::DEADLINE, OUT, 0, strict);
        std::get<LayeredOp>(perQueryK.ops[0].node).k = Operand::query("k");
        all.push_back(perQueryK);
        for (auto& p : all) {
            ref::ExecStats cs;
            ExecStats gs;
            auto expect = ref::runReference(p, fx.index, fx.seeds, &cs);
            auto got = execute(p, fx.device, fx.dseeds, {}, &gs);
            ASSERT_EQ(diffRows(hostRows(got), expect, got.layout()), "") << toString(p);
            ASSERT_EQ(gs.lastActive, cs.lastActive) << toString(p);
            ASSERT_EQ(gs.iterations, cs.iterations) << toString(p);
            ASSERT_EQ(gs.terminated, cs.terminated);
            ++plans;
        }
    }
    EXPECT_GT(plans, 3000);
}

// guide/04 §6.3 on the GPU: the illegal plans give exactly the wrong answers, the legal ones the
// right ones (TS-T04).
TEST_F(TemporalGpuFrontierTest, Section63OnGpu) {
    auto run = [&](const Plan& p, const ref::TemporalGraph& g, SeedTable s, bool check) {
        Fixture fx(g, std::move(s));
        auto rows = hostRows(execute(p, fx.device, fx.dseeds, ExecOptions{check}));
        return timesOf(rows);
    };
    auto midMerge = [](TimeRule rule, PathDirection dir, Agg agg, int64_t param) {
        Step s{dir, rule, true, std::nullopt, std::nullopt};
        if (rule != TimeRule::FWD && rule != TimeRule::BWD) {
            s.param = Param::constant(param);
        }
        Plan p;
        p.ops = {fix({expand(s)}, MergeSpec{KEY_Q | KEY_V, agg})};
        return p;
    };
    using Times = std::map<int32_t, int64_t>;
    auto g0 = ref::fixtureG0();
    auto g1 = ref::fixtureG1();
    EXPECT_EQ(run(midMerge(TimeRule::WAIT, OUT, Agg::MIN_T, 3), g1, oneSeed(0, 0), false),
        (Times{{0, 0}, {1, 1}, {2, 2}}));
    SeedTable wait = oneSeed(0, 0);
    wait.setParamAll("delta", 3);
    EXPECT_EQ(run(planReachWait(TimeRule::WAIT, OUT), g1, wait, true),
        (Times{{0, 0}, {1, 1}, {2, 2}, {3, 6}}));
    EXPECT_EQ(run(midMerge(TimeRule::BWD_WINDOW, IN, Agg::MAX_T, 3), g0, oneSeed(3, 6), false),
        (Times{{3, 6}, {1, 5}, {2, 3}}));
    EXPECT_EQ(run(midMerge(TimeRule::FWD, OUT, Agg::MAX_T, 0), g0, oneSeed(0, 0), false),
        (Times{{0, 8}, {1, 1}, {2, 4}, {3, 5}, {4, 7}}));
    EXPECT_EQ(run(midMerge(TimeRule::BWD, IN, Agg::MIN_T, 0), g0, oneSeed(0, 9), false),
        (Times{{0, 1}, {1, 2}, {2, 3}, {3, 8}, {4, 2}}));
    EXPECT_EQ(run(planReach(TimeRule::BWD, IN), g0, oneSeed(0, 9), true),
        (Times{{0, 9}, {1, 5}, {2, 3}, {3, 8}, {4, 2}}));
    EXPECT_THROW(run(midMerge(TimeRule::WAIT, OUT, Agg::MIN_T, 3), g1, oneSeed(0, 0), true),
        PlannerException);
    // COUNT with mid key (q, v) on G3.
    Plan wrongCount = planCountPaths(TimeRule::FWD, OUT, 3);
    std::get<LayeredOp>(wrongCount.ops[0].node).merge->keys = KEY_Q | KEY_V;
    Fixture g3(ref::fixtureG3(), oneSeed(0, 0));
    EXPECT_EQ(countsOf(hostRows(execute(wrongCount, g3.device, g3.dseeds, ExecOptions{false})))[4], 2);
    EXPECT_EQ(countsOf(hostRows(execute(planCountPaths(TimeRule::FWD, OUT, 3), g3.device, g3.dseeds)))[4], 1);
    // Non-strict COUNT without k does not terminate on G2.
    Fixture g2(ref::fixtureG2(), oneSeed(0, 5));
    Plan forever = planCountPaths(TimeRule::FWD, OUT, -1, false);
    std::get<LayeredOp>(forever.ops[0].node).maxIter = 40;
    EXPECT_THROW(execute(forever, g2.device, g2.dseeds), PlannerException);
    ExecStats st;
    execute(forever, g2.device, g2.dseeds, ExecOptions{false}, &st);
    EXPECT_FALSE(st.terminated);
}

// L7 / TS-T03: a batch equals its queries run one by one; permuting and duplicating seeds permutes
// and duplicates the results.
TEST_F(TemporalGpuFrontierTest, BatchInvariance) {
    std::mt19937_64 rng(16);
    for (int iter = 0; iter < 20; ++iter) {
        auto g = randomGraph(rng, 20, 60, 20);
        auto seeds = randomSeeds(rng, g.numVertices, 50, 20);
        Fixture fx(g, seeds);
        for (auto& plan : {planReachWait(TimeRule::WAIT, OUT), planKHop(TimeRule::FWD, IN, 3),
                 planCountPaths(TimeRule::FWD, OUT, 3), planReach(TimeRule::DEADLINE, OUT)}) {
            auto batch = hostRows(execute(plan, fx.device, fx.dseeds));
            for (int32_t q = 0; q < 50; q += 7) {
                SeedTable one;
                one.add(seeds.v[q], seeds.tau[q]);
                for (size_t p = 0; p < seeds.paramNames.size(); ++p) {
                    one.setParam(seeds.paramNames[p], {seeds.params[p][q]});
                }
                auto d1 = uploadSeeds(one, g.numVertices);
                auto alone = hostRows(execute(plan, fx.device, d1));
                std::vector<ref::FrontierRow> mine;
                for (auto r : batch) {
                    if (r.q == q) {
                        r.q = 0;
                        mine.push_back(r);
                    }
                }
                ASSERT_EQ(diffRows(mine, alone, layoutFor(plan)), "");
            }
        }
    }
}

// TM-11 and TM-12: grouping by vertex and chunked expansion leave every result unchanged.
TEST_F(TemporalGpuFrontierTest, GroupingAndChunkingKeepResults) {
    std::mt19937_64 rng(17);
    int64_t chunks = 0;
    for (int iter = 0; iter < 30; ++iter) {
        auto g = randomGraph(rng, 20, 60, 20);
        Fixture fx(g, randomSeeds(rng, g.numVertices, 30, 20));
        for (auto& plan : {planReach(TimeRule::FWD, OUT), planReachWait(TimeRule::WAIT, IN),
                 planKHop(TimeRule::FWD, OUT, 3), planCountPaths(TimeRule::FWD, OUT, 3),
                 planReachSeries(OUT)}) {
            auto base = hostRows(execute(plan, fx.device, fx.dseeds));
            ExecStats st;
            auto grouped = hostRows(execute(plan, fx.device, fx.dseeds, ExecOptions{true, 0, true}));
            auto chunked = hostRows(execute(plan, fx.device, fx.dseeds, ExecOptions{true, 3, false}, &st));
            ASSERT_EQ(diffRows(grouped, base, layoutFor(plan)), "");
            ASSERT_EQ(diffRows(chunked, base, layoutFor(plan)), "");
            chunks += st.expandChunks;
        }
    }
    EXPECT_GT(chunks, 100);
}

// TM-13: a series of windows over one source shares searches: fewer than rows, the same answer.
TEST_F(TemporalGpuFrontierTest, SharedSeriesFewerSearches) {
    std::mt19937_64 rng(41);
    ref::TemporalGraph g;
    g.numVertices = 100;
    for (int64_t e = 0; e < 3000; ++e) {
        g.edges.push_back({static_cast<int32_t>(rng() % g.numVertices), static_cast<int32_t>(rng() % g.numVertices),
            static_cast<int64_t>(rng() % 2000), e});
    }
    std::vector<int64_t> times;
    for (int64_t t = 100; t < 2000; t += 20) {
        times.push_back(t);
    }
    auto seeds = uploadSeeds(seriesSeeds(7, times, 300), g.numVertices);
    auto device = deviceGraph(g);
    const auto plan = planReachSeries(OUT);
    ExecStats plain, shared;
    ExecOptions share;
    share.shareTimeSeries = true;
    auto a = hostRows(execute(plan, device, seeds, {}, &plain));
    auto b = hostRows(execute(plan, device, seeds, share, &shared));
    ASSERT_EQ(diffRows(b, a, layoutFor(plan)), "");
    EXPECT_LT(shared.segmentSearches, plain.segmentSearches);
    std::cout << "TM-13: segment searches " << plain.segmentSearches << " -> " << shared.segmentSearches << "\n";
}

// TM-13 / PL-T13: merged expansions give every query its own answer: the plain frontier and the brute force
// agree, over strict and non-strict rules, both directions, repeated and unsorted times. A hub vertex with a
// long segment and many starts: the rows read fall by more than the number of queries times its window.
TEST_F(TemporalGpuFrontierTest, MergedSeriesMatchesEveryStart) {
    std::mt19937_64 rng(77);
    for (int graph = 0; graph < 40; ++graph) {
        ref::TemporalGraph g;
        g.numVertices = 2 + static_cast<int32_t>(rng() % 12);
        const int m = static_cast<int>(rng() % 60);
        const int64_t span = 1 + static_cast<int64_t>(rng() % 30); // few times: ties and equal times too
        for (int64_t e = 0; e < m; ++e) {
            g.edges.push_back({static_cast<int32_t>(rng() % g.numVertices), static_cast<int32_t>(rng() % g.numVertices),
                static_cast<int64_t>(rng() % span), e});
        }
        std::vector<int64_t> times;
        const int q = 1 + static_cast<int>(rng() % 12);
        for (int i = 0; i < q; ++i) {
            times.push_back(static_cast<int64_t>(rng() % (span + 4)) - 2);
        }
        const int64_t window = static_cast<int64_t>(rng() % (span + 3));
        const int32_t v = static_cast<int32_t>(rng() % g.numVertices);
        auto device = deviceGraph(g);
        for (const bool strict : {true, false}) {
            for (const auto dir : {OUT, PathDirection::IN}) {
                std::set<std::pair<int64_t, int64_t>> brute;
                for (const auto& r : ref::reachSeries(g, dir, strict, v, times, window)) {
                    brute.insert({r.q, r.count});
                }
                auto got = tReachSeriesMerged(device, v, times, window, dir, strict);
                std::set<std::pair<int64_t, int64_t>> merged;
                auto qs = processor::copyColumnToHost(got.table->view().column(0), LogicalType(TypeID::INT32));
                auto cs = processor::copyColumnToHost(got.table->view().column(1), LogicalType(TypeID::INT64));
                for (size_t i = 0; i < qs.size(); ++i) {
                    merged.insert({qs[i].get<int32_t>(), cs[i].get<int64_t>()});
                }
                ASSERT_EQ(merged, brute) << "graph " << graph << " strict " << strict;
            }
        }
    }
}

TEST_F(TemporalGpuFrontierTest, MergedSeriesReadsFewerRows) {
    std::mt19937_64 rng(41);
    ref::TemporalGraph g;
    g.numVertices = 200;
    for (int64_t e = 0; e < 40000; ++e) {
        g.edges.push_back({static_cast<int32_t>(rng() % g.numVertices), static_cast<int32_t>(rng() % g.numVertices),
            static_cast<int64_t>(rng() % 20000), e});
    }
    std::vector<int64_t> times;
    for (int64_t t = 100; t < 20000; t += 20) {
        times.push_back(t);
    }
    constexpr int64_t WINDOW = 500;
    auto device = deviceGraph(g);
    auto seeds = uploadSeeds(seriesSeeds(7, times, WINDOW), g.numVertices);
    ExecStats plain;
    auto expected = hostRows(execute(planReachSeries(OUT), device, seeds, {}, &plain));
    auto merged = tReachSeriesMerged(device, 7, times, WINDOW, OUT, true);
    auto qs = processor::copyColumnToHost(merged.table->view().column(0), LogicalType(TypeID::INT32));
    auto cs = processor::copyColumnToHost(merged.table->view().column(1), LogicalType(TypeID::INT64));
    ASSERT_EQ(qs.size(), expected.size());
    for (size_t i = 0; i < qs.size(); ++i) {
        ASSERT_EQ(qs[i].get<int32_t>(), expected[i].q) << i;
        ASSERT_EQ(cs[i].get<int64_t>(), expected[i].a) << i;
    }
    std::cout << "TM-13: " << times.size() << " windows, rows expanded " << plain.expandedRows << " -> " << merged.stats.expandedRows << ", rounds "
              << plain.iterations << " -> " << merged.stats.iterations << "\n";
    EXPECT_LT(merged.stats.expandedRows * 5, plain.expandedRows);
}

// PL-T13: the legality table. Only QY-07's plan with a monotone forward rule may be merged.
TEST_F(TemporalGpuFrontierTest, MergedExpansionLegality) {
    EXPECT_TRUE(mergedExpansionLegal(planReachSeries(OUT)).empty());
    EXPECT_TRUE(mergedExpansionLegal(planReachSeries(PathDirection::IN, false)).empty());
    auto waitSeries = planReachWait(TimeRule::WAIT, OUT, true);
    waitSeries.ops.push_back(merge(KEY_Q, Agg::COUNT));
    EXPECT_FALSE(mergedExpansionLegal(waitSeries).empty());
    EXPECT_FALSE(mergedExpansionLegal(planKHop(TimeRule::DEADLINE, OUT, 3, true)).empty());
    EXPECT_FALSE(mergedExpansionLegal(planCountPaths(TimeRule::DEADLINE, OUT, 3, true)).empty());
    EXPECT_FALSE(mergedExpansionLegal(planReach(TimeRule::FWD, OUT, true)).empty()); // no count: answers per vertex
    Plan bwd = planReach(TimeRule::BWD, OUT, true);
    bwd.ops.push_back(merge(KEY_Q, Agg::COUNT));
    EXPECT_FALSE(mergedExpansionLegal(bwd).empty());
    // WAIT is not downward closed: from start 8 the edge at 10 can be taken, from start 0 it cannot.
    ref::TemporalGraph g;
    g.numVertices = 2;
    g.edges = {{0, 1, 10, 0}};
    const ref::PathRule rule{TimeRule::WAIT, true, 5, OUT};
    const auto later = ref::bestArrival(g, rule, ref::Seed{0, 8}, -1);
    const auto earlier = ref::bestArrival(g, rule, ref::Seed{0, 0}, -1);
    EXPECT_EQ(later.size(), 2u);
    EXPECT_EQ(earlier.size(), 1u);
    EXPECT_THROW(requireMergedExpansion(waitSeries), PlannerException);
}

// TM-11: rows on one vertex read its segment in one go: the segment switches of an expand fall from
// (almost) one per row to one per vertex, and the time with them, while the result stays the same.
TEST_F(TemporalGpuFrontierTest, GroupingReducesSegmentReads) {
    std::mt19937_64 rng(23);
    ref::TemporalGraph g;
    g.numVertices = 2000;
    for (int64_t e = 0; e < 200000; ++e) {
        g.edges.push_back({static_cast<int32_t>(rng() % g.numVertices), static_cast<int32_t>(rng() % g.numVertices),
            static_cast<int64_t>(rng() % 100000), e});
    }
    constexpr int64_t ROWS = 20000;
    SeedTable table;
    std::vector<int32_t> vertices;
    for (int64_t i = 0; i < ROWS; ++i) {
        const auto v = static_cast<int32_t>(rng() % g.numVertices);
        vertices.push_back(v);
        table.add(v, 0);
    }
    auto seeds = uploadSeeds(table, g.numVertices);
    auto device = deviceGraph(g);
    OpContext plain{&device, &seeds, false, nullptr}, grouped{&device, &seeds, true, nullptr};
    const ExpandOp op{queryStep(TimeRule::FWD, OUT, true), false, std::nullopt};
    const auto frontier = seedFrontier(seeds, FrontierLayout{});
    int64_t switchesPlain = 1;
    for (size_t i = 1; i < vertices.size(); ++i) {
        switchesPlain += vertices[i] != vertices[i - 1];
    }
    std::set<int32_t> distinct(vertices.begin(), vertices.end());
    const auto switchesGrouped = static_cast<int64_t>(distinct.size());
    EXPECT_GT(switchesPlain, 5 * switchesGrouped);
    auto timed = [&](const OpContext& ctx) {
        const auto start = std::chrono::steady_clock::now();
        auto out = expandOp(frontier, op, ctx);
        gpu::stream().sync();
        return std::make_pair(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), out.size());
    };
    auto [plainMs, plainRows] = timed(plain);
    auto [groupedMs, groupedRows] = timed(grouped);
    EXPECT_EQ(plainRows, groupedRows);
    std::cout << "TM-11: segment switches " << switchesPlain << " -> " << switchesGrouped << ", expand of " << plainRows
              << " rows: " << plainMs << " ms -> " << groupedMs << " ms\n";
}

// TM-05: one vertex of degree 10^7 expands with one thread per output row.
TEST_F(TemporalGpuFrontierTest, StarGraphTenMillion) {
    constexpr int64_t M = 10'000'000;
    constexpr int32_t N = 1'000;
    TemporalGraph g;
    {
        std::vector<int32_t> src(M, 0), dst(M);
        std::vector<int64_t> ts(M);
        for (int64_t i = 0; i < M; ++i) {
            dst[i] = 1 + static_cast<int32_t>(i % (N - 1));
            ts[i] = (i * 7919) % M; // a permutation of 0..M-1
        }
        auto dsrc = toDevice(src);
        auto ddst = toDevice(dst);
        auto dts = toDevice(ts);
        TemporalEdgeListView edges{dsrc.data(), ddst.data(), dts.data(), nullptr, nullptr, M};
        g.out = buildTemporalCsr(edges, N, PathDirection::OUT);
    }
    EXPECT_EQ(validate(g.out), "");
    SeedTable s;
    s.add(0, M / 2 - 1); // half the edges are later
    s.add(5, 0);         // leaves have no out edges
    auto ds = uploadSeeds(s, N);
    auto in = seedFrontier(ds, FrontierLayout{});
    OpContext ctx{&g, &ds, false, nullptr};
    const ExpandOp op{queryStep(TimeRule::FWD, OUT), false};
    EXPECT_EQ(expandCount(in, op, ctx), M / 2);
    auto out = expandOp(in, op, ctx);
    ASSERT_EQ(out.size(), M / 2);
    // Spot checks: times strictly increasing from tau0 + 1, all from query 0.
    auto tau = toHost(out.tau.data(), 1000);
    for (int i = 0; i < 1000; ++i) {
        ASSERT_EQ(tau[i], M / 2 + i);
    }
    auto lastTau = toHost(out.tau.data() + out.size() - 1, 1);
    EXPECT_EQ(lastTau[0], M - 1);
    auto q = toHost(out.q);
    EXPECT_EQ(std::count(q.begin(), q.end(), 0), M / 2);
}
