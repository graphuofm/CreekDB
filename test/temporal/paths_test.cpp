// Fastest, fewest-hop, cheapest and interval-availability paths on the GPU (guide/10 TP-04..TP-07,
// TE-09, TO-04) against R1 and the plain Pareto reference.
#include <random>

#include "creekdb/exception.h"
#include "gpu_test_util.h"
#include "reference/pareto_reference.h"
#include "temporal/paths.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalPathsTest : public GpuTest {};

constexpr auto OUT = PathDirection::OUT;
constexpr auto IN = PathDirection::IN;

using Rows = std::vector<std::vector<int64_t>>;

std::vector<int64_t> intCol(const TableResult& r, int c) {
    auto v = r.table->view().column(c);
    std::vector<int64_t> out(v.size());
    if (v.type().id() == cudf::type_id::INT32) {
        auto h = toHost(v.data<int32_t>(), v.size());
        std::copy(h.begin(), h.end(), out.begin());
    } else if (v.type().id() == cudf::type_id::FLOAT64) {
        auto h = toHost(v.data<double>(), v.size());
        for (size_t i = 0; i < h.size(); ++i) {
            out[i] = static_cast<int64_t>(h[i] * 1000); // costs are multiples of 1/4
        }
    } else {
        out = toHost(v.data<int64_t>(), v.size());
    }
    return out;
}

Rows rowsOf(const TableResult& r) {
    std::vector<std::vector<int64_t>> cols;
    for (int c = 0; c < r.table->num_columns(); ++c) {
        cols.push_back(intCol(r, c));
    }
    Rows rows(r.table->num_rows());
    for (size_t i = 0; i < rows.size(); ++i) {
        for (auto& c : cols) {
            rows[i].push_back(c[i]);
        }
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

void add(Rows& rows, int32_t q, const std::vector<ref::FastestRow>& r) {
    for (auto& x : r) {
        rows.push_back({q, x.v, x.duration, x.departure, x.arrival, x.hops});
    }
}
void add(Rows& rows, int32_t q, const std::vector<ref::FewestHopsRow>& r) {
    for (auto& x : r) {
        rows.push_back({q, x.v, x.hops, x.arrival});
    }
}
void add(Rows& rows, int32_t q, const std::vector<ref::CheapestRow>& r) {
    for (auto& x : r) {
        rows.push_back({q, x.v, static_cast<int64_t>(x.cost * 1000), x.arrival, x.hops});
    }
}

} // namespace

// guide/10 §4: the four kinds of path from v0 on G0 differ.
TEST_F(TemporalPathsTest, SpecExampleFourKinds) {
    auto g = deviceGraph(ref::fixtureG0());
    SeedTable s = oneSeed(0, 0);
    auto ds = uploadSeeds(s, 5);
    std::map<int64_t, int64_t> fastest;
    for (auto& r : rowsOf(tFastest(g, ds))) {
        fastest[r[1]] = r[2];
    }
    EXPECT_EQ(fastest, (std::map<int64_t, int64_t>{{0, 7}, {1, 0}, {2, 0}, {3, 2}, {4, 2}}));
    EXPECT_EQ(rowsOf(tFewestHops(g, ds)),
        (Rows{{0, 0, 0, 0}, {0, 1, 1, 1}, {0, 2, 1, 4}, {0, 3, 2, 5}, {0, 4, 2, 6}}));
    // Unit weights: cheapest = fewest hops.
    EXPECT_EQ(rowsOf(tCheapest(g, ds)),
        (Rows{{0, 0, 0, 0, 0}, {0, 1, 1000, 1, 1}, {0, 2, 1000, 4, 1}, {0, 3, 2000, 5, 2},
            {0, 4, 2000, 6, 2}}));
}

// TO-04: WAIT and BWD_WINDOW are refused; unchecked they reproduce the plain pruned algorithm's
// (wrong) answers.
TEST_F(TemporalPathsTest, IllegalRulesRefused) {
    auto g = deviceGraph(ref::fixtureG1());
    SeedTable s = oneSeed(0, 0);
    s.setParamAll("delta", 3);
    auto ds = uploadSeeds(s, 4);
    EXPECT_THROW(tFastest(g, ds, PathOptions{TimeRule::WAIT}), PlannerException);
    EXPECT_THROW(tFewestHops(g, ds, PathOptions{TimeRule::BWD_WINDOW, IN}), PlannerException);
    EXPECT_THROW(tCheapest(g, ds, PathOptions{TimeRule::DEADLINE}), PlannerException); // no deadline
}

// TP-04 / TP-05 / TP-06 on random graphs and batches vs R1 (legal rules), and vs the plain pruned
// reference with WAIT / BWD_WINDOW run unchecked.
TEST_F(TemporalPathsTest, RandomGraphsVsR1) {
    std::mt19937_64 rng(404);
    int wrongIllegal = 0;
    for (int iter = 0; iter < 120; ++iter) {
        auto hg = randomGraph(rng, 15, 40, 15);
        for (auto& e : hg.edges) {
            e.w = static_cast<double>(rng() % 9) / 4; // exact in float
        }
        auto g = deviceGraph(hg, true);
        const int32_t numQ = 1 + static_cast<int32_t>(rng() % 6);
        SeedTable s;
        std::vector<int64_t> deadline, delta, window;
        for (int32_t q = 0; q < numQ; ++q) {
            s.add(static_cast<int32_t>(rng() % hg.numVertices), static_cast<int64_t>(rng() % 15) - 1);
            deadline.push_back(s.tau[q] + 2 + static_cast<int64_t>(rng() % 12));
            delta.push_back(1 + static_cast<int64_t>(rng() % 4));
            window.push_back(1 + static_cast<int64_t>(rng() % 4));
        }
        s.setParam("deadline", deadline);
        s.setParam("delta", delta);
        s.setParam("window", window);
        auto ds = uploadSeeds(s, hg.numVertices);
        const bool strict = rng() % 3 != 0;
        struct Case {
            TimeRule rule;
            PathDirection dir;
        };
        for (auto c : {Case{TimeRule::FWD, OUT}, Case{TimeRule::DEADLINE, OUT}, Case{TimeRule::FWD, IN},
                 Case{TimeRule::BWD, IN}, Case{TimeRule::BWD, OUT}, Case{TimeRule::WAIT, OUT},
                 Case{TimeRule::BWD_WINDOW, IN}}) {
            const bool legal = isMonotoneRule(c.rule);
            PathOptions o{c.rule, c.dir, strict};
            o.exec.check = legal;
            Rows fastest, fewest, cheapest, fastestPruned, fewestPruned, cheapestPruned;
            try {
                for (int32_t q = 0; q < numQ; ++q) {
                    const int64_t param = c.rule == TimeRule::DEADLINE ? deadline[q] :
                                          c.rule == TimeRule::WAIT     ? delta[q] :
                                                                         window[q];
                    const ref::PathRule r{c.rule, strict, param, c.dir};
                    const ref::Seed seed{s.v[q], s.tau[q]};
                    add(fastest, q, ref::fastestPaths(hg, r, seed));
                    add(fewest, q, ref::fewestHopPaths(hg, r, seed));
                    add(cheapest, q, ref::cheapestPaths(hg, r, seed));
                    add(fastestPruned, q, ref::fastestPruned(hg, r, seed));
                    add(fewestPruned, q, ref::fewestHopsPruned(hg, r, seed));
                    add(cheapestPruned, q, ref::cheapestPruned(hg, r, seed));
                }
            } catch (const std::runtime_error&) {
                continue; // R1 walk limit
            }
            for (auto* rows : {&fastest, &fewest, &cheapest, &fastestPruned, &fewestPruned, &cheapestPruned}) {
                std::sort(rows->begin(), rows->end());
            }
            auto gf = rowsOf(tFastest(g, ds, o));
            auto gh = rowsOf(tFewestHops(g, ds, o));
            auto gc = rowsOf(tCheapest(g, ds, o));
            // The GPU runs the pruned algorithm: always equal to the plain pruned reference ...
            ASSERT_EQ(gf, fastestPruned) << "rule " << int(c.rule);
            ASSERT_EQ(gh, fewestPruned) << "rule " << int(c.rule);
            ASSERT_EQ(gc, cheapestPruned) << "rule " << int(c.rule);
            if (legal) {
                // ... which is exact for monotone rules.
                ASSERT_EQ(gf, fastest) << "rule " << int(c.rule);
                ASSERT_EQ(gh, fewest) << "rule " << int(c.rule);
                ASSERT_EQ(gc, cheapest) << "rule " << int(c.rule);
            } else {
                wrongIllegal += gf != fastest || gh != fewest || gc != cheapest;
            }
        }
    }
    EXPECT_GT(wrongIllegal, 0);
}

// TP-07, the G4 example of guide/10 §4, then random interval graphs vs R1.
TEST_F(TemporalPathsTest, IntervalAvailability) {
    auto build = [](const std::vector<ref::IntervalEdge>& edges, int32_t n) {
        std::vector<int32_t> src, dst;
        std::vector<int64_t> start, end, dur;
        for (auto& e : edges) {
            src.push_back(e.src);
            dst.push_back(e.dst);
            start.push_back(e.start);
            end.push_back(e.end);
            dur.push_back(e.duration);
        }
        auto a = toDevice(src), b = toDevice(dst);
        auto c = toDevice(start), d = toDevice(end), e = toDevice(dur);
        return buildIntervalGraph(a.data(), b.data(), c.data(), d.data(), e.data(), nullptr,
            static_cast<int64_t>(src.size()), n);
    };
    auto g4 = [](int64_t d) {
        return std::vector<ref::IntervalEdge>{{0, 1, 1, 3, d}, {1, 2, 0, 2, d}, {1, 2, 5, 8, d},
            {0, 2, 6, 9, d}};
    };
    auto arrive = [&](int64_t t0, int64_t d) {
        auto g = build(g4(d), 3);
        std::map<int64_t, int64_t> out;
        for (auto& r : rowsOf(tIntervalEarliest(g, uploadSeeds(oneSeed(0, t0), 3)))) {
            out[r[1]] = r[2];
        }
        return out;
    };
    using M = std::map<int64_t, int64_t>;
    EXPECT_EQ(arrive(0, 0), (M{{0, 0}, {1, 1}, {2, 1}}));
    EXPECT_EQ(arrive(2, 0), (M{{0, 2}, {1, 2}, {2, 5}}));
    EXPECT_EQ(arrive(4, 0), (M{{0, 4}, {2, 6}}));
    EXPECT_EQ(arrive(0, 1), (M{{0, 0}, {1, 2}, {2, 6}}));

    std::mt19937_64 rng(77);
    for (int iter = 0; iter < 150; ++iter) {
        const int32_t n = 1 + static_cast<int32_t>(rng() % 10);
        std::vector<ref::IntervalEdge> edges;
        const int m = static_cast<int>(rng() % 25);
        for (int i = 0; i < m; ++i) {
            const int64_t s = static_cast<int64_t>(rng() % 15);
            edges.push_back({static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n), s,
                s + static_cast<int64_t>(rng() % 6), static_cast<int64_t>(rng() % 3)});
        }
        auto g = build(edges, n);
        SeedTable s;
        for (int q = 0; q < 5; ++q) {
            s.add(static_cast<int32_t>(rng() % n), static_cast<int64_t>(rng() % 12));
        }
        Rows expect;
        for (int32_t q = 0; q < 5; ++q) {
            for (auto& r : ref::intervalEarliestArrival(n, edges, ref::Seed{s.v[q], s.tau[q]})) {
                expect.push_back({q, r.v, r.time, r.hops});
            }
        }
        std::sort(expect.begin(), expect.end());
        ASSERT_EQ(rowsOf(tIntervalEarliest(g, uploadSeeds(s, n))), expect) << "graph " << iter;
    }
}
