// Temporal learning support (guide/10 TL-03, TL-04, TL-05) and the temporal cost model (PL-T15).
#include <cmath>
#include <map>
#include <random>
#include <set>

#include <cudf/null_mask.hpp>

#include "gpu_test_util.h"
#include "temporal/learning.h"
#include "temporal/queries.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalLearningTest : public GpuTest {};

std::vector<int64_t> i64(cudf::column_view c) {
    if (c.type().id() == cudf::type_id::INT32) {
        auto h = toHost(c.data<int32_t>(), c.size());
        return std::vector<int64_t>(h.begin(), h.end());
    }
    return toHost(c.data<int64_t>(), c.size());
}

} // namespace

// TL-04 / TL-05: degree, time-decayed degree and last time strictly before tau, never later.
TEST_F(TemporalLearningTest, TemporalDegreeNoFutureLeak) {
    std::mt19937_64 rng(1);
    for (int iter = 0; iter < 50; ++iter) {
        auto hg = randomGraph(rng, 15, 60, 20);
        auto g = deviceGraph(hg);
        SeedTable s;
        std::vector<int64_t> window;
        for (int q = 0; q < 30; ++q) {
            s.add(static_cast<int32_t>(rng() % hg.numVertices), static_cast<int64_t>(rng() % 24) - 1);
            window.push_back(static_cast<int64_t>(rng() % 8));
        }
        const bool windowed = iter % 2;
        if (windowed) {
            s.setParam("window", window);
        }
        for (auto dir : {PathDirection::OUT, PathDirection::IN}) {
            auto out = temporalDegree(g, uploadSeeds(s, hg.numVertices), dir, 0.25);
            auto count = i64(out->view().column(1));
            auto decayed = toHost(out->view().column(2).data<double>(), 30);
            auto last = i64(out->view().column(3));
            for (int q = 0; q < 30; ++q) {
                int64_t c = 0, l = INT64_MIN;
                double d = 0;
                for (auto& e : hg.segment(s.v[q], dir)) {
                    if (e.t < s.tau[q] && (!windowed || e.t >= s.tau[q] - window[q])) {
                        ++c;
                        d += std::exp(-0.25 * static_cast<double>(s.tau[q] - e.t));
                        l = std::max(l, e.t);
                    }
                }
                ASSERT_EQ(count[q], c);
                ASSERT_NEAR(decayed[q], d, 1e-9 * (1 + d));
                if (c) {
                    ASSERT_EQ(last[q], l);
                    ASSERT_LT(last[q], s.tau[q]);
                }
            }
        }
    }
}

TEST_F(TemporalLearningTest, CommonNeighbors) {
    std::mt19937_64 rng(2);
    for (int iter = 0; iter < 50; ++iter) {
        auto hg = randomGraph(rng, 10, 60, 15);
        auto g = deviceGraph(hg);
        SeedTable s;
        std::vector<int64_t> other;
        for (int q = 0; q < 20; ++q) {
            s.add(static_cast<int32_t>(rng() % hg.numVertices), static_cast<int64_t>(rng() % 18));
            other.push_back(static_cast<int64_t>(rng() % hg.numVertices));
        }
        s.setParam("other", other);
        auto out = temporalCommonNeighbors(g, uploadSeeds(s, hg.numVertices), PathDirection::OUT);
        auto count = i64(out->view().column(1));
        for (int q = 0; q < 20; ++q) {
            auto before = [&](int32_t v) {
                std::set<int32_t> w;
                for (auto& e : hg.segment(v, PathDirection::OUT)) {
                    if (e.t < s.tau[q]) {
                        w.insert(e.dst);
                    }
                }
                return w;
            };
            auto a = before(s.v[q]), b = before(static_cast<int32_t>(other[q]));
            int64_t c = 0;
            for (auto x : a) {
                c += b.contains(x);
            }
            ASSERT_EQ(count[q], c);
        }
    }
}

// TL-03: random negatives avoid the true destination and are uniform; historical ones come from
// the source's past; both are batch-invariant (counter-based keys).
TEST_F(TemporalLearningTest, NegativeSampling) {
    auto hg = ref::fixtureG0();
    auto g = deviceGraph(hg);
    SeedTable s;
    constexpr int Q = 20000;
    for (int q = 0; q < Q; ++q) {
        s.add(3, 9); // edge 3 -> 4 at 9 (hypothetical positive), past out-edges of 3: ->4 @7, ->0 @8
    }
    s.setParamAll("dst", 4);
    s.setParamAll("rng_seed", 5);
    auto ds = uploadSeeds(s, 5);
    auto rnd = negativeSamples(g, ds, NegativeKind::RANDOM, 2);
    auto neg = i64(rnd->view().column(2));
    ASSERT_EQ(neg.size(), static_cast<size_t>(2 * Q));
    std::map<int64_t, int64_t> freq;
    for (auto x : neg) {
        ASSERT_NE(x, 4);
        ASSERT_GE(x, 0);
        ASSERT_LT(x, 5);
        freq[x]++;
    }
    double chi2 = 0;
    for (int v = 0; v < 4; ++v) {
        const double e = 2.0 * Q / 4;
        chi2 += (freq[v] - e) * (freq[v] - e) / e;
    }
    EXPECT_LT(chi2, 16.27); // 3 degrees of freedom, p > 0.001
    // TGB's hist_rnd with k = 3: floor(3 / 2) = 1 from the past, the only destination other than 4 being 0, and two others that
    // 3 has not seen, all distinct.
    auto hist = i64(negativeSamples(g, ds, NegativeKind::HISTORICAL, 3)->view().column(2));
    ASSERT_EQ(hist.size(), static_cast<size_t>(3 * Q));
    for (size_t x = 0; x + 2 < hist.size(); x += 3) {
        ASSERT_EQ(hist[x], 0);
        ASSERT_TRUE(hist[x + 1] != 0 && hist[x + 1] != 4 && hist[x + 2] != 0 && hist[x + 2] != 4 && hist[x + 1] != hist[x + 2]);
    }
    // Batch invariance: the first query alone draws the same negatives.
    SeedTable one;
    one.add(3, 9);
    one.setParamAll("dst", 4);
    one.setParamAll("rng_seed", 5);
    auto alone = i64(negativeSamples(g, uploadSeeds(one, 5), NegativeKind::RANDOM, 2)->view().column(2));
    EXPECT_EQ(alone, std::vector<int64_t>(neg.begin(), neg.begin() + 2));
}

// PL-T15: estimated expand output rows vs actual on a skewed random graph; median q-error < 2.
TEST_F(TemporalLearningTest, CostModelQError) {
    std::mt19937_64 rng(17);
    constexpr int32_t N = 3000;
    constexpr int M = 60000;
    std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
    std::exponential_distribution<double> burst(1.0 / 2000);
    for (int i = 0; i < M; ++i) {
        // Skewed degrees (squared uniform) and bursty times.
        const auto u = static_cast<int32_t>(std::pow(static_cast<double>(rng() % 1000) / 1000, 2) * N);
        edges.emplace_back(u, static_cast<int32_t>(rng() % N), static_cast<int64_t>(burst(rng)));
    }
    auto hg = ref::makeTemporalGraph(N, edges);
    auto g = deviceGraph(hg);
    auto stats = computeStats(g.out, 129);
    std::vector<double> qerr;
    for (int iter = 0; iter < 200; ++iter) {
        SeedTable s;
        const int rows = 50 + static_cast<int>(rng() % 500);
        for (int r = 0; r < rows; ++r) {
            s.add(static_cast<int32_t>(rng() % N), static_cast<int64_t>(burst(rng)));
        }
        s.setParamAll("deadline", static_cast<int64_t>(burst(rng)) + 500);
        s.setParamAll("delta", 300);
        auto ds = uploadSeeds(s, N);
        auto f = seedFrontier(ds, FrontierLayout{});
        const TimeRule rules[] = {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::WAIT, TimeRule::BWD};
        const Step step = queryStep(rules[iter % 4], PathDirection::OUT);
        const double est = estimateExpandRows(g, stats, f, step, ds);
        OpContext ctx{&g, &ds, false, nullptr};
        const auto actual = static_cast<double>(expandCount(f, ExpandOp{step, false, std::nullopt}, ctx));
        const double a = std::max(actual, 1.0), b = std::max(est, 1.0);
        qerr.push_back(std::max(a, b) / std::min(a, b));
    }
    std::sort(qerr.begin(), qerr.end());
    const double median = qerr[qerr.size() / 2];
    std::cout << "PL-T15 q-error: median " << median << ", p90 " << qerr[qerr.size() * 9 / 10]
              << ", max " << qerr.back() << "\n";
    EXPECT_LT(median, 2.0);
}
