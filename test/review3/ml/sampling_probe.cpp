// Review 3, ML-01: the sampler (ml/sampling.h) called directly. What the module's own tests do not cover:
// independence of the draws across minibatches and across vertices of one minibatch, Floyd's subset
// sampling at a larger degree, a minibatch's sample when the other minibatches change, degenerate weights,
// and the memory a large minibatch number costs.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "graph/csr.h"
#include "ml/sampling.h"

using namespace creekdb;

namespace {

template <typename T>
std::vector<T> toHost(const rmm::device_uvector<T>& v) {
    gpu::stream().sync();
    std::vector<T> out(v.size());
    if (!out.empty()) GG_CUDA_CHECK(cudaMemcpy(out.data(), v.data(), out.size() * sizeof(T), cudaMemcpyDefault));
    return out;
}
template <typename T>
rmm::device_uvector<T> toDevice(const std::vector<T>& h) {
    rmm::device_uvector<T> v(h.size(), gpu::stream(), gpu::memoryResource());
    if (!h.empty()) GG_CUDA_CHECK(cudaMemcpy(v.data(), h.data(), h.size() * sizeof(T), cudaMemcpyDefault));
    return v;
}

struct Graph {
    graph::Csr csr;
    rmm::device_uvector<double> weights{0, gpu::stream(), gpu::memoryResource()};
};

// edges (src, dst, weight); weights in CSR position order.
Graph build(int64_t n, const std::vector<std::tuple<int64_t, int64_t, double>>& edges) {
    std::vector<int64_t> src, dst;
    for (auto& [a, b, w] : edges) {
        src.push_back(a);
        dst.push_back(b);
    }
    auto s = toDevice(src), t = toDevice(dst);
    graph::EdgeListView e{s.data(), t.data(), nullptr, static_cast<int64_t>(src.size())};
    Graph g;
    g.csr = graph::buildCsr(e, n, n);
    auto view = g.csr.view();
    std::vector<int64_t> ids(view.numEdges);
    gpu::stream().sync();
    if (view.numEdges) GG_CUDA_CHECK(cudaMemcpy(ids.data(), view.edgeIds, ids.size() * sizeof(int64_t), cudaMemcpyDefault));
    std::vector<double> w(view.numEdges);
    for (int64_t p = 0; p < view.numEdges; ++p) w[p] = std::get<2>(edges[ids[p]]);
    g.weights = toDevice(w);
    return g;
}

struct Sample {
    std::vector<int64_t> nodes, nodeOffsets, levelOffsets, majorOffsets, majorLocal, minorLocal, major, minor, position;
    std::vector<int32_t> hop, batch;
};

Sample sample(const Graph& g, const std::vector<int64_t>& seeds, const std::vector<int32_t>& batches,
    std::vector<int32_t> fanouts, bool replace, bool weighted, uint64_t rngSeed) {
    auto ds = toDevice(seeds);
    auto db = toDevice(batches);
    ml::SampleOptions o;
    o.fanouts = std::move(fanouts);
    o.replace = replace;
    o.rngSeed = rngSeed;
    o.weights = weighted ? g.weights.data() : nullptr;
    auto r = ml::sampleNeighbors(g.csr.view(), ds.data(), batches.empty() ? nullptr : db.data(),
        static_cast<int64_t>(seeds.size()), o);
    Sample s;
    s.nodes = toHost(r.nodes);
    s.nodeOffsets = toHost(r.nodeOffsets);
    s.levelOffsets = toHost(r.levelOffsets);
    s.majorOffsets = toHost(r.majorOffsets);
    s.majorLocal = toHost(r.majorLocal);
    s.minorLocal = toHost(r.minorLocal);
    s.major = toHost(r.major);
    s.minor = toHost(r.minor);
    s.position = toHost(r.position);
    s.hop = toHost(r.hop);
    s.batch = toHost(r.batch);
    return s;
}

double chiSquare(const std::vector<double>& observed, double expected) {
    double x = 0;
    for (double o : observed) x += (o - expected) * (o - expected) / expected;
    return x;
}

class SamplingProbe : public ::testing::Test {
protected:
    void SetUp() override { gpu::initialize(0, uint64_t{1} << 30); }
};

// Vertex 0 -> 1..6, vertex 7 -> 8..13 (same shape): the draws of batch b and b + 1 for vertex 0, and of the
// vertices 0 and 7 inside one batch, must be independent (M1: H(rng_seed, batch, hop, vertex, j)).
TEST_F(SamplingProbe, DrawsAreIndependentAcrossBatchesAndVertices) {
    std::vector<std::tuple<int64_t, int64_t, double>> edges;
    for (int j = 1; j <= 6; ++j) edges.push_back({0, j, 1.0});
    for (int j = 8; j <= 13; ++j) edges.push_back({7, j, 1.0});
    auto g = build(14, edges);
    const int trials = 72000;
    std::vector<int64_t> seeds;
    std::vector<int32_t> batches;
    for (int b = 0; b < trials; ++b) {
        seeds.push_back(0);
        seeds.push_back(7);
        batches.push_back(b);
        batches.push_back(b);
    }
    for (bool replace : {false, true}) {
        auto s = sample(g, seeds, batches, {1}, replace, false, 20261110);
        ASSERT_EQ(s.minor.size(), static_cast<size_t>(2 * trials));
        std::vector<int> of0(trials, -1), of7(trials, -1);
        for (size_t e = 0; e < s.minor.size(); ++e) {
            (s.major[e] == 0 ? of0 : of7)[s.batch[e]] = static_cast<int>(s.major[e] == 0 ? s.minor[e] - 1 : s.minor[e] - 8);
        }
        std::vector<double> marginal(6, 0), acrossBatches(36, 0), acrossVertices(36, 0);
        for (int b = 0; b < trials; ++b) {
            marginal[of0[b]]++;
            acrossVertices[of0[b] * 6 + of7[b]]++;
            if (b + 1 < trials) acrossBatches[of0[b] * 6 + of0[b + 1]]++;
        }
        const double m = chiSquare(marginal, trials / 6.0);
        const double ab = chiSquare(acrossBatches, (trials - 1) / 36.0);
        const double av = chiSquare(acrossVertices, trials / 36.0);
        std::cout << "replace=" << replace << ": chi2 marginal (5 df) " << m << ", consecutive batches (35 df) " << ab
                  << ", two vertices of a batch (35 df) " << av << std::endl;
        EXPECT_LT(m, 20.52);  // 0.1% point, 5 df
        EXPECT_LT(ab, 66.62); // 0.1% point, 35 df
        EXPECT_LT(av, 66.62);
    }
}

// Floyd at degree 100, k = 50: every position is in the subset with probability 1/2 and two positions
// together with probability k(k-1)/(d(d-1)); positions are distinct.
TEST_F(SamplingProbe, FloydSubsetAtLargerDegree) {
    std::vector<std::tuple<int64_t, int64_t, double>> edges;
    const int d = 100, k = 50, trials = 20000;
    for (int j = 1; j <= d; ++j) edges.push_back({0, j, 1.0});
    auto g = build(d + 1, edges);
    std::vector<int64_t> seeds(trials, 0);
    std::vector<int32_t> batches(trials);
    for (int b = 0; b < trials; ++b) batches[b] = b;
    auto s = sample(g, seeds, batches, {k}, false, false, 7);
    ASSERT_EQ(s.minor.size(), static_cast<size_t>(trials) * k);
    std::vector<double> in(d, 0);
    double first2 = 0, firstLast = 0;
    for (int b = 0; b < trials; ++b) {
        std::set<int64_t> seen;
        for (int e = 0; e < k; ++e) seen.insert(s.minor[static_cast<size_t>(b) * k + e]);
        ASSERT_EQ(seen.size(), static_cast<size_t>(k)) << "duplicate position in batch " << b;
        for (auto v : seen) in[v - 1]++;
        first2 += seen.count(1) && seen.count(2);
        firstLast += seen.count(1) && seen.count(d);
    }
    // Each indicator is Bernoulli(1/2): z-score of every position, and the largest.
    double worst = 0;
    for (double c : in) worst = std::max(worst, std::abs(c - trials * 0.5) / std::sqrt(trials * 0.25));
    const double pPair = static_cast<double>(k) * (k - 1) / (static_cast<double>(d) * (d - 1));
    const double zPair = std::abs(first2 - trials * pPair) / std::sqrt(trials * pPair * (1 - pPair));
    const double zEnds = std::abs(firstLast - trials * pPair) / std::sqrt(trials * pPair * (1 - pPair));
    std::cout << "Floyd d=100 k=50: largest |z| over the 100 positions " << worst << ", pair (1,2) z " << zPair
              << ", pair (1,100) z " << zEnds << std::endl;
    EXPECT_LT(worst, 4.5);
    EXPECT_LT(zPair, 4.0);
    EXPECT_LT(zEnds, 4.0);
}

// M1: "a minibatch's sample does not depend on the other minibatches of the call": minibatch 3 sampled
// alone (numbered 3) equals minibatch 3 of a call with other minibatches around it, two hops.
TEST_F(SamplingProbe, MinibatchDoesNotDependOnTheOthers) {
    std::vector<std::tuple<int64_t, int64_t, double>> edges;
    const int n = 200;
    for (int v = 0; v < n; ++v) {
        for (int j : {1, 7, 13, 29, 51, 77}) edges.push_back({v, (v + j) % n, 1.0 + (v + j) % 5});
    }
    auto g = build(n, edges);
    for (bool weighted : {false, true}) {
        for (bool replace : {false, true}) {
            // (Four seeds, so that number 3 is below the number of seeds: B-L1's bound. The fourth repeats the first.)
            auto alone = sample(g, {5, 9, 5, 5}, {3, 3, 3, 3}, {3, 2}, replace, weighted, 11);
            auto many = sample(g, {1, 5, 2, 9, 5, 100, 9, 5}, {0, 3, 1, 3, 3, 4, 2, 4}, {3, 2}, replace, weighted, 11);
            // Batch 3 of `alone` is everything in it.
            std::vector<std::tuple<int32_t, int64_t, int64_t, int64_t, int64_t, int64_t>> a, m;
            for (size_t e = 0; e < alone.minor.size(); ++e) {
                ASSERT_EQ(alone.batch[e], 3);
                a.emplace_back(alone.hop[e], alone.major[e], alone.minor[e], alone.position[e], alone.majorLocal[e], alone.minorLocal[e]);
            }
            for (size_t e = 0; e < many.minor.size(); ++e) {
                if (many.batch[e] == 3) {
                    m.emplace_back(many.hop[e], many.major[e], many.minor[e], many.position[e], many.majorLocal[e], many.minorLocal[e]);
                }
            }
            EXPECT_EQ(a, m) << "weighted " << weighted << " replace " << replace;
            std::vector<int64_t> an(alone.nodes.begin() + alone.nodeOffsets[3], alone.nodes.begin() + alone.nodeOffsets[4]);
            std::vector<int64_t> mn(many.nodes.begin() + many.nodeOffsets[3], many.nodes.begin() + many.nodeOffsets[4]);
            EXPECT_EQ(an, mn);
            // Seeds first, in order of first occurrence, duplicates merged.
            ASSERT_GE(an.size(), 2u);
            EXPECT_EQ(an[0], 5);
            EXPECT_EQ(an[1], 9);
        }
    }
}

TEST_F(SamplingProbe, EdgeCases) {
    // 0 -> 1, 2, 3; 4 isolated; 5 -> 5 (self loop) x 2 (parallel).
    auto g = build(6, {{0, 1, 1.0}, {0, 2, 0.0}, {0, 3, 2.0}, {5, 5, 1.0}, {5, 5, 1.0}});
    // Fanout larger than the degree, without replacement: every edge once.
    auto s = sample(g, {0}, {}, {10}, false, false, 1);
    EXPECT_EQ(s.minor, (std::vector<int64_t>{1, 2, 3}));
    // With replacement: 10 draws.
    s = sample(g, {0}, {}, {10}, true, false, 1);
    EXPECT_EQ(s.minor.size(), 10u);
    // Isolated seed: no edges, one node.
    s = sample(g, {4}, {}, {3, 3}, false, false, 1);
    EXPECT_EQ(s.minor.size(), 0u);
    EXPECT_EQ(s.nodes, (std::vector<int64_t>{4}));
    EXPECT_EQ(s.levelOffsets, (std::vector<int64_t>{0, 1, 1, 1}));
    // Self loops with parallel edges: both positions, the vertex once.
    s = sample(g, {5}, {}, {-1, -1}, false, false, 1);
    EXPECT_EQ(s.minor, (std::vector<int64_t>{5, 5}));
    EXPECT_EQ(s.nodes, (std::vector<int64_t>{5}));
    // Empty seeds.
    s = sample(g, {}, {}, {2}, false, false, 1);
    EXPECT_EQ(s.nodes.size(), 0u);
    EXPECT_EQ(s.nodeOffsets, (std::vector<int64_t>{0}));
    // Weighted: the zero-weight edge is never taken, also when the fanout exceeds the positive edges.
    s = sample(g, {0}, {}, {3}, false, true, 1);
    EXPECT_EQ(s.minor, (std::vector<int64_t>{1, 3}));
    s = sample(g, {0}, {}, {-1}, true, true, 1);
    EXPECT_EQ(s.minor, (std::vector<int64_t>{1, 3}));
    for (uint64_t seed = 0; seed < 200; ++seed) {
        s = sample(g, {0}, {}, {4}, true, true, seed);
        ASSERT_EQ(s.minor.size(), 4u);
        for (auto v : s.minor) ASSERT_NE(v, 2) << "zero-weight edge drawn with replacement, seed " << seed;
    }
    // No fanouts: the seeds alone.
    s = sample(g, {0, 4}, {}, {}, false, false, 1);
    EXPECT_EQ(s.nodes, (std::vector<int64_t>{0, 4}));
    EXPECT_EQ(s.minor.size(), 0u);
    // Bad input.
    ml::SampleOptions o;
    o.fanouts = {0};
    auto seed0 = toDevice(std::vector<int64_t>{0});
    EXPECT_THROW(ml::sampleNeighbors(g.csr.view(), seed0.data(), nullptr, 1, o), RuntimeException);
    auto minus = toDevice(std::vector<int64_t>{-1});
    o.fanouts = {1};
    EXPECT_THROW(ml::sampleNeighbors(g.csr.view(), minus.data(), nullptr, 1, o), RuntimeException);
    auto negBatch = toDevice(std::vector<int32_t>{-1});
    EXPECT_THROW(ml::sampleNeighbors(g.csr.view(), seed0.data(), negBatch.data(), 1, o), RuntimeException);
    auto nan = toDevice(std::vector<double>{1.0, std::nan(""), 1.0, 1.0, 1.0});
    o.weights = nan.data();
    EXPECT_THROW(ml::sampleNeighbors(g.csr.view(), seed0.data(), nullptr, 1, o), RuntimeException);
    auto inf = toDevice(std::vector<double>{1.0, INFINITY, 1.0, 1.0, 1.0});
    o.weights = inf.data();
    EXPECT_THROW(ml::sampleNeighbors(g.csr.view(), seed0.data(), nullptr, 1, o), RuntimeException);
    auto neg = toDevice(std::vector<double>{1.0, -0.5, 1.0, 1.0, 1.0});
    o.weights = neg.data();
    EXPECT_THROW(ml::sampleNeighbors(g.csr.view(), seed0.data(), nullptr, 1, o), RuntimeException);
}

// B-M3, fixed: finite weights whose sum overflows a double: weighted sampling with replacement always took the
// last edge (prefix sums were inf from the second edge on). Such weights are refused now.
TEST_F(SamplingProbe, WeightSumOverflowIsRefused) {
    auto g = build(4, {{0, 1, 1e308}, {0, 2, 1e308}, {0, 3, 1e308}});
    EXPECT_THROW(sample(g, {0}, {}, {1}, true, true, 1), RuntimeException);
    EXPECT_THROW(sample(g, {0}, {}, {1}, false, true, 1), RuntimeException);
}

// B-L1, fixed: the minibatch number of a seed was taken as it is: the bookkeeping arrays have one entry per
// number up to the largest (x (hops + 1) for the levels), whatever the number of seeds (one seed with number
// 2,000,000: 128 MB). Numbers at or past the number of seeds are refused now.
TEST_F(SamplingProbe, MemoryDoesNotGrowWithTheMinibatchNumber) {
    auto g = build(4, {{0, 1, 1.0}, {0, 2, 1.0}, {0, 3, 1.0}});
    gpu::stream().sync();
    const uint64_t before = gpu::memoryUsed();
    gpu::resetMemoryPeak();
    auto small = sample(g, {0}, {0}, {2, 2}, false, false, 1);
    const uint64_t peakSmall = gpu::memoryPeak() - before;
    gpu::resetMemoryPeak();
    EXPECT_THROW(sample(g, {0}, {2000000}, {2, 2}, false, false, 1), RuntimeException);
    EXPECT_THROW(sample(g, {0}, {2147483647}, {2, 2}, false, false, 1), RuntimeException);
    const uint64_t peakBig = gpu::memoryPeak() - before;
    std::cout << "one seed, two hops: peak device memory " << peakSmall << " bytes with minibatch number 0, " << peakBig
              << " bytes with minibatch number 2000000 (refused)" << std::endl;
    EXPECT_LT(peakBig, uint64_t{1} << 20);
}

} // namespace
