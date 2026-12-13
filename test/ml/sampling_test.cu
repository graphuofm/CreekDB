// ML-01: the GNN neighbour sampler (ml/sampling.h). Distribution checks against the exact
// probabilities and against cuGraph 26.10's own sampler on the same zero-copy graph view (many
// independent minibatches of one seed each), plus the structure of multi-hop samples against a
// host reference of the documented semantics. The cuGraph comparisons only when built with CREEKDB_BUILD_CUGRAPH
// (CREEKDB_HAVE_CUGRAPH); the exact ones always.

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#ifdef CREEKDB_HAVE_CUGRAPH
#include <cugraph/sampling_functions.hpp>
#include <raft/random/rng_state.hpp>
#endif

#include "common/gpu.h"
#include "creekdb/exception.h"
#ifdef CREEKDB_HAVE_CUGRAPH
#include "graph/cugraph_bridge.h"
#endif
#include "graph/csr.h"
#include "ml/sampling.h"

using namespace creekdb;

namespace {

template <typename T>
std::vector<T> toHost(const T* data, size_t n) {
    std::vector<T> out(n);
    if (n) GG_CUDA_CHECK(cudaMemcpy(out.data(), data, n * sizeof(T), cudaMemcpyDefault));
    return out;
}
template <typename T>
std::vector<T> toHost(const rmm::device_uvector<T>& v) {
    gpu::stream().sync();
    return toHost(v.data(), v.size());
}
template <typename T>
rmm::device_uvector<T> toDevice(const std::vector<T>& h) {
    rmm::device_uvector<T> v(h.size(), gpu::stream(), gpu::memoryResource());
    if (!h.empty()) GG_CUDA_CHECK(cudaMemcpy(v.data(), h.data(), h.size() * sizeof(T), cudaMemcpyDefault));
    return v;
}

struct HostGraph {
    int64_t n = 0;
    std::vector<int64_t> src, dst;
    std::vector<double> w; // per edge (input order)
};

struct DeviceGraph {
    graph::Csr csr;
    rmm::device_uvector<double> weights{0, gpu::stream(), gpu::memoryResource()}; // per CSR position
    std::vector<int64_t> offsets, indices, edgeIds;
};

DeviceGraph build(const HostGraph& g) {
    DeviceGraph d;
    auto s = toDevice(g.src), t = toDevice(g.dst);
    graph::EdgeListView e{s.data(), t.data(), nullptr, static_cast<int64_t>(g.src.size())};
    d.csr = graph::buildCsr(e, g.n, g.n);
    auto view = d.csr.view();
    d.offsets = toHost(view.offsets, g.n + 1);
    d.indices = toHost(view.indices, view.numEdges);
    d.edgeIds = toHost(view.edgeIds, view.numEdges);
    if (!g.w.empty()) {
        std::vector<double> byPos(view.numEdges);
        for (int64_t p = 0; p < view.numEdges; ++p) byPos[p] = g.w[d.edgeIds[p]];
        d.weights = toDevice(byPos);
    }
    return d;
}

// Vertex 0 -> 1..10 (uniform tests); vertex 11 -> 12..17 with weights 1..6.
HostGraph starGraph() {
    HostGraph g;
    g.n = 18;
    for (int64_t j = 1; j <= 10; ++j) {
        g.src.push_back(0);
        g.dst.push_back(j);
        g.w.push_back(1.0);
    }
    for (int64_t j = 0; j < 6; ++j) {
        g.src.push_back(11);
        g.dst.push_back(12 + j);
        g.w.push_back(1.0 + j);
    }
    return g;
}

// Counts of each neighbour over `trials` minibatches of the single seed `v`, ours.
std::map<int64_t, int64_t> ourCounts(const DeviceGraph& d, int64_t v, int trials, int32_t k, bool replace,
    bool weighted, uint64_t rngSeed, std::vector<std::vector<int64_t>>* perBatch = nullptr) {
    std::vector<int64_t> seeds(trials, v);
    std::vector<int32_t> batches(trials);
    for (int i = 0; i < trials; ++i) batches[i] = i;
    auto ds = toDevice(seeds);
    auto db = toDevice(batches);
    ml::SampleOptions o;
    o.fanouts = {k};
    o.replace = replace;
    o.rngSeed = rngSeed;
    o.weights = weighted ? d.weights.data() : nullptr;
    auto r = ml::sampleNeighbors(d.csr.view(), ds.data(), db.data(), trials, o);
    auto minor = toHost(r.minor);
    auto batch = toHost(r.batch);
    std::map<int64_t, int64_t> counts;
    if (perBatch) perBatch->assign(trials, {});
    for (size_t e = 0; e < minor.size(); ++e) {
        counts[minor[e]]++;
        if (perBatch) (*perBatch)[batch[e]].push_back(minor[e]);
    }
    return counts;
}

#ifdef CREEKDB_HAVE_CUGRAPH
// The same with cuGraph's sampler (labels = minibatches).
std::map<int64_t, int64_t> cugraphCounts(const DeviceGraph& d, int64_t v, int trials, int32_t k, bool replace,
    bool weighted, uint64_t rngSeed, std::vector<std::vector<int64_t>>* perBatch = nullptr) {
    auto handle = graph::makeRaftHandle();
    auto view = graph::toCugraphView(d.csr.view(), false, false);
    raft::random::RngState rng(rngSeed);
    std::vector<int64_t> seeds(trials, v);
    std::vector<int32_t> labels(trials);
    for (int i = 0; i < trials; ++i) labels[i] = i;
    auto ds = toDevice(seeds);
    auto dl = toDevice(labels);
    std::vector<int32_t> fanout{k};
    cugraph::sampling_flags_t flags;
    flags.with_replacement = replace;
    flags.dedupe_sources = true;
    flags.prior_sources_behavior = cugraph::prior_sources_behavior_t::EXCLUDE;
    raft::device_span<int64_t const> start(ds.data(), ds.size());
    std::optional<raft::device_span<int32_t const>> lab(raft::device_span<int32_t const>(dl.data(), dl.size()));
    raft::host_span<int32_t const> fo(fanout.data(), fanout.size());
    std::vector<int64_t> dst;
    std::vector<size_t> offsets;
    if (weighted) {
        auto bias = graph::toCugraphEdgeValues<double>(d.csr.view(), d.weights.data());
        auto out = cugraph::homogeneous_biased_neighbor_sample<int64_t, int64_t, double, int32_t, double, false, false>(
            handle, rng, view, std::nullopt, std::nullopt, std::nullopt, bias, start, lab, std::nullopt, fo, flags);
        dst = toHost(std::get<1>(out));
        if (std::get<6>(out)) offsets = toHost(*std::get<6>(out));
    } else {
        auto out = cugraph::homogeneous_uniform_neighbor_sample<int64_t, int64_t, double, int32_t, false, false>(
            handle, rng, view, std::nullopt, std::nullopt, std::nullopt, start, lab, std::nullopt, fo, flags);
        dst = toHost(std::get<1>(out));
        if (std::get<6>(out)) offsets = toHost(*std::get<6>(out));
    }
    std::map<int64_t, int64_t> counts;
    for (auto x : dst) counts[x]++;
    if (perBatch && offsets.size() == static_cast<size_t>(trials) + 1) {
        perBatch->assign(trials, {});
        for (int b = 0; b < trials; ++b) {
            for (size_t e = offsets[b]; e < offsets[b + 1]; ++e) (*perBatch)[b].push_back(dst[e]);
        }
    }
    return counts;
}
#endif

// Pearson chi-square of observed counts against expected counts.
double chiSquare(const std::vector<double>& observed, const std::vector<double>& expected) {
    double x = 0;
    for (size_t i = 0; i < observed.size(); ++i) {
        x += (observed[i] - expected[i]) * (observed[i] - expected[i]) / expected[i];
    }
    return x;
}

// Chi-square test of homogeneity of two count vectors (2 x n contingency table).
[[maybe_unused]] double homogeneity(const std::vector<double>& a, const std::vector<double>& b) {
    double ta = 0, tb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ta += a[i];
        tb += b[i];
    }
    double x = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double col = a[i] + b[i];
        const double ea = col * ta / (ta + tb), eb = col * tb / (ta + tb);
        x += (a[i] - ea) * (a[i] - ea) / ea + (b[i] - eb) * (b[i] - eb) / eb;
    }
    return x;
}

std::vector<double> asVector(const std::map<int64_t, int64_t>& counts, int64_t first, int64_t last) {
    std::vector<double> out;
    for (int64_t j = first; j <= last; ++j) {
        auto it = counts.find(j);
        out.push_back(it == counts.end() ? 0.0 : static_cast<double>(it->second));
    }
    return out;
}

// Upper 0.1% points of chi-square with 5 and 9 degrees of freedom.
constexpr double kChi5 = 20.52, kChi9 = 27.88;

class SamplingTest : public ::testing::Test {
protected:
    void SetUp() override { gpu::initialize(0, uint64_t{1} << 30); }
};

TEST_F(SamplingTest, UniformWithoutReplacementMatchesExactAndCugraph) {
    auto d = build(starGraph());
    const int T = 20000;
    std::vector<std::vector<int64_t>> ours, theirs;
    auto a = asVector(ourCounts(d, 0, T, 3, false, false, 7, &ours), 1, 10);
    for (const auto& s : ours) {
        ASSERT_EQ(s.size(), 3u);
        ASSERT_EQ(std::set<int64_t>(s.begin(), s.end()).size(), 3u); // distinct
    }
    std::vector<double> expected(10, T * 3.0 / 10);
    EXPECT_LT(chiSquare(a, expected), kChi9);
#ifdef CREEKDB_HAVE_CUGRAPH
    auto b = asVector(cugraphCounts(d, 0, T, 3, false, false, 7, &theirs), 1, 10);
    for (const auto& s : theirs) ASSERT_EQ(std::set<int64_t>(s.begin(), s.end()).size(), 3u);
    EXPECT_LT(chiSquare(b, expected), kChi9);
    EXPECT_LT(homogeneity(a, b), kChi9);
#endif
    // Pairs are uniform too: every 3-subset has probability 1/120.
    std::map<std::vector<int64_t>, int> subsets;
    for (auto s : ours) {
        std::sort(s.begin(), s.end());
        subsets[s]++;
    }
    EXPECT_EQ(subsets.size(), 120u);
}

TEST_F(SamplingTest, UniformWithReplacementMatchesCugraph) {
    auto d = build(starGraph());
    const int T = 10000;
    auto a = asVector(ourCounts(d, 0, T, 4, true, false, 11), 1, 10);
    std::vector<double> expected(10, T * 4.0 / 10);
    EXPECT_LT(chiSquare(a, expected), kChi9);
#ifdef CREEKDB_HAVE_CUGRAPH
    auto b = asVector(cugraphCounts(d, 0, T, 4, true, false, 11), 1, 10);
    EXPECT_LT(chiSquare(b, expected), kChi9);
    EXPECT_LT(homogeneity(a, b), kChi9);
#endif
}

TEST_F(SamplingTest, WeightedWithReplacementMatchesExactAndCugraph) {
    auto d = build(starGraph());
    const int T = 10000, k = 4;
    auto a = asVector(ourCounts(d, 11, T, k, true, true, 5), 12, 17);
    std::vector<double> expected;
    for (int j = 0; j < 6; ++j) expected.push_back(T * k * (1.0 + j) / 21.0);
    EXPECT_LT(chiSquare(a, expected), kChi5);
#ifdef CREEKDB_HAVE_CUGRAPH
    auto b = asVector(cugraphCounts(d, 11, T, k, true, true, 5), 12, 17);
    EXPECT_LT(chiSquare(b, expected), kChi5);
    EXPECT_LT(homogeneity(a, b), kChi5);
#endif
}

TEST_F(SamplingTest, WeightedWithoutReplacementMatchesExactAndCugraph) {
    auto d = build(starGraph());
    const int T = 20000, k = 2;
    std::vector<std::vector<int64_t>> ours;
    auto a = asVector(ourCounts(d, 11, T, k, false, true, 9, &ours), 12, 17);
    for (const auto& s : ours) ASSERT_EQ(std::set<int64_t>(s.begin(), s.end()).size(), 2u);
    // Successive sampling proportional to weight: P(j) = w_j / W + sum_{i != j} w_i / W * w_j / (W - w_i).
    const double W = 21;
    std::vector<double> expected;
    for (int j = 0; j < 6; ++j) {
        const double wj = 1.0 + j;
        double p = wj / W;
        for (int i = 0; i < 6; ++i) {
            if (i != j) p += (1.0 + i) / W * wj / (W - (1.0 + i));
        }
        expected.push_back(T * p);
    }
    // Inclusions within one draw are dependent, so compare with a loose relative bound as well.
    for (int j = 0; j < 6; ++j) EXPECT_NEAR(a[j] / expected[j], 1.0, 0.05) << "neighbour " << j;
#ifdef CREEKDB_HAVE_CUGRAPH
    auto b = asVector(cugraphCounts(d, 11, T, k, false, true, 9), 12, 17);
    for (int j = 0; j < 6; ++j) EXPECT_NEAR(b[j] / expected[j], 1.0, 0.05) << "cuGraph, neighbour " << j;
    EXPECT_LT(homogeneity(a, b), kChi5);
#endif
}

TEST_F(SamplingTest, ZeroWeightIsNeverSampled) {
    HostGraph g;
    g.n = 4;
    g.src = {0, 0, 0};
    g.dst = {1, 2, 3};
    g.w = {0.0, 1.0, 3.0};
    auto d = build(g);
    for (bool replace : {false, true}) {
        auto c = ourCounts(d, 0, 2000, 2, replace, true, 3);
        EXPECT_EQ(c.count(1), 0u) << replace;
    }
}

// Host reference of the semantics in sampling.h for everything but the random choice: levels,
// renumbering, fanout sizes, and the CSR over local numbers.
TEST_F(SamplingTest, MultiHopStructure) {
    std::mt19937_64 rng(42);
    HostGraph g;
    g.n = 300;
    for (int e = 0; e < 3000; ++e) {
        g.src.push_back(static_cast<int64_t>(rng() % g.n));
        g.dst.push_back(static_cast<int64_t>(rng() % g.n));
    }
    auto d = build(g);
    std::vector<int64_t> seeds;
    std::vector<int32_t> batches;
    for (int b = 0; b < 8; ++b) {
        for (int i = 0; i < 5; ++i) {
            seeds.push_back(static_cast<int64_t>(rng() % g.n));
            batches.push_back(b);
        }
    }
    seeds.push_back(seeds[0]); // a duplicate seed in batch 7
    batches.push_back(7);
    batches[1] = 9; // batch 8 stays empty
    auto ds = toDevice(seeds);
    auto db = toDevice(batches);
    ml::SampleOptions o;
    o.fanouts = {4, 3, -1};
    o.rngSeed = 1;
    auto r = ml::sampleNeighbors(d.csr.view(), ds.data(), db.data(), static_cast<int64_t>(seeds.size()), o);
    ASSERT_EQ(r.numBatches, 10);
    auto nodes = toHost(r.nodes);
    auto nodeOffsets = toHost(r.nodeOffsets);
    auto levelOffsets = toHost(r.levelOffsets);
    auto majorOffsets = toHost(r.majorOffsets);
    auto majorLocal = toHost(r.majorLocal), minorLocal = toHost(r.minorLocal);
    auto major = toHost(r.major), minor = toHost(r.minor), position = toHost(r.position);
    auto hop = toHost(r.hop);
    auto batch = toHost(r.batch);
    ASSERT_EQ(nodeOffsets.size(), 11u);
    ASSERT_EQ(levelOffsets.size(), 10u * 4 + 1);
    ASSERT_EQ(majorOffsets.size(), nodes.size() + 1);
    ASSERT_EQ(majorOffsets.back(), static_cast<int64_t>(position.size()));
    const int L = 4;
    for (int b = 0; b < 10; ++b) {
        const int64_t base = nodeOffsets[b];
        ASSERT_EQ(levelOffsets[b * L], base);
        ASSERT_EQ(levelOffsets[b * L + L], nodeOffsets[b + 1]);
        // Level 0: the batch's seeds in order, first occurrences.
        std::vector<int64_t> want;
        for (size_t i = 0; i < seeds.size(); ++i) {
            if (batches[i] == b && std::find(want.begin(), want.end(), seeds[i]) == want.end()) want.push_back(seeds[i]);
        }
        std::vector<int64_t> got(nodes.begin() + levelOffsets[b * L], nodes.begin() + levelOffsets[b * L + 1]);
        EXPECT_EQ(got, want) << "batch " << b;
        std::set<int64_t> seen(want.begin(), want.end());
        for (int l = 0; l < L - 1; ++l) {
            // Expanding level l: each vertex's sample size, and the next level = new minors sorted.
            std::set<int64_t> next;
            for (int64_t k = levelOffsets[b * L + l]; k < levelOffsets[b * L + l + 1]; ++k) {
                const int64_t v = nodes[k];
                const int64_t deg = d.offsets[v + 1] - d.offsets[v];
                const int64_t fan = o.fanouts[l] < 0 ? deg : std::min<int64_t>(o.fanouts[l], deg);
                ASSERT_EQ(majorOffsets[k + 1] - majorOffsets[k], fan) << "batch " << b << " level " << l;
                std::set<int64_t> positions;
                for (int64_t e = majorOffsets[k]; e < majorOffsets[k + 1]; ++e) {
                    ASSERT_EQ(batch[e], b);
                    ASSERT_EQ(hop[e], l);
                    ASSERT_EQ(major[e], v);
                    ASSERT_EQ(majorLocal[e], k - base);
                    ASSERT_GE(position[e], d.offsets[v]);
                    ASSERT_LT(position[e], d.offsets[v + 1]);
                    ASSERT_EQ(minor[e], d.indices[position[e]]);
                    ASSERT_EQ(nodes[base + minorLocal[e]], minor[e]);
                    positions.insert(position[e]);
                    if (!seen.count(minor[e])) next.insert(minor[e]);
                }
                ASSERT_EQ(static_cast<int64_t>(positions.size()), fan); // without replacement
            }
            std::vector<int64_t> lv(nodes.begin() + levelOffsets[b * L + l + 1], nodes.begin() + levelOffsets[b * L + l + 2]);
            EXPECT_EQ(lv, std::vector<int64_t>(next.begin(), next.end())) << "batch " << b << " level " << l + 1;
            seen.insert(next.begin(), next.end());
        }
        // The last level is not expanded.
        for (int64_t k = levelOffsets[b * L + L - 1]; k < levelOffsets[b * L + L]; ++k) {
            EXPECT_EQ(majorOffsets[k + 1], majorOffsets[k]);
        }
    }
}

TEST_F(SamplingTest, SameSeedSameSampleWhateverTheOtherBatches) {
    auto d = build(starGraph());
    std::vector<std::vector<int64_t>> alone, together;
    ourCounts(d, 0, 1, 3, false, false, 99, &alone);
    ourCounts(d, 0, 50, 3, false, false, 99, &together);
    EXPECT_EQ(alone[0], together[0]);
}

TEST_F(SamplingTest, RejectsBadInput) {
    auto d = build(starGraph());
    std::vector<int64_t> seeds{100};
    auto ds = toDevice(seeds);
    ml::SampleOptions o;
    o.fanouts = {2};
    EXPECT_THROW(ml::sampleNeighbors(d.csr.view(), ds.data(), nullptr, 1, o), RuntimeException);
}

// Review 3, B-L1: the sampler kept one entry per minibatch number up to the largest (x hops + 1), whatever the
// number of seeds: one seed with number 2,000,000 took 128 MB, and 2^31 - 1 overflowed the count.
TEST_F(SamplingTest, MinibatchNumbersAreBoundedByTheSeeds) {
    HostGraph g;
    g.n = 4;
    g.src = {0, 0, 0};
    g.dst = {1, 2, 3};
    auto d = build(g);
    ml::SampleOptions o;
    o.fanouts = {2, 2};
    const auto sample = [&](std::vector<int64_t> seeds, std::vector<int32_t> batches) {
        auto ds = toDevice(seeds);
        auto db = toDevice(batches);
        return ml::sampleNeighbors(d.csr.view(), ds.data(), db.data(), static_cast<int64_t>(seeds.size()), o);
    };
    gpu::stream().sync();
    const uint64_t before = gpu::memoryUsed();
    gpu::resetMemoryPeak();
    for (int32_t number : {1, 2000000, std::numeric_limits<int32_t>::max()}) {
        EXPECT_THROW(sample({0}, {number}), RuntimeException) << number;
    }
    EXPECT_THROW(sample({0, 1, 2}, {0, 3, 1}), RuntimeException);
    EXPECT_LT(gpu::memoryPeak() - before, uint64_t{1} << 20);
    // Numbers below the number of seeds, with gaps: empty minibatches as before.
    auto r = sample({0, 1, 0}, {2, 2, 2});
    EXPECT_EQ(r.numBatches, 3);
    const auto offsets = toHost(r.nodeOffsets);
    ASSERT_EQ(offsets.size(), 4u);
    EXPECT_EQ(std::vector<int64_t>(offsets.begin(), offsets.begin() + 3), (std::vector<int64_t>{0, 0, 0}));
    EXPECT_GE(offsets[3], 3); // the two seeds and what vertex 0 reached
    EXPECT_EQ(sample({0}, {0}).numBatches, 1);
}

} // namespace
