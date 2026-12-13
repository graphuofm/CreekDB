// node2vec random walks (own_centrality.h). One thread per walk. A step from v with previous vertex t
// draws an edge by weight (uniformly without weights; by binary search in the per-vertex prefix sums
// of the weights with them) and keeps it with probability bias / maxBias, bias = 1/p if it returns to
// t, 1 if t has an edge to its end, 1/q otherwise (rejection sampling, as KnightKing). After
// kMaxRejections refusals the step is drawn exactly from the biased weights in one pass over v's
// edges, so a tiny p or q cannot stall a walk; either way the step has the node2vec distribution.
// Random numbers are a hash of (seed, walk, step, draw): the same seed gives the same walks.

#include "graph/own_centrality.h"

#include <cassert>

#include <thrust/iterator/counting_iterator.h>
#include <thrust/logical.h>
#include <thrust/scan.h>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"

namespace creekdb::graph::own {

using namespace detail;

namespace {

constexpr int kMaxRejections = 32;

__host__ __device__ __forceinline__ uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double uniform(uint64_t seed, int64_t walk, int64_t step, int64_t draw) {
    uint64_t h = splitmix(seed);
    h = splitmix(h ^ static_cast<uint64_t>(walk));
    h = splitmix(h ^ static_cast<uint64_t>(step));
    h = splitmix(h ^ static_cast<uint64_t>(draw));
    return static_cast<double>(h >> 11) * 0x1.0p-53; // [0, 1)
}

// Whether u has an edge to x (u's neighbours are sorted).
__device__ __forceinline__ bool hasEdge(const CsrView& g, int64_t u, int64_t x) {
    int64_t lo = g.offsets[u], hi = g.offsets[u + 1];
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (g.indices[mid] < x) lo = mid + 1; else hi = mid;
    }
    return lo < g.offsets[u + 1] && g.indices[lo] == x;
}

struct WalkArgs {
    CsrView g;
    const double* weights; // per position, or null
    const double* prefix;  // inclusive prefix sums of the weights within each vertex, or null
    const int64_t* starts;
    int64_t numStarts;
    int64_t length;
    double inverseP, inverseQ, maxBias;
    uint64_t seed;
    int64_t* walks;
};

// A position of v's edges drawn by weight; -1 if v has no edge of positive weight.
__device__ int64_t drawEdge(const WalkArgs& a, int64_t v, double u) {
    const int64_t begin = a.g.offsets[v], end = a.g.offsets[v + 1];
    if (begin == end) return -1;
    if (a.prefix == nullptr) {
        const int64_t i = begin + static_cast<int64_t>(u * static_cast<double>(end - begin));
        return i < end ? i : end - 1;
    }
    const double total = a.prefix[end - 1];
    if (!(total > 0)) return -1;
    const double target = u * total;
    int64_t lo = begin, hi = end - 1;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (a.prefix[mid] > target) hi = mid; else lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ double biasOf(const WalkArgs& a, int64_t previous, int64_t x) {
    if (x == previous) return a.inverseP;
    return hasEdge(a.g, previous, x) ? 1.0 : a.inverseQ;
}

__global__ void walkKernel(WalkArgs a) {
    GG_GRID_STRIDE(walk, a.numStarts) {
        int64_t* out = a.walks + walk * (a.length + 1);
        int64_t current = a.starts[walk];
        int64_t previous = -1;
        out[0] = current;
        int64_t step = 1;
        for (; step <= a.length; step++) {
            int64_t pos = -1;
            if (previous < 0) {
                pos = drawEdge(a, current, uniform(a.seed, walk, step, 0));
            } else {
                for (int attempt = 0; attempt < kMaxRejections; attempt++) {
                    const int64_t candidate = drawEdge(a, current, uniform(a.seed, walk, step, 2 * attempt));
                    if (candidate < 0) break;
                    const double bias = biasOf(a, previous, a.g.indices[candidate]);
                    if (uniform(a.seed, walk, step, 2 * attempt + 1) * a.maxBias < bias) {
                        pos = candidate;
                        break;
                    }
                    if (attempt == kMaxRejections - 1) {
                        // Exact draw from the biased weights.
                        const int64_t begin = a.g.offsets[current], end = a.g.offsets[current + 1];
                        double total = 0;
                        for (int64_t i = begin; i < end; i++) {
                            total += (a.weights ? a.weights[i] : 1.0) * biasOf(a, previous, a.g.indices[i]);
                        }
                        const double target = uniform(a.seed, walk, step, 2 * kMaxRejections) * total;
                        double running = 0;
                        for (int64_t i = begin; i < end; i++) {
                            const double w = (a.weights ? a.weights[i] : 1.0) * biasOf(a, previous, a.g.indices[i]);
                            running += w;
                            if (w > 0) pos = i;
                            if (running > target && w > 0) break;
                        }
                    }
                }
            }
            if (pos < 0) break;
            const int64_t next = a.g.indices[pos];
            out[step] = next;
            previous = current;
            current = next;
        }
        for (; step <= a.length; step++) out[step] = -1;
    }
}

} // namespace

void node2vecWalks(const CsrView& g, const double* weights, const int64_t* starts, int64_t numStarts,
    int64_t walkLength, double p, double q, uint64_t seed, int64_t* walks) {
    if (g.numSources != g.numTargets) throw RuntimeException("node2vec: needs one vertex set");
    if (!(p > 0) || !(q > 0)) throw RuntimeException("node2vec: p and q must be > 0");
    assert(!anyListUnsorted(g) && "node2vec: neighbour lists must be sorted (hasEdge searches them)");
    if (weights != nullptr && g.numEdges > 0) {
        const bool bad = thrust::any_of(policy(), weights, weights + g.numEdges,
            [] __device__(double w) -> bool { return !(w >= 0) || isinf(w); });
        if (bad) throw RuntimeException("node2vec: weights must be finite and non-negative");
    }
    if (numStarts == 0) return;
    rmm::device_uvector<double> prefix = deviceVector<double>(0);
    if (weights != nullptr && g.numEdges > 0) {
        prefix = deviceVector<double>(g.numEdges);
        auto rows = csrSources(g);
        thrust::inclusive_scan_by_key(policy(), rows.begin(), rows.end(), weights, prefix.begin());
        // Each vertex's total out-weight (the last prefix sum of its list) must be finite to draw by it.
        const double* pre = prefix.data();
        const bool overflow = thrust::any_of(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(g.numSources), [=] __device__(int64_t v) -> bool {
                return g.offsets[v + 1] > g.offsets[v] && isinf(pre[g.offsets[v + 1] - 1]);
            });
        if (overflow) throw RuntimeException("node2vec: a vertex's out-edge weights sum to more than a double holds");
    }
    WalkArgs a;
    a.g = g;
    a.weights = weights;
    a.prefix = weights != nullptr ? prefix.data() : nullptr;
    a.starts = starts;
    a.numStarts = numStarts;
    a.length = walkLength;
    a.inverseP = 1.0 / p;
    a.inverseQ = 1.0 / q;
    a.maxBias = a.inverseP > 1.0 ? a.inverseP : 1.0;
    if (a.inverseQ > a.maxBias) a.maxBias = a.inverseQ;
    a.seed = seed;
    a.walks = walks;
    walkKernel<<<gridFor(numStarts, 128), 128, 0, stream().get()>>>(a);
    checkLaunch();
    stream().sync();
}

} // namespace creekdb::graph::own
