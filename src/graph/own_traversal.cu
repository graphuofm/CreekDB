// BFS and SSSP (graph/own_basic.h).

#include "graph/own_basic.h"

#include <cfloat>
#include <limits>

#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"
#include "processor/exec_context.h"

namespace creekdb::graph::own {

using namespace detail;

namespace {

using ull = unsigned long long;
constexpr int64_t kUnreached = std::numeric_limits<int64_t>::max();

// The edges of the frontier's vertices: f(position, from) for every edge position of every vertex
// in frontier[0, size), load-balanced. `prefix` holds size + 1 values.
template <typename F>
void forFrontierEdges(const CsrView& csr, const int64_t* frontier, int64_t size, int64_t* prefix, F f) {
    if (size == 0) return;
    auto degrees = deviceVector<int64_t>(size);
    const int64_t* off = csr.offsets;
    thrust::transform(policy(), frontier, frontier + size, degrees.begin(),
        [=] __device__(int64_t v) -> int64_t { return off[v + 1] - off[v]; });
    int64_t total = exclusiveScanWithTotal(degrees.data(), prefix, size);
    forEachSegmentItem(prefix, size, 0, total, [=] __device__(int64_t, int64_t s, int64_t r) {
        int64_t v = frontier[s];
        f(off[v] + r, v);
    });
}

// Level-synchronous BFS from source over the edges for which keep(position, from) holds.
template <typename Keep>
void levelBfs(const CsrView& csr, int64_t source, int64_t depthLimit, int64_t* distances,
    int64_t* predecessors, Keep keep) {
    int64_t n = csr.numSources;
    thrust::fill(policy(), distances, distances + n, kUnreached);
    thrust::fill(policy(), predecessors, predecessors + n, int64_t{-1});
    writeValue(distances + source, int64_t{0});
    auto frontier = deviceVector<int64_t>(n);
    auto next = deviceVector<int64_t>(n);
    auto prefix = deviceVector<int64_t>(n + 1);
    auto count = deviceVector<ull>(1);
    writeValue(frontier.data(), source);
    int64_t size = 1;
    const int64_t* idx = csr.indices;
    for (int64_t level = 0; size > 0 && level < depthLimit; level++) {
        processor::checkStatement();
        GG_CUDA_CHECK(cudaMemsetAsync(count.data(), 0, sizeof(ull), stream().get()));
        int64_t* nx = next.data();
        ull* cnt = count.data();
        int64_t d = level + 1;
        forFrontierEdges(csr, frontier.data(), size, prefix.data(), [=] __device__(int64_t pos, int64_t u) {
            int64_t w = idx[pos];
            if (distances[w] != kUnreached || !keep(pos, u)) return;
            if (atomicCAS(reinterpret_cast<ull*>(distances + w), static_cast<ull>(kUnreached),
                    static_cast<ull>(d)) == static_cast<ull>(kUnreached)) {
                predecessors[w] = u;
                nx[atomicAdd(cnt, 1ull)] = w;
            }
        });
        size = static_cast<int64_t>(readValue(count.data()));
        std::swap(frontier, next);
    }
}

// Non-negative doubles (and DBL_MAX) order like their bit patterns.
__device__ __forceinline__ ull bitsOf(double x) {
    return static_cast<ull>(__double_as_longlong(x));
}

} // namespace

void bfs(const CsrView& csr, int64_t source, int64_t depthLimit, int64_t* distances,
    int64_t* predecessors) {
    if (csr.numSources == 0) return;
    // cuGraph 26.10 always expands the first level: a limit below 1 acts as 1.
    levelBfs(csr, source, depthLimit < 1 ? 1 : depthLimit, distances, predecessors,
        [] __device__(int64_t, int64_t) { return true; });
}

void sssp(const CsrView& csr, const double* weights, int64_t source, double* distances,
    int64_t* predecessors) {
    int64_t n = csr.numSources;
    if (n == 0) return;
    thrust::fill(policy(), distances, distances + n, DBL_MAX);
    writeValue(distances + source, 0.0);
    auto frontier = deviceVector<int64_t>(n);
    auto next = deviceVector<int64_t>(n);
    auto prefix = deviceVector<int64_t>(n + 1);
    auto queued = deviceVector<unsigned>(n);
    auto count = deviceVector<ull>(1);
    thrust::fill(policy(), queued.begin(), queued.end(), 0u);
    writeValue(frontier.data(), source);
    int64_t size = 1;
    const int64_t* idx = csr.indices;
    // Frontier Bellman-Ford: the vertices whose distance went down in the last round relax their edges.
    while (size > 0) {
        processor::checkStatement();
        GG_CUDA_CHECK(cudaMemsetAsync(count.data(), 0, sizeof(ull), stream().get()));
        int64_t* nx = next.data();
        ull* cnt = count.data();
        unsigned* q = queued.data();
        int64_t* fr = frontier.data();
        thrust::for_each(policy(), fr, fr + size, [=] __device__(int64_t v) { q[v] = 0u; });
        forFrontierEdges(csr, fr, size, prefix.data(), [=] __device__(int64_t pos, int64_t u) {
            int64_t w = idx[pos];
            double nd = static_cast<volatile double*>(distances)[u] + weights[pos];
            if (!(nd < static_cast<volatile double*>(distances)[w])) return;
            ull old = atomicMin(reinterpret_cast<ull*>(distances + w), bitsOf(nd));
            if (bitsOf(nd) < old && atomicExch(q + w, 1u) == 0u) {
                nx[atomicAdd(cnt, 1ull)] = w;
            }
        });
        size = static_cast<int64_t>(readValue(count.data()));
        std::swap(frontier, next);
    }
    // A shortest-path tree: BFS over the tight edges (dist[u] + w == dist[v]), which reach every
    // reached vertex; first claim wins, so zero-weight cycles cannot make a predecessor loop.
    auto hops = deviceVector<int64_t>(n);
    const double* dist = distances;
    levelBfs(csr, source, kUnreached, hops.data(), predecessors,
        [=] __device__(int64_t pos, int64_t u) {
            double dw = dist[idx[pos]];
            return dw < DBL_MAX && dist[u] + weights[pos] == dw;
        });
}

} // namespace creekdb::graph::own
