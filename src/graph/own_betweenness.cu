// Exact betweenness centrality (own_centrality.h): Brandes' algorithm, a batch of sources at a time.
// For each batch the BFS from all its sources runs level by level over one combined frontier of
// (source, vertex) pairs, counting shortest paths (sigma, exact in doubles up to 2^53); the visit
// order is kept, and the dependencies (delta) are summed back level by level from the deepest.
// Work per level is spread over the frontier's edges (load_balance.cuh), so a hub does not stall a
// thread. Memory: 44 bytes per (source, vertex) of a batch; the batch is sized to kBatchBytes (an error if
// one source does not fit). With `deterministic` the sums are pulled per vertex in list order instead.

#include "graph/own_centrality.h"

#include <algorithm>
#include <string>
#include <vector>

#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/logical.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"
#include "processor/exec_context.h"

namespace creekdb::graph::own {

using namespace detail;

namespace {

constexpr int64_t kBatchBytes = int64_t{160} << 20;
// Per (source, vertex) of a batch: dist, sigma, delta, the visit order, and the degree / prefix arrays of a
// frontier (which can hold every pair of the batch).
constexpr int64_t kBytesPerPair = sizeof(int32_t) + 2 * sizeof(double) + 3 * sizeof(int64_t);

// "12 MiB", or bytes below 1 MiB.
std::string sizeText(int64_t bytes) {
    return bytes >= (int64_t{1} << 20) ? std::to_string(bytes >> 20) + " MiB" : std::to_string(bytes) + " bytes";
}

} // namespace

void betweenness(const CsrView& g, bool symmetric, bool normalized, bool includeEndpoints, double* values,
    bool deterministic, int64_t batchBytes) {
    if (g.numSources != g.numTargets) throw RuntimeException("betweenness_centrality: needs one vertex set");
    const int64_t n = g.numSources;
    if (n == 0) return;
    if (batchBytes <= 0) batchBytes = kBatchBytes;
    // Deterministic (gpu_deterministic, CFG-35): sums without atomics, each vertex pulls its path counts over its
    // in-edges (the transposed graph; g itself when symmetric) and its dependency over its out-edges, in list
    // order. The transposed copy (16 bytes per edge, 8 per vertex) comes out of the budget.
    Csr transposed;
    if (deterministic && !symmetric) {
        auto rows = csrSources(g);
        transposed = buildCsr(EdgeListView{g.indices, rows.data(), nullptr, g.numEdges}, n, n);
    }
    const CsrView in = deterministic && symmetric ? g : transposed.view();
    const int64_t available = batchBytes - static_cast<int64_t>(transposed.deviceBytes());
    if (kBytesPerPair * n > available) {
        throw RuntimeException("betweenness_centrality: " + std::to_string(n) + " vertices need " +
                               sizeText(kBytesPerPair * n) + " per source, more than the " +
                               sizeText(std::max<int64_t>(available, 0)) + " left of the " + sizeText(batchBytes) +
                               " the computation may use");
    }
    thrust::fill(policy(), values, values + n, 0.0);
    const int64_t batch = std::min<int64_t>(n, available / (kBytesPerPair * n));
    auto dist = deviceVector<int32_t>(batch * n);
    auto sigma = deviceVector<double>(batch * n);
    auto delta = deviceVector<double>(batch * n);
    auto order = deviceVector<int64_t>(batch * n); // visited pairs b * n + v, level by level
    auto reached = deviceVector<int64_t>(batch);
    auto count = deviceVector<unsigned long long>(1);
    auto degree = deviceVector<int64_t>(batch * n);
    auto prefix = deviceVector<int64_t>(batch * n + 1);
    for (int64_t first = 0; first < n; first += batch) {
        processor::checkStatement();
        const int64_t sources = std::min(batch, n - first);
        const int64_t pairs = sources * n;
        thrust::fill(policy(), dist.begin(), dist.begin() + pairs, -1);
        thrust::fill(policy(), sigma.begin(), sigma.begin() + pairs, 0.0);
        thrust::fill(policy(), delta.begin(), delta.begin() + pairs, 0.0);
        int32_t* ds = dist.data();
        double* sg = sigma.data();
        double* dl = delta.data();
        int64_t* od = order.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(sources), [=] __device__(int64_t b) {
                const int64_t key = b * n + first + b;
                ds[key] = 0;
                sg[key] = 1.0;
                od[b] = key;
            });
        writeValue(count.data(), static_cast<unsigned long long>(sources));
        unsigned long long* cnt = count.data();
        std::vector<int64_t> levelStart{0, sources};
        const bool pushCounts = !deterministic;
        // Forward: BFS levels, path counts.
        for (int32_t level = 0;; level++) {
            const int64_t begin = levelStart[level], end = levelStart[level + 1];
            const int64_t size = end - begin;
            if (size == 0) break;
            const int64_t* frontier = od + begin;
            thrust::transform(policy(), frontier, frontier + size, degree.begin(),
                [=] __device__(int64_t key) -> int64_t { return g.degree(key % n); });
            const int64_t edges = exclusiveScanWithTotal(degree.data(), prefix.data(), size);
            forEachSegmentItem(prefix.data(), size, 0, edges, [=] __device__(int64_t, int64_t i, int64_t rank) {
                const int64_t key = frontier[i];
                const int64_t b = key / n, v = key - b * n;
                const int64_t w = g.indices[g.offsets[v] + rank];
                const int64_t to = b * n + w;
                int32_t dw = ds[to];
                if (dw == -1) {
                    dw = atomicCAS(&ds[to], -1, level + 1);
                    if (dw == -1) {
                        od[atomicAdd(cnt, 1ull)] = to;
                        dw = level + 1;
                    }
                }
                if (pushCounts && dw == level + 1) atomicAddDouble(&sg[to], sg[key]);
            });
            const int64_t next = static_cast<int64_t>(readValue(cnt));
            if (deterministic && next > end) {
                const int32_t d = level;
                thrust::for_each(policy(), od + end, od + next, [=] __device__(int64_t key) {
                    const int64_t b = key / n, w = key - b * n;
                    double sum = 0;
                    for (int64_t p = in.offsets[w]; p < in.offsets[w + 1]; p++) {
                        const int64_t from = b * n + in.indices[p];
                        if (ds[from] == d) sum += sg[from];
                    }
                    sg[key] = sum;
                });
            }
            levelStart.push_back(next);
        }
        // More shortest paths than a double holds (2^1024: e.g. a long chain of complete bipartite layers):
        // the dependencies would be NaN.
        if (thrust::any_of(policy(), sigma.begin(), sigma.begin() + pairs, [] __device__(double x) -> bool { return isinf(x); })) {
            throw RuntimeException("betweenness_centrality: the number of shortest paths exceeds the range of a double");
        }
        // Backward: dependencies, deepest level first (a level's successors are final before it).
        for (int64_t level = static_cast<int64_t>(levelStart.size()) - 4; level >= 0; level--) {
            const int64_t begin = levelStart[level], end = levelStart[level + 1];
            const int64_t size = end - begin;
            const int64_t* frontier = od + begin;
            const int32_t next = static_cast<int32_t>(level + 1);
            if (deterministic) {
                thrust::for_each(policy(), frontier, frontier + size, [=] __device__(int64_t key) {
                    const int64_t b = key / n, v = key - b * n;
                    double sum = 0;
                    for (int64_t p = g.offsets[v]; p < g.offsets[v + 1]; p++) {
                        const int64_t to = b * n + g.indices[p];
                        if (ds[to] == next) sum += sg[key] / sg[to] * (1.0 + dl[to]);
                    }
                    dl[key] = sum;
                });
                continue;
            }
            thrust::transform(policy(), frontier, frontier + size, degree.begin(),
                [=] __device__(int64_t key) -> int64_t { return g.degree(key % n); });
            const int64_t edges = exclusiveScanWithTotal(degree.data(), prefix.data(), size);
            forEachSegmentItem(prefix.data(), size, 0, edges, [=] __device__(int64_t, int64_t i, int64_t rank) {
                const int64_t key = frontier[i];
                const int64_t b = key / n, v = key - b * n;
                const int64_t to = b * n + g.indices[g.offsets[v] + rank];
                if (ds[to] == next) atomicAddDouble(&dl[key], sg[key] / sg[to] * (1.0 + dl[to]));
            });
        }
        // Per source: the vertices it reached (for the endpoints).
        const int64_t visited = levelStart.back();
        int64_t* rc = reached.data();
        thrust::fill(policy(), reached.begin(), reached.begin() + sources, int64_t{0});
        if (includeEndpoints) {
            thrust::for_each(policy(), od, od + visited, [=] __device__(int64_t key) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&rc[key / n]), 1ull);
            });
        }
        // Sum the batch into the values, sources in order (no atomics here).
        const bool endpoints = includeEndpoints;
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t v) {
                double sum = 0;
                for (int64_t b = 0; b < sources; b++) {
                    const int64_t key = b * n + v;
                    if (v == first + b) {
                        if (endpoints) sum += static_cast<double>(rc[b] - 1);
                    } else if (ds[key] > 0) {
                        sum += dl[key] + (endpoints ? 1.0 : 0.0);
                    }
                }
                values[v] += sum;
            });
    }
    // cuGraph's scaling with every vertex a source.
    const double nv = static_cast<double>(n);
    double scale = 1.0;
    if (includeEndpoints) {
        if (normalized) {
            scale = nv * (nv - 1);
        } else if (symmetric) {
            scale = 2.0;
        }
    } else if (normalized) {
        scale = (nv - 1) * (nv - 2);
    } else if (symmetric) {
        scale = 2.0;
    }
    if (scale > 0 && scale != 1.0) {
        thrust::transform(policy(), values, values + n, values, [scale] __device__(double x) { return x / scale; });
    }
}

} // namespace creekdb::graph::own
