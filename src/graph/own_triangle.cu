// Triangle count per vertex (graph/own_basic.h).

#include "graph/own_basic.h"

#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"

namespace creekdb::graph::own {

using namespace detail;

namespace {

using ull = unsigned long long;

// u precedes v in the orientation: lower degree first, ties by vertex number.
__device__ __forceinline__ bool before(const CsrView& g, int64_t u, int64_t v) {
    int64_t du = g.degree(u), dv = g.degree(v);
    return du < dv || (du == dv && u < v);
}

} // namespace

void triangleCount(const CsrView& g, int64_t* counts) {
    int64_t n = g.numSources;
    if (n == 0) return;
    thrust::fill(policy(), counts, counts + n, int64_t{0});
    int64_t m = g.numEdges;
    if (m == 0) return;
    // Oriented graph: keep u -> v when u precedes v. Out-degrees are O(sqrt(m)); lists stay sorted.
    // The flags and their prefix go out of scope before the intersection (lower peak memory).
    auto offsets = deviceVector<int64_t>(n + 1);
    auto indices = deviceVector<int64_t>(0);
    auto sources = deviceVector<int64_t>(0);
    int64_t k = 0;
    {
        auto keep = deviceVector<uint8_t>(m);
        uint8_t* kp = keep.data();
        const int64_t* idx = g.indices;
        forEachSegmentItem(g.offsets, n, 0, m, [=] __device__(int64_t i, int64_t u, int64_t) {
            kp[i] = before(g, u, idx[i]) ? 1 : 0;
        });
        auto position = deviceVector<int64_t>(m + 1);
        k = exclusiveScanWithTotal(keep.data(), position.data(), m);
        indices = deviceVector<int64_t>(k);
        sources = deviceVector<int64_t>(k);
        const int64_t* pos = position.data();
        // New offset of v = number of kept positions before offsets[v].
        thrust::gather(policy(), g.offsets, g.offsets + n + 1, position.begin(), offsets.begin());
        int64_t* oi = indices.data();
        int64_t* os = sources.data();
        forEachSegmentItem(g.offsets, n, 0, m, [=] __device__(int64_t i, int64_t u, int64_t) {
            if (kp[i]) {
                oi[pos[i]] = idx[i];
                os[pos[i]] = u;
            }
        });
    }
    const int64_t* oi = indices.data();
    const int64_t* os = sources.data();
    // Each oriented edge u -> v: every w in out(u) ∩ out(v) closes the triangle {u, v, w} once.
    const int64_t* off = offsets.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(k), [=] __device__(int64_t e) {
            int64_t u = os[e], v = oi[e];
            int64_t a = off[u], aEnd = off[u + 1], b = off[v], bEnd = off[v + 1];
            ull found = 0;
            // Merge the two sorted lists (both short).
            while (a < aEnd && b < bEnd) {
                int64_t x = oi[a], y = oi[b];
                if (x < y) {
                    a++;
                } else if (y < x) {
                    b++;
                } else {
                    atomicAdd(reinterpret_cast<ull*>(counts + x), 1ull);
                    found++;
                    a++;
                    b++;
                }
            }
            if (found > 0) {
                atomicAdd(reinterpret_cast<ull*>(counts + u), found);
                atomicAdd(reinterpret_cast<ull*>(counts + v), found);
            }
        });
}

} // namespace creekdb::graph::own
