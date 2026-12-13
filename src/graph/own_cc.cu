// Weakly and strongly connected components (graph/own_basic.h).

#include "graph/own_basic.h"

#include <limits>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"
#include "processor/exec_context.h"

namespace creekdb::graph::own {

using namespace detail;

namespace {

using ull = unsigned long long;

// Root of x. parent[v] <= v always (a root is hooked under a smaller root), so the walk ends at the
// first vertex whose parent is itself; on the way every visited vertex is pointed at its grandparent.
__device__ __forceinline__ int64_t representative(int64_t x, int64_t* parent) {
    volatile int64_t* p = parent;
    int64_t curr = p[x];
    if (curr != x) {
        int64_t next, prev = x;
        while (curr > (next = p[curr])) {
            p[prev] = next;
            prev = curr;
            curr = next;
        }
    }
    return curr;
}

__device__ __forceinline__ void unite(int64_t u, int64_t v, int64_t* parent) {
    int64_t a = representative(u, parent);
    int64_t b = representative(v, parent);
    while (a != b) {
        if (a < b) {
            int64_t t = a;
            a = b;
            b = t;
        }
        // Hook the larger root a under b; if a is no longer a root, continue from its parent.
        int64_t old = static_cast<int64_t>(atomicCAS(reinterpret_cast<ull*>(parent + a),
            static_cast<ull>(a), static_cast<ull>(b)));
        if (old == a) {
            return;
        }
        a = representative(old, parent);
        b = representative(b, parent);
    }
}


// ---- SCC
//
// Signature rounds (the scheme of ECL-SCC, Alabandi and Burtscher). Each vertex has a priority; over the
// remaining edges, in[v] = the smallest priority of a vertex that reaches v and out[v] = the smallest of
// a vertex v reaches (both including v). Two vertices of one SCC have the same ancestors and
// descendants, so the same (in, out); hence
//   - in[v] == out[v] = priority of x means x reaches v and v reaches x: v is in x's SCC; such vertices
//     are settled with label x (mapped to the SCC's smallest vertex at the end);
//   - an edge whose ends differ in (in, out) joins two SCCs and is dropped.
// The next round runs on the edges left between unsettled vertices; each round settles at least the
// vertex of smallest priority. The first kRawRounds rounds use the vertex numbers as priorities (a raw
// round still propagating after kRawSweeps sweeps starts over hashed), which
// settles data numbered along its chains at once (a chain of 2-cycles numbered along the chain: two
// rounds). After that the priority is a fixed invertible hash of the vertex number, so a numbering cannot
// make each round settle one vertex (a hairpin-numbered path did that with raw numbers: n rounds):
// typically O(log n) rounds; the worst case is still one SCC per round, for inputs built against the
// hash. The minima propagate along edges and by pointer jumping (in[x] for the x that in[v] names is
// also an ancestor's priority), typically about log(path length) sweeps per round, worst case the
// path length. Each round works only on the vertices and edges still active (compacted), with 32-bit
// vertex numbers when they fit.

constexpr int64_t kRawRounds = 2;
// A round with vertex numbers as priorities that has not converged after this many sweeps starts over
// hashed (a numbering against the edges, e.g. a hairpin path, propagates one hop per sweep).
constexpr int64_t kRawSweeps = 64;

// Test hook: use 64-bit vertex numbers on any graph.
bool forceWideIds = false;

template <typename V>
constexpr V inverseOf(V odd) { // modular inverse of an odd number mod 2^bits (Newton)
    V x = odd;
    for (int i = 0; i < 6; i++) x *= V(2) - odd * x;
    return x;
}

// An invertible mix of the vertex number (a permutation of the V range).
template <typename V>
struct Priority {
    static constexpr int kHalf = sizeof(V) * 4;
    static constexpr V kC1 = static_cast<V>(0x9E3779B97F4A7C15ull | 1);
    static constexpr V kC2 = static_cast<V>(0xBF58476D1CE4E5B9ull | 1);
    static constexpr V kI1 = inverseOf<V>(kC1);
    static constexpr V kI2 = inverseOf<V>(kC2);
    bool hashed;
    __device__ V of(V v) const {
        if (!hashed) return v;
        v *= kC1;
        v ^= v >> kHalf;
        v *= kC2;
        v ^= v >> kHalf;
        return v;
    }
    __device__ V vertex(V p) const {
        if (!hashed) return p;
        p ^= p >> kHalf;
        p *= kI2;
        p ^= p >> kHalf;
        p *= kI1;
        return p;
    }
};
static_assert(static_cast<uint32_t>(Priority<uint32_t>::kC1 * Priority<uint32_t>::kI1) == 1u);
static_assert(Priority<unsigned long long>::kC2 * Priority<unsigned long long>::kI2 == 1ull);

template <typename V>
struct EdgeEnds {
    const int64_t* offsets;
    const int64_t* indices;
    int64_t n;
    __device__ thrust::tuple<V, V> operator()(int64_t i) const {
        return thrust::make_tuple(static_cast<V>(upperBound(offsets, 0, n + 1, i) - 1), static_cast<V>(indices[i]));
    }
};

template <typename V>
__device__ __forceinline__ bool lowerTo(V* at, V value) {
    return atomicMin(at, value) > value;
}

template <typename V>
void signatureScc(const CsrView& f, int64_t* labels, SccStats* stats) {
    const int64_t n = f.numSources;
    thrust::fill(policy(), labels, labels + n, int64_t{-1});
    // Edge list without self-loops.
    auto src = deviceVector<V>(f.numEdges), dst = deviceVector<V>(f.numEdges);
    int64_t m = 0;
    {
        auto ends = thrust::make_transform_iterator(thrust::make_counting_iterator<int64_t>(0),
            EdgeEnds<V>{f.offsets, f.indices, n});
        auto out = thrust::make_zip_iterator(src.begin(), dst.begin());
        auto end = thrust::copy_if(policy(), ends, ends + f.numEdges, out,
            [] __device__(const thrust::tuple<V, V>& e) { return thrust::get<0>(e) != thrust::get<1>(e); });
        m = end - out;
    }
    auto src2 = deviceVector<V>(m), dst2 = deviceVector<V>(m);
    auto active = deviceVector<V>(n), active2 = deviceVector<V>(n);
    thrust::sequence(policy(), active.begin(), active.end(), V{0});
    int64_t na = n;
    auto in = deviceVector<V>(n), out = deviceVector<V>(n);
    auto changed = deviceVector<int>(1);
    V* ip = in.data();
    V* op = out.data();
    int* ch = changed.data();
    int64_t round = 0;
    bool raw = true; // vertex numbers as priorities (until kRawRounds rounds or one round sweeps too long)
    while (na > 0) {
        processor::checkStatement();
        if (stats) stats->rounds++;
        if (++round > kRawRounds) raw = false;
        const V* act = active.data();
        const V* s = src.data();
        const V* d = dst.data();
        Priority<V> pr{!raw};
        for (;;) {
            pr = Priority<V>{!raw};
            thrust::for_each(policy(), act, act + na, [=] __device__(V v) {
                ip[v] = pr.of(v);
                op[v] = pr.of(v);
            });
            int64_t sweeps = 0;
            bool more = true;
            do {
                processor::checkStatement();
                if (stats) stats->iterations++;
                GG_CUDA_CHECK(cudaMemsetAsync(ch, 0, sizeof(int), stream().get()));
                if (m > 0) {
                    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                        thrust::make_counting_iterator<int64_t>(m), [=] __device__(int64_t e) {
                            volatile V* vi = ip;
                            volatile V* vo = op;
                            V u = s[e], w = d[e];
                            V a = vi[u];
                            if (a < vi[w] && lowerTo(ip + w, a)) *ch = 1;
                            V b = vo[w];
                            if (b < vo[u] && lowerTo(op + u, b)) *ch = 1;
                        });
                }
                thrust::for_each(policy(), act, act + na, [=] __device__(V v) {
                    volatile V* vi = ip;
                    volatile V* vo = op;
                    V a = vi[v], aa = vi[pr.vertex(a)];
                    if (aa < a && lowerTo(ip + v, aa)) *ch = 1;
                    V b = vo[v], bb = vo[pr.vertex(b)];
                    if (bb < b && lowerTo(op + v, bb)) *ch = 1;
                });
                more = readValue(ch) != 0;
            } while (more && (!raw || ++sweeps < kRawSweeps));
            if (!more) break;
            // Vertex numbers ordered against the edges (pointer jumping cannot skip ahead): hashed from here on.
            raw = false;
        }
        // Settle, then keep the unsettled vertices and the edges inside one signature.
        thrust::for_each(policy(), act, act + na, [=] __device__(V v) {
            if (ip[v] == op[v]) labels[v] = static_cast<int64_t>(pr.vertex(ip[v]));
        });
        const int64_t* lab = labels;
        na = thrust::copy_if(policy(), act, act + na, active2.begin(),
                 [=] __device__(V v) { return lab[v] < 0; }) - active2.begin();
        std::swap(active, active2);
        if (m > 0) {
            auto edges = thrust::make_zip_iterator(src.begin(), dst.begin());
            auto kept = thrust::make_zip_iterator(src2.begin(), dst2.begin());
            m = thrust::copy_if(policy(), edges, edges + m, kept, [=] __device__(const thrust::tuple<V, V>& e) {
                V u = thrust::get<0>(e), w = thrust::get<1>(e);
                return lab[u] < 0 && lab[w] < 0 && ip[u] == ip[w] && op[u] == op[w];
            }) - kept;
            std::swap(src, src2);
            std::swap(dst, dst2);
        }
    }
    // labels[v] = some vertex of v's SCC (the one of smallest priority): make it the smallest vertex.
    auto smallest = deviceVector<int64_t>(n);
    thrust::fill(policy(), smallest.begin(), smallest.end(), std::numeric_limits<int64_t>::max());
    int64_t* sm = smallest.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(n),
        [=] __device__(int64_t v) { atomicMin(reinterpret_cast<long long*>(sm + labels[v]), static_cast<long long>(v)); });
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(n),
        [=] __device__(int64_t v) { labels[v] = sm[labels[v]]; });
}

} // namespace

void weaklyConnectedComponents(const CsrView& csr, int64_t* labels) {
    int64_t n = csr.numSources;
    if (n == 0) return;
    thrust::sequence(policy(), labels, labels + n, int64_t{0});
    const int64_t* idx = csr.indices;
    forEachSegmentItem(csr.offsets, n, 0, csr.numEdges, [=] __device__(int64_t i, int64_t u, int64_t) {
        int64_t v = idx[i];
        if (u != v) unite(u, v, labels);
    });
    // Point every vertex at its root (the smallest vertex of the component).
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t v) {
            int64_t r = v;
            while (labels[r] != r) r = labels[r];
            labels[v] = r;
        });
}

void forceWideVertexIdsForTesting(bool on) {
    forceWideIds = on;
}

void stronglyConnectedComponents(const CsrView& f, const CsrView&, int64_t* labels, SccStats* stats) {
    int64_t n = f.numSources;
    if (n == 0) return;
    if (n <= int64_t{0xFFFFFFFF} && !forceWideIds) {
        signatureScc<uint32_t>(f, labels, stats);
    } else {
        signatureScc<ull>(f, labels, stats);
    }
}

} // namespace creekdb::graph::own
