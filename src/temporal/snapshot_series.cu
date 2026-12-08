// TN-01: an algorithm over a sequence of snapshots, each from the one before it. Between neighbouring
// times only the rels that became visible or invisible are looked at (sorted endpoints give them without
// a pass over the rels); the adjacency of a snapshot is its cached CSR (TK-07) when the graph is one rel
// table with VALID TIME over one node table.
//
// Exact algorithms:
// - WCC, SCC: a component none of whose inner rels went away is still connected, so it can be contracted
//   to one vertex and the algorithm runs on the quotient. Smallest vertices stay smallest, so the group ids
//   are those of a plain run.
// - k-core: the core numbers are the greatest fixed point of x(v) = min(x(v), h(x over v's rels)), reached
//   from any upper bound. Rels gone only lower core numbers; `a` new rels raise one by at most a (a self-loop
//   counts 2); and a vertex that rises is joined to a new rel's end through vertices that rise, whose old
//   numbers differ by less than a. So the old numbers bound everything except that region, which starts at
//   old + a, and only vertices that see a change are evaluated. The bound is only tight for small a: with
//   more than a few new rels the step peels the snapshot's CSR instead (measured: a = 50 on 2000 vertices
//   evaluates five times the graph per step).

#include <algorithm>
#include <numeric>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/unique.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/table/table.hpp>

#include "creekdb/exception.h"
#include "processor/exec_context.h"
#include "graph/algorithms.h"
#include "processor/chunk_util.h"
#include "processor/graph_reader.h"
#include "temporal/detail/device.cuh"
#include "temporal/snapshots.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

template<typename T>
std::unique_ptr<cudf::column> columnOf(cudf::type_id id, rmm::device_uvector<T> v) {
    const auto n = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{id}, n, v.release(), rmm::device_buffer{}, 0);
}

// The times at which each rel is visible with both ends, [start, end), sorted both ways.
struct EdgeEvents {
    rmm::device_uvector<int64_t> start, end;
    rmm::device_uvector<int64_t> startKeys, startRows, endKeys, endRows;

    EdgeEvents()
        : start(deviceVector<int64_t>(0)), end(deviceVector<int64_t>(0)), startKeys(deviceVector<int64_t>(0)), startRows(deviceVector<int64_t>(0)),
          endKeys(deviceVector<int64_t>(0)), endRows(deviceVector<int64_t>(0)) {}

    int64_t startedBy(int64_t t) const {
        return thrust::upper_bound(policy(), startKeys.begin(), startKeys.end(), t) - startKeys.begin();
    }
    int64_t endedBy(int64_t t) const {
        return thrust::upper_bound(policy(), endKeys.begin(), endKeys.end(), t) - endKeys.begin();
    }
};

EdgeEvents edgeEvents(const SnapshotSource& s) {
    EdgeEvents ev;
    const int64_t m = static_cast<int64_t>(s.start.size());
    ev.start = deviceVector<int64_t>(m);
    ev.end = deviceVector<int64_t>(m);
    auto keep = deviceVector<uint8_t>(m);
    {
        const int32_t* src = s.src.data();
        const int32_t* dst = s.dst.data();
        const int64_t* rs = s.start.data();
        const int64_t* re = s.end.data();
        const int64_t* ns = s.nodeStart.data();
        const int64_t* ne = s.nodeEnd.data();
        int64_t* os = ev.start.data();
        int64_t* oe = ev.end.data();
        uint8_t* k = keep.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) {
            const int32_t a = src[i], b = dst[i];
            int64_t from = rs[i] > ns[a] ? rs[i] : ns[a];
            from = from > ns[b] ? from : ns[b];
            int64_t to = re[i] < ne[a] ? re[i] : ne[a];
            to = to < ne[b] ? to : ne[b];
            os[i] = from;
            oe[i] = to;
            k[i] = from < to;
        });
    }
    auto rows = detail::keptPositions(keep);
    auto byStart = rows.size() ? deviceVector<int64_t>(rows.size()) : deviceVector<int64_t>(0);
    auto byEnd = deviceVector<int64_t>(rows.size());
    thrust::copy(policy(), rows.begin(), rows.end(), byStart.begin());
    thrust::copy(policy(), rows.begin(), rows.end(), byEnd.begin());
    detail::stableSortPass<int64_t>(ev.start.data(), byStart);
    detail::stableSortPass<int64_t>(ev.end.data(), byEnd);
    ev.startKeys = detail::gather(ev.start.data(), byStart);
    ev.endKeys = detail::gather(ev.end.data(), byEnd);
    ev.startRows = std::move(byStart);
    ev.endRows = std::move(byEnd);
    gpu::stream().sync();
    return ev;
}

struct Delta {
    rmm::device_uvector<int32_t> addSrc, addDst, remSrc, remDst;
    Delta() : addSrc(deviceVector<int32_t>(0)), addDst(deviceVector<int32_t>(0)), remSrc(deviceVector<int32_t>(0)), remDst(deviceVector<int32_t>(0)) {}
};

// Rels visible at `cur` and not at `prev` (prev < cur), and the other way round.
Delta deltaBetween(const EdgeEvents& ev, const SnapshotSource& s, int64_t prev, int64_t cur) {
    Delta d;
    auto pick = [&](const rmm::device_uvector<int64_t>& rows, int64_t from, int64_t to, bool added, rmm::device_uvector<int32_t>& outSrc,
                    rmm::device_uvector<int32_t>& outDst) {
        const int64_t n = to - from;
        auto keep = deviceVector<uint8_t>(n);
        const int64_t* rp = rows.data() + from;
        const int64_t* other = added ? ev.end.data() : ev.start.data();
        uint8_t* k = keep.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            k[i] = added ? other[rp[i]] > cur : other[rp[i]] <= prev;
        });
        auto kept = detail::keptPositions(keep);
        const int64_t m = static_cast<int64_t>(kept.size());
        outSrc = deviceVector<int32_t>(m);
        outDst = deviceVector<int32_t>(m);
        const int64_t* kp = kept.data();
        const int32_t* src = s.src.data();
        const int32_t* dst = s.dst.data();
        int32_t* os = outSrc.data();
        int32_t* od = outDst.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) {
            os[i] = src[rp[kp[i]]];
            od[i] = dst[rp[kp[i]]];
        });
        gpu::stream().sync();
    };
    pick(ev.startRows, ev.startedBy(prev), ev.startedBy(cur), true, d.addSrc, d.addDst);
    pick(ev.endRows, ev.endedBy(prev), ev.endedBy(cur), false, d.remSrc, d.remDst);
    return d;
}

// The rels and vertices of one snapshot in dense numbers. Rels of a cached CSR may touch vertices not
// visible at that time: they are not part of the snapshot (TD-05).
struct Adjacency {
    std::shared_ptr<const graph::Topology> topology;
    rmm::device_uvector<uint8_t> visible;
    bool someHidden = false;
    Adjacency() : visible(deviceVector<uint8_t>(0)) {}
    graph::AlgoGraph algoGraph() const {
        graph::AlgoGraph g;
        g.forward = topology->forward.view();
        g.backward = topology->backward.view();
        if (someHidden) {
            g.vertexMask = graph::MaskView{visible.data(), nullptr, static_cast<int64_t>(visible.size())};
        }
        return g;
    }
};

// The rel pair whose TK-07 CSR is this graph's adjacency, if there is one.
std::optional<catalog::table_id_t> cachedPair(const SnapshotSource& s, const processor::GraphReader* reader) {
    const auto& p = s.projection;
    if (!reader || s.windowed || p.parts.size() != 1 || p.nodes.size() != 1 || p.parts[0].srcNode != p.parts[0].dstNode ||
        (s.timeType.id() != TypeID::INT64 && s.timeType.id() != TypeID::TIMESTAMP)) {
        return std::nullopt;
    }
    const auto* owner = reader->catalog().findRelTableOfConnection(p.parts[0].connection);
    if (!owner || !owner->temporal.hasValidTime() || owner->temporal.validFrom != p.parts[0].time ||
        owner->findProperty(owner->temporal.validFrom)->type != s.timeType) {
        return std::nullopt;
    }
    return p.parts[0].connection;
}

Adjacency adjacencyAt(const SnapshotSource& s, const EdgeEvents& ev, int64_t t, const processor::GraphReader* reader) {
    Adjacency a;
    const int64_t V = s.numVertices;
    a.visible = deviceVector<uint8_t>(V);
    {
        const int64_t* ns = s.nodeStart.data();
        const int64_t* ne = s.nodeEnd.data();
        uint8_t* vis = a.visible.data();
        thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) { vis[v] = ns[v] <= t && t < ne[v]; });
    }
    const int64_t shown = thrust::transform_reduce(policy(), a.visible.begin(), a.visible.end(), [] __device__(uint8_t x) -> int64_t { return x; }, int64_t{0},
        thrust::plus<int64_t>());
    a.someHidden = shown < V;
    if (const auto pair = cachedPair(s, reader)) {
        a.topology = reader->snapshotTopology(*pair, Value::fixed(s.timeType, t));
        gpu::stream().sync();
        if (a.topology) {
            return a;
        }
    }
    // Built from the rels visible at t.
    const int64_t m = static_cast<int64_t>(ev.start.size());
    auto keep = deviceVector<uint8_t>(m);
    {
        const int64_t* es = ev.start.data();
        const int64_t* ee = ev.end.data();
        uint8_t* k = keep.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) { k[i] = es[i] <= t && t < ee[i]; });
    }
    auto kept = detail::keptPositions(keep);
    const int64_t n = static_cast<int64_t>(kept.size());
    auto src = deviceVector<int64_t>(n), dst = deviceVector<int64_t>(n);
    {
        const int64_t* kp = kept.data();
        const int32_t* sp = s.src.data();
        const int32_t* dp = s.dst.data();
        int64_t* so = src.data();
        int64_t* dout = dst.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            so[i] = sp[kp[i]];
            dout[i] = dp[kp[i]];
        });
    }
    gpu::stream().sync();
    graph::EdgeListView list;
    list.src = src.data();
    list.dst = dst.data();
    list.numEdges = n;
    a.topology = std::make_shared<graph::Topology>(graph::buildTopology(list, V, V));
    return a;
}

// Dense vertex -> value from a (node, value) table of a run; `none` for the others.
rmm::device_uvector<int64_t> denseValues(const cudf::table_view& run, int64_t V, int64_t none) {
    auto out = deviceVector<int64_t>(V);
    thrust::fill(policy(), out.begin(), out.end(), none);
    const int64_t* node = run.column(0).data<int64_t>();
    const int64_t* value = run.column(1).data<int64_t>();
    int64_t* o = out.data();
    thrust::for_each_n(policy(), counting(), run.num_rows(), [=] __device__(int64_t i) { o[node[i]] = value[i]; });
    gpu::stream().sync();
    return out;
}

// (q, node, value) of the visible vertices in order.
template<typename T>
std::unique_ptr<cudf::table> denseRows(int32_t q, const rmm::device_uvector<uint8_t>& visible, const rmm::device_uvector<T>& values, cudf::type_id valueType) {
    auto kept = detail::keptPositions(visible);
    auto gathered = detail::gather(values.data(), kept);
    const auto n = static_cast<cudf::size_type>(kept.size());
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(q, true, gpu::stream()), n, gpu::stream()));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(kept)));
    cols.push_back(columnOf(valueType, std::move(gathered)));
    return std::make_unique<cudf::table>(std::move(cols));
}

// The quotient of one step: pairs of vertices (their reps), rep differing.
struct QuotientEdges {
    rmm::device_uvector<int64_t> src, dst;
    QuotientEdges() : src(deviceVector<int64_t>(0)), dst(deviceVector<int64_t>(0)) {}
};

// Forward rels of the vertices `selected` picks, between reps that differ. keep(v, u) on top.
template<typename Select, typename Keep>
QuotientEdges forwardRepEdges(const graph::CsrView& f, const int64_t* rep, const uint8_t* vis, int64_t V, Select selected, Keep keep) {
    auto counts = deviceVector<int64_t>(V);
    int64_t* cp = counts.data();
    thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) {
        int64_t c = 0;
        if (vis[v] && selected(v)) {
            for (int64_t p = f.offsets[v]; p < f.offsets[v + 1]; ++p) {
                const int64_t u = f.indices[p];
                c += vis[u] && rep[u] != rep[v] && keep(v, u);
            }
        }
        cp[v] = c;
    });
    auto off = deviceVector<int64_t>(V + 1);
    const int64_t total = detail::exclusiveScan(counts.data(), off.data(), V);
    QuotientEdges q;
    q.src = deviceVector<int64_t>(total);
    q.dst = deviceVector<int64_t>(total);
    const int64_t* op = off.data();
    int64_t* so = q.src.data();
    int64_t* dout = q.dst.data();
    thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) {
        if (vis[v] && selected(v)) {
            int64_t at = op[v];
            for (int64_t p = f.offsets[v]; p < f.offsets[v + 1]; ++p) {
                const int64_t u = f.indices[p];
                if (vis[u] && rep[u] != rep[v] && keep(v, u)) {
                    so[at] = rep[v];
                    dout[at] = rep[u];
                    ++at;
                }
            }
        }
    });
    gpu::stream().sync();
    return q;
}

// One step of WCC (strong = false) or SCC: `label` holds the groups at the previous time (-1: not there) and
// comes out with those of this snapshot. Returns the vertices of the quotient the algorithm ran on.
int64_t componentStep(bool strong, const Adjacency& adj, const Delta& delta, rmm::device_uvector<int64_t>& label) {
    const int64_t V = static_cast<int64_t>(label.size());
    const uint8_t* vis = adj.visible.data();
    auto dirty = deviceVector<uint8_t>(V);
    thrust::fill(policy(), dirty.begin(), dirty.end(), uint8_t{0});
    uint8_t* dp = dirty.data();
    int64_t* lp = label.data();
    {
        // A group is broken up only when a rel inside it went away.
        const int32_t* rs = delta.remSrc.data();
        const int32_t* rd = delta.remDst.data();
        thrust::for_each_n(policy(), counting(), static_cast<int64_t>(delta.remSrc.size()), [=] __device__(int64_t i) {
            const int64_t a = lp[rs[i]], b = lp[rd[i]];
            if (a >= 0 && a == b) {
                dp[a] = 1;
            }
        });
    }
    auto rep = deviceVector<int64_t>(V);
    int64_t* rp = rep.data();
    {
        const uint8_t* dc = dirty.data();
        thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) {
            rp[v] = !vis[v] ? int64_t{-1} : (lp[v] >= 0 && !dc[lp[v]]) ? lp[v] : v;
        });
    }
    const bool added = !delta.addSrc.is_empty();
    const auto forward = adj.topology->forward.view();
    const uint8_t* dc = dirty.data();
    const int64_t* lc = label.data();
    QuotientEdges q;
    if (strong && added) {
        // A new rel can close a cycle through any part of the graph: every rel between reps.
        q = forwardRepEdges(forward, rp, vis, V, [] __device__(int64_t) { return true; }, [] __device__(int64_t, int64_t) { return true; });
    } else if (strong) {
        // Only rels gone: a new group lies inside an old one.
        q = forwardRepEdges(forward, rp, vis, V, [=] __device__(int64_t v) { return lc[v] >= 0 && dc[lc[v]] != 0; },
            [=] __device__(int64_t v, int64_t u) { return lc[u] == lc[v]; });
    } else {
        q = forwardRepEdges(forward, rp, vis, V, [=] __device__(int64_t v) { return lc[v] >= 0 && dc[lc[v]] != 0; },
            [] __device__(int64_t, int64_t) { return true; });
        // WCC: new rels join whatever they touch.
        const int64_t A = static_cast<int64_t>(delta.addSrc.size());
        if (A) {
            auto src = deviceVector<int64_t>(q.src.size() + A), dst = deviceVector<int64_t>(q.src.size() + A);
            thrust::copy(policy(), q.src.begin(), q.src.end(), src.begin());
            thrust::copy(policy(), q.dst.begin(), q.dst.end(), dst.begin());
            const int32_t* as = delta.addSrc.data();
            const int32_t* ad = delta.addDst.data();
            int64_t* so = src.data() + q.src.size();
            int64_t* dout = dst.data() + q.src.size();
            thrust::for_each_n(policy(), counting(), A, [=] __device__(int64_t i) {
                so[i] = rp[as[i]];
                dout[i] = rp[ad[i]];
            });
            q.src = std::move(src);
            q.dst = std::move(dst);
        }
    }
    const int64_t e = static_cast<int64_t>(q.src.size());
    auto newRep = deviceVector<int64_t>(V);
    thrust::sequence(policy(), newRep.begin(), newRep.end(), int64_t{0});
    int64_t quotient = 0;
    if (e > 0) {
        // Quotient vertices in the order of their reps: its smallest vertex is the smallest original one.
        auto ids = deviceVector<int64_t>(2 * e);
        thrust::copy(policy(), q.src.begin(), q.src.end(), ids.begin());
        thrust::copy(policy(), q.dst.begin(), q.dst.end(), ids.begin() + e);
        thrust::sort(policy(), ids.begin(), ids.end());
        const auto end = thrust::unique(policy(), ids.begin(), ids.end());
        quotient = end - ids.begin();
        auto a = deviceVector<int64_t>(e), b = deviceVector<int64_t>(e);
        thrust::lower_bound(policy(), ids.begin(), ids.begin() + quotient, q.src.begin(), q.src.end(), a.begin());
        thrust::lower_bound(policy(), ids.begin(), ids.begin() + quotient, q.dst.begin(), q.dst.end(), b.begin());
        gpu::stream().sync();
        graph::EdgeListView list;
        list.src = a.data();
        list.dst = b.data();
        list.numEdges = e;
        auto topology = graph::buildTopology(list, quotient, quotient);
        graph::AlgoGraph g;
        g.forward = topology.forward.view();
        g.backward = topology.backward.view();
        auto run = strong ? graph::stronglyConnectedComponents(g) : graph::weaklyConnectedComponents(g);
        const int64_t* group = run->view().column(1).data<int64_t>();
        const int64_t* node = run->view().column(0).data<int64_t>();
        const int64_t* ip = ids.data();
        int64_t* nr = newRep.data();
        thrust::for_each_n(policy(), counting(), quotient, [=] __device__(int64_t i) { nr[ip[node[i]]] = ip[group[i]]; });
        gpu::stream().sync();
    }
    {
        const int64_t* nr = newRep.data();
        thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) { lp[v] = rp[v] < 0 ? int64_t{-1} : nr[rp[v]]; });
    }
    gpu::stream().sync();
    return quotient;
}

// Rels of v at both ends, in the snapshot.
template<typename F>
__device__ void forEachRel(const graph::CsrView& f, const graph::CsrView& b, const uint8_t* vis, int64_t v, F visit) {
    for (int64_t p = f.offsets[v]; p < f.offsets[v + 1]; ++p) {
        if (vis[f.indices[p]]) {
            visit(f.indices[p]);
        }
    }
    for (int64_t p = b.offsets[v]; p < b.offsets[v + 1]; ++p) {
        if (vis[b.indices[p]]) {
            visit(b.indices[p]);
        }
    }
}

// One step of k-core: `core` holds the numbers at the previous time (0: not there) and comes out with those
// of this snapshot. Returns the vertices evaluated.
int64_t coreStep(const Adjacency& adj, const Delta& delta, rmm::device_uvector<int64_t>& core) {
    const int64_t V = static_cast<int64_t>(core.size());
    const auto f = adj.topology->forward.view();
    const auto b = adj.topology->backward.view();
    const uint8_t* vis = adj.visible.data();
    auto bitsOf = [&] {
        auto x = deviceVector<uint32_t>((V + 31) / 32);
        thrust::fill(policy(), x.begin(), x.end(), 0u);
        return x;
    };
    auto dirty = bitsOf();
    uint32_t* dirtyBits = dirty.data();
    // Degrees in this snapshot.
    auto degree = deviceVector<int64_t>(V);
    int64_t* deg = degree.data();
    thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) {
        int64_t d = 0;
        if (vis[v]) {
            forEachRel(f, b, vis, v, [&](int64_t) { ++d; });
        }
        deg[v] = d;
    });
    const int64_t A = static_cast<int64_t>(delta.addSrc.size());
    const int32_t* as = delta.addSrc.data();
    const int32_t* ad = delta.addDst.data();
    const int32_t* rs = delta.remSrc.data();
    const int32_t* rd = delta.remDst.data();
    const int64_t a = thrust::transform_reduce(policy(), counting(), counting(A), [=] __device__(int64_t i) -> int64_t { return as[i] == ad[i] ? 2 : 1; }, int64_t{0},
        thrust::plus<int64_t>());
    auto x = deviceVector<int64_t>(V);
    thrust::copy(policy(), core.begin(), core.end(), x.begin());
    int64_t* xp = x.data();
    const int64_t* old = core.data();
    int64_t touched = 0;
    if (A > 0) {
        // Who can rise: from the ends of the new rels, through vertices with room to rise and numbers within a.
        auto region = bitsOf();
        uint32_t* inRegion = region.data();
        auto frontierBits = bitsOf();
        uint32_t* fb = frontierBits.data();
        thrust::for_each_n(policy(), counting(), 2 * A, [=] __device__(int64_t i) {
            const int64_t v = i < A ? as[i] : ad[i - A];
            if (vis[v] && deg[v] > old[v]) {
                const uint32_t bit = 1u << (v & 31);
                if (!(atomicOr(&inRegion[v >> 5], bit) & bit)) {
                    atomicOr(&fb[v >> 5], bit);
                }
            }
        });
        auto frontier = detail::takeDirtyBits(frontierBits);
        while (!frontier.is_empty()) {
            const int64_t n = static_cast<int64_t>(frontier.size());
            const int64_t* fr = frontier.data();
            thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
                const int64_t v = fr[i];
                forEachRel(f, b, vis, v, [&](int64_t u) {
                    const int64_t gap = old[u] > old[v] ? old[u] - old[v] : old[v] - old[u];
                    if (deg[u] > old[u] && gap < a) {
                        const uint32_t bit = 1u << (u & 31);
                        if (!(atomicOr(&inRegion[u >> 5], bit) & bit)) {
                            atomicOr(&fb[u >> 5], bit);
                        }
                    }
                });
            });
            frontier = detail::takeDirtyBits(frontierBits);
        }
        auto members = detail::takeDirtyBits(region);
        const int64_t n = static_cast<int64_t>(members.size());
        const int64_t* mp = members.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            const int64_t v = mp[i];
            const int64_t top = old[v] + a;
            xp[v] = top < deg[v] ? top : deg[v];
            atomicOr(&dirtyBits[v >> 5], 1u << (v & 31));
        });
    }
    // Ends of rels gone have lost support.
    thrust::for_each_n(policy(), counting(), 2 * static_cast<int64_t>(delta.remSrc.size()), [=, nr = static_cast<int64_t>(delta.remSrc.size())] __device__(int64_t i) {
        const int64_t v = i < nr ? rs[i] : rd[i - nr];
        if (vis[v]) {
            atomicOr(&dirtyBits[v >> 5], 1u << (v & 31));
        }
    });
    gpu::stream().sync();
    auto active = detail::takeDirtyBits(dirty);
    while (!active.is_empty()) {
        const int64_t n = static_cast<int64_t>(active.size());
        touched += n;
        const int64_t* ap = active.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            const int64_t v = ap[i];
            const int64_t mine = xp[v];
            auto support = [&](int64_t k) {
                int64_t c = 0;
                forEachRel(f, b, vis, v, [&](int64_t u) { c += xp[u] >= k; });
                return c;
            };
            if (mine == 0 || support(mine) >= mine) {
                return;
            }
            int64_t lo = 0, hi = mine - 1; // the largest k with support(k) >= k
            while (lo < hi) {
                const int64_t m = lo + (hi - lo + 1) / 2;
                if (support(m) >= m) {
                    lo = m;
                } else {
                    hi = m - 1;
                }
            }
            xp[v] = lo;
            forEachRel(f, b, vis, v, [&](int64_t u) {
                const int64_t theirs = xp[u];
                if (theirs > lo && theirs <= mine) {
                    atomicOr(&dirtyBits[u >> 5], 1u << (u & 31));
                }
            });
        });
        active = detail::takeDirtyBits(dirty);
    }
    {
        // Vertices not visible now have no number.
        thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) {
            if (!vis[v]) {
                xp[v] = 0;
            }
        });
    }
    core = std::move(x);
    gpu::stream().sync();
    return touched;
}

// PageRank from `rank` (dense; new vertices at 1 / n) on this snapshot, in the formula of graph::pageRank.
// Returns the updates it took.
int64_t warmPageRank(const Adjacency& adj, const SnapshotAlgorithmOptions& o, rmm::device_uvector<double>& rank, const rmm::device_uvector<uint8_t>& known) {
    const int64_t V = static_cast<int64_t>(rank.size());
    const auto f = adj.topology->forward.view();
    const auto b = adj.topology->backward.view();
    const uint8_t* vis = adj.visible.data();
    const int64_t n = thrust::transform_reduce(policy(), adj.visible.begin(), adj.visible.end(), [] __device__(uint8_t x) -> int64_t { return x; }, int64_t{0},
        thrust::plus<int64_t>());
    const double d = o.damping;
    const double teleport = n > 0 ? (1.0 - d) / static_cast<double>(n) : 0.0;
    auto inverse = deviceVector<double>(V);
    auto next = deviceVector<double>(V);
    {
        double* inv = inverse.data();
        thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t u) {
            int64_t c = 0;
            if (vis[u]) {
                for (int64_t p = f.offsets[u]; p < f.offsets[u + 1]; ++p) {
                    c += vis[f.indices[p]];
                }
            }
            inv[u] = c > 0 ? 1.0 / static_cast<double>(c) : 0.0;
        });
        double* r = rank.data();
        const uint8_t* kn = known.data();
        const double first = n > 0 ? 1.0 / static_cast<double>(n) : 0.0;
        thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) {
            r[v] = !vis[v] ? 0.0 : kn[v] ? r[v] : first;
        });
    }
    int64_t updates = 0;
    const double* inv = inverse.data();
    for (int64_t it = 1; it < o.maxIterations && n > 0; ++it) {
        processor::checkStatement(); // G-5
        const double* r = rank.data();
        double* nx = next.data();
        thrust::for_each_n(policy(), counting(), V, [=] __device__(int64_t v) {
            double sum = 0;
            if (vis[v]) {
                for (int64_t p = b.offsets[v]; p < b.offsets[v + 1]; ++p) {
                    const int64_t u = b.indices[p];
                    if (vis[u]) {
                        sum += r[u] * inv[u];
                    }
                }
            }
            nx[v] = vis[v] ? teleport + d * sum : 0.0;
        });
        const double change = thrust::transform_reduce(policy(), counting(), counting(V),
            [=] __device__(int64_t v) -> double { return nx[v] > r[v] ? nx[v] - r[v] : r[v] - nx[v]; }, 0.0, thrust::plus<double>());
        std::swap(rank, next);
        ++updates;
        if (change < o.tolerance) {
            break;
        }
    }
    gpu::stream().sync();
    return updates;
}

// A k-core step with more new rels than this peels the snapshot instead.
constexpr int64_t SMALL_ADDITION = 8;

// (distinct sorted time, the q that ask for it)
struct TimeOrder {
    std::vector<int64_t> times;
    std::vector<std::vector<int32_t>> queries;
};

TimeOrder orderTimes(const std::vector<int64_t>& times) {
    std::vector<size_t> order(times.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return times[a] < times[b]; });
    TimeOrder out;
    for (auto i : order) {
        if (out.times.empty() || out.times.back() != times[i]) {
            out.times.push_back(times[i]);
            out.queries.emplace_back();
        }
        out.queries.back().push_back(static_cast<int32_t>(i));
    }
    return out;
}

// Rows of one distinct time under each of its q.
void addRows(std::vector<std::unique_ptr<cudf::table>>& parts, const std::vector<int32_t>& queries, const cudf::table_view& rows) {
    for (auto q : queries) {
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(q, true, gpu::stream()), rows.num_rows(), gpu::stream()));
        cols.push_back(std::make_unique<cudf::column>(rows.column(1), gpu::stream()));
        cols.push_back(std::make_unique<cudf::column>(rows.column(2), gpu::stream()));
        parts[static_cast<size_t>(q)] = std::make_unique<cudf::table>(std::move(cols));
    }
}

std::unique_ptr<cudf::table> concatParts(std::vector<std::unique_ptr<cudf::table>>& parts, cudf::type_id valueType) {
    std::vector<cudf::table_view> views;
    for (const auto& p : parts) {
        views.push_back(p->view());
    }
    if (views.empty()) {
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(cudf::make_empty_column(cudf::type_id::INT32));
        cols.push_back(cudf::make_empty_column(cudf::type_id::INT64));
        cols.push_back(cudf::make_empty_column(valueType));
        return std::make_unique<cudf::table>(std::move(cols));
    }
    return cudf::concatenate(views, gpu::stream());
}

// From the (node, value) table of a run to (q, node, value).
std::unique_ptr<cudf::table> withQ(std::unique_ptr<cudf::table> run) {
    auto cols = run->release();
    const auto n = cols[0]->size();
    std::vector<std::unique_ptr<cudf::column>> out;
    out.push_back(cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(0, true, gpu::stream()), n, gpu::stream()));
    out.push_back(std::move(cols[0]));
    out.push_back(std::move(cols[1]));
    return std::make_unique<cudf::table>(std::move(out));
}

} // namespace

bool incrementalPays(const SnapshotSource& source, const std::vector<int64_t>& times, SnapshotAlgorithm algorithm) {
    const auto order = orderTimes(times);
    if (order.times.size() < 2) {
        return false;
    }
    auto ev = edgeEvents(source);
    int64_t appeared = 0, changed = 0, visible = 0;
    for (size_t k = 0; k < order.times.size(); ++k) {
        const int64_t s = ev.startedBy(order.times[k]), e = ev.endedBy(order.times[k]);
        visible += s - e;
        if (k > 0) {
            const int64_t a = s - ev.startedBy(order.times[k - 1]);
            appeared += a;
            changed += a + e - ev.endedBy(order.times[k - 1]);
        }
    }
    // One call on the union is hard to beat until it gets big (measured: 100000 rels, 8 times: 30 against 76 ms
    // for WCC); then it needs memory for all snapshots at once, a step for one.
    if (visible < (int64_t{1} << 23) || changed * 2 >= visible) {
        return false;
    }
    switch (algorithm) {
    case SnapshotAlgorithm::SCC: // a new rel makes every rel between components part of the step
        return appeared == 0;
    case SnapshotAlgorithm::KCORE:
        return appeared <= SMALL_ADDITION * static_cast<int64_t>(order.times.size() - 1);
    default:
        return true;
    }
}

std::unique_ptr<cudf::table> incrementalSnapshots(const SnapshotSource& source, const std::vector<int64_t>& times, SnapshotAlgorithm algorithm,
    const SnapshotAlgorithmOptions& options, SnapshotRunStats* stats) {
    using A = SnapshotAlgorithm;
    const auto order = orderTimes(times);
    const auto ev = edgeEvents(source);
    const int64_t V = source.numVertices;
    std::vector<std::unique_ptr<cudf::table>> parts(times.size());
    auto state = deviceVector<int64_t>(V);
    SnapshotRunStats local;
    for (size_t k = 0; k < order.times.size(); ++k) {
        processor::checkStatement(); // G-5: between snapshots
        const int64_t t = order.times[k];
        Adjacency adj = adjacencyAt(source, ev, t, options.reader);
        if (k == 0) {
            auto g = adj.algoGraph();
            auto run = algorithm == A::WCC ? graph::weaklyConnectedComponents(g) : algorithm == A::SCC ? graph::stronglyConnectedComponents(g) : graph::kCoreDecomposition(g);
            state = denseValues(run->view(), V, algorithm == A::KCORE ? 0 : -1);
            ++local.fullRuns;
        } else {
            Delta delta = deltaBetween(ev, source, order.times[k - 1], t);
            if (algorithm == A::KCORE && static_cast<int64_t>(delta.addSrc.size()) > SMALL_ADDITION) {
                auto run = graph::kCoreDecomposition(adj.algoGraph());
                state = denseValues(run->view(), V, 0);
                ++local.fullRuns;
            } else {
                const int64_t worked = algorithm == A::KCORE ? coreStep(adj, delta, state) : componentStep(algorithm == A::SCC, adj, delta, state);
                ++local.incrementalRuns;
                local.touchedVertices += worked;
            }
        }
        auto rows = denseRows<int64_t>(0, adj.visible, state, cudf::type_id::INT64);
        addRows(parts, order.queries[k], rows->view());
    }
    if (stats) {
        *stats = local;
    }
    return concatParts(parts, cudf::type_id::INT64);
}

std::unique_ptr<cudf::table> perSnapshotRuns(const SnapshotSource& source, const std::vector<int64_t>& times, SnapshotAlgorithm algorithm,
    const SnapshotAlgorithmOptions& options, SnapshotRunStats* stats) {
    using A = SnapshotAlgorithm;
    const cudf::type_id valueType = algorithm == A::PAGERANK ? cudf::type_id::FLOAT64 : cudf::type_id::INT64;
    const auto order = orderTimes(times);
    const auto ev = edgeEvents(source);
    const int64_t V = source.numVertices;
    std::vector<std::unique_ptr<cudf::table>> parts(times.size());
    SnapshotRunStats local;
    // Warm start: the ranks or communities of the previous time.
    auto rank = deviceVector<double>(V);
    auto community = deviceVector<int64_t>(V);
    auto known = deviceVector<uint8_t>(V);
    thrust::fill(policy(), known.begin(), known.end(), uint8_t{0});
    std::unique_ptr<cudf::table> previous; // last answer, reused when nothing changed
    for (size_t k = 0; k < order.times.size(); ++k) {
        processor::checkStatement(); // G-5: between snapshots
        const int64_t t = order.times[k];
        const bool same = previous && ev.startedBy(t) == ev.startedBy(order.times[k - 1]) && ev.endedBy(t) == ev.endedBy(order.times[k - 1]) &&
                          nodesUnchanged(source, order.times[k - 1], t);
        if (!same) {
            Adjacency adj = adjacencyAt(source, ev, t, options.reader);
            auto g = adj.algoGraph();
            std::unique_ptr<cudf::table> run;
            if (algorithm == A::PAGERANK && options.warmStart && k > 0) {
                local.iterations += warmPageRank(adj, options, rank, known);
                ++local.warmRuns;
                previous = denseRows<double>(0, adj.visible, rank, cudf::type_id::FLOAT64);
            } else if (algorithm == A::PAGERANK) {
                graph::PageRankOptions o;
                o.dampingFactor = options.damping;
                o.maxIterations = options.maxIterations;
                o.tolerance = options.tolerance;
                o.iterations = &local.iterations;
                run = graph::pageRank(g, o);
                ++local.fullRuns;
                previous = withQ(std::move(run));
                if (options.warmStart) {
                    const int64_t* node = previous->view().column(1).data<int64_t>();
                    const double* value = previous->view().column(2).data<double>();
                    double* r = rank.data();
                    thrust::for_each_n(policy(), counting(), previous->num_rows(), [=] __device__(int64_t i) { r[node[i]] = value[i]; });
                }
            } else {
                graph::LouvainOptions o;
                auto initial = deviceVector<int64_t>(0);
                if (options.warmStart && k > 0) {
                    // In the numbering of the snapshot's vertices: the smallest of each old community labels
                    // the others; a vertex without one starts alone.
                    auto positions = detail::keptPositions(adj.visible);
                    const int64_t n = static_cast<int64_t>(positions.size());
                    initial = deviceVector<int64_t>(n);
                    auto first = deviceVector<int64_t>(V);
                    thrust::fill(policy(), first.begin(), first.end(), INT64_MAX);
                    int64_t* fp = first.data();
                    const int64_t* pp = positions.data();
                    const int64_t* cp = community.data();
                    int64_t* ip = initial.data();
                    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
                        const int64_t c = cp[pp[i]];
                        if (c >= 0) {
                            atomicMin(reinterpret_cast<long long*>(&fp[c]), static_cast<long long>(i));
                        }
                    });
                    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
                        const int64_t c = cp[pp[i]];
                        ip[i] = c >= 0 ? fp[c] : i;
                    });
                    gpu::stream().sync();
                    o.initial = initial.data();
                    ++local.warmRuns;
                } else {
                    ++local.fullRuns;
                }
                run = graph::louvain(g, o);
                previous = withQ(std::move(run));
                if (options.warmStart) {
                    thrust::fill(policy(), community.begin(), community.end(), int64_t{-1});
                    const int64_t* node = previous->view().column(1).data<int64_t>();
                    const int64_t* value = previous->view().column(2).data<int64_t>();
                    int64_t* c = community.data();
                    thrust::for_each_n(policy(), counting(), previous->num_rows(), [=] __device__(int64_t i) { c[node[i]] = value[i]; });
                }
            }
            if (options.warmStart) {
                thrust::copy(policy(), adj.visible.begin(), adj.visible.end(), known.begin());
            }
            gpu::stream().sync();
        }
        addRows(parts, order.queries[k], previous->view());
    }
    if (stats) {
        *stats = local;
    }
    return concatParts(parts, valueType);
}

} // namespace creekdb::temporal
