#include "temporal/analytics.h"

#include <algorithm>
#include <optional>
#include <map>

#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>

#include "creekdb/exception.h"
#include "temporal/counter_rng.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/warp.cuh"
#include "temporal/paths.h"
#include "temporal/queries.h"
#include "temporal/temporal_paths.h"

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

} // namespace

// ---- TN-02 ------------------------------------------------------------------------------------

std::unique_ptr<cudf::table> temporalPageRank(const TemporalGraph& g, double alpha, double beta) {
    if (alpha < 0 || alpha > 1 || beta < 0 || beta > 1) {
        throw BinderException("T_PAGERANK: alpha and beta must lie in [0, 1].");
    }
    const int64_t m = g.numEdges();
    const int32_t n = g.numVertices();
    const TcsrView c = g.out.view();
    // Edges in stream order (t, eid): sort the T-CSR positions.
    auto src = deviceVector<int32_t>(m);
    {
        int32_t* sp = src.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t v) {
            for (int64_t e = c.begin(static_cast<int32_t>(v)); e < c.end(static_cast<int32_t>(v)); ++e) {
                sp[e] = static_cast<int32_t>(v);
            }
        });
    }
    auto order = deviceVector<int64_t>(m);
    thrust::sequence(policy(), order.begin(), order.end());
    detail::stableSortPass<int64_t>(c.eid, order);
    detail::stableSortPass<int64_t>(c.ts, order);
    auto U = detail::gather(src.data(), order);
    auto V = detail::gather(c.nbr, order);
    // Incident edges per vertex in stream order; a self-loop once.
    const int32_t* up = U.data();
    const int32_t* vp = V.data();
    auto incVertex = deviceVector<int32_t>(2 * m);
    auto incEdge = deviceVector<int32_t>(2 * m);
    {
        int32_t* iv = incVertex.data();
        int32_t* ie = incEdge.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t e) {
            iv[2 * e] = up[e];
            iv[2 * e + 1] = vp[e] == up[e] ? INT32_MAX : vp[e];
            ie[2 * e] = static_cast<int32_t>(e);
            ie[2 * e + 1] = static_cast<int32_t>(e);
        });
    }
    auto perm = deviceVector<int64_t>(2 * m);
    thrust::sequence(policy(), perm.begin(), perm.end());
    detail::stableSortPass<int32_t>(incEdge.data(), perm);
    detail::stableSortPass<int32_t>(incVertex.data(), perm);
    auto sortedVertex = detail::gather(incVertex.data(), perm);
    auto sortedEdge = detail::gather(incEdge.data(), perm);
    auto next = deviceVector<int64_t>(n);   // position of the vertex's next edge
    auto stop = deviceVector<int64_t>(n);
    thrust::lower_bound(policy(), sortedVertex.begin(), sortedVertex.end(), thrust::make_counting_iterator<int32_t>(0),
        thrust::make_counting_iterator<int32_t>(n), next.begin());
    thrust::upper_bound(policy(), sortedVertex.begin(), sortedVertex.end(), thrust::make_counting_iterator<int32_t>(0),
        thrust::make_counting_iterator<int32_t>(n), stop.begin());
    auto r = deviceVector<double>(n), s = deviceVector<double>(n);
    thrust::fill(policy(), r.begin(), r.end(), 0.0);
    thrust::fill(policy(), s.begin(), s.end(), 0.0);
    int64_t* np = next.data();
    const int64_t* stp = stop.data();
    const int32_t* se = sortedEdge.data();
    double* rp = r.data();
    double* sp = s.data();
    // Active vertices: their next edge may have become ready.
    auto active = deviceVector<int32_t>(n);
    thrust::sequence(policy(), active.begin(), active.end());
    int64_t numActive = n;
    while (numActive > 0) {
        // Edges at the head of both end vertices' lists.
        auto ready = deviceVector<int32_t>(numActive);
        const int32_t* ap = active.data();
        int32_t* rd = ready.data();
        thrust::for_each_n(policy(), counting(), numActive, [=] __device__(int64_t i) {
            const int32_t x = ap[i];
            rd[i] = -1;
            if (np[x] >= stp[x]) {
                return;
            }
            const int32_t e = se[np[x]];
            const int32_t a = up[e], b = vp[e];
            if (np[a] < stp[a] && se[np[a]] == e && np[b] < stp[b] && se[np[b]] == e) {
                rd[i] = e;
            }
        });
        thrust::sort(policy(), ready.begin(), ready.end());
        auto end = thrust::unique(policy(), ready.begin(), ready.end());
        const int64_t distinct = end - ready.begin();
        const int64_t skip = thrust::lower_bound(policy(), ready.begin(), ready.begin() + distinct, 0) - ready.begin();
        const int64_t fired = distinct - skip;
        if (fired == 0) {
            break;
        }
        const int32_t* fp = rd + skip;
        // Vertex-disjoint: each vertex's next edge is one edge.
        thrust::for_each_n(policy(), counting(), fired, [=] __device__(int64_t i) {
            const int32_t e = fp[i];
            const int32_t a = up[e], b = vp[e];
            rp[a] += 1 - alpha;
            sp[a] += 1 - alpha;
            const double sa = sp[a];
            rp[b] += sa * alpha;
            if (beta < 1) {
                sp[b] += sa * (1 - beta) * alpha;
                sp[a] = (a == b ? sp[a] : sa) * beta;
            } else {
                sp[b] += sa * alpha;
                sp[a] = a == b ? sp[a] - sa : 0;
            }
            ++np[a];
            if (b != a) {
                ++np[b];
            }
        });
        auto nextActive = deviceVector<int32_t>(2 * fired);
        int32_t* na = nextActive.data();
        thrust::for_each_n(policy(), counting(), fired, [=] __device__(int64_t i) {
            na[2 * i] = up[fp[i]];
            na[2 * i + 1] = vp[fp[i]];
        });
        active = std::move(nextActive);
        numActive = 2 * fired;
    }
    const double total = thrust::reduce(policy(), r.begin(), r.end(), 0.0);
    auto node = deviceVector<int32_t>(n);
    thrust::sequence(policy(), node.begin(), node.end());
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) { rp[i] = total > 0 ? rp[i] / total : 0; });
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(node)));
    cols.push_back(columnOf(cudf::type_id::FLOAT64, std::move(r)));
    return std::make_unique<cudf::table>(std::move(cols));
}

// ---- TN-03 ------------------------------------------------------------------------------------

std::unique_ptr<cudf::table> temporalCloseness(const TemporalGraph& g, const DeviceSeeds& seeds, TemporalMeasure measure,
    PathDirection dir) {
    const PathOptions o{dir == PathDirection::OUT ? TimeRule::FWD : TimeRule::BWD, dir, true, {}};
    TableResult res = measure == TemporalMeasure::FASTEST  ? tFastest(g, seeds, o) :
                      measure == TemporalMeasure::SHORTEST ? tFewestHops(g, seeds, o) :
                                                             tReach(g, seeds, o);
    int qIdx = -1, nodeIdx = -1, arrivalIdx = -1, hopsIdx = -1, durationIdx = -1;
    for (size_t i = 0; i < res.names.size(); ++i) {
        const auto& name = res.names[i];
        const int at = static_cast<int>(i);
        if (name == "q") {
            qIdx = at;
        } else if (name == "node") {
            nodeIdx = at;
        } else if (name == "arrival") {
            arrivalIdx = at;
        } else if (name == "hops") {
            hopsIdx = at;
        } else if (name == "duration") {
            durationIdx = at;
        }
    }
    const auto v = res.table->view();
    const auto rows = v.num_rows();
    const int64_t Q = seeds.numQueries;
    const int32_t* q = v.column(qIdx).data<int32_t>();
    const int32_t* node = v.column(nodeIdx).data<int32_t>();
    const int64_t* arrival = arrivalIdx >= 0 ? v.column(arrivalIdx).data<int64_t>() : nullptr;
    const int64_t* duration = durationIdx >= 0 ? v.column(durationIdx).data<int64_t>() : nullptr;
    const int32_t* hops = hopsIdx >= 0 ? v.column(hopsIdx).data<int32_t>() : nullptr;
    const int32_t* seedV = seeds.v.data();
    const int64_t* seedTau = seeds.tau.data();
    auto value = deviceVector<double>(rows);
    auto reached = deviceVector<int64_t>(rows);
    double* vo = value.data();
    int64_t* ro = reached.data();
    const auto kind = measure;
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
        const bool other = node[i] != seedV[q[i]];
        double x = 0;
        if (other) {
            const int64_t gap = arrival && arrival[i] >= seedTau[q[i]] ? arrival[i] - seedTau[q[i]] :
                                arrival ? seedTau[q[i]] - arrival[i] :
                                          0;
            const int64_t d = kind == TemporalMeasure::SHORTEST ? hops[i] :
                              kind == TemporalMeasure::FASTEST  ? duration[i] + 1 :
                                                                  gap + 1;
            x = d > 0 ? 1.0 / static_cast<double>(d) : 0;
        }
        vo[i] = x;
        ro[i] = other;
    });
    // Sum per query in a fixed order (the results' order is deterministic per query group).
    auto perm = deviceVector<int64_t>(rows);
    thrust::sequence(policy(), perm.begin(), perm.end());
    detail::stableSortPass<int32_t>(node, perm);
    detail::stableSortPass<int32_t>(q, perm);
    auto sq = detail::gather(q, perm);
    auto sv = detail::gather(value.data(), perm);
    auto sr = detail::gather(reached.data(), perm);
    auto offsets = deviceVector<int64_t>(Q + 1);
    thrust::lower_bound(policy(), sq.begin(), sq.end(), thrust::make_counting_iterator<int32_t>(0),
        thrust::make_counting_iterator<int32_t>(static_cast<int32_t>(Q + 1)), offsets.begin());
    auto outQ = deviceVector<int32_t>(Q);
    auto outV = deviceVector<double>(Q);
    auto outR = deviceVector<int64_t>(Q);
    const int64_t* off = offsets.data();
    const double* svp = sv.data();
    const int64_t* srp = sr.data();
    int32_t* oq = outQ.data();
    double* ov = outV.data();
    int64_t* or2 = outR.data();
    thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t k) {
        double sum = 0;
        int64_t count = 0;
        for (int64_t i = off[k]; i < off[k + 1]; ++i) {
            sum += svp[i];
            count += srp[i];
        }
        oq[k] = static_cast<int32_t>(k);
        ov[k] = sum;
        or2[k] = count;
    });
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(outQ)));
    cols.push_back(columnOf(cudf::type_id::FLOAT64, std::move(outV)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(outR)));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> temporalBetweenness(const TemporalGraph& g, const DeviceSeeds& seeds, TemporalMeasure measure,
    int32_t maxHops, int64_t maxRows) {
    auto paths = temporalPaths(g, seeds, Step{}, 1, maxHops, PathSemantics::ACYCLIC, maxRows);
    const auto v = paths.table->view();
    const int64_t rows = v.num_rows();
    const int32_t* q = v.column(0).data<int32_t>();
    const int32_t* node = v.column(1).data<int32_t>();
    const int64_t* arrival = v.column(2).data<int64_t>();
    const int32_t* hops = v.column(3).data<int32_t>();
    cudf::lists_column_view nodes(v.column(4));
    cudf::lists_column_view times(v.column(6));
    const int32_t* nodeOff = nodes.offsets().data<int32_t>();
    const int32_t* nodeChild = nodes.child().data<int32_t>();
    const int32_t* timeOff = times.offsets().data<int32_t>();
    const int64_t* timeChild = times.child().data<int64_t>();
    const int64_t numV = g.numVertices();
    const int32_t* seedV = seeds.v.data();
    const auto kind = measure;
    // Cost of each path to a vertex other than its source; sort by (q, node, cost).
    auto keep = deviceVector<uint8_t>(rows);
    auto cost = deviceVector<int64_t>(rows);
    auto pair = deviceVector<int64_t>(rows);
    {
        uint8_t* kp = keep.data();
        int64_t* co = cost.data();
        int64_t* pa = pair.data();
        thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
            kp[i] = node[i] != seedV[q[i]];
            co[i] = kind == TemporalMeasure::SHORTEST ? hops[i] :
                    kind == TemporalMeasure::EARLIEST ? arrival[i] :
                                                        arrival[i] - timeChild[timeOff[i]];
            pa[i] = q[i] * numV + node[i];
        });
    }
    auto pos = detail::keptPositions(keep);
    const int64_t kept = static_cast<int64_t>(pos.size());
    detail::stableSortPass<int64_t>(cost.data(), pos);
    detail::stableSortPass<int64_t>(pair.data(), pos);
    // The optimal paths of each pair are the first run of equal cost.
    auto optimal = deviceVector<uint8_t>(kept);
    // Run ids of (pair) and optimal cost per pair.
    auto sortedPair = detail::gather(pair.data(), pos);
    auto sortedCost = detail::gather(cost.data(), pos);
    auto firstOfPair = deviceVector<int64_t>(kept);
    thrust::lower_bound(policy(), sortedPair.begin(), sortedPair.end(), sortedPair.begin(), sortedPair.end(), firstOfPair.begin());
    {
        const int64_t* fo = firstOfPair.data();
        const int64_t* sc = sortedCost.data();
        uint8_t* op = optimal.data();
        thrust::for_each_n(policy(), counting(), kept, [=] __device__(int64_t i) { op[i] = sc[i] == sc[fo[i]]; });
    }
    auto chosen = detail::keptPositions(optimal);
    const int64_t numChosen = static_cast<int64_t>(chosen.size());
    auto chosenRow = detail::gather(pos.data(), chosen);
    auto chosenPair = detail::gather(sortedPair.data(), chosen);
    auto chosenFirst = deviceVector<int64_t>(numChosen);
    thrust::lower_bound(policy(), chosenPair.begin(), chosenPair.end(), chosenPair.begin(), chosenPair.end(), chosenFirst.begin());
    auto chosenLast = deviceVector<int64_t>(numChosen);
    thrust::upper_bound(policy(), chosenPair.begin(), chosenPair.end(), chosenPair.begin(), chosenPair.end(), chosenLast.begin());
    // Credits: (intermediate vertex, 1 / sigma).
    auto counts = deviceVector<int64_t>(numChosen + 1);
    {
        const int64_t* cr = chosenRow.data();
        int64_t* cp = counts.data();
        thrust::for_each_n(policy(), counting(), numChosen + 1, [=] __device__(int64_t i) {
            if (i == numChosen) {
                cp[i] = 0;
                return;
            }
            const int64_t len = nodeOff[cr[i] + 1] - nodeOff[cr[i]];
            cp[i] = len > 2 ? len - 2 : 0;
        });
    }
    thrust::exclusive_scan(policy(), counts.begin(), counts.end(), counts.begin());
    const int64_t credits = detail::readValue(counts.data() + numChosen);
    auto creditV = deviceVector<int32_t>(credits);
    auto creditX = deviceVector<double>(credits);
    {
        const int64_t* cr = chosenRow.data();
        const int64_t* cp = counts.data();
        const int64_t* cf = chosenFirst.data();
        const int64_t* cl = chosenLast.data();
        int32_t* vo = creditV.data();
        double* xo = creditX.data();
        thrust::for_each_n(policy(), counting(), numChosen, [=] __device__(int64_t i) {
            const double share = 1.0 / static_cast<double>(cl[i] - cf[i]);
            const int64_t base = nodeOff[cr[i]] + 1;
            for (int64_t j = cp[i]; j < cp[i + 1]; ++j) {
                vo[j] = nodeChild[base + (j - cp[i])];
                xo[j] = share;
            }
        });
    }
    auto order = deviceVector<int64_t>(credits);
    thrust::sequence(policy(), order.begin(), order.end());
    detail::stableSortPass<int32_t>(creditV.data(), order);
    auto sv = detail::gather(creditV.data(), order);
    auto sx = detail::gather(creditX.data(), order);
    auto outV = deviceVector<int32_t>(credits);
    auto outX = deviceVector<double>(credits);
    auto ends = thrust::reduce_by_key(policy(), sv.begin(), sv.end(), sx.begin(), outV.begin(), outX.begin());
    const auto out = static_cast<int64_t>(ends.first - outV.begin());
    outV.resize(out, gpu::stream());
    outX.resize(out, gpu::stream());
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(outV)));
    cols.push_back(columnOf(cudf::type_id::FLOAT64, std::move(outX)));
    return std::make_unique<cudf::table>(std::move(cols));
}

// ---- TN-04 / TE-10 ------------------------------------------------------------------------------

namespace {

constexpr int MOTIF_MAX_NODES = 4;

struct MotifRows {
    rmm::device_uvector<int64_t> first, last; // t1, t of the last edge
    rmm::device_uvector<int32_t> code;        // digits of (a, b) labels, base nodes^2
    rmm::device_uvector<int32_t> count;       // nodes so far
    rmm::device_uvector<int32_t> node[MOTIF_MAX_NODES];

    explicit MotifRows(int64_t n)
        : first(deviceVector<int64_t>(n)), last(deviceVector<int64_t>(n)), code(deviceVector<int32_t>(n)),
          count(deviceVector<int32_t>(n)), node{deviceVector<int32_t>(n), deviceVector<int32_t>(n), deviceVector<int32_t>(n),
                                               deviceVector<int32_t>(n)} {}
    int64_t size() const { return static_cast<int64_t>(first.size()); }
};

// The next step of a row, as work items: non-empty ranges of edges in the time window of the row's
// first edge: out-edges of every mapped vertex, and in-edges from unmapped ones (an edge between two
// mapped vertices is seen once, as an out-edge). The candidates (edges of all items) are numbered in
// item order, and the threads of a warp take 32 consecutive numbers: the window of a hub is shared by
// as many warps as it needs, and nobody walks it alone.
struct MotifItems {
    rmm::device_uvector<int64_t> offset; // numItems + 1: number of the item's first candidate
    rmm::device_uvector<int64_t> lo;     // position of the item's first edge
    rmm::device_uvector<int32_t> row;
    rmm::device_uvector<uint8_t> slot; // 2 k + (1 for in-edges): k = the mapped vertex
    int64_t total = 0;

    explicit MotifItems(int64_t n)
        : offset(deviceVector<int64_t>(n + 1)), lo(deviceVector<int64_t>(n)), row(deviceVector<int32_t>(n)),
          slot(deviceVector<uint8_t>(n)) {}
    int64_t size() const { return static_cast<int64_t>(lo.size()); }
};

struct MotifRowView {
    const int64_t* first;
    const int64_t* last;
    const int32_t* code;
    const int32_t* count;
    const int32_t* node[MOTIF_MAX_NODES];
    int64_t delta;
    int32_t maxNodes;

    __device__ TimeWindow windowOf(int64_t i) const {
        if (last[i] == INT64_MAX) {
            return TimeWindow{INT64_MAX, INT64_MIN};
        }
        return TimeWindow{last[i] + 1, first[i] > INT64_MAX - delta ? INT64_MAX : first[i] + delta};
    }
};

MotifRowView rowView(const MotifRows& rows, int64_t delta, int32_t maxNodes) {
    return MotifRowView{rows.first.data(), rows.last.data(), rows.code.data(), rows.count.data(),
        {rows.node[0].data(), rows.node[1].data(), rows.node[2].data(), rows.node[3].data()}, delta, maxNodes};
}

// Calls visit(lo, len, slot) for each non-empty range of row i.
template<typename F>
__device__ void forEachRange(TcsrView out, TcsrView in, const MotifRowView& r, int64_t i, F visit) {
    const TimeWindow w = r.windowOf(i);
    if (isEmptyWindow(w)) {
        return;
    }
    const int32_t count = r.count[i];
    for (int32_t k = 0; k < count; ++k) {
        const int32_t v = r.node[k][i];
        int64_t a = 0, b = 0;
        out.range(v, w, a, b);
        if (b > a) {
            visit(a, b - a, static_cast<uint8_t>(2 * k));
        }
        if (count < r.maxNodes) {
            in.range(v, w, a, b);
            if (b > a) {
                visit(a, b - a, static_cast<uint8_t>(2 * k + 1));
            }
        }
    }
}

// Candidate `edge` of a range of slot `slot` on row i: labels (a, b) of its ends, or false when it adds a
// node over the limit or is an in-edge between mapped vertices.
struct MotifStep {
    bool ok;
    int32_t a, b, nbr;
    int64_t t;
};
__device__ MotifStep stepAt(TcsrView out, TcsrView in, const MotifRowView& r, int64_t i, uint8_t slot, int64_t edge) {
    const int32_t count = r.count[i];
    const int32_t k = slot >> 1;
    const TcsrView& c = slot & 1 ? in : out;
    const int32_t nbr = c.nbr[edge];
    int32_t other = -1;
    for (int32_t x = 0; x < count; ++x) {
        if (r.node[x][i] == nbr) {
            other = x;
            break;
        }
    }
    if (slot & 1) {
        return MotifStep{other < 0, count, k, nbr, c.ts[edge]};
    }
    return MotifStep{other >= 0 || count < r.maxNodes, k, other >= 0 ? other : count, nbr, c.ts[edge]};
}

// First layer: every edge; the warp shares the search of the vertices its edges belong to.
__global__ void motifFirstLayerKernel(TcsrView out, int64_t* first, int64_t* last, int32_t* code, int32_t* count, int32_t* n0, int32_t* n1) {
    const int64_t m = out.numEdges;
    const int64_t maxVertex = out.numVertices - 1;
    const int lane = threadIdx.x & 31;
    GG_TEMPORAL_WARP_STRIDE(base, m) {
        const auto span = detail::warpSpan(out.rowPtr, maxVertex, base, m, [](int64_t j) { return j; });
        const int64_t e = base + lane;
        if (e < m) {
            const auto v = static_cast<int32_t>(detail::lastAtOrBelow(out.rowPtr, span.first, span.last, e));
            const bool loop = out.nbr[e] == v;
            first[e] = out.ts[e];
            last[e] = out.ts[e];
            code[e] = loop ? 0 : 1; // (0, 0) or (0, 1)
            count[e] = loop ? 1 : 2;
            n0[e] = v;
            n1[e] = out.nbr[e];
        }
    }
}

__global__ void motifRangeCountKernel(TcsrView out, TcsrView in, MotifRowView r, int64_t n, int64_t* counts) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        int64_t c = 0;
        forEachRange(out, in, r, i, [&](int64_t, int64_t, uint8_t) { ++c; });
        counts[i] = c;
    }
}

__global__ void motifRangeFillKernel(TcsrView out, TcsrView in, MotifRowView r, int64_t n, const int64_t* itemOffset, int64_t* lengths,
    int64_t* lo, int32_t* row, uint8_t* slot) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        int64_t at = itemOffset[i];
        forEachRange(out, in, r, i, [&](int64_t a, int64_t len, uint8_t s) {
            lengths[at] = len;
            lo[at] = a;
            row[at] = static_cast<int32_t>(i);
            slot[at] = s;
            ++at;
        });
    }
}

MotifItems motifItems(TcsrView out, TcsrView in, const MotifRowView& r, int64_t n) {
    auto itemCount = deviceVector<int64_t>(n);
    auto itemOffset = deviceVector<int64_t>(n + 1);
    motifRangeCountKernel<<<detail::gridFor(n), detail::kBlock, 0, detail::rawStream()>>>(out, in, r, n, itemCount.data());
    detail::checkLaunch();
    const int64_t numItems = detail::exclusiveScan(itemCount.data(), itemOffset.data(), n);
    MotifItems items(numItems);
    if (numItems > 0) {
        auto lengths = deviceVector<int64_t>(numItems);
        motifRangeFillKernel<<<detail::gridFor(n), detail::kBlock, 0, detail::rawStream()>>>(out, in, r, n, itemOffset.data(), lengths.data(),
            items.lo.data(), items.row.data(), items.slot.data());
        detail::checkLaunch();
        items.total = detail::exclusiveScan(lengths.data(), items.offset.data(), numItems);
    }
    return items;
}

// Last layer: count only; one atomic per distinct code in a warp.
__global__ void motifCountKernel(TcsrView out, TcsrView in, MotifRowView r, const int64_t* offset, const int64_t* lo, const int32_t* row,
    const uint8_t* slot, int64_t numItems, int64_t total, int32_t digits, uint64_t* hist) {
    const int lane = threadIdx.x & 31;
    GG_TEMPORAL_WARP_STRIDE(base, total) {
        const auto span = detail::warpSpan(offset, numItems - 1, base, total, [](int64_t j) { return j; });
        const int64_t j = base + lane;
        int32_t code = -1;
        if (j < total) {
            const int64_t it = detail::lastAtOrBelow(offset, span.first, span.last, j);
            const int64_t i = row[it];
            const MotifStep step = stepAt(out, in, r, i, slot[it], lo[it] + (j - offset[it]));
            if (step.ok) {
                code = r.code[i] * digits + step.a * r.maxNodes + step.b;
            }
        }
        uint32_t pending = 0xffffffffu;
        while (pending) {
            const int leader = __ffs(pending) - 1;
            const int32_t leaderCode = __shfl_sync(0xffffffffu, code, leader);
            const uint32_t same = __ballot_sync(0xffffffffu, code == leaderCode);
            if (lane == leader && leaderCode >= 0) {
                atomicAdd(reinterpret_cast<unsigned long long*>(hist + leaderCode), static_cast<unsigned long long>(__popc(same)));
            }
            pending &= ~same;
        }
    }
}

// Other layers: which candidates give a row, then those rows.
__global__ void motifKeepKernel(TcsrView out, TcsrView in, MotifRowView r, const int64_t* offset, const int64_t* lo, const int32_t* row,
    const uint8_t* slot, int64_t numItems, int64_t total, uint8_t* keep) {
    const int lane = threadIdx.x & 31;
    GG_TEMPORAL_WARP_STRIDE(base, total) {
        const auto span = detail::warpSpan(offset, numItems - 1, base, total, [](int64_t j) { return j; });
        const int64_t j = base + lane;
        if (j < total) {
            const int64_t it = detail::lastAtOrBelow(offset, span.first, span.last, j);
            keep[j] = stepAt(out, in, r, row[it], slot[it], lo[it] + (j - offset[it])).ok;
        }
    }
}

struct MotifOut {
    int64_t* first;
    int64_t* last;
    int32_t* code;
    int32_t* count;
    int32_t* node[MOTIF_MAX_NODES];
};

__global__ void motifFillKernel(TcsrView out, TcsrView in, MotifRowView r, const int64_t* offset, const int64_t* lo, const int32_t* row,
    const uint8_t* slot, int64_t numItems, const int64_t* kept, int64_t numKept, int32_t digits, MotifOut o) {
    const int lane = threadIdx.x & 31;
    GG_TEMPORAL_WARP_STRIDE(base, numKept) {
        const auto span = detail::warpSpan(offset, numItems - 1, base, numKept, [kept](int64_t p) { return kept[p]; });
        const int64_t p = base + lane;
        if (p < numKept) {
            const int64_t j = kept[p];
            const int64_t it = detail::lastAtOrBelow(offset, span.first, span.last, j);
            const int64_t i = row[it];
            const MotifStep step = stepAt(out, in, r, i, slot[it], lo[it] + (j - offset[it]));
            const int32_t count = r.count[i];
            const bool fresh = step.a == count || step.b == count;
            o.first[p] = r.first[i];
            o.last[p] = step.t;
            o.code[p] = r.code[i] * digits + step.a * r.maxNodes + step.b;
            o.count[p] = count + (fresh ? 1 : 0);
            for (int32_t k = 0; k < MOTIF_MAX_NODES; ++k) {
                o.node[k][p] = fresh && k == count ? step.nbr : r.node[k][i];
            }
        }
    }
}

} // namespace

std::vector<std::pair<std::string, int64_t>> temporalMotifs(const TemporalGraph& g, int64_t delta, int32_t edges,
    int32_t maxNodes) {
    if (edges < 2 || edges > 4 || maxNodes < 2 || maxNodes > MOTIF_MAX_NODES) {
        throw BinderException("T_MOTIFS: edges must be 2..4 and max_nodes 2..4.");
    }
    if (delta < 0) {
        throw BinderException("T_MOTIFS: delta must not be negative.");
    }
    const TcsrView out = g.out.view();
    const TcsrView in = g.in.view();
    const int32_t base = maxNodes * maxNodes;
    int64_t numCodes = 1;
    for (int32_t i = 0; i < edges; ++i) {
        numCodes *= base;
    }
    auto hist = deviceVector<uint64_t>(numCodes);
    thrust::fill(policy(), hist.begin(), hist.end(), 0ULL);
    // First layer: every edge, labels 0 -> 1 (a self-loop: 0 -> 0).
    const int64_t m = g.numEdges();
    MotifRows rows(m);
    if (m > 0) {
        motifFirstLayerKernel<<<detail::gridFor(m), detail::kBlock, 0, detail::rawStream()>>>(out, rows.first.data(), rows.last.data(),
            rows.code.data(), rows.count.data(), rows.node[0].data(), rows.node[1].data());
        detail::checkLaunch();
    }
    // All partial matches of a large delta do not fit at once. The first layer's rows go in pieces, halved when device memory
    // runs out; only the last kernel of a piece adds to hist, and no allocation follows it.
    const auto runPiece = [&](const MotifRowView& firstView, int64_t firstSize) {
        std::optional<MotifRows> rowsOfLayer;
        MotifRowView view = firstView;
        int64_t size = firstSize;
        for (int32_t layer = 1; layer < edges && size > 0; ++layer) {
            auto items = motifItems(out, in, view, size);
            if (items.total == 0) {
                break;
            }
            const unsigned grid = detail::gridFor(items.total);
            if (layer == edges - 1) {
                motifCountKernel<<<grid, detail::kBlock, 0, detail::rawStream()>>>(out, in, view, items.offset.data(), items.lo.data(), items.row.data(),
                    items.slot.data(), items.size(), items.total, base, hist.data());
                detail::checkLaunch();
                gpu::stream().sync();
                break;
            }
            auto keep = deviceVector<uint8_t>(items.total);
            motifKeepKernel<<<grid, detail::kBlock, 0, detail::rawStream()>>>(out, in, view, items.offset.data(), items.lo.data(), items.row.data(),
                items.slot.data(), items.size(), items.total, keep.data());
            detail::checkLaunch();
            auto kept = detail::keptPositions(keep);
            const int64_t numKept = static_cast<int64_t>(kept.size());
            MotifRows next(numKept);
            if (numKept > 0) {
                const MotifOut o{next.first.data(), next.last.data(), next.code.data(), next.count.data(),
                    {next.node[0].data(), next.node[1].data(), next.node[2].data(), next.node[3].data()}};
                motifFillKernel<<<detail::gridFor(numKept), detail::kBlock, 0, detail::rawStream()>>>(out, in, view, items.offset.data(), items.lo.data(),
                    items.row.data(), items.slot.data(), items.size(), kept.data(), numKept, base, o);
                detail::checkLaunch();
            }
            gpu::stream().sync();
            rowsOfLayer = std::move(next);
            view = rowView(*rowsOfLayer, delta, maxNodes);
            size = numKept;
        }
    };
    const MotifRowView whole = rowView(rows, delta, maxNodes);
    int64_t begin = 0, piece = m;
    while (begin < m) {
        const int64_t size = std::min(piece, m - begin);
        MotifRowView view = whole;
        view.first += begin;
        view.last += begin;
        view.code += begin;
        view.count += begin;
        for (auto& node : view.node) {
            node += begin;
        }
        try {
            runPiece(view, size);
            begin += size;
        } catch (const std::bad_alloc&) {
            gpu::stream().sync();
            if (size == 1) {
                throw;
            }
            piece = size / 2;
        }
    }
    gpu::stream().sync();
    std::vector<uint64_t> host(numCodes);
    GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), hist.data(), numCodes * 8, cudaMemcpyDeviceToHost, detail::rawStream()));
    gpu::stream().sync();
    std::vector<std::pair<std::string, int64_t>> result;
    for (int64_t c = 0; c < numCodes; ++c) {
        if (!host[c]) {
            continue;
        }
        std::vector<int> labels(2 * edges);
        int64_t x = c;
        for (int i = 2 * edges - 1; i >= 0; --i) {
            labels[i] = static_cast<int>(x % maxNodes);
            x /= maxNodes;
        }
        std::string name;
        for (int i = 0; i < edges; ++i) {
            name += (i ? "," : "") + std::to_string(labels[2 * i]) + std::to_string(labels[2 * i + 1]);
        }
        result.emplace_back(std::move(name), static_cast<int64_t>(host[c]));
    }
    std::sort(result.begin(), result.end());
    return result;
}

// ---- TM-15 ------------------------------------------------------------------------------------

std::unique_ptr<cudf::table> temporalNode2Vec(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t length, double p, double q,
    int64_t rngSeed) {
    if (p <= 0 || q <= 0 || length < 0) {
        throw BinderException("T_NODE2VEC: p and q must be positive and length must not be negative.");
    }
    const int64_t Q = seeds.numQueries;
    const TcsrView c = g.out.view();
    const int32_t numV = g.numVertices();
    // Neighbours of each vertex sorted, to test "is a neighbour of prev".
    auto keys = deviceVector<int64_t>(g.numEdges());
    {
        int64_t* kp = keys.data();
        thrust::for_each_n(policy(), counting(), numV, [=] __device__(int64_t v) {
            for (int64_t e = c.begin(static_cast<int32_t>(v)); e < c.end(static_cast<int32_t>(v)); ++e) {
                kp[e] = v * static_cast<int64_t>(numV) + c.nbr[e];
            }
        });
    }
    thrust::sort(policy(), keys.begin(), keys.end());
    const int64_t* sortedKeys = keys.data();
    const int64_t numKeys = g.numEdges();
    // State per query; rows per step appended.
    auto cur = deviceVector<int32_t>(Q), prev = deviceVector<int32_t>(Q);
    auto tau = deviceVector<int64_t>(Q);
    auto alive = deviceVector<uint8_t>(Q);
    {
        const int32_t* sv = seeds.v.data();
        const int64_t* st = seeds.tau.data();
        int32_t* cp = cur.data();
        int32_t* pp = prev.data();
        int64_t* tp = tau.data();
        uint8_t* ap = alive.data();
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t i) {
            cp[i] = sv[i];
            pp[i] = -1;
            tp[i] = st[i];
            ap[i] = 1;
        });
    }
    const int64_t capacity = Q * (static_cast<int64_t>(length) + 1);
    auto outQ = deviceVector<int32_t>(capacity), outStep = deviceVector<int32_t>(capacity), outNode = deviceVector<int32_t>(capacity);
    auto outT = deviceVector<int64_t>(capacity), outRel = deviceVector<int64_t>(capacity);
    auto keep = deviceVector<uint8_t>(capacity);
    thrust::fill(policy(), keep.begin(), keep.end(), uint8_t{0});
    int32_t* oq = outQ.data();
    int32_t* os = outStep.data();
    int32_t* on = outNode.data();
    int64_t* ot = outT.data();
    int64_t* orr = outRel.data();
    uint8_t* kp = keep.data();
    {
        const int32_t* cp = cur.data();
        const int64_t* tp = tau.data();
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t i) {
            oq[i] = static_cast<int32_t>(i);
            os[i] = 0;
            on[i] = cp[i];
            ot[i] = tp[i];
            orr[i] = -1;
            kp[i] = 1;
        });
    }
    const double wReturn = 1 / p, wOut = 1 / q;
    const double wMax = std::max({wReturn, 1.0, wOut});
    for (int32_t step = 1; step <= length; ++step) {
        int32_t* cp = cur.data();
        int32_t* pp = prev.data();
        int64_t* tp = tau.data();
        uint8_t* ap = alive.data();
        const int64_t base = Q * step;
        const int64_t seed = rngSeed;
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t i) {
            if (!ap[i]) {
                return;
            }
            const int32_t at = cp[i];
            int64_t lo = 0, hi = 0;
            c.range(at, TimeWindow{tp[i] == INT64_MAX ? INT64_MAX : tp[i] + 1, INT64_MAX}, lo, hi);
            const int64_t n = hi - lo;
            if (n == 0) {
                ap[i] = 0;
                return;
            }
            int64_t choice = lo;
            for (int64_t attempt = 0; attempt < 1024; ++attempt) {
                const uint64_t draw = counterHash(seed, i, step, attempt, 0);
                const uint64_t coin = counterHash(seed, i, step, attempt, 1);
                choice = lo + pick(draw, static_cast<uint32_t>(n));
                const int32_t x = c.nbr[choice];
                double weight = wOut;
                if (pp[i] < 0) {
                    weight = 1;
                } else if (x == pp[i]) {
                    weight = wReturn;
                } else {
                    // Is x a neighbour of prev (either direction of time)?
                    const int64_t key = pp[i] * static_cast<int64_t>(numV) + x;
                    int64_t a = 0, b = numKeys;
                    while (a < b) {
                        const int64_t m = a + (b - a) / 2;
                        if (sortedKeys[m] < key) {
                            a = m + 1;
                        } else {
                            b = m;
                        }
                    }
                    if (a < numKeys && sortedKeys[a] == key) {
                        weight = 1;
                    }
                }
                if (uniform01(coin) * wMax < weight) {
                    break;
                }
            }
            pp[i] = at;
            cp[i] = c.nbr[choice];
            tp[i] = c.ts[choice];
            const int64_t at2 = base + i;
            oq[at2] = static_cast<int32_t>(i);
            os[at2] = step;
            on[at2] = c.nbr[choice];
            ot[at2] = c.ts[choice];
            orr[at2] = c.eid[choice];
            kp[at2] = 1;
        });
    }
    auto pos = detail::keptPositions(keep);
    auto fq = detail::gather(oq, pos);
    auto fs = detail::gather(os, pos);
    auto fn = detail::gather(on, pos);
    auto ft = detail::gather(ot, pos);
    auto fr = detail::gather(orr, pos);
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(fq)));
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(fs)));
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(fn)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(ft)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(fr)));
    return std::make_unique<cudf::table>(std::move(cols));
}

// ---- TE-11 ------------------------------------------------------------------------------------

std::unique_ptr<cudf::table> temporalNewPaths(const TemporalGraph& g, int64_t since, int32_t minHops, int32_t maxHops,
    int64_t window, bool cycles) {
    if (maxHops < 1 || minHops < 1 || minHops > maxHops) {
        throw BinderException("T_NEW_PATHS: need 1 <= min_hops <= max_hops.");
    }
    const TcsrView out = g.out.view();
    const int32_t numV = g.numVertices();
    // The new edges: one query each, at their source and time.
    auto flags = deviceVector<uint8_t>(g.numEdges());
    auto src = deviceVector<int32_t>(g.numEdges());
    {
        uint8_t* fp = flags.data();
        int32_t* sp = src.data();
        thrust::for_each_n(policy(), counting(), numV, [=] __device__(int64_t v) {
            for (int64_t e = out.begin(static_cast<int32_t>(v)); e < out.end(static_cast<int32_t>(v)); ++e) {
                fp[e] = out.ts[e] > since;
                sp[e] = static_cast<int32_t>(v);
            }
        });
    }
    auto fresh = detail::keptPositions(flags);
    const int64_t Q = static_cast<int64_t>(fresh.size());
    DeviceSeeds seeds;
    seeds.numQueries = Q;
    seeds.v = detail::gather(src.data(), fresh);
    seeds.tau = detail::gather(out.ts, fresh);
    auto closing = detail::gather(out.eid, fresh);
    auto lastV = detail::gather(out.nbr, fresh);
    Step back;
    back.dir = PathDirection::IN;
    back.rule = TimeRule::BWD;
    back.strict = true;
    auto found = temporalPaths(g, seeds, back, 0, maxHops - 1, PathSemantics::WALK);
    const auto v = found.table->view();
    const int64_t rows = v.num_rows();
    const int32_t* q = v.column(0).data<int32_t>();
    const int32_t* first = v.column(1).data<int32_t>();
    const int64_t* start = v.column(2).data<int64_t>();
    const int32_t* hops = v.column(3).data<int32_t>();
    const int32_t* lv = lastV.data();
    const int64_t* ends = seeds.tau.data();
    auto keep = deviceVector<uint8_t>(rows);
    uint8_t* kp = keep.data();
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
        const int32_t total = hops[i] + 1;
        const bool longEnough = total >= minHops;
        const bool inWindow = window < 0 || ends[q[i]] - start[i] <= window;
        kp[i] = longEnough && inWindow && (!cycles || first[i] == lv[q[i]]);
    });
    auto pos = detail::keptPositions(keep);
    const int64_t kept = static_cast<int64_t>(pos.size());
    auto outFirst = detail::gather(first, pos);
    auto outStart = detail::gather(start, pos);
    auto outLast = deviceVector<int32_t>(kept), outHops = deviceVector<int32_t>(kept);
    auto outClosing = deviceVector<int64_t>(kept), outEnd = deviceVector<int64_t>(kept);
    {
        const int64_t* pp = pos.data();
        const int64_t* cp = closing.data();
        int32_t* la = outLast.data();
        int32_t* ho = outHops.data();
        int64_t* co = outClosing.data();
        int64_t* en = outEnd.data();
        thrust::for_each_n(policy(), counting(), kept, [=] __device__(int64_t i) {
            const int64_t row = pp[i];
            la[i] = lv[q[row]];
            ho[i] = hops[row] + 1;
            co[i] = cp[q[row]];
            en[i] = ends[q[row]];
        });
    }
    // A zero-length backward part: the path starts with the new edge.
    {
        const int64_t* pp = pos.data();
        int64_t* st = outStart.data();
        thrust::for_each_n(policy(), counting(), kept, [=] __device__(int64_t i) {
            if (hops[pp[i]] == 0) {
                st[i] = ends[q[pp[i]]];
            }
        });
    }
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(outFirst)));
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(outLast)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(outClosing)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(outStart)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(outEnd)));
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(outHops)));
    return std::make_unique<cudf::table>(std::move(cols));
}

// ---- TN-06 ------------------------------------------------------------------------------------

std::unique_ptr<cudf::table> temporalInfluence(const TemporalGraph& g, const DeviceSeeds& seeds, double p, int32_t runs,
    int64_t rngSeed, std::unique_ptr<cudf::table>* perRun) {
    if (p < 0 || p > 1 || runs < 1) {
        throw BinderException("T_INFLUENCE: prob must lie in [0, 1] and runs must be at least 1.");
    }
    const int64_t Q = seeds.numQueries;
    const int64_t batch = Q * runs;
    // Query q' = q * runs + r: one traveller per run, its own coins.
    DeviceSeeds expanded;
    expanded.numQueries = batch;
    expanded.v = deviceVector<int32_t>(batch);
    expanded.tau = deviceVector<int64_t>(batch);
    {
        const int32_t* v = seeds.v.data();
        const int64_t* t = seeds.tau.data();
        int32_t* vo = expanded.v.data();
        int64_t* to = expanded.tau.data();
        const int64_t r = runs;
        thrust::for_each_n(policy(), counting(), batch, [=] __device__(int64_t i) {
            vo[i] = v[i / r];
            to[i] = t[i / r];
        });
    }
    FrontierLayout layout;
    OpContext ctx{&g, &expanded, false, nullptr};
    const ExpandOp ex{queryStep(TimeRule::FWD, PathDirection::OUT, true), false, std::nullopt};
    const ParetoCriteria criteria{ParetoKind::EARLIEST, true, 0, 1};
    const int32_t nv = g.numVertices();
    auto start = seedFrontier(expanded, layout);
    auto first = paretoMerge(Frontier(0, layout), start, criteria, batch, nv);
    Frontier known = std::move(first.kept);
    Frontier delta = std::move(first.fresh);
    const uint64_t threshold = p >= 1 ? UINT64_MAX : static_cast<uint64_t>(p * 18446744073709551616.0);
    const bool always = p >= 1;
    const int64_t r = runs;
    while (!delta.empty()) {
        Frontier next = expandOp(delta, ex, ctx);
        // The coin of the edge in this run.
        auto keep = deviceVector<uint8_t>(next.size());
        const int32_t* qp = next.q.data();
        const int64_t* ep = next.e.data();
        uint8_t* kp = keep.data();
        const int64_t seed = rngSeed;
        thrust::for_each_n(policy(), counting(), next.size(), [=] __device__(int64_t i) {
            const uint64_t h = counterHash(seed, qp[i] / r, qp[i] % r, ep[i]);
            kp[i] = always || h < threshold;
        });
        auto pos = detail::keptPositions(keep);
        Frontier live = next.gather(pos);
        auto m = paretoMerge(known, live, criteria, batch, nv);
        known = std::move(m.kept);
        delta = std::move(m.fresh);
    }
    // Reached vertices per run.
    auto sizes = deviceVector<int64_t>(batch);
    thrust::fill(policy(), sizes.begin(), sizes.end(), int64_t{0});
    {
        const int32_t* qp = known.q.data();
        int64_t* sp = sizes.data();
        thrust::for_each_n(policy(), counting(), known.size(), [=] __device__(int64_t i) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&sp[qp[i]]), 1ULL);
        });
    }
    auto outQ = deviceVector<int32_t>(Q);
    auto mean = deviceVector<double>(Q), dev = deviceVector<double>(Q);
    {
        const int64_t* sp = sizes.data();
        int32_t* oq = outQ.data();
        double* mp = mean.data();
        double* dp = dev.data();
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t q) {
            double sum = 0, squares = 0;
            for (int64_t k = 0; k < r; ++k) {
                const double x = static_cast<double>(sp[q * r + k]);
                sum += x;
                squares += x * x;
            }
            const double avg = sum / static_cast<double>(r);
            const double variance = squares / static_cast<double>(r) - avg * avg;
            oq[q] = static_cast<int32_t>(q);
            mp[q] = avg;
            dp[q] = variance > 0 ? sqrt(variance) : 0;
        });
    }
    if (perRun) {
        auto rq = deviceVector<int32_t>(batch);
        auto rr = deviceVector<int32_t>(batch);
        int32_t* a = rq.data();
        int32_t* b = rr.data();
        thrust::for_each_n(policy(), counting(), batch, [=] __device__(int64_t i) {
            a[i] = static_cast<int32_t>(i / r);
            b[i] = static_cast<int32_t>(i % r);
        });
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(columnOf(cudf::type_id::INT32, std::move(rq)));
        cols.push_back(columnOf(cudf::type_id::INT32, std::move(rr)));
        cols.push_back(columnOf(cudf::type_id::INT64, std::move(sizes)));
        *perRun = std::make_unique<cudf::table>(std::move(cols));
    }
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(outQ)));
    cols.push_back(columnOf(cudf::type_id::FLOAT64, std::move(mean)));
    cols.push_back(columnOf(cudf::type_id::FLOAT64, std::move(dev)));
    return std::make_unique<cudf::table>(std::move(cols));
}

} // namespace creekdb::temporal
