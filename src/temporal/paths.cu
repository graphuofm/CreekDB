#include "temporal/paths.h"
#include "processor/exec_context.h"

#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <cudf/types.hpp>

#include "creekdb/exception.h"
#include "temporal/detail/device.cuh"
#include "temporal/queries.h"

namespace creekdb::temporal {

using detail::checkLaunch;
using detail::deviceVector;
using detail::gridFor;
using detail::kBlock;
using detail::policy;
using detail::rawStream;

void requireParetoLegal(TimeRule rule) {
    if (!isMonotoneRule(rule)) {
        throw PlannerException(
            "Pareto pruning of fastest / fewest-hop / cheapest temporal paths is exact only for "
            "monotone time rules (FWD, DEADLINE, BWD); WAIT and BWD_WINDOW are not");
    }
}

namespace {

__global__ void criteriaKernel(FrontierView f, ParetoCriteria c, int64_t knownRows, int64_t* x,
    int64_t* y, uint32_t* isNew) {
    GG_TEMPORAL_GRID_STRIDE(i, f.n) {
        y[i] = c.forward ? f.tau[i] : ~f.tau[i];
        int64_t xi = 0;
        if (c.kind == ParetoKind::FASTEST || c.kind == ParetoKind::LATEST) {
            const int64_t dep = f.slot[c.depSlot][i];
            xi = c.forward ? ~dep : dep;
        } else if (c.kind == ParetoKind::CHEAPEST) {
            xi = f.slot[c.costSlot][i];
        }
        x[i] = xi;
        isNew[i] = i >= knownRows;
    }
}

__global__ void keepStrictKernel(const int64_t* y, const int64_t* prefixMin, int64_t n,
    uint8_t* keep) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        keep[i] = y[i] < prefixMin[i];
    }
}

__global__ void headKernel(const uint64_t* sortedKey, int64_t n, uint8_t* head) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        head[i] = i == 0 || sortedKey[i] != sortedKey[i - 1];
    }
}

detail::KeyPacking packing(int64_t numQueries, int32_t numVertices) {
    return detail::KeyPacking{detail::bitsFor(std::max<int64_t>(numQueries, 1)),
        detail::bitsFor(std::max<int64_t>(numVertices, 1))};
}

void sortByPacked(const Frontier& f, rmm::device_uvector<int64_t>& perm, const detail::KeyPacking& p,
    rmm::device_uvector<uint64_t>& key) {
    key = detail::packKeys(f, KEY_Q | KEY_V, p);
    detail::stableSortPass<uint64_t>(key.data(), perm, 0, std::min(p.qBits + p.vBits, 64));
}

} // namespace

ParetoResult paretoMerge(const Frontier& known, const Frontier& incoming, ParetoCriteria c,
    int64_t numQueries, int32_t numVertices) {
    Frontier all = Frontier::concat({&known, &incoming}, incoming.layout());
    const int64_t n = all.size();
    if (n == 0) {
        return ParetoResult{all.copy(), all.copy()};
    }
    auto x = deviceVector<int64_t>(n);
    auto y = deviceVector<int64_t>(n);
    auto isNew = deviceVector<uint32_t>(n);
    criteriaKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(all.view(), c, known.size(), x.data(),
        y.data(), isNew.data());
    checkLaunch();
    auto perm = deviceVector<int64_t>(n);
    thrust::sequence(policy(), perm.begin(), perm.end());
    detail::stableSortPass<int64_t>(all.e.data(), perm);
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(all.hop.data()), perm);
    detail::stableSortPass<uint32_t>(isNew.data(), perm, 0, 1);
    detail::stableSortPass<int64_t>(y.data(), perm);
    if (c.kind == ParetoKind::FASTEST || c.kind == ParetoKind::CHEAPEST || c.kind == ParetoKind::LATEST) {
        detail::stableSortPass<int64_t>(x.data(), perm);
    }
    auto key = deviceVector<uint64_t>(0);
    sortByPacked(all, perm, packing(numQueries, numVertices), key);
    // Segmented exclusive prefix minimum of y in sorted order; a row survives if it is strictly
    // better than everything before it in its (q, v) group (which has x <= its x).
    auto sortedKey = detail::gather(key.data(), perm);
    auto sortedY = detail::gather(y.data(), perm);
    auto prefixMin = deviceVector<int64_t>(n);
    thrust::exclusive_scan_by_key(policy(), sortedKey.begin(), sortedKey.end(), sortedY.begin(),
        prefixMin.begin(), INT64_MAX, thrust::equal_to<uint64_t>(), thrust::minimum<int64_t>());
    auto keep = deviceVector<uint8_t>(n);
    keepStrictKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(sortedY.data(), prefixMin.data(), n,
        keep.data());
    checkLaunch();
    auto pos = detail::keptPositions(keep);
    auto rows = deviceVector<int64_t>(pos.size());
    const int64_t* pp = perm.data();
    thrust::transform(policy(), pos.begin(), pos.end(), rows.begin(),
        [pp] __device__(int64_t p) { return pp[p]; });
    auto fresh = deviceVector<uint8_t>(rows.size());
    const uint32_t* nw = isNew.data();
    thrust::transform(policy(), rows.begin(), rows.end(), fresh.begin(),
        [nw] __device__(int64_t r) -> uint8_t { return nw[r] != 0; });
    auto freshPos = detail::keptPositions(fresh);
    auto freshRows = detail::gather(rows.data(), freshPos);
    return ParetoResult{all.gather(rows), all.gather(freshRows)};
}

namespace {

template<typename T>
std::unique_ptr<cudf::column> take(rmm::device_uvector<T>& v, cudf::type_id type) {
    const auto n = static_cast<cudf::size_type>(v.size());
    auto moved = std::move(v);
    v = deviceVector<T>(0);
    return std::make_unique<cudf::column>(cudf::data_type{type}, n, moved.release(),
        rmm::device_buffer{}, 0);
}

__global__ void durationKernel(FrontierView f, int depSlot, bool forward, int64_t* d) {
    GG_TEMPORAL_GRID_STRIDE(i, f.n) {
        const int64_t dep = f.slot[depSlot][i];
        d[i] = forward ? saturatingSub(f.tau[i], dep) : saturatingSub(dep, f.tau[i]);
    }
}

// The best row per (q, v) of all kept states, by the kind's order.
Frontier pickBest(const Frontier& all, ParetoCriteria c, int64_t numQueries, int32_t numVertices,
    rmm::device_uvector<int64_t>* duration) {
    const int64_t n = all.size();
    if (n == 0) {
        return all.copy();
    }
    auto x = deviceVector<int64_t>(n);
    auto y = deviceVector<int64_t>(n);
    auto isNew = deviceVector<uint32_t>(n);
    criteriaKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(all.view(), c, n, x.data(), y.data(),
        isNew.data());
    checkLaunch();
    auto perm = deviceVector<int64_t>(n);
    thrust::sequence(policy(), perm.begin(), perm.end());
    detail::stableSortPass<int64_t>(all.e.data(), perm);
    const auto* hop = reinterpret_cast<const uint32_t*>(all.hop.data());
    auto d = deviceVector<int64_t>(c.kind == ParetoKind::FASTEST ? n : 0);
    switch (c.kind) {
    case ParetoKind::EARLIEST: // (arrival, hops)
        detail::stableSortPass<uint32_t>(hop, perm);
        detail::stableSortPass<int64_t>(y.data(), perm);
        break;
    case ParetoKind::FEWEST: // (hops, arrival)
        detail::stableSortPass<int64_t>(y.data(), perm);
        detail::stableSortPass<uint32_t>(hop, perm);
        break;
    case ParetoKind::FASTEST: // (duration, arrival, hops)
        durationKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(all.view(), c.depSlot, c.forward,
            d.data());
        checkLaunch();
        detail::stableSortPass<uint32_t>(hop, perm);
        detail::stableSortPass<int64_t>(y.data(), perm);
        detail::stableSortPass<int64_t>(d.data(), perm);
        break;
    case ParetoKind::CHEAPEST: // (cost, arrival, hops)
    case ParetoKind::LATEST:   // (latest departure, arrival, hops)
        detail::stableSortPass<uint32_t>(hop, perm);
        detail::stableSortPass<int64_t>(y.data(), perm);
        detail::stableSortPass<int64_t>(x.data(), perm);
        break;
    }
    auto key = deviceVector<uint64_t>(0);
    sortByPacked(all, perm, packing(numQueries, numVertices), key);
    auto sortedKey = detail::gather(key.data(), perm);
    auto head = deviceVector<uint8_t>(n);
    headKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(sortedKey.data(), n, head.data());
    checkLaunch();
    auto pos = detail::keptPositions(head);
    auto rows = detail::gather(perm.data(), pos);
    if (duration) {
        *duration = detail::gather(d.data(), rows);
    }
    return all.gather(rows);
}

struct Run {
    Frontier best;
    rmm::device_uvector<int64_t> duration;
    ExecStats stats;
};

Run runPareto(const TemporalGraph& g, const DeviceSeeds& seeds, const PathOptions& o,
    ParetoKind kind) {
    if (o.exec.check) {
        requireParetoLegal(o.rule);
        Plan p;
        p.ops = {expand(queryStep(o.rule, o.dir, o.strict))};
        requireLegal(p, seeds.schema()); // parameter completeness (PL-T6)
    }
    const ParetoCriteria c{kind, isForwardRule(o.rule), 0, 1};
    FrontierLayout layout;
    const bool departure = kind == ParetoKind::FASTEST || kind == ParetoKind::LATEST;
    layout.slots = departure ? 0b1 : kind == ParetoKind::CHEAPEST ? 0b10 : 0;
    OpContext ctx{&g, &seeds, o.exec.groupByVertex, nullptr};
    const Step step = queryStep(o.rule, o.dir, o.strict);
    const ExpandOp ex{step, false,
        kind == ParetoKind::CHEAPEST ? std::optional{Col::SLOT1} : std::nullopt};
    Frontier start = seedFrontier(seeds, layout); // cost 0.0 has the bits 0
    if (departure) {
        start = bindOp(expandOp(start, ex, ctx), BindOp{Col::SLOT0, Col::TAU});
    }
    const int64_t nq = seeds.numQueries;
    const int32_t nv = g.numVertices();
    Run run{Frontier(0, layout), deviceVector<int64_t>(0), {}};
    auto r = paretoMerge(Frontier(0, layout), start, c, nq, nv);
    Frontier known = std::move(r.kept);
    Frontier delta = std::move(r.fresh);
    std::vector<Frontier> history;
    history.push_back(delta.copy());
    const int64_t maxIter = std::max<int64_t>(g.numEdges() + 1, g.numVertices());
    int64_t i = 1;
    for (; i <= maxIter && !delta.empty(); ++i) {
        processor::checkStatement(); // G-5
        Frontier next = expandOp(delta, ex, ctx);
        auto m = paretoMerge(known, next, c, nq, nv);
        known = std::move(m.kept);
        delta = std::move(m.fresh);
        if (!delta.empty()) {
            history.push_back(delta.copy());
        }
    }
    run.stats.iterations = static_cast<int32_t>(i - 1);
    run.stats.terminated = delta.empty();
    std::vector<const Frontier*> ptrs;
    for (auto& h : history) {
        ptrs.push_back(&h);
    }
    Frontier all = Frontier::concat(ptrs, layout);
    run.best = pickBest(all, c, nq, nv, kind == ParetoKind::FASTEST ? &run.duration : nullptr);
    return run;
}

TableResult tableOf(std::vector<std::unique_ptr<cudf::column>> cols, std::vector<std::string> names,
    ExecStats stats) {
    TableResult r;
    r.table = std::make_unique<cudf::table>(std::move(cols));
    r.names = std::move(names);
    r.stats = std::move(stats);
    return r;
}

} // namespace

TableResult tFastest(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o) {
    auto run = runPareto(g, seeds, o, ParetoKind::FASTEST);
    auto& f = run.best;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(take(f.q, cudf::type_id::INT32));
    cols.push_back(take(f.v, cudf::type_id::INT32));
    cols.push_back(take(run.duration, cudf::type_id::INT64));
    cols.push_back(take(f.slot[0], cudf::type_id::INT64));
    cols.push_back(take(f.tau, cudf::type_id::INT64));
    cols.push_back(take(f.hop, cudf::type_id::INT32));
    return tableOf(std::move(cols), {"q", "node", "duration", "departure", "arrival", "hops"},
        std::move(run.stats));
}

TableResult tLatestDeparture(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o) {
    auto run = runPareto(g, seeds, o, ParetoKind::LATEST);
    auto& f = run.best;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(take(f.q, cudf::type_id::INT32));
    cols.push_back(take(f.v, cudf::type_id::INT32));
    cols.push_back(take(f.slot[0], cudf::type_id::INT64));
    cols.push_back(take(f.tau, cudf::type_id::INT64));
    cols.push_back(take(f.hop, cudf::type_id::INT32));
    return tableOf(std::move(cols), {"q", "node", "departure", "arrival", "hops"}, std::move(run.stats));
}

TableResult tFewestHops(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o) {
    auto run = runPareto(g, seeds, o, ParetoKind::FEWEST);
    auto& f = run.best;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(take(f.q, cudf::type_id::INT32));
    cols.push_back(take(f.v, cudf::type_id::INT32));
    cols.push_back(take(f.hop, cudf::type_id::INT32));
    cols.push_back(take(f.tau, cudf::type_id::INT64));
    return tableOf(std::move(cols), {"q", "node", "hops", "arrival"}, std::move(run.stats));
}

TableResult tCheapest(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o) {
    auto run = runPareto(g, seeds, o, ParetoKind::CHEAPEST);
    auto& f = run.best;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(take(f.q, cudf::type_id::INT32));
    cols.push_back(take(f.v, cudf::type_id::INT32));
    cols.push_back(take(f.slot[1], cudf::type_id::FLOAT64)); // the bits are the double
    cols.push_back(take(f.tau, cudf::type_id::INT64));
    cols.push_back(take(f.hop, cudf::type_id::INT32));
    return tableOf(std::move(cols), {"q", "node", "cost", "arrival", "hops"}, std::move(run.stats));
}

// ---- TP-07 ---------------------------------------------------------------------------------

IntervalGraph::IntervalGraph()
    : rowPtr(deviceVector<int64_t>(1)), nbr(deviceVector<int32_t>(0)),
      start(deviceVector<int64_t>(0)), end(deviceVector<int64_t>(0)),
      dur(deviceVector<int64_t>(0)), eid(deviceVector<int64_t>(0)) {
    GG_CUDA_CHECK(cudaMemsetAsync(rowPtr.data(), 0, sizeof(int64_t), rawStream()));
}

IntervalGraph buildIntervalGraph(const int32_t* src, const int32_t* dst, const int64_t* start,
    const int64_t* end, const int64_t* dur, const int64_t* eid, int64_t numEdges,
    int32_t numVertices) {
    IntervalGraph g;
    g.numVertices = numVertices;
    // Usable edges only (start < end); endpoints checked.
    auto keep = deviceVector<uint8_t>(numEdges);
    auto bad = deviceVector<int32_t>(1);
    GG_CUDA_CHECK(cudaMemsetAsync(bad.data(), 0, sizeof(int32_t), rawStream()));
    int32_t* b = bad.data();
    uint8_t* k = keep.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), numEdges,
        [=] __device__(int64_t i) {
            if (src[i] < 0 || src[i] >= numVertices || dst[i] < 0 || dst[i] >= numVertices) {
                *b = 1;
            }
            k[i] = start[i] < end[i];
        });
    if (detail::readValue(bad.data())) {
        throw RuntimeException("interval graph: an endpoint lies outside the vertex range");
    }
    auto perm = detail::keptPositions(keep); // positions = input order
    if (eid) {
        detail::stableSortPass<int64_t>(eid, perm);
    }
    detail::stableSortPass<int64_t>(end, perm);
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(src), perm, 0,
        detail::bitsFor(numVertices));
    const int64_t m = static_cast<int64_t>(perm.size());
    auto sortedSrc = detail::gather(src, perm);
    g.rowPtr = deviceVector<int64_t>(numVertices + 1);
    auto first = thrust::make_counting_iterator<int32_t>(0);
    thrust::lower_bound(policy(), sortedSrc.begin(), sortedSrc.end(), first,
        first + numVertices + 1, g.rowPtr.begin());
    g.nbr = detail::gather(dst, perm);
    g.start = detail::gather(start, perm);
    g.end = detail::gather(end, perm);
    if (dur) {
        g.dur = detail::gather(dur, perm);
    } else {
        g.dur = deviceVector<int64_t>(m);
        thrust::fill(policy(), g.dur.begin(), g.dur.end(), int64_t{0});
    }
    if (eid) {
        g.eid = detail::gather(eid, perm);
    } else {
        g.eid = std::move(perm);
    }
    gpu::stream().sync();
    return g;
}

namespace {

struct IntervalView {
    const int64_t* rowPtr;
    const int32_t* nbr;
    const int64_t* start;
    const int64_t* end;
    const int64_t* dur;
    const int64_t* eid;
};

__global__ void intervalCountKernel(IntervalView g, FrontierView in, int64_t* lo, int64_t* cnt) {
    GG_TEMPORAL_GRID_STRIDE(i, in.n) {
        const int64_t b = g.rowPtr[in.v[i]], e = g.rowPtr[in.v[i] + 1];
        const int64_t tau = in.tau[i];
        int64_t l = e;
        if (tau != INT64_MAX) {
            // First edge with end > tau.
            int64_t a = b, z = e;
            while (a < z) {
                const int64_t m = a + (z - a) / 2;
                if (g.end[m] <= tau) {
                    a = m + 1;
                } else {
                    z = m;
                }
            }
            l = a;
        }
        lo[i] = l;
        cnt[i] = e - l;
    }
}

__device__ int64_t rowOfOffsets(const int64_t* off, int64_t n, int64_t j) {
    int64_t lo = 0, hi = n;
    while (hi - lo > 1) {
        const int64_t m = lo + (hi - lo) / 2;
        if (off[m] <= j) {
            lo = m;
        } else {
            hi = m;
        }
    }
    return lo;
}

__global__ void intervalFillKernel(IntervalView g, FrontierView in, const int64_t* lo,
    const int64_t* off, FrontierView out) {
    GG_TEMPORAL_GRID_STRIDE(j, out.n) {
        const int64_t i = rowOfOffsets(off, in.n, j);
        const int64_t k = lo[i] + (j - off[i]);
        const int64_t leave = in.tau[i] > g.start[k] ? in.tau[i] : g.start[k];
        out.q[j] = in.q[i];
        out.v[j] = g.nbr[k];
        out.tau[j] = saturatingAdd(leave, g.dur[k]);
        out.hop[j] = in.hop[i] + 1;
        out.e[j] = g.eid[k];
    }
}

Frontier intervalExpand(const IntervalGraph& g, const Frontier& in) {
    const int64_t n = in.size();
    auto lo = deviceVector<int64_t>(n);
    auto cnt = deviceVector<int64_t>(n);
    auto off = deviceVector<int64_t>(n + 1);
    const IntervalView view{g.rowPtr.data(), g.nbr.data(), g.start.data(), g.end.data(),
        g.dur.data(), g.eid.data()};
    if (n > 0) {
        intervalCountKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(view, in.view(), lo.data(),
            cnt.data());
        checkLaunch();
    }
    const int64_t total = detail::exclusiveScan(cnt.data(), off.data(), n);
    Frontier out(total, in.layout());
    if (total > 0) {
        intervalFillKernel<<<gridFor(total), kBlock, 0, rawStream()>>>(view, in.view(), lo.data(),
            off.data(), out.view());
        checkLaunch();
    }
    return out;
}

} // namespace

TableResult tIntervalEarliest(const IntervalGraph& g, const DeviceSeeds& seeds) {
    const ParetoCriteria c{ParetoKind::EARLIEST, true, 0, 1};
    const FrontierLayout layout{};
    const int64_t nq = seeds.numQueries;
    auto r = paretoMerge(Frontier(0, layout), seedFrontier(seeds, layout), c, nq, g.numVertices);
    Frontier known = std::move(r.kept);
    Frontier delta = std::move(r.fresh);
    std::vector<Frontier> history;
    history.push_back(delta.copy());
    ExecStats stats;
    const int64_t maxIter = std::max<int64_t>(g.numEdges() + 1, g.numVertices);
    int64_t i = 1;
    for (; i <= maxIter && !delta.empty(); ++i) {
        processor::checkStatement(); // G-5
        auto m = paretoMerge(known, intervalExpand(g, delta), c, nq, g.numVertices);
        known = std::move(m.kept);
        delta = std::move(m.fresh);
        if (!delta.empty()) {
            history.push_back(delta.copy());
        }
    }
    stats.iterations = static_cast<int32_t>(i - 1);
    stats.terminated = delta.empty();
    std::vector<const Frontier*> ptrs;
    for (auto& h : history) {
        ptrs.push_back(&h);
    }
    Frontier best = pickBest(Frontier::concat(ptrs, layout), c, nq, g.numVertices, nullptr);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(take(best.q, cudf::type_id::INT32));
    cols.push_back(take(best.v, cudf::type_id::INT32));
    cols.push_back(take(best.tau, cudf::type_id::INT64));
    cols.push_back(take(best.hop, cudf::type_id::INT32));
    return tableOf(std::move(cols), {"q", "node", "arrival", "hops"}, std::move(stats));
}

} // namespace creekdb::temporal
