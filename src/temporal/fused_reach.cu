// TM-14: earliest arrival with expand, select and merge in one relaxation kernel. Monotone rules only
// (FWD, DEADLINE, BWD; L2): each round relaxes the edges of the states improved in the last round into a
// dense array of the best time per (q, v), so no frontier row is written, sorted or compacted. A round is
// one kernel for the segment searches and one for expand + time test + merge; each edge is one thread,
// and the warp shares the search of which row it belongs to, so a hub window is not walked alone.
// The answers are those of the frontier plan: a later round wins only with a strictly better time, so
// ties keep fewer hops, and with a round limit a state holds the best arrival in at most that many hops.

#include <algorithm>
#include <chrono>
#include <cmath>

#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/functional.h>
#include <thrust/transform_reduce.h>

#include <cudf/binaryop.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>

#include "creekdb/exception.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/period_columns.cuh"
#include "temporal/detail/warp.cuh"
#include "temporal/table_functions.h"

namespace creekdb::temporal {

using detail::charge;
using detail::deviceVector;
using detail::gridFor;
using detail::kBlock;
using detail::policy;
using detail::rawStream;
using detail::periods::fixedColumn;

namespace {

auto counting() {
    return thrust::make_counting_iterator<int64_t>(0);
}

// The state of one (q, v): the time so far as a value atomicMin can keep: smaller is better. A bijection,
// so t and its cost cannot collide; UNREACHED is one more use of the largest cost, told apart by hops < 0.
__device__ inline int64_t costOf(int64_t t, bool forward) {
    return forward ? t : ~t;
}
__device__ inline int64_t timeOfCost(int64_t c, bool forward) {
    return forward ? c : ~c;
}
constexpr int64_t UNREACHED = INT64_MAX;

struct Relaxed {
    rmm::device_uvector<int64_t> best;
    rmm::device_uvector<int32_t> hops;
    rmm::device_uvector<int64_t> returned; // per query: best arrival back at the seed with at least one hop
    rmm::device_uvector<int32_t> returnHops;
    int32_t rounds = 0;
    Relaxed() : best(deviceVector<int64_t>(0)), hops(deviceVector<int32_t>(0)), returned(deviceVector<int64_t>(0)), returnHops(deviceVector<int32_t>(0)) {}
};

__global__ void searchKernel(TcsrView c, TimeRule rule, bool strict, const int64_t* deadline, const int64_t* active, int64_t n, int64_t V,
    const int64_t* best, int64_t* lo, int64_t* cnt) {
    const bool forward = isForwardRule(rule);
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        const int64_t state = active[i];
        const int64_t q = state / V;
        const int64_t tau = timeOfCost(best[state], forward);
        const TimeWindow w = timeRuleWindow(rule, strict, deadline ? deadline[q] : 0, tau);
        int64_t a = 0, b = 0;
        c.range(static_cast<int32_t>(state % V), w, a, b);
        lo[i] = a;
        cnt[i] = b - a;
    }
}

struct RelaxArgs {
    TcsrView c;
    bool forward;
    const int64_t* active;
    const int64_t* lo;
    const int64_t* off;
    int64_t rows, total, V;
    int32_t round;
    const int32_t* seedV; // not null: an arrival back at the seed goes to returned
    int64_t* returned;
    int32_t* returnHops;
    int64_t* best;
    int32_t* hops;
    uint32_t* dirty;
    unsigned long long* writes; // counts improvements when not null
};

// Expand + select + merge: one thread per edge in a row's window.
__global__ void relaxKernel(RelaxArgs r) {
    const int lane = threadIdx.x & 31;
    GG_TEMPORAL_WARP_STRIDE(base, r.total) {
        const auto span = detail::warpSpan(r.off, r.rows - 1, base, r.total, [](int64_t j) { return j; });
        const int64_t j = base + lane;
        if (j < r.total) {
            const int64_t i = detail::lastAtOrBelow(r.off, span.first, span.last, j);
            const int64_t q = r.active[i] / r.V;
            const int64_t k = r.lo[i] + (j - r.off[i]);
            const int32_t nbr = r.c.nbr[k];
            const int64_t cost = costOf(r.c.ts[k], r.forward);
            if (r.seedV && nbr == r.seedV[q]) {
                if (cost < r.returned[q] || r.returnHops[q] < 0) {
                    atomicMin(reinterpret_cast<long long*>(&r.returned[q]), static_cast<long long>(cost));
                    r.returnHops[q] = r.round;
                }
            } else {
                const int64_t target = q * r.V + nbr;
                if (cost < r.best[target] || (cost == UNREACHED && r.hops[target] < 0)) {
                    atomicMin(reinterpret_cast<long long*>(&r.best[target]), static_cast<long long>(cost));
                    r.hops[target] = r.round;
                    atomicOr(&r.dirty[target >> 5], 1u << (target & 31));
                    if (r.writes) {
                        atomicAdd(r.writes, 1ULL);
                    }
                }
            }
        }
    }
}

Relaxed relaxAll(const TemporalGraph& g, const DeviceSeeds& seeds, const PathOptions& o, int32_t maxRounds, bool returnAtSeed) {
    if (!isMonotoneRule(o.rule)) {
        throw RuntimeException("fused earliest arrival: the rule must be monotone");
    }
    const int64_t Q = seeds.numQueries;
    const int64_t V = g.numVertices();
    const int64_t states = Q * V;
    const TcsrView c = g.get(o.dir).view();
    const bool forward = isForwardRule(o.rule);
    const int64_t* deadline = seeds.param("deadline");
    Relaxed out;
    out.best = deviceVector<int64_t>(states);
    out.hops = deviceVector<int32_t>(states);
    auto dirty = deviceVector<uint32_t>((states + 31) / 32);
    thrust::fill(policy(), out.best.begin(), out.best.end(), UNREACHED);
    thrust::fill(policy(), out.hops.begin(), out.hops.end(), -1);
    thrust::fill(policy(), dirty.begin(), dirty.end(), 0u);
    charge(0, states * 12 + states / 8);
    int64_t* bp = out.best.data();
    int32_t* hp = out.hops.data();
    const int32_t* sv = seeds.v.data();
    const int64_t* st = seeds.tau.data();
    if (returnAtSeed) {
        out.returned = deviceVector<int64_t>(Q);
        out.returnHops = deviceVector<int32_t>(Q);
        thrust::fill(policy(), out.returned.begin(), out.returned.end(), UNREACHED);
        thrust::fill(policy(), out.returnHops.begin(), out.returnHops.end(), -1);
        charge(0, Q * 12);
    }
    thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t q) {
        const int64_t s = q * V + sv[q];
        bp[s] = costOf(st[q], forward);
        hp[s] = 0;
    });
    charge(Q * 12, Q * 12);
    // The seeds, one state per query: q * V + seed, ascending.
    auto active = deviceVector<int64_t>(Q);
    {
        int64_t* ap = active.data();
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t q) { ap[q] = q * V + sv[q]; });
        charge(Q * 4, Q * 8);
    }
    const bool counted = detail::trafficSink() != nullptr;
    auto writes = deviceVector<unsigned long long>(1);
    thrust::fill(policy(), writes.begin(), writes.end(), 0ULL);
    const auto searchBytes = 16 + 16 * static_cast<int64_t>(std::log2(1.0 + static_cast<double>(g.numEdges()) / std::max<double>(1, static_cast<double>(V))));
    while (!active.is_empty() && out.rounds < maxRounds) {
        ++out.rounds;
        const int64_t n = static_cast<int64_t>(active.size());
        auto lo = deviceVector<int64_t>(n), cnt = deviceVector<int64_t>(n), off = deviceVector<int64_t>(n + 1);
        searchKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(c, o.rule, o.strict, deadline, active.data(), n, V, bp, lo.data(), cnt.data());
        detail::checkLaunch();
        charge(n * (8 + 8 + (deadline ? 8 : 0) + searchBytes), n * 16);
        const int64_t total = detail::exclusiveScan(cnt.data(), off.data(), n);
        if (total == 0) {
            break;
        }
        const RelaxArgs args{c, forward, active.data(), lo.data(), off.data(), n, total, V, out.rounds, returnAtSeed ? sv : nullptr,
            returnAtSeed ? out.returned.data() : nullptr, returnAtSeed ? out.returnHops.data() : nullptr, bp, hp, dirty.data(),
            counted ? writes.data() : nullptr};
        relaxKernel<<<gridFor(total), kBlock, 0, rawStream()>>>(args);
        detail::checkLaunch();
        // Per edge: the row's lo, offset and state, nbr, ts, the best time of the target.
        charge(total * (8 + 8 + 8 + 4 + 8 + 8), 0);
        active = detail::takeDirtyBits(dirty);
    }
    if (counted) {
        // Per improvement: best, hops and the dirty word.
        charge(detail::readValue(writes.data()) * 4, detail::readValue(writes.data()) * (8 + 4 + 4));
    }
    gpu::stream().sync();
    return out;
}

} // namespace

namespace detail {

rmm::device_uvector<int64_t> takeDirtyBits(rmm::device_uvector<uint32_t>& dirty) {
    const int64_t words = static_cast<int64_t>(dirty.size());
    auto nonZero = deviceVector<int64_t>(words);
    const uint32_t* d = dirty.data();
    auto end = thrust::copy_if(policy(), counting(), thrust::make_counting_iterator<int64_t>(words), nonZero.begin(),
        [d] __device__(int64_t w) { return d[w] != 0; });
    const int64_t m = end - nonZero.begin();
    charge(words * 4, m * 8);
    auto counts = deviceVector<int64_t>(m);
    const int64_t* nz = nonZero.data();
    int64_t* cp = counts.data();
    thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) { cp[i] = __popc(d[nz[i]]); });
    charge(m * 12, m * 8);
    auto offsets = deviceVector<int64_t>(m + 1);
    const int64_t total = exclusiveScan(counts.data(), offsets.data(), m);
    auto states = deviceVector<int64_t>(total);
    const int64_t* op = offsets.data();
    int64_t* sp = states.data();
    thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) {
        uint32_t bits = d[nz[i]];
        int64_t at = op[i];
        while (bits) {
            const int b = __ffs(bits) - 1;
            sp[at++] = nz[i] * 32 + b;
            bits &= bits - 1;
        }
    });
    charge(m * 20, total * 8);
    if (words) {
        GG_CUDA_CHECK(cudaMemsetAsync(dirty.data(), 0, words * sizeof(uint32_t), rawStream()));
        charge(0, words * 4);
    }
    gpu::stream().sync(); // the states go on after the bits' kernels
    return states;
}

} // namespace detail

TableResult tReachFused(const TemporalGraph& g, const DeviceSeeds& seeds, const PathOptions& o, int32_t maxRounds, bool returnAtSeed) {
    Relaxed relaxed = relaxAll(g, seeds, o, maxRounds, returnAtSeed);
    const int64_t Q = seeds.numQueries;
    const int64_t V = g.numVertices();
    const int64_t states = Q * V;
    const bool forward = isForwardRule(o.rule);
    const int32_t* hp = relaxed.hops.data();
    const int64_t* bp = relaxed.best.data();
    const int32_t* sv = seeds.v.data();
    const int32_t* rh = relaxed.returnHops.data();
    const int64_t* rb = relaxed.returned.data();
    // One row per reached (q, v), in that order. With returnAtSeed the row of the seed is its return.
    auto reachedFlags = deviceVector<uint8_t>(states);
    {
        uint8_t* rf = reachedFlags.data();
        thrust::for_each_n(policy(), counting(), states, [=] __device__(int64_t s) {
            const bool isSeed = returnAtSeed && s % V == sv[s / V];
            rf[s] = isSeed ? rh[s / V] >= 0 : hp[s] >= 0;
        });
        charge(states * 4, states);
    }
    auto pos = detail::keptPositions(reachedFlags);
    const auto n = static_cast<cudf::size_type>(pos.size());
    auto q = deviceVector<int32_t>(n), node = deviceVector<int32_t>(n), hop = deviceVector<int32_t>(n);
    auto arrival = deviceVector<int64_t>(n);
    {
        const int64_t* pp = pos.data();
        int32_t* qo = q.data();
        int32_t* no = node.data();
        int32_t* ho = hop.data();
        int64_t* ao = arrival.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            const int64_t s = pp[i];
            const int64_t k = s / V;
            const bool isSeed = returnAtSeed && s % V == sv[k];
            qo[i] = static_cast<int32_t>(k);
            no[i] = static_cast<int32_t>(s % V);
            ho[i] = isSeed ? rh[k] : hp[s];
            ao[i] = timeOfCost(isSeed ? rb[k] : bp[s], forward);
        });
        charge(int64_t{n} * 20, int64_t{n} * 20);
    }
    gpu::stream().sync();
    TableResult r;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(fixedColumn(cudf::type_id::INT32, q.release(), n, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT32, node.release(), n, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT64, arrival.release(), n, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT32, hop.release(), n, {}));
    r.table = std::make_unique<cudf::table>(std::move(cols));
    r.names = {"q", "node", "arrival", "hops"};
    r.stats.iterations = relaxed.rounds;
    return r;
}

TableResult tCycleFused(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t k, bool strict) {
    Relaxed relaxed = relaxAll(g, seeds, PathOptions{TimeRule::DEADLINE, PathDirection::OUT, strict, {}}, k, true);
    const int64_t Q = seeds.numQueries;
    auto flags = deviceVector<uint8_t>(Q);
    {
        const int32_t* rh = relaxed.returnHops.data();
        uint8_t* f = flags.data();
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t i) { f[i] = rh[i] >= 0; });
        charge(Q * 4, Q);
    }
    auto pos = detail::keptPositions(flags);
    const auto n = static_cast<cudf::size_type>(pos.size());
    auto q = deviceVector<int32_t>(n);
    {
        const int64_t* pp = pos.data();
        int32_t* qo = q.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) { qo[i] = static_cast<int32_t>(pp[i]); });
    }
    auto time = detail::gather(relaxed.returned.data(), pos);
    auto hop = detail::gather(relaxed.returnHops.data(), pos);
    gpu::stream().sync();
    TableResult r;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(fixedColumn(cudf::type_id::INT32, q.release(), n, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT64, time.release(), n, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT32, hop.release(), n, {}));
    r.table = std::make_unique<cudf::table>(std::move(cols));
    r.names = {"q", "return_time", "hops"};
    r.stats.iterations = relaxed.rounds;
    return r;
}

bool fusedApplies(const TemporalGraph& g, const DeviceSeeds& seeds, const PathOptions& o) {
    // The dense state is about 13 bytes per (q, v) whatever the queries reach. Kept within 64 MB (was 2^26
    // states, about 870 MB: a batch's seed lists in one call could ask that where each set alone needed a
    // few MB; ARCH-R4 review). Past it the frontier operators run, whose memory follows what is reached.
    constexpr int64_t FUSED_STATE_BUDGET = (int64_t{64} << 20) / 13;
    if (o.exec.fuse == FuseKernels::OFF || !isMonotoneRule(o.rule) || seeds.numQueries == 0 ||
        seeds.numQueries > FUSED_STATE_BUDGET / std::max<int64_t>(g.numVertices(), 1)) {
        return false;
    }
    if (o.exec.fuse == FuseKernels::ON) {
        return true;
    }
    if (o.exec.maxExpandRows > 0 || o.exec.groupByVertex || o.exec.shareTimeSeries) {
        return false; // asked for the operators by name
    }
    // The dense state costs its fill once (13 bytes per (q, v)); each frontier row the plan would write
    // costs more than 100 bytes across expand, merge and gather. So it pays as soon as a query reads about
    // a tenth as many edges as there are vertices. The share of edges a query can use: from its own seed.
    const TcsrView c = g.get(o.dir).view();
    const int32_t* sv = seeds.v.data();
    const int64_t* st = seeds.tau.data();
    const int64_t* deadline = seeds.param("deadline");
    const TimeRule rule = o.rule;
    const bool strict = o.strict;
    const auto usable = thrust::transform_reduce(policy(), counting(), thrust::make_counting_iterator<int64_t>(seeds.numQueries),
        [=] __device__(int64_t q) -> int64_t {
            int64_t a = 0, b = 0;
            c.range(sv[q], timeRuleWindow(rule, strict, deadline ? deadline[q] : 0, st[q]), a, b);
            return b - a;
        },
        int64_t{0}, thrust::plus<int64_t>());
    const auto all = thrust::transform_reduce(policy(), counting(), thrust::make_counting_iterator<int64_t>(seeds.numQueries),
        [=] __device__(int64_t q) -> int64_t { return c.end(sv[q]) - c.begin(sv[q]); }, int64_t{0}, thrust::plus<int64_t>());
    if (usable == 0 || all == 0) {
        return false;
    }
    const double share = static_cast<double>(usable) / static_cast<double>(all);
    return static_cast<double>(g.numEdges()) * share * 8 >= static_cast<double>(g.numVertices());
}

std::vector<KernelTraffic> reachKernelTraffic(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o) {
    o.exec.fuse = FuseKernels::ON;
    if (!fusedApplies(g, seeds, o)) {
        throw RuntimeException("T_KERNEL_TRAFFIC: these queries do not run fused: queries x vertices is over 2^26.");
    }
    std::vector<KernelTraffic> out;
    std::vector<std::unique_ptr<cudf::table>> tables;
    for (const auto mode : {FuseKernels::OFF, FuseKernels::ON}) {
        detail::Traffic traffic;
        o.exec.fuse = mode;
        gpu::stream().sync();
        const auto start = std::chrono::steady_clock::now();
        TableResult r;
        {
            detail::TrafficScope scope(&traffic);
            r = tReach(g, seeds, o);
        }
        gpu::stream().sync();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        out.push_back(KernelTraffic{mode == FuseKernels::ON ? "fused" : "separate", traffic.read, traffic.written, r.table->num_rows(), r.stats.iterations, ms, true});
        tables.push_back(std::move(r.table));
    }
    // Same answers, row by row.
    bool same = tables[0]->num_rows() == tables[1]->num_rows();
    for (int c = 0; same && c < tables[0]->num_columns(); ++c) {
        auto eq = cudf::binary_operation(tables[0]->view().column(c), tables[1]->view().column(c), cudf::binary_operator::EQUAL,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), gpu::memoryResource());
        auto all = cudf::reduce(eq->view(), *cudf::make_all_aggregation<cudf::reduce_aggregation>(), cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(),
            gpu::memoryResource());
        same = tables[0]->num_rows() == 0 || static_cast<cudf::numeric_scalar<bool>&>(*all).value(gpu::stream());
    }
    for (auto& k : out) {
        k.sameResult = same;
    }
    return out;
}

} // namespace creekdb::temporal
