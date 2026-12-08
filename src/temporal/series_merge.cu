// TM-13 / PL-T13: QY-07 as one search over all its start times (the legality argument is in plan.h at
// mergedExpansionLegal).
//
// With the queries ordered by start time, the rows are (v, tau, hi): every query of rank <= hi can be
// at v by tau. Rows of a vertex form a staircase: tau up, hi up. A row expands only up to the next
// row's tau: a later edge reaches the same place with a larger hi from that next row. So a round reads
// an edge of a segment at most once however many queries are on the vertex.

#include <algorithm>
#include <numeric>

#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>

#include <cudf/table/table.hpp>

#include "creekdb/exception.h"
#include "temporal/detail/device.cuh"
#include "temporal/queries.h"
#include "temporal/table_functions.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
using detail::rawStream;

namespace {

auto counting() {
    return thrust::make_counting_iterator<int64_t>(0);
}

struct Stairs {
    rmm::device_uvector<int32_t> v;
    rmm::device_uvector<int64_t> tau;
    rmm::device_uvector<int32_t> hi;

    explicit Stairs(int64_t n) : v(deviceVector<int32_t>(n)), tau(deviceVector<int64_t>(n)), hi(deviceVector<int32_t>(n)) {}
    int64_t size() const { return static_cast<int64_t>(v.size()); }
};

Stairs gatherRows(const Stairs& s, const rmm::device_uvector<int64_t>& positions) {
    Stairs out(0);
    out.v = detail::gather(s.v.data(), positions);
    out.tau = detail::gather(s.tau.data(), positions);
    out.hi = detail::gather(s.hi.data(), positions);
    return out;
}

// The window of each row: the rule's, cut at the next row of the staircase on the same vertex.
__global__ void rangesKernel(TcsrView c, const int32_t* v, const int64_t* tau, const int32_t* hi, const int64_t* next, int64_t n,
    const int64_t* deadline, bool strict, int64_t* lo, int64_t* cnt) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        TimeWindow w = timeRuleWindow(TimeRule::DEADLINE, strict, deadline[hi[i]], tau[i]);
        if (next[i] != INT64_MAX) {
            const int64_t cut = strict ? next[i] : next[i] - 1;
            w.hi = w.hi < cut ? w.hi : cut;
        }
        int64_t a = 0, b = 0;
        c.range(v[i], w, a, b);
        lo[i] = a;
        cnt[i] = b - a;
    }
}

__global__ void expandKernel(TcsrView c, const int32_t* hi, const int64_t* lo, const int64_t* off, int64_t n, int64_t total, int32_t* ov,
    int64_t* otau, int32_t* ohi) {
    GG_TEMPORAL_GRID_STRIDE(j, total) {
        int64_t a = 0, b = n;
        while (b - a > 1) { // the row whose offset is the last at or below j
            const int64_t m = a + (b - a) / 2;
            if (off[m] <= j) {
                a = m;
            } else {
                b = m;
            }
        }
        const int64_t k = lo[a] + (j - off[a]);
        ov[j] = c.nbr[k];
        otau[j] = c.ts[k];
        ohi[j] = hi[a];
    }
}

// The rows of the staircase that a later rank needs: keeps (v, tau, hi) when no row of v with a smaller or
// equal tau has a larger or equal hi. Equal rows: the first, so those of `old` win over `fresh`.
struct Merged {
    Stairs all;
    rmm::device_uvector<int64_t> next; // tau of the next row on the vertex, INT64_MAX when last
    rmm::device_uvector<int64_t> freshPositions; // rows that came from `fresh`
};

Merged mergeStairs(const Stairs& old, const Stairs& fresh, int32_t numRanks, int32_t numVertices) {
    const int64_t na = old.size(), nf = fresh.size(), n = na + nf;
    Stairs both(n);
    {
        const int32_t* av = old.v.data();
        const int64_t* at = old.tau.data();
        const int32_t* ah = old.hi.data();
        const int32_t* fv = fresh.v.data();
        const int64_t* ft = fresh.tau.data();
        const int32_t* fh = fresh.hi.data();
        int32_t* ov = both.v.data();
        int64_t* ot = both.tau.data();
        int32_t* oh = both.hi.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            const bool first = i < na;
            ov[i] = first ? av[i] : fv[i - na];
            ot[i] = first ? at[i] : ft[i - na];
            oh[i] = first ? ah[i] : fh[i - na];
        });
    }
    auto perm = deviceVector<int64_t>(n);
    thrust::sequence(policy(), perm.begin(), perm.end());
    auto reversed = deviceVector<uint32_t>(n); // hi descending
    {
        const int32_t* h = both.hi.data();
        uint32_t* r = reversed.data();
        const int32_t top = numRanks - 1;
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) { r[i] = static_cast<uint32_t>(top - h[i]); });
    }
    detail::stableSortPass<uint32_t>(reversed.data(), perm, 0, detail::bitsFor(numRanks));
    detail::stableSortPass<int64_t>(both.tau.data(), perm);
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(both.v.data()), perm, 0, detail::bitsFor(numVertices));
    Stairs sorted = gatherRows(both, perm);
    // The largest hi so far on the vertex.
    auto most = deviceVector<int32_t>(n);
    thrust::inclusive_scan_by_key(policy(), sorted.v.begin(), sorted.v.end(), sorted.hi.begin(), most.begin(), thrust::equal_to<int32_t>(),
        thrust::maximum<int32_t>());
    auto keep = deviceVector<uint8_t>(n);
    auto keepFresh = deviceVector<uint8_t>(n);
    {
        const int32_t* v = sorted.v.data();
        const int32_t* h = sorted.hi.data();
        const int32_t* m = most.data();
        const int64_t* p = perm.data();
        uint8_t* k = keep.data();
        uint8_t* kf = keepFresh.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            const bool kept = i == 0 || v[i] != v[i - 1] || h[i] > m[i - 1];
            k[i] = kept;
            kf[i] = kept && p[i] >= na;
        });
    }
    auto kept = detail::keptPositions(keep);
    Merged out{gatherRows(sorted, kept), deviceVector<int64_t>(kept.size()), deviceVector<int64_t>(0)};
    const int64_t m = static_cast<int64_t>(kept.size());
    {
        const int32_t* v = out.all.v.data();
        const int64_t* t = out.all.tau.data();
        int64_t* nx = out.next.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) {
            nx[i] = i + 1 < m && v[i + 1] == v[i] ? t[i + 1] : INT64_MAX;
        });
    }
    // Positions in the kept rows of those from `fresh`.
    auto flags = deviceVector<uint8_t>(m);
    {
        const int64_t* kp = kept.data();
        const uint8_t* kf = keepFresh.data();
        uint8_t* f = flags.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) { f[i] = kf[kp[i]]; });
    }
    out.freshPositions = detail::keptPositions(flags);
    gpu::stream().sync();
    return out;
}

} // namespace

TableResult tReachSeriesMerged(const TemporalGraph& g, int32_t v, const std::vector<int64_t>& times, int64_t window, PathDirection dir,
    bool strict) {
    if (v < 0 || v >= g.numVertices()) {
        throw RuntimeException("T_REACH_SERIES: the vertex is not in the graph");
    }
    requireMergedExpansion(planReachSeries(dir, strict));
    const auto Q = static_cast<int64_t>(times.size());
    const auto R = static_cast<int32_t>(Q);
    const TcsrView c = g.get(dir).view();
    TableResult result;
    result.names = {"q", "count"};
    // Ranks: the queries by start time.
    auto hTimes = detail::toDevice(times.data(), times.size());
    auto order = deviceVector<int64_t>(Q);
    thrust::sequence(policy(), order.begin(), order.end());
    detail::stableSortPass<int64_t>(hTimes.data(), order);
    auto start = detail::gather(hTimes.data(), order);
    auto deadline = deviceVector<int64_t>(Q);
    {
        const int64_t* s = start.data();
        int64_t* d = deadline.data();
        const int64_t w = window;
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t i) { d[i] = saturatingAdd(s[i], w); });
    }
    // Seeds: one row per distinct start time, for all ranks up to its last one.
    auto last = deviceVector<uint8_t>(Q);
    {
        const int64_t* s = start.data();
        uint8_t* l = last.data();
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t i) { l[i] = i + 1 == Q || s[i + 1] != s[i]; });
    }
    auto seedRanks = detail::keptPositions(last);
    Stairs seeds(static_cast<int64_t>(seedRanks.size()));
    {
        const int64_t* sr = seedRanks.data();
        const int64_t* s = start.data();
        int32_t* ov = seeds.v.data();
        int64_t* ot = seeds.tau.data();
        int32_t* oh = seeds.hi.data();
        thrust::for_each_n(policy(), counting(), static_cast<int64_t>(seedRanks.size()), [=] __device__(int64_t i) {
            ov[i] = v;
            ot[i] = s[sr[i]];
            oh[i] = static_cast<int32_t>(sr[i]);
        });
    }
    Stairs a = std::move(seeds);
    auto next = deviceVector<int64_t>(a.size());
    {
        const int64_t* t = a.tau.data();
        const int64_t n = a.size();
        int64_t* nx = next.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) { nx[i] = i + 1 < n ? t[i + 1] : INT64_MAX; });
    }
    auto delta = deviceVector<int64_t>(a.size());
    thrust::sequence(policy(), delta.begin(), delta.end());
    ExecStats stats;
    while (!delta.is_empty()) {
        ++stats.iterations;
        // Expand this round's rows.
        const int64_t n = static_cast<int64_t>(delta.size());
        Stairs rows = gatherRows(a, delta);
        auto rowNext = detail::gather(next.data(), delta);
        auto lo = deviceVector<int64_t>(n), cnt = deviceVector<int64_t>(n), off = deviceVector<int64_t>(n + 1);
        rangesKernel<<<detail::gridFor(n), detail::kBlock, 0, rawStream()>>>(c, rows.v.data(), rows.tau.data(), rows.hi.data(), rowNext.data(), n,
            deadline.data(), strict, lo.data(), cnt.data());
        detail::checkLaunch();
        stats.segmentSearches += 2 * n;
        const int64_t total = detail::exclusiveScan(cnt.data(), off.data(), n);
        stats.expandedRows += total;
        if (total == 0) {
            break;
        }
        Stairs fresh(total);
        expandKernel<<<detail::gridFor(total), detail::kBlock, 0, rawStream()>>>(c, rows.hi.data(), lo.data(), off.data(), n, total, fresh.v.data(),
            fresh.tau.data(), fresh.hi.data());
        detail::checkLaunch();
        // Merge into the staircases: the rows that improved something for some query are next.
        Merged merged = mergeStairs(a, fresh, R, g.numVertices());
        a = std::move(merged.all);
        next = std::move(merged.next);
        delta = std::move(merged.freshPositions);
    }
    // A rank in (previous row's hi, row's hi] arrives at the row's tau, and counts the vertex when that is
    // within its deadline: deadlines rise with rank, so those ranks are one interval.
    auto diff = deviceVector<int64_t>(Q + 1);
    thrust::fill(policy(), diff.begin(), diff.end(), int64_t{0});
    {
        const int32_t* av = a.v.data();
        const int64_t* at = a.tau.data();
        const int32_t* ah = a.hi.data();
        const int64_t* d = deadline.data();
        int64_t* dp = diff.data();
        const int32_t seed = v;
        const int64_t numRanks = Q;
        thrust::for_each_n(policy(), counting(), a.size(), [=] __device__(int64_t i) {
            if (av[i] == seed) {
                return;
            }
            const int64_t previous = i > 0 && av[i - 1] == av[i] ? ah[i - 1] : -1;
            int64_t x = previous + 1, y = ah[i] + 1; // the first rank in [x, y) whose deadline is at or after tau
            while (x < y) {
                const int64_t m = x + (y - x) / 2;
                if (d[m] < at[i]) {
                    x = m + 1;
                } else {
                    y = m;
                }
            }
            const int64_t top = static_cast<int64_t>(ah[i]) + 1;
            if (x < top && x < numRanks) {
                atomicAdd(reinterpret_cast<unsigned long long*>(dp + x), 1ULL);
                atomicAdd(reinterpret_cast<unsigned long long*>(dp + top), static_cast<unsigned long long>(-1LL));
            }
        });
    }
    auto byRank = deviceVector<int64_t>(Q);
    if (Q > 0) {
        thrust::inclusive_scan(policy(), diff.begin(), diff.begin() + Q, byRank.begin());
    }
    // Back to query order; queries that reach nothing give no row (SPEC_DECISIONS T1).
    auto byQuery = deviceVector<int64_t>(Q);
    auto reached = deviceVector<uint8_t>(Q);
    {
        const int64_t* br = byRank.data();
        const int64_t* od = order.data();
        int64_t* bq = byQuery.data();
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t r) { bq[od[r]] = br[r]; });
        uint8_t* re = reached.data();
        const int64_t* b = byQuery.data();
        thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t q) { re[q] = b[q] > 0; });
    }
    auto rowsOut = detail::keptPositions(reached);
    const auto m = static_cast<cudf::size_type>(rowsOut.size());
    auto qOut = deviceVector<int32_t>(m);
    {
        const int64_t* p = rowsOut.data();
        int32_t* o = qOut.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) { o[i] = static_cast<int32_t>(p[i]); });
    }
    auto countOut = detail::gather(byQuery.data(), rowsOut);
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, m, qOut.release(), rmm::device_buffer{}, 0));
    cols.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, m, countOut.release(), rmm::device_buffer{}, 0));
    result.table = std::make_unique<cudf::table>(std::move(cols));
    result.stats = std::move(stats);
    return result;
}

} // namespace creekdb::temporal
