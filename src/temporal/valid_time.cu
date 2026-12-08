#include "temporal/valid_time.h"

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/join.hpp>
#include <cudf/sorting.hpp>

#include "temporal/detail/period_columns.cuh"
#include "temporal/period_functions.h"
#include "temporal/time_rule.h"

namespace creekdb::temporal {

using detail::checkLaunch;
using detail::deviceVector;
using detail::gridFor;
using detail::kBlock;
using detail::policy;
using detail::rawStream;
using namespace detail::periods;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

// Whether row i of a nullable column is valid.
struct Validity {
    const cudf::bitmask_type* mask = nullptr;
    cudf::size_type offset = 0;
    __device__ bool operator()(int64_t i) const {
        return !mask || cudf::bit_is_set(mask, offset + static_cast<cudf::size_type>(i));
    }
};

Validity validityOf(cudf::column_view c) {
    return Validity{c.nullable() ? c.null_mask() : nullptr, c.offset()};
}

std::unique_ptr<cudf::column> int64Out(rmm::device_uvector<int64_t> v, cudf::type_id type,
    std::pair<rmm::device_buffer, cudf::size_type> mask = {}) {
    const auto n = static_cast<cudf::size_type>(v.size());
    return fixedColumn(type, v.release(), n, std::move(mask));
}

std::unique_ptr<cudf::column> int32Out(rmm::device_uvector<int32_t> v) {
    const auto n = static_cast<cudf::size_type>(v.size());
    return fixedColumn(cudf::type_id::INT32, v.release(), n, {});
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

// Group id per row of a table sorted by keys (rows with equal keys adjacent).
rmm::device_uvector<int32_t> groupIds(cudf::table_view sortedKeys, cudf::size_type n,
    std::vector<cudf::size_type>* offsetsOut = nullptr) {
    std::vector<cudf::size_type> offsets{0, n};
    if (sortedKeys.num_columns() > 0 && n > 0) {
        cudf::groupby::groupby gb(sortedKeys, cudf::null_policy::INCLUDE, cudf::sorted::YES);
        offsets = gb.get_groups().offsets;
    }
    if (n == 0) {
        offsets = {0};
    }
    auto dOff = detail::toDevice(offsets.data(), offsets.size());
    auto ids = deviceVector<int32_t>(n);
    thrust::upper_bound(policy(), dOff.begin() + 1, dOff.end(), counting(), counting(n), ids.begin());
    if (offsetsOut) {
        *offsetsOut = std::move(offsets);
    }
    return ids;
}

// Rows of `keys` / `periods` with a non-NULL period, sorted by (keys, start): the permutation.
rmm::device_uvector<int64_t> sortedNonNull(cudf::table_view keys, cudf::column_view periods) {
    std::vector<cudf::column_view> cols(keys.begin(), keys.end());
    auto start = periodStart(periods);
    cols.push_back(start->view());
    auto order = cudf::sorted_order(cudf::table_view(cols));
    const auto* o = order->view().data<cudf::size_type>();
    const Validity valid = validityOf(periods);
    auto perm = deviceVector<int64_t>(order->size());
    auto rows = thrust::make_transform_iterator(counting(),
        [o] __device__(int64_t i) -> int64_t { return o[i]; });
    auto end = thrust::copy_if(policy(), rows, rows + order->size(), perm.begin(),
        [valid] __device__(int64_t r) { return valid(r); });
    perm.resize(end - perm.begin(), gpu::stream());
    return perm;
}

std::unique_ptr<cudf::table> gatherTable(cudf::table_view t, const rmm::device_uvector<int64_t>& rows) {
    auto map = deviceVector<int32_t>(rows.size());
    thrust::transform(policy(), rows.begin(), rows.end(), map.begin(),
        [] __device__(int64_t r) { return static_cast<int32_t>(r); });
    cudf::column_view mapView(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(map.size()), map.data(), nullptr, 0);
    auto out = cudf::gather(t, mapView);
    gpu::stream().sync();
    return out;
}

// Coalescing of rows already sorted by (group, start): runs of overlapping or meeting non-empty
// periods. Returns run heads (positions in the sorted order), run start / end, run group.
struct Runs {
    rmm::device_uvector<int64_t> head;
    rmm::device_uvector<int64_t> start;
    rmm::device_uvector<int64_t> end;
    rmm::device_uvector<int32_t> group;
};

Runs coalesceRuns(const int64_t* s, const int64_t* e, const int32_t* g, int64_t n) {
    // Non-empty positions only.
    auto pos = deviceVector<int64_t>(n);
    auto last = thrust::copy_if(policy(), counting(), counting(n), pos.begin(),
        [s, e] __device__(int64_t i) { return s[i] < e[i]; });
    pos.resize(last - pos.begin(), gpu::stream());
    const int64_t m = static_cast<int64_t>(pos.size());
    auto gs = detail::gather(g, pos);
    auto ss = detail::gather(s, pos);
    auto es = detail::gather(e, pos);
    // Largest end among earlier rows of the group.
    auto prevMax = deviceVector<int64_t>(m);
    thrust::exclusive_scan_by_key(policy(), gs.begin(), gs.end(), es.begin(), prevMax.begin(),
        INT64_MIN, thrust::equal_to<int32_t>(), thrust::maximum<int64_t>());
    auto newRun = deviceVector<int64_t>(m);
    const int32_t* gp = gs.data();
    const int64_t* sp = ss.data();
    const int64_t* pm = prevMax.data();
    thrust::transform(policy(), counting(), counting(m), newRun.begin(),
        [gp, sp, pm] __device__(int64_t i) -> int64_t {
            return i == 0 || gp[i] != gp[i - 1] || sp[i] > pm[i];
        });
    auto runId = deviceVector<int64_t>(m);
    thrust::inclusive_scan(policy(), newRun.begin(), newRun.end(), runId.begin());
    const int64_t runs = m ? detail::readValue(runId.data() + m - 1) : 0;
    Runs r{deviceVector<int64_t>(runs), deviceVector<int64_t>(runs), deviceVector<int64_t>(runs),
        deviceVector<int32_t>(runs)};
    auto keys = deviceVector<int64_t>(runs);
    thrust::reduce_by_key(policy(), runId.begin(), runId.end(), es.begin(), keys.begin(),
        r.end.begin(), thrust::equal_to<int64_t>(), thrust::maximum<int64_t>());
    const int64_t* nr = newRun.data();
    auto headIdx = deviceVector<int64_t>(runs);
    thrust::copy_if(policy(), counting(), counting(m), headIdx.begin(),
        [nr] __device__(int64_t i) { return nr[i] != 0; });
    r.start = detail::gather(ss.data(), headIdx);
    r.group = detail::gather(gs.data(), headIdx);
    r.head = detail::gather(pos.data(), headIdx);
    return r;
}

} // namespace

std::unique_ptr<cudf::column> effectiveRelPeriods(cudf::column_view relValid,
    cudf::column_view srcValid, cudf::column_view dstValid) {
    auto a = periodIntersect(relValid, srcValid);
    return periodIntersect(a->view(), dstValid);
}

std::unique_ptr<cudf::column> validAt(cudf::column_view periods, int64_t t) {
    const int64_t n = periods.size();
    auto out = deviceVector<bool>(n);
    const PView pv = periodView(periods);
    bool* o = out.data();
    thrust::for_each_n(policy(), counting(), n,
        [=] __device__(int64_t i) { o[i] = periodContainsPoint(pv.at(i), t); });
    return fixedColumn(cudf::type_id::BOOL8, out.release(), static_cast<cudf::size_type>(n),
        andMasks({periods}));
}

namespace {

__global__ void snapshotRangeKernel(PView p, Validity valid, const int64_t* sortedT, int64_t q,
    int64_t n, int64_t* lo, int64_t* cnt) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        if (!valid(i)) {
            lo[i] = 0;
            cnt[i] = 0;
            continue;
        }
        const period_t x = p.at(i);
        // [lower_bound(start), lower_bound(end)): start <= t < end.
        int64_t a = 0, b = q;
        while (a < b) {
            const int64_t m = a + (b - a) / 2;
            if (sortedT[m] < x.start) {
                a = m + 1;
            } else {
                b = m;
            }
        }
        int64_t c = a, d = q;
        while (c < d) {
            const int64_t m = c + (d - c) / 2;
            if (sortedT[m] < x.end) {
                c = m + 1;
            } else {
                d = m;
            }
        }
        lo[i] = a;
        cnt[i] = c > a ? c - a : 0;
    }
}

__global__ void snapshotFillKernel(const int64_t* lo, const int64_t* off, int64_t n,
    const int64_t* timePerm, int64_t total, int32_t* q, int64_t* row) {
    GG_TEMPORAL_GRID_STRIDE(j, total) {
        const int64_t i = rowOfOffsets(off, n, j);
        q[j] = static_cast<int32_t>(timePerm[lo[i] + (j - off[i])]);
        row[j] = i;
    }
}

} // namespace

std::unique_ptr<cudf::table> snapshotJoin(cudf::column_view periods, cudf::column_view times) {
    const int64_t n = periods.size();
    const int64_t q = times.size();
    if (times.null_count() > 0) {
        throw RuntimeException("snapshot times must not be NULL");
    }
    const int64_t* t = int64Data(times);
    auto timePerm = deviceVector<int64_t>(q);
    thrust::sequence(policy(), timePerm.begin(), timePerm.end());
    detail::stableSortPass<int64_t>(t, timePerm);
    auto sortedT = detail::gather(t, timePerm);
    auto lo = deviceVector<int64_t>(n);
    auto cnt = deviceVector<int64_t>(n);
    auto off = deviceVector<int64_t>(n + 1);
    if (n > 0) {
        snapshotRangeKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(periodView(periods),
            validityOf(periods), sortedT.data(), q, n, lo.data(), cnt.data());
        checkLaunch();
    }
    const int64_t total = detail::exclusiveScan(cnt.data(), off.data(), n);
    auto outQ = deviceVector<int32_t>(total);
    auto outRow = deviceVector<int64_t>(total);
    if (total > 0) {
        snapshotFillKernel<<<gridFor(total), kBlock, 0, rawStream()>>>(lo.data(), off.data(), n,
            timePerm.data(), total, outQ.data(), outRow.data());
        checkLaunch();
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(int32Out(std::move(outQ)));
    cols.push_back(int64Out(std::move(outRow), cudf::type_id::INT64));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> sequencedCount(cudf::column_view periods, cudf::column_view group,
    period_t window, int32_t numGroups) {
    const int64_t n = periods.size();
    if (group.size() != 0 && group.size() != n) {
        throw RuntimeException("sequencedCount: group and periods differ in length");
    }
    const PView pv = periodView(periods);
    const Validity valid = validityOf(periods);
    const int32_t* g = group.size() ? group.head<int32_t>() + group.offset() : nullptr;
    // Events (group, time, delta): +1 at the clipped start, -1 at the clipped end.
    auto eg = deviceVector<int32_t>(2 * n);
    auto et = deviceVector<int64_t>(2 * n);
    auto ed = deviceVector<int64_t>(2 * n);
    auto keep = deviceVector<uint8_t>(2 * n);
    int32_t* egp = eg.data();
    int64_t* etp = et.data();
    int64_t* edp = ed.data();
    uint8_t* kp = keep.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        period_t c{};
        const bool in = valid(i) && periodIntersect(pv.at(i), window, c);
        const int32_t gi = g ? g[i] : 0;
        egp[2 * i] = egp[2 * i + 1] = gi;
        etp[2 * i] = c.start;
        etp[2 * i + 1] = c.end;
        edp[2 * i] = 1;
        edp[2 * i + 1] = -1;
        kp[2 * i] = kp[2 * i + 1] = in;
    });
    auto evIdx = detail::keptPositions(keep);
    auto perm = std::move(evIdx);
    detail::stableSortPass<int64_t>(et.data(), perm);
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(eg.data()), perm);
    auto sg = detail::gather(eg.data(), perm);
    auto st = detail::gather(et.data(), perm);
    auto sd = detail::gather(ed.data(), perm);
    const int64_t m = static_cast<int64_t>(perm.size());
    // Distinct (group, time) change points with their summed delta.
    auto ug = deviceVector<int32_t>(m);
    auto ut = deviceVector<int64_t>(m);
    auto ud = deviceVector<int64_t>(m);
    auto keysIn = thrust::make_zip_iterator(sg.begin(), st.begin());
    auto keysOut = thrust::make_zip_iterator(ug.begin(), ut.begin());
    auto ends = thrust::reduce_by_key(policy(), keysIn, keysIn + m, sd.begin(), keysOut, ud.begin());
    const int64_t u = ends.second - ud.begin();
    // Value after each change point: running sum within the group.
    auto value = deviceVector<int64_t>(u);
    thrust::inclusive_scan_by_key(policy(), ug.begin(), ug.begin() + u, ud.begin(), value.begin());
    // Segments: one per change point, plus a leading zero segment per group and a full zero
    // segment per listed group without events. At most u + u + numGroups.
    const int64_t cap = 2 * u + numGroups;
    auto segG = deviceVector<int32_t>(cap);
    auto segS = deviceVector<int64_t>(cap);
    auto segE = deviceVector<int64_t>(cap);
    auto segV = deviceVector<int64_t>(cap);
    auto segKeep = deviceVector<uint8_t>(cap);
    thrust::fill(policy(), segKeep.begin(), segKeep.end(), uint8_t{0});
    const int32_t* ugp = ug.data();
    const int64_t* utp = ut.data();
    const int64_t* vp = value.data();
    int32_t* sgp = segG.data();
    int64_t* ssp = segS.data();
    int64_t* sep = segE.data();
    int64_t* svp = segV.data();
    uint8_t* skp = segKeep.data();
    thrust::for_each_n(policy(), counting(), u, [=] __device__(int64_t i) {
        const bool lastOfGroup = i + 1 == u || ugp[i + 1] != ugp[i];
        const int64_t next = lastOfGroup ? window.end : utp[i + 1];
        sgp[i] = ugp[i];
        ssp[i] = utp[i];
        sep[i] = next;
        svp[i] = vp[i];
        skp[i] = utp[i] < next;
        const bool firstOfGroup = i == 0 || ugp[i - 1] != ugp[i];
        sgp[u + i] = ugp[i];
        ssp[u + i] = window.start;
        sep[u + i] = utp[i];
        svp[u + i] = 0;
        skp[u + i] = firstOfGroup && window.start < utp[i];
    });
    if (numGroups > 0) {
        auto seen = deviceVector<uint8_t>(numGroups);
        thrust::fill(policy(), seen.begin(), seen.end(), uint8_t{0});
        uint8_t* sn = seen.data();
        thrust::for_each_n(policy(), counting(), u, [=] __device__(int64_t i) {
            if (ugp[i] >= 0 && ugp[i] < numGroups) {
                sn[ugp[i]] = 1;
            }
        });
        thrust::for_each_n(policy(), counting(), numGroups, [=] __device__(int64_t k) {
            sgp[2 * u + k] = static_cast<int32_t>(k);
            ssp[2 * u + k] = window.start;
            sep[2 * u + k] = window.end;
            svp[2 * u + k] = 0;
            skp[2 * u + k] = !sn[k] && window.start < window.end;
        });
    } else if (u == 0 && g == nullptr && window.start < window.end) {
        // One implicit group without events.
        auto one = deviceVector<uint8_t>(1);
        segG.resize(1, gpu::stream());
        thrust::fill(policy(), segG.begin(), segG.end(), 0);
        auto s1 = deviceVector<int64_t>(1), e1 = deviceVector<int64_t>(1), v1 = deviceVector<int64_t>(1);
        thrust::fill(policy(), s1.begin(), s1.end(), window.start);
        thrust::fill(policy(), e1.begin(), e1.end(), window.end);
        thrust::fill(policy(), v1.begin(), v1.end(), int64_t{0});
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(int32Out(std::move(segG)));
        cols.push_back(periodColumn(std::move(s1), std::move(e1), {}));
        cols.push_back(int64Out(std::move(v1), cudf::type_id::INT64));
        return std::make_unique<cudf::table>(std::move(cols));
    }
    // Sort the kept segments by (group, start) and merge equal neighbours.
    auto segPerm = detail::keptPositions(segKeep);
    detail::stableSortPass<int64_t>(segS.data(), segPerm);
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(segG.data()), segPerm);
    auto g2 = detail::gather(segG.data(), segPerm);
    auto s2 = detail::gather(segS.data(), segPerm);
    auto e2 = detail::gather(segE.data(), segPerm);
    auto v2 = detail::gather(segV.data(), segPerm);
    const int64_t k = static_cast<int64_t>(segPerm.size());
    auto head = deviceVector<uint8_t>(k);
    const int32_t* g2p = g2.data();
    const int64_t* s2p = s2.data();
    const int64_t* e2p = e2.data();
    const int64_t* v2p = v2.data();
    thrust::transform(policy(), counting(), counting(k), head.begin(),
        [=] __device__(int64_t i) -> uint8_t {
            return i == 0 || g2p[i] != g2p[i - 1] || v2p[i] != v2p[i - 1] || e2p[i - 1] != s2p[i];
        });
    auto heads = detail::keptPositions(head);
    const int64_t r = static_cast<int64_t>(heads.size());
    // End of a merged row = start of the next head in the group, or the end of its last piece.
    auto outS = detail::gather(s2.data(), heads);
    auto outG = detail::gather(g2.data(), heads);
    auto outV = detail::gather(v2.data(), heads);
    auto outE = deviceVector<int64_t>(r);
    const int64_t* hp = heads.data();
    int64_t* oe = outE.data();
    thrust::for_each_n(policy(), counting(), r, [=] __device__(int64_t i) {
        const int64_t lastPiece = (i + 1 < r ? hp[i + 1] : k) - 1;
        oe[i] = e2p[lastPiece];
    });
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(int32Out(std::move(outG)));
    cols.push_back(periodColumn(std::move(outS), std::move(outE), {}));
    cols.push_back(int64Out(std::move(outV), cudf::type_id::INT64));
    return std::make_unique<cudf::table>(std::move(cols));
}

namespace {

struct SortedPeriods {
    rmm::device_uvector<int64_t> perm; // input rows with a period, sorted by (keys, start)
    std::unique_ptr<cudf::table> keys; // keys of those rows, in that order
    rmm::device_uvector<int32_t> group;
    std::vector<cudf::size_type> offsets;
    rmm::device_uvector<int64_t> start, end;
};

SortedPeriods sortPeriods(cudf::table_view keys, cudf::column_view periods) {
    SortedPeriods s{sortedNonNull(keys, periods), nullptr, deviceVector<int32_t>(0), {},
        deviceVector<int64_t>(0), deviceVector<int64_t>(0)};
    s.keys = gatherTable(keys, s.perm);
    s.group = groupIds(s.keys->view(), static_cast<cudf::size_type>(s.perm.size()), &s.offsets);
    const PView pv = periodView(periods);
    const int64_t n = static_cast<int64_t>(s.perm.size());
    s.start = deviceVector<int64_t>(n);
    s.end = deviceVector<int64_t>(n);
    const int64_t* pp = s.perm.data();
    int64_t* sp = s.start.data();
    int64_t* ep = s.end.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        const period_t x = pv.at(pp[i]);
        sp[i] = x.start;
        ep[i] = x.end;
    });
    return s;
}

} // namespace

std::unique_ptr<cudf::table> coalesce(cudf::table_view keys, cudf::column_view periods) {
    auto s = sortPeriods(keys, periods);
    auto runs = coalesceRuns(s.start.data(), s.end.data(), s.group.data(),
        static_cast<int64_t>(s.perm.size()));
    auto outKeys = gatherTable(s.keys->view(), runs.head);
    auto cols = outKeys->release();
    cols.push_back(periodColumn(std::move(runs.start), std::move(runs.end), {}));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> periodAggregates(cudf::table_view keys, cudf::column_view periods) {
    auto s = sortPeriods(keys, periods);
    const int64_t n = static_cast<int64_t>(s.perm.size());
    const int64_t groups = static_cast<int64_t>(s.offsets.size()) - 1;
    auto runs = coalesceRuns(s.start.data(), s.end.data(), s.group.data(), n);
    const int64_t r = static_cast<int64_t>(runs.start.size());
    // Group heads of the input (for keys, MIN_START: rows are sorted by start within a group).
    auto dOff = detail::toDevice(s.offsets.data(), s.offsets.size());
    auto heads = deviceVector<int64_t>(groups);
    thrust::transform(policy(), dOff.begin(), dOff.begin() + groups, heads.begin(),
        [] __device__(cudf::size_type o) -> int64_t { return o; });
    auto outKeys = gatherTable(s.keys->view(), heads);
    // COALESCE_PERIODS: run lists per group.
    auto listOff = deviceVector<int32_t>(groups + 1);
    const int32_t* rg = runs.group.data();
    thrust::lower_bound(policy(), rg, rg + r, thrust::make_counting_iterator<int32_t>(0),
        thrust::make_counting_iterator<int32_t>(static_cast<int32_t>(groups + 1)), listOff.begin());
    // TOTAL_DURATION over the runs; MAX_END over the input; AVG over finite input periods.
    auto total = deviceVector<int64_t>(groups);
    auto totalValid = deviceVector<bool>(groups);
    auto maxEnd = deviceVector<int64_t>(groups);
    auto maxEndValid = deviceVector<bool>(groups);
    auto minStart = deviceVector<int64_t>(groups);
    auto minStartValid = deviceVector<bool>(groups);
    auto avg = deviceVector<double>(groups);
    auto avgValid = deviceVector<bool>(groups);
    const int32_t* lo = listOff.data();
    const int64_t* rs = runs.start.data();
    const int64_t* re = runs.end.data();
    const cudf::size_type* go = dOff.data();
    const int64_t* is = s.start.data();
    const int64_t* ie = s.end.data();
    int64_t* tp = total.data();
    bool* tv = totalValid.data();
    int64_t* mp = maxEnd.data();
    bool* mv = maxEndValid.data();
    int64_t* sp = minStart.data();
    bool* sv = minStartValid.data();
    double* ap = avg.data();
    bool* av = avgValid.data();
    thrust::for_each_n(policy(), counting(), groups, [=] __device__(int64_t k) {
        int64_t sum = 0;
        bool bounded = true;
        for (int32_t j = lo[k]; j < lo[k + 1]; ++j) {
            const int64_t d = periodDuration(period_t{rs[j], re[j]});
            bounded = bounded && d != PERIOD_POS_INF;
            sum = bounded ? saturatingAdd(sum, d) : sum;
        }
        tp[k] = sum;
        tv[k] = bounded && sum != INT64_MAX; // M15
        int64_t mx = INT64_MIN;
        double acc = 0;
        int64_t finite = 0;
        for (int64_t i = go[k]; i < go[k + 1]; ++i) {
            mx = ie[i] > mx ? ie[i] : mx;
            const int64_t d = periodDuration(period_t{is[i], ie[i]});
            if (d != PERIOD_POS_INF) {
                acc += static_cast<double>(d);
                ++finite;
            }
        }
        sp[k] = is[go[k]];
        sv[k] = sp[k] != PERIOD_NEG_INF; // M10
        mp[k] = mx;
        mv[k] = mx != PERIOD_POS_INF;
        ap[k] = finite ? acc / static_cast<double>(finite) : 0;
        av[k] = finite > 0;
    });
    auto cols = outKeys->release();
    cols.push_back(periodListColumn(std::move(listOff), std::move(runs.start), std::move(runs.end), {}));
    cols.push_back(int64Out(std::move(total), cudf::type_id::INT64, maskFromBools(totalValid)));
    cols.push_back(int64Out(std::move(minStart), cudf::type_id::TIMESTAMP_MICROSECONDS, maskFromBools(minStartValid)));
    cols.push_back(int64Out(std::move(maxEnd), cudf::type_id::TIMESTAMP_MICROSECONDS, maskFromBools(maxEndValid)));
    const auto ng = static_cast<cudf::size_type>(groups);
    cols.push_back(fixedColumn(cudf::type_id::FLOAT64, avg.release(), ng, maskFromBools(avgValid)));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> temporalDiff(cudf::column_view ids, cudf::column_view periods,
    int64_t t1, int64_t t2) {
    const int64_t n = periods.size();
    const PView pv = periodView(periods);
    const Validity valid = validityOf(periods);
    auto rowsAt = [&](int64_t t) {
        auto out = deviceVector<int64_t>(n);
        auto end = thrust::copy_if(policy(), counting(), counting(n), out.begin(),
            [=] __device__(int64_t i) { return valid(i) && periodContainsPoint(pv.at(i), t); });
        out.resize(end - out.begin(), gpu::stream());
        return out;
    };
    auto a = rowsAt(t1);
    auto b = rowsAt(t2);
    const int64_t* id = int64Data(ids);
    auto idsA = detail::gather(id, a);
    auto idsB = detail::gather(id, b);
    cudf::column_view va(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(idsA.size()),
        idsA.data(), nullptr, 0);
    cudf::column_view vb(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(idsB.size()),
        idsB.data(), nullptr, 0);
    auto [left, right] = cudf::full_join(cudf::table_view({va}), cudf::table_view({vb}));
    const int64_t m = static_cast<int64_t>(left->size());
    auto outId = deviceVector<int64_t>(m);
    auto before = deviceVector<int64_t>(m);
    auto after = deviceVector<int64_t>(m);
    auto diff = deviceVector<int32_t>(m);
    auto bValid = deviceVector<bool>(m);
    auto aValid = deviceVector<bool>(m);
    const cudf::size_type* lp = left->data();
    const cudf::size_type* rp = right->data();
    const int64_t* ap = a.data();
    const int64_t* bp = b.data();
    const int64_t* ia = idsA.data();
    const int64_t* ib = idsB.data();
    int64_t* oi = outId.data();
    int64_t* ob = before.data();
    int64_t* oa = after.data();
    int32_t* od = diff.data();
    bool* bv = bValid.data();
    bool* avd = aValid.data();
    thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) {
        const bool hasL = lp[i] != cudf::JoinNoMatch;
        const bool hasR = rp[i] != cudf::JoinNoMatch;
        oi[i] = hasL ? ia[lp[i]] : ib[rp[i]];
        ob[i] = hasL ? ap[lp[i]] : 0;
        oa[i] = hasR ? bp[rp[i]] : 0;
        bv[i] = hasL;
        avd[i] = hasR;
        od[i] = hasL && hasR ? 0 : hasR ? 1 : -1;
    });
    // Sort by id.
    auto perm = deviceVector<int64_t>(m);
    thrust::sequence(policy(), perm.begin(), perm.end());
    detail::stableSortPass<int64_t>(outId.data(), perm);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(int64Out(detail::gather(outId.data(), perm), cudf::type_id::INT64));
    auto gb = detail::gather(bValid.data(), perm);
    auto ga = detail::gather(aValid.data(), perm);
    cols.push_back(int64Out(detail::gather(before.data(), perm), cudf::type_id::INT64, maskFromBools(gb)));
    cols.push_back(int64Out(detail::gather(after.data(), perm), cudf::type_id::INT64, maskFromBools(ga)));
    cols.push_back(int32Out(detail::gather(diff.data(), perm)));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> bandJoin(cudf::column_view leftTimes, cudf::column_view rightTimes,
    int64_t delta) {
    if (delta < 0) {
        throw RuntimeException("band join: delta must not be negative");
    }
    const int64_t nl = leftTimes.size(), nr = rightTimes.size();
    const Validity rv = validityOf(rightTimes);
    const Validity lv = validityOf(leftTimes);
    // Right rows with a time, sorted by time.
    auto rightPos = deviceVector<int64_t>(nr);
    auto rEnd = thrust::copy_if(policy(), counting(), counting(nr), rightPos.begin(),
        [rv] __device__(int64_t i) { return rv(i); });
    rightPos.resize(rEnd - rightPos.begin(), gpu::stream());
    const int64_t* rt = int64Data(rightTimes);
    detail::stableSortPass<int64_t>(rt, rightPos);
    auto sortedR = detail::gather(rt, rightPos);
    const int64_t m = static_cast<int64_t>(sortedR.size());
    const int64_t* lt = int64Data(leftTimes);
    auto lo = deviceVector<int64_t>(nl);
    auto cnt = deviceVector<int64_t>(nl);
    auto off = deviceVector<int64_t>(nl + 1);
    const int64_t* sr = sortedR.data();
    int64_t* lop = lo.data();
    int64_t* cp = cnt.data();
    thrust::for_each_n(policy(), counting(), nl, [=] __device__(int64_t i) {
        if (!lv(i)) {
            lop[i] = 0;
            cp[i] = 0;
            return;
        }
        const int64_t from = saturatingSub(lt[i], delta), to = saturatingAdd(lt[i], delta);
        int64_t a = 0, b = m;
        while (a < b) {
            const int64_t mid = a + (b - a) / 2;
            if (sr[mid] < from) {
                a = mid + 1;
            } else {
                b = mid;
            }
        }
        int64_t c = a, d = m;
        while (c < d) {
            const int64_t mid = c + (d - c) / 2;
            if (sr[mid] <= to) {
                c = mid + 1;
            } else {
                d = mid;
            }
        }
        lop[i] = a;
        cp[i] = c - a;
    });
    const int64_t total = detail::exclusiveScan(cnt.data(), off.data(), nl);
    auto outL = deviceVector<int64_t>(total);
    auto outR = deviceVector<int64_t>(total);
    const int64_t* op = off.data();
    const int64_t* rp = rightPos.data();
    int64_t* ol = outL.data();
    int64_t* orr = outR.data();
    thrust::for_each_n(policy(), counting(), total, [=] __device__(int64_t j) {
        const int64_t i = rowOfOffsets(op, nl, j);
        ol[j] = i;
        orr[j] = rp[lop[i] + (j - op[i])];
    });
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(int64Out(std::move(outL), cudf::type_id::INT64));
    cols.push_back(int64Out(std::move(outR), cudf::type_id::INT64));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::column> sessionize(cudf::table_view keys, cudf::column_view ts, int64_t gap) {
    const auto n = ts.size();
    std::vector<cudf::column_view> cols(keys.begin(), keys.end());
    cols.push_back(ts);
    auto order = cudf::sorted_order(cudf::table_view(cols));
    const auto* o = order->view().data<cudf::size_type>();
    auto perm = deviceVector<int64_t>(n);
    thrust::transform(policy(), o, o + n, perm.begin(),
        [] __device__(cudf::size_type x) -> int64_t { return x; });
    auto sortedKeys = gatherTable(keys, perm);
    auto group = groupIds(sortedKeys->view(), n);
    const int64_t* t = int64Data(ts);
    auto st = detail::gather(t, perm);
    auto newSession = deviceVector<int64_t>(n);
    const int32_t* gp = group.data();
    const int64_t* sp = st.data();
    thrust::transform(policy(), counting(), counting(n), newSession.begin(),
        [=] __device__(int64_t i) -> int64_t {
            return i == 0 || gp[i] != gp[i - 1] ||
                   static_cast<__int128>(sp[i]) - sp[i - 1] > static_cast<__int128>(gap);
        });
    auto id = deviceVector<int64_t>(n);
    thrust::inclusive_scan(policy(), newSession.begin(), newSession.end(), id.begin());
    auto out = deviceVector<int64_t>(n);
    const int64_t* ip = id.data();
    const int64_t* pp = perm.data();
    int64_t* op = out.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) { op[pp[i]] = ip[i] - 1; });
    return int64Out(std::move(out), cudf::type_id::INT64);
}

} // namespace creekdb::temporal
