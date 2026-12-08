#include "temporal/period_functions.h"

#include <mutex>
#include <string>
#include <vector>

#include <thrust/pair.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/reshape.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>

#include "common/cudf_types.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/period_columns.cuh"
#include "temporal/period.h"

namespace creekdb::temporal {

using detail::checkLaunch;
using detail::deviceVector;
using detail::gridFor;
using detail::kBlock;
using detail::policy;
using detail::rawStream;
using namespace detail::periods;

namespace {

constexpr int64_t MICROS_PER_DAY = 86'400'000'000;

// ---- Kernels --------------------------------------------------------------------------------

__device__ bool evalPredicate(PeriodPredicate op, period_t p, period_t q) {
    const auto r = static_cast<uint8_t>(op);
    if (r <= static_cast<uint8_t>(PeriodPredicate::ALLEN_FINISHED_BY)) {
        return static_cast<uint8_t>(allenRelation(p, q)) == r;
    }
    switch (op) {
    case PeriodPredicate::OVERLAPS:
        return periodOverlaps(p, q);
    case PeriodPredicate::CONTAINS:
        return periodContains(p, q);
    case PeriodPredicate::PRECEDES:
        return periodPrecedes(p, q);
    case PeriodPredicate::SUCCEEDS:
        return periodSucceeds(p, q);
    case PeriodPredicate::IMMEDIATELY_PRECEDES:
        return periodImmediatelyPrecedes(p, q);
    case PeriodPredicate::IMMEDIATELY_SUCCEEDS:
        return periodImmediatelySucceeds(p, q);
    default:
        return periodEquals(p, q);
    }
}

__global__ void predicateKernel(PeriodPredicate op, PView p, PView q, const cudf::bitmask_type* pm,
    cudf::size_type pOff, const cudf::bitmask_type* qm, cudf::size_type qOff, int64_t n, bool* out, bool* valid) {
    const bool allen = static_cast<uint8_t>(op) <= static_cast<uint8_t>(PeriodPredicate::ALLEN_FINISHED_BY);
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        const period_t a = p.at(i), b = q.at(i);
        out[i] = evalPredicate(op, a, b);
        // P1: an Allen relation with an empty side is NULL (the SQL:2011 predicates are defined).
        const auto k = static_cast<cudf::size_type>(i);
        valid[i] = (!pm || cudf::bit_is_set(pm, pOff + k)) && (!qm || cudf::bit_is_set(qm, qOff + k)) &&
                   (!allen || (!isEmptyPeriod(a) && !isEmptyPeriod(b)));
    }
}

__device__ int64_t floorDiv(__int128 a, __int128 b) {
    __int128 q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) {
        --q;
    }
    return static_cast<int64_t>(q);
}

__device__ int64_t clamp128(__int128 x) {
    return x > INT64_MAX ? INT64_MAX : x < INT64_MIN ? INT64_MIN : static_cast<int64_t>(x);
}

// Civil calendar (proleptic Gregorian, UTC), H. Hinnant's algorithms.
__device__ int64_t daysFromCivil(int64_t y, int64_t m, int64_t d) {
    y -= m <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const int64_t yoe = y - era * 400;
    const int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

__device__ void civilFromDays(int64_t z, int64_t& y, int64_t& m) {
    z += 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const int64_t doe = z - era * 146097;
    const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const int64_t mp = (5 * doy + 2) / 153;
    m = mp + (mp < 10 ? 3 : -9);
    y = yoe + era * 400 + (m <= 2);
}

// Month index (y * 12 + m - 1) of a timestamp.
__device__ int64_t monthIndex(int64_t ts) {
    int64_t y = 0, m = 0;
    civilFromDays(floorDiv(ts, MICROS_PER_DAY), y, m);
    return y * 12 + (m - 1);
}

__device__ int64_t monthStart(int64_t index) {
    const int64_t y = floorDiv(index, 12);
    const int64_t m = index - y * 12 + 1;
    return clamp128(static_cast<__int128>(daysFromCivil(y, m, 1)) * MICROS_PER_DAY);
}

// Bucket [start, end) of ts for an interval of `months` months or `width` micros.
__device__ void bucketOf(int64_t ts, int64_t origin, int32_t months, int64_t width, int64_t& start,
    int64_t& end) {
    if (months > 0) {
        const int64_t o = monthIndex(origin);
        const int64_t k = floorDiv(static_cast<__int128>(monthIndex(ts)) - o, months);
        start = monthStart(o + k * months);
        end = monthStart(o + (k + 1) * months);
    } else {
        const int64_t k = floorDiv(static_cast<__int128>(ts) - origin, width);
        start = clamp128(static_cast<__int128>(origin) + static_cast<__int128>(k) * width);
        end = clamp128(static_cast<__int128>(start) + width);
    }
}

// Fixed length in micros, or -1 when the interval has months (error), -2 when not positive.
__device__ int64_t fixedMicros(const IView& v, int64_t i, bool requirePositive) {
    if (v.months[i] != 0) {
        return -1;
    }
    const __int128 x = static_cast<__int128>(v.days[i]) * MICROS_PER_DAY + v.micros[i];
    if (requirePositive && x <= 0) {
        return -2;
    }
    return clamp128(x);
}

} // namespace

// ---- Public functions -----------------------------------------------------------------------

std::unique_ptr<cudf::column> periodPredicate(PeriodPredicate op, cudf::column_view p,
    cudf::column_view q) {
    checkSizes({p, q});
    const int64_t n = p.size();
    auto out = deviceVector<bool>(n);
    auto valid = deviceVector<bool>(n);
    if (n) {
        predicateKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(op, periodView(p), periodView(q),
            p.nullable() ? p.null_mask() : nullptr, p.offset(), q.nullable() ? q.null_mask() : nullptr, q.offset(), n,
            out.data(), valid.data());
        checkLaunch();
    }
    auto mask = maskFromBools(valid);
    return fixedColumn(cudf::type_id::BOOL8, out.release(), static_cast<cudf::size_type>(n), std::move(mask));
}

namespace {

__constant__ char ALLEN_NAMES[] = "BEFORE" "MEETS" "OVERLAPS" "STARTS" "DURING" "FINISHES"
                                  "EQUALS" "AFTER" "MET_BY" "OVERLAPPED_BY" "STARTED_BY"
                                  "CONTAINS" "FINISHED_BY";
__constant__ int ALLEN_OFFSETS[14] = {0, 6, 11, 19, 25, 31, 39, 45, 50, 56, 69, 79, 87, 98};

__global__ void allenNameKernel(PView p, PView q, const cudf::bitmask_type* valid, int64_t n,
    const char* names, thrust::pair<const char*, cudf::size_type>* out) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        const auto r = static_cast<int>(allenRelation(p.at(i), q.at(i)));
        if (r >= 13 || (valid && !cudf::bit_is_set(valid, static_cast<cudf::size_type>(i)))) {
            out[i] = {nullptr, 0};
        } else {
            out[i] = {names + ALLEN_OFFSETS[r], ALLEN_OFFSETS[r + 1] - ALLEN_OFFSETS[r]};
        }
    }
}

} // namespace

std::unique_ptr<cudf::column> allenRelationName(cudf::column_view p, cudf::column_view q) {
    checkSizes({p, q});
    const int64_t n = p.size();
    auto mask = andMasks({p, q});
    // The names must live in global memory for the strings factory to read them.
    void* symbol = nullptr;
    GG_CUDA_CHECK(cudaGetSymbolAddress(&symbol, ALLEN_NAMES));
    const char* namesSymbol = static_cast<const char*>(symbol);
    rmm::device_uvector<thrust::pair<const char*, cudf::size_type>> pairs(n, gpu::stream(),
        gpu::memoryResource());
    if (n) {
        allenNameKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(periodView(p), periodView(q),
            mask.second ? static_cast<const cudf::bitmask_type*>(mask.first.data()) : nullptr, n,
            namesSymbol, pairs.data());
        checkLaunch();
    }
    return cudf::make_strings_column(
        cudf::device_span<thrust::pair<const char*, cudf::size_type> const>(pairs.data(), n),
        cudf::get_default_stream());
}

std::unique_ptr<cudf::column> periodContainsPoint(cudf::column_view p, cudf::column_view t) {
    checkSizes({p, t});
    const int64_t n = p.size();
    auto out = deviceVector<bool>(n);
    const PView pv = periodView(p);
    const int64_t* tv = int64Data(t);
    bool* o = out.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) { o[i] = periodContainsPoint(pv.at(i), tv[i]); });
    return fixedColumn(cudf::type_id::BOOL8, out.release(), static_cast<cudf::size_type>(n),
        andMasks({p, t}));
}

std::unique_ptr<cudf::column> makePeriods(cudf::column_view start, cudf::column_view end) {
    checkSizes({start, end});
    const int64_t n = start.size();
    auto s = deviceVector<int64_t>(n);
    auto e = deviceVector<int64_t>(n);
    const int64_t* sv = int64Data(start);
    const int64_t* ev = int64Data(end);
    const cudf::bitmask_type* sMask = start.nullable() ? start.null_mask() : nullptr;
    const cudf::bitmask_type* eMask = end.nullable() ? end.null_mask() : nullptr;
    const auto sOff = start.offset(), eOff = end.offset();
    int64_t* so = s.data();
    int64_t* eo = e.data();
    ErrorFlag bad;
    int32_t* flag = bad.get();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const auto ci = static_cast<cudf::size_type>(i);
            const bool startValid = !sMask || cudf::bit_is_set(sMask, sOff + ci);
            const bool endValid = !eMask || cudf::bit_is_set(eMask, eOff + ci);
            so[i] = sv[i];
            eo[i] = endValid ? ev[i] : PERIOD_POS_INF;
            if (startValid && so[i] > eo[i]) {
                *flag = 1;
            }
        });
    bad.raise("PERIOD: the start lies after the end");
    // NULL start = NULL period; NULL end = unbounded.
    auto mask = start.nullable() ? cudf::copy_bitmask(start, cudf::get_default_stream()) :
                                   rmm::device_buffer{};
    const auto nulls = start.null_count();
    return periodColumn(std::move(s), std::move(e), {std::move(mask), nulls});
}

// START of a period beginning at -infinity is NULL, symmetric to END (P4, P12).
std::unique_ptr<cudf::column> periodStart(cudf::column_view p) {
    const int64_t n = p.size();
    auto out = deviceVector<int64_t>(n);
    auto valid = deviceVector<bool>(n);
    const PView pv = periodView(p);
    const cudf::bitmask_type* pm = p.nullable() ? p.null_mask() : nullptr;
    const auto pOff = p.offset();
    int64_t* o = out.data();
    bool* va = valid.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const auto s = pv.at(i).start;
            o[i] = s;
            va[i] = s != PERIOD_NEG_INF &&
                    (!pm || cudf::bit_is_set(pm, pOff + static_cast<cudf::size_type>(i)));
        });
    auto mask = maskFromBools(valid);
    return fixedColumn(cudf::type_id::TIMESTAMP_MICROSECONDS, out.release(),
        static_cast<cudf::size_type>(n), std::move(mask));
}

// DURATION of an integer period as a number: NULL when a bound is infinite or the width does not
// fit (P10, P12).
std::unique_ptr<cudf::column> periodDurationUnits(cudf::column_view p) {
    const int64_t n = p.size();
    auto out = deviceVector<int64_t>(n);
    auto valid = deviceVector<bool>(n);
    const PView pv = periodView(p);
    const cudf::bitmask_type* pm = p.nullable() ? p.null_mask() : nullptr;
    const auto pOff = p.offset();
    int64_t* o = out.data();
    bool* va = valid.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const int64_t d = periodDuration(pv.at(i));
            o[i] = d;
            va[i] = d != PERIOD_POS_INF &&
                    (!pm || cudf::bit_is_set(pm, pOff + static_cast<cudf::size_type>(i)));
        });
    auto mask = maskFromBools(valid);
    return fixedColumn(cudf::type_id::INT64, out.release(), static_cast<cudf::size_type>(n), std::move(mask));
}

std::unique_ptr<cudf::column> periodEnd(cudf::column_view p) {
    const int64_t n = p.size();
    auto out = deviceVector<int64_t>(n);
    auto valid = deviceVector<bool>(n);
    const PView pv = periodView(p);
    const cudf::bitmask_type* pm = p.nullable() ? p.null_mask() : nullptr;
    const auto pOff = p.offset();
    int64_t* o = out.data();
    bool* va = valid.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const auto e = pv.at(i).end;
            o[i] = e;
            va[i] = e != PERIOD_POS_INF &&
                    (!pm || cudf::bit_is_set(pm, pOff + static_cast<cudf::size_type>(i)));
        });
    auto mask = maskFromBools(valid);
    return fixedColumn(cudf::type_id::TIMESTAMP_MICROSECONDS, out.release(),
        static_cast<cudf::size_type>(n), std::move(mask));
}

std::unique_ptr<cudf::column> periodDuration(cudf::column_view p) {
    const auto n = static_cast<cudf::size_type>(p.size());
    auto months = deviceVector<int32_t>(n);
    auto days = deviceVector<int32_t>(n);
    auto micros = deviceVector<int64_t>(n);
    auto valid = deviceVector<bool>(n);
    const PView pv = periodView(p);
    const cudf::bitmask_type* pm = p.nullable() ? p.null_mask() : nullptr;
    const auto pOff = p.offset();
    int32_t* mo = months.data();
    int32_t* da = days.data();
    int64_t* mi = micros.data();
    bool* va = valid.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const period_t x = pv.at(i);
            const int64_t d = periodDuration(x);
            va[i] = d != PERIOD_POS_INF &&
                    (!pm || cudf::bit_is_set(pm, pOff + static_cast<cudf::size_type>(i)));
            mo[i] = 0;
            const int64_t dd = d / MICROS_PER_DAY;
            da[i] = static_cast<int32_t>(dd);
            mi[i] = d - dd * MICROS_PER_DAY;
        });
    auto mask = maskFromBools(valid);
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(fixedColumn(cudf::type_id::INT32, months.release(), n, {}));
    children.push_back(fixedColumn(cudf::type_id::INT32, days.release(), n, {}));
    children.push_back(fixedColumn(cudf::type_id::DURATION_MICROSECONDS, micros.release(), n, {}));
    return cudf::make_structs_column(n, std::move(children), mask.second, std::move(mask.first),
        cudf::get_default_stream());
}

std::unique_ptr<cudf::column> periodIsEmpty(cudf::column_view p) {
    const int64_t n = p.size();
    auto out = deviceVector<bool>(n);
    const PView pv = periodView(p);
    bool* o = out.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) { o[i] = isEmptyPeriod(pv.at(i)); });
    return fixedColumn(cudf::type_id::BOOL8, out.release(), static_cast<cudf::size_type>(n),
        andMasks({p}));
}

std::unique_ptr<cudf::column> periodLength(LengthPredicate op, cudf::column_view p,
    cudf::column_view length) {
    checkSizes({p, length});
    const int64_t n = p.size();
    auto out = deviceVector<bool>(n);
    const PView pv = periodView(p);
    const bool isInterval = length.type().id() == cudf::type_id::STRUCT;
    const IView iv = isInterval ? intervalView(length) : IView{};
    const int64_t* lv = isInterval ? nullptr : int64Data(length);
    bool* o = out.data();
    ErrorFlag bad;
    int32_t* flag = bad.get();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            int64_t len = lv ? lv[i] : fixedMicros(iv, i, false);
            if (!lv && iv.months[i] != 0) {
                *flag = 1;
                len = 0;
            }
            const period_t x = pv.at(i);
            o[i] = op == LengthPredicate::AT_LEAST     ? periodLengthAtLeast(x, len) :
                   op == LengthPredicate::SHORTER_THAN ? periodShorterThan(x, len) :
                                                         periodLongerThan(x, len);
        });
    bad.raise("period length: an interval with months has no fixed length");
    return fixedColumn(cudf::type_id::BOOL8, out.release(), static_cast<cudf::size_type>(n),
        andMasks({p, length}));
}

std::unique_ptr<cudf::column> periodIntersect(cudf::column_view p, cudf::column_view q) {
    checkSizes({p, q});
    const int64_t n = p.size();
    auto s = deviceVector<int64_t>(n);
    auto e = deviceVector<int64_t>(n);
    auto valid = deviceVector<bool>(n);
    const PView pv = periodView(p), qv = periodView(q);
    auto inMask = andMasks({p, q});
    const auto* m = inMask.second ? static_cast<const cudf::bitmask_type*>(inMask.first.data()) : nullptr;
    int64_t* so = s.data();
    int64_t* eo = e.data();
    bool* va = valid.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            period_t r{};
            const bool nonEmpty = periodIntersect(pv.at(i), qv.at(i), r);
            so[i] = r.start;
            eo[i] = r.end;
            va[i] = nonEmpty && (!m || cudf::bit_is_set(m, static_cast<cudf::size_type>(i)));
        });
    auto mask = maskFromBools(valid);
    return periodColumn(std::move(s), std::move(e), std::move(mask));
}

std::unique_ptr<cudf::column> periodSpan(cudf::column_view p, cudf::column_view q) {
    checkSizes({p, q});
    const int64_t n = p.size();
    auto s = deviceVector<int64_t>(n);
    auto e = deviceVector<int64_t>(n);
    const PView pv = periodView(p), qv = periodView(q);
    int64_t* so = s.data();
    int64_t* eo = e.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const period_t r = periodSpan(pv.at(i), qv.at(i));
            so[i] = r.start;
            eo[i] = r.end;
        });
    return periodColumn(std::move(s), std::move(e), andMasks({p, q}));
}

namespace {

// Two passes: count the periods of each row, then write them.
template<typename F>
std::unique_ptr<cudf::column> periodListOf(cudf::column_view p, cudf::column_view q, F op) {
    checkSizes({p, q});
    const int64_t n = p.size();
    const PView pv = periodView(p), qv = periodView(q);
    auto counts = deviceVector<int32_t>(n + 1);
    int32_t* c = counts.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            period_t out[2];
            c[i] = op(pv.at(i), qv.at(i), out);
        });
    auto offsets = deviceVector<int32_t>(n + 1);
    thrust::exclusive_scan(policy(), counts.begin(), counts.begin() + n + 1, offsets.begin());
    // counts[n] is uninitialised; offsets[n] = offsets[n - 1] + counts[n - 1] is all we use.
    const int32_t total = n ? detail::readValue(offsets.data() + n) : 0;
    auto s = deviceVector<int64_t>(total);
    auto e = deviceVector<int64_t>(total);
    const int32_t* off = offsets.data();
    int64_t* so = s.data();
    int64_t* eo = e.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            period_t out[2];
            const int k = op(pv.at(i), qv.at(i), out);
            for (int j = 0; j < k; ++j) {
                so[off[i] + j] = out[j].start;
                eo[off[i] + j] = out[j].end;
            }
        });
    return periodListColumn(std::move(offsets), std::move(s), std::move(e), andMasks({p, q}));
}

struct MergeFn {
    __device__ int operator()(period_t p, period_t q, period_t* out) const {
        return periodMerge(p, q, out);
    }
};
struct MinusFn {
    __device__ int operator()(period_t p, period_t q, period_t* out) const {
        return periodMinus(p, q, out);
    }
};

} // namespace

std::unique_ptr<cudf::column> periodMergeList(cudf::column_view p, cudf::column_view q) {
    return periodListOf(p, q, MergeFn{});
}

std::unique_ptr<cudf::column> periodMinusList(cudf::column_view p, cudf::column_view q) {
    return periodListOf(p, q, MinusFn{});
}

// ABS of an INTERVAL (TQ-13: abs(e1.ts - e2.ts) <= d): the sign is that of months as 30 days + days
// + micros; a negative interval has all three parts negated.
std::unique_ptr<cudf::column> intervalAbs(cudf::column_view i) {
    const auto n = i.size();
    const IView v = intervalView(i);
    auto mo = deviceVector<int32_t>(n);
    auto da = deviceVector<int32_t>(n);
    auto mi = deviceVector<int64_t>(n);
    int32_t* mp = mo.data();
    int32_t* dp = da.data();
    int64_t* up = mi.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n, [=] __device__(int64_t k) {
        const __int128 total = (static_cast<__int128>(v.months[k]) * 30 + v.days[k]) * MICROS_PER_DAY + v.micros[k];
        const int sign = total < 0 ? -1 : 1;
        mp[k] = sign * v.months[k];
        dp[k] = sign * v.days[k];
        up[k] = sign * v.micros[k];
    });
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(fixedColumn(cudf::type_id::INT32, mo.release(), n, {}));
    children.push_back(fixedColumn(cudf::type_id::INT32, da.release(), n, {}));
    children.push_back(fixedColumn(cudf::type_id::DURATION_MICROSECONDS, mi.release(), n, {}));
    auto mask = andMasks({i});
    return cudf::make_structs_column(n, std::move(children), mask.second, std::move(mask.first),
        cudf::get_default_stream());
}

// ---- TT-08 ----------------------------------------------------------------------------------

std::unique_ptr<cudf::column> integerBucket(cudf::column_view width, cudf::column_view ts) {
    checkSizes({width, ts});
    const int64_t n = ts.size();
    const int64_t* wv = width.head<int64_t>() + width.offset();
    const int64_t* tv = ts.head<int64_t>() + ts.offset();
    auto out = deviceVector<int64_t>(n);
    int64_t* o = out.data();
    ErrorFlag bad;
    int32_t* flag = bad.get();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        if (wv[i] <= 0) {
            *flag = 1;
            o[i] = 0;
            return;
        }
        o[i] = floorDiv(tv[i], wv[i]) * wv[i];
    });
    bad.raise("TIME_BUCKET: the width must be positive");
    return fixedColumn(cudf::type_id::INT64, out.release(), static_cast<cudf::size_type>(n), andMasks({width, ts}));
}

std::unique_ptr<cudf::column> timeBucket(cudf::column_view interval, cudf::column_view ts,
    cudf::column_view origin) {
    checkSizes({interval, ts});
    const int64_t n = ts.size();
    const IView iv = intervalView(interval);
    const int64_t* tv = int64Data(ts);
    const int64_t* ov = origin.size() ? int64Data(origin) : nullptr;
    auto out = deviceVector<int64_t>(n);
    int64_t* o = out.data();
    ErrorFlag bad;
    int32_t* flag = bad.get();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const int32_t months = iv.months[i];
            int64_t width = 0;
            if (months < 0 || (months > 0 && (iv.days[i] != 0 || iv.micros[i] != 0))) {
                *flag = 1;
                o[i] = 0;
                return;
            }
            if (months == 0) {
                width = fixedMicros(iv, i, true);
                if (width < 0) {
                    *flag = 1;
                    o[i] = 0;
                    return;
                }
            }
            int64_t s = 0, e = 0;
            bucketOf(tv[i], ov ? ov[i] : 0, months, width, s, e);
            o[i] = s;
        });
    bad.raise("TIME_BUCKET: the interval must be positive and either whole months or days and "
              "time, not both");
    std::vector<cudf::column_view> masked{interval, ts};
    if (origin.size()) {
        masked.push_back(origin);
    }
    return fixedColumn(cudf::type_id::TIMESTAMP_MICROSECONDS, out.release(),
        static_cast<cudf::size_type>(n), andMasks(masked));
}

std::unique_ptr<cudf::column> tumbleWindow(cudf::column_view ts, cudf::column_view size) {
    checkSizes({ts, size});
    const int64_t n = ts.size();
    const IView iv = intervalView(size);
    const int64_t* tv = int64Data(ts);
    auto s = deviceVector<int64_t>(n);
    auto e = deviceVector<int64_t>(n);
    int64_t* so = s.data();
    int64_t* eo = e.data();
    ErrorFlag bad;
    int32_t* flag = bad.get();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const int32_t months = iv.months[i];
            int64_t width = 0;
            so[i] = eo[i] = 0;
            if (months < 0 || (months > 0 && (iv.days[i] != 0 || iv.micros[i] != 0))) {
                *flag = 1;
                return;
            }
            if (months == 0 && (width = fixedMicros(iv, i, true)) < 0) {
                *flag = 1;
                return;
            }
            bucketOf(tv[i], 0, months, width, so[i], eo[i]);
        });
    bad.raise("TUMBLE_WINDOW: the size must be positive and either whole months or days and time");
    return periodColumn(std::move(s), std::move(e), andMasks({ts, size}));
}

std::unique_ptr<cudf::column> hopWindows(cudf::column_view ts, cudf::column_view size,
    cudf::column_view slide) {
    checkSizes({ts, size, slide});
    const int64_t n = ts.size();
    const IView sz = intervalView(size), sl = intervalView(slide);
    const int64_t* tv = int64Data(ts);
    auto counts = deviceVector<int32_t>(n + 1);
    int32_t* c = counts.data();
    ErrorFlag bad;
    int32_t* flag = bad.get();
    // Windows [k * slide, k * slide + size) containing t: k in (floor((t - size) / slide),
    // floor(t / slide)].
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const int64_t w = fixedMicros(sz, i, true), h = fixedMicros(sl, i, true);
            if (w < 0 || h < 0) {
                *flag = 1;
                c[i] = 0;
                return;
            }
            const int64_t hi = floorDiv(tv[i], h);
            const int64_t lo = floorDiv(static_cast<__int128>(tv[i]) - w, h) + 1;
            const int64_t k = hi - lo + 1;
            if (k > (int64_t{1} << 20)) {
                *flag = 1;
                c[i] = 0;
                return;
            }
            c[i] = static_cast<int32_t>(k > 0 ? k : 0);
        });
    bad.raise("HOP_WINDOWS: size and slide must be positive fixed-length intervals with at most "
              "2^20 windows per row");
    auto offsets = deviceVector<int32_t>(n + 1);
    thrust::exclusive_scan(policy(), counts.begin(), counts.begin() + n + 1, offsets.begin());
    const int32_t total = n ? detail::readValue(offsets.data() + n) : 0;
    auto s = deviceVector<int64_t>(total);
    auto e = deviceVector<int64_t>(total);
    const int32_t* off = offsets.data();
    int64_t* so = s.data();
    int64_t* eo = e.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            const int64_t w = fixedMicros(sz, i, true), h = fixedMicros(sl, i, true);
            if (w < 0 || h < 0) {
                return;
            }
            const int64_t lo = floorDiv(static_cast<__int128>(tv[i]) - w, h) + 1;
            for (int32_t j = 0; j < c[i]; ++j) {
                const __int128 start = static_cast<__int128>(lo + j) * h;
                so[off[i] + j] = clamp128(start);
                eo[off[i] + j] = clamp128(start + w);
            }
        });
    return periodListColumn(std::move(offsets), std::move(s), std::move(e), andMasks({ts, size, slide}));
}

// ---- Registration ---------------------------------------------------------------------------

namespace {

using Args = std::vector<::creekdb::Operand>;

cudf::column_view arg(Args& a, size_t i, const ExecContext& ctx) {
    return a[i].materialize(ctx.numRows);
}

ScalarFunction scalar(std::string name, std::vector<TypeID> params, TypeID result, ScalarExecFn fn,
    uint32_t flags = FN_DEFAULT) {
    ScalarFunction f;
    f.name = std::move(name);
    f.params = std::move(params);
    f.result = result;
    f.exec = std::move(fn);
    f.flags = flags;
    return f;
}

// The type of a period argument (a NULL literal has none yet: the default PERIOD).
LogicalType periodTypeOf(const ExprPtr& e) {
    return e->type.id() == TypeID::PERIOD ? e->type : LogicalType(TypeID::PERIOD);
}

ScalarFunction listScalar(std::string name, std::vector<TypeID> params, ScalarExecFn fn,
    uint32_t flags = FN_DEFAULT) {
    ScalarFunction f = scalar(std::move(name), params, TypeID::ANY, std::move(fn), flags);
    f.bind = [params](const std::vector<ExprPtr>& args) {
        BindResult r;
        for (size_t i = 0; i < params.size(); ++i) {
            r.argTypes.push_back(params[i] == TypeID::PERIOD ? periodTypeOf(args[i]) : LogicalType(params[i]));
        }
        r.resultType = LogicalType::list(params[0] == TypeID::PERIOD ? periodTypeOf(args[0]) : LogicalType(TypeID::PERIOD));
        return r;
    };
    return f;
}

// A bound as the period's point type (TT-01): the kernels work on the TIMESTAMP layout.
std::unique_ptr<cudf::column> asPoint(std::unique_ptr<cudf::column> bound, const LogicalType& type) {
    if (type.id() == TypeID::TIMESTAMP) {
        return bound;
    }
    if (type.id() == TypeID::INT64) {
        return std::make_unique<cudf::column>(cudf::bit_cast(bound->view(), cudf::data_type{cudf::type_id::INT64}));
    }
    return cudf::cast(bound->view(), toCudfType(type));
}

// START / END: the result has the period's point type.
ScalarFunction boundScalar(std::string name, std::unique_ptr<cudf::column> (*fn)(cudf::column_view)) {
    ScalarFunction f = scalar(std::move(name), {TypeID::PERIOD}, TypeID::ANY,
        [fn](Args& a, const ExecContext& c) { return asPoint(fn(arg(a, 0, c)), c.resultType()); });
    f.bind = [](const std::vector<ExprPtr>& a) {
        const auto t = periodTypeOf(a[0]);
        return BindResult{{t}, LogicalType(t.pointType()), nullptr};
    };
    return f;
}

// DURATION: INTERVAL, except that integer periods have no unit: INT64, end - start (NULL unbounded).
ScalarFunction durationScalar(std::string name) {
    ScalarFunction f = scalar(std::move(name), {TypeID::PERIOD}, TypeID::ANY,
        [](Args& a, const ExecContext& c) -> std::unique_ptr<cudf::column> {
            if (c.resultType().id() != TypeID::INT64) {
                return periodDuration(arg(a, 0, c));
            }
            return periodDurationUnits(arg(a, 0, c)); // W7: NULL at an infinite bound, no wrap
        });
    f.bind = [](const std::vector<ExprPtr>& a) {
        const auto t = periodTypeOf(a[0]);
        return BindResult{{t}, t.pointType() == TypeID::INT64 ? LogicalType(TypeID::INT64) : LogicalType(TypeID::INTERVAL),
            nullptr};
    };
    return f;
}

// INTERSECT, SPAN: the result is a period of the first argument's kind.
ScalarFunction periodResultScalar(std::string name, ScalarExecFn fn) {
    ScalarFunction f = scalar(std::move(name), {TypeID::PERIOD, TypeID::PERIOD}, TypeID::ANY, std::move(fn));
    f.bind = [](const std::vector<ExprPtr>& a) {
        const auto t = periodTypeOf(a[0]);
        return BindResult{{t, periodTypeOf(a[1])}, t, nullptr};
    };
    return f;
}

void registerAll(FunctionRegistry& r) {
    using T = TypeID;
    r.addScalar(scalar("ABS", {T::INTERVAL}, T::INTERVAL,
        [](Args& a, const ExecContext& c) { return intervalAbs(arg(a, 0, c)); }));
    // TT-10: one value per statement (EvalContext::queryTimestamp, set once per execution).
    r.addAlias("NOW", "CURRENT_TIMESTAMP");
    // TT-01: bounds are TIMESTAMP (dates become midnight), or raw integers.
    for (auto bound : {T::TIMESTAMP, T::INT64, T::DATE}) {
        auto f = scalar("PERIOD", {bound, bound}, T::ANY,
            [](Args& a, const ExecContext& c) { return makePeriods(arg(a, 0, c), arg(a, 1, c)); },
            FN_SPECIAL_NULLS | FN_MAY_THROW);
        f.bind = [bound](const std::vector<ExprPtr>&) {
            const LogicalType layout(bound == T::DATE ? T::TIMESTAMP : bound);
            return BindResult{{layout, layout}, LogicalType::period(bound), nullptr};
        };
        r.addScalar(std::move(f));
    }
    // TT-02
    r.addScalar(boundScalar("PERIOD_START", periodStart));
    r.addAlias("START", "PERIOD_START");
    r.addScalar(boundScalar("PERIOD_END", periodEnd));
    r.addAlias("END", "PERIOD_END");
    r.addScalar(durationScalar("PERIOD_DURATION"));
    // DURATION may already name the INTERVAL cast (an alias of TO_INTERVAL): then the PERIOD
    // overload joins that family, so DURATION(p) still resolves by argument type.
    const std::string durationTarget = r.canonicalName("DURATION");
    r.addScalar(durationScalar(durationTarget.empty() ? "DURATION" : durationTarget));
    r.addScalar(scalar("IS_EMPTY", {T::PERIOD}, T::BOOL,
        [](Args& a, const ExecContext& c) { return periodIsEmpty(arg(a, 0, c)); }));
    for (auto point : {T::TIMESTAMP, T::INT64}) {
        r.addScalar(scalar("CONTAINS_POINT", {T::PERIOD, point}, T::BOOL,
            [](Args& a, const ExecContext& c) { return periodContainsPoint(arg(a, 0, c), arg(a, 1, c)); }));
        r.addScalar(scalar("CONTAINS", {T::PERIOD, point}, T::BOOL,
            [](Args& a, const ExecContext& c) { return periodContainsPoint(arg(a, 0, c), arg(a, 1, c)); }));
    }
    // TT-03
    static const char* allen[] = {"BEFORE", "MEETS", "OVERLAPS", "STARTS", "DURING", "FINISHES",
        "EQUALS", "AFTER", "MET_BY", "OVERLAPPED_BY", "STARTED_BY", "CONTAINS", "FINISHED_BY"};
    for (int i = 0; i < 13; ++i) {
        const auto op = static_cast<PeriodPredicate>(i);
        const std::string name = std::string("ALLEN_") + allen[i];
        r.addScalar(scalar(name, {T::PERIOD, T::PERIOD}, T::BOOL,
            [op](Args& a, const ExecContext& c) { return periodPredicate(op, arg(a, 0, c), arg(a, 1, c)); }));
        const std::string plain = allen[i];
        if (plain != "OVERLAPS" && plain != "CONTAINS" && plain != "EQUALS") {
            r.addAlias(plain, name);
        }
    }
    r.addScalar(scalar("ALLEN", {T::PERIOD, T::PERIOD}, T::STRING,
        [](Args& a, const ExecContext& c) { return allenRelationName(arg(a, 0, c), arg(a, 1, c)); }));
    // TT-04
    struct Sql {
        const char* name;
        PeriodPredicate op;
    };
    for (auto s : {Sql{"OVERLAPS", PeriodPredicate::OVERLAPS}, Sql{"CONTAINS", PeriodPredicate::CONTAINS},
             Sql{"PRECEDES", PeriodPredicate::PRECEDES}, Sql{"SUCCEEDS", PeriodPredicate::SUCCEEDS},
             Sql{"IMMEDIATELY_PRECEDES", PeriodPredicate::IMMEDIATELY_PRECEDES},
             Sql{"IMMEDIATELY_SUCCEEDS", PeriodPredicate::IMMEDIATELY_SUCCEEDS},
             Sql{"EQUALS", PeriodPredicate::EQUALS}}) {
        const auto op = s.op;
        r.addScalar(scalar(s.name, {T::PERIOD, T::PERIOD}, T::BOOL,
            [op](Args& a, const ExecContext& c) { return periodPredicate(op, arg(a, 0, c), arg(a, 1, c)); }));
    }
    struct Len {
        const char* name;
        LengthPredicate op;
    };
    for (auto l : {Len{"LENGTH_AT_LEAST", LengthPredicate::AT_LEAST},
             Len{"SHORTER_THAN", LengthPredicate::SHORTER_THAN},
             Len{"LONGER_THAN", LengthPredicate::LONGER_THAN}}) {
        const auto op = l.op;
        for (auto len : {T::INTERVAL, T::INT64}) {
            r.addScalar(scalar(l.name, {T::PERIOD, len}, T::BOOL,
                [op](Args& a, const ExecContext& c) { return periodLength(op, arg(a, 0, c), arg(a, 1, c)); },
                FN_MAY_THROW));
        }
    }
    // TT-05
    r.addScalar(periodResultScalar("PERIOD_INTERSECT",
        [](Args& a, const ExecContext& c) { return periodIntersect(arg(a, 0, c), arg(a, 1, c)); }));
    r.addAlias("INTERSECT", "PERIOD_INTERSECT");
    r.addScalar(periodResultScalar("PERIOD_SPAN",
        [](Args& a, const ExecContext& c) { return periodSpan(arg(a, 0, c), arg(a, 1, c)); }));
    r.addAlias("SPAN", "PERIOD_SPAN");
    r.addScalar(listScalar("PERIOD_MERGE", {T::PERIOD, T::PERIOD},
        [](Args& a, const ExecContext& c) { return periodMergeList(arg(a, 0, c), arg(a, 1, c)); }));
    r.addAlias("MERGE", "PERIOD_MERGE");
    r.addScalar(listScalar("PERIOD_MINUS", {T::PERIOD, T::PERIOD},
        [](Args& a, const ExecContext& c) { return periodMinusList(arg(a, 0, c), arg(a, 1, c)); }));
    r.addAlias("MINUS", "PERIOD_MINUS");
    // TT-08
    r.addScalar(scalar("TIME_BUCKET", {T::INTERVAL, T::TIMESTAMP}, T::TIMESTAMP,
        [](Args& a, const ExecContext& c) { return timeBucket(arg(a, 0, c), arg(a, 1, c), {}); },
        FN_MAY_THROW));
    r.addScalar(scalar("TIME_BUCKET", {T::INTERVAL, T::TIMESTAMP, T::TIMESTAMP}, T::TIMESTAMP,
        [](Args& a, const ExecContext& c) {
            return timeBucket(arg(a, 0, c), arg(a, 1, c), arg(a, 2, c));
        },
        FN_MAY_THROW));
    // TA-05: integer times: buckets of a width, from 0.
    r.addScalar(scalar("TIME_BUCKET", {T::INT64, T::INT64}, T::INT64,
        [](Args& a, const ExecContext& c) { return integerBucket(arg(a, 0, c), arg(a, 1, c)); }, FN_MAY_THROW));
    r.addScalar(scalar("TUMBLE_WINDOW", {T::TIMESTAMP, T::INTERVAL}, T::PERIOD,
        [](Args& a, const ExecContext& c) { return tumbleWindow(arg(a, 0, c), arg(a, 1, c)); },
        FN_MAY_THROW));
    r.addScalar(listScalar("HOP_WINDOWS", {T::TIMESTAMP, T::INTERVAL, T::INTERVAL},
        [](Args& a, const ExecContext& c) {
            return hopWindows(arg(a, 0, c), arg(a, 1, c), arg(a, 2, c));
        },
        FN_MAY_THROW));
}

std::once_flag registered;

} // namespace

void registerPeriodFunctions() {
    std::call_once(registered, [] { registerAll(FunctionRegistry::instance()); });
}

namespace {
[[maybe_unused]] const bool periodFunctionsRegistered = [] {
    registerPeriodFunctions();
    return true;
}();
} // namespace

} // namespace creekdb::temporal
