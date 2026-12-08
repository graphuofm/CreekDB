#include "temporal/interval_join.h"

#include <algorithm>

#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>

#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/bit.hpp>

#include "common/cudf_types.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/period_columns.cuh"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
using namespace detail::periods;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

// Non-NULL, non-empty periods with their row numbers, sorted by start (the sort is stable by row).
struct Side {
    rmm::device_uvector<int32_t> row;
    rmm::device_uvector<int64_t> start, end;
    int64_t size() const { return static_cast<int64_t>(row.size()); }
};

Side sideOf(cudf::column_view p) {
    const int64_t n = p.size();
    const PView pv = periodView(p);
    const cudf::bitmask_type* mask = p.nullable() ? p.null_mask() : nullptr;
    const auto off = p.offset();
    auto keep = deviceVector<uint8_t>(n);
    uint8_t* kp = keep.data();
    auto starts = deviceVector<int64_t>(n), ends = deviceVector<int64_t>(n);
    int64_t* sp = starts.data();
    int64_t* ep = ends.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        const period_t x = pv.at(i);
        sp[i] = x.start;
        ep[i] = x.end;
        kp[i] = (!mask || cudf::bit_is_set(mask, off + static_cast<cudf::size_type>(i))) && x.start < x.end;
    });
    auto pos = detail::keptPositions(keep);
    detail::stableSortPass<int64_t>(starts.data(), pos);
    auto row = deviceVector<int32_t>(pos.size());
    {
        const int64_t* pp = pos.data();
        int32_t* ro = row.data();
        thrust::for_each_n(policy(), counting(), static_cast<int64_t>(pos.size()),
            [=] __device__(int64_t i) { ro[i] = static_cast<int32_t>(pp[i]); });
    }
    return Side{std::move(row), detail::gather(starts.data(), pos), detail::gather(ends.data(), pos)};
}

struct Pairs {
    rmm::device_uvector<int32_t> left, right;
};

// The pairs become two columns of row numbers (audit W-1): checked before they are allocated, a cast afterwards
// would wrap around to a wrong size.
int64_t pairsInOneColumn(int64_t total) {
    return rowsInOneColumn(static_cast<uint64_t>(total), "the pairs of an interval join");
}

// Sort-scan ranges of the probe rows: candidates of probe i are build rows [lo[i], hi[i]).
struct Ranges {
    rmm::device_uvector<int64_t> lo, hi;
    int64_t comparisons = 0;
};

Ranges sortScanRanges(const Side& l, const Side& r) {
    const int64_t nl = l.size(), nr = r.size();
    auto maxEnd = deviceVector<int64_t>(nr);
    thrust::inclusive_scan(policy(), r.end.begin(), r.end.end(), maxEnd.begin(), thrust::maximum<int64_t>());
    auto lo = deviceVector<int64_t>(nl), hi = deviceVector<int64_t>(nl);
    // hi: first build start >= probe end; lo: first running maximum of the ends > probe start.
    thrust::lower_bound(policy(), r.start.begin(), r.start.end(), l.end.begin(), l.end.end(), hi.begin());
    thrust::upper_bound(policy(), maxEnd.begin(), maxEnd.end(), l.start.begin(), l.start.end(), lo.begin());
    auto count = deviceVector<int64_t>(nl);
    const int64_t* lp = lo.data();
    const int64_t* hp = hi.data();
    int64_t* cp = count.data();
    thrust::for_each_n(policy(), counting(), nl, [=] __device__(int64_t i) { cp[i] = hp[i] > lp[i] ? hp[i] - lp[i] : 0; });
    const int64_t total = thrust::reduce(policy(), count.begin(), count.end(), int64_t{0});
    return Ranges{std::move(lo), std::move(hi), total};
}

Pairs runSortScan(const Side& l, const Side& r, const Ranges& ranges) {
    const int64_t nl = l.size();
    const int64_t* lp = ranges.lo.data();
    const int64_t* hp = ranges.hi.data();
    const int64_t* lstart = l.start.data();
    const int64_t* rend = r.end.data();
    auto offsets = deviceVector<int64_t>(nl + 1);
    int64_t* off = offsets.data();
    thrust::for_each_n(policy(), counting(), nl + 1, [=] __device__(int64_t i) {
        int64_t c = 0;
        if (i < nl) {
            for (int64_t j = lp[i]; j < hp[i]; ++j) {
                c += rend[j] > lstart[i];
            }
        }
        off[i] = c;
    });
    thrust::exclusive_scan(policy(), offsets.begin(), offsets.end(), offsets.begin());
    const int64_t total = pairsInOneColumn(detail::readValue(off + nl));
    auto left = deviceVector<int32_t>(total), right = deviceVector<int32_t>(total);
    const int32_t* lr = l.row.data();
    const int32_t* rr = r.row.data();
    int32_t* lo2 = left.data();
    int32_t* ro2 = right.data();
    thrust::for_each_n(policy(), counting(), nl, [=] __device__(int64_t i) {
        int64_t at = off[i];
        for (int64_t j = lp[i]; j < hp[i]; ++j) {
            if (rend[j] > lstart[i]) {
                lo2[at] = lr[i];
                ro2[at] = rr[j];
                ++at;
            }
        }
    });
    return Pairs{std::move(left), std::move(right)};
}

// The time axis in buckets: width w from `origin`; unbounded ends stop at the last bucket.
struct Buckets {
    int64_t origin = 0, width = 1, count = 1;
    __device__ int64_t of(int64_t t) const {
        const __int128 b = (static_cast<__int128>(t) - origin) / width;
        return b < 0 ? 0 : b >= count ? count - 1 : static_cast<int64_t>(b);
    }
    // The last bucket a period ending at e (exclusive) touches.
    __device__ int64_t last(int64_t e) const { return e == INT64_MAX ? count - 1 : of(e - 1); }
};

Buckets chooseBuckets(const Side& l, const Side& r) {
    const int64_t n = l.size() + r.size();
    auto extent = [](const Side& s) {
        const int64_t* st = s.start.data();
        const int64_t* en = s.end.data();
        struct Out {
            int64_t lo, hi;
            double length;
        };
        const int64_t size = s.size();
        const int64_t lo = size ? detail::readValue(st) : INT64_MAX;
        // Finite ends: the largest end, and the total length of the bounded periods.
        auto clipped = deviceVector<int64_t>(size);
        auto lengths = deviceVector<double>(size);
        int64_t* cp = clipped.data();
        double* lp = lengths.data();
        thrust::for_each_n(policy(), counting(), size, [=] __device__(int64_t i) {
            cp[i] = en[i] == INT64_MAX ? st[i] : en[i];
            lp[i] = en[i] == INT64_MAX ? 0.0 : static_cast<double>(en[i]) - static_cast<double>(st[i]);
        });
        const int64_t hi = thrust::reduce(policy(), clipped.begin(), clipped.end(), INT64_MIN, thrust::maximum<int64_t>());
        const double length = thrust::reduce(policy(), lengths.begin(), lengths.end(), 0.0);
        return Out{lo, hi, length};
    };
    const auto a = extent(l), b = extent(r);
    Buckets out;
    out.origin = std::min(a.lo, b.lo);
    const int64_t end = std::max(a.hi, b.hi);
    const double span = static_cast<double>(end) - static_cast<double>(out.origin) + 1;
    const double meanLength = std::max(1.0, (a.length + b.length) / static_cast<double>(std::max<int64_t>(n, 1)));
    // Buckets about twice the average length, at most one per row.
    const double wanted = std::clamp(span / (2 * meanLength), 1.0, std::clamp(static_cast<double>(n), 1.0, 1048576.0));
    out.count = static_cast<int64_t>(wanted);
    out.width = std::max<int64_t>(1, static_cast<int64_t>(span / wanted) + 1);
    return out;
}

// Copies per bucket of one side: per bucket counts from a difference array.
rmm::device_uvector<int64_t> perBucket(const Side& s, const Buckets& b) {
    auto diff = deviceVector<int64_t>(b.count + 1);
    thrust::fill(policy(), diff.begin(), diff.end(), int64_t{0});
    const int64_t* st = s.start.data();
    const int64_t* en = s.end.data();
    int64_t* dp = diff.data();
    const Buckets bk = b;
    thrust::for_each_n(policy(), counting(), s.size(), [=] __device__(int64_t i) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&dp[bk.of(st[i])]), 1ULL);
        atomicAdd(reinterpret_cast<unsigned long long*>(&dp[bk.last(en[i]) + 1]), ~0ULL);
    });
    thrust::inclusive_scan(policy(), diff.begin(), diff.end(), diff.begin());
    return diff;
}

Pairs runBuckets(const Side& l, const Side& r, const Buckets& b) {
    // The build side, per bucket: sorted by (bucket, position).
    const int64_t nr = r.size();
    auto rFirst = deviceVector<int64_t>(nr + 1);
    {
        const int64_t* st = r.start.data();
        const int64_t* en = r.end.data();
        int64_t* cp = rFirst.data();
        const Buckets bk = b;
        thrust::for_each_n(policy(), counting(), nr + 1, [=] __device__(int64_t i) {
            cp[i] = i < nr ? bk.last(en[i]) - bk.of(st[i]) + 1 : 0;
        });
    }
    thrust::exclusive_scan(policy(), rFirst.begin(), rFirst.end(), rFirst.begin());
    const int64_t copies = detail::readValue(rFirst.data() + nr);
    auto cb = deviceVector<int64_t>(copies);
    auto ci = deviceVector<int32_t>(copies);
    {
        const int64_t* st = r.start.data();
        const int64_t* fp = rFirst.data();
        int64_t* bo = cb.data();
        int32_t* io = ci.data();
        const Buckets bk = b;
        thrust::for_each_n(policy(), counting(), nr, [=] __device__(int64_t i) {
            for (int64_t j = fp[i]; j < fp[i + 1]; ++j) {
                bo[j] = bk.of(st[i]) + (j - fp[i]);
                io[j] = static_cast<int32_t>(i);
            }
        });
    }
    auto perm = deviceVector<int64_t>(copies);
    thrust::sequence(policy(), perm.begin(), perm.end());
    detail::stableSortPass<int64_t>(cb.data(), perm);
    auto sortedIdx = detail::gather(ci.data(), perm);
    auto sortedBucket = detail::gather(cb.data(), perm);
    auto bucketStart = deviceVector<int64_t>(b.count + 1);
    thrust::lower_bound(policy(), sortedBucket.begin(), sortedBucket.end(), counting(0), counting(b.count + 1), bucketStart.begin());
    // Probe: two passes over the buckets of each left row.
    const int64_t nl = l.size();
    const int64_t* ls = l.start.data();
    const int64_t* le = l.end.data();
    const int64_t* rs = r.start.data();
    const int64_t* re = r.end.data();
    const int32_t* si = sortedIdx.data();
    const int64_t* bs = bucketStart.data();
    const Buckets bk = b;
    auto offsets = deviceVector<int64_t>(nl + 1);
    int64_t* off = offsets.data();
    thrust::for_each_n(policy(), counting(), nl + 1, [=] __device__(int64_t i) {
        int64_t c = 0;
        if (i < nl) {
            const int64_t firstL = bk.of(ls[i]);
            for (int64_t k = firstL; k <= bk.last(le[i]); ++k) {
                for (int64_t j = bs[k]; j < bs[k + 1]; ++j) {
                    const int32_t x = si[j];
                    if (rs[x] < le[i] && ls[i] < re[x]) {
                        const int64_t firstR = bk.of(rs[x]);
                        c += k == (firstL > firstR ? firstL : firstR);
                    }
                }
            }
        }
        off[i] = c;
    });
    thrust::exclusive_scan(policy(), offsets.begin(), offsets.end(), offsets.begin());
    const int64_t total = pairsInOneColumn(detail::readValue(off + nl));
    auto left = deviceVector<int32_t>(total), right = deviceVector<int32_t>(total);
    const int32_t* lr = l.row.data();
    const int32_t* rr = r.row.data();
    int32_t* lo2 = left.data();
    int32_t* ro2 = right.data();
    thrust::for_each_n(policy(), counting(), nl, [=] __device__(int64_t i) {
        int64_t at = off[i];
        const int64_t firstL = bk.of(ls[i]);
        for (int64_t k = firstL; k <= bk.last(le[i]); ++k) {
            for (int64_t j = bs[k]; j < bs[k + 1]; ++j) {
                const int32_t x = si[j];
                if (rs[x] < le[i] && ls[i] < re[x]) {
                    const int64_t firstR = bk.of(rs[x]);
                    if (k == (firstL > firstR ? firstL : firstR)) {
                        lo2[at] = lr[i];
                        ro2[at] = rr[x];
                        ++at;
                    }
                }
            }
        }
    });
    return Pairs{std::move(left), std::move(right)};
}

} // namespace

IntervalJoinResult intervalJoin(cudf::column_view left, cudf::column_view right, std::optional<IntervalJoinAlgorithm> force) {
    Side l = sideOf(left), r = sideOf(right);
    IntervalJoinResult out;
    Pairs pairs{deviceVector<int32_t>(0), deviceVector<int32_t>(0)};
    if (l.size() > 0 && r.size() > 0) {
        auto ranges = sortScanRanges(l, r);
        const auto buckets = chooseBuckets(l, r);
        auto lc = perBucket(l, buckets), rc = perBucket(r, buckets);
        // Pairs compared by the bucket join: sum over buckets of left copies x right copies.
        auto product = deviceVector<double>(buckets.count);
        const int64_t* lp = lc.data();
        const int64_t* rp = rc.data();
        double* pp = product.data();
        thrust::for_each_n(policy(), counting(), buckets.count,
            [=] __device__(int64_t k) { pp[k] = static_cast<double>(lp[k]) * static_cast<double>(rp[k]); });
        const double bucketWork = thrust::reduce(policy(), product.begin(), product.end(), 0.0);
        out.sortScanComparisons = ranges.comparisons;
        out.bucketComparisons = static_cast<int64_t>(bucketWork);
        out.buckets = buckets.count;
        const auto algorithm = force ? *force : (bucketWork < static_cast<double>(ranges.comparisons) ? IntervalJoinAlgorithm::BUCKET : IntervalJoinAlgorithm::SORT_SCAN);
        out.used = algorithm;
        out.comparisons = algorithm == IntervalJoinAlgorithm::BUCKET ? out.bucketComparisons : out.sortScanComparisons;
        pairs = algorithm == IntervalJoinAlgorithm::BUCKET ? runBuckets(l, r, buckets) : runSortScan(l, r, ranges);
    }
    gpu::stream().sync();
    const auto n = rowsInOneColumn(pairs.left.size(), "the pairs of an interval join");
    out.left = fixedColumn(cudf::type_id::INT32, pairs.left.release(), n, {});
    out.right = fixedColumn(cudf::type_id::INT32, pairs.right.release(), n, {});
    return out;
}

IntervalJoin::IntervalJoin(processor::OperatorPtr left, processor::OperatorPtr right, processor::ExprPtr leftPeriod,
    processor::ExprPtr rightPeriod)
    : PhysicalOperator(processor::children(std::move(left), std::move(right))), leftPeriod_(std::move(leftPeriod)),
      rightPeriod_(std::move(rightPeriod)) {
    schema_ = child(0).schema();
    const auto& b = child(1).schema();
    for (size_t i = 0; i < b.size(); i++) {
        schema_.add(b.names[i], b.types[i]);
    }
}

std::string IntervalJoin::details() const {
    return leftPeriod_->toString() + " OVERLAPS " + rightPeriod_->toString() + algorithm_;
}

void IntervalJoin::openImpl(processor::ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
}

std::optional<Chunk> IntervalJoin::nextImpl(processor::ExecContext& ctx) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    Chunk l = drainChild(0, ctx), r = drainChild(1, ctx);
    if (l.numRows() == 0 || r.numRows() == 0) {
        return std::nullopt;
    }
    auto lp = leftPeriod_->evaluate(l, ctx);
    auto rp = rightPeriod_->evaluate(r, ctx);
    auto result = intervalJoin(lp->view(), rp->view());
    algorithm_ = result.used == IntervalJoinAlgorithm::BUCKET ?
                     " bucket(" + std::to_string(result.buckets) + "), comparisons " + std::to_string(result.comparisons) :
                     " sort-scan, comparisons " + std::to_string(result.comparisons);
    if (result.left->size() == 0) {
        return std::nullopt;
    }
    auto left = cudf::gather(l.table->view(), result.left->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
    auto right = cudf::gather(r.table->view(), result.right->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
    auto cols = left->release();
    for (auto& c : right->release()) {
        cols.push_back(std::move(c));
    }
    return output(std::make_unique<cudf::table>(std::move(cols)));
}

} // namespace creekdb::temporal
