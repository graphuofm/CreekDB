#include "temporal/sequenced.h"

#include <limits>

#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include "expression/value_conversion.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "processor/exec_context.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/period_columns.cuh"
#include "temporal/valid_time.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
namespace periods = detail::periods;

namespace {

constexpr int64_t kMaxRows = std::numeric_limits<cudf::size_type>::max();

struct ToInt32 {
    __host__ __device__ int32_t operator()(uint8_t x) const { return x; }
};

cudf::column_view int32View(const rmm::device_uvector<int32_t>& v) {
    return cudf::column_view(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(v.size()),
        v.data(), nullptr, 0);
}

// `t` gathered by `map`, with column `validIdx` replaced by the periods [start, end).
std::unique_ptr<cudf::table> gatherWithPeriods(cudf::table_view t, const rmm::device_uvector<int32_t>& map,
    int validIdx, rmm::device_uvector<int64_t> start, rmm::device_uvector<int64_t> end) {
    auto out = cudf::gather(t, int32View(map), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(),
        gpu::memoryResource());
    auto cols = out->release();
    cols[validIdx] = periods::periodColumn(std::move(start), std::move(end), {});
    return std::make_unique<cudf::table>(std::move(cols));
}

// Rows whose period is not NULL.
std::unique_ptr<cudf::table> withoutNullPeriods(cudf::table_view t, int validIdx) {
    if (!t.column(validIdx).has_nulls()) {
        return std::make_unique<cudf::table>(t, gpu::stream(), gpu::memoryResource());
    }
    return cudf::drop_nulls(t, {validIdx}, gpu::stream(), gpu::memoryResource());
}

// Position of the first endpoint not before (set, x) among the m endpoints sorted by (set, value);
// `sets` is null when the plan is not batched (one set).
__device__ int64_t endpointSlot(const int64_t* sets, const int64_t* values, int64_t m, int64_t set, int64_t x) {
    int64_t lo = 0, hi = m;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        const bool before = sets != nullptr && sets[mid] != set ? sets[mid] < set : values[mid] < x;
        if (before) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// The work of SequencedSplit::nextImpl. In a batched plan (batchIdx >= 0, the `#q` column) a row is
// cut at the endpoints of its own parameter set only, as when the set runs alone (L7): coalescing
// would hide the cuts of the other sets, UNCOALESCED returns them.
std::unique_ptr<cudf::table> splitAtEndpoints(cudf::table_view input, int validIdx, int batchIdx) {
    auto owned = withoutNullPeriods(input, validIdx);
    auto t = owned->view();
    const int64_t n = t.num_rows();
    if (n == 0) {
        return owned;
    }
    const auto pv = periods::periodView(t.column(validIdx));
    const bool batched = batchIdx >= 0;
    const int64_t* setOf = batched ? t.column(batchIdx).begin<int64_t>() : nullptr;
    // Every distinct endpoint (of each set), sorted.
    auto ep = deviceVector<int64_t>(2 * n);
    auto epSet = deviceVector<int64_t>(batched ? 2 * n : 0);
    int64_t* epData = ep.data();
    int64_t* epSetData = batched ? epSet.data() : nullptr;
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const auto p = pv.at(i);
        epData[i] = p.start;
        epData[n + i] = p.end;
        if (epSetData != nullptr) {
            epSetData[i] = setOf[i];
            epSetData[n + i] = setOf[i];
        }
    });
    int64_t m = 0;
    if (batched) {
        auto keys = thrust::make_zip_iterator(thrust::make_tuple(epSet.begin(), ep.begin()));
        thrust::sort(policy(), keys, keys + 2 * n);
        m = thrust::unique(policy(), keys, keys + 2 * n) - keys;
    } else {
        thrust::sort(policy(), ep.begin(), ep.end());
        m = thrust::unique(policy(), ep.begin(), ep.end()) - ep.begin();
    }
    // Row i covers the elementary intervals lo[i] .. lo[i] + count[i] - 1 (all of its set: both of
    // its endpoints are in the list).
    auto lo = deviceVector<int64_t>(n);
    auto counts = deviceVector<int64_t>(n);
    int64_t* loData = lo.data();
    int64_t* countData = counts.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const auto p = pv.at(i);
        const int64_t set = setOf != nullptr ? setOf[i] : 0;
        const int64_t a = endpointSlot(epSetData, epData, m, set, p.start);
        const int64_t b = endpointSlot(epSetData, epData, m, set, p.end);
        loData[i] = a;
        countData[i] = b > a ? b - a : 0;
    });
    auto offsets = deviceVector<int64_t>(n + 1);
    const int64_t total = detail::exclusiveScan(counts.data(), offsets.data(), n);
    if (total > kMaxRows) {
        throw RuntimeException("SEQUENCED: " + std::to_string(total) +
                               " elementary rows exceed the column size limit.");
    }
    auto rowOf = deviceVector<int32_t>(total);
    thrust::upper_bound(policy(), offsets.begin() + 1, offsets.end(), thrust::counting_iterator<int64_t>(0),
        thrust::counting_iterator<int64_t>(total), rowOf.begin());
    auto start = deviceVector<int64_t>(total);
    auto end = deviceVector<int64_t>(total);
    const int32_t* row = rowOf.data();
    const int64_t* off = offsets.data();
    int64_t* s = start.data();
    int64_t* e = end.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), total, [=] __device__(int64_t j) {
        const int32_t i = row[j];
        const int64_t k = loData[i] + (j - off[i]);
        s[j] = epData[k];
        e[j] = epData[k + 1];
    });
    return gatherWithPeriods(t, rowOf, validIdx, std::move(start), std::move(end));
}

// Step 1 of SequencedFinish: the uncovered parts of the domain, one row each.
std::unique_ptr<cudf::table> withGaps(std::unique_ptr<cudf::table> owned, const processor::Schema& schema,
    int validIdx, const SequencedFinishSpec& spec) {
    auto t = owned->view();
    const int64_t n = t.num_rows();
    if (n == 0 && !spec.domain) {
        return owned;
    }
    const auto pv = periods::periodView(t.column(validIdx));
    auto starts = deviceVector<int64_t>(n);
    auto ends = deviceVector<int64_t>(n);
    int64_t* sData = starts.data();
    int64_t* eData = ends.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const auto p = pv.at(i);
        sData[i] = p.start;
        eData[i] = p.end;
    });
    // Disjoint periods: sorting by start sorts the ends too.
    thrust::sort(policy(), starts.begin(), starts.end());
    thrust::sort(policy(), ends.begin(), ends.end());
    int64_t d0 = 0, d1 = 0;
    if (spec.domain) {
        d0 = spec.domain->first;
        d1 = spec.domain->second;
    } else {
        d0 = detail::readValue(sData);
        d1 = detail::readValue(eData + n - 1);
    }
    // Slot k in [0, n]: [k == 0 ? d0 : ends[k-1], k == n ? d1 : starts[k]).
    auto gapStart = deviceVector<int64_t>(n + 1);
    auto gapEnd = deviceVector<int64_t>(n + 1);
    auto keep = deviceVector<uint8_t>(n + 1);
    int64_t* gs = gapStart.data();
    int64_t* ge = gapEnd.data();
    uint8_t* kp = keep.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n + 1, [=] __device__(int64_t k) {
        const int64_t a = k == 0 ? d0 : eData[k - 1];
        const int64_t b = k == n ? d1 : sData[k];
        gs[k] = a;
        ge[k] = b;
        kp[k] = a < b ? 1 : 0;
    });
    auto kept = detail::keptPositions(keep);
    const auto g = static_cast<cudf::size_type>(kept.size());
    if (g == 0) {
        return owned;
    }
    auto gStart = detail::gather(gs, kept);
    auto gEnd = detail::gather(ge, kept);
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (size_t c = 0; c < schema.size(); c++) {
        if (static_cast<int>(c) == validIdx) {
            cols.push_back(periods::periodColumn(std::move(gStart), std::move(gEnd), {}));
            continue;
        }
        Value v = Value::null(schema.types[c]);
        for (const auto& [name, value] : spec.gapValues) {
            if (name == schema.names[c]) {
                v = value;
            }
        }
        cols.push_back(makeConstantColumn(v, schema.types[c], g));
    }
    cudf::table gaps(std::move(cols));
    return cudf::concatenate(std::vector<cudf::table_view>{t, gaps.view()}, gpu::stream(), gpu::memoryResource());
}

// Gap filling in a batched plan (W9, L7): every parameter set over its own rows, as if it ran
// alone; with a DURING domain a set without rows gets the whole domain as its one gap row.
__device__ int64_t lowerBoundOf(const int64_t* a, int64_t n, int64_t x) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (a[mid] < x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

std::unique_ptr<cudf::table> withGapsBatched(std::unique_ptr<cudf::table> owned, const processor::Schema& schema,
    int validIdx, const SequencedFinishSpec& spec, int64_t batchSize) {
    auto t = owned->view();
    const int64_t n = t.num_rows();
    if ((n == 0 && !spec.domain) || batchSize <= 0) {
        return owned;
    }
    const int batchIdx = schema.require(processor::BATCH_COLUMN);
    const auto pv = periods::periodView(t.column(validIdx));
    auto batch = deviceVector<int64_t>(n);
    auto starts = deviceVector<int64_t>(n);
    auto ends = deviceVector<int64_t>(n);
    int64_t* qData = batch.data();
    int64_t* sData = starts.data();
    int64_t* eData = ends.data();
    const int64_t* qIn = t.column(batchIdx).begin<int64_t>();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const auto p = pv.at(i);
        qData[i] = qIn[i];
        sData[i] = p.start;
        eData[i] = p.end;
    });
    // Rows of one set have disjoint periods: (set, start) order sorts their ends too.
    auto keysBegin = thrust::make_zip_iterator(thrust::make_tuple(batch.begin(), starts.begin(), ends.begin()));
    thrust::sort(policy(), keysBegin, keysBegin + n);
    const bool hasDomain = spec.domain.has_value();
    const int64_t d0 = hasDomain ? spec.domain->first : 0;
    const int64_t d1 = hasDomain ? spec.domain->second : 0;
    // Slots: n - 1 between consecutive rows, then a leading and a trailing one per set.
    const int64_t m = n + 2 * batchSize;
    auto gapQ = deviceVector<int64_t>(m);
    auto gapStart = deviceVector<int64_t>(m);
    auto gapEnd = deviceVector<int64_t>(m);
    auto keep = deviceVector<uint8_t>(m);
    int64_t* gq = gapQ.data();
    int64_t* gs = gapStart.data();
    int64_t* ge = gapEnd.data();
    uint8_t* kp = keep.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), m, [=] __device__(int64_t k) {
        int64_t q = 0, a = 0, b = 0;
        bool on = false;
        if (k < n) {
            if (k >= 1 && qData[k - 1] == qData[k]) {
                q = qData[k];
                a = eData[k - 1];
                b = sData[k];
                on = true;
            }
        } else if (hasDomain) {
            q = (k - n) / 2;
            const bool leading = (k - n) % 2 == 0;
            const int64_t lo = lowerBoundOf(qData, n, q);
            const int64_t hi = lowerBoundOf(qData, n, q + 1);
            if (lo == hi) { // no rows: the whole domain, once
                on = leading;
                a = d0;
                b = d1;
            } else if (leading) {
                a = d0;
                b = sData[lo];
                on = true;
            } else {
                a = eData[hi - 1];
                b = d1;
                on = true;
            }
        }
        gq[k] = q;
        gs[k] = a;
        ge[k] = b;
        kp[k] = on && a < b ? 1 : 0;
    });
    auto kept = detail::keptPositions(keep);
    const auto g = static_cast<cudf::size_type>(kept.size());
    if (g == 0) {
        return owned;
    }
    auto gStart = detail::gather(gs, kept);
    auto gEnd = detail::gather(ge, kept);
    auto gSet = detail::gather(gq, kept);
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (size_t c = 0; c < schema.size(); c++) {
        if (static_cast<int>(c) == validIdx) {
            cols.push_back(periods::periodColumn(std::move(gStart), std::move(gEnd), {}));
            continue;
        }
        if (static_cast<int>(c) == batchIdx) {
            cols.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, g, gSet.release(),
                rmm::device_buffer{}, 0));
            continue;
        }
        Value v = Value::null(schema.types[c]);
        for (const auto& [name, value] : spec.gapValues) {
            if (name == schema.names[c]) {
                v = value;
            }
        }
        cols.push_back(makeConstantColumn(v, schema.types[c], g));
    }
    cudf::table gaps(std::move(cols));
    return cudf::concatenate(std::vector<cudf::table_view>{t, gaps.view()}, gpu::stream(), gpu::memoryResource());
}

// Step 2 of SequencedFinish: rows equal in the other columns with overlapping or meeting periods
// become one row (TE-04).
std::unique_ptr<cudf::table> coalesced(std::unique_ptr<cudf::table> owned, int validIdx) {
    auto t = owned->view();
    const int64_t n = t.num_rows();
    if (n <= 1) {
        return owned;
    }
    // Groups of equal other columns: label[p] of position p in group order, row[p] its row.
    auto label = deviceVector<int32_t>(n);
    auto row = deviceVector<int32_t>(n);
    std::vector<cudf::column_view> others;
    for (int c = 0; c < t.num_columns(); c++) {
        if (c != validIdx) {
            others.push_back(t.column(c));
        }
    }
    int64_t numGroups = 1;
    if (others.empty()) {
        thrust::fill(policy(), label.begin(), label.end(), 0);
        thrust::sequence(policy(), row.begin(), row.end(), 0);
    } else {
        auto rowIds = deviceVector<int32_t>(n);
        thrust::sequence(policy(), rowIds.begin(), rowIds.end(), 0);
        cudf::groupby::groupby gb(cudf::table_view(others), cudf::null_policy::INCLUDE);
        auto groups = gb.get_groups(cudf::table_view({int32View(rowIds)}), gpu::stream(), gpu::memoryResource());
        numGroups = static_cast<int64_t>(groups.offsets.size()) - 1;
        auto groupOffsets = detail::toDevice(groups.offsets.data(), groups.offsets.size());
        thrust::upper_bound(policy(), groupOffsets.begin() + 1, groupOffsets.end(),
            thrust::counting_iterator<int32_t>(0), thrust::counting_iterator<int32_t>(static_cast<int32_t>(n)),
            label.begin());
        const auto grouped = groups.values->view().column(0);
        thrust::copy(policy(), grouped.begin<int32_t>(), grouped.end<int32_t>(), row.begin());
    }
    const auto pv = periods::periodView(t.column(validIdx));
    auto start = deviceVector<int64_t>(n);
    auto end = deviceVector<int64_t>(n);
    {
        const int32_t* r = row.data();
        int64_t* s = start.data();
        int64_t* e = end.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t p) {
            const auto x = pv.at(r[p]);
            s[p] = x.start;
            e[p] = x.end;
        });
    }
    // Order positions by (label, start).
    auto perm = deviceVector<int64_t>(n);
    thrust::sequence(policy(), perm.begin(), perm.end(), 0);
    detail::stableSortPass(start.data(), perm);
    detail::stableSortPass(label.data(), perm, 0, detail::bitsFor(numGroups));
    auto sLabel = detail::gather(label.data(), perm);
    auto sStart = detail::gather(start.data(), perm);
    auto sEnd = detail::gather(end.data(), perm);
    auto sRow = detail::gather(row.data(), perm);
    // A merged period starts where the label changes or the start is after every earlier end.
    auto prevMax = deviceVector<int64_t>(n);
    thrust::exclusive_scan_by_key(policy(), sLabel.begin(), sLabel.end(), sEnd.begin(), prevMax.begin(),
        std::numeric_limits<int64_t>::min(), thrust::equal_to<int32_t>(), thrust::maximum<int64_t>());
    auto first = deviceVector<uint8_t>(n);
    {
        const int32_t* l = sLabel.data();
        const int64_t* s = sStart.data();
        const int64_t* pm = prevMax.data();
        uint8_t* f = first.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t q) {
            f[q] = (q == 0 || l[q] != l[q - 1] || s[q] > pm[q]) ? 1 : 0;
        });
    }
    auto segment = deviceVector<int32_t>(n);
    auto flags = thrust::make_transform_iterator(first.begin(), ToInt32{});
    thrust::inclusive_scan(policy(), flags, flags + n, segment.begin());
    auto firsts = detail::keptPositions(first);
    const auto segments = static_cast<int64_t>(firsts.size());
    auto segEnd = deviceVector<int64_t>(segments);
    auto segKeys = deviceVector<int32_t>(segments);
    thrust::reduce_by_key(policy(), segment.begin(), segment.end(), sEnd.begin(), segKeys.begin(), segEnd.begin(),
        thrust::equal_to<int32_t>(), thrust::maximum<int64_t>());
    auto segStart = detail::gather(sStart.data(), firsts);
    auto rep = detail::gather(sRow.data(), firsts);
    return gatherWithPeriods(t, rep, validIdx, std::move(segStart), std::move(segEnd));
}

// Step 3 of SequencedFinish: rows by (start, end), stable.
std::unique_ptr<cudf::table> byPeriod(std::unique_ptr<cudf::table> owned, int validIdx) {
    auto t = owned->view();
    const int64_t n = t.num_rows();
    if (n <= 1) {
        return owned;
    }
    const auto pv = periods::periodView(t.column(validIdx));
    auto start = deviceVector<int64_t>(n);
    auto end = deviceVector<int64_t>(n);
    int64_t* s = start.data();
    int64_t* e = end.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const auto p = pv.at(i);
        s[i] = p.start;
        e[i] = p.end;
    });
    auto perm = deviceVector<int64_t>(n);
    thrust::sequence(policy(), perm.begin(), perm.end(), 0);
    detail::stableSortPass(end.data(), perm);
    detail::stableSortPass(start.data(), perm);
    auto map = deviceVector<int32_t>(n);
    thrust::copy(policy(), perm.begin(), perm.end(), map.begin());
    auto sorted = cudf::gather(t, int32View(map), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(),
        gpu::memoryResource());
    return sorted;
}

std::unique_ptr<cudf::table> finish(cudf::table_view input, const processor::Schema& schema, int validIdx,
    const SequencedFinishSpec& spec, int64_t batchSize) {
    auto t = withoutNullPeriods(input, validIdx);
    if (spec.fillGaps) {
        t = schema.contains(processor::BATCH_COLUMN) ? withGapsBatched(std::move(t), schema, validIdx, spec, batchSize)
                                                      : withGaps(std::move(t), schema, validIdx, spec);
    }
    if (spec.coalesce) {
        t = coalesced(std::move(t), validIdx);
    }
    return byPeriod(std::move(t), validIdx);
}

} // namespace

SequencedSplit::SequencedSplit(processor::OperatorPtr child, std::string column)
    : PhysicalOperator(processor::children(std::move(child))), column_(std::move(column)) {
    schema_ = this->child().schema();
}

void SequencedSplit::openImpl(processor::ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
}

std::optional<Chunk> SequencedSplit::nextImpl(processor::ExecContext& ctx) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    Chunk in = drainChild(0, ctx);
    if (in.numRows() == 0) {
        return std::nullopt;
    }
    const int batchIdx = schema_.contains(processor::BATCH_COLUMN) ? schema_.require(processor::BATCH_COLUMN) : -1;
    return output(splitAtEndpoints(in.table->view(), processor::columnIndex(in, column_), batchIdx));
}

SequencedFinish::SequencedFinish(processor::OperatorPtr child, SequencedFinishSpec spec)
    : PhysicalOperator(processor::children(std::move(child))), spec_(std::move(spec)) {
    schema_ = this->child().schema();
}

std::string SequencedFinish::details() const {
    std::string d = spec_.validColumn;
    if (spec_.fillGaps) {
        d += " fill gaps";
    }
    if (spec_.coalesce) {
        d += " coalesce";
    }
    return d;
}

void SequencedFinish::openImpl(processor::ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
}

namespace {

// The work of SequencedSweepCount (a free function: CUDA lambdas cannot live in protected members).
std::unique_ptr<cudf::table> sweepCountTable(cudf::table_view input, const std::vector<int>& keyColumns, int validIdx,
    const std::optional<std::pair<int64_t, int64_t>>& domain) {
    auto kept = cudf::drop_nulls(input, std::vector<cudf::size_type>{validIdx}, gpu::stream());
    const auto rows = kept->num_rows();
    if (rows == 0) {
        return nullptr;
    }
    // Group numbers of the other keys, the keys of each group on the side.
    std::vector<cudf::column_view> keyViews;
    for (int k : keyColumns) {
        if (k != validIdx) {
            keyViews.push_back(kept->view().column(k));
        }
    }
    const auto v = kept->view();
    std::unique_ptr<cudf::table> reordered, groupKeys;
    std::vector<cudf::size_type> offsets{0, rows};
    if (!keyViews.empty()) {
        cudf::groupby::groupby gb(cudf::table_view(keyViews), cudf::null_policy::INCLUDE);
        auto groups = gb.get_groups(cudf::table_view({v.column(validIdx)}));
        offsets = std::move(groups.offsets);
        groupKeys = std::move(groups.keys);
        reordered = std::move(groups.values);
    }
    const auto periodsColumn = reordered ? reordered->view().column(0) : v.column(validIdx);
    const int64_t numGroups = static_cast<int64_t>(offsets.size()) - 1;
    auto groupOfRow = deviceVector<int32_t>(rows);
    auto off = detail::toDevice(offsets.data(), offsets.size());
    {
        const int32_t* op = off.data();
        int32_t* gp = groupOfRow.data();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), numGroups, [=] __device__(int64_t g) {
            for (int32_t i = op[g]; i < op[g + 1]; ++i) {
                gp[i] = static_cast<int32_t>(g);
            }
        });
        gpu::stream().sync();
    }
    period_t window{};
    if (domain) {
        window = period_t{domain->first, domain->second};
    } else {
        const auto pv = periods::periodView(periodsColumn);
        const int64_t* sp = pv.s;
        const int64_t* ep = pv.e;
        const int64_t lo = thrust::reduce(policy(), sp, sp + rows, INT64_MAX, thrust::minimum<int64_t>());
        const int64_t hi = thrust::reduce(policy(), ep, ep + rows, INT64_MIN, thrust::maximum<int64_t>());
        window = period_t{lo, hi};
    }
    cudf::column_view group(cudf::data_type{cudf::type_id::INT32}, rows, groupOfRow.data(), nullptr, 0);
    auto steps = sequencedCount(periodsColumn, group, window, static_cast<int32_t>(numGroups));
    // Instants without rows are no rows of a group (SequencedFinish fills an ungrouped query's gaps).
    auto zero = cudf::numeric_scalar<int64_t>(0, true, gpu::stream());
    auto positive = cudf::binary_operation(steps->view().column(2), zero, cudf::binary_operator::GREATER,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
    auto live = cudf::apply_boolean_mask(steps->view(), positive->view(), gpu::stream());
    if (live->num_rows() == 0) {
        return nullptr;
    }
    auto liveColumns = live->release();
    // The keys of a group: those of its first row (grouped keys have one row per input row).
    const auto liveRows = liveColumns[0]->size();
    auto firstRow = deviceVector<int32_t>(liveRows);
    {
        const int32_t* lg = liveColumns[0]->view().data<int32_t>();
        const int32_t* op = off.data();
        int32_t* fr = firstRow.data();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), liveRows,
            [=] __device__(int64_t i) { fr[i] = op[lg[i]]; });
        gpu::stream().sync();
    }
    cudf::column_view firstRows(cudf::data_type{cudf::type_id::INT32}, liveRows, firstRow.data(), nullptr, 0);
    std::vector<std::unique_ptr<cudf::column>> out(keyColumns.size() + 1);
    cudf::size_type nextKey = 0;
    for (size_t k = 0; k < keyColumns.size(); ++k) {
        if (keyColumns[k] == validIdx) {
            out[k] = std::move(liveColumns[1]);
        } else {
            auto col = cudf::gather(cudf::table_view({groupKeys->view().column(nextKey++)}), firstRows,
                cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
            out[k] = std::move(col->release()[0]);
        }
    }
    out[keyColumns.size()] = std::move(liveColumns[2]);
    gpu::stream().sync();
    return std::make_unique<cudf::table>(std::move(out));
}

} // namespace

SequencedSweepCount::SequencedSweepCount(processor::OperatorPtr child, std::vector<std::string> keys, std::string validColumn,
    std::string outputName, std::optional<std::pair<int64_t, int64_t>> domain)
    : PhysicalOperator(processor::children(std::move(child))), keys_(std::move(keys)), validColumn_(std::move(validColumn)),
      domain_(std::move(domain)) {
    const auto& in = this->child().schema();
    for (const auto& k : keys_) {
        schema_.add(k, in.types[in.require(k)]);
    }
    schema_.add(std::move(outputName), TypeID::INT64);
}

void SequencedSweepCount::openImpl(processor::ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
}

std::optional<Chunk> SequencedSweepCount::nextImpl(processor::ExecContext& ctx) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    Chunk in = drainChild(0, ctx);
    std::vector<int> keyColumns;
    for (const auto& k : keys_) {
        keyColumns.push_back(processor::columnIndex(in, k));
    }
    auto out = sweepCountTable(in.table->view(), keyColumns, processor::columnIndex(in, validColumn_), domain_);
    if (!out) {
        return std::nullopt;
    }
    return output(std::move(out));
}

std::optional<Chunk> SequencedFinish::nextImpl(processor::ExecContext& ctx) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    Chunk in = drainChild(0, ctx);
    const int validIdx = schema_.require(spec_.validColumn);
    auto out = finish(in.table->view(), schema_, validIdx, spec_, ctx.batchSize);
    if (out->num_rows() == 0) {
        return std::nullopt;
    }
    return output(std::move(out));
}

} // namespace creekdb::temporal
