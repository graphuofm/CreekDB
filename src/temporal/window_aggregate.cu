#include "temporal/window_aggregate.h"

#include <cmath>

#include <thrust/binary_search.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>

#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>

#include "expression/aggregate.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/period_columns.cuh"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
using namespace detail::periods;
using processor::AggKind;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

__device__ int64_t floorDiv128(__int128 a, int64_t b) {
    __int128 q = a / b;
    if ((a % b != 0) && (a < 0)) {
        --q;
    }
    return static_cast<int64_t>(q);
}

std::unique_ptr<cudf::column> int32Column(rmm::device_uvector<int32_t> v) {
    return fixedColumn(cudf::type_id::INT32, v.release(), static_cast<cudf::size_type>(v.size()), {});
}

// The rows' times (INT64) and everything else, ready for either path.
struct Input {
    std::unique_ptr<cudf::table> table; // non-NULL time rows
    int window = 0;
    std::vector<int> keyIdx;     // of table, without the window column
    std::vector<int> keyPos;     // position of each of those keys among the operator's keys
    int windowPos = 0;           // position of the window among the operator's keys
    std::vector<int> aggIdx;     // of table, -1 for COUNT_STAR
};

// Expansion + hash aggregate: the general path.
std::unique_ptr<cudf::table> expanded(const Input& in, const std::vector<processor::AggregateSpec>& aggs, int64_t size,
    int64_t slide) {
    const auto v = in.table->view();
    const auto n = v.num_rows();
    cudf::structs_column_view sv(v.column(in.window));
    const int64_t* ts = sv.child(0).data<int64_t>();
    auto counts = deviceVector<int32_t>(n + 1);
    int32_t* c = counts.data();
    thrust::for_each_n(policy(), counting(), n + 1, [=] __device__(int64_t i) {
        if (i == n) {
            c[i] = 0;
            return;
        }
        const int64_t hi = floorDiv128(ts[i], slide);
        const int64_t lo = floorDiv128(static_cast<__int128>(ts[i]) - size, slide) + 1;
        c[i] = static_cast<int32_t>(hi - lo + 1);
    });
    thrust::exclusive_scan(policy(), counts.begin(), counts.end(), counts.begin());
    const int32_t total = detail::readValue(c + n);
    auto rows = deviceVector<int32_t>(total);
    auto start = deviceVector<int64_t>(total), end = deviceVector<int64_t>(total);
    int32_t* ro = rows.data();
    int64_t* so = start.data();
    int64_t* eo = end.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        const int64_t lo = floorDiv128(static_cast<__int128>(ts[i]) - size, slide) + 1;
        for (int32_t j = c[i]; j < c[i + 1]; ++j) {
            const __int128 s = static_cast<__int128>(lo + (j - c[i])) * slide;
            ro[j] = static_cast<int32_t>(i);
            so[j] = static_cast<int64_t>(s);
            eo[j] = static_cast<int64_t>(s + size);
        }
    });
    gpu::stream().sync();
    cudf::column_view map(cudf::data_type{cudf::type_id::INT32}, total, rows.data(), nullptr, 0);
    auto copied = cudf::gather(v, map, cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
    auto windows = periodColumn(std::move(start), std::move(end), {});
    std::vector<cudf::column_view> keyViews(in.keyIdx.size() + 1);
    for (size_t k = 0; k < in.keyIdx.size(); ++k) {
        keyViews[in.keyPos[k]] = copied->view().column(in.keyIdx[k]);
    }
    keyViews[in.windowPos] = windows->view();
    std::vector<creekdb::AggregateInput> inputs;
    for (size_t i = 0; i < aggs.size(); ++i) {
        inputs.push_back({aggs[i].aggregate.get(),
            in.aggIdx[i] < 0 ? cudf::column_view{} : copied->view().column(in.aggIdx[i])});
    }
    auto r = creekdb::groupByAggregate(cudf::table_view(keyViews), inputs);
    auto columns = r.keys->release();
    for (auto& c2 : r.values) {
        columns.push_back(std::move(c2));
    }
    return std::make_unique<cudf::table>(std::move(columns));
}

// Sorted by (group, time): windows via binary search and prefix sums. Empty optional: use expanded().
std::optional<std::unique_ptr<cudf::table>> prefixed(const Input& in, const std::vector<processor::AggregateSpec>& aggs,
    int64_t size, int64_t slide) {
    const auto v = in.table->view();
    const auto n = v.num_rows();
    // Groups contiguous; times sorted inside.
    std::vector<cudf::size_type> tsIdx;
    std::vector<cudf::column_view> keyViews;
    for (auto k : in.keyIdx) {
        keyViews.push_back(v.column(k));
    }
    std::unique_ptr<cudf::table> ordered;
    std::vector<cudf::size_type> offsets{0, n};
    cudf::structs_column_view raw(v.column(in.window));
    if (!keyViews.empty()) {
        cudf::groupby::groupby gb(cudf::table_view(keyViews), cudf::null_policy::INCLUDE);
        auto groups = gb.get_groups(v);
        offsets = std::move(groups.offsets);
        auto segments = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(offsets.size()));
        auto host = detail::toDevice(offsets.data(), offsets.size());
        GG_CUDA_CHECK(cudaMemcpyAsync(segments->mutable_view().data<int32_t>(), host.data(), offsets.size() * sizeof(int32_t),
            cudaMemcpyDeviceToDevice, detail::rawStream()));
        gpu::stream().sync();
        cudf::structs_column_view grouped(groups.values->view().column(in.window));
        ordered = cudf::segmented_sort_by_key(groups.values->view(), cudf::table_view({grouped.get_sliced_child(0, gpu::stream())}),
            segments->view(), {}, {}, gpu::stream());
    } else {
        ordered = cudf::sort_by_key(v, cudf::table_view({raw.get_sliced_child(0, gpu::stream())}), {}, {}, gpu::stream());
    }
    const auto o = ordered->view();
    cudf::structs_column_view sv(o.column(in.window));
    const int64_t* ts = sv.child(0).data<int64_t>();
    const int64_t numGroups = static_cast<int64_t>(offsets.size()) - 1;
    auto dOff = detail::toDevice(offsets.data(), offsets.size());
    const cudf::size_type* gOff = dOff.data();
    // Windows of each group that can hold a row.
    auto kLo = deviceVector<int64_t>(numGroups);
    auto wOff = deviceVector<int64_t>(numGroups + 1);
    int64_t* kl = kLo.data();
    int64_t* wo = wOff.data();
    thrust::for_each_n(policy(), counting(), numGroups + 1, [=] __device__(int64_t g) {
        if (g == numGroups) {
            wo[g] = 0;
            return;
        }
        const int64_t first = ts[gOff[g]], last = ts[gOff[g + 1] - 1];
        kl[g] = floorDiv128(static_cast<__int128>(first) - size, slide) + 1;
        wo[g] = floorDiv128(last, slide) - kl[g] + 1;
    });
    thrust::exclusive_scan(policy(), wOff.begin(), wOff.end(), wOff.begin());
    const int64_t windows = detail::readValue(wo + numGroups);
    // Sparse windows: expanding is cheaper (or the windows would not even fit).
    const double expansion = static_cast<double>(n) * (static_cast<double>(size) / static_cast<double>(slide));
    if (static_cast<double>(windows) * std::log2(static_cast<double>(n) + 2) > expansion || windows > (int64_t{1} << 30)) {
        return std::nullopt;
    }
    auto group = deviceVector<int32_t>(windows);
    thrust::upper_bound(policy(), wo + 1, wo + 1 + numGroups, counting(), counting(windows), group.begin());
    auto lo = deviceVector<int32_t>(windows), hi = deviceVector<int32_t>(windows);
    auto ws = deviceVector<int64_t>(windows), we = deviceVector<int64_t>(windows);
    auto keep = deviceVector<uint8_t>(windows);
    {
        const int32_t* gr = group.data();
        int32_t* lp = lo.data();
        int32_t* hp = hi.data();
        int64_t* sp = ws.data();
        int64_t* ep = we.data();
        uint8_t* kp = keep.data();
        thrust::for_each_n(policy(), counting(), windows, [=] __device__(int64_t j) {
            const auto g = gr[j];
            const __int128 s = static_cast<__int128>(kl[g] + (j - wo[g])) * slide;
            const __int128 e = s + size;
            auto bound = [&](__int128 x) {
                int32_t a = gOff[g], b = gOff[g + 1];
                while (a < b) {
                    const int32_t m = a + (b - a) / 2;
                    if (ts[m] < x) {
                        a = m + 1;
                    } else {
                        b = m;
                    }
                }
                return a;
            };
            lp[j] = bound(s);
            hp[j] = bound(e);
            sp[j] = static_cast<int64_t>(s);
            ep[j] = static_cast<int64_t>(e);
            kp[j] = hp[j] > lp[j];
        });
    }
    auto pos = detail::keptPositions(keep);
    const auto m = static_cast<cudf::size_type>(pos.size());
    auto keptGroup = detail::gather(group.data(), pos);
    auto keptLo = detail::gather(lo.data(), pos);
    auto keptHi = detail::gather(hi.data(), pos);
    auto keptS = detail::gather(ws.data(), pos);
    auto keptE = detail::gather(we.data(), pos);
    // Aggregates: differences of prefix sums.
    std::vector<std::unique_ptr<cudf::column>> values;
    auto nearOverflow = deviceVector<int32_t>(1);
    thrust::fill(policy(), nearOverflow.begin(), nearOverflow.end(), 0);
    for (size_t i = 0; i < aggs.size(); ++i) {
        const int32_t* lp = keptLo.data();
        const int32_t* hp = keptHi.data();
        if (aggs[i].kind == AggKind::COUNT_STAR) {
            auto out = deviceVector<int64_t>(m);
            int64_t* op = out.data();
            thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t j) { op[j] = hp[j] - lp[j]; });
            values.push_back(fixedColumn(cudf::type_id::INT64, out.release(), m, {}));
            continue;
        }
        auto wide = cudf::cast(o.column(in.aggIdx[i]), cudf::data_type{cudf::type_id::INT64}, gpu::stream());
        const int64_t* x = wide->view().data<int64_t>();
        const cudf::bitmask_type* mask = wide->nullable() ? wide->view().null_mask() : nullptr;
        auto validSum = deviceVector<int64_t>(n + 1);
        auto valueSum = deviceVector<uint64_t>(n + 1);
        auto approxSum = deviceVector<double>(n + 1);
        int64_t* vs = validSum.data();
        uint64_t* xs = valueSum.data();
        double* as = approxSum.data();
        thrust::for_each_n(policy(), counting(), n + 1, [=] __device__(int64_t j) {
            const bool ok = j < n && (!mask || cudf::bit_is_set(mask, static_cast<cudf::size_type>(j)));
            vs[j] = ok;
            xs[j] = ok ? static_cast<uint64_t>(x[j]) : 0;
            as[j] = ok ? static_cast<double>(x[j]) : 0;
        });
        thrust::exclusive_scan(policy(), validSum.begin(), validSum.end(), validSum.begin());
        thrust::exclusive_scan(policy(), valueSum.begin(), valueSum.end(), valueSum.begin());
        thrust::exclusive_scan(policy(), approxSum.begin(), approxSum.end(), approxSum.begin());
        auto out = deviceVector<int64_t>(m);
        int64_t* op = out.data();
        if (aggs[i].kind == AggKind::COUNT) {
            thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t j) { op[j] = vs[hp[j]] - vs[lp[j]]; });
            values.push_back(fixedColumn(cudf::type_id::INT64, out.release(), m, {}));
            continue;
        }
        auto valid = deviceVector<bool>(m);
        bool* va = valid.data();
        int32_t* near = nearOverflow.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t j) {
            op[j] = static_cast<int64_t>(xs[hp[j]] - xs[lp[j]]);
            va[j] = vs[hp[j]] > vs[lp[j]];
            const double approx = as[hp[j]] - as[lp[j]];
            if (approx > 9.0e18 || approx < -9.0e18 || as[hp[j]] > 9.0e30 || as[hp[j]] < -9.0e30) {
                *near = 1; // the exact path reports the overflow, if there is one
            }
        });
        values.push_back(fixedColumn(cudf::type_id::INT64, out.release(), m, maskFromBools(valid)));
    }
    if (detail::readValue(nearOverflow.data()) != 0) {
        return std::nullopt;
    }
    // Keys of each window: its group's first row.
    auto firstRow = deviceVector<int32_t>(m);
    {
        const int32_t* gr = keptGroup.data();
        int32_t* fp = firstRow.data();
        thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t j) { fp[j] = gOff[gr[j]]; });
    }
    gpu::stream().sync();
    cudf::column_view map(cudf::data_type{cudf::type_id::INT32}, m, firstRow.data(), nullptr, 0);
    std::vector<std::unique_ptr<cudf::column>> keys(in.keyIdx.size() + 1);
    for (size_t k = 0; k < in.keyIdx.size(); ++k) {
        auto col = cudf::gather(cudf::table_view({o.column(in.keyIdx[k])}), map, cudf::out_of_bounds_policy::DONT_CHECK,
            gpu::stream());
        keys[in.keyPos[k]] = std::move(col->release()[0]);
    }
    keys[in.windowPos] = periodColumn(std::move(keptS), std::move(keptE), {});
    for (auto& c : values) {
        keys.push_back(std::move(c));
    }
    return std::make_unique<cudf::table>(std::move(keys));
}

} // namespace

HopWindowAggregate::HopWindowAggregate(processor::OperatorPtr child, std::vector<std::string> keys, std::string windowColumn,
    std::vector<processor::AggregateSpec> aggregates, int64_t size, int64_t slide)
    : PhysicalOperator(processor::children(std::move(child))), keys_(std::move(keys)), windowColumn_(std::move(windowColumn)),
      aggregates_(std::move(aggregates)), size_(size), slide_(slide) {
    const auto& in = this->child().schema();
    for (const auto& k : keys_) {
        schema_.add(k, in.types[in.require(k)]);
    }
    for (const auto& a : aggregates_) {
        schema_.add(a.output, a.type);
    }
}

std::string HopWindowAggregate::details() const {
    return windowColumn_ + " size " + std::to_string(size_) + " slide " + std::to_string(slide_);
}

void HopWindowAggregate::openImpl(processor::ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
}

std::optional<Chunk> HopWindowAggregate::nextImpl(processor::ExecContext& ctx) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    Chunk chunk = drainChild(0, ctx);
    if (chunk.numRows() == 0) {
        return std::nullopt;
    }
    Input in;
    const auto window = processor::columnIndex(chunk, windowColumn_);
    auto kept = cudf::drop_nulls(chunk.table->view(), std::vector<cudf::size_type>{window}, gpu::stream());
    if (kept->num_rows() == 0) {
        return std::nullopt;
    }
    in.table = std::move(kept);
    in.window = window;
    for (size_t k = 0; k < keys_.size(); ++k) {
        if (keys_[k] == windowColumn_) {
            in.windowPos = static_cast<int>(k);
        } else {
            in.keyIdx.push_back(processor::columnIndex(chunk, keys_[k]));
            in.keyPos.push_back(static_cast<int>(k));
        }
    }
    for (const auto& a : aggregates_) {
        in.aggIdx.push_back(a.kind == AggKind::COUNT_STAR ? -1 : processor::columnIndex(chunk, a.input));
    }
    auto result = prefixed(in, aggregates_, size_, slide_);
    auto table = result ? std::move(*result) : expanded(in, aggregates_, size_, slide_);
    gpu::stream().sync();
    return output(std::move(table));
}

} // namespace creekdb::temporal
