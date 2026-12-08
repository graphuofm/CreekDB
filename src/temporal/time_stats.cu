#include "temporal/time_stats.h"

#include <algorithm>
#include <map>
#include <mutex>

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>

#include "common/gpu.h"
#include "processor/chunk_util.h"
#include "temporal/detail/device.cuh"
#include "temporal/projection.h"

namespace creekdb::temporal {

namespace {

struct CacheKey {
    catalog::table_id_t table;
    catalog::property_id_t property;
    bool operator<(const CacheKey& o) const {
        return table != o.table ? table < o.table : property < o.property;
    }
};
struct CacheEntry {
    std::weak_ptr<const void> version;
    std::shared_ptr<const TimeHistogram> histogram;
};

std::shared_ptr<const TimeHistogram> compute(const processor::GraphReader& reader, catalog::table_id_t table,
    catalog::property_id_t property) {
    auto out = std::make_shared<TimeHistogram>();
    const auto& catalog = reader.catalog();
    const auto* owner = catalog.findRelTableOfConnection(table);
    if (!owner) {
        owner = &catalog.getTable(table);
    }
    const auto* prop = owner->findProperty(property);
    if (!prop) {
        return out;
    }
    std::vector<std::unique_ptr<cudf::table>> parts;
    std::vector<cudf::table_view> views;
    for (uint32_t s = 0; s < reader.numSegments(table); ++s) {
        auto c = reader.readSegment(table, s, {property});
        if (c.numRows() == 0) {
            continue;
        }
        out->rows += c.numRows();
        parts.push_back(std::move(c.table));
        views.push_back(parts.back()->view());
    }
    if (views.empty()) {
        return out;
    }
    auto all = views.size() == 1 ? std::make_unique<cudf::table>(views[0], gpu::stream()) : cudf::concatenate(views, gpu::stream());
    auto valid = cudf::drop_nulls(all->view(), std::vector<cudf::size_type>{0}, gpu::stream());
    out->nonNull = valid->num_rows();
    if (out->nonNull == 0) {
        return out;
    }
    auto units = timeUnits(valid->view().column(0), prop->type, 0);
    cudf::column_view unitView(cudf::data_type{cudf::type_id::INT64}, valid->num_rows(), units.data(), nullptr, 0);
    auto sorted = cudf::sort(cudf::table_view({unitView}), {}, {}, gpu::stream());
    constexpr int Q = 65;
    std::vector<int32_t> positions(Q);
    for (int i = 0; i < Q; ++i) {
        positions[i] = static_cast<int32_t>((static_cast<__int128>(i) * (out->nonNull - 1)) / (Q - 1));
    }
    auto dev = detail::toDevice(positions.data(), positions.size());
    cudf::column_view map(cudf::data_type{cudf::type_id::INT32}, Q, dev.data(), nullptr, 0);
    auto picked = cudf::gather(sorted->view(), map, cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
    out->quantiles.resize(Q);
    GG_CUDA_CHECK(cudaMemcpyAsync(out->quantiles.data(), picked->view().column(0).data<int64_t>(), Q * sizeof(int64_t),
        cudaMemcpyDeviceToHost, detail::rawStream()));
    gpu::stream().sync();
    return out;
}

} // namespace

double TimeHistogram::cdf(int64_t x) const {
    if (quantiles.empty() || x < quantiles.front()) {
        return 0;
    }
    if (x >= quantiles.back()) {
        return 1;
    }
    const auto it = std::upper_bound(quantiles.begin(), quantiles.end(), x);
    const auto hi = static_cast<size_t>(it - quantiles.begin());
    const auto lo = hi - 1;
    const double width = static_cast<double>(quantiles[hi]) - static_cast<double>(quantiles[lo]);
    const double inside = width > 0 ? (static_cast<double>(x) - static_cast<double>(quantiles[lo]) + 1) / width : 1;
    const double step = 1.0 / static_cast<double>(quantiles.size() - 1);
    return std::min(1.0, (static_cast<double>(lo) + std::min(1.0, inside)) * step);
}

std::shared_ptr<const TimeHistogram> timeHistogram(const processor::GraphReader& reader, catalog::table_id_t table,
    catalog::property_id_t property) {
    static std::mutex mutex;
    static std::map<CacheKey, CacheEntry> cache;
    const auto version = reader.tableVersion(table);
    const CacheKey key{table, property};
    {
        std::lock_guard lock(mutex);
        auto it = cache.find(key);
        if (version && it != cache.end() && it->second.version.lock() == version) {
            return it->second.histogram;
        }
    }
    auto histogram = compute(reader, table, property);
    if (version) {
        std::lock_guard lock(mutex);
        cache[key] = CacheEntry{version, histogram};
    }
    return histogram;
}

std::optional<int64_t> timeValueOf(const Value& v, const LogicalType& columnType) {
    if (v.isNull() || v.type().id() != columnType.id()) {
        return std::nullopt;
    }
    switch (columnType.id()) {
    case TypeID::INT64:
    case TypeID::TIMESTAMP:
        return v.get<int64_t>();
    case TypeID::INT32:
    case TypeID::DATE:
        return v.get<int32_t>();
    default:
        return std::nullopt;
    }
}

} // namespace creekdb::temporal
