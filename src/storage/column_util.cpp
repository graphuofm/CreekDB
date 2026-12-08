#include "storage/column_util.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>

#include <cudf/aggregation.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include "common/cudf_types.h"
#include "common/fast_column.h"
#include "common/gpu.h"
#include "expression/cast.h"
#include "storage/value_column.h"

namespace creekdb::storage {

std::unique_ptr<cudf::column> compositeKeyColumn(const std::vector<cudf::column_view>& columns,
    const std::vector<LogicalType>& types) {
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> parts;
    for (size_t i = 0; i < columns.size(); i++) {
        cudf::column_view text = columns[i];
        if (text.type().id() != cudf::type_id::STRING) {
            owned.push_back(castColumn(columns[i], types[i], TypeID::STRING));
            text = owned.back()->view();
        }
        auto bytes = cudf::strings::count_bytes(cudf::strings_column_view(text), gpu::stream());
        owned.push_back(cudf::strings::from_integers(bytes->view(), gpu::stream()));
        parts.push_back(owned.back()->view());
        parts.push_back(text);
    }
    cudf::string_scalar separator(":", true, gpu::stream());
    return cudf::strings::concatenate(cudf::table_view(parts), separator, cudf::string_scalar("", false, gpu::stream()),
        cudf::strings::separator_on_nulls::YES, gpu::stream());
}

std::string compositeKeyText(const std::string& encoded) {
    std::string out = "(";
    size_t at = 0;
    while (at < encoded.size()) {
        const auto colon = encoded.find(':', at);
        if (colon == std::string::npos) {
            return encoded;
        }
        const auto length = std::stoull(encoded.substr(at, colon - at));
        out += (at == 0 ? "" : ", ") + encoded.substr(colon + 1, length);
        at = colon + 1 + length + 1;
    }
    return out + ")";
}


namespace {

std::vector<LogicalType> childTypes(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP:
        return {type.childType()};
    case TypeID::INTERVAL:
        return {TypeID::INT32, TypeID::INT32, TypeID::INT64};
    case TypeID::PERIOD:
        return {TypeID::TIMESTAMP, TypeID::TIMESTAMP};
    case TypeID::UINT128:
        return {TypeID::UINT64, TypeID::UINT64};
    case TypeID::UNION: {
        std::vector<LogicalType> result{TypeID::UINT8};
        for (auto& f : type.fields()) {
            result.push_back(*f.type);
        }
        return result;
    }
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        std::vector<LogicalType> result;
        for (auto& f : type.fields()) {
            result.push_back(*f.type);
        }
        return result;
    }
    default:
        return {};
    }
}

// cuDF type of child i of a nested logical type (INTERVAL's micros is a duration).
cudf::data_type childDtype(const LogicalType& type, size_t i, const LogicalType& child) {
    if (type.id() == TypeID::INTERVAL && i == 2) {
        return cudf::data_type{cudf::type_id::DURATION_MICROSECONDS};
    }
    return toCudfType(child);
}

bool layoutMatches(const cudf::column_view& col, const LogicalType& type, cudf::data_type dtype) {
    if (col.type() != dtype) {
        return false;
    }
    if (dtype.id() == cudf::type_id::LIST) {
        cudf::lists_column_view lv(col);
        return layoutMatches(lv.child(), type.childType(), toCudfType(type.childType()));
    }
    if (dtype.id() == cudf::type_id::STRUCT) {
        auto kids = childTypes(type);
        if (static_cast<size_t>(col.num_children()) != kids.size()) {
            return false;
        }
        for (size_t i = 0; i < kids.size(); i++) {
            if (!layoutMatches(col.child(static_cast<int>(i)), kids[i],
                    childDtype(type, i, kids[i]))) {
                return false;
            }
        }
    }
    return true;
}

std::unique_ptr<cudf::column> conform(std::unique_ptr<cudf::column> column,
    const LogicalType& type, cudf::data_type dtype) {
    if (layoutMatches(column->view(), type, dtype)) {
        return column;
    }
    auto have = column->type();
    if (dtype.id() == cudf::type_id::LIST && have.id() == cudf::type_id::LIST) {
        auto size = column->size();
        auto nulls = column->null_count();
        auto contents = column->release();
        auto child = conform(std::move(contents.children[cudf::lists_column_view::child_column_index]),
            type.childType(), toCudfType(type.childType()));
        return cudf::make_lists_column(size,
            std::move(contents.children[cudf::lists_column_view::offsets_column_index]),
            std::move(child), nulls, std::move(*contents.null_mask));
    }
    if (dtype.id() == cudf::type_id::STRUCT && have.id() == cudf::type_id::STRUCT) {
        auto kids = childTypes(type);
        auto size = column->size();
        auto nulls = column->null_count();
        auto contents = column->release();
        if (contents.children.size() != kids.size()) {
            throw StorageException("Stored column does not match type " + type.toString() + ".");
        }
        std::vector<std::unique_ptr<cudf::column>> children;
        for (size_t i = 0; i < kids.size(); i++) {
            children.push_back(conform(std::move(contents.children[i]), kids[i],
                childDtype(type, i, kids[i])));
        }
        return cudf::make_structs_column(size, std::move(children), nulls,
            std::move(*contents.null_mask), gpu::stream(), gpu::memoryResource());
    }
    if (cudf::is_fixed_width(have) && cudf::is_fixed_width(dtype) && !cudf::is_fixed_point(dtype)) {
        // Times of another resolution have other numbers: a Parquet file has no seconds, for one.
        const bool bothTimes = (cudf::is_timestamp(have) && cudf::is_timestamp(dtype)) ||
                               (cudf::is_duration(have) && cudf::is_duration(dtype));
        if (cudf::size_of(have) == cudf::size_of(dtype) && !bothTimes) {
            auto view = cudf::bit_cast(column->view(), dtype);
            return std::make_unique<cudf::column>(view, gpu::stream(), gpu::memoryResource());
        }
        return cudf::cast(column->view(), dtype, gpu::stream(), gpu::memoryResource());
    }
    if (cudf::is_fixed_point(have) && cudf::is_fixed_point(dtype)) {
        return cudf::cast(column->view(), dtype, gpu::stream(), gpu::memoryResource());
    }
    throw StorageException("Stored column does not match type " + type.toString() + ".");
}

} // namespace

std::unique_ptr<cudf::column> conformToType(std::unique_ptr<cudf::column> column,
    const LogicalType& type) {
    return conform(std::move(column), type, toCudfType(type));
}

bool hasLayout(const cudf::column_view& column, const LogicalType& type) {
    return layoutMatches(column, type, toCudfType(type));
}

bool hasOrder(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::BOOL:
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64:
    case TypeID::FLOAT:
    case TypeID::DOUBLE:
    case TypeID::DECIMAL:
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::JSON:
    case TypeID::UUID:
    case TypeID::DATE:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ:
    case TypeID::INT128:
    case TypeID::INTERNAL_ID:
        return true;
    default:
        return false;
    }
}

namespace {
std::atomic<uint64_t> statsPasses{0};
} // namespace

uint64_t statisticsPasses() {
    return statsPasses.load(std::memory_order_relaxed);
}

void countStatisticsPass() {
    statsPasses.fetch_add(1, std::memory_order_relaxed);
}

ColumnStats computeStats(const cudf::column_view& column, const LogicalType& type) {
    countStatisticsPass();
    ColumnStats stats;
    stats.min = Value::null(type);
    stats.max = Value::null(type);
    stats.nullCount = static_cast<uint64_t>(column.null_count());
    if (column.size() == 0) {
        return stats;
    }
    if (column.null_count() < column.size()) {
        if (hasOrder(type)) {
            auto [mn, mx] = cudf::minmax(column, gpu::stream(), gpu::memoryResource());
            auto mnCol = cudf::make_column_from_scalar(*mn, 1, gpu::stream(), gpu::memoryResource());
            auto mxCol = cudf::make_column_from_scalar(*mx, 1, gpu::stream(), gpu::memoryResource());
            stats.min = columnValue(mnCol->view(), type, 0);
            stats.max = columnValue(mxCol->view(), type, 0);
            // cuDF's minmax may give NaN or skip it, depending on where it is. Neither bounds the
            // column: with a NaN present the zone map must admit every comparison.
            if (type.id() == TypeID::FLOAT || type.id() == TypeID::DOUBLE) {
                auto nan = cudf::is_nan(column, gpu::stream(), gpu::memoryResource());
                auto any = cudf::reduce(nan->view(), *cudf::make_any_aggregation<cudf::reduce_aggregation>(),
                    cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), gpu::memoryResource());
                if (static_cast<cudf::numeric_scalar<bool>&>(*any).value(gpu::stream())) {
                    constexpr double inf = std::numeric_limits<double>::infinity();
                    stats.min = type.id() == TypeID::FLOAT ? Value::fixed(type, static_cast<float>(-inf))
                                                           : Value::fixed(type, -inf);
                    stats.max = type.id() == TypeID::FLOAT ? Value::fixed(type, static_cast<float>(inf))
                                                           : Value::fixed(type, inf);
                }
            }
        }
        if (type.isNested() || type.id() == TypeID::INTERVAL || type.id() == TypeID::PERIOD ||
            type.id() == TypeID::UINT128 || type.id() == TypeID::UNION) {
            stats.distinctCount = static_cast<uint64_t>(cudf::distinct_count(
                cudf::table_view({column}), cudf::null_equality::EQUAL, gpu::stream()));
            if (column.null_count() > 0 && stats.distinctCount > 0) {
                stats.distinctCount--; // NULL counted as one value above
            }
        } else {
            stats.distinctCount = static_cast<uint64_t>(cudf::distinct_count(column,
                cudf::null_policy::EXCLUDE, cudf::nan_policy::NAN_IS_VALID, gpu::stream()));
        }
    }
    return stats;
}

int compareValues(const Value& a, const Value& b) {
    auto& type = a.type();
    auto cmp = [](auto x, auto y) { return x < y ? -1 : (y < x ? 1 : 0); };
    switch (type.id()) {
    case TypeID::BOOL:
    case TypeID::UINT8: return cmp(a.get<uint8_t>(), b.get<uint8_t>());
    case TypeID::INT8: return cmp(a.get<int8_t>(), b.get<int8_t>());
    case TypeID::INT16: return cmp(a.get<int16_t>(), b.get<int16_t>());
    case TypeID::INT32:
    case TypeID::DATE: return cmp(a.get<int32_t>(), b.get<int32_t>());
    case TypeID::INT64:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ:
    case TypeID::INTERNAL_ID: return cmp(a.get<int64_t>(), b.get<int64_t>());
    case TypeID::INT128: return cmp(a.get<__int128>(), b.get<__int128>());
    case TypeID::UINT16: return cmp(a.get<uint16_t>(), b.get<uint16_t>());
    case TypeID::UINT32: return cmp(a.get<uint32_t>(), b.get<uint32_t>());
    case TypeID::UINT64: return cmp(a.get<uint64_t>(), b.get<uint64_t>());
    case TypeID::FLOAT: return cmp(a.get<float>(), b.get<float>());
    case TypeID::DOUBLE: return cmp(a.get<double>(), b.get<double>());
    case TypeID::DECIMAL:
        return type.precision() <= 18 ? cmp(a.get<int64_t>(), b.get<int64_t>())
                                      : cmp(a.get<__int128>(), b.get<__int128>());
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::JSON:
    case TypeID::UUID: return a.str().compare(b.str()) < 0 ? -1 : (a.str() == b.str() ? 0 : 1);
    default: return 0;
    }
}

void mergeStats(ColumnStats& into, const ColumnStats& from, const LogicalType& type) {
    into.nullCount += from.nullCount;
    into.distinctCount = std::max(into.distinctCount, from.distinctCount);
    if (!hasOrder(type)) {
        return;
    }
    if (!from.min.isNull() && (into.min.isNull() || compareValues(from.min, into.min) < 0)) {
        into.min = from.min;
    }
    if (!from.max.isNull() && (into.max.isNull() || compareValues(from.max, into.max) > 0)) {
        into.max = from.max;
    }
}

std::optional<ColumnStats> hostStats(const std::vector<Value>& values, size_t begin, size_t end,
    const LogicalType& type) {
    // The types computeStats handles with plain min / max / distinct_count and the host can compare.
    if (!hasOrder(type) || type.isNested() || type.id() == TypeID::INTERVAL || type.id() == TypeID::PERIOD ||
        type.id() == TypeID::UINT128 || type.id() == TypeID::UNION || type.id() == TypeID::BLOB ||
        type.id() == TypeID::JSON || type.id() == TypeID::UUID) {
        return std::nullopt; // the GPU orders these by their stored form, the host by text
    }
    const bool isFloat = type.id() == TypeID::FLOAT || type.id() == TypeID::DOUBLE;
    ColumnStats stats;
    stats.min = Value::null(type);
    stats.max = Value::null(type);
    std::vector<const Value*> present;
    bool nan = false;
    if (begin > end || end > values.size()) {
        return std::nullopt; // not the rows asked for: let the GPU compute
    }
    for (size_t i = begin; i < end; i++) {
        const auto& v = values[i];
        if (v.isNull()) {
            stats.nullCount++;
            continue;
        }
        if (!(v.type() == type)) {
            return std::nullopt;
        }
        if (isFloat && (type.id() == TypeID::FLOAT ? std::isnan(v.get<float>()) : std::isnan(v.get<double>()))) {
            nan = true;
            continue;
        }
        present.push_back(&v);
    }
    std::sort(present.begin(), present.end(),
        [](const Value* a, const Value* b) { return compareValues(*a, *b) < 0; });
    uint64_t distinct = 0;
    for (size_t i = 0; i < present.size(); i++) {
        if (i == 0 || compareValues(*present[i - 1], *present[i]) != 0) {
            distinct++;
        }
    }
    stats.distinctCount = distinct + (nan ? 1 : 0); // NAN_IS_VALID: NaN is one value
    if (!present.empty()) {
        stats.min = *present.front();
        stats.max = *present.back();
    }
    if (nan) { // as computeStats: with a NaN present the zone map admits every comparison
        constexpr double inf = std::numeric_limits<double>::infinity();
        stats.min = type.id() == TypeID::FLOAT ? Value::fixed(type, static_cast<float>(-inf)) : Value::fixed(type, -inf);
        stats.max = type.id() == TypeID::FLOAT ? Value::fixed(type, static_cast<float>(inf)) : Value::fixed(type, inf);
    }
    return stats;
}

namespace {
constexpr uint64_t KEY_LIKE_MIN_ROWS = 32;
// Distinct values of two parts with `a` and `b` distinct values: between max(a, b) and a + b. A column
// whose values were nearly all distinct (a key, a timestamp) keeps being so; otherwise the values repeat.
uint64_t combinedDistinct(uint64_t a, uint64_t aRows, uint64_t b, uint64_t rows) {
    // A few rows say nothing: a column filled one row per statement starts with one distinct value.
    const bool keyLike = aRows >= KEY_LIKE_MIN_ROWS && a * 10 >= aRows * 9;
    return std::min<uint64_t>(keyLike ? a + b : std::max(a, b), rows);
}
} // namespace

ColumnStats appendedStats(const ColumnStats& base, uint64_t baseRows, const ColumnStats& tail,
    uint64_t tailRows, const LogicalType& type) {
    ColumnStats out = base;
    out.nullCount = base.nullCount + tail.nullCount;
    if (hasOrder(type)) {
        if (!tail.min.isNull() && (out.min.isNull() || compareValues(tail.min, out.min) < 0)) {
            out.min = tail.min;
        }
        if (!tail.max.isNull() && (out.max.isNull() || compareValues(tail.max, out.max) > 0)) {
            out.max = tail.max;
        }
    }
    out.distinctCount = combinedDistinct(base.distinctCount, baseRows - std::min(baseRows, base.nullCount),
        tail.distinctCount, baseRows + tailRows);
    return out;
}

std::optional<ColumnStats> overwrittenStats(const ColumnStats& base, uint64_t numRows, const ColumnStats& written,
    bool anyWrittenValue, const LogicalType& type) {
    const uint64_t nulls = base.nullCount + written.nullCount;
    const bool allNull = base.nullCount >= numRows && !anyWrittenValue;
    if (!allNull && nulls > 0 && numRows < 2) {
        return std::nullopt; // no count is both above 0 and below numRows: recompute
    }
    ColumnStats out = base;
    if (hasOrder(type)) {
        if (!written.min.isNull() && (out.min.isNull() || compareValues(written.min, out.min) < 0)) {
            out.min = written.min;
        }
        if (!written.max.isNull() && (out.max.isNull() || compareValues(written.max, out.max) > 0)) {
            out.max = written.max;
        }
    }
    // IS NULL keeps a segment when nullCount > 0, IS NOT NULL when nullCount < numRows: an upper bound
    // that is below numRows unless the segment was all NULL and only NULLs were written.
    out.nullCount = allNull ? numRows : std::min<uint64_t>(nulls, numRows - 1);
    out.distinctCount = std::min<uint64_t>(std::max(base.distinctCount, written.distinctCount), numRows);
    return out;
}

std::unique_ptr<cudf::column> sequenceColumn(int64_t start, cudf::size_type count, int64_t step) {
    return gpu::int64Sequence(start, count, step);
}

std::vector<int64_t> int64ToHost(const cudf::column_view& column) {
    std::vector<int64_t> host(column.size());
    if (!host.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), column.data<int64_t>(),
            host.size() * sizeof(int64_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
        gpu::stream().sync();
    }
    return host;
}

std::unique_ptr<cudf::column> copyColumn(const cudf::column_view& view) {
    return std::make_unique<cudf::column>(view, gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> boolColumn(bool value, cudf::size_type count) {
    return gpu::boolConstant(value, count);
}

} // namespace creekdb::storage
