#include "processor/chunk_util.h"
#include "processor/transfer.h"

#include "expression/value_conversion.h"

#include <cstring>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

int Schema::indexOf(const std::string& name) const {
    for (size_t i = 0; i < names.size(); i++) {
        if (names[i] == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

int Schema::require(const std::string& name) const {
    auto i = indexOf(name);
    if (i < 0) {
        throw InternalException("column " + name + " is not in schema " + toString());
    }
    return i;
}

void Schema::add(std::string name, LogicalType type) {
    names.push_back(std::move(name));
    types.push_back(std::move(type));
}

std::string Schema::toString() const {
    std::string s = "(";
    for (size_t i = 0; i < names.size(); i++) {
        s += (i ? ", " : "") + names[i] + " " + types[i].toString();
    }
    return s + ")";
}

int columnIndex(const Chunk& chunk, const std::string& name) {
    for (size_t i = 0; i < chunk.names.size(); i++) {
        if (chunk.names[i] == name) {
            return static_cast<int>(i);
        }
    }
    throw InternalException("column " + name + " is not in the chunk");
}

Schema schemaOf(const Chunk& chunk) {
    return Schema{chunk.names, chunk.types};
}

// ---- empty columns -------------------------------------------------------------------------

static std::unique_ptr<cudf::column> emptyOffsets() {
    return cudf::make_empty_column(cudf::type_id::INT32);
}

std::unique_ptr<cudf::column> makeEmptyColumn(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP:
        return cudf::make_lists_column(0, emptyOffsets(), makeEmptyColumn(type.childType()), 0,
            rmm::device_buffer{});
    case TypeID::INTERVAL: {
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(cudf::make_empty_column(cudf::type_id::INT32));
        children.push_back(cudf::make_empty_column(cudf::type_id::INT32));
        children.push_back(cudf::make_empty_column(cudf::type_id::DURATION_MICROSECONDS));
        return cudf::make_structs_column(0, std::move(children), 0, rmm::device_buffer{});
    }
    case TypeID::PERIOD: {
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(cudf::make_empty_column(cudf::type_id::TIMESTAMP_MICROSECONDS));
        children.push_back(cudf::make_empty_column(cudf::type_id::TIMESTAMP_MICROSECONDS));
        return cudf::make_structs_column(0, std::move(children), 0, rmm::device_buffer{});
    }
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        std::vector<std::unique_ptr<cudf::column>> children;
        for (const auto& f : type.fields()) {
            children.push_back(makeEmptyColumn(*f.type));
        }
        return cudf::make_structs_column(0, std::move(children), 0, rmm::device_buffer{});
    }
    case TypeID::UINT128: {
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(cudf::make_empty_column(cudf::type_id::UINT64));
        children.push_back(cudf::make_empty_column(cudf::type_id::UINT64));
        return cudf::make_structs_column(0, std::move(children), 0, rmm::device_buffer{});
    }
    case TypeID::UNION: {
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(cudf::make_empty_column(cudf::type_id::UINT8));
        for (const auto& f : type.fields()) {
            children.push_back(makeEmptyColumn(*f.type));
        }
        return cudf::make_structs_column(0, std::move(children), 0, rmm::device_buffer{});
    }
    case TypeID::ANY:
        // NULLs of unresolved type are carried as INT8.
        return cudf::make_empty_column(cudf::type_id::INT8);
    default:
        return cudf::make_empty_column(toCudfType(type));
    }
}

Chunk makeEmptyChunk(const Schema& schema) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (const auto& t : schema.types) {
        columns.push_back(makeEmptyColumn(t));
    }
    return Chunk{std::make_unique<cudf::table>(std::move(columns)), schema.names, schema.types};
}

Chunk makeChunk(std::unique_ptr<cudf::table> table, const Schema& schema) {
    if (table->num_columns() != static_cast<cudf::size_type>(schema.size())) {
        throw InternalException("makeChunk: " + std::to_string(table->num_columns()) +
                                " columns for schema " + schema.toString());
    }
    return Chunk{std::move(table), schema.names, schema.types};
}

Chunk concatChunks(std::vector<Chunk>& chunks, const Schema& schema) {
    if (chunks.empty()) {
        return makeEmptyChunk(schema);
    }
    if (chunks.size() == 1) {
        auto c = std::move(chunks[0]);
        chunks.clear();
        return c;
    }
    std::vector<cudf::table_view> views;
    for (auto& c : chunks) {
        views.push_back(c.table->view());
    }
    auto table = cudf::concatenate(views, gpu::stream());
    chunks.clear();
    return Chunk{std::move(table), schema.names, schema.types};
}

std::unique_ptr<cudf::table> gatherTable(const cudf::table_view& table,
    const cudf::column_view& map, bool nullify) {
    if (nullify) {
        return cudf::gather(table, map, cudf::out_of_bounds_policy::NULLIFY,
            cudf::negative_index_policy::NOT_ALLOWED, gpu::stream());
    }
    if (gpu::canGatherFast(table, map)) {
        if (auto fast = gpu::gatherFast(table, map)) {
            return fast;
        }
    }
    return cudf::gather(table, map, cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
}

std::unique_ptr<cudf::column> sequenceColumn(cudf::size_type n, int64_t start) {
    return gpu::int64Sequence(start, n);
}

std::unique_ptr<cudf::column> boolColumn(bool value, cudf::size_type n) {
    return gpu::boolConstant(value, n);
}

std::unique_ptr<cudf::column> constantColumn(const Value& value, cudf::size_type n) {
    auto one = makeColumn({value}, value.type());
    if (n == 1) {
        return one;
    }
    if (one->null_count() == 0 && gpu::canRepeatFirstRow(one->type())) {
        return gpu::repeatFirstRow(one->view(), n);
    }
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
    auto map = cudf::make_column_from_scalar(zero, n, gpu::stream());
    auto t = cudf::gather(cudf::table_view({one->view()}), map->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
    return std::move(t->release()[0]);
}

// ---- host -> device ------------------------------------------------------------------------

namespace {

template<typename T>
T valueAs(const Value& v) {
    switch (v.type().id()) {
    case TypeID::BOOL: return static_cast<T>(v.get<uint8_t>());
    case TypeID::INT8: return static_cast<T>(v.get<int8_t>());
    case TypeID::INT16: return static_cast<T>(v.get<int16_t>());
    case TypeID::INT32:
    case TypeID::DATE: return static_cast<T>(v.get<int32_t>());
    case TypeID::INT64:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ:
    case TypeID::INTERNAL_ID: return static_cast<T>(v.get<int64_t>());
    case TypeID::INT128: return static_cast<T>(v.get<__int128>());
    case TypeID::UINT128: return static_cast<T>(v.get<unsigned __int128>());
    case TypeID::UINT8: return static_cast<T>(v.get<uint8_t>());
    case TypeID::UINT16: return static_cast<T>(v.get<uint16_t>());
    case TypeID::UINT32: return static_cast<T>(v.get<uint32_t>());
    case TypeID::UINT64: return static_cast<T>(v.get<uint64_t>());
    case TypeID::FLOAT: return static_cast<T>(v.get<float>());
    case TypeID::DOUBLE: return static_cast<T>(v.get<double>());
    case TypeID::DECIMAL:
        return static_cast<T>(v.type().precision() <= 18 ? static_cast<__int128>(v.get<int64_t>())
                                                         : v.get<__int128>());
    default:
        throw ConversionException("Cannot convert " + v.type().toString() + " to a number.");
    }
}

rmm::device_buffer toDevice(const void* data, size_t bytes) {
    rmm::device_buffer buffer(bytes, gpu::stream(), gpu::memoryResource());
    if (bytes > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(buffer.data(), data, bytes, cudaMemcpyHostToDevice,
            gpu::stream().get()));
    }
    return buffer;
}

// Validity bitmask for values; empty buffer when nothing is null.
std::pair<rmm::device_buffer, cudf::size_type> nullMask(const std::vector<Value>& values) {
    cudf::size_type nulls = 0;
    std::vector<cudf::bitmask_type> words(cudf::num_bitmask_words(values.size()), 0);
    for (size_t i = 0; i < values.size(); i++) {
        if (values[i].isNull()) {
            nulls++;
        } else {
            words[i / 32] |= cudf::bitmask_type{1} << (i % 32);
        }
    }
    if (nulls == 0) {
        return {rmm::device_buffer{}, 0};
    }
    auto bytes = cudf::bitmask_allocation_size_bytes(values.size());
    words.resize(bytes / sizeof(cudf::bitmask_type), 0);
    return {toDevice(words.data(), bytes), nulls};
}

template<typename T>
std::unique_ptr<cudf::column> fixedColumn(const std::vector<Value>& values, cudf::data_type type) {
    std::vector<T> host(values.size());
    for (size_t i = 0; i < values.size(); i++) {
        if (!values[i].isNull()) {
            host[i] = valueAs<T>(values[i]);
        }
    }
    auto [mask, nulls] = nullMask(values);
    auto n = static_cast<cudf::size_type>(values.size());
    return std::make_unique<cudf::column>(type, n, toDevice(host.data(), host.size() * sizeof(T)),
        std::move(mask), nulls);
}

std::unique_ptr<cudf::column> offsetsColumn(const std::vector<int32_t>& offsets) {
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(offsets.size()),
        toDevice(offsets.data(), offsets.size() * sizeof(int32_t)), rmm::device_buffer{}, 0);
}

std::unique_ptr<cudf::column> structColumn(const std::vector<Value>& values,
    const std::vector<LogicalType>& fieldTypes) {
    std::vector<std::unique_ptr<cudf::column>> children;
    for (size_t f = 0; f < fieldTypes.size(); f++) {
        std::vector<Value> field;
        field.reserve(values.size());
        for (const auto& v : values) {
            field.push_back(v.isNull() || f >= v.children().size() ? Value::null(fieldTypes[f])
                                                                   : v.children()[f]);
        }
        children.push_back(makeColumn(field, fieldTypes[f]));
    }
    auto [mask, nulls] = nullMask(values);
    return cudf::make_structs_column(static_cast<cudf::size_type>(values.size()),
        std::move(children), nulls, std::move(mask), gpu::stream());
}

std::vector<LogicalType> structFieldTypes(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::INTERVAL: return {TypeID::INT32, TypeID::INT32, TypeID::INT64};
    case TypeID::PERIOD: return {TypeID::TIMESTAMP, TypeID::TIMESTAMP};
    case TypeID::UNION: {
        std::vector<LogicalType> types{TypeID::UINT8};
        for (const auto& f : type.fields()) {
            types.push_back(*f.type);
        }
        return types;
    }
    default: {
        std::vector<LogicalType> types;
        for (const auto& f : type.fields()) {
            types.push_back(*f.type);
        }
        return types;
    }
    }
}

} // namespace

std::unique_ptr<cudf::column> makeColumn(const std::vector<Value>& values, const LogicalType& type) {
    auto n = static_cast<cudf::size_type>(values.size());
    auto cudfType = toCudfType(type);
    switch (type.id()) {
    case TypeID::ANY: {
        std::vector<Value> nulls(values.size(), Value::null(TypeID::INT8));
        return fixedColumn<int8_t>(nulls, cudf::data_type{cudf::type_id::INT8});
    }
    case TypeID::BOOL: return fixedColumn<uint8_t>(values, cudfType);
    case TypeID::INT8: return fixedColumn<int8_t>(values, cudfType);
    case TypeID::INT16: return fixedColumn<int16_t>(values, cudfType);
    case TypeID::INT32: return fixedColumn<int32_t>(values, cudfType);
    case TypeID::INT64:
    case TypeID::INTERNAL_ID:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ: return fixedColumn<int64_t>(values, cudfType);
    case TypeID::INT128: return fixedColumn<__int128>(values, cudfType);
    case TypeID::UINT128: {
        // STRUCT(hi UINT64, lo UINT64)
        std::vector<Value> hi, lo;
        for (const auto& v : values) {
            if (v.isNull()) {
                hi.push_back(Value::null(TypeID::UINT64));
                lo.push_back(Value::null(TypeID::UINT64));
            } else {
                auto x = valueAs<unsigned __int128>(v);
                hi.push_back(Value::fixed(LogicalType{TypeID::UINT64}, static_cast<uint64_t>(x >> 64)));
                lo.push_back(Value::fixed(LogicalType{TypeID::UINT64}, static_cast<uint64_t>(x)));
            }
        }
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(fixedColumn<uint64_t>(hi, cudf::data_type{cudf::type_id::UINT64}));
        children.push_back(fixedColumn<uint64_t>(lo, cudf::data_type{cudf::type_id::UINT64}));
        auto [mask, nulls] = nullMask(values);
        return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask), gpu::stream());
    }
    case TypeID::UNION: return structColumn(values, structFieldTypes(type));
    case TypeID::DATE: return fixedColumn<int32_t>(values, cudfType);
    case TypeID::UINT8: return fixedColumn<uint8_t>(values, cudfType);
    case TypeID::UINT16: return fixedColumn<uint16_t>(values, cudfType);
    case TypeID::UINT32: return fixedColumn<uint32_t>(values, cudfType);
    case TypeID::UINT64: return fixedColumn<uint64_t>(values, cudfType);
    case TypeID::FLOAT: return fixedColumn<float>(values, cudfType);
    case TypeID::DOUBLE: return fixedColumn<double>(values, cudfType);
    case TypeID::DECIMAL:
        if (type.precision() <= 9) {
            return fixedColumn<int32_t>(values, cudfType);
        }
        if (type.precision() <= 18) {
            return fixedColumn<int64_t>(values, cudfType);
        }
        return fixedColumn<__int128>(values, cudfType);
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::JSON:
    case TypeID::UUID: {
        std::vector<int32_t> offsets{0};
        std::string chars;
        for (const auto& v : values) {
            if (!v.isNull()) {
                chars += v.str();
            }
            offsets.push_back(static_cast<int32_t>(chars.size()));
        }
        auto [mask, nulls] = nullMask(values);
        return cudf::make_strings_column(n, offsetsColumn(offsets),
            toDevice(chars.data(), chars.size()), nulls, std::move(mask));
    }
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: {
        std::vector<int32_t> offsets{0};
        std::vector<Value> elements;
        for (const auto& v : values) {
            if (!v.isNull()) {
                for (const auto& c : v.children()) {
                    elements.push_back(c);
                }
            }
            offsets.push_back(static_cast<int32_t>(elements.size()));
        }
        auto child = makeColumn(elements, type.childType());
        auto [mask, nulls] = nullMask(values);
        return cudf::make_lists_column(n, offsetsColumn(offsets), std::move(child), nulls,
            std::move(mask));
    }
    case TypeID::INTERVAL: {
        // micros is DURATION_MICROSECONDS on the device.
        std::vector<std::unique_ptr<cudf::column>> children;
        std::vector<Value> months, days, micros;
        for (const auto& v : values) {
            bool null = v.isNull();
            months.push_back(null ? Value::null(TypeID::INT32) : v.children()[0]);
            days.push_back(null ? Value::null(TypeID::INT32) : v.children()[1]);
            micros.push_back(null ? Value::null(TypeID::INT64) : v.children()[2]);
        }
        children.push_back(fixedColumn<int32_t>(months, cudf::data_type{cudf::type_id::INT32}));
        children.push_back(fixedColumn<int32_t>(days, cudf::data_type{cudf::type_id::INT32}));
        children.push_back(
            fixedColumn<int64_t>(micros, cudf::data_type{cudf::type_id::DURATION_MICROSECONDS}));
        auto [mask, nulls] = nullMask(values);
        return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask),
            gpu::stream());
    }
    case TypeID::PERIOD:
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: return structColumn(values, structFieldTypes(type));
    }
    throw NotImplementedException("makeColumn: " + type.toString());
}

// ---- device -> host ------------------------------------------------------------------------

namespace {

template<typename T>
std::vector<T> copyRange(const T* device, size_t count) {
    std::vector<T> host(count);
    if (count > 0) {
        // OP-19: large ranges come through pinned memory.
        copyToHost(host.data(), device, count * sizeof(T));
    }
    return host;
}

// Validity of each row of column (true = valid).
std::vector<bool> validity(const cudf::column_view& column) {
    std::vector<bool> valid(column.size(), true);
    if (!column.nullable() || column.null_count() == 0) {
        return valid;
    }
    auto begin = column.offset();
    auto firstWord = begin / 32;
    auto lastWord = (begin + column.size() + 31) / 32;
    auto words = copyRange(column.null_mask() + firstWord, lastWord - firstWord);
    for (cudf::size_type i = 0; i < column.size(); i++) {
        auto bit = begin + i - firstWord * 32;
        valid[i] = (words[bit / 32] >> (bit % 32)) & 1;
    }
    return valid;
}

template<typename DeviceT, typename ValueT>
std::vector<Value> numericToHost(const cudf::column_view& column, const LogicalType& type) {
    auto data = copyRange(column.data<DeviceT>(), column.size());
    auto valid = validity(column);
    std::vector<Value> out;
    out.reserve(column.size());
    for (cudf::size_type i = 0; i < column.size(); i++) {
        out.push_back(valid[i] ? Value::fixed(type, static_cast<ValueT>(data[i]))
                               : Value::null(type));
    }
    return out;
}

std::vector<int64_t> offsetsToHost(const cudf::column_view& offsets, cudf::size_type first,
    cudf::size_type count) {
    std::vector<int64_t> out(count);
    if (offsets.type().id() == cudf::type_id::INT64) {
        auto h = copyRange(offsets.data<int64_t>() + first, count);
        std::copy(h.begin(), h.end(), out.begin());
    } else {
        auto h = copyRange(offsets.data<int32_t>() + first, count);
        std::copy(h.begin(), h.end(), out.begin());
    }
    return out;
}

std::vector<Value> stringsToHost(const cudf::column_view& column, const LogicalType& type) {
    std::vector<Value> out;
    out.reserve(column.size());
    if (column.size() == 0) {
        return out;
    }
    cudf::strings_column_view s(column);
    auto offsets = offsetsToHost(s.offsets(), column.offset(), column.size() + 1);
    auto valid = validity(column);
    auto chars = copyRange(s.chars_begin(gpu::stream()) + offsets.front(),
        static_cast<size_t>(offsets.back() - offsets.front()));
    for (cudf::size_type i = 0; i < column.size(); i++) {
        if (!valid[i]) {
            out.push_back(Value::null(type));
        } else {
            out.push_back(Value::text(type, std::string(chars.data() + offsets[i] - offsets[0],
                                                static_cast<size_t>(offsets[i + 1] - offsets[i]))));
        }
    }
    return out;
}

std::vector<Value> structToHost(const cudf::column_view& column, const LogicalType& type,
    const std::vector<LogicalType>& fieldTypes) {
    cudf::structs_column_view s(column);
    std::vector<std::vector<Value>> fields;
    for (size_t f = 0; f < fieldTypes.size(); f++) {
        fields.push_back(copyColumnToHost(s.get_sliced_child(static_cast<int>(f), gpu::stream()),
            fieldTypes[f]));
    }
    auto valid = validity(column);
    std::vector<Value> out;
    out.reserve(column.size());
    for (cudf::size_type i = 0; i < column.size(); i++) {
        if (!valid[i]) {
            out.push_back(Value::null(type));
            continue;
        }
        std::vector<Value> children;
        for (auto& f : fields) {
            children.push_back(std::move(f[i]));
        }
        out.push_back(Value::nested(type, std::move(children)));
    }
    return out;
}

} // namespace

std::vector<Value> copyColumnToHost(const cudf::column_view& column, const LogicalType& type) {
    switch (type.id()) {
    case TypeID::ANY: return std::vector<Value>(column.size(), Value::null(type));
    case TypeID::BOOL: return numericToHost<uint8_t, uint8_t>(column, type);
    case TypeID::INT8: return numericToHost<int8_t, int8_t>(column, type);
    case TypeID::INT16: return numericToHost<int16_t, int16_t>(column, type);
    case TypeID::INT32:
    case TypeID::DATE: return numericToHost<int32_t, int32_t>(column, type);
    case TypeID::INT64:
    case TypeID::INTERNAL_ID:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ: return numericToHost<int64_t, int64_t>(column, type);
    case TypeID::INT128: return numericToHost<__int128, __int128>(column, type);
    case TypeID::UINT128: {
        cudf::structs_column_view s(column);
        auto hi = copyColumnToHost(s.get_sliced_child(0, gpu::stream()), TypeID::UINT64);
        auto lo = copyColumnToHost(s.get_sliced_child(1, gpu::stream()), TypeID::UINT64);
        auto valid = validity(column);
        std::vector<Value> out;
        for (cudf::size_type i = 0; i < column.size(); i++) {
            if (!valid[i]) {
                out.push_back(Value::null(type));
                continue;
            }
            auto x = (static_cast<unsigned __int128>(hi[i].get<uint64_t>()) << 64) | lo[i].get<uint64_t>();
            out.push_back(Value::fixed(type, x));
        }
        return out;
    }
    case TypeID::UNION: return structToHost(column, type, structFieldTypes(type));
    case TypeID::UINT8: return numericToHost<uint8_t, uint8_t>(column, type);
    case TypeID::UINT16: return numericToHost<uint16_t, uint16_t>(column, type);
    case TypeID::UINT32: return numericToHost<uint32_t, uint32_t>(column, type);
    case TypeID::UINT64: return numericToHost<uint64_t, uint64_t>(column, type);
    case TypeID::FLOAT: return numericToHost<float, float>(column, type);
    case TypeID::DOUBLE: return numericToHost<double, double>(column, type);
    case TypeID::DECIMAL:
        if (type.precision() <= 9) {
            return numericToHost<int32_t, int64_t>(column, type);
        }
        if (type.precision() <= 18) {
            return numericToHost<int64_t, int64_t>(column, type);
        }
        return numericToHost<__int128, __int128>(column, type);
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::JSON:
    case TypeID::UUID: return stringsToHost(column, type);
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: {
        std::vector<Value> out;
        out.reserve(column.size());
        if (column.size() == 0) {
            return out;
        }
        cudf::lists_column_view l(column);
        auto offsets = offsetsToHost(l.offsets(), column.offset(), column.size() + 1);
        auto child = cudf::slice(l.child(), {static_cast<cudf::size_type>(offsets.front()),
                                                static_cast<cudf::size_type>(offsets.back())})[0];
        auto elements = copyColumnToHost(child, type.childType());
        auto valid = validity(column);
        for (cudf::size_type i = 0; i < column.size(); i++) {
            if (!valid[i]) {
                out.push_back(Value::null(type));
                continue;
            }
            std::vector<Value> children(elements.begin() + (offsets[i] - offsets[0]),
                elements.begin() + (offsets[i + 1] - offsets[0]));
            out.push_back(Value::nested(type, std::move(children)));
        }
        return out;
    }
    case TypeID::INTERVAL:
    case TypeID::PERIOD:
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: return structToHost(column, type, structFieldTypes(type));
    }
    throw NotImplementedException("copyColumnToHost: " + type.toString());
}

std::vector<std::vector<Value>> copyTableToHost(const cudf::table_view& table,
    const std::vector<LogicalType>& types) {
    std::vector<std::vector<Value>> columns;
    for (cudf::size_type c = 0; c < table.num_columns(); c++) {
        columns.push_back(copyColumnToHost(table.column(c), types[c]));
    }
    std::vector<std::vector<Value>> rows(table.num_rows());
    for (cudf::size_type r = 0; r < table.num_rows(); r++) {
        for (auto& col : columns) {
            rows[r].push_back(std::move(col[r]));
        }
    }
    return rows;
}

std::vector<int64_t> copyInt64ToHost(const cudf::column_view& column) {
    if (column.type().id() == cudf::type_id::INT32) {
        auto h = copyRange(column.data<int32_t>(), column.size());
        return {h.begin(), h.end()};
    }
    return copyRange(column.data<int64_t>(), column.size());
}

} // namespace creekdb::processor
