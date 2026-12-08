#include "expression/value_conversion.h"

#include <cstring>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/device_buffer.hpp>

#include "common/cudf_types.h"
#include "common/fast_column.h"
#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb {

std::vector<LogicalType> structChildTypes(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::INTERVAL: return {TypeID::INT32, TypeID::INT32, TypeID::INT64};
    case TypeID::PERIOD: return {TypeID::TIMESTAMP, TypeID::TIMESTAMP};
    case TypeID::UINT128: return {TypeID::UINT64, TypeID::UINT64}; // hi, lo
    case TypeID::UNION: {
        std::vector<LogicalType> types{LogicalType(TypeID::UINT8)}; // tag
        for (const auto& f : type.fields()) {
            types.push_back(*f.type);
        }
        return types;
    }
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        std::vector<LogicalType> types;
        for (const auto& f : type.fields()) {
            types.push_back(*f.type);
        }
        return types;
    }
    default: throw InternalException("structChildTypes of " + type.toString());
    }
}

namespace {

// The device type of child `i` of a STRUCT-backed logical type (INTERVAL micros are durations).
cudf::data_type childCudfType(const LogicalType& parent, size_t i, const LogicalType& child) {
    if (parent.id() == TypeID::INTERVAL && i == 2) {
        return cudf::data_type{cudf::type_id::DURATION_MICROSECONDS};
    }
    return toCudfType(child);
}

// A column copied to the host with its offset applied: row i of the view is row i here.
struct HostColumn {
    cudf::size_type size = 0;
    std::vector<uint8_t> valid; // one byte per row
    std::vector<uint8_t> data;  // fixed width: size * width bytes
    std::vector<int64_t> offsets; // strings and lists: size + 1, starting at 0
    std::string chars;
    std::vector<HostColumn> children;
};

void copyToHost(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    GG_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, gpu::stream().get()));
}

// Offsets [first, first + count] of an INT32 or INT64 offsets column, rebased to start at 0.
std::vector<int64_t> fetchOffsets(cudf::column_view offsets, cudf::size_type first,
    cudf::size_type count) {
    std::vector<int64_t> out(count + 1, 0);
    if (offsets.size() == 0) {
        return out;
    }
    if (offsets.type().id() == cudf::type_id::INT64) {
        copyToHost(out.data(), offsets.data<int64_t>() + first, (count + 1) * sizeof(int64_t));
        gpu::stream().sync();
    } else {
        std::vector<int32_t> tmp(count + 1);
        copyToHost(tmp.data(), offsets.data<int32_t>() + first, (count + 1) * sizeof(int32_t));
        gpu::stream().sync();
        for (size_t i = 0; i < tmp.size(); i++) {
            out[i] = tmp[i];
        }
    }
    const auto base = out[0];
    for (auto& o : out) {
        o -= base;
    }
    return out;
}

HostColumn fetch(cudf::column_view v) {
    HostColumn h;
    h.size = v.size();
    h.valid.assign(h.size, 1);
    if (h.size == 0) {
        return h;
    }
    if (v.type().id() == cudf::type_id::EMPTY) {
        h.valid.assign(h.size, 0);
        return h;
    }
    if (v.nullable() && v.null_count() > 0) {
        auto mask = cudf::copy_bitmask(v, gpu::stream(), gpu::memoryResource());
        std::vector<cudf::bitmask_type> words(mask.size() / sizeof(cudf::bitmask_type));
        copyToHost(words.data(), mask.data(), mask.size());
        gpu::stream().sync();
        for (cudf::size_type i = 0; i < h.size; i++) {
            h.valid[i] = (words[i / 32] >> (i % 32)) & 1;
        }
    }
    const auto id = v.type().id();
    if (cudf::is_fixed_width(v.type())) {
        const auto width = cudf::size_of(v.type());
        h.data.resize(static_cast<size_t>(h.size) * width);
        copyToHost(h.data.data(), v.head<uint8_t>() + static_cast<size_t>(v.offset()) * width,
            h.data.size());
        gpu::stream().sync();
    } else if (id == cudf::type_id::STRING) {
        cudf::strings_column_view s(v);
        h.offsets = fetchOffsets(s.offsets(), v.offset(), h.size);
        // First char of the slice.
        int64_t begin = 0;
        if (s.offsets().type().id() == cudf::type_id::INT64) {
            copyToHost(&begin, s.offsets().data<int64_t>() + v.offset(), sizeof(int64_t));
        } else {
            int32_t b = 0;
            copyToHost(&b, s.offsets().data<int32_t>() + v.offset(), sizeof(int32_t));
            gpu::stream().sync();
            begin = b;
        }
        gpu::stream().sync();
        h.chars.resize(h.offsets.back());
        copyToHost(h.chars.data(), v.head<char>() + begin, h.chars.size());
        gpu::stream().sync();
    } else if (id == cudf::type_id::LIST) {
        cudf::lists_column_view l(v);
        // offsets() is the unsliced offsets child.
        auto offsetsCol = l.offsets();
        std::vector<int32_t> raw(h.size + 1);
        copyToHost(raw.data(), offsetsCol.data<int32_t>() + v.offset(), raw.size() * sizeof(int32_t));
        gpu::stream().sync();
        h.offsets.resize(raw.size());
        for (size_t i = 0; i < raw.size(); i++) {
            h.offsets[i] = raw[i] - raw[0];
        }
        auto child = cudf::slice(l.child(), {raw.front(), raw.back()}, gpu::stream()).front();
        h.children.push_back(fetch(child));
    } else if (id == cudf::type_id::STRUCT) {
        cudf::structs_column_view s(v);
        for (cudf::size_type i = 0; i < v.num_children(); i++) {
            h.children.push_back(fetch(s.get_sliced_child(i, gpu::stream())));
        }
    } else {
        throw InternalException("toValues: unsupported cuDF type " +
                                std::to_string(static_cast<int>(id)));
    }
    return h;
}

template<typename T>
T load(const HostColumn& h, cudf::size_type i) {
    T v;
    std::memcpy(&v, h.data.data() + static_cast<size_t>(i) * sizeof(T), sizeof(T));
    return v;
}

Value hostValue(const HostColumn& h, const LogicalType& type, cudf::size_type i) {
    if (!h.valid[i] || type.id() == TypeID::ANY) {
        return Value::null(type);
    }
    switch (type.id()) {
    case TypeID::BOOL: return Value::fixed(type, static_cast<uint8_t>(load<uint8_t>(h, i) != 0));
    case TypeID::INT8: return Value::fixed(type, load<int8_t>(h, i));
    case TypeID::INT16: return Value::fixed(type, load<int16_t>(h, i));
    case TypeID::INT32: return Value::fixed(type, load<int32_t>(h, i));
    case TypeID::INT64:
    case TypeID::INTERNAL_ID:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ: return Value::fixed(type, load<int64_t>(h, i));
    case TypeID::INT128: return Value::fixed(type, load<__int128>(h, i));
    case TypeID::UINT128: {
        // STRUCT(hi, lo) on the device, one 128-bit number in a Value.
        const auto hi = load<uint64_t>(h.children[0], i);
        const auto lo = load<uint64_t>(h.children[1], i);
        return Value::fixed(type, (static_cast<unsigned __int128>(hi) << 64) | lo);
    }
    case TypeID::UINT8: return Value::fixed(type, load<uint8_t>(h, i));
    case TypeID::UINT16: return Value::fixed(type, load<uint16_t>(h, i));
    case TypeID::UINT32: return Value::fixed(type, load<uint32_t>(h, i));
    case TypeID::UINT64: return Value::fixed(type, load<uint64_t>(h, i));
    case TypeID::FLOAT: return Value::fixed(type, load<float>(h, i));
    case TypeID::DOUBLE: return Value::fixed(type, load<double>(h, i));
    case TypeID::DATE: return Value::fixed(type, load<int32_t>(h, i));
    case TypeID::DECIMAL:
        if (type.precision() <= 9) {
            return Value::fixed(type, static_cast<int64_t>(load<int32_t>(h, i)));
        }
        if (type.precision() <= 18) {
            return Value::fixed(type, load<int64_t>(h, i));
        }
        return Value::fixed(type, load<__int128>(h, i));
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::JSON:
    case TypeID::UUID:
        return Value::text(type, h.chars.substr(h.offsets[i], h.offsets[i + 1] - h.offsets[i]));
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: {
        std::vector<Value> elements;
        const auto& child = type.childType();
        for (auto j = h.offsets[i]; j < h.offsets[i + 1]; j++) {
            elements.push_back(hostValue(h.children[0], child, static_cast<cudf::size_type>(j)));
        }
        return Value::nested(type, std::move(elements));
    }
    case TypeID::INTERVAL:
    case TypeID::PERIOD:
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH:
    case TypeID::UNION: {
        auto childTypes = structChildTypes(type);
        std::vector<Value> fields;
        for (size_t f = 0; f < childTypes.size(); f++) {
            fields.push_back(hostValue(h.children[f], childTypes[f], i));
        }
        return Value::nested(type, std::move(fields));
    }
    case TypeID::ANY: return Value::null(type);
    }
    throw InternalException("toValues: unknown type");
}

// ---------------------------------------------------------------------------------------------
// Host -> device

rmm::device_buffer upload(const void* data, size_t bytes) {
    return rmm::device_buffer(data, bytes, gpu::stream(), gpu::memoryResource());
}

// Null mask buffer and null count for `valid`; empty buffer when nothing is NULL.
std::pair<rmm::device_buffer, cudf::size_type> makeMask(const std::vector<uint8_t>& valid) {
    cudf::size_type nulls = 0;
    std::vector<cudf::bitmask_type> words(cudf::num_bitmask_words(valid.size()), 0);
    for (size_t i = 0; i < valid.size(); i++) {
        if (valid[i]) {
            words[i / 32] |= cudf::bitmask_type{1} << (i % 32);
        } else {
            nulls++;
        }
    }
    if (nulls == 0) {
        return {rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()}, 0};
    }
    // cuDF expects masks padded to 64 bytes.
    std::vector<uint8_t> padded(cudf::bitmask_allocation_size_bytes(valid.size()), 0);
    std::memcpy(padded.data(), words.data(), words.size() * sizeof(cudf::bitmask_type));
    return {upload(padded.data(), padded.size()), nulls};
}

bool sameShape(const LogicalType& a, const LogicalType& b) {
    if (a.id() == TypeID::ANY || b.id() == TypeID::ANY) {
        return true;
    }
    if (a.id() != b.id()) {
        return false;
    }
    switch (a.id()) {
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: return sameShape(a.childType(), b.childType());
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        if (a.fields().size() != b.fields().size()) {
            return false;
        }
        for (size_t i = 0; i < a.fields().size(); i++) {
            if (!sameShape(*a.fields()[i].type, *b.fields()[i].type)) {
                return false;
            }
        }
        return true;
    }
    default: return a == b || (a.id() == TypeID::DECIMAL && a.scale() == b.scale());
    }
}

template<typename T>
void store(std::vector<uint8_t>& data, size_t i, T v) {
    std::memcpy(data.data() + i * sizeof(T), &v, sizeof(T));
}

std::unique_ptr<cudf::column> buildColumn(const std::vector<const Value*>& values,
    const LogicalType& type, cudf::data_type cudfType, bool nested = false) {
    const auto n = static_cast<cudf::size_type>(values.size());
    std::vector<uint8_t> valid(n);
    for (cudf::size_type i = 0; i < n; i++) {
        valid[i] = !values[i]->isNull();
        if (valid[i] && !sameShape(values[i]->type(), type)) {
            throw InternalException("toColumn: value of type " + values[i]->type().toString() +
                                    " in a column of type " + type.toString());
        }
    }
    auto [mask, nulls] = makeMask(valid);
    if (type.id() == TypeID::ANY) {
        if (nested) {
            // Inside LIST / STRUCT an untyped NULL is an all-NULL INT8 child: cuDF's nested
            // operations do not accept EMPTY children.
            return cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT8}, n,
                cudf::mask_state::ALL_NULL, gpu::stream(), gpu::memoryResource());
        }
        return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::EMPTY}, n,
            rmm::device_buffer{}, rmm::device_buffer{}, n);
    }
    if (cudf::is_fixed_width(cudfType)) {
        const auto width = cudf::size_of(cudfType);
        std::vector<uint8_t> data(static_cast<size_t>(n) * width, 0);
        for (cudf::size_type i = 0; i < n; i++) {
            if (!valid[i]) {
                continue;
            }
            const Value& v = *values[i];
            switch (type.id()) {
            case TypeID::BOOL: store(data, i, static_cast<uint8_t>(v.get<uint8_t>() != 0)); break;
            case TypeID::DECIMAL:
                if (type.precision() <= 9) {
                    store(data, i, static_cast<int32_t>(v.get<int64_t>()));
                } else if (type.precision() <= 18) {
                    store(data, i, v.get<int64_t>());
                } else {
                    store(data, i, v.get<__int128>());
                }
                break;
            default: {
                // Value keeps fixed-width types inline in their device representation.
                auto raw = v.get<std::array<uint8_t, 16>>();
                std::memcpy(data.data() + static_cast<size_t>(i) * width, raw.data(), width);
                break;
            }
            }
        }
        return std::make_unique<cudf::column>(cudfType, n, upload(data.data(), data.size()),
            std::move(mask), nulls);
    }
    switch (cudfType.id()) {
    case cudf::type_id::STRING: {
        std::vector<int32_t> offsets(n + 1, 0);
        std::string chars;
        for (cudf::size_type i = 0; i < n; i++) {
            if (valid[i]) {
                chars += values[i]->str();
            }
            offsets[i + 1] = static_cast<int32_t>(chars.size());
        }
        auto offsetsCol = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
            n + 1, upload(offsets.data(), offsets.size() * sizeof(int32_t)), rmm::device_buffer{},
            0);
        return cudf::make_strings_column(n, std::move(offsetsCol),
            upload(chars.data(), chars.size()), nulls, std::move(mask));
    }
    case cudf::type_id::LIST: {
        std::vector<int32_t> offsets(n + 1, 0);
        std::vector<const Value*> elements;
        for (cudf::size_type i = 0; i < n; i++) {
            if (valid[i]) {
                for (const auto& c : values[i]->children()) {
                    elements.push_back(&c);
                }
            }
            offsets[i + 1] = static_cast<int32_t>(elements.size());
        }
        const auto& childType = type.childType();
        auto child = buildColumn(elements, childType, toCudfType(childType), true);
        auto offsetsCol = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
            n + 1, upload(offsets.data(), offsets.size() * sizeof(int32_t)), rmm::device_buffer{},
            0);
        return cudf::make_lists_column(n, std::move(offsetsCol), std::move(child), nulls,
            std::move(mask));
    }
    case cudf::type_id::STRUCT: {
        if (type.id() == TypeID::UINT128) {
            std::vector<uint8_t> hi(static_cast<size_t>(n) * 8, 0), lo(static_cast<size_t>(n) * 8, 0);
            for (cudf::size_type i = 0; i < n; i++) {
                if (valid[i]) {
                    const auto v = values[i]->get<unsigned __int128>();
                    store(hi, i, static_cast<uint64_t>(v >> 64));
                    store(lo, i, static_cast<uint64_t>(v));
                }
            }
            std::vector<std::unique_ptr<cudf::column>> children;
            const auto u64 = cudf::data_type{cudf::type_id::UINT64};
            children.push_back(std::make_unique<cudf::column>(u64, n, upload(hi.data(), hi.size()),
                rmm::device_buffer{}, 0));
            children.push_back(std::make_unique<cudf::column>(u64, n, upload(lo.data(), lo.size()),
                rmm::device_buffer{}, 0));
            return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask),
                gpu::stream(), gpu::memoryResource());
        }
        auto childTypes = structChildTypes(type);
        std::vector<std::unique_ptr<cudf::column>> children;
        static const Value nullValue;
        for (size_t f = 0; f < childTypes.size(); f++) {
            std::vector<const Value*> fieldValues(n);
            for (cudf::size_type i = 0; i < n; i++) {
                fieldValues[i] = valid[i] ? &values[i]->children()[f] : &nullValue;
            }
            children.push_back(buildColumn(fieldValues, childTypes[f],
                childCudfType(type, f, childTypes[f]), true));
        }
        return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask),
            gpu::stream(), gpu::memoryResource());
    }
    default: break;
    }
    throw InternalException("toColumn: unsupported type " + type.toString());
}

} // namespace

std::vector<Value> toValues(cudf::column_view column, const LogicalType& type) {
    auto host = fetch(column);
    std::vector<Value> values;
    values.reserve(host.size);
    for (cudf::size_type i = 0; i < host.size; i++) {
        values.push_back(hostValue(host, type, i));
    }
    return values;
}

Value toValue(cudf::column_view column, const LogicalType& type, cudf::size_type row) {
    if (row == 0 && column.size() == 1) {
        return toValues(column, type).front(); // a slice would only count nulls
    }
    auto one = cudf::slice(column, {row, row + 1}, gpu::stream()).front();
    return toValues(one, type).front();
}

std::unique_ptr<cudf::column> toColumn(const std::vector<Value>& values, const LogicalType& type) {
    std::vector<const Value*> ptrs;
    ptrs.reserve(values.size());
    for (const auto& v : values) {
        ptrs.push_back(&v);
    }
    return buildColumn(ptrs, type, toCudfType(type));
}

std::unique_ptr<cudf::scalar> toScalar(const Value& value, const LogicalType& type) {
    auto column = toColumn({value}, type);
    if (type.id() == TypeID::ANY) {
        // cuDF has no EMPTY scalar; an invalid INT8 scalar stands in for an untyped NULL.
        return cudf::make_numeric_scalar(cudf::data_type{cudf::type_id::INT8}, gpu::stream(),
            gpu::memoryResource());
    }
    return cudf::get_element(column->view(), 0, gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> makeConstantColumn(const Value& value, const LogicalType& type,
    cudf::size_type numRows) {
    if (type.id() == TypeID::ANY || value.isNull()) {
        return makeNullColumn(type, numRows);
    }
    // One row, or fixed-width values: no cuDF scalar, whose every use waits for the stream.
    if (numRows == 1) {
        return toColumn({value}, type);
    }
    if (gpu::canRepeatFirstRow(toCudfType(type))) {
        return gpu::repeatFirstRow(toColumn({value}, type)->view(), numRows);
    }
    auto scalar = toScalar(value, type);
    return cudf::make_column_from_scalar(*scalar, numRows, gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> makeNullChild(const LogicalType& type, cudf::size_type numRows) {
    if (type.id() == TypeID::ANY) {
        return cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT8}, numRows,
            cudf::mask_state::ALL_NULL, gpu::stream(), gpu::memoryResource());
    }
    return makeNullColumn(type, numRows);
}

std::unique_ptr<cudf::column> makeNullColumn(const LogicalType& type, cudf::size_type numRows) {
    if (type.id() == TypeID::ANY) {
        return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::EMPTY}, numRows,
            rmm::device_buffer{}, rmm::device_buffer{}, numRows);
    }
    auto scalar = toScalar(Value::null(type), type);
    if (numRows == 0) {
        // make_column_from_scalar refuses a struct column without rows.
        auto one = cudf::make_column_from_scalar(*scalar, 1, gpu::stream(), gpu::memoryResource());
        return cudf::empty_like(one->view());
    }
    return cudf::make_column_from_scalar(*scalar, numRows, gpu::stream(), gpu::memoryResource());
}

} // namespace creekdb
