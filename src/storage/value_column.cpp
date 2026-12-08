#include "storage/value_column.h"

#include <cstring>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include "common/cudf_types.h"
#include "common/fast_column.h"
#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

namespace {

using cudf::size_type;

rmm::device_buffer toDevice(const void* data, size_t bytes) {
    rmm::device_buffer buffer(bytes, gpu::stream(), gpu::memoryResource());
    if (bytes) {
        GG_CUDA_CHECK(cudaMemcpyAsync(buffer.data(), data, bytes, cudaMemcpyHostToDevice,
            gpu::stream().get()));
    }
    return buffer;
}

template<typename T>
std::vector<T> toHost(const T* data, size_t count) {
    std::vector<T> host(count);
    if (count) {
        GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost,
            gpu::stream().get()));
        gpu::stream().sync();
    }
    return host;
}

// Null mask of `values` (nullptr entries or NULL values are null); empty buffer when none.
std::pair<rmm::device_buffer, size_type> buildNullMask(const std::vector<const Value*>& values) {
    size_type nulls = 0;
    // cuDF expects null masks padded to bitmask_allocation_size_bytes.
    std::vector<cudf::bitmask_type> mask(
        cudf::bitmask_allocation_size_bytes(static_cast<size_type>(values.size())) /
            sizeof(cudf::bitmask_type),
        0);
    for (size_t i = 0; i < values.size(); i++) {
        if (values[i] && !values[i]->isNull()) {
            mask[i / 32] |= cudf::bitmask_type{1} << (i % 32);
        } else {
            nulls++;
        }
    }
    if (nulls == 0) {
        return {rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()}, 0};
    }
    return {toDevice(mask.data(), mask.size() * sizeof(cudf::bitmask_type)), nulls};
}

bool present(const Value* v) {
    return v && !v->isNull();
}

std::unique_ptr<cudf::column> build(const std::vector<const Value*>& values,
    const LogicalType& type, cudf::data_type dtype);

std::unique_ptr<cudf::column> buildFixed(const std::vector<const Value*>& values,
    cudf::data_type dtype, const LogicalType& type) {
    auto width = cudf::size_of(dtype);
    std::vector<uint8_t> bytes(values.size() * width, 0);
    for (size_t i = 0; i < values.size(); i++) {
        if (!present(values[i])) {
            continue;
        }
        auto dst = bytes.data() + i * width;
        if (type.id() == TypeID::DECIMAL) {
            __int128 unscaled = type.precision() <= 18 ? values[i]->get<int64_t>()
                                                       : values[i]->get<__int128>();
            if (width == 4) {
                auto v = static_cast<int32_t>(unscaled);
                std::memcpy(dst, &v, 4);
            } else if (width == 8) {
                auto v = static_cast<int64_t>(unscaled);
                std::memcpy(dst, &v, 8);
            } else {
                std::memcpy(dst, &unscaled, 16);
            }
        } else {
            auto raw = values[i]->get<std::array<uint8_t, 16>>();
            std::memcpy(dst, raw.data(), width);
        }
    }
    auto [mask, nulls] = buildNullMask(values);
    return std::make_unique<cudf::column>(dtype, static_cast<size_type>(values.size()),
        toDevice(bytes.data(), bytes.size()), std::move(mask), nulls);
}

std::unique_ptr<cudf::column> buildOffsets(const std::vector<int32_t>& offsets) {
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
        static_cast<size_type>(offsets.size()), toDevice(offsets.data(), offsets.size() * 4),
        rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()}, 0);
}

std::unique_ptr<cudf::column> buildStrings(const std::vector<const Value*>& values) {
    std::vector<int32_t> offsets{0};
    std::string chars;
    for (auto v : values) {
        if (present(v)) {
            chars += v->str();
        }
        offsets.push_back(static_cast<int32_t>(chars.size()));
    }
    auto [mask, nulls] = buildNullMask(values);
    return cudf::make_strings_column(static_cast<size_type>(values.size()), buildOffsets(offsets),
        toDevice(chars.data(), chars.size()), nulls, std::move(mask));
}

std::unique_ptr<cudf::column> buildStruct(const std::vector<const Value*>& values,
    const std::vector<LogicalType>& fieldTypes, const std::vector<cudf::data_type>& fieldDtypes) {
    std::vector<std::unique_ptr<cudf::column>> children;
    for (size_t f = 0; f < fieldTypes.size(); f++) {
        std::vector<const Value*> field(values.size(), nullptr);
        for (size_t i = 0; i < values.size(); i++) {
            if (present(values[i])) {
                field[i] = &values[i]->children().at(f);
            }
        }
        children.push_back(build(field, fieldTypes[f], fieldDtypes[f]));
    }
    auto [mask, nulls] = buildNullMask(values);
    return cudf::make_structs_column(static_cast<size_type>(values.size()), std::move(children),
        nulls, std::move(mask), gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> build(const std::vector<const Value*>& values,
    const LogicalType& type, cudf::data_type dtype) {
    using cudf::type_id;
    switch (type.id()) {
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::JSON:
    case TypeID::UUID:
        return buildStrings(values);
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: {
        std::vector<int32_t> offsets{0};
        std::vector<const Value*> elements;
        for (auto v : values) {
            if (present(v)) {
                for (auto& c : v->children()) {
                    elements.push_back(&c);
                }
            }
            offsets.push_back(static_cast<int32_t>(elements.size()));
        }
        auto& childType = type.childType();
        auto child = build(elements, childType, toCudfType(childType));
        auto [mask, nulls] = buildNullMask(values);
        return cudf::make_lists_column(static_cast<size_type>(values.size()), buildOffsets(offsets),
            std::move(child), nulls, std::move(mask));
    }
    case TypeID::UINT128: {
        // STRUCT(hi UINT64, lo UINT64) from the inline unsigned 128-bit value.
        std::vector<Value> hi, lo;
        for (auto v : values) {
            if (present(v)) {
                auto x = v->get<unsigned __int128>();
                hi.push_back(Value::fixed(LogicalType(TypeID::UINT64), static_cast<uint64_t>(x >> 64)));
                lo.push_back(Value::fixed(LogicalType(TypeID::UINT64), static_cast<uint64_t>(x)));
            } else {
                hi.push_back(Value::null(TypeID::UINT64));
                lo.push_back(Value::null(TypeID::UINT64));
            }
        }
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(valuesToColumn(hi, TypeID::UINT64));
        children.push_back(valuesToColumn(lo, TypeID::UINT64));
        auto [mask, nulls] = buildNullMask(values);
        return cudf::make_structs_column(static_cast<size_type>(values.size()),
            std::move(children), nulls, std::move(mask), gpu::stream(), gpu::memoryResource());
    }
    case TypeID::UNION: {
        std::vector<LogicalType> types{TypeID::UINT8};
        std::vector<cudf::data_type> dtypes{cudf::data_type{type_id::UINT8}};
        for (auto& f : type.fields()) {
            types.push_back(*f.type);
            dtypes.push_back(toCudfType(*f.type));
        }
        return buildStruct(values, types, dtypes);
    }
    case TypeID::INTERVAL:
        return buildStruct(values, {TypeID::INT32, TypeID::INT32, TypeID::INT64},
            {cudf::data_type{type_id::INT32}, cudf::data_type{type_id::INT32},
                cudf::data_type{type_id::DURATION_MICROSECONDS}});
    case TypeID::PERIOD:
        return buildStruct(values, {TypeID::TIMESTAMP, TypeID::TIMESTAMP},
            {cudf::data_type{type_id::TIMESTAMP_MICROSECONDS},
                cudf::data_type{type_id::TIMESTAMP_MICROSECONDS}});
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        std::vector<LogicalType> types;
        std::vector<cudf::data_type> dtypes;
        for (auto& f : type.fields()) {
            types.push_back(*f.type);
            dtypes.push_back(toCudfType(*f.type));
        }
        return buildStruct(values, types, dtypes);
    }
    case TypeID::ANY:
        throw InternalException("valuesToColumn: type ANY has no column layout");
    default:
        return buildFixed(values, dtype, type);
    }
}

// ---------------------------------------------------------------- device -> host

std::vector<bool> hostValidity(const cudf::column_view& col) {
    std::vector<bool> valid(col.size(), true);
    if (!col.nullable() || col.size() == 0) {
        return valid;
    }
    auto mask = cudf::copy_bitmask(col, gpu::stream(), gpu::memoryResource());
    auto words = toHost(static_cast<const cudf::bitmask_type*>(mask.data()),
        cudf::num_bitmask_words(col.size()));
    for (size_type i = 0; i < col.size(); i++) {
        valid[i] = (words[i / 32] >> (i % 32)) & 1;
    }
    return valid;
}

std::vector<int64_t> hostOffsets(const cudf::column_view& offsets, size_type first,
    size_type count) {
    std::vector<int64_t> result(count);
    if (offsets.type().id() == cudf::type_id::INT64) {
        auto h = toHost(offsets.data<int64_t>() + first, count);
        std::copy(h.begin(), h.end(), result.begin());
    } else {
        auto h = toHost(offsets.data<int32_t>() + first, count);
        std::copy(h.begin(), h.end(), result.begin());
    }
    return result;
}

std::vector<Value> read(const cudf::column_view& col, const LogicalType& type);

std::vector<Value> readStruct(const cudf::column_view& col, const LogicalType& type,
    const std::vector<LogicalType>& fieldTypes) {
    auto valid = hostValidity(col);
    cudf::structs_column_view sv(col);
    std::vector<std::vector<Value>> fields;
    for (size_t f = 0; f < fieldTypes.size(); f++) {
        fields.push_back(read(sv.get_sliced_child(static_cast<int>(f), gpu::stream()), fieldTypes[f]));
    }
    std::vector<Value> result;
    for (size_type i = 0; i < col.size(); i++) {
        if (!valid[i]) {
            result.push_back(Value::null(type));
            continue;
        }
        std::vector<Value> children;
        for (auto& f : fields) {
            children.push_back(f[i]);
        }
        result.push_back(Value::nested(type, std::move(children)));
    }
    return result;
}

std::vector<Value> read(const cudf::column_view& col, const LogicalType& type) {
    using cudf::type_id;
    std::vector<Value> result;
    result.reserve(col.size());
    if (col.size() == 0) {
        return result;
    }
    switch (type.id()) {
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::JSON:
    case TypeID::UUID: {
        auto valid = hostValidity(col);
        cudf::strings_column_view sv(col);
        auto offsets = hostOffsets(sv.offsets(), col.offset(), col.size() + 1);
        std::vector<char> chars;
        if (offsets.back() > offsets.front()) {
            chars = toHost(sv.chars_begin(gpu::stream()) + offsets.front(),
                offsets.back() - offsets.front());
        }
        for (size_type i = 0; i < col.size(); i++) {
            if (!valid[i]) {
                result.push_back(Value::null(type));
            } else {
                result.push_back(Value::text(type,
                    std::string(chars.data() + (offsets[i] - offsets[0]),
                        offsets[i + 1] - offsets[i])));
            }
        }
        return result;
    }
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: {
        auto valid = hostValidity(col);
        cudf::lists_column_view lv(col);
        auto offsets = hostOffsets(lv.offsets(), col.offset(), col.size() + 1);
        auto child = read(lv.get_sliced_child(gpu::stream()), type.childType());
        for (size_type i = 0; i < col.size(); i++) {
            if (!valid[i]) {
                result.push_back(Value::null(type));
                continue;
            }
            std::vector<Value> elements(child.begin() + (offsets[i] - offsets[0]),
                child.begin() + (offsets[i + 1] - offsets[0]));
            result.push_back(Value::nested(type, std::move(elements)));
        }
        return result;
    }
    case TypeID::UINT128: {
        auto valid = hostValidity(col);
        cudf::structs_column_view sv(col);
        auto hi = read(sv.get_sliced_child(0, gpu::stream()), TypeID::UINT64);
        auto lo = read(sv.get_sliced_child(1, gpu::stream()), TypeID::UINT64);
        for (size_type i = 0; i < col.size(); i++) {
            if (!valid[i]) {
                result.push_back(Value::null(type));
            } else {
                auto x = (static_cast<unsigned __int128>(hi[i].get<uint64_t>()) << 64) |
                         lo[i].get<uint64_t>();
                result.push_back(Value::fixed(type, x));
            }
        }
        return result;
    }
    case TypeID::UNION: {
        std::vector<LogicalType> types{TypeID::UINT8};
        for (auto& f : type.fields()) {
            types.push_back(*f.type);
        }
        return readStruct(col, type, types);
    }
    case TypeID::INTERVAL:
        return readStruct(col, type, {TypeID::INT32, TypeID::INT32, TypeID::INT64});
    case TypeID::PERIOD:
        return readStruct(col, type, {TypeID::TIMESTAMP, TypeID::TIMESTAMP});
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        std::vector<LogicalType> types;
        for (auto& f : type.fields()) {
            types.push_back(*f.type);
        }
        return readStruct(col, type, types);
    }
    default: {
        auto valid = hostValidity(col);
        auto width = cudf::size_of(col.type());
        auto bytes = toHost(static_cast<const uint8_t*>(col.head()) + col.offset() * width,
            col.size() * width);
        for (size_type i = 0; i < col.size(); i++) {
            if (!valid[i]) {
                result.push_back(Value::null(type));
                continue;
            }
            auto src = bytes.data() + i * width;
            if (type.id() == TypeID::DECIMAL) {
                __int128 unscaled = 0;
                if (width == 4) {
                    int32_t v;
                    std::memcpy(&v, src, 4);
                    unscaled = v;
                } else if (width == 8) {
                    int64_t v;
                    std::memcpy(&v, src, 8);
                    unscaled = v;
                } else {
                    std::memcpy(&unscaled, src, 16);
                }
                result.push_back(type.precision() <= 18
                                     ? Value::fixed(type, static_cast<int64_t>(unscaled))
                                     : Value::fixed(type, unscaled));
            } else {
                std::array<uint8_t, 16> raw{};
                std::memcpy(raw.data(), src, width);
                result.push_back(Value::fixed(type, raw));
            }
        }
        return result;
    }
    }
}

} // namespace

std::unique_ptr<cudf::column> valuesToColumn(const std::vector<Value>& values,
    const LogicalType& type) {
    std::vector<const Value*> ptrs;
    ptrs.reserve(values.size());
    for (auto& v : values) {
        ptrs.push_back(&v);
    }
    return build(ptrs, type, toCudfType(type));
}

std::unique_ptr<cudf::column> constantColumn(const Value& value, const LogicalType& type,
    cudf::size_type count) {
    auto one = valuesToColumn({value}, type);
    if (count == 1) {
        return one;
    }
    if (one->null_count() == 0 && gpu::canRepeatFirstRow(one->type())) {
        return gpu::repeatFirstRow(one->view(), count);
    }
    auto zero = cudf::numeric_scalar<int32_t>(0, true, gpu::stream(), gpu::memoryResource());
    auto map = cudf::make_column_from_scalar(zero, count, gpu::stream(), gpu::memoryResource());
    auto gathered = cudf::gather(cudf::table_view({one->view()}), map->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), gpu::memoryResource());
    return std::move(gathered->release()[0]);
}

std::vector<Value> columnToValues(const cudf::column_view& column, const LogicalType& type) {
    return read(column, type);
}

Value columnValue(const cudf::column_view& column, const LogicalType& type, cudf::size_type row) {
    auto sliced = cudf::slice(column, {row, row + 1}, gpu::stream());
    return read(sliced[0], type).at(0);
}

} // namespace creekdb::storage
