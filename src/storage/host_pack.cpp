#include "storage/host_pack.h"

#include <cstring>

#include <cudf/contiguous_split.hpp>
#include <cudf/null_mask.hpp>

#include "common/cudf_types.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

namespace {

constexpr size_t ALIGN = 64; // cuDF's split alignment; the device buffer itself is 256-aligned

size_t aligned(size_t n) {
    return (n + ALIGN - 1) / ALIGN * ALIGN;
}

// Bytes per value of a fixed-width packable type; 0 for STRING.
size_t widthOf(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::BOOL:
    case TypeID::INT8:
    case TypeID::UINT8: return 1;
    case TypeID::INT16:
    case TypeID::UINT16: return 2;
    case TypeID::INT32:
    case TypeID::UINT32:
    case TypeID::FLOAT:
    case TypeID::DATE: return 4;
    case TypeID::INT64:
    case TypeID::UINT64:
    case TypeID::DOUBLE:
    case TypeID::INTERNAL_ID:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_TZ:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS: return 8;
    case TypeID::INT128: return 16;
    case TypeID::DECIMAL: return type.precision() <= 9 ? 4 : type.precision() <= 18 ? 8 : 16;
    default: return 0;
    }
}

void storeFixed(uint8_t* out, const Value& v, const LogicalType& type) {
    switch (type.id()) {
    case TypeID::BOOL: {
        const uint8_t b = v.get<uint8_t>() != 0;
        std::memcpy(out, &b, 1);
        return;
    }
    case TypeID::DECIMAL:
        if (type.precision() <= 9) {
            const auto x = static_cast<int32_t>(v.get<int64_t>());
            std::memcpy(out, &x, 4);
            return;
        }
        if (type.precision() <= 18) {
            const auto x = v.get<int64_t>();
            std::memcpy(out, &x, 8);
            return;
        }
        break;
    default: break;
    }
    // Values hold fixed-width types in their natural C representation (value_conversion.cpp).
    const auto raw = v.get<std::array<uint8_t, 16>>();
    std::memcpy(out, raw.data(), widthOf(type));
}

struct Placed {
    size_t mask = SIZE_MAX, data = SIZE_MAX, offsets = SIZE_MAX;
    size_t chars = 0;
    cudf::size_type nulls = 0;
};

} // namespace

bool hostPackable(const LogicalType& type) {
    return type.id() == TypeID::STRING || widthOf(type) > 0;
}

PackedTable packHost(const std::vector<LogicalType>& types, const std::vector<std::vector<Value>>& columns) {
    if (types.size() != columns.size()) {
        throw InternalException("packHost: types and columns differ in number");
    }
    const size_t n = columns.empty() ? 0 : columns[0].size();
    // 1. Where each buffer goes.
    std::vector<Placed> placed(columns.size());
    size_t size = 0;
    for (size_t c = 0; c < columns.size(); c++) {
        if (!hostPackable(types[c])) {
            throw InternalException("packHost: type " + types[c].toString() + " is not packable on the host");
        }
        if (columns[c].size() != n) {
            throw InternalException("packHost: columns differ in length");
        }
        auto& p = placed[c];
        for (const auto& v : columns[c]) {
            if (v.isNull()) {
                p.nulls++;
            } else if (types[c].id() == TypeID::STRING) {
                p.chars += v.str().size();
            }
        }
        if (p.nulls > 0) {
            p.mask = size;
            size = aligned(size + cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(n)));
        }
        if (types[c].id() == TypeID::STRING) {
            if (p.chars > static_cast<size_t>(INT32_MAX)) {
                throw InternalException("packHost: more than 2 GiB of characters in one column");
            }
            if (p.chars > 0) {
                p.data = size;
                size = aligned(size + p.chars);
            }
            p.offsets = size;
            size = aligned(size + (n + 1) * sizeof(int32_t));
        } else {
            p.data = size;
            size = aligned(size + n * widthOf(types[c]));
        }
    }
    // 2. The bytes.
    PackedTable result;
    result.data.assign(size, 0);
    uint8_t* base = result.data.data();
    for (size_t c = 0; c < columns.size(); c++) {
        auto& p = placed[c];
        const auto& values = columns[c];
        if (p.nulls > 0) {
            auto* mask = reinterpret_cast<cudf::bitmask_type*>(base + p.mask);
            for (size_t i = 0; i < n; i++) {
                if (!values[i].isNull()) {
                    mask[i / 32] |= cudf::bitmask_type{1} << (i % 32);
                }
            }
        }
        if (types[c].id() == TypeID::STRING) {
            auto* offsets = reinterpret_cast<int32_t*>(base + p.offsets);
            int32_t at = 0;
            for (size_t i = 0; i < n; i++) {
                offsets[i] = at;
                if (!values[i].isNull()) {
                    const auto& s = values[i].str();
                    std::memcpy(base + p.data + static_cast<size_t>(at), s.data(), s.size());
                    at += static_cast<int32_t>(s.size());
                }
            }
            offsets[n] = at;
        } else {
            const auto w = widthOf(types[c]);
            for (size_t i = 0; i < n; i++) {
                if (!values[i].isNull()) {
                    storeFixed(base + p.data + i * w, values[i], types[c]);
                }
            }
        }
    }
    // 3. Column views over those bytes give cuDF's metadata for them; pack_metadata only reads the pointers.
    std::vector<cudf::column_view> views;
    const auto rows = static_cast<cudf::size_type>(n);
    for (size_t c = 0; c < columns.size(); c++) {
        auto& p = placed[c];
        auto* mask = p.nulls > 0 ? reinterpret_cast<const cudf::bitmask_type*>(base + p.mask) : nullptr;
        if (types[c].id() == TypeID::STRING) {
            cudf::column_view offsets(cudf::data_type{cudf::type_id::INT32}, rows + 1, base + p.offsets, nullptr, 0);
            views.emplace_back(cudf::data_type{cudf::type_id::STRING}, rows, p.chars > 0 ? base + p.data : nullptr, mask,
                p.nulls, 0, std::vector<cudf::column_view>{offsets});
        } else {
            views.emplace_back(toCudfType(types[c]), rows, base + p.data, mask, p.nulls);
        }
    }
    result.metadata = cudf::pack_metadata(cudf::table_view(views), base, size);
    return result;
}

} // namespace creekdb::storage
