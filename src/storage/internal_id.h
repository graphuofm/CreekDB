#pragma once

#include <cstdint>
#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include "catalog/catalog.h"
#include "common/gpu.h"

// Internal IDs (ARCHITECTURE §5): table id in the high 16 bits, offset within the table in the low
// 48 bits, packed into an int64. Node tables use their table id; rels use the storage id of their
// FROM-TO pair (catalog::RelConnection::id). Offsets of a table start at 0 and are never reused,
// so a node table's offsets are directly cuGraph vertex ids.
namespace creekdb::storage {

using catalog::property_id_t;
using catalog::table_id_t;

constexpr int OFFSET_BITS = 48;
constexpr uint64_t OFFSET_MASK = (uint64_t{1} << OFFSET_BITS) - 1;

GG_HD int64_t makeInternalId(table_id_t table, uint64_t offset) {
    return static_cast<int64_t>((static_cast<uint64_t>(table) << OFFSET_BITS) | offset);
}
GG_HD table_id_t tableIdOf(int64_t id) {
    return static_cast<table_id_t>(static_cast<uint64_t>(id) >> OFFSET_BITS);
}
GG_HD uint64_t offsetOf(int64_t id) {
    return static_cast<uint64_t>(id) & OFFSET_MASK;
}

// GPU conversions between INT64 offset columns and INTERNAL_ID (INT64) columns; nulls are kept.
std::unique_ptr<cudf::column> offsetsToIds(table_id_t table, const cudf::column_view& offsets);
std::unique_ptr<cudf::column> idsToOffsets(const cudf::column_view& ids);

} // namespace creekdb::storage
