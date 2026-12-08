#pragma once

// Property columns in and out of the ml module's functions: reading features (ML-02,
// FEATURE_CHUNK) and writing results back as properties (ML-06).

#include <cstdint>
#include <memory>
#include <string>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include "catalog/catalog.h"

namespace creekdb::processor {
class ExecContext;
class GraphReader;
} // namespace creekdb::processor

namespace creekdb::ml {

// BOOL8 per row offset of a table: live (not deleted) rows; nullptr when all are.
std::unique_ptr<cudf::column> liveMask(const processor::GraphReader& r, catalog::table_id_t table);

// The storage table of a node table, or of a rel table with exactly one FROM-TO pair (BinderException
// otherwise, naming `function`).
struct StorageTable {
    const catalog::TableEntry* entry = nullptr;
    catalog::table_id_t id = catalog::INVALID_TABLE_ID;
};
StorageTable storageTable(const catalog::Catalog& c, const std::string& name, const std::string& function);

// ML-06: row offsets[i] of `table` gets values[i] for `property`, in the statement's write
// transaction (all or nothing with the statement), batchRows rows per storage call (<= 0: one call).
// values must have the property's cuDF type.
void writeProperty(processor::ExecContext& ec, catalog::table_id_t table, catalog::property_id_t property,
    const cudf::column_view& offsets, const cudf::column_view& values, int64_t batchRows);

} // namespace creekdb::ml
