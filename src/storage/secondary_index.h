#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include "catalog/catalog.h"
#include "storage/page_file.h"
#include "storage/transaction.h"

// IX-10..IX-12: sorted property indexes of node tables and rel FROM-TO pairs, and what the constraints
// (CN-01, CN-02) read through them. Everything runs on the GPU.
//
// An index is a derived structure of one table version, like the primary-key index: the live rows whose
// key columns are all non-NULL, sorted by (key columns, offset). TableData keeps the latest index it
// knows per key (TableData::secondaryIndexes); a write passes it on to the next version (Transaction::
// setTable), which brings it up to date from the change log (Transaction::changesSince) the first time
// it is read: rows deleted or with a key column updated leave, rows inserted or updated join, by one
// merge. Without a usable log (DDL, a log grown too long, valid-time rewrites) it is built again. A
// checkpoint writes the indexes of the catalog to the page file; the manifest names them.
namespace creekdb::storage {

struct TableData;
class OptimisticAllocator;

struct SecondaryIndex {
    std::vector<property_id_t> columns;              // the key, in order
    std::vector<std::unique_ptr<cudf::column>> keys; // one per key column, no NULLs
    std::unique_ptr<cudf::column> offsets;           // INT64 row offsets
    uint64_t version = 0;                            // TableData::version this indexes

    cudf::size_type size() const { return offsets->size(); }
    // The first `count` key columns (all when count is larger).
    cudf::table_view keyView(size_t count = SIZE_MAX) const;
};

// The same on pages (ST-02): each key column (fixed-width bytes, or STRING offsets and characters) and the
// offsets. Loaded to the GPU on first use; a later checkpoint may free the pages (`pagesFreed`), after which
// a reader that has not loaded it builds the index from the segments instead.
struct PersistedSecondaryIndex {
    struct Column {
        cudf::data_type type;
        DiskArray::Ref data;
        DiskArray::Ref chars; // STRING only
    };
    std::shared_ptr<PageFile> file;
    std::vector<property_id_t> columns;
    std::vector<Column> keys;
    DiskArray::Ref offsets;
    uint64_t numKeys = 0;
    uint64_t version = 0; // TableData::version of the state it was written for
    std::shared_ptr<std::atomic<bool>> pagesFreed = std::make_shared<std::atomic<bool>>(false);

    void serialize(catalog::BinaryWriter& w) const;
    static PersistedSecondaryIndex deserialize(catalog::BinaryReader& r);
};

// Property types an index can sort: fixed-width scalars and strings (no lists, structs, intervals).
bool indexableType(const LogicalType& type);

// What changed in a table version since an earlier one, from its change log; nullopt when the log does
// not reach that version.
std::optional<Transaction::RowChanges> rowChangesSince(const TableData& table, uint64_t version);

// The index of this table version over `columns`; cached in `table`.
std::shared_ptr<const SecondaryIndex> secondaryIndexOf(const catalog::TableEntry& entry, const TableData& table,
    const std::vector<property_id_t>& columns, uint32_t log2);

// Equal values on the first `equal.num_columns()` key columns, and bounds on the next one (absent: open).
// Rows of a probe with a NULL anywhere match nothing. Returns (probe INT32, offset INT64), by probe, each
// probe's rows in key order.
struct IndexProbe {
    cudf::table_view equal;
    std::optional<cudf::column_view> lower;
    std::optional<cudf::column_view> upper;
    bool lowerInclusive = true;
    bool upperInclusive = true;
    cudf::size_type numProbes = 0;
};
std::unique_ptr<cudf::table> probeIndex(const SecondaryIndex& index, const IndexProbe& probe);

// For each probe row (all key columns), how many index entries have that key (INT32).
std::unique_ptr<cudf::column> countKeys(const SecondaryIndex& index, const cudf::table_view& keys);
// Position of the first INT32 value above `limit`, or -1 (one readback).
int64_t firstCountAbove(const cudf::column_view& counts, int32_t limit);

PersistedSecondaryIndex writeSecondaryIndex(OptimisticAllocator& allocator, const std::shared_ptr<PageFile>& file,
    const SecondaryIndex& index);
std::shared_ptr<const SecondaryIndex> readSecondaryIndex(const PersistedSecondaryIndex& persisted);

// A new version of a table takes over the indexes the old one knows, to bring up to date when read.
void carrySecondaryIndexes(const TableData& from, const TableData& to);

} // namespace creekdb::storage
