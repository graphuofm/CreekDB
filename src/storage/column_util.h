#pragma once

#include <memory>
#include <optional>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include "creekdb/types.h"
#include "storage/transaction.h"

// GPU helpers shared by the storage module.
namespace creekdb::storage {

// Makes a column read back from Parquet (or built elsewhere) have exactly toCudfType(type) at
// every nesting level: same-width fixed types are reinterpreted (e.g. INT64 -> DURATION), other
// numeric differences are cast. Throws StorageException when the layouts are incompatible.
std::unique_ptr<cudf::column> conformToType(std::unique_ptr<cudf::column> column,
    const LogicalType& type);
// True when the column's cuDF type matches toCudfType(type) at every nesting level.
bool hasLayout(const cudf::column_view& column, const LogicalType& type);

// CY-97: what a primary key of several columns is indexed by. One STRING per row: for each key column its
// text with the number of bytes in front, `3:abc:1:7`, so equal keys and only those have equal strings.
// NULL if a column is. Columns are the table's key columns in order, with their types.
std::unique_ptr<cudf::column> compositeKeyColumn(const std::vector<cudf::column_view>& columns,
    const std::vector<LogicalType>& types);
// Such a string as a person reads it: `(abc, 7)`.
std::string compositeKeyText(const std::string& encoded);

// min / max / null count / distinct count of a column (GPU reductions, two scalars to the host).
ColumnStats computeStats(const cudf::column_view& column, const LogicalType& type);
// Combines segment statistics into table statistics (distinct: max over segments, an estimate).
void mergeStats(ColumnStats& into, const ColumnStats& from, const LogicalType& type);
bool hasOrder(const LogicalType& type);

// KERN-O11 / GPU-A4: statistics kept up to date by writes instead of recomputed on the query path.
// Statistics of values[begin, end) folded on the host, as computeStats would give them for the same
// values; nullopt when a value is not of `type` or the type has no host fold (then the GPU computes).
std::optional<ColumnStats> hostStats(const std::vector<Value>& values, size_t begin, size_t end,
    const LogicalType& type);
// A chunk of `baseRows` rows with statistics `base` and `tailRows` rows appended with statistics `tail`:
// min, max and nulls exact (what zone maps need); distinct an estimate.
ColumnStats appendedStats(const ColumnStats& base, uint64_t baseRows, const ColumnStats& tail,
    uint64_t tailRows, const LogicalType& type);
// A chunk of `numRows` rows with statistics `base` after some of its rows were overwritten by values with
// statistics `written` (`anyWrittenValue`: one of them is not NULL). Bounds that stay safe for zone maps:
// min / max widen, the null count is at least the real one and below numRows unless all rows are known NULL.
// nullopt when no such count exists (a one-row chunk that may have become NULL).
std::optional<ColumnStats> overwrittenStats(const ColumnStats& base, uint64_t numRows, const ColumnStats& written,
    bool anyWrittenValue, const LogicalType& type);
// Passes over column data made for statistics (computeStats, distinct-count sketches); tests read it.
uint64_t statisticsPasses();
void countStatisticsPass();

// INT64 column [start, start + count).
std::unique_ptr<cudf::column> sequenceColumn(int64_t start, cudf::size_type count,
    int64_t step = 1);
// Copies a value range of an INT64 device column to the host (small ranges: boundaries).
std::vector<int64_t> int64ToHost(const cudf::column_view& column);

// Owning copy of a view.
std::unique_ptr<cudf::column> copyColumn(const cudf::column_view& view);

// A BOOL8 column of `count` copies of `value`.
std::unique_ptr<cudf::column> boolColumn(bool value, cudf::size_type count);

// Compares two values of the same type (for zone-map stats); -1, 0, 1.
int compareValues(const Value& a, const Value& b);

} // namespace creekdb::storage
