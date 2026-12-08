#pragma once

#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include "common/cudf_types.h"
#include "creekdb/types.h"
#include "creekdb/value.h"

namespace creekdb::processor {

// Names and logical types of the columns an operator produces.
struct Schema {
    std::vector<std::string> names;
    std::vector<LogicalType> types;

    size_t size() const { return names.size(); }
    // -1 when absent.
    int indexOf(const std::string& name) const;
    // Throws InternalException when absent.
    int require(const std::string& name) const;
    bool contains(const std::string& name) const { return indexOf(name) >= 0; }
    void add(std::string name, LogicalType type);
    std::string toString() const;
};

Schema schemaOf(const Chunk& chunk);
// Index of a named column in a chunk; throws InternalException when absent.
int columnIndex(const Chunk& chunk, const std::string& name);

// An empty column of the given logical type, nested children included.
std::unique_ptr<cudf::column> makeEmptyColumn(const LogicalType& type);
Chunk makeEmptyChunk(const Schema& schema);
Chunk makeChunk(std::unique_ptr<cudf::table> table, const Schema& schema);
// Concatenates chunks with the same schema; an empty list gives an empty chunk of the schema.
Chunk concatChunks(std::vector<Chunk>& chunks, const Schema& schema);
// Rows of chunk at the positions of map (INT32, no nulls). Out-of-range indices (e.g. JoinNoMatch)
// give NULL rows when nullify is set.
std::unique_ptr<cudf::table> gatherTable(const cudf::table_view& table,
    const cudf::column_view& map, bool nullify = false);
// INT64 column 0, 1, ..., n-1 (or start, start + 1, ...).
std::unique_ptr<cudf::column> sequenceColumn(cudf::size_type n, int64_t start = 0);
// n copies of value.
std::unique_ptr<cudf::column> constantColumn(const Value& value, cudf::size_type n);
std::unique_ptr<cudf::column> boolColumn(bool value, cudf::size_type n);

// Value <-> device conversions (the layout of src/common/cudf_types.h).
std::unique_ptr<cudf::column> makeColumn(const std::vector<Value>& values, const LogicalType& type);
// One Value per row; the stream is synchronized.
std::vector<Value> copyColumnToHost(const cudf::column_view& column, const LogicalType& type);
// Convenience for tests and small results: rows of Values.
std::vector<std::vector<Value>> copyTableToHost(const cudf::table_view& table,
    const std::vector<LogicalType>& types);
// INT64 / INT32 columns without nulls, read on the host.
std::vector<int64_t> copyInt64ToHost(const cudf::column_view& column);

} // namespace creekdb::processor
