#pragma once

#include <memory>
#include <string>
#include <vector>

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include "creekdb/types.h"

namespace creekdb {

// `rows` of `what` as one cuDF column, or an error that says so: cuDF's sizes are INT32, and a cast would
// wrap around to a wrong size. Tables are stored in segments and have no such limit; what has to hold a
// whole table in one column does.
cudf::size_type rowsInOneColumn(uint64_t rows, const std::string& what);

// How each logical type is laid out as a cuDF column:
//   BOOL -> BOOL8; INTn/UINTn -> INTn/UINTn; FLOAT/DOUBLE -> FLOAT32/FLOAT64
//   DECIMAL(p, s) -> DECIMAL32 (p <= 9), DECIMAL64 (p <= 18), DECIMAL128; cuDF scale = -s
//   STRING, BLOB, UUID, JSON -> STRING (UUID as its canonical 36-character text, JSON as written)
//   INT128 -> DECIMAL128 with scale 0
//   UINT128 -> STRUCT(hi UINT64, lo UINT64), so that struct ordering is unsigned 128-bit ordering
//   DATE -> TIMESTAMP_DAYS; TIMESTAMP and TIMESTAMP_TZ -> TIMESTAMP_MICROSECONDS (UTC)
//   TIMESTAMP_SEC / _MS / _NS -> TIMESTAMP_SECONDS / _MILLISECONDS / _NANOSECONDS
//   UNION -> STRUCT(tag UINT8, one child per member); tag = index of the active member
//   INTERVAL -> STRUCT(months INT32, days INT32, micros DURATION_MICROSECONDS)
//   PERIOD -> STRUCT(start TIMESTAMP_MICROSECONDS, end TIMESTAMP_MICROSECONDS)
//   INTERNAL_ID -> INT64
//   LIST, ARRAY -> LIST; MAP -> LIST of STRUCT(key, value)
//   STRUCT, NODE, REL, PATH -> STRUCT with one child per field, in field order
cudf::data_type toCudfType(const LogicalType& type);

// A batch of rows flowing between physical operators: a cuDF table on the device plus the
// logical name and type of each column. One Chunk holds at most one storage segment of rows.
struct Chunk {
    std::unique_ptr<cudf::table> table;
    std::vector<std::string> names;
    std::vector<LogicalType> types;

    cudf::size_type numRows() const { return table ? table->num_rows() : 0; }
    cudf::size_type numColumns() const { return table ? table->num_columns() : 0; }
};

} // namespace creekdb
