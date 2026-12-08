#pragma once

// Conversions between host Values and device cuDF columns / scalars, for every logical type (column
// layout as in toCudfType, src/common/cudf_types.h). Used for literals and parameters (host ->
// device) and for QueryResult (device -> host).
//
// Value layout per type: see include/creekdb/value.h. In particular DECIMAL Values hold the unscaled
// integer as int64 (precision <= 18) or __int128; INTERVAL holds children (months INT32, days INT32,
// micros INT64); PERIOD holds (start TIMESTAMP, end TIMESTAMP); MAP holds one STRUCT(key, value)
// child per entry; BLOB holds the raw bytes; UUID its canonical 36-character text.

#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>

#include "creekdb/types.h"
#include "creekdb/value.h"

namespace creekdb {

// Device -> host. Synchronizes the stream. A column of type ANY yields NULLs.
std::vector<Value> toValues(cudf::column_view column, const LogicalType& type);
Value toValue(cudf::column_view column, const LogicalType& type, cudf::size_type row);

// Host -> device. Every value must be NULL (of any type) or have type `type`; values whose type
// differs only in nested ANY parts (e.g. [] of type ANY[]) are accepted. The column has
// toCudfType(type) layout; ANY becomes an all-NULL column of type EMPTY at the top level and an
// all-NULL INT8 child inside LIST / STRUCT (cuDF's nested operations reject EMPTY children).
std::unique_ptr<cudf::column> toColumn(const std::vector<Value>& values, const LogicalType& type);
std::unique_ptr<cudf::scalar> toScalar(const Value& value, const LogicalType& type);
// `numRows` copies of `value`.
std::unique_ptr<cudf::column> makeConstantColumn(const Value& value, const LogicalType& type,
    cudf::size_type numRows);
std::unique_ptr<cudf::column> makeNullColumn(const LogicalType& type, cudf::size_type numRows);
// Same for use as a child of a LIST / STRUCT column (ANY becomes INT8).
std::unique_ptr<cudf::column> makeNullChild(const LogicalType& type, cudf::size_type numRows);

// The logical types of the cuDF children of a STRUCT-backed type, in child order: STRUCT, NODE,
// REL, PATH -> field types; INTERVAL -> INT32, INT32, INT64 (micros are DURATION_MICROSECONDS on
// the device); PERIOD -> TIMESTAMP, TIMESTAMP; UINT128 -> UINT64 hi, UINT64 lo; UNION -> UINT8 tag,
// then the members. MAP's list child is map.childType().
std::vector<LogicalType> structChildTypes(const LogicalType& type);

} // namespace creekdb
