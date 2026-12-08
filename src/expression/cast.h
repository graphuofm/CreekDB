#pragma once

// CAST between logical types on the GPU (EXP-14, FN-CST). Text produced by casts to STRING matches
// Value::toString; parsing from STRING accepts what Value::toString prints (plus surrounding
// spaces, and the usual alternative spellings, see cast.cu).

#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include <string_view>

#include "creekdb/types.h"

namespace creekdb {

// `column` holds values of logical type `from`; returns them as `to`. Throws ConversionException
// (unparsable text, unsupported pair) or OverflowException (value out of range) for the first
// failing row. NULL stays NULL.
std::unique_ptr<cudf::column> castColumn(cudf::column_view column, const LogicalType& from,
    const LogicalType& to);

// LIST_UNBRACED of COPY: a;b;c or [a;b;c] rewritten as [a,b,c]; with `wrapElements` (lists of lists)
// an element without brackets becomes a list of one.
std::unique_ptr<cudf::column> bracedListText(cudf::column_view text, bool wrapElements);

// Internal: INT128, UINT128, UNION and the TIMESTAMP_* units (cast_extended.cu).
bool isExtendedType(TypeID id);
std::unique_ptr<cudf::column> castExtended(cudf::column_view column, const LogicalType& from,
    const LogicalType& to);
// A UNION column holding `value` as member number `member`, the other members NULL.
std::unique_ptr<cudf::column> makeUnion(cudf::column_view value, const LogicalType& valueType,
    const LogicalType& unionType, size_t member);

// Internal: STRING -> LIST / ARRAY / MAP / STRUCT (nested_parse.cu).
std::unique_ptr<cudf::column> parseNested(cudf::column_view strings, const LogicalType& to);

// Parses a type name as written in CAST / DDL: INT64, DOUBLE[], INT64[3], DECIMAL(10, 2),
// STRUCT(a INT64, b STRING), MAP(STRING, INT64), LIST(INT64)... Throws BinderException.
LogicalType parseTypeName(std::string_view text);

} // namespace creekdb
