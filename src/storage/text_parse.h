#pragma once

#include <memory>
#include <string>

#include <cudf/column/column.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include "creekdb/types.h"

// GPU parsing of text into typed columns (OP-22b, OP-28, and usable for CAST(STRING AS T)). Every
// row is parsed by one GPU thread; nested values are split on the GPU and their elements parsed
// recursively. Accepted syntax (what Kuzu's CSV reader and literal printer use):
//   BOOL       true / false (any case)
//   integers   [+-]digits, range-checked; FLOAT / DOUBLE decimal or exponent form, nan, inf
//   DECIMAL    [+-]digits[.digits], rounded half away from zero to the scale
//   DATE       Y-M-D (1-2 digit month and day)
//   TIMESTAMP  date [T| ]hh:mm[:ss[.ffffff]] [Z] [+-hh[:mm]]  (converted to UTC)
//   INTERVAL   "3 years 2 days 13 hours 2 minutes 24 us", "48:24:11", combinations
//   UUID       32 hex digits, hyphens and braces anywhere; stored as lowercase 8-4-4-4-12
//   BLOB       bytes, \xHH escapes
//   LIST       [a, b, ...]   ARRAY the same with a fixed length
//   STRUCT     {name: value, ...}  (names may be quoted, any order, missing fields NULL)
//   MAP        {key=value, ...}
// Elements of nested values may be quoted with ' or "; unquoted "null" / empty elements are NULL.
namespace creekdb::storage {

struct ParseResult {
    std::unique_ptr<cudf::column> column; // NULL where the input was NULL or invalid
    std::unique_ptr<cudf::column> errors; // BOOL8, true where the text did not parse
    cudf::size_type numErrors = 0;
};

ParseResult parseText(const cudf::strings_column_view& text, const LogicalType& type);

// Whether `type` can be parsed from text (UUID, BLOB, nested types included).
bool canParse(const LogicalType& type);

} // namespace creekdb::storage
