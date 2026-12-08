#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <rmm/device_buffer.hpp>

#include "storage/copy_options.h"

namespace creekdb::storage {

// The fields of a CSV text, split on the GPU (OP-22b): first a parallel scan over 128-byte chunks
// of the quote / escape state machine finds which bytes are inside quotes, then row ends and
// delimiters outside quotes are collected, and every row is cut into `numColumns` fields, which are
// unquoted and unescaped into one strings column per CSV column. Empty lines are skipped.
struct CsvFields {
    std::vector<std::unique_ptr<cudf::column>> columns; // STRING; NULL for empty unquoted fields
    // BOOL8 per row: the row does not have numColumns fields, or a quote is malformed.
    std::unique_ptr<cudf::column> badRow;
    // INT32 per row: fields found (for error messages).
    std::unique_ptr<cudf::column> fieldCount;
    // INT64 per row: 1-based line number of the row within the text (empty lines counted).
    std::unique_ptr<cudf::column> line;
    cudf::size_type numRows = 0;
    // Lines (row ends) consumed, empty ones included.
    int64_t linesConsumed = 0;
    // Bytes consumed: everything up to the last complete row when the text is not final.
    int64_t bytesConsumed = 0;
};

// `data` is the file, or a block of it starting at a row start, on the device. With numColumns == 0
// the column count is taken from the first row. Unless `final`, the text after the last row end
// outside quotes is an incomplete row: it is left out (bytesConsumed stops before it).
CsvFields tokenizeCsv(const rmm::device_buffer& data, const CsvOptions& options, int numColumns,
    bool final = true);

// DELIM auto-detection: among , | ; TAB, the delimiter that gives every one of the first 100 lines
// (of at most the first 64 KiB) the same number of fields: `expected` when known (> 0), otherwise
// the largest such number above 1. ',' when none qualifies. One GPU thread per candidate.
char detectDelimiter(const rmm::device_buffer& data, CsvOptions& options, int expected,
    bool final);

// Offset of the first byte of `data[0, size)` that is not well-formed UTF-8, or -1.
int64_t firstInvalidUtf8(const rmm::device_buffer& data, int64_t size);
// Line feeds in data[0, size).
int64_t countNewlines(const rmm::device_buffer& data, int64_t size);

} // namespace creekdb::storage
