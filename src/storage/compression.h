#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/device_buffer.hpp>

// Compressed GPU representation of a column chunk (GM-03, ST-06, guide D3): the buffer manager
// keeps cold chunks like this, and a reader's device() decodes on the fly. One GPU kernel per
// encoding, encoding and decoding alike:
//   CONSTANT        one value, or every row NULL
//   BITPACK         integers (INT128 / DECIMAL included), DATE / TIMESTAMP*, BOOL8: frame of
//                   reference (value - min) bit-packed to the width of (max - min)
//   ALP             FLOAT / DOUBLE: value * 10^e * 10^-f rounds to an integer that decodes to the
//                   same bits; those integers are bit-packed, the rest go to an exception block
//   DICT            STRING with few distinct values: sorted dictionary + bit-packed codes
//   STRING_LENGTHS  other STRING: characters as they are, bit-packed lengths; decoding rebuilds the
//                   offsets
//   STRUCT, LIST    children compressed recursively; LIST offsets stored as lengths
//   DELTA           integers and times (TK-05): zigzag difference from the row before, bit-packed;
//                   NULL (+infinity of a valid-to column) is the sentinel code 0, so no null mask.
//                   Chosen over BITPACK when smaller: time columns ascend inside a segment.
//   PLAIN           a child that does not compress
// The null mask is kept as is. decompressColumn(compressColumn(c)) is bit-identical to c on its
// valid rows.
namespace creekdb::storage {

struct CompressedColumn {
    enum class Kind : uint8_t { CONSTANT, BITPACK, ALP, DICT, STRING_LENGTHS, STRUCT, LIST, PLAIN, DELTA };
    Kind kind = Kind::PLAIN;
    cudf::data_type type;
    cudf::size_type size = 0;
    rmm::device_buffer nullMask;
    cudf::size_type nullCount = 0;
    // CONSTANT: the value's bits (ignored when every row is NULL). BITPACK, ALP: the minimum.
    unsigned __int128 base = 0;
    uint8_t width = 0;   // bits per value, code or length
    int8_t alpE = 0;     // ALP: the exponents
    int8_t alpF = 0;
    int64_t firstOffset = 0; // LIST: offsets[0]
    rmm::device_buffer packed;
    std::unique_ptr<cudf::column> dictionary;         // DICT: distinct strings, sorted
    rmm::device_buffer chars;                         // STRING_LENGTHS
    std::unique_ptr<cudf::column> exceptionPositions; // ALP: INT32 rows
    std::unique_ptr<cudf::column> exceptionValues;    // ALP: their values
    std::vector<std::unique_ptr<CompressedColumn>> children; // STRUCT, LIST
    std::unique_ptr<cudf::column> plain;              // PLAIN

    size_t bytes() const;
    const char* name() const;
};

// nullptr when the column's type has no encoding or encoding saves less than 10%.
std::unique_ptr<CompressedColumn> compressColumn(const cudf::column_view& column);
std::unique_ptr<cudf::column> decompressColumn(const CompressedColumn& compressed);

} // namespace creekdb::storage
