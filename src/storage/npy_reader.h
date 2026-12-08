#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>

#include "common/cudf_types.h"
#include "creekdb/types.h"

// NumPy .npy files (OP-22d). The array's bytes go straight into GPU memory: each file is one column,
// with one row per element of the first dimension. A 1-D array gives a column of its element type;
// an array of more dimensions gives a list of the flattened remaining dimensions per row (the
// layout of ARRAY / LIST properties). Only little-endian, C-order arrays of numbers and booleans.
namespace creekdb::storage {

struct NpyHeader {
    LogicalType elementType;
    std::vector<uint64_t> shape;
    uint64_t dataOffset = 0;
    uint64_t numRows() const { return shape.empty() ? 1 : shape[0]; }
    uint64_t rowElements() const; // elements per row
    // INT64 for 1-D, LIST(INT64) for more dimensions.
    LogicalType columnType() const;
};

NpyHeader readNpyHeader(const std::string& path);
std::unique_ptr<cudf::column> readNpyColumn(const std::string& path, const NpyHeader& header);
// As above, checked against a property's type: same element type, and for ARRAY the same length.
std::unique_ptr<cudf::column> readNpyColumn(const std::string& path, const LogicalType& type);
// .npy, case-insensitive.
bool isNpyPath(const std::string& path);
// LOAD FROM several files, READ_NPY: columns column0, column1, ..., which must have the same length.
Chunk readNpyColumns(const std::vector<std::string>& paths);

} // namespace creekdb::storage
