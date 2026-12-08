#pragma once

// Arrow data from host libraries (DuckDB, ...) as engine chunks: the Arrow C data interface is
// copied to the GPU by libcudf, then each column is brought to the engine's layout for its logical
// type (src/common/cudf_types.h): timestamps in microseconds, decimals of the width the precision
// asks for, nested columns rebuilt from conformed children.

#include <memory>
#include <string>

#include <cudf/column/column.hpp>

#include "common/cudf_types.h"

struct ArrowSchema;
struct ArrowArray;
struct ArrowDeviceArray;

namespace creekdb::extension {

// The logical type of an Arrow field; throws NotImplementedException for types the engine lacks.
LogicalType logicalTypeOfArrow(const ArrowSchema& schema);
// A column in libcudf's layout for an Arrow type, in the engine's layout for `type`.
std::unique_ptr<cudf::column> conformColumn(std::unique_ptr<cudf::column> column, const LogicalType& type);
// One Arrow struct array (a record batch) on the host as a device chunk.
Chunk chunkFromArrowHost(const ArrowSchema& schema, const ArrowArray& array);
// One Arrow struct array in device memory (or on the host, by its device_type). The array stays
// the caller's: its columns are copied within device memory.
Chunk chunkFromArrowDevice(const ArrowSchema& schema, const ArrowDeviceArray& array);

} // namespace creekdb::extension
