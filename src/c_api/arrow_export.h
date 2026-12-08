#pragma once

#include <string>
#include <vector>

#include <cudf/interop.hpp>

#include "creekdb/creekdb.h"
#include "creekdb/creekdb_c.h"

namespace creekdb::capi {

// Names of the columns and of their nested children for cudf::to_arrow_schema, from the logical
// types (layout of src/common/cudf_types.h).
std::vector<cudf::column_metadata> arrowMetadata(const std::vector<std::string>& names,
    const std::vector<LogicalType>& types);

// Moves the result's device table into Arrow C device structs without copying (CUDA device
// memory). Column names come from the result, names of nested children from the logical types
// (layout of src/common/cudf_types.h). The caller owns both structs and must call their release
// callbacks. The result holds no rows afterwards. Throws on failure.
void exportArrowDevice(QueryResult& result, ArrowSchema* outSchema, ArrowDeviceArray* outArray);

} // namespace creekdb::capi
