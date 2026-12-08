#pragma once

#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>

#include "creekdb/types.h"

namespace creekdb {
class FunctionRegistry;
}

namespace creekdb::json {

// TO_JSON, JSON_QUOTE, CAST_TO_JSON, ARRAY_TO_JSON, ROW_TO_JSON, JSON_ARRAY, JSON_OBJECT, JSON,
// JSON_VALID, JSON_EXTRACT, JSON_ARRAY_LENGTH, JSON_TYPE, JSON_KEYS (GPU); JSON_CONTAINS,
// JSON_STRUCTURE, JSON_MERGE_PATCH (host, recorded in the issue ledger).
void registerJsonFunctions(FunctionRegistry& registry);

// TO_JSON of a column on the GPU (NULL rows stay NULL).
std::unique_ptr<cudf::column> toJsonColumn(cudf::column_view column, const LogicalType& type);
// One JSON object per row: {"name":value,...} with NULL values written as null.
std::unique_ptr<cudf::column> rowObjects(const cudf::table_view& table, const std::vector<std::string>& names,
    const std::vector<LogicalType>& types);

} // namespace creekdb::json
