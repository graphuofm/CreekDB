#pragma once

#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include "creekdb/types.h"
#include "creekdb/value.h"

// Conversions between host Values and cuDF columns laid out as toCudfType() says. They move every
// row through host memory, so the engine uses them only for constants (a default value is built
// as one row and broadcast on the GPU), statistics (one min / max per segment) and tests.
namespace creekdb::storage {

// One column holding `values` (each NULL or of `type`).
std::unique_ptr<cudf::column> valuesToColumn(const std::vector<Value>& values,
    const LogicalType& type);
// `count` copies of `value`, broadcast on the GPU.
std::unique_ptr<cudf::column> constantColumn(const Value& value, const LogicalType& type,
    cudf::size_type count);
// Copies a column to the host. Handles sliced views.
std::vector<Value> columnToValues(const cudf::column_view& column, const LogicalType& type);
Value columnValue(const cudf::column_view& column, const LogicalType& type, cudf::size_type row);

} // namespace creekdb::storage
