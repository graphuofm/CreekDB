#pragma once

// DT-04: exact DECIMAL arithmetic and casts (decimal.cu).

#include <memory>

#include <cudf/column/column.hpp>

#include "expression/function_registry.h"

namespace creekdb {

// DECIMAL <-> DECIMAL / integer / floating point. Rounds half away from zero; OverflowException
// when a value does not fit the target precision.
std::unique_ptr<cudf::column> castDecimal(cudf::column_view v, const LogicalType& from,
    const LogicalType& to);

// + - * % NEGATE ABS FLOOR CEIL SIGN on DECIMAL (division goes through DOUBLE, as the reference).
void registerDecimalFunctions(FunctionRegistry& registry);

} // namespace creekdb
