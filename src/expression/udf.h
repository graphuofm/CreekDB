#pragma once

// FN-UDF: registers user-defined functions with the function registry; Connection forwards here.
// `scope` is the database the function belongs to (see FunctionScope).

#include <string>
#include <string_view>
#include <vector>

#include "creekdb/udf.h"

namespace creekdb::udf {

void createHostFunction(const void* scope, std::string_view name, std::vector<LogicalType> params,
    LogicalType result, VectorizedUdf f, UdfOptions options);
void createValueFunction(const void* scope, std::string_view name, std::vector<LogicalType> params,
    LogicalType result, ValueUdf f, UdfOptions options);
void createCudaFunction(const void* scope, std::string_view name, std::vector<LogicalType> params,
    LogicalType result, std::string source, std::string entry);
void dropFunction(const void* scope, std::string_view name);

} // namespace creekdb::udf
