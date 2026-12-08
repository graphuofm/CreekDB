#pragma once

// Registration of the built-in function families (one source file each) and helpers they share.

#include <string>

#include "expression/function_registry.h"

namespace creekdb {

void registerBuiltinFunctions(FunctionRegistry& registry);

void registerArithmeticFunctions(FunctionRegistry& registry);   // FN-ARI
void registerCastFunctions(FunctionRegistry& registry);         // FN-CST
void registerComparisonFunctions(FunctionRegistry& registry);   // FN-CMP
void registerUtilityFunctions(FunctionRegistry& registry);      // FN-UTL
void registerStringFunctions(FunctionRegistry& registry);       // FN-STR
void registerDateFunctions(FunctionRegistry& registry);         // FN-DAT, FN-TSF, FN-INT, EXP-12
void registerListFunctions(FunctionRegistry& registry);         // FN-LST, EXP-07, EXP-10, EXP-11
void registerArrayFunctions(FunctionRegistry& registry);        // FN-ARR
void registerNestedFunctions(FunctionRegistry& registry);       // FN-STC, FN-MAP
void registerUnionFunctions(FunctionRegistry& registry);        // FN-UNI
void registerGraphFunctions(FunctionRegistry& registry);        // FN-NRL, FN-PTH
void registerBlobFunctions(FunctionRegistry& registry);         // FN-BLB, FN-UID, FN-HSH
void registerAggregateFunctions(FunctionRegistry& registry);    // FN-AGG
void registerSequenceFunctions(FunctionRegistry& registry);     // FN-SEQ

// Text of operand `op` at `row` for error messages (e.g. "-128").
std::string operandText(const Operand& op, cudf::size_type row);

// Shorthand for registering a function with fixed parameter and result types.
ScalarFunction makeFunction(std::string name, std::vector<TypeID> params, TypeID result,
    ScalarExecFn exec, uint32_t flags = FN_DEFAULT);

} // namespace creekdb
