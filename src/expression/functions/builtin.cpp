#include "expression/functions/builtin.h"

#include "expression/value_conversion.h"

namespace creekdb {

void registerBuiltinFunctions(FunctionRegistry& registry) {
    registerArithmeticFunctions(registry);
    registerCastFunctions(registry);
    registerComparisonFunctions(registry);
    registerUtilityFunctions(registry);
    registerStringFunctions(registry);
    registerDateFunctions(registry);
    registerListFunctions(registry);
    registerArrayFunctions(registry);
    registerNestedFunctions(registry);
    registerUnionFunctions(registry);
    registerGraphFunctions(registry);
    registerBlobFunctions(registry);
    registerAggregateFunctions(registry);
    registerSequenceFunctions(registry);
}

std::string operandText(const Operand& op, cudf::size_type row) {
    if (op.isConstant()) {
        return op.value().toString();
    }
    return toValue(op.view(), op.type(), row).toString();
}

ScalarFunction makeFunction(std::string name, std::vector<TypeID> params, TypeID result,
    ScalarExecFn exec, uint32_t flags) {
    ScalarFunction fn;
    fn.name = std::move(name);
    fn.params = std::move(params);
    fn.result = result;
    fn.exec = std::move(exec);
    fn.flags = flags;
    return fn;
}

} // namespace creekdb
