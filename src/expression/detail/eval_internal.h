#pragma once

// Evaluator internals shared by the evaluator and functions that evaluate sub-expressions
// themselves (list functions with lambdas).

#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include "expression/evaluator.h"
#include "expression/expr.h"
#include "expression/function_registry.h"

namespace creekdb {

// The input rows of an evaluation: one view per input column (columns an expression does not
// reference may be empty views), all of numRows rows.
struct EvalInput {
    std::vector<cudf::column_view> columns;
    cudf::size_type numRows = 0;
};

Operand evalNode(const Expr& e, const EvalInput& input, EvalContext& ctx);

// Evaluates the body of LAMBDA `lambda` once per list element: `vars[k]` holds the values of
// lambda.lambdaVars[k] (one row per element) and `parentRow` (INT32, one row per element) the input
// row each element belongs to; column references in the body are gathered through it.
Operand evalLambda(const Expr& lambda, const EvalInput& outer, cudf::column_view parentRow,
    const std::vector<cudf::column_view>& vars, EvalContext& ctx);
// Same with one value per input row (no gathering): LIST_REDUCE.
Operand evalLambdaPerRow(const Expr& lambda, const EvalInput& outer,
    const std::vector<cudf::column_view>& vars, EvalContext& ctx);

// ANDs the null masks of `inputs` (columns of the same size) into `result`; lists whose rows become
// NULL are purged of their elements.
void mergeNulls(std::unique_ptr<cudf::column>& result, const std::vector<cudf::column_view>& inputs);

// lhs <op> rhs for operands of the same type (at most one may be constant unless n == 1); NULL if
// either side is NULL.
std::unique_ptr<cudf::column> compareOperands(const Operand& lhs, const Operand& rhs, CmpOp op,
    cudf::size_type n);

// Lexicographic comparison of nested (LIST, STRUCT, MAP...) columns of equal size.
std::unique_ptr<cudf::column> compareNested(cudf::column_view l, cudf::column_view r, CmpOp op);

// Result of a node whose operands are all constant: evaluated on one row and copied to the host.
Operand toConstant(std::unique_ptr<cudf::column> oneRow, const LogicalType& type);

} // namespace creekdb
