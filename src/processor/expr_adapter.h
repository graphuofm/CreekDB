#pragma once

#include "expression/expr.h"
#include "processor/chunk_util.h"
#include "processor/physical_expr.h"

namespace creekdb::processor {

// A bound expression (expression/expr.h) evaluated by the expression module's GPU evaluator.
// COLUMN nodes are resolved by name against `input` (the schema of the chunks the expression
// will see); PARAMETER nodes read ExecContext::parameters. Throws InternalException when a column
// is missing.
ExprPtr physicalExpr(const creekdb::ExprPtr& bound, const Schema& input);
// Rewrites COLUMN indices to the positions of their names in `input`.
creekdb::ExprPtr resolveColumns(const creekdb::ExprPtr& bound, const Schema& input);

} // namespace creekdb::processor
