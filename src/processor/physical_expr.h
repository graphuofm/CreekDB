#pragma once

#include <functional>
#include <memory>
#include <set>
#include <string>

#include <cudf/column/column.hpp>

#include "common/cudf_types.h"
#include "creekdb/value.h"
#include "processor/chunk_util.h"
#include "processor/exec_context.h"

namespace creekdb {
struct Expr;
}

namespace creekdb::processor {

// An expression the physical operators evaluate over a chunk: one output row per input row.
// Implementations are plain column references, literals, and adapters over the expression
// module's evaluator.
class PhysicalExpr {
public:
    explicit PhysicalExpr(LogicalType type) : type_(std::move(type)) {}
    virtual ~PhysicalExpr() = default;

    virtual std::unique_ptr<cudf::column> evaluate(const Chunk& chunk, ExecContext& ctx) const = 0;
    // Same over columns that are not owned by a chunk; columns the expression does not read may be
    // placeholders (see referencedColumns). `schema` names the columns of `input`.
    virtual std::unique_ptr<cudf::column> evaluateView(cudf::table_view input, cudf::size_type rows,
        const Schema& schema, ExecContext& ctx) const;
    // The columns the expression reads; false when unknown (it needs them all).
    virtual bool referencedColumns(std::set<std::string>& out) const {
        (void)out;
        return false;
    }
    // Same value and same errors when computed once per distinct input row: no randomness and
    // nothing that can fail on a row the query would not have reached.
    virtual bool canLiftToParent() const { return false; }
    // The value does not depend on which thread computes it or on what ran before (no RANDOM,
    // NEXTVAL, SETSEED...): such expressions run in copies of a pipeline (EE-21). Errors are allowed.
    virtual bool stable() const { return false; }
    // The two columns of an `a = b` predicate.
    virtual bool equalityColumns(std::string& a, std::string& b) const {
        (void)a;
        (void)b;
        return false;
    }
    // The same expression over a schema whose columns are at other positions; null when unknown.
    virtual std::shared_ptr<const PhysicalExpr> rebind(const Schema& schema) const {
        (void)schema;
        return nullptr;
    }
    virtual std::string toString() const = 0;
    // The input column when the expression is a plain column reference; operators then move or
    // view the column instead of evaluating.
    virtual const std::string* columnName() const { return nullptr; }
    // The value when the expression is a constant.
    virtual const Value* constant() const { return nullptr; }
    // PL-63: the bound expression tree behind this one; nullptr for computed-by-function ones.
    virtual const std::shared_ptr<const creekdb::Expr>* bound() const { return nullptr; }

    const LogicalType& type() const { return type_; }

private:
    LogicalType type_;
};

using ExprPtr = std::shared_ptr<const PhysicalExpr>;
using EvalFunction = std::function<std::unique_ptr<cudf::column>(const Chunk&, ExecContext&)>;

ExprPtr columnRef(std::string name, LogicalType type);
ExprPtr literal(Value value);
// An expression computed by a function; text is what EXPLAIN shows.
ExprPtr functionExpr(std::string text, LogicalType type, EvalFunction evaluate);

} // namespace creekdb::processor
