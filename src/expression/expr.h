#pragma once

// Bound expressions: the typed expression trees the binder builds and the evaluator runs on the GPU.
//
// Build trees only through the factory functions at the bottom of this file. They resolve function
// overloads through the registry, insert implicit casts and compute result types, so every tree they
// return is well typed: each node's `type` is final and every child already has the type its parent
// expects. They throw BinderException on type errors.
//
//   auto x = expr::column(0, TypeID::INT64, "a.x");
//   auto e = expr::function("+", {x, expr::literal(Value(int64_t{1}))});    // a.x + 1
//   auto p = expr::comparison(CmpOp::GT, e, expr::literal(Value(int64_t{10})));
//   auto col = evaluate(*p, chunk, ctx);                                     // BOOL column
//
// Operators of the language map to functions of the registry by name: "+", "-", "*", "/", "%", "^"
// (arithmetic), "NEGATE", "FACTORIAL" (postfix !), "&", "|", "<<", ">>" (bitwise), "STARTS_WITH",
// "ENDS_WITH", "CONTAINS", "REGEXP_FULL_MATCH" (=~), "LIST_CONTAINS" (IN), "LIST_EXTRACT" (x[i]),
// "LIST_SLICE" (x[a:b]); see the helpers below.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "creekdb/types.h"
#include "creekdb/value.h"

namespace creekdb {

struct ScalarFunction;
struct AggregateFunction;
struct Expr;
using ExprPtr = std::shared_ptr<const Expr>;

enum class ExprKind : uint8_t {
    LITERAL,     // value
    COLUMN,      // index = column of the input Chunk
    PARAMETER,   // name; the value comes from EvalContext::parameters
    LAMBDA_VAR,  // index = variable id; bound by an enclosing LAMBDA
    FUNCTION,    // function + bindData; children = arguments
    CAST,        // children[0] converted to `type`
    CASE,        // children = when1, then1, ..., whenN, thenN, else (else is always present)
    AND,         // children = lhs, rhs; three-valued logic
    OR,
    XOR,
    NOT,         // children[0]
    COMPARISON,  // cmp; children = lhs, rhs of the same type
    IS_NULL,     // children[0]
    IS_NOT_NULL,
    LIST,        // list construction; children = elements
    STRUCT,      // struct construction; children = field values, names in type.fields()
    FIELD,       // index = field of children[0] (STRUCT, NODE, REL, PATH, INTERVAL, PERIOD)
    LAMBDA,      // lambdaVars = ids of the parameters; children[0] = body. Only as a function argument.
    AGGREGATE,   // placeholder: aggregate + distinct; children = arguments. Replaced by the planner.
    SUBQUERY,    // placeholder: index = subquery id assigned by the binder. Replaced by the planner.
    WINDOW,      // placeholder: window + aggregate; children in WindowDef's order. Replaced by the planner.
};

enum class CmpOp : uint8_t { EQ, NE, LT, LE, GT, GE };

// Extra state a function computed while binding (e.g. a compiled pattern); owned by the call node.
struct FunctionBindData {
    virtual ~FunctionBindData() = default;
};

// What a WINDOW node computes (RL-04..RL-07). Its children, in this order: the function's arguments
// (numArgs), PARTITION BY keys (numPartition), ORDER BY keys (numOrder), then hasRangeKey: the ORDER
// BY key as a comparable column, hasStartOffset / hasEndOffset: the frame offsets. boundsAreValues
// (RANGE over time): those two children are already the values the key is compared with, e.g.
// key - INTERVAL, instead of distances.
enum class WindowFunc : uint8_t {
    ROW_NUMBER, RANK, DENSE_RANK, PERCENT_RANK, CUME_DIST, NTILE,
    LAG, LEAD, FIRST_VALUE, LAST_VALUE, NTH_VALUE,
    AGGREGATE, // COUNT(*), COUNT, SUM, AVG, MIN, MAX: Expr::aggregate, with the aggregate's own casts
};
enum class FrameBoundKind : uint8_t { UNBOUNDED_PRECEDING, PRECEDING, CURRENT_ROW, FOLLOWING, UNBOUNDED_FOLLOWING };
struct WindowDef {
    WindowFunc func = WindowFunc::ROW_NUMBER;
    std::string name; // upper case, for EXPLAIN
    uint32_t numArgs = 0;
    uint32_t numPartition = 0;
    uint32_t numOrder = 0;
    std::vector<bool> ascending; // one per ORDER BY key
    std::vector<bool> nullsLargest; // one per ORDER BY key: NULL sorts as the largest value (the default)
    bool rangeFrame = true;      // RANGE or GROUPS, else ROWS
    bool groupsFrame = false;    // GROUPS: offsets count groups of peers, like ROWS offsets
    FrameBoundKind start = FrameBoundKind::UNBOUNDED_PRECEDING;
    FrameBoundKind end = FrameBoundKind::UNBOUNDED_FOLLOWING;
    bool hasRangeKey = false;
    bool hasStartOffset = false;
    bool hasEndOffset = false;
    bool boundsAreValues = false;
};

struct Expr {
    ExprKind kind = ExprKind::LITERAL;
    LogicalType type;
    std::vector<ExprPtr> children;

    Value value;          // LITERAL
    uint32_t index = 0;   // COLUMN: column index; FIELD: field index; LAMBDA_VAR: variable id;
                          // SUBQUERY: subquery id
    std::string name;     // PARAMETER: parameter name; COLUMN, LAMBDA_VAR: display name
    CmpOp cmp = CmpOp::EQ;                       // COMPARISON
    const ScalarFunction* function = nullptr;    // FUNCTION
    std::shared_ptr<const FunctionBindData> bindData;
    const AggregateFunction* aggregate = nullptr; // AGGREGATE, WINDOW of an aggregate
    bool distinct = false;                        // AGGREGATE
    std::shared_ptr<const WindowDef> window;      // WINDOW
    std::vector<uint32_t> lambdaVars;             // LAMBDA

    // Cypher-like text, e.g. "(a.x + 1) > 10"; used for EXPLAIN and default column names.
    std::string toString() const;
    // No COLUMN, PARAMETER, LAMBDA_VAR, AGGREGATE, WINDOW or SUBQUERY below, and every function is
    // deterministic: the expression can be folded into a literal.
    bool isConstant() const;
    // A function below may raise a runtime error (overflow, division by zero, failed cast...).
    bool mayThrow() const;
};

// Pre-order visit / bottom-up rewrite. `rewrite` calls f on every node after rewriting its children;
// f returns the replacement (or the node itself). Used by the planner to replace AGGREGATE and
// SUBQUERY placeholders by COLUMN references.
void visit(const ExprPtr& e, const std::function<void(const ExprPtr&)>& f);
ExprPtr rewrite(const ExprPtr& e, const std::function<ExprPtr(const ExprPtr&)>& f);

namespace expr {

ExprPtr literal(Value v);
// NULL of type ANY; adopts whatever type its consumer needs.
ExprPtr nullLiteral();
ExprPtr column(uint32_t index, LogicalType type, std::string name = "");
ExprPtr parameter(std::string name, LogicalType type);
ExprPtr lambdaVar(uint32_t id, LogicalType type, std::string name = "");

// Scalar function call by name (case-insensitive; aliases accepted). Resolves the overload, inserts
// implicit casts, folds nothing. Throws BinderException if no overload matches.
ExprPtr function(std::string_view name, std::vector<ExprPtr> args);
// Explicit CAST(x AS T). Throws BinderException if the conversion is not supported.
ExprPtr cast(ExprPtr child, LogicalType target);
// Implicit cast: returns `child` if it already has type `target`.
ExprPtr castIfNeeded(ExprPtr child, const LogicalType& target);

// Searched CASE. `elseExpr` may be null (= NULL). The result type is the first THEN / ELSE type that
// is not ANY; the other branches are cast to it.
ExprPtr caseWhen(std::vector<std::pair<ExprPtr, ExprPtr>> whens, ExprPtr elseExpr);
// Simple CASE x WHEN v1 THEN r1 ...: rewritten to a searched CASE with x = vi conditions.
ExprPtr simpleCase(ExprPtr operand, std::vector<std::pair<ExprPtr, ExprPtr>> whens,
    ExprPtr elseExpr);

ExprPtr andOf(ExprPtr lhs, ExprPtr rhs);
ExprPtr orOf(ExprPtr lhs, ExprPtr rhs);
ExprPtr xorOf(ExprPtr lhs, ExprPtr rhs);
ExprPtr notOf(ExprPtr child);
// Casts both sides to their common type. NULL if either side is NULL.
ExprPtr comparison(CmpOp op, ExprPtr lhs, ExprPtr rhs);
ExprPtr isNull(ExprPtr child);
ExprPtr isNotNull(ExprPtr child);
// x IN list == LIST_CONTAINS(list, x): false (not NULL) when x is absent even if the list has NULLs;
// NULL when x or the list is NULL.
ExprPtr in(ExprPtr value, ExprPtr list);

// [e1, e2, ...]: elements are cast to their common type; [] has element type ANY until a
// consumer coerces it (castIfNeeded / commonType).
ExprPtr list(std::vector<ExprPtr> elements);
// {name1: e1, ...}
ExprPtr structOf(std::vector<std::string> names, std::vector<ExprPtr> values);
// x[i]: 1-based, negative counts from the end. LIST / ARRAY -> element, STRING -> 1-char string,
// MAP -> value of key i.
ExprPtr subscript(ExprPtr container, ExprPtr index);
// x[from:to] (1-based, inclusive). Missing bounds may be null.
ExprPtr slice(ExprPtr container, ExprPtr from, ExprPtr to);
// x.name on STRUCT / NODE / REL / PATH (field name match is case-insensitive).
ExprPtr field(ExprPtr child, std::string_view name);
ExprPtr fieldAt(ExprPtr child, uint32_t index);

// Lambda for list functions. The binder binds the list argument first, then creates one lambdaVar
// per parameter with the list's element type (LIST_REDUCE: both accumulator and element), binds
// the body against them, and passes the result as an argument of function():
//   auto x = expr::lambdaVar(7, elementType, "x");
//   expr::function("list_transform", {list, expr::lambda({7}, expr::function("+", {x, one}))});
// Variable ids only need to be unique within one expression tree.
ExprPtr lambda(std::vector<uint32_t> varIds, ExprPtr body);
// ALL / ANY / NONE / SINGLE (x IN list WHERE predicate). `predicate` uses lambdaVar(varId, ...).
enum class Quantifier : uint8_t { ALL, ANY, NONE, SINGLE };
ExprPtr quantifier(Quantifier q, ExprPtr list, uint32_t varId, ExprPtr predicate);

// UNION_VALUE(name := value): a UNION with the single member `name`.
ExprPtr unionValue(std::string name, ExprPtr value);

// Aggregate placeholder (COUNT(*) has no arguments).
ExprPtr aggregate(std::string_view name, std::vector<ExprPtr> args, bool distinct);
ExprPtr subquery(uint32_t id, LogicalType type);
// Window function placeholder; `type` is its result type, children as WindowDef says.
ExprPtr window(std::shared_ptr<const WindowDef> def, const AggregateFunction* aggregate, LogicalType type,
    std::vector<ExprPtr> children);

} // namespace expr

// Type rules shared by the binder: the type both sides are implicitly cast to when compared,
// combined in a list, or unified in CASE. Throws BinderException if there is none.
LogicalType commonType(const LogicalType& a, const LogicalType& b);
// Whether `from` converts to `to` implicitly (argument passing) / explicitly (CAST).
bool implicitlyCastable(const LogicalType& from, const LogicalType& to);
bool explicitlyCastable(const LogicalType& from, const LogicalType& to);
// An explicit CAST does not rename the fields of a struct (assignment to a property goes by position).
bool castRenamesFields(const LogicalType& from, const LogicalType& to);

const char* cmpOpSymbol(CmpOp op);

} // namespace creekdb
