#pragma once

#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "parser/ast/node.h"
#include "parser/ast/type_name.h"

namespace creekdb::parser {

struct PatternElement;
struct MatchClause;

// Expressions (guide/07 EXP rows, guide/10 TT-04).
//
// Operator precedence, loosest first. It follows the reference implementation (checked against it
// as a black box), which differs from openCypher 9 in the middle of the table:
//    OR < XOR < AND < NOT < comparison (= <> < <= > >=, at most one per operand: `a = b = c`
//    is an error) < | < & < << >> < + - < * / % < ^ (left-assoc)
//    < STARTS WITH, ENDS WITH, CONTAINS, =~, IN, IS [NOT] NULL, period predicates (left-assoc;
//      their right operand is a primary with property access and subscripts)
//    < prefix - + < postfix ! (factorial, at most one) < property access, subscript, slice
//    < primary (the sign of a number literal is part of the literal).
// Examples: `1 + x IS NULL` is `1 + (x IS NULL)`; `-x IS NULL` is `(-x) IS NULL`;
// `-x!` is `-(x!)` but `-3!` is `(-3)!`; `-x ^ 2` is `(-x) ^ 2` and `-2 ^ 2` is `(-2) ^ 2`.
enum class ExprKind : uint8_t {
    LITERAL,               // LiteralExpr
    PARAMETER,             // ParameterExpr        $x, $1
    VARIABLE,              // VariableExpr         n
    PROPERTY,              // PropertyExpr         n.name, struct field access
    ALL_PROPERTIES,        // AllPropertiesExpr    n.*
    LIST,                  // ListExpr             [1, 2]
    MAP,                   // MapExpr              {a: 1, b: 'x'}
    UNARY,                 // UnaryExpr            NOT a, -a, a!, a IS NULL
    BINARY,                // BinaryExpr           a + b, a AND b, a STARTS WITH b, a IN b, ...
    FUNCTION_CALL,         // FunctionCallExpr     f(a), count(*), count(DISTINCT a), f(x := 1)
    CASE,                  // CaseExpr             both forms
    CAST,                  // CastExpr             CAST(x AS INT64), TIMESTAMP '2026-01-01'
    SUBSCRIPT,             // SubscriptExpr        list[i], map[k]
    SLICE,                 // SliceExpr            list[a:b], list[:b], list[a:]
    LIST_COMPREHENSION,    // ListComprehensionExpr     [x IN list WHERE p | e]
    PATTERN_COMPREHENSION, // PatternComprehensionExpr  [p = (a)-->(b) WHERE c | e]
    QUANTIFIER,            // QuantifierExpr       ALL / ANY / NONE / SINGLE (x IN list WHERE p)
    SUBQUERY,              // SubqueryExpr         EXISTS { MATCH ... }, COUNT { ... }, VALUE { ... }, COLLECT { ... }, (a)-->(b)
    LAMBDA,                // LambdaExpr           x -> e, (x, y) -> e (only as a function argument)
};

// Base of every expression. `pos` is where the expression starts and `end` the byte offset just
// past its last character, so `text.substr(pos.offset, end - pos.offset)` is the expression as
// written (QueryStatement keeps the statement text for that, see statement.h).
struct Expr {
    explicit Expr(ExprKind kind) : kind(kind) {}
    virtual ~Expr() = default;
    Expr(const Expr&) = delete;
    Expr& operator=(const Expr&) = delete;

    ExprKind kind;
    SourcePos pos;
    uint32_t end = 0;
    // Levels of operator / postfix nodes stacked up to this one inside one parseExpression frame
    // (parser bookkeeping for the depth limit; 1 for every other node).
    uint32_t depth = 1;

    template <typename T> T& as() {
        assert(kind == T::KIND);
        return static_cast<T&>(*this);
    }
    template <typename T> const T& as() const {
        assert(kind == T::KIND);
        return static_cast<const T&>(*this);
    }
};

enum class LiteralKind : uint8_t { NULL_VALUE, BOOLEAN, INTEGER, DOUBLE, STRING };

// NULL, true / false, integer, floating-point and string literals.
//   INTEGER: `text` holds the digits as written. Minus signs in front of a number belong to the
//            literal ("-9223372036854775808"; `--3` is "3"), at the precedence of a primary:
//            `-1 IS NULL` is `(-1) IS NULL` and `-2 ^ 2` is `(-2) ^ 2`, as in the reference. The
//            value may not fit in INT64
//            (the reference types such literals as INT128): range checks belong to the binder.
//   DOUBLE:  `text` as written, e.g. "1.5", "-2E-3", ".5".
//   STRING:  `text` is the decoded value. Escapes: \\ \' \" give the character, \uXXXX and
//            \UXXXXXXXX give the code point, and \b \f \n \r \t (either case) give the letter
//            itself (this is what the reference implementation does).
struct LiteralExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::LITERAL;
    LiteralExpr() : Expr(KIND) {}
    LiteralKind literalKind = LiteralKind::NULL_VALUE;
    bool boolValue = false; // BOOLEAN
    std::string text;       // INTEGER, DOUBLE, STRING
};

// $name or $1 (the name is "1").
struct ParameterExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::PARAMETER;
    ParameterExpr() : Expr(KIND) {}
    std::string name;
};

// A bare name: a variable in scope (or, for the few places documented below, a property name or
// an option word).
struct VariableExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::VARIABLE;
    VariableExpr() : Expr(KIND) {}
    std::string name;
};

// object.name: a node / relationship property or a struct field.
struct PropertyExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::PROPERTY;
    PropertyExpr() : Expr(KIND) {}
    ExprPtr object;
    std::string name;
};

// object.* : all properties of a node / relationship (only meaningful as a projection item).
struct AllPropertiesExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::ALL_PROPERTIES;
    AllPropertiesExpr() : Expr(KIND) {}
    ExprPtr object;
};

// [e1, e2, ...]. As in the reference, elements after the first may be left empty and are NULL:
// `[1,,2]` and `[1,]` have three and two elements.
struct ListExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::LIST;
    ListExpr() : Expr(KIND) {}
    std::vector<ExprPtr> elements;
};

// {k1: e1, k2: e2}: a struct value in the reference (STRUCT_PACK). Keys may be names or strings.
struct MapExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::MAP;
    MapExpr() : Expr(KIND) {}
    std::vector<MapEntry> entries;
};

enum class UnaryOp : uint8_t {
    NOT,         // NOT a
    NEGATE,      // -a (never for a number: the sign is part of the literal)
    PLUS,        // +a
    FACTORIAL,   // a!
    IS_NULL,     // a IS NULL
    IS_NOT_NULL, // a IS NOT NULL
};

struct UnaryExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::UNARY;
    UnaryExpr() : Expr(KIND) {}
    UnaryOp op = UnaryOp::NOT;
    ExprPtr operand;
};

enum class BinaryOp : uint8_t {
    OR,
    XOR,
    AND,
    EQ,          // =
    NE,          // <>
    LT,          // <
    LE,          // <=
    GT,          // >
    GE,          // >=
    BIT_OR,      // |
    BIT_AND,     // &
    SHIFT_LEFT,  // <<
    SHIFT_RIGHT, // >>
    ADD,         // + (numbers, strings, lists, temporal arithmetic)
    SUBTRACT,    // -
    MULTIPLY,    // *
    DIVIDE,      // /
    MODULO,      // %
    POWER,       // ^
    STARTS_WITH, // a STARTS WITH b
    ENDS_WITH,   // a ENDS WITH b
    CONTAINS,    // a CONTAINS b: string containment, or period containment (TT-04 `p CONTAINS
                 // q / t`) when the operands are periods
    REGEX_MATCH, // a =~ b
    IN,          // a IN list
    // Period predicates (guide/10 TT-04), written infix: `p OVERLAPS q`.
    OVERLAPS,             // intersection is not empty (SQL:2011 semantics)
    PRECEDES,             // p PRECEDES q
    SUCCEEDS,             // p SUCCEEDS q
    IMMEDIATELY_PRECEDES, // p IMMEDIATELY PRECEDES q
    IMMEDIATELY_SUCCEEDS, // p IMMEDIATELY SUCCEEDS q
    EQUALS,               // p EQUALS q
};

struct BinaryExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::BINARY;
    BinaryExpr() : Expr(KIND) {}
    BinaryOp op = BinaryOp::AND;
    ExprPtr left;
    ExprPtr right;
};

// OVER (...) of a window function call (RL-04..RL-07). Frames: `ROWS | RANGE bound` is shorthand
// for BETWEEN bound AND CURRENT ROW; hasFrame is false when no frame was written.
enum class WindowBoundKind : uint8_t {
    UNBOUNDED_PRECEDING,
    PRECEDING, // offset PRECEDING
    CURRENT_ROW,
    FOLLOWING, // offset FOLLOWING
    UNBOUNDED_FOLLOWING,
};

struct WindowBound {
    WindowBoundKind kind = WindowBoundKind::CURRENT_ROW;
    ExprPtr offset; // PRECEDING, FOLLOWING
};

// [NULLS FIRST | NULLS LAST] of a sort key (CY-95). DEFAULT: NULL sorts as the largest value.
enum class NullsOrder : uint8_t { DEFAULT, FIRST, LAST };

struct WindowOrderItem {
    ExprPtr expr;
    bool descending = false;
    NullsOrder nulls = NullsOrder::DEFAULT;
};

// baseName (CY-98): the named window this one starts from: `OVER w` (bareName, nothing else is set) or
// `OVER (w ORDER BY x)` and `WINDOW v AS (w ...)`.
struct WindowSpec {
    std::string baseName;
    bool bareName = false;
    std::vector<ExprPtr> partitionBy;
    std::vector<WindowOrderItem> orderBy;
    bool hasFrame = false;
    bool rangeFrame = false;  // RANGE, else ROWS or
    bool groupsFrame = false; // GROUPS
    WindowBound start;
    WindowBound end;
};

// `name AS (spec)` of the WINDOW clause (CY-98).
struct NamedWindow {
    SourcePos pos;
    std::string name;
    std::unique_ptr<WindowSpec> spec;
};

// name(args). Also used for:
//   count(*)                star = true, no args
//   f(x) OVER (...)         over set (a window function call)
//   f(DISTINCT x)           distinct = true
//   f(x, mode := 'FWD')     argNames = {"", "mode"} (named arguments, as in table functions and
//                           union_value(a := 1))
//   CAST(x, 'INT64')        the function form of CAST (the `AS` form is a CastExpr)
// Allen relations and other period functions (guide/10 TT-02/03/05) are ordinary calls:
// MEETS(p, q). `name` is kept as written; a namespace-qualified name keeps its dots
// ("temporal.t_reach").
struct FunctionCallExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::FUNCTION_CALL;
    FunctionCallExpr() : Expr(KIND) {}
    std::string name;
    bool distinct = false;
    bool star = false;
    std::vector<ExprPtr> args;
    std::vector<std::string> argNames; // always args.size() entries; "" for a positional argument
    std::unique_ptr<WindowSpec> over;  // may be null
};

struct CaseAlternative {
    SourcePos pos; // the WHEN
    ExprPtr when;
    ExprPtr then;
};

// CASE [subject] WHEN w THEN t ... [ELSE e] END. `subject` is null for the searched form.
struct CaseExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::CASE;
    CaseExpr() : Expr(KIND) {}
    ExprPtr subject;
    std::vector<CaseAlternative> alternatives;
    ExprPtr elseExpr; // may be null
};

// CAST(operand AS type), or a typed literal `TIMESTAMP '2026-01-01'` (guide/10 TT-01; the type
// is one of DATE, TIMESTAMP*, INTERVAL, DURATION and the operand a string literal).
struct CastExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::CAST;
    CastExpr() : Expr(KIND) {}
    ExprPtr operand;
    TypeName type;
    bool typedLiteral = false;
};

// object[index]
struct SubscriptExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::SUBSCRIPT;
    SubscriptExpr() : Expr(KIND) {}
    ExprPtr object;
    ExprPtr index;
};

// object[from:to]; either bound may be null (omitted).
struct SliceExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::SLICE;
    SliceExpr() : Expr(KIND) {}
    ExprPtr object;
    ExprPtr from;
    ExprPtr to;
};

// [variable IN list WHERE where | projection]; `where` and `projection` may be null.
struct ListComprehensionExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::LIST_COMPREHENSION;
    ListComprehensionExpr() : Expr(KIND) {}
    std::string variable;
    ExprPtr list;
    ExprPtr where;
    ExprPtr projection;
};

// [pattern WHERE where | projection]; the pattern may be named (`p = (a)-->(b)`, see
// PatternElement::pathVariable); `where` may be null.
struct PatternComprehensionExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::PATTERN_COMPREHENSION;
    PatternComprehensionExpr();
    ~PatternComprehensionExpr() override;
    std::unique_ptr<PatternElement> pattern;
    ExprPtr where;
    ExprPtr projection;
};

enum class QuantifierKind : uint8_t { ALL, ANY, NONE, SINGLE };

// ALL(variable IN list WHERE where), likewise ANY / NONE / SINGLE. WHERE is mandatory.
struct QuantifierExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::QUANTIFIER;
    QuantifierExpr() : Expr(KIND) {}
    QuantifierKind quantifier = QuantifierKind::ALL;
    std::string variable;
    ExprPtr list;
    ExprPtr where;
};

enum class SubqueryKind : uint8_t { EXISTS, COUNT, VALUE, COLLECT };

struct QueryStatement;

// EXISTS { MATCH patterns [WHERE ...] [HINT ...] } and COUNT { ... } (guide/07 CY-19, CY-20).
// The keyword MATCH inside the braces is optional. The body is a MatchClause (never OPTIONAL);
// variables of the outer query that appear in it are correlated.
// A bare relationship pattern used as an expression, `WHERE (a)-[:knows]->(b)`, is an EXISTS
// subquery with `patternPredicate = true` and a one-pattern body.
// VALUE { query } and COLLECT { query } (RL-01, RL-02) have a whole query as their body (`query`);
// it returns one column.
struct SubqueryExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::SUBQUERY;
    SubqueryExpr();
    ~SubqueryExpr() override;
    SubqueryKind subquery = SubqueryKind::EXISTS;
    bool patternPredicate = false;
    std::unique_ptr<MatchClause> match;
    std::unique_ptr<QueryStatement> query; // VALUE, COLLECT
    // COUNT { MATCH ... RETURN [DISTINCT] items } (CY-20; guide/07 beyond the reference).
    bool returnDistinct = false;
    std::vector<ExprPtr> returnItems;
};

// params -> body, e.g. `x -> x * 2`, `(x, y) -> x + y` (LIST_TRANSFORM, LIST_FILTER,
// LIST_REDUCE; guide/07 EXP-11).
struct LambdaExpr : Expr {
    static constexpr ExprKind KIND = ExprKind::LAMBDA;
    LambdaExpr() : Expr(KIND) {}
    std::vector<std::string> params;
    ExprPtr body;
};

} // namespace creekdb::parser
