#pragma once

#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "parser/ast/expression.h"
#include "parser/ast/node.h"
#include "parser/ast/pattern.h"
#include "parser/ast/temporal.h"
#include "parser/ast/type_name.h"

// Clauses of a query (guide/07 sections 1.1 and 1.2).
namespace creekdb::parser {

struct QueryStatement;

enum class ClauseKind : uint8_t {
    // reading clauses
    MATCH,     // MatchClause      [OPTIONAL] MATCH
    UNWIND,    // UnwindClause
    CALL,      // CallClause       CALL f(...) [YIELD ...] [WHERE ...]
    LOAD_FROM, // LoadFromClause   LOAD [WITH HEADERS (...)] FROM ...
    // projections
    WITH,      // WithClause
    RETURN,    // ReturnClause
    // updating clauses
    CREATE,    // CreateClause
    MERGE,     // MergeClause
    SET,       // SetClause
    DELETE,    // DeleteClause     [DETACH] DELETE
    REMOVE,    // RemoveClause
    FOREACH,   // ForeachClause
    CALL_SUBQUERY, // SubqueryCallClause  CALL [(a, b)] { query } [IN TRANSACTIONS ...]
};

struct Clause {
    explicit Clause(ClauseKind kind) : kind(kind) {}
    virtual ~Clause() = default;
    Clause(const Clause&) = delete;
    Clause& operator=(const Clause&) = delete;

    ClauseKind kind;
    SourcePos pos;

    bool isReading() const {
        return kind == ClauseKind::MATCH || kind == ClauseKind::UNWIND ||
               kind == ClauseKind::CALL || kind == ClauseKind::LOAD_FROM || kind == ClauseKind::CALL_SUBQUERY;
    }
    bool isUpdating() const {
        return kind == ClauseKind::CREATE || kind == ClauseKind::MERGE ||
               kind == ClauseKind::SET || kind == ClauseKind::DELETE ||
               kind == ClauseKind::REMOVE || kind == ClauseKind::FOREACH;
    }

    template <typename T> T& as() {
        assert(kind == T::KIND);
        return static_cast<T&>(*this);
    }
    template <typename T> const T& as() const {
        assert(kind == T::KIND);
        return static_cast<const T&>(*this);
    }
};
using ClausePtr = std::unique_ptr<Clause>;

// [OPTIONAL] MATCH p1, p2 [WHERE e] [HINT h], with time qualifiers (temporal.h) allowed after the
// patterns, after WHERE and after HINT; they are collected in order in `temporal`
// (CY-01..CY-12, CY-24, CY-T5). Also the body of EXISTS / COUNT subqueries.
struct MatchClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::MATCH;
    MatchClause() : Clause(KIND) {}
    bool optional = false;
    std::vector<PatternElement> patterns;
    std::vector<TemporalQualifier> temporal;
    ExprPtr where;                 // may be null
    std::unique_ptr<JoinHint> hint; // may be null
};

// UNWIND list AS alias (CY-18)
struct UnwindClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::UNWIND;
    UnwindClause() : Clause(KIND) {}
    ExprPtr list;
    std::string alias;
};

// `name [AS alias]` after YIELD.
struct YieldItem {
    SourcePos pos;
    std::string name;
    std::string alias; // "" when not renamed
};

// CALL f(args) [YIELD a, b AS c] [WHERE e] inside a query (CY-21). A query may also consist of
// just this clause (`CALL show_tables()`), and table functions such as PROJECT_GRAPH,
// PROJECT_TEMPORAL_GRAPH (CY-T1), T_REACH (CY-T2), TEMPORAL_DIFF are called this way.
struct CallClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::CALL;
    CallClause() : Clause(KIND) {}
    std::unique_ptr<FunctionCallExpr> function;
    std::vector<YieldItem> yield; // empty = no YIELD
    ExprPtr where;                // may be null
};

// CALL [(a, b) | (*) | ()] { query } [IN TRANSACTIONS [OF n ROW[S]]] (CY-91): the query runs for every
// row, sees the variables the brackets list (none without them), and its rows join the row they came
// from. A query that ends in an updating clause returns nothing, and the rows go on as they were.
struct SubqueryCallClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::CALL_SUBQUERY;
    SubqueryCallClause();
    ~SubqueryCallClause() override;
    bool importAll = false; // CALL (*)
    std::vector<std::string> imports;
    std::unique_ptr<QueryStatement> body;
    bool inTransactions = false;
    ExprPtr batchRows; // may be null: the default size
};

// `name TYPE [DEFAULT e] [PRIMARY KEY]`: a column in DDL, or a column of LOAD WITH HEADERS.
struct ColumnDefinition {
    SourcePos pos;
    std::string name;
    TypeName type;
    ExprPtr defaultValue;    // may be null
    bool primaryKey = false; // written inline (`id INT64 PRIMARY KEY`)
    // CN-01..CN-03, in CREATE NODE / REL TABLE: `NOT NULL`, `UNIQUE`, `CHECK (expression)` (over the
    // table's properties by name; may be null). Any order, after the type.
    bool notNull = false;
    bool unique = false;
    ExprPtr check;
};

// A constraint of CREATE NODE / REL TABLE written as a table element: UNIQUE (a, b) or CHECK (expression).
struct TableConstraint {
    SourcePos pos;
    std::vector<std::string> unique; // empty for CHECK
    ExprPtr check;                   // null for UNIQUE
};

enum class DataSourceKind : uint8_t {
    FILES,     // 'file.csv', ['a.csv', 'b.csv'], ('x.npy', 'y.npy'); globs are kept as written
    QUERY,     // (MATCH ... RETURN ...)  (CY-37)
    PARAMETER, // $df: a data frame / Arrow table passed by the client (CY-23, CY-36)
    VARIABLE,  // df: an object the client registered under this name, or alias.table: a table of a
               // database attached with ATTACH
    FUNCTION,  // table_info('person'): the rows of a table function
};

// The source of COPY FROM and LOAD FROM.
struct DataSource {
    DataSource();
    ~DataSource();
    DataSource(DataSource&&) noexcept;
    DataSource& operator=(DataSource&&) noexcept;

    SourcePos pos;
    DataSourceKind kind = DataSourceKind::FILES;
    std::vector<std::string> paths;             // FILES
    std::unique_ptr<QueryStatement> query;      // QUERY
    std::string name;                           // PARAMETER (without '$'), VARIABLE
    std::unique_ptr<FunctionCallExpr> function; // FUNCTION
};

// LOAD [WITH HEADERS (a INT64, ...)] FROM source [(options)] [WHERE e] (CY-23)
struct LoadFromClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::LOAD_FROM;
    LoadFromClause() : Clause(KIND) {}
    std::vector<ColumnDefinition> headers; // empty = no WITH HEADERS
    DataSource source;
    std::vector<Option> options;
    ExprPtr where; // may be null
};

// One projected expression. `text` is the expression as written, without the alias (the default
// column name), e.g. "count(*)" or "(a.x + 1) * 2".
struct ProjectionItem {
    SourcePos pos;
    ExprPtr expr;
    std::string alias; // "" when there is no AS
    std::string text;
};

struct SortItem {
    SourcePos pos;
    ExprPtr expr;
    bool descending = false; // DESC / DESCENDING
    NullsOrder nulls = NullsOrder::DEFAULT;
};

// The part shared by WITH and RETURN: [DISTINCT] (* | items) [WINDOW w AS (...), ...] [ORDER BY ...]
// [SKIP e] [LIMIT e] (CY-13..CY-16, CY-98). `*` may be followed by more items (`RETURN *, a.x AS y`).
struct ProjectionBody {
    bool distinct = false;
    bool star = false;
    std::vector<ProjectionItem> items;
    std::vector<NamedWindow> windows;
    std::vector<SortItem> orderBy;
    ExprPtr skip;  // may be null
    ExprPtr limit; // may be null
};

// WITH body [WHERE e] (CY-14)
struct WithClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::WITH;
    WithClause() : Clause(KIND) {}
    ProjectionBody body;
    ExprPtr where; // may be null
};

// RETURN body; always the last clause of a single query (CY-13)
struct ReturnClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::RETURN;
    ReturnClause() : Clause(KIND) {}
    ProjectionBody body;
};

// CREATE p1, p2 [VALID FROM a [TO b]] (CY-30; valid-time insert TU-01)
struct CreateClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::CREATE;
    CreateClause() : Clause(KIND) {}
    std::vector<PatternElement> patterns;
    ExprPtr validFrom; // may be null
    ExprPtr validTo;   // may be null
};

enum class SetItemKind : uint8_t {
    PROPERTY,    // n.prop = e        (target: a PropertyExpr)
    REPLACE_ALL, // n = {map}         (variable)
    MERGE_MAP,   // n += {map}        (variable)
    LABELS,      // n:Label1:Label2   (variable, labels)
};

struct SetItem {
    SourcePos pos;
    SetItemKind kind = SetItemKind::PROPERTY;
    ExprPtr target;       // PROPERTY
    std::string variable; // REPLACE_ALL, MERGE_MAP, LABELS
    ExprPtr value;        // PROPERTY, REPLACE_ALL, MERGE_MAP
    std::vector<std::string> labels; // LABELS
};

// SET items [FOR PORTION OF VALID TIME FROM a TO b] (CY-32, TU-02)
struct SetClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::SET;
    SetClause() : Clause(KIND) {}
    std::vector<SetItem> items;
    std::unique_ptr<PortionSpec> portion; // may be null
};

// ON CREATE SET ... / ON MATCH SET ...
struct MergeAction {
    SourcePos pos;
    bool onCreate = true; // false = ON MATCH
    std::vector<SetItem> items;
};

// MERGE p1[, p2] [ON CREATE SET ... | ON MATCH SET ...]* (CY-31)
struct MergeClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::MERGE;
    MergeClause() : Clause(KIND) {}
    std::vector<PatternElement> patterns;
    std::vector<MergeAction> actions;
};

// [DETACH] DELETE e1, e2 [FOR PORTION OF VALID TIME FROM a TO b] (CY-33, TU-03)
struct DeleteClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::DELETE;
    DeleteClause() : Clause(KIND) {}
    bool detach = false;
    std::vector<ExprPtr> targets;
    std::unique_ptr<PortionSpec> portion; // may be null
};

enum class RemoveItemKind : uint8_t {
    PROPERTY, // REMOVE n.prop   (target: a PropertyExpr)
    LABELS,   // REMOVE n:Label  (variable, labels)
};

struct RemoveItem {
    SourcePos pos;
    RemoveItemKind kind = RemoveItemKind::PROPERTY;
    ExprPtr target;
    std::string variable;
    std::vector<std::string> labels;
};

// REMOVE items. Parsed for completeness; guide/07 CY-82 says the reference does not support it.
struct RemoveClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::REMOVE;
    RemoveClause() : Clause(KIND) {}
    std::vector<RemoveItem> items;
};

// FOREACH (variable IN list | updating clauses) (CY-92): for every input row and every element, the
// clauses run; the rows go on as they were. What the clauses bind is not visible after it.
struct ForeachClause : Clause {
    static constexpr ClauseKind KIND = ClauseKind::FOREACH;
    ForeachClause() : Clause(KIND) {}
    std::string variable;
    ExprPtr list;
    std::vector<ClausePtr> clauses;
};

} // namespace creekdb::parser
