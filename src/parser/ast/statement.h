#pragma once

#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "parser/ast/clause.h"
#include "parser/ast/expression.h"
#include "parser/ast/node.h"
#include "parser/ast/temporal.h"
#include "parser/ast/type_name.h"

// Statements: what parse() returns, one per `;`-separated statement (guide/07 section 1).
namespace creekdb::parser {

enum class StatementKind : uint8_t {
    QUERY,             // QueryStatement             MATCH ... RETURN ..., CALL f(), UNION
    EXPLAIN,           // ExplainStatement           EXPLAIN [LOGICAL] s, PROFILE s     CY-25
    CREATE_NODE_TABLE, // CreateNodeTableStatement                                     CY-50, CY-53
    CREATE_REL_TABLE,  // CreateRelTableStatement    also REL TABLE GROUP              CY-51..53
    CREATE_SEQUENCE,   // CreateSequenceStatement                                      CY-57
    CREATE_TYPE,       // CreateTypeStatement                                          CY-58
    CREATE_MACRO,      // CreateMacroStatement                                         CY-59
    DROP,              // DropStatement              DROP TABLE / SEQUENCE / MACRO / TYPE CY-56
    ALTER_TABLE,       // AlterTableStatement                                          CY-54, TD-08/09
    COMMENT_ON,        // CommentOnStatement         COMMENT ON TABLE t IS '...'       CY-55
    COPY_FROM,         // CopyFromStatement                                            CY-35..38
    COPY_TO,           // CopyToStatement                                              CY-40
    TRANSACTION,       // TransactionStatement       BEGIN / COMMIT / ROLLBACK / CHECKPOINT CY-70/71
    SET_CONFIG,        // SetConfigStatement         CALL threads = 4                  CY-22
    ATTACH,            // AttachStatement                                              CY-72
    DETACH,            // DetachStatement            DETACH db                         CY-72
    USE,               // UseStatement               USE db                            CY-72
    EXTENSION,         // ExtensionStatement         INSTALL / LOAD / UNINSTALL / UPDATE CY-73
    EXPORT_DATABASE,   // ExportDatabaseStatement                                      CY-74
    IMPORT_DATABASE,   // ImportDatabaseStatement                                      CY-74
    CREATE_INDEX,      // CreateIndexStatement       CREATE INDEX / CREATE CONSTRAINT  IX-10..12, CN-01..03
};

struct Statement {
    explicit Statement(StatementKind kind) : kind(kind) {}
    virtual ~Statement() = default;
    Statement(const Statement&) = delete;
    Statement& operator=(const Statement&) = delete;

    StatementKind kind;
    SourcePos pos;
    // This statement as written (without the terminating ';'), and the byte offset of its first
    // character in the text given to parse(). Nested statements (EXPLAIN's inner statement,
    // COPY FROM (query), CREATE TABLE ... AS query) have their own text and offset too.
    std::string text;
    uint32_t textOffset = 0;
    // Top-level statements only: the byte offsets, relative to textOffset, where this statement and
    // every statement or clause nested in it (subqueries, EXPLAIN's statement) starts. Restricted
    // connections (main/restricted.h) look for forbidden keywords there and only there.
    std::vector<uint32_t> clauseStarts;

    // The source text of an expression of this statement (or of a statement nested in it), e.g.
    // for default column names.
    std::string_view sourceOf(const Expr& expr) const {
        return std::string_view(text).substr(expr.pos.offset - textOffset, expr.end - expr.pos.offset);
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
using StatementPtr = std::unique_ptr<Statement>;

// One operand of UNION: clauses in order, optionally prefixed by query-level time qualifiers
// (`AT VALID TIME t MATCH ...`, TQ-01) and/or SEQUENCED (TQ-07). Query-level qualifiers apply to
// every MATCH of this single query that has no qualifier of the same dimension of its own.
//
// The parser checks the clause order: reading clauses, then updating clauses, then WITH or RETURN
// (a reading clause after an updating clause needs a WITH in between); RETURN only at the end;
// the last clause is RETURN, an updating clause or CALL.
struct SingleQuery {
    SourcePos pos;
    std::unique_ptr<SequencedSpec> sequenced; // may be null
    std::vector<TemporalQualifier> temporal;
    std::vector<ClausePtr> clauses;
};

struct QueryStatement;

// `name AS { query }` of WITH at the start of a statement (RL-03).
struct CommonTableExpr {
    SourcePos pos;
    std::string name;
    std::unique_ptr<QueryStatement> query;
};

enum class SetOperator : uint8_t { UNION, INTERSECT, EXCEPT };

// A query: parts[0] UNION [ALL] parts[1] ... (CY-17; INTERSECT, EXCEPT: CY-96), after the CTEs it declares
// (later ones may read earlier ones; LOAD FROM name reads one). As in SQL, INTERSECT binds tighter; the
// rest go left to right.
struct QueryStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::QUERY;
    QueryStatement() : Statement(KIND) {}
    std::vector<CommonTableExpr> ctes;
    std::vector<SingleQuery> parts;
    // parts.size() - 1 entries each: setOps[i] joins parts[i] and parts[i+1], unionAll[i] says ALL.
    std::vector<SetOperator> setOps;
    std::vector<bool> unionAll;
};

enum class ExplainKind : uint8_t { PHYSICAL, LOGICAL, PROFILE };

// EXPLAIN s (PHYSICAL), EXPLAIN LOGICAL s, PROFILE s
struct ExplainStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::EXPLAIN;
    ExplainStatement() : Statement(KIND) {}
    ExplainKind explain = ExplainKind::PHYSICAL;
    StatementPtr statement;
};

// CREATE NODE TABLE [IF NOT EXISTS] name (columns, PRIMARY KEY (c) [WITHOUT OVERLAPS],
//     [EVENT TIME (ts)], [VALID TIME (vf, vt)]) [WITH SYSTEM VERSIONING [HISTORY RETENTION e]]
// CREATE NODE TABLE [IF NOT EXISTS] name AS query
// For the first form the parser guarantees exactly one primary key (inline or not): `primaryKey`, or with
// several columns (`PRIMARY KEY (a, b)`, CY-97) `compositeKey` and an empty `primaryKey`; for the AS form
// `columns` is empty and `primaryKey` is "".
struct CreateNodeTableStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::CREATE_NODE_TABLE;
    CreateNodeTableStatement() : Statement(KIND) {}
    std::string tableName;
    bool ifNotExists = false;
    std::vector<ColumnDefinition> columns;
    std::string primaryKey;
    std::vector<std::string> compositeKey;
    TemporalTableSpec temporal;
    std::unique_ptr<QueryStatement> asQuery; // AS form; null otherwise
    std::vector<TableConstraint> constraints; // UNIQUE (a, b), CHECK (e) elements (CN-01, CN-03)
};

// FROM a TO b
struct RelConnection {
    SourcePos pos;
    std::string from;
    std::string to;
};

// CREATE REL TABLE [GROUP] [IF NOT EXISTS] name (FROM a TO b[, FROM c TO d ...], columns,
//     [multiplicity], [EVENT TIME (ts)], [VALID TIME (vf, vt)]) [WITH SYSTEM VERSIONING ...]
//     [WITH (options)] [AS query]
// The items inside the parentheses may come in any order. The multiplicity is any single word
// standing alone (`..., MANY_ONE)`); the reference accepts MANY_MANY, MANY_ONE, ONE_MANY and
// ONE_ONE and reports anything else in the binder ("Cannot bind X as relationship multiplicity").
struct CreateRelTableStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::CREATE_REL_TABLE;
    CreateRelTableStatement() : Statement(KIND) {}
    std::string tableName;
    bool ifNotExists = false;
    bool group = false; // REL TABLE GROUP (deprecated syntax, CY-52)
    std::vector<RelConnection> connections;
    std::vector<ColumnDefinition> columns;
    std::string multiplicity; // upper-cased as written; "" = not given (MANY_MANY)
    TemporalTableSpec temporal;
    std::vector<Option> options;             // WITH (storage_direction = 'fwd')
    std::unique_ptr<QueryStatement> asQuery; // may be null
    std::vector<TableConstraint> constraints; // CHECK (e) elements (CN-03); UNIQUE is refused by the binder
};

// CREATE SEQUENCE [IF NOT EXISTS] name [START [WITH] n] [INCREMENT [BY] n]
//     [MINVALUE n | NO MINVALUE] [MAXVALUE n | NO MAXVALUE] [CYCLE | NO CYCLE]
// Numbers are kept as signed integer text ("-9223372036854775808"); the binder checks the range.
struct CreateSequenceStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::CREATE_SEQUENCE;
    CreateSequenceStatement() : Statement(KIND) {}
    std::string name;
    bool ifNotExists = false;
    std::string startWith;   // "" = not given
    std::string incrementBy; // "" = not given
    std::string minValue;    // "" = not given (also for NO MINVALUE)
    std::string maxValue;    // "" = not given (also for NO MAXVALUE)
    bool cycle = false;
};

// CREATE TYPE name AS type
struct CreateTypeStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::CREATE_TYPE;
    CreateTypeStatement() : Statement(KIND) {}
    std::string name;
    TypeName type;
};

// A macro parameter: `x` or `y := default`.
struct MacroParameter {
    SourcePos pos;
    std::string name;
    ExprPtr defaultValue; // may be null
};

// CREATE MACRO name(params) AS expression
struct CreateMacroStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::CREATE_MACRO;
    CreateMacroStatement() : Statement(KIND) {}
    std::string name;
    std::vector<MacroParameter> params;
    ExprPtr body;
};

enum class DropKind : uint8_t { TABLE, SEQUENCE, MACRO, TYPE, INDEX, CONSTRAINT };

// DROP TABLE|SEQUENCE|MACRO|TYPE|INDEX|CONSTRAINT [IF EXISTS] name (the reference has only TABLE and
// SEQUENCE; guide/07 CY-56 adds MACRO; INDEX and CONSTRAINT: IX-10, CN-01)
struct DropStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::DROP;
    DropStatement() : Statement(KIND) {}
    DropKind dropKind = DropKind::TABLE;
    std::string name;
    bool ifExists = false;
};

enum class ConstraintKind : uint8_t { UNIQUE, NOT_NULL, CHECK };

// CREATE INDEX [name] [IF NOT EXISTS] FOR (n:Label) ON (n.p [, n.q ...])            IX-10, IX-11
// CREATE INDEX [name] [IF NOT EXISTS] FOR ()-[r:Type]-() ON (r.p [, ...])            IX-12 (-> or <- too)
// CREATE CONSTRAINT [name] [IF NOT EXISTS] FOR (n:Label) | FOR ()-[r:Type]-()
//     REQUIRE n.p IS UNIQUE | REQUIRE (n.p, n.q) IS UNIQUE                           CN-01
//     REQUIRE n.p IS NOT NULL | REQUIRE (n.p, n.q) IS NOT NULL                       CN-02
//     REQUIRE CHECK (expression) | REQUIRE expression                                CN-03
// `properties` are the names after `variable.`; the parser checks that they name the pattern's variable.
struct CreateIndexStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::CREATE_INDEX;
    CreateIndexStatement() : Statement(KIND) {}
    bool constraint = false; // CREATE CONSTRAINT
    std::string name;        // "" = not given
    bool ifNotExists = false;
    bool rel = false;
    std::string variable;
    std::string label;
    std::vector<std::string> properties;
    ConstraintKind constraintKind = ConstraintKind::UNIQUE; // constraints only
    ExprPtr check;                                          // CHECK only
};

enum class AlterAction : uint8_t {
    ADD_COLUMN,             // ADD [IF NOT EXISTS] name TYPE [DEFAULT e]           column
    DROP_COLUMN,            // DROP [IF EXISTS] name                               name
    RENAME_TABLE,           // RENAME TO newName                                   newName
    RENAME_COLUMN,          // RENAME name TO newName                              name, newName
    ADD_CONNECTION,         // ADD [IF NOT EXISTS] FROM a TO b                     connection
    DROP_CONNECTION,        // DROP [IF EXISTS] FROM a TO b                        connection
    ADD_EVENT_TIME,         // ADD EVENT TIME (ts)                         TD-08   columns
    DROP_EVENT_TIME,        // DROP EVENT TIME                             TD-08
    ADD_VALID_TIME,         // ADD VALID TIME (vf, vt)                     TD-08   columns
    DROP_VALID_TIME,        // DROP VALID TIME                             TD-08
    ADD_SYSTEM_VERSIONING,  // ADD SYSTEM VERSIONING                       TD-08
    DROP_SYSTEM_VERSIONING, // DROP SYSTEM VERSIONING                      TD-08
    SET_HISTORY_RETENTION,  // SET HISTORY RETENTION e                     TD-09   retention
};

// ALTER TABLE tableName <action>
struct AlterTableStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::ALTER_TABLE;
    AlterTableStatement() : Statement(KIND) {}
    std::string tableName;
    AlterAction action = AlterAction::ADD_COLUMN;
    bool ifExists = false;
    bool ifNotExists = false;
    ColumnDefinition column;
    std::string name;
    std::string newName;
    RelConnection connection;
    std::vector<std::string> columns;
    ExprPtr retention;
};

// COMMENT ON TABLE tableName IS 'comment'
struct CommentOnStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::COMMENT_ON;
    CommentOnStatement() : Statement(KIND) {}
    std::string tableName;
    std::string comment;
};

// COPY tableName [(col, ...)] FROM source [BY COLUMN] [(options)]
struct CopyFromStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::COPY_FROM;
    CopyFromStatement() : Statement(KIND) {}
    std::string tableName;
    bool hasColumnList = false;       // a column list was written; it may be empty: `COPY t() FROM`
    std::vector<std::string> columns;
    DataSource source;
    bool byColumn = false; // BY COLUMN (NPY files, one file per column)
    std::vector<Option> options;
};

// COPY (query) TO 'path' [(options)]  or  COPY tableName TO 'path' [(options)]
struct CopyToStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::COPY_TO;
    CopyToStatement() : Statement(KIND) {}
    std::unique_ptr<QueryStatement> query; // null when a table is copied
    std::string tableName;
    std::string path;
    std::vector<Option> options;
};

enum class TransactionAction : uint8_t {
    BEGIN_READ_WRITE, // BEGIN TRANSACTION
    BEGIN_READ_ONLY,  // BEGIN TRANSACTION READ ONLY
    COMMIT,
    ROLLBACK,
    CHECKPOINT,
};

struct TransactionStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::TRANSACTION;
    TransactionStatement() : Statement(KIND) {}
    TransactionAction action = TransactionAction::COMMIT;
};

// CALL option = value (CY-22; e.g. CALL threads = 4, CALL valid_time = t, CALL timezone = '...')
struct SetConfigStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::SET_CONFIG;
    SetConfigStatement() : Statement(KIND) {}
    std::string option;
    ExprPtr value;
};

// ATTACH 'path' [AS alias] [(options)], e.g. (dbtype duckdb, skip_unsupported_table = true).
// The database type is the option `dbtype` (its value is a bare word, i.e. a VariableExpr).
struct AttachStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::ATTACH;
    AttachStatement() : Statement(KIND) {}
    std::string path;
    std::string alias;
    std::vector<Option> options;
};

// DETACH name
struct DetachStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::DETACH;
    DetachStatement() : Statement(KIND) {}
    std::string name;
};

// USE name
struct UseStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::USE;
    UseStatement() : Statement(KIND) {}
    std::string name;
};

enum class ExtensionAction : uint8_t { INSTALL, LOAD, UNINSTALL, UPDATE };

// [FORCE] INSTALL name [FROM 'url'] | LOAD [EXTENSION] name-or-'path' | UNINSTALL name |
// UPDATE name
struct ExtensionStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::EXTENSION;
    ExtensionStatement() : Statement(KIND) {}
    ExtensionAction action = ExtensionAction::INSTALL;
    std::string name;     // extension name, or the path of LOAD 'path'
    bool isPath = false;  // LOAD with a quoted path
    bool force = false;   // FORCE INSTALL
    std::string fromUrl;  // INSTALL ... FROM 'url'
};

// EXPORT DATABASE 'path' [(options)]
struct ExportDatabaseStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::EXPORT_DATABASE;
    ExportDatabaseStatement() : Statement(KIND) {}
    std::string path;
    std::vector<Option> options;
};

// IMPORT DATABASE 'path'
struct ImportDatabaseStatement : Statement {
    static constexpr StatementKind KIND = StatementKind::IMPORT_DATABASE;
    ImportDatabaseStatement() : Statement(KIND) {}
    std::string path;
};

} // namespace creekdb::parser
