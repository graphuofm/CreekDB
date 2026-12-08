#pragma once

// Bound statements: what the binder produces from the parser's AST and the planner consumes.
// Names are resolved against the catalog, expressions are typed trees of the expression module
// (expression/expr.h), and every value a query computes has a unique column name:
//
//   node variable a      a._ID (INTERNAL_ID), a.<property> for each property the query reads,
//                        a._LABEL when LABEL(a) is used; `a` itself names the NODE value
//                        (materialized only when the query returns or compares whole nodes)
//   rel variable r       r._ID, r._SRC, r._DST, r.<property>, r._LABEL; `r` names the REL value
//   projected values     _c<k> (WITH / RETURN items, UNWIND aliases, YIELD columns)
//   parameters           $<name> in batched execution (the parameter table)
//
// Unique ids for variables: the name as written, or name#k when it is reused in a later scope;
// anonymous variables get _n<k> / _r<k>. Column references in expressions are
// expr::column(0, type, <column name>); the planner resolves the index against the input schema of
// the operator that evaluates the expression.

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "catalog/catalog.h"
#include "expression/expr.h"
#include "processor/table_function.h"

namespace creekdb::storage {
class Transaction;
}

namespace creekdb::binder {

using catalog::property_id_t;
using catalog::table_id_t;

// The bound forms of the parser's enums (kept separate so that planner code does not depend on
// the AST).
enum class PathKind : uint8_t { VARIABLE_LENGTH, SHORTEST, ALL_SHORTEST, WEIGHTED_SHORTEST,
    ALL_WEIGHTED_SHORTEST };
enum class PathSemantic : uint8_t { WALK, TRAIL, ACYCLIC };
enum class SubqueryKind : uint8_t { EXISTS, COUNT, VALUE, COLLECT, IN, CALL };
enum class ExplainKind : uint8_t { PHYSICAL, LOGICAL, PROFILE };
enum class SetOperator : uint8_t { UNION, INTERSECT, EXCEPT };
enum class TransactionAction : uint8_t { BEGIN_READ_WRITE, BEGIN_READ_ONLY, COMMIT, ROLLBACK,
    CHECKPOINT };

// A property of a node or rel variable that the query reads.
struct PropertyColumn {
    std::string name;   // as spelled in the catalog
    std::string column; // <var id>.<name>
    LogicalType type;
    std::vector<property_id_t> perTable; // per table of the variable; INVALID_PROPERTY_ID if absent
    // The name has different types in different tables: `type` is a common one (see
    // unifiedPropertyType) and reads cast to it, so statistics, zone maps and key lookups of the
    // tables do not apply.
    bool mixedTypes = false;
};

struct NodeVariable {
    std::string name; // as written; "" for anonymous
    std::string id;   // unique; column prefix
    std::vector<table_id_t> tables;
    std::vector<PropertyColumn> properties;
    bool whole = false; // the NODE value itself is used: every property is read
    bool label = false; // LABEL(n) is used: column <id>._LABEL

    std::string idColumn() const { return id + "._ID"; }
    std::string labelColumn() const { return id + "._LABEL"; }
    const PropertyColumn* findProperty(const std::string& column) const;
};

enum class Direction : uint8_t {
    FORWARD,  // (left)-[r]->(right): left is the FROM node
    BACKWARD, // (left)<-[r]-(right): left is the TO node
    BOTH,     // (left)-[r]-(right)
};

struct RelVariable;
struct BoundMatch;
struct TemporalPathInfo; // binder/temporal_path.h (temporal hook)
struct SequencedInfo;    // binder/temporal_sequenced.h (temporal hook)

struct RecursiveInfo {
    PathKind kind = PathKind::VARIABLE_LENGTH;
    PathSemantic semantic = PathSemantic::WALK;
    uint64_t lower = 1;
    uint64_t upper = 1;
    std::string weightProperty;
    // Recursive comprehension (CY-07): (r, n | WHERE ...) with predicates over every rel r and
    // every intermediate node n of a path; nodeVar / relVar are their variables (over all the
    // node tables / FROM-TO pairs of the pattern).
    std::shared_ptr<NodeVariable> nodeVar;
    std::shared_ptr<RelVariable> relVar;
    ExprPtr nodePredicate; // may be null
    ExprPtr relPredicate;  // may be null
    // Recursive projection (CY-08): (r, n | ... | {r.a}, {n.b}): the properties the rels and the
    // intermediate nodes of path values carry; nullopt = all of them.
    std::optional<std::vector<std::string>> relProjection;
    std::optional<std::vector<std::string>> nodeProjection;
    // `* TEMPORAL ...` (temporal hook): planned as a TemporalExtend.
    std::shared_ptr<const TemporalPathInfo> temporal;
    // CY-90, ((a)-[r]->(b) WHERE c){m,n}: every hop of a path is a row of this match. Its rels are the
    // edges a hop can take; null when the connections alone say so.
    std::shared_ptr<const BoundMatch> hop;
    std::shared_ptr<const RelVariable> hopRel;
    std::shared_ptr<const NodeVariable> hopLeft; // for an undirected hop: which way an edge is taken
};

struct RelVariable {
    std::string name;
    std::string id;
    // Storage ids of the FROM-TO pairs the pattern can use (already restricted to the labels of
    // its end nodes).
    std::vector<table_id_t> connections;
    // The rel tables the pattern names: a property of one the end nodes rule out reads as NULL.
    std::vector<const catalog::TableEntry*> declaredTables;
    std::shared_ptr<NodeVariable> left, right;
    Direction direction = Direction::FORWARD;
    std::vector<PropertyColumn> properties;
    bool whole = false;
    bool label = false;
    std::optional<RecursiveInfo> recursive; // variable-length / shortest path

    std::string idColumn() const { return id + "._ID"; }
    std::string labelColumn() const { return id + "._LABEL"; }
    // Recursive rels: the number of edges of each path, and (when the value is used) its
    // intermediate nodes and its rels as lists of INTERNAL_IDs.
    std::string lengthColumn() const { return id + "._LENGTH"; }
    // graph hook: weighted shortest paths (WSHORTEST, ALL WSHORTEST): the total weight, COST(e).
    std::string costColumn() const { return id + "._COST"; }
    std::string nodesColumn() const { return id + "._NODES"; }
    std::string relsColumn() const { return id + "._RELS"; }
    const PropertyColumn* findProperty(const std::string& column) const;
};

// A named path p = (a)-[r]->(b)...: its node and rel variables in order.
struct PathVariable {
    std::string name;
    std::string id; // column of the PATH value (when the query uses it)
    std::vector<std::shared_ptr<NodeVariable>> nodes;
    std::vector<std::shared_ptr<RelVariable>> rels;
};

// The layout of path values (binder and planner agree on it): the properties of the intermediate
// nodes and of the rels of a variable-length rel, and of the nodes and rels of a named path.
// The type of a property read over tables that disagree: the common type of numbers and the like,
// else STRING (as in the reference).
LogicalType unifiedPropertyType(const LogicalType& a, const LogicalType& b);
std::vector<StructField> recursiveNodeFields(const catalog::Catalog& catalog, const RelVariable& rel);
std::vector<StructField> recursiveRelFields(const catalog::Catalog& catalog, const RelVariable& rel);
std::vector<StructField> pathNodeFields(const catalog::Catalog& catalog, const PathVariable& path);
std::vector<StructField> pathRelFields(const catalog::Catalog& catalog, const PathVariable& path);
// Node tables a recursive rel's paths can pass through.
std::vector<table_id_t> recursionNodeTables(const catalog::Catalog& catalog, const RelVariable& rel);

// The tables of a rel variable as the node and rel tables they name (for EXPLAIN and estimates).
struct QueryGraph {
    std::vector<std::shared_ptr<NodeVariable>> nodes; // each once, in order of appearance
    std::vector<std::shared_ptr<RelVariable>> rels;
    bool contains(const NodeVariable* n) const;
};

// HINT join tree: leaves name a node or rel variable, inner nodes join their children in order.
struct BoundJoinHint {
    std::shared_ptr<NodeVariable> node;
    std::shared_ptr<RelVariable> rel;
    std::vector<std::shared_ptr<BoundJoinHint>> children;
};

// [OPTIONAL] MATCH
struct BoundMatch {
    QueryGraph graph;
    std::shared_ptr<BoundJoinHint> hint; // may be null
    // Conjuncts of WHERE and of the property maps in the patterns.
    std::vector<ExprPtr> predicates;
    bool optional = false;
    // temporal hook (TQ-05): FOR SYSTEM TIME FROM a TO b: the MATCH reads every version in [from, to)
    // (to absent: unbounded) of its tables, in transaction time.
    std::optional<std::pair<int64_t, std::optional<int64_t>>> systemRange;
};

// UNWIND list AS alias
struct BoundUnwind {
    ExprPtr list;
    std::string column;
    LogicalType elementType;
    // UNWIND of a list of nodes: the alias is a node variable (its id column comes from the value), so
    // MATCH (a)-... and CREATE (a)-... can start from it.
    std::shared_ptr<NodeVariable> nodeVar;
    // FOREACH over a list of rels: the alias is a rel variable, for SET and DELETE (CY-92).
    std::shared_ptr<RelVariable> relVar;
};

// CALL f(...) [YIELD ...] [WHERE ...] in a query
struct BoundCall {
    processor::BoundTableFunction function;
    // Output column of the function -> query column.
    std::vector<std::pair<std::string, std::string>> columns;
    // Node variables for the function's node columns (their query column is the _ID column).
    std::vector<std::shared_ptr<NodeVariable>> nodes;
    std::vector<ExprPtr> predicates;
};

// LOAD [WITH HEADERS (...)] FROM files [(options)] [WHERE ...]
struct BoundLoadFrom {
    std::vector<std::string> files;
    std::vector<std::pair<std::string, Value>> options;
    std::vector<std::string> fileNames; // column names in the file
    std::vector<LogicalType> types;
    std::vector<std::string> columns; // query columns, one per file column
    std::vector<ExprPtr> predicates;
};

// LOAD FROM name of a CTE of the statement (RL-03).
struct BoundCteRead {
    uint32_t cte = 0;                 // index in BoundQuery::ctes
    std::vector<std::string> columns; // query columns, one per column of the CTE
    std::vector<ExprPtr> predicates;
};

struct BoundSubquery;

// CALL [(a)] { query } (CY-91): the rows of the body join the row they came from.
struct BoundSubqueryCall {
    std::shared_ptr<const BoundSubquery> subquery;
    bool writes = false;      // the body writes: it runs once per row, not per distinct value
    bool inTransactions = false;
    struct Output {
        std::string column; // the body's column
        LogicalType type;
        // A node the body returns: a node variable after the call, its ID read from the value.
        std::shared_ptr<NodeVariable> node;
    };
    std::vector<Output> outputs; // none: the body returns nothing and the rows go on as they were
};

using BoundReading = std::variant<BoundMatch, BoundUnwind, BoundCall, BoundLoadFrom, BoundCteRead, BoundSubqueryCall>;

struct ProjectionItem {
    ExprPtr expr;
    std::string column; // output column
    std::string alias;  // user-visible name
    // A node / rel variable carried by WITH (its columns pass through; not materialized).
    std::shared_ptr<NodeVariable> node;
    std::shared_ptr<RelVariable> rel;
};

struct SortKey {
    ExprPtr expr; // over the projection's output columns (and, without aggregation / DISTINCT,
                  // the columns of its input)
    bool ascending = true;
    // NULL sorts as the largest value (last ascending, first descending); false: as the smallest.
    bool nullsLargest = true;
};

// WITH / RETURN
struct BoundProjection {
    std::vector<ProjectionItem> items;
    bool distinct = false;
    bool aggregating = false; // some item contains an aggregate
    bool windowed = false;    // some item or ORDER BY key contains a window function
    std::vector<SortKey> orderBy;
    ExprPtr skip;  // constant or parameter; null when absent
    ExprPtr limit;
    std::vector<ExprPtr> where; // WITH ... WHERE, over the output columns
    bool isReturn = false;
    std::shared_ptr<const SequencedInfo> sequenced; // RETURN of a SEQUENCED query (temporal hook)
};

// CREATE: new nodes (in pattern order), then new rels between bound or new nodes.
struct BoundCreateNode {
    std::shared_ptr<NodeVariable> var;
    table_id_t table = catalog::INVALID_TABLE_ID;
    std::vector<std::pair<property_id_t, ExprPtr>> properties; // values cast to the property type
};
struct BoundCreateRel {
    std::shared_ptr<RelVariable> var;
    table_id_t connection = catalog::INVALID_TABLE_ID; // the first candidate pair
    // Every FROM-TO pair of the rel table between the end nodes' tables; each row uses the one
    // matching its nodes' tables.
    std::vector<table_id_t> connections;
    std::shared_ptr<NodeVariable> src, dst; // FROM and TO ends
    std::vector<std::pair<property_id_t, ExprPtr>> properties;
};
struct BoundCreate {
    std::vector<BoundCreateNode> nodes;
    std::vector<BoundCreateRel> rels;
};

// SET x.p = e for a node or rel variable x.
struct BoundSetProperty {
    std::shared_ptr<NodeVariable> node;
    std::shared_ptr<RelVariable> rel;
    std::string column; // the property column, replaced by the new values in the rows
    std::vector<property_id_t> perTable; // per table of the variable
    ExprPtr value;                       // cast to the property type
};
struct BoundSet {
    std::vector<BoundSetProperty> items;
    // FOR PORTION OF VALID TIME FROM a TO b (temporal hook, TU-02): (a, b) in the valid-time
    // column type; b NULL = unbounded.
    std::optional<std::pair<Value, Value>> portion;
};

// [DETACH] DELETE
struct BoundDelete {
    std::vector<std::shared_ptr<NodeVariable>> nodes;
    std::vector<std::shared_ptr<RelVariable>> rels;
    bool detach = false;
    std::optional<std::pair<Value, Value>> portion; // FOR PORTION OF (temporal hook, TU-03)
};

// MERGE (n:T {k: v, ...}) [ON CREATE SET ...] [ON MATCH SET ...]: every input row binds n to the
// nodes whose key properties equal the values, or to a node created with them (once per distinct
// key).
struct BoundMergePattern {
    // The pattern as a match over the input rows (the whole pattern matches, CY-31); rows without
    // a match create every new node and rel of it, once per distinct (bound ends, values).
    BoundMatch match;
    std::vector<BoundCreateNode> nodes; // the pattern's new nodes
    std::vector<BoundCreateRel> rels;   // the pattern's rels
};
struct BoundMerge {
    // MERGE (a)-[r:R {k: v}]->(b) between bound nodes: rel instead of node.
    std::optional<BoundCreateRel> rel;
    BoundCreateNode node; // the key properties
    // Simple forms: properties not given whose DEFAULT is not a constant (current_timestamp()), set on
    // the rows the MERGE creates and no part of the match (review W12).
    std::vector<std::pair<property_id_t, ExprPtr>> createDefaults;
    // Any other pattern (new ends, several rels, several patterns, named paths): instead of both.
    std::optional<BoundMergePattern> pattern;
    BoundSet onCreate;
    BoundSet onMatch;
    std::string createdColumn; // BOOL: the row's node was created
};

struct BoundForeach;
using BoundUpdate = std::variant<BoundCreate, BoundSet, BoundDelete, BoundMerge, std::shared_ptr<const BoundForeach>>;

// FOREACH (x IN list | updates) (CY-92): UNWIND plus the updates, on a copy of the rows.
struct BoundForeach {
    BoundUnwind unwind;
    std::vector<BoundUpdate> updates;
};

struct QueryPart {
    std::vector<BoundReading> reading;
    std::vector<BoundUpdate> updates; // after the reading clauses
    BoundProjection projection;       // empty items: the query returns nothing
};

struct BoundSingleQuery {
    std::vector<QueryPart> parts; // the last part's projection is the RETURN
};

// A query that is part of another: the body of VALUE and COLLECT, the query of a CTE. Its single
// queries return the same columns in order; each has its own column names (the items of its last
// projection), like the operands of UNION.
struct BoundBody {
    std::vector<BoundSingleQuery> singles;
    std::vector<bool> unionAll;
    std::vector<SetOperator> setOps; // beside unionAll: how singles[i] and singles[i + 1] combine
    std::vector<std::string> names; // user-visible
    std::vector<LogicalType> types;
    // Some expression in it reads a parameter (also through a subquery or a CTE it reads): in a
    // batch it runs once per parameter set; otherwise once.
    bool readsParameters = false;
};

// EXISTS { ... }, COUNT { ... }, VALUE { ... }, COLLECT { ... } and x IN COLLECT { ... }: replaced in
// expressions by expr::subquery(id, type). Every subquery of a statement is in BoundQuery::subqueries,
// also those inside other subqueries and CTEs.
struct BoundSubquery {
    uint32_t id = 0;
    SubqueryKind kind = SubqueryKind::EXISTS;
    BoundMatch match; // EXISTS, COUNT
    // VALUE, COLLECT, IN (RL-01, RL-02): the whole query, one column. Its expressions read outer
    // variables by the outer query's column names.
    BoundBody body;
    ExprPtr lhs; // IN: the value looked for, over the outer rows
    // The body names a variable of the query around it; false: one result for all outer rows.
    bool correlatedBody = false;
    // COUNT { MATCH ... RETURN DISTINCT items } (CY-20): counts the distinct item tuples.
    std::vector<ExprPtr> distinctItems;
    // Outer variables the pattern shares (correlation keys).
    std::vector<std::shared_ptr<NodeVariable>> correlated;
    std::string column; // column holding the result (BOOL / INT64)
};

enum class StatementType : uint8_t {
    QUERY,
    CREATE_TABLE_AS,
    EXPLAIN,
    DDL,
    COPY_FROM,
    COPY_TO,
    SET_CONFIG,
    TRANSACTION,
    STANDALONE, // statements that only return a message (e.g. CHECKPOINT)
    EXPORT_DATABASE,
    IMPORT_DATABASE,
};

struct BoundStatement {
    explicit BoundStatement(StatementType type) : type(type) {}
    virtual ~BoundStatement() = default;
    StatementType type;
    bool readOnly = true;
    // Parameters the statement uses ($name without '$'), with the types they were bound with.
    std::map<std::string, LogicalType> parameters;
    // AS OF SYSTEM TIME t (guide/10 TQ-02): the statement reads the committed state at t, in
    // microseconds (temporal hook; the connection opens that state and binds again).
    std::optional<int64_t> asOfSystemTime;
};

// WITH name AS { query } (RL-03).
struct BoundCte {
    std::string name;
    BoundBody body;
};

struct BoundQuery : BoundStatement {
    BoundQuery() : BoundStatement(StatementType::QUERY) {}
    std::vector<BoundSingleQuery> singles;
    std::vector<bool> unionAll;
    std::vector<SetOperator> setOps; // beside unionAll: how singles[i] and singles[i + 1] combine
    std::vector<BoundSubquery> subqueries;
    std::vector<BoundCte> ctes; // a later one may read an earlier one
    // CALL { } IN TRANSACTIONS at singles[0].parts[callPart].reading[callReading] (CY-91): the connection
    // runs the statement in steps; 0 rows per batch: there is none.
    int64_t callBatchRows = 0;
    size_t callPart = 0, callReading = 0;
    // Path variables whose PATH value the query uses.
    std::vector<std::shared_ptr<PathVariable>> paths;
    std::vector<std::string> outputNames;
    std::vector<LogicalType> outputTypes;
};

struct BoundExplain : BoundStatement {
    BoundExplain() : BoundStatement(StatementType::EXPLAIN) {}
    ExplainKind kind = ExplainKind::PHYSICAL;
    std::shared_ptr<BoundStatement> statement;
};

// DDL runs on the host in a write transaction; `apply` makes the change and returns the message
// the statement reports.
struct BoundDdl : BoundStatement {
    BoundDdl() : BoundStatement(StatementType::DDL) { readOnly = false; }
    std::string description;
    std::function<std::string(storage::Transaction&)> apply;
    // ALTER TABLE t ADD p ... DEFAULT <non-constant>: after `apply`, every existing node gets the
    // default evaluated for it (e.g. NEXTVAL).
    ExprPtr fillDefault;
    table_id_t fillTable = catalog::INVALID_TABLE_ID;
    std::string fillProperty;
};

// CREATE NODE / REL TABLE ... AS query: the table's columns are the query's (a node table's
// primary key is the first column; a rel query returns FROM key, TO key, then the properties).
struct BoundCreateTableAs : BoundStatement {
    BoundCreateTableAs() : BoundStatement(StatementType::CREATE_TABLE_AS) { readOnly = false; }
    bool node = true;
    catalog::NodeTableDefinition nodeDef;
    catalog::RelTableDefinition relDef;
    std::shared_ptr<BoundQuery> query;
    bool exists = false; // IF NOT EXISTS and the table exists: nothing to do
};

struct BoundCopyFrom : BoundStatement {
    BoundCopyFrom() : BoundStatement(StatementType::COPY_FROM) { readOnly = false; }
    table_id_t table = catalog::INVALID_TABLE_ID;
    std::vector<std::string> files;
    std::vector<std::string> columns;
    std::vector<std::pair<std::string, Value>> options;
    std::shared_ptr<BoundQuery> query; // COPY ... FROM (query)
    // COPY ... FROM a client table, a table of an attached database, a table function.
    std::optional<processor::BoundTableFunction> source;
    // CHANGELOG = true (TU-08): rows are (op, time, columns...) and become history.
    bool changelog = false;
    bool byColumn = false; // BY COLUMN: NPY files, one per column of the table
};

// COPY (query) TO 'path' [(options)] (CY-40, OP-29): runs the query and writes its rows with
// storage::FileWriter (CSV or Parquet by extension or FILE_FORMAT).
struct BoundCopyTo : BoundStatement {
    BoundCopyTo() : BoundStatement(StatementType::COPY_TO) { readOnly = true; }
    std::shared_ptr<BoundQuery> query;
    std::string path;
    std::vector<std::pair<std::string, Value>> options;
};

// EXPORT DATABASE 'dir' (FORMAT = 'parquet' | 'csv' | 'json', SCHEMA_ONLY = bool, ...) (CY-74).
struct BoundExportDatabase : BoundStatement {
    BoundExportDatabase() : BoundStatement(StatementType::EXPORT_DATABASE) {}
    std::string path;
    std::string extension = "parquet";
    bool schemaOnly = false;
    bool plainTemporal = false; // TEMPORAL='plain' (TD-13)
    // Options COPY TO and COPY FROM share (HEADER, DELIM, QUOTE, ESCAPE), and COMPRESSION.
    std::vector<std::pair<std::string, Value>> options;
    std::vector<std::pair<std::string, Value>> writeOptions;
};

struct BoundImportDatabase : BoundStatement {
    BoundImportDatabase() : BoundStatement(StatementType::IMPORT_DATABASE) { readOnly = false; }
    std::string path;
};

struct BoundSetConfig : BoundStatement {
    BoundSetConfig() : BoundStatement(StatementType::SET_CONFIG) {}
    std::string option;
    Value value;
};

struct BoundTransaction : BoundStatement {
    BoundTransaction() : BoundStatement(StatementType::TRANSACTION) {}
    TransactionAction action = TransactionAction::COMMIT;
};

} // namespace creekdb::binder
