#pragma once

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "binder/bound_statement.h"
#include "parser/ast/ast.h"

namespace creekdb::binder {

// CY-95: NULLS FIRST / LAST as "NULL is the largest value" given the direction.
inline bool nullsSortLargest(parser::NullsOrder nulls, bool descending) {
    return nulls == parser::NullsOrder::DEFAULT || (nulls == parser::NullsOrder::FIRST) == descending;
}

// RANK, LAG, ...: functions that only exist with an OVER clause.
bool isWindowOnlyFunction(const std::string& upperName);

struct BindOptions {
    // temporal hook (TQ-01): CALL valid_time = t; empty: no default.
    std::string sessionValidTime;
    // Types of parameters known when binding (from the values of an execution); others are ANY.
    std::map<std::string, LogicalType> parameterTypes;
    // Values of parameters, when known: needed where a value must be constant at bind time
    // (table function arguments).
    std::map<std::string, Value> parameterValues;
    // PREPARE: no values yet; the statement is bound again at each execution, with them.
    bool preparing = false;
    // aiwork hook: the parameter sets of a batched execution. A table function whose arguments read
    // parameters is bound once for all sets when it can batch (TableFunction::bindBatch).
    const std::vector<std::unordered_map<std::string, Value>>* batchParameters = nullptr;
    // Settings for CURRENT_SETTING and table functions.
    processor::TableFunctionContext tableFunctions;
    uint64_t maxVarLengthDepth = 30;
    PathSemantic defaultSemantic = PathSemantic::WALK;
    // CFG-06: `~` in file paths, and the directories (comma-separated) searched for relative ones.
    std::string homeDirectory;
    std::string fileSearchPath;
    // IMPORT DATABASE: relative file names in its scripts are in this directory.
    std::string importDirectory;
    // Tables the client registered for LOAD FROM df / COPY t FROM df (CY-23, CY-36), by lower-case
    // name.
    const std::map<std::string, std::shared_ptr<const Chunk>>* clientTables = nullptr;
};

// CN-01..CN-03: the CREATE CONSTRAINT statement that makes `c` again (SHOW_CONSTRAINTS, EXPORT DATABASE).
std::string constraintStatement(const catalog::Catalog& catalog, const catalog::ConstraintDefinition& c);
// The CREATE INDEX statement that recreates a sorted index (IX-10), from the catalog's current names.
std::string indexStatement(const catalog::Catalog& catalog, const catalog::IndexDefinition& ix);

// PL-03..PL-08: resolves names and types of one parsed statement against a catalog snapshot.
// Throws BinderException (or CatalogException) with a message for the client.
class Binder {
public:
    Binder(const catalog::Catalog& catalog, BindOptions options);

    std::shared_ptr<BoundStatement> bind(const parser::Statement& statement);
    // OPS-05: binding read the value of a parameter (a constant such as a table function argument), so
    // the bound statement holds for these values only, not for any of the same types.
    bool usedParameterValues() const { return usedParameterValues_; }

    // DDL / CAST type names; resolves aliases and CREATE TYPE names.
    LogicalType bindType(const parser::TypeName& type) const;

    // CN-03: the condition of a CHECK constraint on `table`, over one row. The table's properties are names
    // of their own, and `variable` (may be "") is the row as a node / rel variable. Columns in the result are
    // ROW_PREFIX + "." + property; *read gets the properties it reads. `statement` holds the condition's text.
    ExprPtr bindRowCondition(const catalog::TableEntry& table, const std::string& variable,
        const parser::Expr& condition, const parser::Statement& statement, std::vector<property_id_t>* read);
    static constexpr const char* ROW_PREFIX = "_row";

private:
    // ---- scopes: what names mean at a point of the query
    struct Entry {
        enum class Kind : uint8_t { NODE, REL, VALUE, PATH, GROUP } kind = Kind::VALUE;
        // GROUP (CY-90): a variable of a quantified pattern: the left nodes, the right nodes or the rels of
        // its hops, as a list out of `path`.
        enum class Group : uint8_t { LEFT_NODES, RIGHT_NODES, RELS } group = Group::RELS;
        std::shared_ptr<NodeVariable> node;
        std::shared_ptr<RelVariable> rel;
        std::shared_ptr<PathVariable> path;
        ExprPtr value; // VALUE: a column reference
        // A path value after WITH: COST of its weighted shortest path pattern, not in the value.
        ExprPtr pathCost;
        int depth = 0; // nesting of VALUE / COLLECT bodies where it was introduced
    };
    struct Scope {
        std::vector<std::pair<std::string, Entry>> entries; // in order of introduction
        // Inside the body of VALUE / COLLECT: its nesting. Entries of a smaller depth are outer
        // variables; a lookup that finds one marks the bodies it is outer to in *outerReads.
        int depth = 0;
        std::vector<char>* outerReads = nullptr;
        const Entry* find(const std::string& name) const;
        void put(const std::string& name, Entry entry);
        // As put, but the entry keeps its depth.
        void keep(const std::string& name, Entry entry);
        // An empty scope at the same nesting.
        Scope emptyLike() const {
            Scope s;
            s.depth = depth;
            s.outerReads = outerReads;
            return s;
        }
    };

    std::shared_ptr<BoundStatement> bindStatement(const parser::Statement& statement);

    // ---- temporal hooks (binder/temporal_binder.cpp, owner: temporal)
    // AT VALID TIME / DURING / THROUGHOUT / FOR ALL VERSIONS of a MATCH and of its single query:
    // adds the valid-time conditions of every node and rel variable of the MATCH (guide/10 TQ).
    // A valid-time condition on every rel and intermediate node of a variable-length pattern.
    void addRecursiveValidity(RelVariable& rel, const std::function<ExprPtr(const ExprPtr&, const ExprPtr&)>& valid);
    void bindTemporalQualifiers(const std::vector<parser::TemporalQualifier>& qualifiers,
        BoundMatch& match, Scope& scope);
    // AT VALID TIME with a time per row (TQ-10): one range condition on the time column; false when
    // the time or the columns do not allow it (the caller then adds one condition per variable).
    bool bindSnapshotSequence(const ExprPtr& time, BoundMatch& match);
    // VALID_PERIOD / VALID_FROM / VALID_TO / EVENT_TIME of a variable (TT-07); nullptr when f is
    // not one of them.
    ExprPtr bindTemporalPseudoFunction(const parser::FunctionCallExpr& f, const Scope& scope);
    // TEMPORAL_REACHABLE(a, b, t0, t1 [, rel tables]) (TP-08): an EXISTS over a TEMPORAL EARLIEST
    // pattern, i.e. a semi-join answered as one batch.
    ExprPtr bindTemporalReachable(const parser::FunctionCallExpr& f, const Scope& scope);
    // HISTORY, VALUE_AT, PROPERTY_HISTORY, PROPERTY_SERIES (TQ-09, TA-07).
    ExprPtr bindEntityHistory(const std::string& name, const parser::FunctionCallExpr& f, const Scope& scope);
    // `* TEMPORAL ...` of a variable-length rel pattern (CY-T3, TP).
    std::shared_ptr<const TemporalPathInfo> bindTemporalPath(const parser::TemporalPathSpec& spec,
        const RelVariable& rel, const Scope& scope);
    // FOR PORTION OF VALID TIME FROM a TO b of SET / DELETE on variables of these tables (TU-02,
    // TU-03): (a, b) cast to their valid-time column type.
    std::pair<Value, Value> bindPortion(const parser::PortionSpec& portion,
        const std::vector<const catalog::TableEntry*>& tables, const Scope& scope);
    // SEQUENCED (TQ-07, TQ-08), around the RETURN of the single query `bound` (binder/
    // temporal_sequenced.h): bindSequencedRows, before the RETURN is bound, adds the intersection
    // condition and `_valid` to `part` and `scope`; bindProjection makes `_valid` an item and
    // finishSequenced completes the projection.
    std::shared_ptr<SequencedInfo> bindSequencedRows(const parser::SequencedSpec& spec,
        const BoundSingleQuery& bound, QueryPart& part, Scope& scope);
    void finishSequenced(const std::shared_ptr<SequencedInfo>& info, BoundProjection& projection);
    // temporal_ddl.cpp (owner: tstorage): ALTER TABLE on the temporal definition of a table, HISTORY
    // RETENTION values, CREATE ... VALID FROM (TU-01).
    catalog::IntervalSpec bindRetention(const parser::Expr& e);
    std::shared_ptr<BoundStatement> bindTemporalAlter(const parser::AlterTableStatement& s,
        const catalog::TableEntry& table);
    void bindCreateValidTime(const parser::CreateClause& create, BoundCreate& bound, Scope& scope);
    // COPY options VALID_FROM / VALID_TO / EVENT_TIME = 'file column', CHANGELOG = true (TU-08).
    void bindTemporalCopyOptions(BoundCopyFrom& copy);
    // AS OF SYSTEM TIME of a MATCH or a single query: records asOfSystemTime_ (TQ-02).
    void bindSystemTime(const std::vector<parser::TemporalQualifier>& qualifiers, Scope& scope);
    // Qualifiers written before the first clause of the single query being bound.
    const std::vector<parser::TemporalQualifier>* queryQualifiers_ = nullptr;
    bool sequencedQuery_ = false; // the single query being bound is SEQUENCED
    bool usedParameterValues_ = false;
    std::optional<int64_t> asOfSystemTime_;
    std::shared_ptr<BoundQuery> bindQuery(const parser::QueryStatement& query);
    // outer: the scope a body of VALUE / COLLECT sees around it.
    BoundSingleQuery bindSingleQuery(const parser::SingleQuery& single, const Scope* outer = nullptr);
    // How the parts of a query combine. UNION and UNION ALL do not mix unless other set operators are there.
    static std::vector<SetOperator> checkSetOperators(const parser::QueryStatement& query);
    // ---- bind_subquery.cpp: VALUE, COLLECT, IN COLLECT, CTEs (RL-01..RL-03)
    BoundBody bindBody(const parser::QueryStatement& query, const Scope* outer, bool allowWrites = false);
    std::vector<std::shared_ptr<NodeVariable>> sharedNodes(const BoundBody& body, const Scope& scope) const;
    // CALL { ... } (CY-91).
    BoundSubqueryCall bindSubqueryCall(const parser::SubqueryCallClause& call, Scope& scope);
    // Where a top-level CALL { } IN TRANSACTIONS is, and that what is around it allows it.
    void bindCallInTransactions(const parser::QueryStatement& query, BoundQuery& bound);
    // Output names and types of single queries that go together; UNION operands cast to common types.
    void unifyOutputs(std::vector<BoundSingleQuery>& singles, std::vector<std::string>& names,
        std::vector<LogicalType>& types);
    // inLeft: the x of x IN COLLECT { ... }.
    ExprPtr bindBodySubquery(const parser::SubqueryExpr& s, const Scope& scope, const parser::Expr* inLeft);
    void bindCtes(const parser::QueryStatement& query);
    // LOAD FROM name, when name is a CTE visible here.
    std::optional<BoundCteRead> bindCteRead(const parser::LoadFromClause& load, Scope& scope);
    BoundMatch bindMatch(const parser::MatchClause& match, Scope& scope);
    std::shared_ptr<PathVariable> bindPattern(const parser::PatternElement& pattern, Scope& scope,
        QueryGraph& graph, std::vector<ExprPtr>& predicates);
    BoundMergePattern bindMergePattern(const parser::MergeClause& merge, Scope& scope);
    std::shared_ptr<NodeVariable> bindNodePattern(const parser::NodePattern& node, Scope& scope,
        QueryGraph& graph, std::vector<ExprPtr>& predicates);
    std::shared_ptr<RelVariable> bindRelPattern(const parser::RelPattern& rel,
        std::shared_ptr<NodeVariable> left, std::shared_ptr<NodeVariable> right, Scope& scope,
        QueryGraph& graph, std::vector<ExprPtr>& predicates);
    std::shared_ptr<RelVariable> bindQuantifiedPattern(const parser::RelPattern& rel, std::shared_ptr<NodeVariable> left,
        std::shared_ptr<NodeVariable> right, Scope& scope, QueryGraph& graph);
    // CY-93: the tables a label expression allows (nodes or rels), and the ones it names.
    std::vector<table_id_t> labelExprTables(const parser::LabelExpr& e, bool rels, std::vector<table_id_t>& named) const;
    BoundUnwind bindUnwind(const parser::Expr& list, const std::string& alias, Scope& scope, bool relsAreVariables = false);
    std::shared_ptr<const BoundForeach> bindForeach(const parser::ForeachClause& foreach, const Scope& scope);
    BoundUpdate bindUpdate(const parser::Clause& clause, Scope& scope);
    BoundCall bindCall(const parser::CallClause& call, Scope& scope);
    processor::BoundTableFunction bindTableFunction(const parser::FunctionCallExpr& f, Scope& scope);
    BoundReading bindLoadFrom(const parser::LoadFromClause& load, Scope& scope);
    // A source of LOAD FROM / COPY FROM other than files: a client table, a table of an attached
    // database, a table function, a query (the source of its rows, as a table function).
    processor::BoundTableFunction bindDataSource(const parser::DataSource& source, Scope& scope);
    // A file pattern of COPY / LOAD with `~` and file_search_path applied (CFG-06).
    std::string resolvePath(const std::string& path) const;
    // The same for a file to read: one pattern per directory of file_search_path with matches.
    std::vector<std::string> resolvePatterns(const std::string& path) const;
    BoundProjection bindProjection(const parser::ProjectionBody& body, const parser::Expr* where,
        Scope& scope, bool isReturn, const SequencedInfo* sequenced = nullptr);
    BoundCreate bindCreate(const parser::CreateClause& create, Scope& scope);
    BoundSet bindSet(const parser::SetClause& set, Scope& scope);
    std::vector<BoundSetProperty> bindSetItems(const std::vector<parser::SetItem>& items, Scope& scope);
    BoundDelete bindDelete(const parser::DeleteClause& del, Scope& scope);
    BoundMerge bindMerge(const parser::MergeClause& merge, Scope& scope);
    BoundSet bindRemove(const parser::RemoveClause& remove, Scope& scope);
    // value null: set to NULL.
    BoundSetProperty bindSetProperty(const Entry& entry, const std::string& variable,
        const std::string& property, ExprPtr value);
    const Entry& graphVariable(const std::string& name, const Scope& scope) const;
    std::vector<std::pair<property_id_t, ExprPtr>> bindPropertyValues(const catalog::TableEntry& table,
        const std::vector<parser::MapEntry>& entries, const Scope& scope);
    // A property's DEFAULT expression bound (for defaults that are not constants, e.g. NEXTVAL).
    ExprPtr bindDefault(const catalog::PropertyDefinition& p);
    void addDefaults(const catalog::TableEntry& table, std::vector<std::pair<property_id_t, ExprPtr>>& values);
    std::vector<std::pair<property_id_t, ExprPtr>> createDefaults(const catalog::TableEntry& table,
        const std::vector<std::pair<property_id_t, ExprPtr>>& given);

    // ---- expressions
    ExprPtr bindExpr(const parser::Expr& e, const Scope& scope);
    ExprPtr bindFunction(const parser::FunctionCallExpr& f, const Scope& scope);
    // f(...) OVER (...) (RL-04..RL-07, bind_window.cpp). Allowed in RETURN and WITH items and their
    // ORDER BY: windowProblem_ is null only while binding those; otherwise it says what is wrong.
    ExprPtr bindWindowFunction(const parser::FunctionCallExpr& f, const Scope& scope);
    // WINDOW w AS (...): the names are new, what they read exists, and references to others are legal.
    void checkNamedWindows(const Scope& scope);
    ExprPtr bindProperty(const parser::PropertyExpr& p, const Scope& scope);
    ExprPtr bindLiteral(const parser::LiteralExpr& l);
    ExprPtr bindSubquery(const parser::SubqueryExpr& s, const Scope& scope);
    ExprPtr bindLambdaCall(const parser::FunctionCallExpr& f, const Scope& scope);
    ExprPtr bindMacro(const catalog::MacroDefinition& macro, const parser::FunctionCallExpr& f,
        const Scope& scope);
    ExprPtr variableValue(const Entry& entry);
    ExprPtr nodeProperty(NodeVariable& node, const std::string& name);
    ExprPtr relProperty(RelVariable& rel, const std::string& name);
    // Hidden TX_FROM / TX_TO of a node or rel variable (TT-07): NULL for rows of tables that are not
    // system-versioned.
    ExprPtr nodeTxColumn(NodeVariable& node, bool from);
    ExprPtr relTxColumn(RelVariable& rel, bool from);
    // Evaluates a constant expression (literals, parameters with known values) on the host.
    Value constantValue(const parser::Expr& e, const Scope& scope, const char* what);
    // While preparing: `e` reads a parameter whose value only the execution knows. The statement is
    // bound again then, so a clause that needs a constant can wait.
    bool waitsForParameter(const parser::Expr& e, const Scope& scope);
    void splitConjuncts(const ExprPtr& e, std::vector<ExprPtr>& out) const;

    // ---- DDL and other statements
    std::shared_ptr<BoundStatement> bindCreateNodeTable(const parser::CreateNodeTableStatement& s);
    std::shared_ptr<BoundStatement> bindCreateRelTable(const parser::CreateRelTableStatement& s);
    std::shared_ptr<BoundStatement> bindDrop(const parser::DropStatement& s);
    // bind_index.cpp (IX-10..IX-12, CN-01..CN-03).
    std::shared_ptr<BoundStatement> bindCreateIndex(const parser::CreateIndexStatement& s);
    std::shared_ptr<BoundStatement> bindDropIndexOrConstraint(const parser::DropStatement& s);
    // The constraints CREATE NODE / REL TABLE declares on its columns and as elements, for a table about to
    // be created with these properties; `add` creates them once it exists.
    std::function<void(storage::Transaction&, table_id_t)> bindTableConstraints(const std::string& table, bool rel,
        const std::vector<catalog::PropertyDefinition>& properties, const std::vector<parser::ColumnDefinition>& columns,
        const std::vector<parser::TableConstraint>& constraints, const std::vector<std::string>& primaryKey);
    std::shared_ptr<BoundStatement> bindAlter(const parser::AlterTableStatement& s);
    std::shared_ptr<BoundStatement> bindCreateSequence(const parser::CreateSequenceStatement& s);
    std::shared_ptr<BoundStatement> bindCreateMacro(const parser::CreateMacroStatement& s);
    catalog::PropertyDefinition bindColumn(const parser::ColumnDefinition& column);

    std::string uniqueId(const std::string& name, const char* anonymousPrefix);
    std::string newColumn();

    const catalog::Catalog& catalog_;
    BindOptions options_;
    const parser::Statement* statement_ = nullptr; // for source text of expressions
    size_t macroDepth_ = 0; // macros being expanded (bindMacro)
    std::map<std::string, LogicalType> parameters_;
    std::set<std::string> usedIds_;
    int nextColumn_ = 0;
    int nextAnonymous_ = 0;
    uint32_t nextLambdaVar_ = 0;
    std::vector<BoundSubquery> subqueries_;
    std::vector<BoundCte> ctes_;  // of the query being bound, those declared so far
    std::string bindingCte_;      // the CTE whose query is being bound
    int parameterReads_ = 0;      // parameter reads bound so far (BoundBody::readsParameters)
    std::vector<char> outerReads_; // Scope::outerReads
    std::vector<std::shared_ptr<PathVariable>> paths_;
    // Lambda variables in scope (name -> variable id, type) while binding a lambda body.
    std::map<std::string, std::pair<uint32_t, LogicalType>> lambdaVars_;
    const char* windowProblem_ = "Window functions are only allowed in RETURN and WITH items and in their ORDER BY.";
    const std::vector<parser::NamedWindow>* namedWindows_ = nullptr; // of the projection being bound (CY-98)
};

// CFG-06: a file pattern of COPY / LOAD with `~` (home_directory, else $HOME) and file_search_path
// (comma-separated directories searched when the relative pattern matches nothing here) applied.
std::string resolveFilePath(const std::string& path, const std::string& homeDirectory,
    const std::string& fileSearchPath);

// The expression of `RETURN <text>`, parsed (DEFAULT expressions and macro bodies are stored as
// text). The statement owns the expression.
std::pair<std::unique_ptr<parser::Statement>, const parser::Expr*> parseExpressionText(
    const std::string& text, const std::string& what);

// Splits `a AND b AND c` into its conjuncts.
std::vector<ExprPtr> conjuncts(const ExprPtr& e);
// The expression that holds the result of a statement that returns a message.
inline constexpr const char* MESSAGE_COLUMN = "result";

} // namespace creekdb::binder
