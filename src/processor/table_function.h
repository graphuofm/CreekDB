#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

class GraphReader;

// TF-05: a projected graph, PROJECT_GRAPH('G', [node tables], [rel tables]). Graph algorithms
// (CALL page_rank('G', ...)) run over the adjacency of these tables.
struct ProjectedGraph {
    std::string name;
    std::vector<catalog::table_id_t> nodeTables;
    std::vector<catalog::table_id_t> relTables; // rel tables (every FROM-TO pair of each)
    // graph hook: PROJECT_GRAPH('G', {'Person': 'n.age > 30'}, {'knows': 'r.since < 2020'}):
    // Cypher predicates over the variable n (nodes) / r (rels), by table; absent = all rows.
    std::map<catalog::table_id_t, std::string> predicates;
    // graph hook (XT-17): direction := 'FORWARD' (default) | 'BACKWARD' | 'BOTH'.
    std::string direction = "FORWARD";
    // PROJECT_GRAPH_CYPHER('G', query): the query's returned nodes and rels are the graph, as of
    // each algorithm call (nodeTables and relTables: the tables its variables can have).
    std::string cypher;
};

// The projected graphs of one connection (names are case-insensitive).
class ProjectedGraphs {
public:
    void add(ProjectedGraph graph); // throws BinderException if the name exists
    void drop(const std::string& name); // throws BinderException if absent
    const ProjectedGraph* find(const std::string& name) const;
    std::vector<ProjectedGraph> all() const;

private:
    mutable std::mutex mutex_;
    std::map<std::string, ProjectedGraph> graphs_; // by lower-case name
};

// TF-03: rows COPY / LOAD skipped under IGNORE_ERRORS, kept per connection.
struct CopyWarningRow {
    uint64_t queryId = 0;
    std::string message;
    std::string file;
    uint64_t line = 0;
    std::string record;
};
struct ConnectionWarnings {
    std::mutex mutex;
    std::vector<CopyWarningRow> rows;
};

// State a module keeps per database (e.g. the graph module's GPU FTS / vector indexes), created
// on first use. Thread-safe.
class DatabaseState {
public:
    template <typename T>
    std::shared_ptr<T> get(const std::string& key) {
        std::lock_guard lock(mutex_);
        auto& slot = slots_[key];
        if (!slot) {
            slot = std::make_shared<T>();
        }
        return std::static_pointer_cast<T>(slot);
    }

private:
    std::mutex mutex_;
    std::map<std::string, std::shared_ptr<void>> slots_;
};

// What a table function sees when it is bound (host side).
struct TableFunctionContext {
    const catalog::Catalog* catalog = nullptr;
    // CURRENT_SETTING(name); throws BinderException for unknown settings.
    std::function<std::string(const std::string&)> setting;
    // The connection's projected graphs.
    ProjectedGraphs* graphs = nullptr;
    // The connection's COPY warnings (SHOW_WARNINGS / CLEAR_WARNINGS).
    ConnectionWarnings* warnings = nullptr;
    // Names of the arguments as written, one per argument: "mode" for `mode := 'FWD'`, "" for a
    // positional one (temporal hook: T_* functions take named arguments, guide/01 §11).
    std::vector<std::string> argNames;
    // Some arguments are parameters whose values are not known yet (PREPARE); they are passed as
    // NULL and the function only needs to return its schema (temporal hook: CALL T_*(seeds := $s)).
    bool deferred = false;
    // The database's module state (graph hook: FTS / vector index caches); nullptr outside a
    // database.
    DatabaseState* database = nullptr;
    // The connection is restricted (main/restricted.h). A restrictedSafe function whose arguments can
    // name a file (T_* seeds := 'file.csv') must refuse that form here: an argument can be a parameter,
    // which the check of the statement's text does not see.
    bool restricted = false;
};

// A table function after binding: its output columns and how to produce them. produce() runs at
// execution time (once per execution); it may read tables through ctx.reader and returns the whole
// output as one chunk with the bound schema.
struct BoundTableFunction {
    std::string name;
    Schema schema;
    std::function<Chunk(ExecContext&)> produce;
    // Rows the planner expects (for estimates); negative when unknown.
    double estimatedRows = -1;
    // PL-60: the rows when they are known on the host (catalog functions): no GPU work until a
    // HostToDevice operator moves them.
    std::shared_ptr<const std::vector<std::vector<Value>>> hostRows;
    // Output columns holding INTERNAL_IDs of nodes of these tables: the query sees them as node
    // variables (n.prop reads properties, RETURN n gives the NODE value). E.g. the `node` column
    // of graph algorithms.
    std::map<std::string, std::vector<catalog::table_id_t>> nodeColumns;
    // YIELD may list only some of the output columns (CY-21 requires all of them otherwise).
    bool partialYield = false;
    // aiwork hook: bound for a batch of parameter sets (TableFunction::bindBatch): produce() returns the
    // rows of every set, with the set's index as an extra first column BATCH_COLUMN (INT64) that `schema`
    // does not list. The planner joins it to the parameter table on that column.
    bool perQuery = false;
};

// How a table function binds: the arguments as constants (one call) or, for a batch, one argument list per
// parameter set (TableFunction::bindBatch).
using TableFunctionBind =
    std::function<BoundTableFunction(const std::vector<Value>& args, const TableFunctionContext& ctx)>;
using TableFunctionBatchBind = std::function<std::optional<BoundTableFunction>(
    const std::vector<std::vector<Value>>& argSets, const TableFunctionContext& ctx)>;

// `CALL f(args)` and `CALL f(args) YIELD ...` (guide/07 TF rows, CY-21). Arguments are constants
// (literals or parameters, evaluated by the binder). Other modules register their functions (graph
// algorithms such as PAGERANK, temporal T_* functions, PROJECT_GRAPH) with registerTableFunction.
struct TableFunction {
    std::string name; // upper case
    size_t minArgs = 0;
    size_t maxArgs = 0;
    TableFunctionBind bind;
    // ARCH-R4, the batch contract: a batch (executeBatch, the batch scheduler) whose parameter sets give this
    // call different arguments binds once with argSets[i] = the arguments of set i (each evaluated as a single
    // run of set i would). The result's produce() returns the rows of every set with the set's index as an
    // extra first column BATCH_COLUMN (the binder sets perQuery; the planner joins it to the parameter table).
    // The rows of set i must equal what bind(argSets[i]) produces, in the same order. Ways to provide it:
    // a function's own one-piece-of-GPU-work form (QUERY_VECTOR_INDEX: one batched search), concatenating
    // query lists (batchByConcatenation: T_* seed lists), or binding each set (batchEachSet). nullopt or an
    // exception: this batch runs set by set (values can decide that, so it is not remembered). No bindBatch
    // at all: the binder fails the batch with NotImplementedException before planning, which the
    // connection remembers (PlanCache::markUnbatchable) and later batches of the statement go set by set.
    TableFunctionBatchBind bindBatch;
    // The function changes the database (e.g. CREATE_FTS_INDEX adds a catalog entry): a query
    // calling it runs in a write transaction (ExecContext::transaction is set).
    bool writes = false;
    // The function only reads the database and the connection's projected graphs: no files, network,
    // settings, session or process state. Restricted connections call only such functions
    // (main/restricted.h); false by default, so a new function is refused there until marked.
    bool restrictedSafe = false;
};

// Case-insensitive; nullptr when unknown.
const TableFunction* findTableFunction(std::string_view name);
std::vector<const TableFunction*> tableFunctions();
// Replaces a function with the same name.
void registerTableFunction(TableFunction function);

// ARCH-R4: a bindBatch for any read-only function: binds every distinct argument set with `bind`, as a
// single run would, and produces them one after the other in one operator, rows tagged with their set. Saves
// the batch's set-by-set rerun of the whole statement (binding, planning, the rest of the plan) but not the
// function's own work per set. Every set must bind to the same schema (else nullopt).
TableFunctionBatchBind batchEachSet(TableFunctionBind bind);
// ARCH-R4: a bindBatch for a function whose one call already answers a list of queries (T_* seeds): output
// column `queryColumn` (INT64) is the position in the list argument. The sets may differ in that list only
// (every other argument equal, else nullopt); their lists are concatenated into one call, and the rows are
// given back to their sets with `queryColumn` counted within each set's list. `listArgument` says which
// argument is the list (nullopt: not batched). Each set is first bound alone (a value it rejects fails the
// batch, which then runs set by set with that set's own error). Only for functions whose queries do not
// affect each other's rows.
TableFunctionBatchBind batchByConcatenation(TableFunctionBind bind,
    std::function<std::optional<size_t>(const TableFunctionContext&, size_t args)> listArgument,
    std::string queryColumn);

// Host rows -> one device chunk with the given schema (for metadata functions).
Chunk chunkFromRows(const Schema& schema, const std::vector<std::vector<Value>>& rows);
// A BoundTableFunction that emits the given host rows once.
BoundTableFunction constantTableFunction(std::string name, Schema schema,
    std::vector<std::vector<Value>> rows);

// OP-22a: runs a bound table function.
class TableFunctionCall final : public PhysicalOperator {
public:
    explicit TableFunctionCall(BoundTableFunction function);
    std::string name() const override { return "TableFunctionCall"; }
    std::string details() const override { return function_.name; }

protected:
    void openImpl(ExecContext&) override { done_ = false; }
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    BoundTableFunction function_;
    bool done_ = false;
};

} // namespace creekdb::processor
