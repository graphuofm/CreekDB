#pragma once

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binder/bound_statement.h"
#include "planner/planner.h"
#include "storage/transaction.h"


// OPS-05: the plan cache of a database. A read-only query's bound statement and physical plan are kept
// for the next execution of the same text with the same parameter types and the same settings that
// binding and planning read (the key). The plan runs again as it is: operators reset what an execution
// changes when they open.
//
// What it holds for is the version: the catalog's (Catalog::version, which every catalog change bumps,
// through Transaction::catalogForWrite), the user functions' (FunctionRegistry::userFunctionGeneration,
// KERN-O15), and per table the plan read (KERN-O1: recorded through Transaction::recordReads while the
// statement planned and ran) its data version (Transaction::planVersion, a new one per GPU write; merges of
// the CPU write path's small commits keep it, SPEC_DECISIONS CW6) and its live rows. Any difference in the
// versions, or a read table whose rows grew or shrank by more than a factor of two (KERN-O2: the CPU path
// too), and the statement is bound and planned again. Writes to tables the plan does not read keep it.
//
// Only plans made of operators known to run again correctly are kept (notReusable); a plan that holds
// a parameter's value (a per-key LIMIT of a correlated subquery) or whose binding read one (table function
// arguments) is not. SKIP / LIMIT parameters are read by the operators when they open (KERN-O4). A plan
// whose range estimates read parameter values is kept, and planned again when an execution's values fall in
// another estimate class (Plan::parameterEstimates, KERN-O6).
// Batched executions are kept too, keyed by "batched", the parameter types and the batch size's class: the
// parameter table is given to each execution (ExecContext::parameterTable, KERN-O3).
// One execution at a time has the plan and its bound statement: a second concurrent one binds and plans
// its own.
namespace creekdb::main {

class PlanCache {
public:
    struct TableVersion {
        uint16_t id = 0;               // storage id
        uint64_t data = ~uint64_t{0};  // Transaction::planVersion; all ones: no data
        uint64_t rows = 0;             // live rows
        bool operator==(const TableVersion&) const = default;
    };
    struct Version {
        uint64_t catalog = 0;
        uint64_t functions = 0;
        std::vector<TableVersion> tables; // the tables the plan read
        bool operator==(const Version&) const = default;
        // Whether a plan made at this version may run at `now` (the same tables, read at the current state).
        bool admits(const Version& now) const;
    };
    // What one execution took out, and gives back when it succeeded.
    struct Lease {
        std::string key;
        std::string query;
        std::shared_ptr<binder::BoundStatement> bound; // null: bind
        std::unique_ptr<planner::Plan> plan;           // null: plan
        bool planned = false;                          // this execution made its plan
        std::string reason;                            // why nothing may be kept; empty when it may
        Version version;                               // a reused plan's; catalog and functions as taken
        // A planning execution records the tables it reads (Transaction::recordReads); give() uses them.
        bool record = false;
    };
    struct Info {
        std::string query;
        uint64_t hits = 0;     // executions that reused the plan
        uint64_t plans = 0;    // executions that planned
        uint64_t replans = 0;  // of them, because the values fell in another estimate class (KERN-O6)
        bool cached = false;   // a plan is kept now
        std::string reason;    // why not, when not
    };

    // The binding and plan to reuse for this key in this transaction, as far as there are any. Without a
    // plan the lease records the tables the transaction reads until give().
    // `parameters` (a single run's values) or `batch` (a batch's sets), KERN-O6: a plan whose estimates put
    // them in another class is planned again (Info::replans).
    Lease take(const std::string& key, const std::string& query, const storage::Transaction& txn,
        const std::unordered_map<std::string, Value>* parameters = nullptr,
        const std::vector<std::unordered_map<std::string, Value>>* batch = nullptr);
    // After a successful execution in the same transaction: keeps what may be kept, at most `capacity`
    // statements (least recently used go first).
    void give(Lease lease, const storage::Transaction& txn, size_t capacity);
    void clear();
    std::vector<Info> entries() const;
    // KERN-O7: batches of this key could not be bound or planned (why): later ones run set by set at once,
    // as long as `version` (catalog version of the batch's snapshot, user-function generation) is the same. At
    // most UNBATCHABLE_KEYS keys; then the list starts over.
    void markUnbatchable(const std::string& key, std::pair<uint64_t, uint64_t> version, std::string why);
    std::optional<std::string> unbatchable(const std::string& key, std::pair<uint64_t, uint64_t> version) const;
    static constexpr size_t UNBATCHABLE_KEYS = 1024;

private:
    struct Entry {
        Info info;
        Version version;
        std::shared_ptr<binder::BoundStatement> bound;
        std::unique_ptr<planner::Plan> plan;
        // KERN-O6: with a reason, the parameter estimates of the plan it was found in: values in another class
        // plan again (that plan may be kept).
        std::vector<planner::ParameterEstimate> reasonEstimates;
        std::list<std::string>::iterator position;
    };
    mutable std::mutex mutex_;
    std::unordered_map<std::string, Entry> entries_;
    std::list<std::string> recent_; // most recently used first
    std::unordered_map<std::string, std::pair<std::pair<uint64_t, uint64_t>, std::string>> unbatchable_; // key -> version, why
};

// The version a transaction sees, of these tables.
PlanCache::Version planVersion(const storage::Transaction& txn, const std::vector<uint16_t>& tables);

// Why this plan cannot run a second time; empty when it can.
std::string notReusable(const processor::PhysicalOperator& root);
// After an execution, before the plan waits for the next one: frees what the run left in it (semi-mask
// bitmaps kept for a shared table, a shared table a scan of which never opened).
void releaseAfterRun(processor::PhysicalOperator& root);

} // namespace creekdb::main
