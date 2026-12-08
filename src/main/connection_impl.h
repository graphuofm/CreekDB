#pragma once

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "binder/binder.h"
#include "binder/bound_statement.h"
#include "extension/attach.h"
#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "main/plan_cache.h"
#include "main/query_result_impl.h"
#include "planner/planner.h"
#include "main/settings.h"
#include "processor/exec_context.h"
#include "processor/table_function.h"

namespace creekdb::parser {
struct Statement;
}
namespace creekdb::storage {
class Transaction;
}

namespace creekdb::main {

class PreparedStatementImpl {
public:
    std::string text;
    bool success = true;
    std::string errorMessage;
    std::shared_ptr<parser::Statement> statement;
    // Bound when prepared (parameters typed ANY): validates the statement and tells whether it
    // only reads.
    std::shared_ptr<binder::BoundStatement> bound;
};

class ConnectionImpl {
public:
    // `interrupt`: where interrupt() is signaled, when someone else has to reach it (Connection).
    explicit ConnectionImpl(DatabaseImpl& database, std::shared_ptr<processor::InterruptState> interrupt = nullptr);
    ~ConnectionImpl();

    std::unique_ptr<QueryResult> query(std::string_view text);
    std::unique_ptr<PreparedStatement> prepare(std::string_view text);
    std::unique_ptr<QueryResult> execute(PreparedStatement& statement, const Parameters& parameters);
    std::unique_ptr<QueryResult> executeBatch(PreparedStatement& statement,
        const std::vector<Parameters>& parameterSets);

    void setTimeout(uint64_t timeoutMs);
    bool inTransaction() const { return explicit_ != nullptr; }
    void interrupt();
    // AP-16: the next query / execute / executeBatch call counts interrupts from this value of
    // InterruptState::requests on, instead of from when it starts, so that an interrupt while it is
    // queued reaches it.
    void setInterruptBaseline(uint64_t requests) { interruptBaseline_ = requests; }
    Settings& settings() { return settings_; }
    // `CALL name = value`: checks and stores the setting and applies what it changes outside this
    // connection (segment cache limit, checkpoint policy, host threads).
    void applySetting(const std::string& name, const Value& value);
    // This connection belongs to an attached database: no USE redirects it.
    void ignoreUse() { ignoreUse_ = true; }
    // Restricted mode (main/restricted.h): from now on only read-only queries over the database run.
    // One way: it cannot be switched off.
    // Refused inside an explicit transaction (it was begun with the rights of an unrestricted session).
    void setRestricted();
    bool restricted() const { return restricted_; }
    // A connection of a ConnectionPool: settings of the database cannot be changed with CALL (G-3).
    void setPooled() { pooled_ = true; }
    void setProgressCallback(std::function<void(uint64_t, uint64_t)> callback) { progress_ = std::move(callback); }
    void setProgressHandler(std::function<bool(const QueryProgress&)> handler);
    void registerTable(const std::string& name, Chunk table);
    void unregisterTable(const std::string& name);
    DatabaseImpl& database() { return db_; }

private:
    friend class EventStreamImpl; // tstorage (TC): binds and runs continuous queries
    friend class ChangeSubscriptionImpl;
    // A setting with an effect on the database itself (history_retention, TD-09).
    void applyTemporalSetting(const std::string& option, const Value& value, storage::Transaction& txn);
    std::shared_ptr<const storage::TimeZone> sessionZone_; // CALL timezone = ... (TD-10); null = UTC
    // Runs one statement; single (parameters) or batched (batch != nullptr). `snapshot`: reads
    // this read-only transaction instead of starting one (PL-52).
    // Records the statement in the query history and slow-query log (OPS-04) around runGoverned.
    std::unique_ptr<QueryResultImpl> run(const parser::Statement& statement,
        const Parameters& parameters, const std::vector<Parameters>* batch,
        storage::Transaction* snapshot = nullptr);
    // Admission control around runOnce (GM-12).
    std::unique_ptr<QueryResultImpl> runGoverned(const parser::Statement& statement,
        const Parameters& parameters, const std::vector<Parameters>* batch,
        storage::Transaction* snapshot = nullptr);
    std::unique_ptr<QueryResultImpl> runOnce(const parser::Statement& statement,
        const Parameters& parameters, const std::vector<Parameters>* batch,
        storage::Transaction* snapshot = nullptr);
    // `deadline`: the call's (KERN-O8), shared by the batch and its set-by-set fallback.
    std::unique_ptr<QueryResultImpl> runIsolated(const parser::Statement& statement,
        const binder::BoundStatement& bound, const std::vector<Parameters>& sets,
        std::optional<std::chrono::steady_clock::time_point> deadline);
    // Runs a bound statement, then checks the constraints of what it wrote (CN-01..CN-03).
    std::unique_ptr<QueryResultImpl> runBound(binder::BoundStatement& bound,
        storage::Transaction& txn, const Parameters& parameters, const std::vector<Parameters>* batch,
        double compileMs);
    std::unique_ptr<QueryResultImpl> runBoundStatement(binder::BoundStatement& bound,
        storage::Transaction& txn, const Parameters& parameters, const std::vector<Parameters>* batch,
        double compileMs);
    std::unique_ptr<QueryResultImpl> runQuery(const binder::BoundQuery& query,
        storage::Transaction& txn, const Parameters& parameters,
        const std::vector<Parameters>* batch, bool profile, std::string* planText,
        std::vector<OperatorProfile>* profileOut, bool explainOnly, bool logical = false);
    // CY-91: a statement with CALL { } IN TRANSACTIONS: rows up to the call in a snapshot, a transaction per
    // batch for the call, what follows in a last snapshot.
    std::unique_ptr<QueryResultImpl> runInTransactions(const parser::Statement& statement, const Parameters& parameters);
    // CW-01: the statement as a CPU write transaction (main/cpu_write.h), or nullptr when the CPU path does not
    // take it (the GPU path runs it then).
    std::unique_ptr<QueryResultImpl> tryCpuWrite(const parser::Statement& statement, const Parameters& parameters,
        std::chrono::steady_clock::time_point start);
    planner::CallStage callStage_ = planner::CallStage::WHOLE;
    std::shared_ptr<const cudf::table> callRows_;
    processor::Schema callSchema_;
    bool committedPart_ = false; // of the statement running now: it cannot run again from the start
    std::unique_ptr<QueryResultImpl> runTransaction(const binder::BoundTransaction& t);
    // PL-16: EXPLAIN and PROFILE of statements that are not queries.
    std::unique_ptr<QueryResultImpl> explainStatement(const binder::BoundExplain& explain, storage::Transaction& txn,
        const Parameters& parameters);
    void keepWarnings(uint64_t queryId, const std::vector<storage::CopyWarning>& warnings);
    // CY-74: runs a script's statements in `txn`.
    void runScript(const std::string& text, storage::Transaction& txn, const binder::BindOptions& options,
        const Parameters& parameters);
    std::string exportDatabase(const binder::BoundExportDatabase& e, storage::Transaction& txn);
    std::string importDatabase(const binder::BoundImportDatabase& i, storage::Transaction& txn);
    processor::TableFunctionContext tableFunctionContext();
    binder::BindOptions bindOptions();

    DatabaseImpl& db_;
    Settings settings_;
    std::shared_ptr<processor::InterruptState> interrupt_;
    std::shared_ptr<class QueryLog> queryLog_; // OPS-04, the database's
    // OPS-05: the database's plan cache; the lease of the statement running now, for runQuery.
    std::shared_ptr<PlanCache> planCache_;
    PlanCache::Lease* planLease_ = nullptr;
    std::string planCacheKey(const std::string& text, const Parameters& parameters);
    std::string planCacheKey(const std::string& text, const std::map<std::string, LogicalType>& types, size_t sets);
    std::string planCacheKey(const std::string& text, std::vector<std::string> types, const std::string& kind);
    uint64_t fingerprintVersion_ = ~uint64_t{0};
    std::string fingerprint_; // of the settings that binding and planning read
    // OPS-06: the deadline of the statement running now (timeout), set while runGoverned runs it.
    std::optional<std::chrono::steady_clock::time_point> statementDeadline_;
    // KERN-O8 / E8: the deadline of the executeBatch / scheduler batch running now: the batch and its
    // set-by-set fallback share it (each statement's own deadline is never later).
    std::optional<std::chrono::steady_clock::time_point> batchDeadline_;
    // The last runGoverned failed on interrupt() or the timeout (no set-by-set fallback after it).
    bool lastStopped_ = false;
    // KERN-O7: the statement running now has its plan (runQuery); the last batch failed before it had one.
    bool compiled_ = false;
    bool lastUncompiled_ = false;
    bool governed_ = false;
    int priorityLevel() const; // query_priority: 0 LOW, 1 NORMAL, 2 HIGH
    std::chrono::milliseconds writeWait() const; // write_wait_timeout (KERN-B8)
    processor::ProjectedGraphs graphs_;
    processor::ConnectionWarnings warnings_;
    std::map<std::string, std::shared_ptr<const Chunk>> clientTables_; // by lower-case name
    uint64_t copyCount_ = 0;
    double lastPartitionMs_ = 0; // PROFILE of COPY: the PARTITIONER step
    bool ignoreUse_ = false;
    bool pooled_ = false;
    bool restricted_ = false;
    extension::UseTarget use_; // this session's USE (F-4 / G-2)
    std::function<void(uint64_t, uint64_t)> progress_; // CFG-07
    std::function<bool(const QueryProgress&)> progressHandler_; // AP-17
    class ProgressTracker;
    std::shared_ptr<ProgressTracker> activeProgress_; // of the statement running now, with a handler
    // Interrupts counted from here on stop the running call (AP-16).
    void beginCall();
    std::optional<uint64_t> interruptBaseline_;
    uint64_t interruptSeen_ = 0;
    // An explicit transaction (BEGIN TRANSACTION ... COMMIT / ROLLBACK).
    std::unique_ptr<storage::Transaction> explicit_;
    bool lastOutOfMemory_ = false;
    bool lastWriteConflict_ = false; // the last runOnce lost a CPU-path write conflict (KERN-B8)
    // Session RNG seed: RANDOM() reads it, SETSEED(x) replaces it for later statements.
    uint64_t rngSeed_ = 0;
};

// Text of the parameters for ledger entries.
std::string parametersText(const Parameters& parameters);

} // namespace creekdb::main
