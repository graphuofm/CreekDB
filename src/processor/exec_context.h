#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "creekdb/value.h"
#include "storage/copy_options.h"

namespace cudf {
class table;
}
namespace creekdb::storage {
class Transaction;
}
namespace creekdb::gpu {
class QueryMemoryAccount;
}
namespace creekdb::storage {
class TimeZone;
}
namespace creekdb::extension {
struct UseTarget;
}

namespace creekdb::processor {

class PhysicalOperator;
class GraphReader;

// Name of the batch column (ARCHITECTURE §5): the index of the parameter set a row belongs to when
// a prepared statement runs for N parameter sets at once. Every operator carries it when present;
// grouping, sorting, joining, DISTINCT, LIMIT and global aggregates are per value of it.
inline constexpr const char* BATCH_COLUMN = "#q";

// Shared between a connection and the query it runs, so that interrupt() from another thread
// reaches the running operators.
struct InterruptState {
    std::atomic<bool> interrupted{false};
    // Counts interrupt() calls: a statement knows whether one came since it was asked for, also
    // when it was queued and has not started yet (AP-16).
    std::atomic<uint64_t> requests{0};
};

// The statement running on this thread, for work that waits outside the engine before an ExecContext
// exists: the binder evaluates calls whose arguments are constants (CREATE_EMBEDDING('text', ...) asks a
// provider over the network then). ConnectionImpl::runGoverned sets it for the time of the statement;
// worker threads do not have it (they have the ExecContext).
struct StatementControl {
    std::shared_ptr<InterruptState> interrupt;
    std::optional<std::chrono::steady_clock::time_point> deadline;
    // True once the statement must stop; check() throws InterruptException / TimeoutException then.
    bool stop() const;
    void check() const;
};
const StatementControl* currentStatement(); // nullptr outside a statement
// Throws InterruptException / TimeoutException when the statement running on this thread must
// stop; nothing outside a statement. For loops deep inside one call that have no ExecContext
// (iterations of a graph algorithm, G-5): one atomic load and one clock read.
void checkStatement();
class StatementScope {
public:
    explicit StatementScope(StatementControl control);
    ~StatementScope();
    StatementScope(const StatementScope&) = delete;
    StatementScope& operator=(const StatementScope&) = delete;

private:
    StatementControl control_;
    const StatementControl* previous_;
};

// ARCH-H3: what a statement keeps in thread-locals on the connection's thread (session time zone, visible user
// functions, USE target, interrupt and deadline, the ledger's statement). A thread that works for the statement
// captures it on the submitting thread and installs it for the time of its work. The memory account travels in
// ExecContext::memoryAccount (gpu::QueryMemoryScope).
struct StatementThreadContext {
    const storage::TimeZone* timeZone = nullptr;
    const void* functionScope = nullptr;
    extension::UseTarget* useTarget = nullptr;
    std::optional<StatementControl> statement;
    std::string ledgerQuery, ledgerParameters, ledgerData;
    // What the calling thread has now.
    static StatementThreadContext capture();
};
class StatementThreadScope {
public:
    explicit StatementThreadScope(const StatementThreadContext& context);
    ~StatementThreadScope();
    StatementThreadScope(const StatementThreadScope&) = delete;
    StatementThreadScope& operator=(const StatementThreadScope&) = delete;

private:
    struct Scopes;
    std::unique_ptr<Scopes> scopes_;
};

// Everything an operator needs while it runs: parameters, cancellation, profiling, batch size.
class ExecContext {
public:
    ExecContext() : interrupt_(std::make_shared<InterruptState>()) {}

    // Parameters of a single (non-batched) execution, by name without the '$'.
    const std::unordered_map<std::string, Value>* parameters = nullptr;
    // Number of parameter sets in a batched execution; 0 when the query is not batched.
    int64_t batchSize = 0;
    bool isBatched() const { return batchSize > 0; }
    // The parameter table of a batched execution (BATCH_COLUMN, then one column per parameter): what a
    // TableSource of the parameters emits. Given per execution, so that a cached plan reads this batch's.
    std::shared_ptr<const cudf::table> parameterTable;
    // PROFILE: operators synchronize the stream around their work so that times are exact.
    bool profile = false;
    // The data the query reads (one storage transaction).
    const GraphReader* reader = nullptr;
    // The same transaction for writes (CREATE / SET / DELETE); null for read-only executions.
    storage::Transaction* transaction = nullptr;

    void setInterruptState(std::shared_ptr<InterruptState> state) { interrupt_ = std::move(state); }
    InterruptState& interruptState() { return *interrupt_; }
    std::shared_ptr<InterruptState> sharedInterruptState() const { return interrupt_; }
    // timeoutMs = 0: no timeout. The clock starts now.
    void setTimeout(uint64_t timeoutMs);
    // The same as a point in time: the statement's, which started before this execution (OPS-06).
    void setDeadline(std::optional<std::chrono::steady_clock::time_point> deadline) { deadline_ = deadline; }
    // For work that waits outside the engine (a network call): it must not wait past this.
    std::optional<std::chrono::steady_clock::time_point> deadline() const { return deadline_; }
    // Throws InterruptException or TimeoutException; operators call it between chunks.
    void checkInterrupt() const;

    // Label of every table by table id (node tables and rel FROM-TO pairs), for expressions.
    const std::vector<std::string>* tableNames = nullptr;
    // NEXTVAL / CURRVAL (an expression-module SequenceSource over the transaction).
    void* sequences = nullptr;
    // CURRENT_TIMESTAMP of the query (microseconds since the epoch), fixed once per execution.
    int64_t queryTimestamp = 0;
    // Session RNG seed (RANDOM / SETSEED). SETSEED stores the new seed in rngSeed and, when set,
    // in *sessionSeed (the connection's) for later statements.
    uint64_t rngSeed = 0;
    uint64_t* sessionSeed = nullptr;
    // expression hook: EvalContext::jitThreshold (settings gpu_jit, gpu_jit_threshold).
    int64_t jitThreshold = -1;
    // Rows each expression has evaluated so far in this execution (EvalContext::rowOffset keeps
    // RANDOM() / GEN_RANDOM_UUID() distinct across chunks), keyed by the expression.
    std::unordered_map<const void*, int64_t> expressionRows;

    // Root of the running plan (for the plan text in ledger entries).
    const PhysicalOperator* plan = nullptr;

    // EE-30: device bytes a blocking operator (hash-join build, sort, DISTINCT) may hold before it
    // spills to host memory; 0 = a quarter of the device memory under the limit that is neither in
    // use nor cache (KERN-E2), shared among the running queries.
    int64_t memoryBudget = 0;

    // CFG-35 gpu_deterministic: joins, grouping and DISTINCT produce their rows in a canonical
    // order, so the same query gives bit-identical results run after run.
    bool deterministic = false;
    // disable_map_key_check = false (CFG-11): MAP(keys, values) fails on a repeated key.
    bool checkMapKeys = false;

    // CFG-07 progress_bar, AP-17: called when an operator of the plan has produced all its rows, and
    // with the row count of every chunk an operator hands on.
    std::function<void()> operatorFinished;
    std::function<void(uint64_t)> chunkProduced;

    // TF-03: where LOAD FROM reports the rows it skipped under IGNORE_ERRORS.
    std::function<void(const std::vector<storage::CopyWarning>&)> warnings;

    // Rows per chunk produced by sources and expanding operators (EE-21 morsel size).
    int64_t chunkRows = int64_t{1} << 20;

    // EE-03: keep intermediate results factorized (setting enable_factorization).
    bool factorize = true;
    // OP-10: build semi-masks (setting enable_semi_mask).
    bool semiMask = true;

    // OPS-06: query_priority (0 LOW, 1 NORMAL, 2 HIGH) at QueryAdmission; the statement's device memory
    // account (query_memory_quota), which threads working for it put in a gpu::QueryMemoryScope.
    int priority = 1;
    std::shared_ptr<gpu::QueryMemoryAccount> memoryAccount;

private:
    std::shared_ptr<InterruptState> interrupt_;
    std::optional<std::chrono::steady_clock::time_point> deadline_;
};

} // namespace creekdb::processor
