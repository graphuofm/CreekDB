#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "creekdb/exception.h"
#include "creekdb/types.h"
#include "creekdb/udf.h"
#include "creekdb/value.h"
#include "creekdb/version.h"

namespace cudf {
class table;
}
struct ArrowSchema;
struct ArrowArray;
struct ArrowDeviceArray;

namespace creekdb {

namespace main {
class DatabaseImpl;
class ConnectionImpl;
class QueryResultImpl;
class PreparedStatementImpl;
class AsyncRunner;
} // namespace main

// AP-20: the version of the library this program runs against ("0.1.0"), and the storage formats it
// handles. Compare with CREEKDB_VERSION, the version it was compiled against.
const char* libraryVersion();
uint32_t storageVersion();
uint32_t minStorageVersion();

// Database-level configuration (guide/07 CFG-20..24, CFG-30).
struct SystemConfig {
    // Device memory the database may allocate; 0 means 80% of what is free when the database opens, less 256 MiB
    // for what the process holds outside this limit (the CUDA context, kernel modules; docs/configuration.md).
    uint64_t gpuMemoryLimit = 0;
    // Host memory for cached segments and staging buffers (bufferPoolSize); 0 means 25% of
    // physical memory.
    uint64_t hostMemoryLimit = 0;
    bool readOnly = false;
    int gpuDevice = 0;
    // GPUDirect Storage: raw files (spill files, NPY) read with cuFile straight into GPU memory;
    // where the driver or the file system lack it, cuFile's compatibility mode goes through host
    // buffers. Parquet files follow kvikio's own setting (KVIKIO_COMPAT_MODE).
    bool gpuDirectStorage = false;
    // Device memory the column-chunk cache may hold; 0 means half of gpuMemoryLimit.
    uint64_t gpuCacheLimit = 0;
    // log2 of the rows per segment, fixed when the database is created; 0 means 20. An existing
    // database keeps its own.
    uint32_t segmentSizeLog2 = 0;
    // Host worker threads of the process (file I/O pool) and upper bound of the `threads` setting;
    // 0 means the hardware concurrency.
    uint64_t maxNumThreads = 0;
    // Compress column chunks cached in GPU memory and data segments on disk (ZSTD); false does
    // neither.
    bool enableCompression = true;
    // Upper bound of the data on disk in bytes; a checkpoint that would pass it fails and the
    // committed data stays in the WAL. 0 means no limit.
    uint64_t maxDBSize = 0;
    // CFG-22: checkpoint after a commit once the WAL has more than checkpointThreshold bytes
    // (0 = 64 MiB) when autoCheckpoint is on; checkpoint when the database closes.
    bool autoCheckpoint = true;
    uint64_t checkpointThreshold = 0;
    bool forceCheckpointOnClose = true;
    // A WAL record whose checksum fails, other than a torn tail: fail to open the database when
    // true, otherwise stop replaying there (what was committed before it stays).
    bool throwOnWalReplayFailure = true;
    // Write and check WAL checksums.
    bool enableChecksums = true;
    // macOS: QoS class of the process's host threads (qos_class_t); 0 keeps the default. Ignored
    // on other systems.
    uint32_t threadQos = 0;
    // AP-20: a database of an older storage format opens for writing only with this set, and is then
    // upgraded in place, which cannot be undone: older versions of CreekDB cannot open it afterwards.
    // Without it such a database opens read-only and otherwise fails. It changes nothing for a
    // database of the current format or one opened read-only.
    bool upgradeStorage = false;
};

// A database directory, or an in-memory database when the path is empty or ":memory:".
class Database {
public:
    explicit Database(const std::string& path, SystemConfig config = {});
    ~Database();
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    main::DatabaseImpl& impl() { return *impl_; }

private:
    std::unique_ptr<main::DatabaseImpl> impl_;
};

using Parameters = std::unordered_map<std::string, Value>;

class QueryResult {
public:
    explicit QueryResult(std::unique_ptr<main::QueryResultImpl> impl);
    ~QueryResult();

    bool isSuccess() const;
    const std::string& getErrorMessage() const;

    uint64_t getNumRows() const;
    uint64_t getNumColumns() const;
    const std::vector<std::string>& getColumnNames() const;
    const std::vector<LogicalType>& getColumnTypes() const;
    // Copies the result to the host on first use.
    Value getValue(uint64_t row, uint64_t column) const;
    // Rows separated by '\n', columns by '|', values printed with Value::toString().
    std::string toString() const;

    // Hands the result to cuDF without copying; the result is empty afterwards. The table owns its
    // device memory: it stays valid after this result, the connection and the database are gone.
    std::unique_ptr<cudf::table> releaseDeviceTable();
    // The same for any consumer of the Arrow C device interface (cudf::from_arrow_device,
    // nanoarrow, ...): the columns stay in device memory and device_type is ARROW_DEVICE_CUDA. The
    // caller owns both structs and must call their release callbacks. Column names come from the
    // result, the names of nested children from the logical types. Throws RuntimeException if the
    // query failed or the result was already released. Definitions of the structs: creekdb/creekdb_c.h.
    void releaseArrowDevice(ArrowSchema* outSchema, ArrowDeviceArray* outArray);

    double getCompileTimeMs() const;
    double getExecutionTimeMs() const;

    // The result of the next statement when the query text held several statements.
    QueryResult* getNextResult() const;

    // Connection::executeBatch: the parameter sets that failed on their own, by index, with their
    // errors. Their rows are absent, the rows of the other sets are complete. Empty for a batch
    // without failures. When every set failed, isSuccess() is false as well.
    const std::map<int64_t, std::string>& getBatchErrors() const;

    main::QueryResultImpl& impl() { return *impl_; }

private:
    std::unique_ptr<main::QueryResultImpl> impl_;
};

class PreparedStatement {
public:
    explicit PreparedStatement(std::unique_ptr<main::PreparedStatementImpl> impl);
    ~PreparedStatement();

    bool isSuccess() const;
    const std::string& getErrorMessage() const;

    main::PreparedStatementImpl& impl() { return *impl_; }

private:
    std::unique_ptr<main::PreparedStatementImpl> impl_;
};

// AP-17: where the statement of setProgressHandler has got to.
struct QueryProgress {
    // Operators of the plan that have produced all their rows, of how many. operatorsTotal is 0 for
    // statements without a plan (COPY reports only elapsedMs).
    uint64_t operatorsFinished = 0;
    uint64_t operatorsTotal = 0;
    // Rows handed on so far, summed over all operators: it grows while the statement makes progress
    // but is no fraction of anything.
    uint64_t rowsProduced = 0;
    double elapsedMs = 0;
};

// Connections of one database may run concurrently, each on its own thread. One connection is used
// by one thread at a time, except interrupt(), and the *Async calls, which may come from any thread.
class Connection {
public:
    explicit Connection(Database* database);
    // Interrupts what is running on it, waits for it to end; queued async calls complete with an
    // error. Must not run inside a callback of one of the connection's own statements (user function,
    // progress handler): see isRunningOnThisThread().
    ~Connection();
    // True when the calling thread is inside a statement of this connection, that is in one of its
    // callbacks. Destroying the connection, or its database, there is an error.
    bool isRunningOnThisThread() const;

    std::unique_ptr<QueryResult> query(std::string_view query);
    std::unique_ptr<PreparedStatement> prepare(std::string_view query);
    std::unique_ptr<QueryResult> execute(PreparedStatement* statement,
        const Parameters& parameters = {});
    // Cross-query batching (guide D9): runs the prepared read-only statement once for all
    // parameter sets against one snapshot. The result has a leading INT64 column "q" holding the
    // index of the parameter set each row belongs to.
    std::unique_ptr<QueryResult> executeBatch(PreparedStatement* statement,
        const std::vector<Parameters>& parameterSets);

    // AP-16: the same on the connection's own thread, in the order of the calls, also relative to
    // synchronous calls on this connection. Errors arrive as a failed result, as in the synchronous
    // calls. The statement must stay alive until the future is ready. An async call that is interrupted
    // before it starts completes with the same error as one interrupted while it runs.
    std::future<std::unique_ptr<QueryResult>> queryAsync(std::string query);
    std::future<std::unique_ptr<QueryResult>> executeAsync(PreparedStatement* statement,
        Parameters parameters = {});
    std::future<std::unique_ptr<QueryResult>> executeBatchAsync(PreparedStatement* statement,
        std::vector<Parameters> parameterSets);

    void setQueryTimeout(uint64_t timeoutMs);
    // Restricted mode, for queries written by someone the host does not fully trust: from now on only
    // read-only queries over this database run on the connection (MATCH ... RETURN, allowed table
    // functions such as graph algorithms over projected graphs). Refused before binding, with a
    // "Restricted connection" binder error: updates, DDL, COPY, LOAD FROM, file and network access,
    // extensions, ATTACH / DETACH / USE, settings (CALL name = value), transactions, functions with side
    // effects (CREATE_EMBEDDING, NEXTVAL, SETSEED), qualified function names and user functions. EXPLAIN /
    // PROFILE of a read-only query run. Cannot be switched off (resetSession keeps it); statements
    // prepared before are checked again when they run. Throws TransactionException inside an explicit
    // transaction. The host's own API calls (registerArrow, setQueryTimeout ...) are not affected.
    void setRestricted();
    bool isRestricted() const;
    // True between BEGIN TRANSACTION and its COMMIT / ROLLBACK on this connection (also false once a failed
    // statement has ended the transaction). Lets a library that writes for a caller join the caller's
    // transaction instead of starting, or ending, one of its own.
    bool inTransaction() const;
    // Stops the statement running on this connection, and async calls queued on it, from any thread.
    // A statement stops between chunks of work; it completes with an InterruptException's message
    // and the connection stays usable.
    void interrupt();
    // CFG-07: after `CALL progress_bar = true`, called on the query's thread each time an operator
    // of the running plan has produced all its rows.
    void setProgressCallback(std::function<void(uint64_t finished, uint64_t total)> callback);
    // AP-17: called while a statement runs, whatever progress_bar says: each time an operator finishes
    // and otherwise at most every 50 ms, and once more when the plan is done. Return false to cancel
    // the statement, which then ends like one that was interrupted, with no more calls. A handler that
    // throws cancels too. Calls are never concurrent, but they may come from any thread working for
    // the statement, so keep them short. An empty function removes the handler.
    void setProgressHandler(std::function<bool(const QueryProgress&)> handler);

    // Client tables for LOAD FROM name / $name and COPY t FROM name / $name (guide/07 CY-23, CY-36):
    // a cuDF table on the GPU (names and types per column; types may be left empty for the types
    // cuDF columns map to), or an Arrow record batch copied to the GPU (Arrow C data interface).
    void registerTable(const std::string& name, std::unique_ptr<cudf::table> table,
        std::vector<std::string> columnNames, std::vector<LogicalType> columnTypes);
    void registerArrow(const std::string& name, const ArrowSchema& schema, const ArrowArray& array);
    // The same for a record batch already in device memory (Arrow C device interface; what
    // releaseArrowDevice gives, or cudf::to_arrow_device). Copies within device memory; the caller
    // keeps ownership of the structs.
    void registerArrowDevice(const std::string& name, const ArrowSchema& schema, const ArrowDeviceArray& array);
    void unregisterTable(const std::string& name);
    // FN-UDF: user-defined scalar functions, see creekdb/udf.h. They belong to the database, not the
    // connection. Creating a function whose name is taken throws BinderException.
    //
    // Types inferred from the C++ signature (bool, integers, float, double, std::string,
    // std::string_view):
    //   conn.createScalarFunction("plus", [](int64_t a, int64_t b) { return a + b; });
    template<typename F>
    void createScalarFunction(std::string_view name, F f, UdfOptions options = {}) {
        using Signature = detail::UdfSignature<F>;
        using Factory = detail::UdfTypedFactory<F, typename Signature::Result, typename Signature::Args>;
        createVectorizedFunction(name, Factory::params(),
            LogicalType(detail::UdfTypeOf<typename Signature::Result>::id()),
            Factory::make(std::move(f), options.callOnNull), options);
    }
    // Types declared: `f` takes C++ values of the physical types of `params` (a DATE is int32_t, a
    // TIMESTAMP int64_t) or, for any type, is a ValueUdf.
    template<typename F>
    void createScalarFunction(std::string_view name, std::vector<LogicalType> params, LogicalType result,
        F f, UdfOptions options = {}) {
        if constexpr (std::is_invocable_r_v<Value, F&, const std::vector<Value>&>) {
            createValueFunction(name, std::move(params), std::move(result), ValueUdf(std::move(f)), options);
        } else {
            using Signature = detail::UdfSignature<F>;
            using Factory = detail::UdfTypedFactory<F, typename Signature::Result, typename Signature::Args>;
            createVectorizedFunction(name, std::move(params), std::move(result),
                Factory::make(std::move(f), options.callOnNull), options);
        }
    }
    void createValueFunction(std::string_view name, std::vector<LogicalType> params, LogicalType result,
        ValueUdf f, UdfOptions options = {});
    // A whole batch at a time: `args[k]` holds argument k of every row, `f` fills `result`.
    void createVectorizedFunction(std::string_view name, std::vector<LogicalType> params, LogicalType result,
        VectorizedUdf f, UdfOptions options = {});
    // Runs on the GPU. `source` defines `__device__ R entry(A...)`, where A and R are the C types of
    // the fixed-width logical types in `params` and `result` (int64_t, double, bool; DATE is int32_t,
    // TIMESTAMP int64_t). `entry` defaults to `name`. Compiled by NVRTC now (a compile error throws
    // BinderException with the compiler's log) and inlined into the kernels of the expressions that
    // use it. Rows with a NULL argument give NULL without a call.
    void createCudaFunction(std::string_view name, std::vector<LogicalType> params, LogicalType result,
        std::string source, std::string entry = "");
    // Prepared statements bound before the drop keep working. Throws BinderException if there is no
    // such user function.
    void dropFunction(std::string_view name);

    main::ConnectionImpl& impl() { return *impl_; }

private:
    friend class ConnectionPool;
    // A fresh session: settings, client tables and projected graphs gone, an open transaction rolled
    // back.
    void resetSession();

    Database* database_;
    std::unique_ptr<main::ConnectionImpl> impl_;
    std::unique_ptr<main::AsyncRunner> async_;
};

// AP-16: a fixed number of connections of one database, shared by the threads of a program. The
// database must outlive the pool and its leases. A connection goes back in the state of a new one:
// an open transaction is rolled back, settings, client tables and USE are gone. So state set on a lease
// holds only for that lease. Settings that act on the database or the process (docs/configuration.md)
// cannot be changed on a lease: CALL fails for them.
class ConnectionPool {
    struct State;

public:
    // Exclusive use of one connection; gives it back when destroyed.
    class Lease {
    public:
        Lease() = default;
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&& other) noexcept;
        ~Lease();
        Connection* get() const { return connection_; }
        Connection* operator->() const { return connection_; }
        Connection& operator*() const { return *connection_; }
        explicit operator bool() const { return connection_ != nullptr; }
        // Waits for async calls queued on the connection, then gives it back.
        void release();

    private:
        friend class ConnectionPool;
        Lease(std::shared_ptr<State> pool, Connection* connection) : pool_(std::move(pool)), connection_(connection) {}
        std::shared_ptr<State> pool_;
        Connection* connection_ = nullptr;
    };

    // Throws BinderException for size 0.
    ConnectionPool(Database* database, size_t size);
    // Fails the calls that are waiting for a connection and interrupts the running ones, then waits
    // for them.
    ~ConnectionPool();
    ConnectionPool(const ConnectionPool&) = delete;
    ConnectionPool& operator=(const ConnectionPool&) = delete;

    // Waits for a free connection, first come first served with the async calls below.
    Lease acquire();
    // No value when none became free within `wait`.
    std::optional<Lease> tryAcquire(std::chrono::milliseconds wait = std::chrono::milliseconds::zero());

    // Run on the next free connection. The futures of one pool may complete in any order.
    std::future<std::unique_ptr<QueryResult>> queryAsync(std::string query);
    std::future<std::unique_ptr<QueryResult>> executeAsync(PreparedStatement* statement,
        Parameters parameters = {});
    std::future<std::unique_ptr<QueryResult>> executeBatchAsync(PreparedStatement* statement,
        std::vector<Parameters> parameterSets);
    // Fails the async calls waiting for a connection and interrupts all running statements, leases'
    // included.
    void interruptAll();

    size_t size() const;
    // Connections not in use now.
    size_t available() const;
    // Async calls and acquire() calls waiting for a connection.
    size_t waiting() const;

private:
    std::future<std::unique_ptr<QueryResult>> submit(std::function<std::unique_ptr<QueryResult>(Connection&)> work);
    std::shared_ptr<State> state_;
};

} // namespace creekdb
