# API reference

There are three client APIs with the same shape: a `Database` (a directory or in-memory), one or more
`Connection`s on it, `PreparedStatement`s and `QueryResult`s. Query results stay in GPU memory and are
copied to the host only when you first read a value.

Every complete program here runs in the test suite (`ctest -R '^Docs\.api'`), and
`DocsCoverage.api` checks that this page names every public function of the headers and the Python
package. `{a,b}` in a name below stands for each of the choices.

Connections of one database can run concurrently, each used by one thread at a time.
`interrupt` can be called from any thread.

## C++

Headers are in `include/creekdb`. `creekdb/creekdb.h` is the main one. Building with `find_package(creekdb)` is
shown in [getting-started.md](getting-started.md#use-it-from-c).

### Database and SystemConfig

`Database(path, config = {})` opens a directory, or an in-memory database when the path is empty or
`":memory:"`. It throws a `creekdb::Exception` if it cannot open. Fields of `SystemConfig`:

| Field | Default | Meaning |
|---|---|---|
| `gpuMemoryLimit` | 0 | Device memory the database may allocate; 0 means 80% of what is free at open, less 256 MiB for the CUDA context and kernel modules, which sit outside the limit (see [configuration.md](configuration.md)) |
| `hostMemoryLimit` | 0 | Host memory for cached segments and staging buffers; 0 means 25% of physical memory |
| `gpuCacheLimit` | 0 | Device memory for the column-chunk cache; 0 means half of `gpuMemoryLimit` |
| `gpuDevice` | 0 | CUDA device ordinal |
| `gpuDirectStorage` | false | Read raw files with GPUDirect Storage (cuFile) |
| `readOnly` | false | Open read-only |
| `segmentSizeLog2` | 0 | log2 of rows per segment for a new database; 0 means 20 |
| `maxNumThreads` | 0 | Host worker threads, and upper bound of the `threads` setting; 0 means hardware concurrency |
| `enableCompression` | true | ZSTD for cached column chunks and data segments on disk |
| `maxDBSize` | 0 | Bytes on disk a checkpoint may reach; 0 means no limit |
| `autoCheckpoint` | true | Checkpoint after a commit once the WAL passes `checkpointThreshold` |
| `checkpointThreshold` | 0 | WAL bytes; 0 means 64 MiB |
| `forceCheckpointOnClose` | true | Checkpoint when the database closes |
| `throwOnWalReplayFailure` | true | A corrupt WAL record fails the open; otherwise replay stops there |
| `enableChecksums` | true | Write and check WAL checksums |
| `threadQos` | 0 | macOS QoS class of host threads; ignored elsewhere |
| `upgradeStorage` | false | Open a database of an older storage format for writing by upgrading it in place, which cannot be undone; without it such a database opens only read-only (see [versioning.md](versioning.md)) |

### Connection

| Member | Purpose |
|---|---|
| `query(text)` | Runs one or more `;`-separated statements. A failed statement gives a failed result, not an exception. |
| `prepare(text)` | Parses and binds one statement. Check `isSuccess()` and `getErrorMessage()` on the result. |
| `execute(statement, parameters = {})` | Runs a prepared statement. `Parameters` maps names, without `$`, to `Value`s. |
| `executeBatch(statement, parameterSets)` | Runs a read-only statement once for all parameter sets on one snapshot. The result starts with an INT64 column `q`, the index of the set. |
| `setQueryTimeout(ms)` | Limit for later statements; 0 means none. |
| `setRestricted()`, `isRestricted()` | Restricted mode, which cannot be switched off again: from then on the connection runs only read-only queries, with no file access, extension loading, ATTACH, network access, settings or writes (an allow-list, checked before and after binding). Graph algorithms over projected graphs and the read-only temporal functions (`T_REACH`, `T_EARLIEST`, `T_SNAPSHOT_WCC`, ..., with their seeds as a list, not a file) stay available; defining or dropping a projection does not. Refused inside an open transaction. The creek PostgreSQL extension uses it for `creek.cypher`. |
| `inTransaction()` | True between `BEGIN TRANSACTION` and its `COMMIT` / `ROLLBACK` on this connection; false again once a failed statement has ended the transaction. |
| `interrupt()` | Stops the running statement and the async calls queued on the connection, from any thread. |
| `isRunningOnThisThread()` | True when the calling thread is inside one of this connection's statements (a user function or progress callback). Destroying the connection or its database there is an error. |
| `setProgressCallback(f)` | After `CALL progress_bar = true`, `f(finished, total)` runs as operators finish. |
| `setProgressHandler(f)` | `f(const QueryProgress&)` runs while a statement runs, with no setting needed: when an operator finishes, at most every 50 ms otherwise, and when the plan is done. Return false to cancel the statement. An empty function removes it. |
| `queryAsync(text)`, `executeAsync(statement, parameters = {})`, `executeBatchAsync(statement, parameterSets)` | The same as the calls above on the connection's own thread, in the order of the calls. They return a `std::future` of the result; a failed statement is a failed result. |
| `registerTable`, `registerArrow`, `registerArrowDevice`, `unregisterTable` | Makes a cuDF table or an Arrow record batch (on the host, or in GPU memory through the Arrow C device interface) readable as `LOAD FROM name` and `COPY t FROM name`. |
| `createScalarFunction`, `createValueFunction`, `createVectorizedFunction`, `createCudaFunction`, `dropFunction` | User-defined functions, below. |

### QueryResult

| Member | Purpose |
|---|---|
| `isSuccess()`, `getErrorMessage()` | Outcome. Messages read `<Kind> error: ...`. |
| `getNumRows()`, `getNumColumns()`, `getColumnNames()`, `getColumnTypes()` | Shape. |
| `getValue(row, column)` | One cell as a `Value`. The first read copies the result to the host. |
| `toString()` | Rows separated by `\n`, columns by `\|`. |
| `getCompileTimeMs()`, `getExecutionTimeMs()` | Timings. |
| `getNextResult()` | The next statement's result when the text held several, or null. |
| `releaseDeviceTable()` | Hands the result to cuDF without a copy, as a `cudf::table`. The result is empty afterwards. |
| `releaseArrowDevice(schema, array)` | The same through the Arrow C device interface (structs in `creekdb/creekdb_c.h`): the columns stay in GPU memory, and the caller owns both structs. |
| `getBatchErrors()` | For `executeBatch`: the parameter sets that failed on their own, by index, with their errors. Their rows are absent, the rows of the others are complete. |

`PreparedStatement` has `isSuccess()` and `getErrorMessage()`.

`QueryProgress` has `operatorsFinished` and `operatorsTotal` (0 for statements without a plan, like COPY),
`rowsProduced` (over all operators, so it grows but is no fraction of anything) and `elapsedMs`.

`Value` holds one cell: `isNull()`, `type()`, `get<T>()` for fixed-width types, `str()` for text,
`children()` for nested types and graph values, and `toString()`. `Value(int64_t)`, `Value(double)`,
`Value(bool)` and `Value(std::string)` build parameters; `Value::fixed`, `Value::nested` and
`Value::null` build the other types. `LogicalType` in `creekdb/types.h` describes a type.

This program shows parameters, several statements in one call, batches and client-side errors:

```cpp
#include <iostream>

#include "creekdb/creekdb.h"

int main() {
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = 1ull << 30;
    creekdb::Database database("", config);
    creekdb::Connection connection(&database);

    auto all = connection.query("CREATE NODE TABLE T(id INT64 PRIMARY KEY, x DOUBLE);"
                                "CREATE (:T {id: 1, x: 0.5}), (:T {id: 2, x: 1.5});"
                                "MATCH (t:T) RETURN count(*) AS n;");
    const creekdb::QueryResult* last = all.get();
    while (last->getNextResult()) {
        last = last->getNextResult();
    }
    std::cout << last->getColumnNames()[0] << " = " << last->toString() << " "
              << last->getColumnTypes()[0].toString() << "\n";

    auto statement = connection.prepare("MATCH (t:T) WHERE t.id = $id RETURN t.x");
    auto batch = connection.executeBatch(statement.get(),
        {{{"id", creekdb::Value(int64_t{2})}}, {{"id", creekdb::Value(int64_t{1})}}});
    for (uint64_t row = 0; row < batch->getNumRows(); row++) {
        std::cout << "q" << batch->getValue(row, 0).toString() << ": " << batch->getValue(row, 1).get<double>() << "\n";
    }

    auto bad = connection.query("RETURN missing");
    std::cout << bad->isSuccess() << " " << bad->getErrorMessage() << "\n";
}
```

```output
n = 2 INT64
q0: 1.5
q1: 0.5
0 Binder error: Variable missing is not in scope.
```

### ConnectionPool

A fixed number of connections of one database, for the threads of a program. A connection goes back in
the state of a new one: an open transaction is rolled back, settings and client tables are gone.

| Member | Purpose |
|---|---|
| `ConnectionPool(database, size)` | The database must outlive the pool and its leases. Destroying the pool fails the calls waiting for a connection and interrupts the running ones. |
| `acquire()`, `tryAcquire(wait = 0ms)` | A `Lease`: exclusive use of a connection until it is destroyed, or `release()`. `tryAcquire` has no value when none came free in time. Use it like a pointer: `lease->query(...)`, `lease.get()`. |
| `queryAsync(text)`, `executeAsync(statement, parameters = {})`, `executeBatchAsync(statement, parameterSets)` | Runs on the next free connection and returns a `std::future` of the result. |
| `interruptAll()` | Fails the async calls waiting for a connection and interrupts all running statements. |
| `size()`, `available()`, `waiting()` | Connections, those not in use, and the calls waiting for one. |

```cpp
#include <iostream>
#include <vector>

#include "creekdb/creekdb.h"

int main() {
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    creekdb::Database db(":memory:", config);
    creekdb::ConnectionPool pool(&db, 2);
    std::vector<std::future<std::unique_ptr<creekdb::QueryResult>>> results;
    for (int i = 0; i < 4; i++) {
        results.push_back(pool.queryAsync("RETURN " + std::to_string(i) + " * 10"));
    }
    for (auto& result : results) {
        std::cout << result.get()->toString() << "\n";
    }
    // The handler can cancel what runs on a connection.
    auto lease = pool.acquire();
    lease->setProgressHandler([](const creekdb::QueryProgress&) { return false; });
    std::cout << lease->query("UNWIND range(1, 100000) AS x RETURN count(*)")->getErrorMessage() << "\n";
}
```

```output
0
10
20
30
Interrupt error: Query was interrupted.
```

### Versions and diagnostics

`creekdb/version.h` has `CREEKDB_VERSION`, `CREEKDB_VERSION_NUMBER`, `CREEKDB_MAKE_VERSION` and `CREEKDB_STORAGE_VERSION`. At run time:
`libraryVersion()`, `storageVersion()`, `minStorageVersion()`.

`creekdb/diagnostics.h` belongs to the process, not to a database; see [configuration.md](configuration.md). Logging:
`setLogLevel`, `getLogLevel`, `logLevelName`, `parseLogLevel` and `setLogSink`. Issues the engine found:
`recentIssues`, `clearRecentIssues`, `setIssueHandler`, `setIssueLedgerPath` and `getIssueLedgerPath`. An
`IssueRecord` has `time`, `kind`, `where`, `reason`, `query`, `parameters`, `data` and `detail`. The state of the
GPU context: `gpuContextLost` and `gpuContextLostReason`.

#### When the GPU context is lost

A fault of a kernel, or of another process on the same GPU, can end the process's CUDA context for good. From then on
every statement fails at once with "The GPU context of this process was lost (...). Committed data is safe; open the
database in a new process." `gpuContextLost()` and `gpuContextLostReason()` say the same without running a statement.
Every commit that was acknowledged is in the write-ahead log. What the process can still do:

- close connections and the database, `exit()`, `_Exit()` or return from `main`: none of them waits for the GPU;
- join the threads that ran statements. Such a thread ends without the CUDA runtime's per-thread clean-up (which
  would never finish on a lost context): it leaves through the exit system call, so the `thread_local` destructors
  and thread-specific-data destructors that were still to run for it, the application's own included, do not run. What
  they would have freed stays until the process ends. Measured with a healthy context and work left on the thread's
  stream; a context that is really lost cannot be produced in the tests.

It cannot run statements again: restart the process and open the database there.

#### fork

A child made by `fork()` has the database object but none of its threads, and may not use the GPU. It must not use
the database. Leave the child with `_exit()` (or `exec`), as for any forked child of a threaded process: `exit()` gets
past the engine's own exit handlers, but a library the engine uses (kvikio's thread pool) still joins threads the
child does not have and ends it with SIGSEGV. A child that destroys its copy of the `Database` neither checkpoints
nor unlocks the parent's database.

### User-defined functions

Functions belong to the database and aren't persisted. C++ functions run on the host, so their
arguments and results are copied between the host and the GPU. `createCudaFunction` compiles a
`__device__` function with NVRTC and runs it on the GPU, for fixed-width types only.
`createScalarFunction` infers types from the signature or takes them declared.
`createVectorizedFunction` takes a batch of `UdfVector`s. `UdfOptions` has `callOnNull` and
`deterministic`.

```cpp
#include <iostream>

#include "creekdb/creekdb.h"

int main() {
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = 1ull << 30;
    creekdb::Database database("", config);
    creekdb::Connection connection(&database);

    connection.createScalarFunction("plus", [](int64_t a, int64_t b) { return a + b; });
    connection.createCudaFunction("twice", {creekdb::LogicalType(creekdb::TypeID::INT64)},
        creekdb::LogicalType(creekdb::TypeID::INT64),
        "__device__ int64_t twice(int64_t x) { return x * 2; }");
    std::cout << connection.query("RETURN plus(2, 3), twice(21)")->toString() << "\n";
    connection.dropFunction("plus");
}
```

```output
5|42
```

### Streaming

`creekdb/temporal_stream.h` writes events and pushes changes. `openEventStream(connection, table,
options)` returns an `EventStream`:

| Member | Purpose |
|---|---|
| `append(events)` | One transaction, from a `cudf::table_view` or host rows. For a relationship table, rows are FROM key, TO key, then the properties. Returns an `AppendResult` with `accepted`, `duplicates`, `late` and `watermark`. |
| `watermark()`, `batches()` | The largest event time seen, and the number of batches. |
| `registerContinuousQuery(cypher, callback)`, `unregisterContinuousQuery(handle)` | After each batch, `callback` gets a `ContinuousUpdate` with `added` and `retracted` rows. Existing rows aren't delivered. |

`EventStreamOptions` has `fromTable`, `toTable`, `eventIdProperty` (drops repeated events),
`allowedLateness`, `latePolicy` (`REJECT`, `CORRECT` or `REPORT`), `lateHandler`, `gpuWindow` (older
events leave GPU memory) and `maintainTemporalGraph`. `ContinuousUpdate` also has `batch`, `incremental`
and `plan`.

`subscribeChanges(connection, table, callback)` delivers the changes of a system-versioned table as they
commit, until the returned `ChangeSubscription` is destroyed.

Unlike `creekdb/creekdb.h`, this header includes libcudf headers. The target `creekdb::creekdb` brings their include
paths.

```cpp
#include <iostream>

#include "creekdb/temporal_stream.h"

int main() {
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = 1ull << 30;
    creekdb::Database database("", config);
    creekdb::Connection connection(&database);
    connection.query("CREATE NODE TABLE A(id INT64 PRIMARY KEY)");
    connection.query("CREATE REL TABLE T(FROM A TO A, ts INT64, EVENT TIME (ts))");
    connection.query("CREATE (:A {id: 1}), (:A {id: 2})");

    auto stream = creekdb::openEventStream(connection, "T");
    stream->registerContinuousQuery("MATCH (a:A)-[t:T]->(b:A) RETURN a.id, b.id, t.ts", [](creekdb::ContinuousUpdate& u) {
        std::cout << "batch " << u.batch << " added " << u.added->toString() << "\n";
    });
    auto result = stream->append({{creekdb::Value(int64_t{1}), creekdb::Value(int64_t{2}), creekdb::Value(int64_t{10})}});
    std::cout << result.accepted << " rows, watermark " << result.watermark << "\n";
}
```

```output
batch 1 added 1|2|10
1 rows, watermark 10
```

### Other headers

`creekdb/graph_export.h`: `exportGraph(connection, graphName, weightProperty = "")` gives a projected
graph's adjacency in GPU memory as a `GraphExport`, in the layout cuGraph's CSR constructors take. It
has `numVertices`, `numEdges`, the device pointers `offsets`, `indices`, `edgeIds`, `nodeIds` and
`weights`, `symmetric` (every edge appears both ways), and `owner`, which keeps the arrays valid. With
`sharesStorage` the arrays are the engine's own topology rather than a copy. That needs one relationship
table between one node table, no filter, and direction `FORWARD` or `BACKWARD`.

```cpp
#include <iostream>

#include "creekdb/creekdb.h"
#include "creekdb/graph_export.h"

int main() {
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = 1ull << 30;
    creekdb::Database database("", config);
    creekdb::Connection connection(&database);
    connection.query("CREATE NODE TABLE N(id INT64 PRIMARY KEY);"
                     "CREATE REL TABLE E(FROM N TO N);"
                     "CREATE (:N {id: 1})-[:E]->(:N {id: 2})-[:E]->(:N {id: 3});"
                     "CALL PROJECT_GRAPH('G', ['N'], ['E']);");
    auto graph = creekdb::exportGraph(connection, "G");
    std::cout << graph.numVertices << " vertices, " << graph.numEdges << " edges, shares storage: "
              << graph.sharesStorage << "\n";
}
```

```output
3 vertices, 2 edges, shares storage: 1
```

`creekdb/dlpack_export.h`: `columnToDLPack` turns a column from `releaseDeviceTable` into a DLPack tensor
over the same GPU memory, for PyTorch and other frameworks.

`creekdb/workload_replay.h`: `readWorkloadLog` reads a log of timed requests as `ReplayEntry` values
(`arrivalMs`, `statement`, `parameters`). `replayWorkload` replays them with `ReplayOptions`
(`connections`, `speed`, `batchWindowMs`, `maxBatch`). It returns a `ReplayReport` with `requests`,
each a `ReplayRequest` (`arrivalMs`, `latencyMs`, `rows`, `success`, `error`), and `failed`,
`durationMs`, `throughput`, `meanMs`, `p50Ms`, `p90Ms`, `p99Ms`, `maxMs`, `batches`, `largestBatch` and
`toString()`.

`creekdb/udf.h` has the types of user-defined functions. A `UdfVector` is one column of a batch:
`type()`, `size()`, `isFixedWidth()`, `width()`, `isNull(row)`, `setNull(row)`, `data<T>()`,
`getValue(row)`, `setValue(row, value)`, `getString(row)` and `setString(row, text)`. `bytes()`,
`validity()` and `values()` are internal.

`creekdb/exception.h` has the exception classes, and `creekdb/version.h` the version.

## C

`creekdb/creekdb_c.h` is plain C99 with a stable ABI: opaque handles, fixed enum values, and structs that
start with `struct_size`. Conventions:

- A function that can fail returns `creekdb_state` (`CREEKDB_SUCCESS` or `CREEKDB_ERROR`), and
  `creekdb_get_last_error()` describes the failure, per thread.
- Strings and buffers the library returns through `char**` are freed with `creekdb_free`. Values are copies
  you own, freed with `creekdb_value_destroy`.
- `creekdb_connection_query` sets `*out_result` also when the query failed: read the message, then destroy
  the result.

```c
#include <stdio.h>

#include "creekdb/creekdb_c.h"

int main(void) {
    creekdb_system_config config = creekdb_default_system_config();
    config.gpu_memory_limit = 1ull << 30;
    creekdb_database* database;
    creekdb_connection* connection;
    char* error = NULL;
    if (creekdb_database_open("", &config, &database, &error) != CREEKDB_SUCCESS) {
        fprintf(stderr, "%s\n", error);
        creekdb_free(error);
        return 1;
    }
    creekdb_connection_open(database, &connection);

    creekdb_query_result* result;
    creekdb_connection_query(connection,
        "CREATE NODE TABLE T(id INT64 PRIMARY KEY, name STRING);"
        "CREATE (:T {id: 1, name: 'one'}), (:T {id: 2, name: 'two'});", &result);
    creekdb_query_result_destroy(result);

    creekdb_prepared_statement* statement;
    creekdb_connection_prepare(connection, "MATCH (t:T) WHERE t.id >= $min RETURN t.id, t.name ORDER BY t.id", &statement);
    creekdb_prepared_statement_bind_int64(statement, "min", 2);
    creekdb_connection_execute(connection, statement, &result);
    while (creekdb_query_result_has_next(result)) {
        creekdb_flat_tuple* tuple;
        creekdb_query_result_get_next(result, &tuple);
        char* text = creekdb_flat_tuple_to_string(tuple);
        printf("%s\n", text);
        creekdb_free(text);
        creekdb_flat_tuple_destroy(tuple);
    }
    creekdb_query_result_destroy(result);
    creekdb_prepared_statement_destroy(statement);

    creekdb_connection_query(connection, "RETURN missing", &result);
    char* message = creekdb_query_result_get_error_message(result);
    printf("%s\n", message);
    creekdb_free(message);
    creekdb_query_result_destroy(result);

    creekdb_connection_close(connection);
    creekdb_database_close(database);
    return 0;
}
```

```output
2|two
Binder error: Variable missing is not in scope.
```

### Functions

| Area | Functions |
|---|---|
| Library | `creekdb_get_version`, `creekdb_get_storage_version`, `creekdb_get_min_storage_version`, `creekdb_get_last_error`, `creekdb_free` |
| Logging | `creekdb_set_log_level`, `creekdb_get_log_level`, `creekdb_set_log_callback`, `creekdb_set_issue_ledger_path` |
| Database | `creekdb_default_system_config`, `creekdb_system_config_init`, `creekdb_database_open`, `creekdb_database_close`. `creekdb_system_config` has the fields of `SystemConfig` in snake case. A language that cannot use the inline `creekdb_default_system_config` of the header should call `creekdb_system_config_init` with the size of its struct. |
| Connection | `creekdb_connection_open`, `creekdb_connection_close`, `creekdb_connection_query`, `creekdb_connection_set_query_timeout`, `creekdb_connection_interrupt`, `creekdb_connection_set_progress_callback` (return false from it to cancel), `creekdb_connection_set_restricted`, `creekdb_connection_is_restricted` (restricted mode, as `setRestricted` in C++) |
| Async calls | `creekdb_connection_query_async`, `creekdb_connection_execute_async`, `creekdb_connection_execute_batch_async` give a `creekdb_query_future`: `creekdb_query_future_{wait,get,destroy}` |
| Connection pools | `creekdb_connection_pool_{open,close,acquire,query_async,execute_async,execute_batch_async,interrupt_all,get_size,get_available}`. `creekdb_connection_close` gives an acquired connection back. |
| Prepared statements | `creekdb_connection_prepare`, `creekdb_prepared_statement_is_success`, `creekdb_prepared_statement_get_error_message`, `creekdb_prepared_statement_destroy`, `creekdb_prepared_statement_clear_bindings`, `creekdb_connection_execute` |
| Binding by name, with or without `$` | `creekdb_prepared_statement_bind_{null,bool,int8,int16,int32,int64,uint8,uint16,uint32,uint64,float,double,string,date,timestamp,int128,uint128,timestamp_sec,timestamp_ms,timestamp_ns,timestamp_tz,interval,value}` |
| Batches | `creekdb_prepared_statement_add_batch`, `creekdb_prepared_statement_get_batch_size`, `creekdb_prepared_statement_clear_batch`, `creekdb_connection_execute_batch`. Bind one parameter set, add it, repeat, then execute. Sets that failed on their own: `creekdb_query_result_get_batch_error_count`, `creekdb_query_result_get_batch_error`. |
| Results | `creekdb_query_result_{is_success,get_error_message,get_num_columns,get_num_rows,get_column_name,get_column_type,get_value,get_compile_time_ms,get_execution_time_ms,to_string,destroy}` |
| Row cursor | `creekdb_query_result_has_next`, `creekdb_query_result_get_next`, `creekdb_query_result_reset_iterator`, `creekdb_flat_tuple_{get_num_values,get_value,to_string,destroy}` |
| Several statements | `creekdb_query_result_has_next_query_result`, `creekdb_query_result_get_next_query_result` |
| Arrow, zero copy | `creekdb_query_result_release_arrow_device` (columns stay in GPU memory; the consumer owns them) |
| Client tables | `creekdb_connection_register_arrow` (host), `creekdb_connection_register_table` (GPU), `creekdb_connection_unregister_table` |
| Reading values | `creekdb_value_is_null`, `creekdb_value_get_type_id`, `creekdb_value_get_{type,bool,int8,int16,int32,int64,uint8,uint16,uint32,uint64,int128,uint128,float,double,decimal_string,string,blob,date,timestamp,timestamp_sec,timestamp_ms,timestamp_ns,timestamp_tz,interval,period,internal_id}`, `creekdb_int128_to_string`, `creekdb_uint128_to_string` |
| Nested values | `creekdb_value_get_{child_count,child,field_name,field,union_tag,union_member_name,union_value}` |
| Graph values | `creekdb_node_get_id`, `creekdb_node_get_label`, `creekdb_rel_get_{id,src_id,dst_id,label}`, `creekdb_graph_value_get_{property_count,property_name,property_value}`, `creekdb_path_get_nodes`, `creekdb_path_get_rels` |
| Building values | `creekdb_value_create_{null,bool,int8,int16,int32,int64,uint8,uint16,uint32,uint64,float,double,string,blob,date,timestamp,int128,uint128,timestamp_sec,timestamp_ms,timestamp_ns,timestamp_tz,interval,list,struct}`, `creekdb_value_clone`, `creekdb_value_to_string`, `creekdb_value_destroy` |
| Types | `creekdb_logical_type_{get_id,get_child_type,get_array_size,get_field_count,get_field_name,get_field_type,get_decimal_precision,get_decimal_scale,to_string,destroy}` |

## Python

The package `creekdb` is built in `build/release/tools/python` for the Python of the conda environment; put
that directory on `PYTHONPATH`. A failed statement raises `RuntimeError`.

```python
import datetime

import creekdb

with creekdb.Database("", gpu_memory_limit=1 << 30) as database:
    connection = creekdb.Connection(database)
    connection.execute("CREATE NODE TABLE T(id INT64 PRIMARY KEY, day DATE, tags STRING[])")
    connection.execute("CREATE (:T {id: $id, day: $day, tags: $tags})",
                       {"id": 1, "day": datetime.date(2024, 3, 1), "tags": ["a", "b"]})

    result = connection.execute("MATCH (t:T) RETURN t.id, t.day, t.tags, {x: 1} AS s, NULL AS n")
    print(result.get_column_names())
    for row in result:
        print(row)

    statement = connection.prepare("UNWIND range(1, $n) AS x RETURN x * 2 AS y ORDER BY y")
    batch = connection.execute_batch(statement, [{"n": 2}, {"n": 1}])
    print(batch.get_all())

    statement = connection.prepare("RETURN CAST($s AS INT64) AS v")
    batch = connection.execute_batch(statement, [{"s": "7"}, {"s": "x"}])
    print(batch.get_all(), list(batch.get_batch_errors()))

    array = connection.execute("UNWIND [1, 2, 3] AS x RETURN x * 2 AS y").column_array("y")
    print(len(array), array.shape, array.dtype, array.ptr > 0)

    connection.create_function("shout", lambda s: s.upper() + "!", params_type=[str], return_type=str)
    print(connection.execute("RETURN shout('hi')").get_next()[0])

    try:
        connection.execute("RETURN missing")
    except RuntimeError as error:
        print(error)
    connection.close()
```

```output
['t.id', 't.day', 't.tags', 's', 'n']
[1, datetime.date(2024, 3, 1), ['a', 'b'], {'x': 1}, None]
[[0, 2], [0, 4], [1, 2]]
[[0, 7]] [1]
3 (3,) int64 True
HI!
Binder error: Variable missing is not in scope.
```

### Classes

`Database(path="", gpu_memory_limit=0, host_memory_limit=0, read_only=False, gpu_device=0, ...)` takes
every `SystemConfig` field in snake case. It has `close()` and works as a context manager.

| `Connection(database)` | Purpose |
|---|---|
| `execute(query, parameters=None)` | Runs a string (several statements are allowed) or a `PreparedStatement`, with a dict of parameters. A parameter can be a numpy or torch value, or a frame for `COPY t FROM $df` and `LOAD FROM $df`. Raises on failure. |
| `prepare(query)` | Returns a `PreparedStatement`, which has `is_success()` and `get_error_message()`. |
| `execute_batch(statement, parameter_sets)` | One execution for all sets, with a leading column `q`. |
| `create_function(name, function, params_type=None, return_type=None, default_null_handling=True, deterministic=False)`, `remove_function(name)` | Python UDFs, run on the host. Types are names as in `CAST` or Python types; left out, they come from annotations. |
| `create_cuda_function(name, source, params_type, return_type, entry="")` | A CUDA UDF: `source` is a `__device__` function compiled with NVRTC and run on the GPU (as `createCudaFunction` in C++). Fixed-width types only; `entry` names the function in `source` when it differs from `name`. |
| `register_arrow(name, data)`, `register_table(name, data)`, `unregister_table(name)` | A host record batch (`__arrow_c_array__`) or a device table (`__arrow_c_device_array__`, such as a cuDF table or a `QueryResult`), readable as `LOAD FROM name`. Both are copied. |
| `set_query_timeout(timeout_ms)`, `interrupt()`, `in_transaction()`, `close()` | Control; `in_transaction()` is true between `BEGIN TRANSACTION` and its `COMMIT` / `ROLLBACK`. |

| `QueryResult` | Purpose |
|---|---|
| `get_column_names()`, `get_column_data_types()`, `get_num_tuples()`, `len(result)`, `num_columns` | Shape. |
| `has_next()`, `get_next()`, `reset_iterator()`, iteration | Rows as lists. |
| `get_all()`, `get_value(row, column)` | All rows; one cell. |
| `get_batch_errors()` | After `execute_batch`: the parameter sets that failed on their own, as `{index: message}`. Their rows are absent, and the rows of the others are complete. |
| `column_array(column)` | One column, by name or index, as a `DeviceArray` over its own GPU memory. Numbers, `BOOL`, `DATE`, `TIMESTAMP` and `INTERNAL_ID` have one dimension, and lists of equal length two. NULLs raise `ValueError`. |
| `get_compiling_time()`, `get_execution_time()` | Milliseconds. |
| `has_next_query_result()`, `get_next_query_result()` | The next statement's result. |
| `__arrow_c_device_array__` | The Arrow PyCapsule interface: hands the columns over in GPU memory without a copy, and consumes the result. |

### Values

| Cypher | Python |
|---|---|
| `NULL` | `None` |
| `BOOL`, integers, `FLOAT`, `DOUBLE` | `bool`, `int`, `float`, `float` |
| `DECIMAL`, `UUID` | `decimal.Decimal`, `uuid.UUID` |
| `STRING`, `JSON`, `BLOB` | `str`, `str`, `bytes` |
| `DATE`, `TIMESTAMP` | `datetime.date`, `datetime.datetime` |
| `TIMESTAMP_SEC`, `TIMESTAMP_MS`, `TIMESTAMP_NS` | `datetime.datetime`; nanoseconds round down to microseconds |
| `TIMESTAMP_TZ` | `datetime.datetime` in UTC, with `tzinfo` |
| `INTERVAL` | `datetime.timedelta`; a month counts as 30 days |
| `PERIOD` | `(start, end)`, with `end` None when open |
| `T[]`, `T[n]` | `list` |
| `STRUCT`, `NODE`, `REL`, `PATH` | `dict` |
| `MAP` | `dict`, or a list of pairs if a key isn't hashable |
| `UNION` | The active member's value |
| `INTERNAL_ID` | `{'table': ..., 'offset': ...}` |

`DeviceArray` is a tensor in GPU memory that keeps its buffers alive. It has `ptr` (the device address),
`shape`, `dtype` (needs numpy) and `len()`. `torch.from_dlpack`, `cupy.asarray` and
`pylibcudf.Column.from_arrow` read it without copying.

### Frames and graph objects

These methods need the library they name, and `import creekdb` needs none of them. Python's cuDF and the engine
must share one copy of libcudf, so cuDF, cuGraph and torch work with the conda environment `creekdb-py`
(`CREEKDB_ENV=creekdb-py scripts/build.sh creekdb_python`) or with a wheel or conda package built from this
repository, not with the environment `creekdb`.
`check_single_libraries()` raises if a library is mapped from two files, and `frames.loaded_libraries()`
lists them. [`tools/python/README.md`](../tools/python/README.md) says what is copied and when.

Examples of these are in [`examples/python`](../examples/python), which the test `python.examples` runs. The
tests `python.interop` and `python.graph_export` cover the rest. This page's own test doesn't run them,
because they need that environment.

| `QueryResult` | Purpose |
|---|---|
| `to_cudf()`, `to_torch(column=None, device=None)` | A cuDF frame or a tensor, without a copy. |
| `to_arrow()`, `to_pandas()`, `to_polars()` | A frame on the host, copied once. Also named `get_as_arrow`, `get_as_df` and `get_as_pl`. |
| `to_networkx(source=None, destination=None, directed=True, multigraph=True)`, `to_cugraph(...)`, `to_pyg()` | A graph from the result's `NODE`, `REL` and `PATH` columns, or from the columns named by `source` and `destination`. Also named `get_as_networkx` and `get_as_torch_geometric`. |
| `to_subgraph()` | A `Subgraph` of the result. |

| `Connection` | Purpose |
|---|---|
| `register(name, frame)`, `copy_from(table, frame, **options)` | Makes a pandas, polars, PyArrow or cuDF frame readable as `LOAD FROM name`, or loads it into a table. `frames.is_frame(data)` says whether a value counts as a frame. |
| `subgraph(nodes, edges, parameters=None)` | A `Subgraph` with features, from two queries. |
| `export_graph(name, weight=None)` | A `CsrGraph`: the adjacency of a projected graph, in GPU memory. |

`Subgraph` holds cuDF frames by label in `nodes` and `edges`, and has `to_cugraph`, `to_networkx` and `to_pyg`.

`CsrGraph` has `num_vertices`, `num_edges`, `shares_storage` and `symmetric`, and the `DeviceArray`s `offsets`,
`indices`, `edge_ids`, `node_ids` and `weights`. Its methods are `to_cudf`, `to_torch`, `to_cupy`, `edge_frame`,
`to_pylibcugraph`, `to_cugraph` and `to_pyg(**features)`.

When `shares_storage` is true, `offsets`, `indices` and `edge_ids` are the engine's own topology, not a copy, and
they are for reading only. Neither torch nor CuPy has read-only GPU arrays, so the tensors of `to_torch()`,
`to_cupy()` and `to_pyg()` over them can be written, and an in-place operation on one (`t[0] = 17`, `t += 1`,
`t.sort()`) changes what later queries of the database see. Take a copy first (`t.clone()`, `a.copy()`) before
any in-place operation. Tensors of query results, of `FeatureStore` and of `sample_neighbors` are private copies.

A vertex in NetworkX, in a cuGraph result and in `node_id` of PyG is the packed internal ID, the value of `id(n)`
in a query. `graphs.internal_id(id_dict)` packs the `{'table': ..., 'offset': ...}` form.

### Graph learning: `creekdb.ml`

GNN sampling, features and write-back over the engine's GPU memory, for torch and PyG. Everything here
needs torch and the `creekdb-py` environment; the test `python.ml` covers it.

| Name | Purpose |
|---|---|
| `sample_neighbors(graph, seeds, fanouts, batches=None, replace=False, weighted=False, rng_seed=0)` | Samples neighbours on the GPU from a `CsrGraph` (`export_graph`): `fanouts` per hop (-1 for all), `batches` the minibatch of each seed (numbers from 0, below the number of seeds), `weighted` proportional to the edge weights. Returns a `SampledSubgraph`. The semantics are cuGraph's: prior sources excluded, duplicates removed. |
| `SampledSubgraph` | Torch tensors over the sampler's output. `num_sampled_nodes(b)` and `num_sampled_edges(b)` per level or hop of minibatch `b`, `batch_slice(b)` its node and edge ranges, `to_cugraph_dict()` the sample in the names of cuGraph's sampler output (`majors`, `minors`, `edge_id`, `hop_id`, `batch_id`, `renumber_map` and offsets), `to_pyg(b, **node_features)` a `torch_geometric.data.Data` with `edge_index` in local numbers as `[neighbour, sampler]`, `n_id`, `e_id` and `batch_size`. |
| `FeatureStore(conn, chunk_rows=1 << 20, cache=True)` | Node and rel properties as GPU tensors, and a `torch_geometric.data.FeatureStore` when PyG is installed (group = table, attribute = property, index = row offsets). `num_rows(table)`, `chunks(table, prop, start, stop)` for `chunk_rows` rows at a time, `tensor(table, prop, index=None)`, `get_all_tensor_attrs()`. Tensors are bit-identical to the properties. A cached tensor is kept with the table's data version (`table_version(table)`, from `CALL FEATURE_VERSION`) and read again once the table has changed, whoever wrote; `invalidate(table=None, prop=None)` only frees memory. An offset the table never had is an `IndexError`, a deleted row reads 0. |
| `NeighborLoader(conn, graph, seeds, fanouts, batch_size=512, shuffle=False, drop_last=False, replace=False, weight=None, features=None, prefetch=2, rng_seed=0, **node_features)` | Minibatches for training: the seeds in batches, each sampled on the GPU and joined with features into a `Data`, `prefetch` batches prepared ahead. Iterate it, or give `loader.dataset` (a `SeedDataset`) and `loader.collate` to `torch.utils.data.DataLoader`. One epoch covers every seed once. The graph is exported when the loader is made; cached feature tensors are checked against their tables at the start of every epoch. `close()` (or using the loader in a `with` block) ends iterations that were left before their end: their prefetch threads stop and the prepared batches are freed. |
| `write_back(conn, table, prop, values, index=None, batch_rows=1 << 20, create=True, transaction=True)` | Writes inference results back as a property: row `index[i]` (default `i`) gets `values[i]`, a value or a fixed-length vector per row (stored as `TYPE[k]`), `batch_rows` rows per statement in one transaction (all rows or none; a property it adds is part of it). Inside the caller's open transaction (`conn.in_transaction()`) it joins that transaction and leaves COMMIT / ROLLBACK to the caller; a batch the engine refuses there ends the caller's transaction, as any failed statement does, and the error says so. Returns the number of rows written: offsets of deleted rows or past the table are not counted; an offset given twice, and a rel table with several FROM-TO pairs, are refused. |

In Cypher the same work is done by the table functions `GNN_SAMPLE`, `FEATURE_CHUNK`, `FEATURE_VERSION`, `FASTRP`, `NODE2VEC`,
`LINK_FEATURES`, `LINK_NEGATIVE_SAMPLES`, `NODE_DEGREE_FEATURES`, `CHUNK_TEXT` and `COMMUNITY_SUMMARIES`
(`CALL name(...) RETURN *`); `SHOW_FUNCTIONS()` lists their parameters.

## Other languages

Bindings for Node.js, Java, Rust, Go and Swift are in `tools/bindings/<language>`. They are built on the C API.
`ctest -R '^bindings\.'` builds each one and runs its test; a language whose toolchain is not found (in the conda
environment `creekdb-bind`, or the one `CREEKDB_BIND_ENV` names) is skipped.
