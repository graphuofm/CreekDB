/*
 * creekdb C API: plain C (C99) over the C++ client API (creekdb/creekdb.h).
 *
 * Conventions
 *   - All handles are opaque pointers created by a creekdb_*_open / _create / _get function and
 *     released by the matching creekdb_*_close / _destroy function. Destroying NULL is a no-op.
 *   - Functions that can fail return creekdb_state; on CREEKDB_ERROR, creekdb_get_last_error() describes
 *     the failure (thread-local, valid until the next call on the same thread). Output
 *     parameters are only written on success, except where noted.
 *   - Strings and byte buffers returned through `char**` / `uint8_t**` are allocated by the
 *     library and released with creekdb_free(). Strings passed in are UTF-8 and NUL-terminated.
 *   - Values (creekdb_value) returned by the library are copies owned by the caller.
 *   - A connection must not be used by two threads at the same time; different connections of
 *     one database may run concurrently. creekdb_connection_interrupt and the _async calls may be
 *     called from any thread.
 *   - ABI: enum values are fixed; structs passed by pointer start with `struct_size`, so fields
 *     can only ever be appended.
 */
#ifndef CREEKDB_C_H
#define CREEKDB_C_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "creekdb/version.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define CREEKDB_C_API __attribute__((visibility("default")))
#else
#define CREEKDB_C_API
#endif

/* ------------------------------------------------------------------------------------------------
 * Arrow C data and device interfaces (https://arrow.apache.org/docs/format/CDeviceDataInterface).
 * Defined here with the standard guards so that they coexist with other definitions.
 */
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE
#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4
struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};
struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};
#endif
#ifndef ARROW_C_DEVICE_DATA_INTERFACE
#define ARROW_C_DEVICE_DATA_INTERFACE
typedef int32_t ArrowDeviceType;
#define ARROW_DEVICE_CPU 1
#define ARROW_DEVICE_CUDA 2
#define ARROW_DEVICE_CUDA_HOST 3
#define ARROW_DEVICE_CUDA_MANAGED 13
struct ArrowDeviceArray {
    struct ArrowArray array;
    int64_t device_id;
    ArrowDeviceType device_type;
    void* sync_event;
    int64_t reserved[3];
};
#endif

/* ---------------------------------------------------------------------------------------------- */

typedef enum creekdb_state { CREEKDB_SUCCESS = 0, CREEKDB_ERROR = 1 } creekdb_state;

/* Logical types (guide/07 DT rows). The numbers are part of the ABI. */
typedef enum creekdb_type_id {
    CREEKDB_TYPE_ANY = 0, /* unresolved, e.g. a NULL literal */
    CREEKDB_TYPE_BOOL = 1,
    CREEKDB_TYPE_INT8 = 2,
    CREEKDB_TYPE_INT16 = 3,
    CREEKDB_TYPE_INT32 = 4,
    CREEKDB_TYPE_INT64 = 5,
    CREEKDB_TYPE_UINT8 = 6,
    CREEKDB_TYPE_UINT16 = 7,
    CREEKDB_TYPE_UINT32 = 8,
    CREEKDB_TYPE_UINT64 = 9,
    CREEKDB_TYPE_FLOAT = 10,
    CREEKDB_TYPE_DOUBLE = 11,
    CREEKDB_TYPE_DECIMAL = 12,
    CREEKDB_TYPE_STRING = 13,
    CREEKDB_TYPE_BLOB = 14,
    CREEKDB_TYPE_UUID = 15,
    CREEKDB_TYPE_DATE = 16,        /* days since 1970-01-01 */
    CREEKDB_TYPE_TIMESTAMP = 17,   /* microseconds since 1970-01-01 00:00:00 UTC */
    CREEKDB_TYPE_INTERVAL = 18,    /* months, days, microseconds */
    CREEKDB_TYPE_LIST = 19,
    CREEKDB_TYPE_ARRAY = 20,       /* fixed-size list */
    CREEKDB_TYPE_STRUCT = 21,
    CREEKDB_TYPE_MAP = 22,         /* list of STRUCT(key, value) */
    CREEKDB_TYPE_PERIOD = 23,      /* [start, end) of TIMESTAMP; end INT64_MAX = unbounded */
    CREEKDB_TYPE_INTERNAL_ID = 24, /* table id, offset */
    CREEKDB_TYPE_NODE = 25,        /* fields _ID, _LABEL, then the properties */
    CREEKDB_TYPE_REL = 26,         /* fields _SRC, _DST, _ID, _LABEL, then the properties */
    CREEKDB_TYPE_PATH = 27,        /* fields _NODES (LIST of NODE), _RELS (LIST of REL) */
    CREEKDB_TYPE_INT128 = 28,
    CREEKDB_TYPE_UINT128 = 29,
    CREEKDB_TYPE_UNION = 30,         /* one of the type's members; see creekdb_value_get_union_tag */
    CREEKDB_TYPE_TIMESTAMP_SEC = 31, /* seconds since 1970-01-01 00:00:00 UTC */
    CREEKDB_TYPE_TIMESTAMP_MS = 32,  /* milliseconds */
    CREEKDB_TYPE_TIMESTAMP_NS = 33,  /* nanoseconds */
    CREEKDB_TYPE_TIMESTAMP_TZ = 34,  /* microseconds, UTC */
    CREEKDB_TYPE_JSON = 35           /* a JSON document, read as a string */
} creekdb_type_id;

typedef struct creekdb_database creekdb_database;
typedef struct creekdb_connection creekdb_connection;
typedef struct creekdb_prepared_statement creekdb_prepared_statement;
typedef struct creekdb_query_result creekdb_query_result;
typedef struct creekdb_flat_tuple creekdb_flat_tuple;
typedef struct creekdb_value creekdb_value;
typedef struct creekdb_logical_type creekdb_logical_type;
typedef struct creekdb_query_future creekdb_query_future;
typedef struct creekdb_connection_pool creekdb_connection_pool;

typedef struct creekdb_system_config {
    uint32_t struct_size;       /* set to sizeof(creekdb_system_config) (creekdb_default_system_config does) */
    uint64_t gpu_memory_limit;  /* bytes of device memory; 0 = 80% of what is free at open, less 256 MiB */
    uint64_t host_memory_limit; /* bytes of host cache; 0 = 25% of physical memory */
    bool read_only;
    int32_t gpu_device;         /* CUDA device ordinal */
    /* The rest are read only if struct_size says the caller's struct has them. */
    bool gpu_direct_storage;    /* GM-10; reads go through host buffers at present */
    uint64_t gpu_cache_limit;   /* bytes of column-chunk cache on the GPU; 0 = half of gpu_memory_limit */
    uint32_t segment_size_log2; /* log2 of rows per segment for a new database; 0 = 20 */
    uint64_t max_num_threads;   /* host worker threads, bound of the threads setting; 0 = hardware */
    bool enable_compression;    /* ZSTD for cached column chunks and data segments on disk */
    uint64_t max_db_size;       /* bytes on disk a checkpoint may reach; 0 = no limit */
    bool auto_checkpoint;       /* checkpoint after a commit once the WAL passes checkpoint_threshold */
    uint64_t checkpoint_threshold; /* WAL bytes; 0 = 64 MiB */
    bool force_checkpoint_on_close;
    bool throw_on_wal_replay_failure; /* a corrupt WAL record: fail to open, else stop replaying there */
    bool enable_checksums;      /* write and check WAL checksums */
    uint32_t thread_qos;        /* macOS QoS class of host threads; 0 = default; ignored elsewhere */
    bool upgrade_storage;       /* open an older storage format for writing by upgrading it in place; cannot be undone */
} creekdb_system_config;

/* Where a statement has got to; see creekdb_connection_set_progress_callback. */
typedef struct creekdb_query_progress {
    uint32_t struct_size;        /* the library's sizeof(creekdb_query_progress); check before reading later fields */
    uint64_t operators_finished; /* operators of the plan that have produced all their rows */
    uint64_t operators_total;    /* 0 for statements without a plan (COPY reports only elapsed_ms) */
    uint64_t rows_produced;      /* rows handed on so far, summed over all operators */
    double elapsed_ms;
} creekdb_query_progress;

/* Return false to cancel the statement, which then ends like one that was interrupted. */
typedef bool (*creekdb_progress_callback)(const creekdb_query_progress* progress, void* user_data);

typedef enum creekdb_log_level {
    CREEKDB_LOG_TRACE = 0,
    CREEKDB_LOG_DEBUG = 1,
    CREEKDB_LOG_INFO = 2,
    CREEKDB_LOG_WARN = 3,
    CREEKDB_LOG_ERROR = 4,
    CREEKDB_LOG_OFF = 5
} creekdb_log_level;

/* Called from any engine thread, never for two messages at once. */
typedef void (*creekdb_log_callback)(creekdb_log_level level, const char* component, const char* message, void* user_data);

typedef struct creekdb_interval {
    int32_t months;
    int32_t days;
    int64_t micros;
} creekdb_interval;

/* 128-bit integers as two 64-bit halves: value = high * 2^64 + low. */
typedef struct creekdb_int128 {
    uint64_t low;
    int64_t high;
} creekdb_int128;

typedef struct creekdb_uint128 {
    uint64_t low;
    uint64_t high;
} creekdb_uint128;

typedef struct creekdb_internal_id {
    uint64_t table_id;
    uint64_t offset;
} creekdb_internal_id;

/* ------------------------------------------------------------------------------------------------
 * Library
 */
CREEKDB_C_API const char* creekdb_get_version(void);
/* The storage format this library writes, and the oldest one it opens. A database of an older format
 * in that range is upgraded when opened for writing and read as it is when opened read-only. */
CREEKDB_C_API uint32_t creekdb_get_storage_version(void);
CREEKDB_C_API uint32_t creekdb_get_min_storage_version(void);
/* The message of the last failing call on this thread ("" if none). Owned by the library. */
CREEKDB_C_API const char* creekdb_get_last_error(void);
CREEKDB_C_API void creekdb_free(void* pointer);

/* Logging and the issue ledger; they belong to the process. The default level is CREEKDB_LOG_WARN, or
 * the environment variable CREEKDB_LOG_LEVEL. Messages go to stderr unless a callback is set (NULL
 * restores stderr). The issue ledger is read with CALL SHOW_ISSUES() RETURN *; set_issue_ledger_path
 * also appends issues to a file as JSON lines (NULL or "": CREEKDB_ISSUE_LEDGER if set, else no file).
 * The log callback is called from any thread of the library, several at a time, without a lock held:
 * it may call creekdb_set_log_callback, and a call that began before the callback was replaced may
 * still be running afterwards, so keep user_data alive until no thread can be inside it. */
CREEKDB_C_API void creekdb_set_log_level(creekdb_log_level level);
CREEKDB_C_API creekdb_log_level creekdb_get_log_level(void);
CREEKDB_C_API void creekdb_set_log_callback(creekdb_log_callback callback, void* user_data);
CREEKDB_C_API void creekdb_set_issue_ledger_path(const char* path);

/* ------------------------------------------------------------------------------------------------
 * Database and connection
 */
/* Fills the struct with the defaults, as far as struct_size says it reaches: the caller's sizeof, so
 * that a program built when the struct was smaller is safe with a later library. */
CREEKDB_C_API void creekdb_system_config_init(creekdb_system_config* config, uint32_t struct_size);
/* Inline, so that the program's own sizeof is used. The library also exports a function of this name
 * for languages that call it without this header (Rust). Its result keeps the first layout of the struct,
 * 104 bytes, up to thread_qos, whatever fields come later. They should prefer creekdb_system_config_init. */
#ifndef CREEKDB_C_API_IMPLEMENTATION
static inline creekdb_system_config creekdb_default_system_config(void) {
    creekdb_system_config config;
    creekdb_system_config_init(&config, (uint32_t)sizeof(config));
    return config;
}
#endif
/* path: a database directory; NULL, "" or ":memory:" opens an in-memory database. config may be
 * NULL (defaults). On failure *out_error (if not NULL) receives the message; free it. */
CREEKDB_C_API creekdb_state creekdb_database_open(const char* path, const creekdb_system_config* config,
    creekdb_database** out_database, char** out_error);
/* Close every connection of a database before closing it. */
CREEKDB_C_API void creekdb_database_close(creekdb_database* database);

CREEKDB_C_API creekdb_state creekdb_connection_open(creekdb_database* database, creekdb_connection** out_connection);
CREEKDB_C_API void creekdb_connection_close(creekdb_connection* connection);
/* Runs one or more ';'-separated statements. *out_result is set whenever the call got as far as
 * running the query, also when the query failed (CREEKDB_ERROR): read the message with
 * creekdb_query_result_get_error_message, then destroy the result. With several statements the
 * result is the first one's; see creekdb_query_result_get_next_query_result. */
CREEKDB_C_API creekdb_state creekdb_connection_query(creekdb_connection* connection, const char* query,
    creekdb_query_result** out_result);
CREEKDB_C_API void creekdb_connection_set_query_timeout(creekdb_connection* connection, uint64_t timeout_ms);
CREEKDB_C_API void creekdb_connection_interrupt(creekdb_connection* connection);
/* Restricted mode, for queries written by someone the host does not fully trust (e.g. database roles
 * of a server that embeds creekdb). After the call only read-only queries over this database run on the
 * connection: MATCH / UNWIND / WITH / RETURN, built-in functions without side effects, and the table
 * functions marked safe (graph algorithms over projected graphs, catalog listings such as SHOW_TABLES).
 * Everything else fails before it is bound, with a "Restricted connection: ..." error: CREATE / MERGE /
 * SET / DELETE / REMOVE, DDL, COPY FROM / TO, LOAD FROM, EXPORT / IMPORT DATABASE, INSTALL / LOAD
 * EXTENSION, ATTACH / DETACH / USE, CALL setting = value, BEGIN / COMMIT / CHECKPOINT, other table
 * functions (file readers, SQL_QUERY, PROJECT_GRAPH ...), qualified function names, CREATE_EMBEDDING,
 * NEXTVAL, SETSEED and user-defined functions. EXPLAIN / PROFILE of an allowed query run. Statements and
 * table functions are an allow-list; scalar functions a deny-list (src/main/restricted.h). One way: it
 * cannot be switched off, also not by a session reset; prepared statements are checked again when they
 * run. Fails (CREEKDB_ERROR) while an explicit transaction is open on the connection. The host's own calls
 * on the connection (creekdb_connection_register_arrow, creekdb_connection_set_query_timeout ...) are not
 * affected. */
CREEKDB_C_API creekdb_state creekdb_connection_set_restricted(creekdb_connection* connection);
CREEKDB_C_API bool creekdb_connection_is_restricted(const creekdb_connection* connection);
/* Called while a statement of this connection runs: each time an operator finishes and otherwise at
 * most every 50 ms, and once more when the plan is done. Calls are never concurrent, but may come
 * from any thread working for the statement. NULL removes the callback; removing or replacing it
 * from inside the callback ends the calls of the running statement. Return false to cancel. Do not
 * call other functions of the connection from the callback: one that arrives on a worker thread
 * would wait for the statement that is waiting for it. */
CREEKDB_C_API void creekdb_connection_set_progress_callback(creekdb_connection* connection,
    creekdb_progress_callback callback, void* user_data);

/* ------------------------------------------------------------------------------------------------
 * Prepared statements. Parameters ($name in the query) are bound by name, with or without '$'.
 * For cross-query batching, bind one parameter set, add it with creekdb_prepared_statement_add_batch,
 * repeat, then call creekdb_connection_execute_batch: one execution for all sets, against one
 * snapshot; the result has a leading INT64 column "q" with the index of each row's set.
 */
/* *out_statement is set also when preparing failed (CREEKDB_ERROR); read its error message. */
CREEKDB_C_API creekdb_state creekdb_connection_prepare(creekdb_connection* connection, const char* query,
    creekdb_prepared_statement** out_statement);
CREEKDB_C_API bool creekdb_prepared_statement_is_success(const creekdb_prepared_statement* statement);
CREEKDB_C_API char* creekdb_prepared_statement_get_error_message(const creekdb_prepared_statement* statement);
CREEKDB_C_API void creekdb_prepared_statement_destroy(creekdb_prepared_statement* statement);

CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_null(creekdb_prepared_statement* s, const char* name);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_bool(creekdb_prepared_statement* s, const char* name, bool value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_int8(creekdb_prepared_statement* s, const char* name, int8_t value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_int16(creekdb_prepared_statement* s, const char* name, int16_t value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_int32(creekdb_prepared_statement* s, const char* name, int32_t value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_int64(creekdb_prepared_statement* s, const char* name, int64_t value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_uint8(creekdb_prepared_statement* s, const char* name, uint8_t value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_uint16(creekdb_prepared_statement* s, const char* name, uint16_t value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_uint32(creekdb_prepared_statement* s, const char* name, uint32_t value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_uint64(creekdb_prepared_statement* s, const char* name, uint64_t value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_float(creekdb_prepared_statement* s, const char* name, float value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_double(creekdb_prepared_statement* s, const char* name, double value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_string(creekdb_prepared_statement* s, const char* name, const char* value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_date(creekdb_prepared_statement* s, const char* name, int32_t days);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_timestamp(creekdb_prepared_statement* s, const char* name, int64_t micros);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_int128(creekdb_prepared_statement* s, const char* name, creekdb_int128 value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_uint128(creekdb_prepared_statement* s, const char* name, creekdb_uint128 value);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_timestamp_sec(creekdb_prepared_statement* s, const char* name, int64_t seconds);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_timestamp_ms(creekdb_prepared_statement* s, const char* name, int64_t millis);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_timestamp_ns(creekdb_prepared_statement* s, const char* name, int64_t nanos);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_timestamp_tz(creekdb_prepared_statement* s, const char* name, int64_t micros);
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_interval(creekdb_prepared_statement* s, const char* name, creekdb_interval value);
/* Binds a copy of any value (lists, structs, ...). */
CREEKDB_C_API creekdb_state creekdb_prepared_statement_bind_value(creekdb_prepared_statement* s, const char* name, const creekdb_value* value);
CREEKDB_C_API void creekdb_prepared_statement_clear_bindings(creekdb_prepared_statement* s);
/* Moves the current bindings into the batch (and clears them). */
CREEKDB_C_API creekdb_state creekdb_prepared_statement_add_batch(creekdb_prepared_statement* s);
CREEKDB_C_API uint64_t creekdb_prepared_statement_get_batch_size(const creekdb_prepared_statement* s);
CREEKDB_C_API void creekdb_prepared_statement_clear_batch(creekdb_prepared_statement* s);

/* Executes with the current bindings. *out_result is set as for creekdb_connection_query. */
CREEKDB_C_API creekdb_state creekdb_connection_execute(creekdb_connection* connection,
    creekdb_prepared_statement* statement, creekdb_query_result** out_result);
/* Executes once for every parameter set added with creekdb_prepared_statement_add_batch. */
CREEKDB_C_API creekdb_state creekdb_connection_execute_batch(creekdb_connection* connection,
    creekdb_prepared_statement* statement, creekdb_query_result** out_result);

/* ------------------------------------------------------------------------------------------------
 * Async calls and connection pools. An async call runs on the connection's own thread, in the order
 * of the calls, and *out_future receives its handle. Errors of the statement arrive in the result, as
 * in the synchronous calls. The prepared statement must stay alive until the future is ready; its
 * bindings or batch are copied by the call. A statement canceled with creekdb_connection_interrupt
 * while it waits ends with the same error as one interrupted while it runs.
 */
CREEKDB_C_API creekdb_state creekdb_connection_query_async(creekdb_connection* connection, const char* query,
    creekdb_query_future** out_future);
CREEKDB_C_API creekdb_state creekdb_connection_execute_async(creekdb_connection* connection,
    creekdb_prepared_statement* statement, creekdb_query_future** out_future);
CREEKDB_C_API creekdb_state creekdb_connection_execute_batch_async(creekdb_connection* connection,
    creekdb_prepared_statement* statement, creekdb_query_future** out_future);
/* Waits up to timeout_ms; true when the result is ready. UINT64_MAX waits for as long as it takes. */
CREEKDB_C_API bool creekdb_query_future_wait(creekdb_query_future* future, uint64_t timeout_ms);
/* Waits for the result, which can be taken once. Returns as creekdb_connection_query does. */
CREEKDB_C_API creekdb_state creekdb_query_future_get(creekdb_query_future* future, creekdb_query_result** out_result);
/* Does not wait; a statement still running goes on, its result is dropped. */
CREEKDB_C_API void creekdb_query_future_destroy(creekdb_query_future* future);

/* A fixed number of connections shared by the threads of a program. A connection goes back in the
 * state of a new one: an open transaction is rolled back, settings and client tables are gone. Close
 * the pool and every acquired connection before closing the database. */
CREEKDB_C_API creekdb_state creekdb_connection_pool_open(creekdb_database* database, uint64_t size,
    creekdb_connection_pool** out_pool);
/* Fails the calls waiting for a connection and interrupts the running ones, then waits for them. */
CREEKDB_C_API void creekdb_connection_pool_close(creekdb_connection_pool* pool);
/* Waits up to timeout_ms for a free connection (UINT64_MAX: as long as it takes); CREEKDB_ERROR when
 * none came free. creekdb_connection_close gives it back. */
CREEKDB_C_API creekdb_state creekdb_connection_pool_acquire(creekdb_connection_pool* pool, uint64_t timeout_ms,
    creekdb_connection** out_connection);
/* Runs on the next free connection. */
CREEKDB_C_API creekdb_state creekdb_connection_pool_query_async(creekdb_connection_pool* pool, const char* query,
    creekdb_query_future** out_future);
CREEKDB_C_API creekdb_state creekdb_connection_pool_execute_async(creekdb_connection_pool* pool,
    creekdb_prepared_statement* statement, creekdb_query_future** out_future);
CREEKDB_C_API creekdb_state creekdb_connection_pool_execute_batch_async(creekdb_connection_pool* pool,
    creekdb_prepared_statement* statement, creekdb_query_future** out_future);
/* Fails the async calls waiting for a connection and interrupts all running statements. */
CREEKDB_C_API void creekdb_connection_pool_interrupt_all(creekdb_connection_pool* pool);
CREEKDB_C_API uint64_t creekdb_connection_pool_get_size(const creekdb_connection_pool* pool);
CREEKDB_C_API uint64_t creekdb_connection_pool_get_available(const creekdb_connection_pool* pool);

/* ------------------------------------------------------------------------------------------------
 * Query results
 */
CREEKDB_C_API bool creekdb_query_result_is_success(const creekdb_query_result* result);
CREEKDB_C_API char* creekdb_query_result_get_error_message(const creekdb_query_result* result);
CREEKDB_C_API uint64_t creekdb_query_result_get_num_columns(const creekdb_query_result* result);
CREEKDB_C_API uint64_t creekdb_query_result_get_num_rows(const creekdb_query_result* result);
CREEKDB_C_API creekdb_state creekdb_query_result_get_column_name(const creekdb_query_result* result,
    uint64_t column, char** out_name);
CREEKDB_C_API creekdb_state creekdb_query_result_get_column_type(const creekdb_query_result* result,
    uint64_t column, creekdb_logical_type** out_type);
/* Random access to one cell (the result is copied to the host on first use). */
CREEKDB_C_API creekdb_state creekdb_query_result_get_value(const creekdb_query_result* result, uint64_t row,
    uint64_t column, creekdb_value** out_value);
CREEKDB_C_API double creekdb_query_result_get_compile_time_ms(const creekdb_query_result* result);
CREEKDB_C_API double creekdb_query_result_get_execution_time_ms(const creekdb_query_result* result);
/* Rows separated by '\n', columns by '|'. */
CREEKDB_C_API char* creekdb_query_result_to_string(const creekdb_query_result* result);

/* Row cursor. */
CREEKDB_C_API bool creekdb_query_result_has_next(const creekdb_query_result* result);
CREEKDB_C_API creekdb_state creekdb_query_result_get_next(creekdb_query_result* result, creekdb_flat_tuple** out_tuple);
CREEKDB_C_API void creekdb_query_result_reset_iterator(creekdb_query_result* result);
CREEKDB_C_API uint64_t creekdb_flat_tuple_get_num_values(const creekdb_flat_tuple* tuple);
CREEKDB_C_API creekdb_state creekdb_flat_tuple_get_value(const creekdb_flat_tuple* tuple, uint64_t column,
    creekdb_value** out_value);
CREEKDB_C_API char* creekdb_flat_tuple_to_string(const creekdb_flat_tuple* tuple);
CREEKDB_C_API void creekdb_flat_tuple_destroy(creekdb_flat_tuple* tuple);

/* creekdb_connection_execute_batch: the parameter sets that failed on their own. Their rows are absent,
 * the rows of the other sets are complete. When every set failed the result is a failure as well.
 * get_batch_error gives the i-th failure (0 <= i < count): the index of the set and the message
 * (free it). */
CREEKDB_C_API uint64_t creekdb_query_result_get_batch_error_count(const creekdb_query_result* result);
CREEKDB_C_API creekdb_state creekdb_query_result_get_batch_error(const creekdb_query_result* result, uint64_t index,
    uint64_t* out_set, char** out_message);

/* Several statements in one query: the result of the next one. The returned handle is
 * independent (destroy it separately) and stays valid after the first is destroyed. */
CREEKDB_C_API bool creekdb_query_result_has_next_query_result(const creekdb_query_result* result);
CREEKDB_C_API creekdb_state creekdb_query_result_get_next_query_result(const creekdb_query_result* result,
    creekdb_query_result** out_result);

/* Hands the result to an Arrow consumer (e.g. cuDF) without copying: the columns stay in device
 * memory, out_array->device_type is ARROW_DEVICE_CUDA and the consumer owns them and must call
 * the release callbacks of both structs. Values can no longer be read from the result afterwards.
 * Column names come from the result; nested types follow the layout of src/common/cudf_types.h. */
CREEKDB_C_API creekdb_state creekdb_query_result_release_arrow_device(creekdb_query_result* result,
    struct ArrowSchema* out_schema, struct ArrowDeviceArray* out_array);

/* Client tables: LOAD FROM name and COPY t FROM name read them, on this connection only. Replacing
 * a name is allowed. In both calls the caller keeps ownership of the Arrow structs and may release
 * them when the call returns: the columns are copied.
 * register_arrow takes a record batch (a struct array) on the host and copies it to the GPU;
 * register_table takes one in device memory (ARROW_DEVICE_CUDA, as cuDF and
 * creekdb_query_result_release_arrow_device give it) and copies it within device memory.
 * Unregistering a name that is not registered is an error. */
CREEKDB_C_API creekdb_state creekdb_connection_register_arrow(creekdb_connection* connection, const char* name,
    const struct ArrowSchema* schema, const struct ArrowArray* array);
CREEKDB_C_API creekdb_state creekdb_connection_register_table(creekdb_connection* connection, const char* name,
    const struct ArrowSchema* schema, const struct ArrowDeviceArray* array);
CREEKDB_C_API creekdb_state creekdb_connection_unregister_table(creekdb_connection* connection, const char* name);

CREEKDB_C_API void creekdb_query_result_destroy(creekdb_query_result* result);

/* ------------------------------------------------------------------------------------------------
 * Values. Getters fail (CREEKDB_ERROR) on NULL values and on a type that does not match; the
 * integer getters accept any integer type whose value fits.
 */
CREEKDB_C_API bool creekdb_value_is_null(const creekdb_value* value);
CREEKDB_C_API creekdb_type_id creekdb_value_get_type_id(const creekdb_value* value);
CREEKDB_C_API creekdb_state creekdb_value_get_type(const creekdb_value* value, creekdb_logical_type** out_type);

CREEKDB_C_API creekdb_state creekdb_value_get_bool(const creekdb_value* value, bool* out);
CREEKDB_C_API creekdb_state creekdb_value_get_int8(const creekdb_value* value, int8_t* out);
CREEKDB_C_API creekdb_state creekdb_value_get_int16(const creekdb_value* value, int16_t* out);
CREEKDB_C_API creekdb_state creekdb_value_get_int32(const creekdb_value* value, int32_t* out);
CREEKDB_C_API creekdb_state creekdb_value_get_int64(const creekdb_value* value, int64_t* out);
CREEKDB_C_API creekdb_state creekdb_value_get_uint8(const creekdb_value* value, uint8_t* out);
CREEKDB_C_API creekdb_state creekdb_value_get_uint16(const creekdb_value* value, uint16_t* out);
CREEKDB_C_API creekdb_state creekdb_value_get_uint32(const creekdb_value* value, uint32_t* out);
CREEKDB_C_API creekdb_state creekdb_value_get_uint64(const creekdb_value* value, uint64_t* out);
CREEKDB_C_API creekdb_state creekdb_value_get_int128(const creekdb_value* value, creekdb_int128* out);
CREEKDB_C_API creekdb_state creekdb_value_get_uint128(const creekdb_value* value, creekdb_uint128* out);
/* Decimal text of a 128-bit integer (free with creekdb_free). */
CREEKDB_C_API char* creekdb_int128_to_string(creekdb_int128 value);
CREEKDB_C_API char* creekdb_uint128_to_string(creekdb_uint128 value);
/* FLOAT and DOUBLE; get_double also converts integers and DECIMAL. */
CREEKDB_C_API creekdb_state creekdb_value_get_float(const creekdb_value* value, float* out);
CREEKDB_C_API creekdb_state creekdb_value_get_double(const creekdb_value* value, double* out);
/* DECIMAL as exact text, e.g. "-12.50". */
CREEKDB_C_API creekdb_state creekdb_value_get_decimal_string(const creekdb_value* value, char** out);
/* STRING and UUID (canonical text). */
CREEKDB_C_API creekdb_state creekdb_value_get_string(const creekdb_value* value, char** out);
/* BLOB bytes (also STRING); *out_data is NUL-terminated for convenience, *out_size excludes it. */
CREEKDB_C_API creekdb_state creekdb_value_get_blob(const creekdb_value* value, uint8_t** out_data, uint64_t* out_size);
CREEKDB_C_API creekdb_state creekdb_value_get_date(const creekdb_value* value, int32_t* out_days);
/* Timestamps: each getter accepts all timestamp types (TIMESTAMP, TIMESTAMP_SEC / MS / NS / TZ)
 * and converts to its unit, rounding down; CREEKDB_ERROR when the result does not fit. */
CREEKDB_C_API creekdb_state creekdb_value_get_timestamp(const creekdb_value* value, int64_t* out_micros);
CREEKDB_C_API creekdb_state creekdb_value_get_timestamp_sec(const creekdb_value* value, int64_t* out_seconds);
CREEKDB_C_API creekdb_state creekdb_value_get_timestamp_ms(const creekdb_value* value, int64_t* out_millis);
CREEKDB_C_API creekdb_state creekdb_value_get_timestamp_ns(const creekdb_value* value, int64_t* out_nanos);
CREEKDB_C_API creekdb_state creekdb_value_get_timestamp_tz(const creekdb_value* value, int64_t* out_micros);
CREEKDB_C_API creekdb_state creekdb_value_get_interval(const creekdb_value* value, creekdb_interval* out);
/* PERIOD: [start, end) in microseconds; end = INT64_MAX when unbounded. */
CREEKDB_C_API creekdb_state creekdb_value_get_period(const creekdb_value* value, int64_t* out_start, int64_t* out_end);
CREEKDB_C_API creekdb_state creekdb_value_get_internal_id(const creekdb_value* value, creekdb_internal_id* out);

/* UNION: the index of the active member among the type's members (see
 * creekdb_logical_type_get_field_name), its name, and its value. */
CREEKDB_C_API creekdb_state creekdb_value_get_union_tag(const creekdb_value* value, uint64_t* out_index);
CREEKDB_C_API creekdb_state creekdb_value_get_union_member_name(const creekdb_value* value, char** out);
CREEKDB_C_API creekdb_state creekdb_value_get_union_value(const creekdb_value* value, creekdb_value** out);

/* Nested values: elements of LIST / ARRAY, entries of MAP (each a STRUCT(key, value)), fields of
 * STRUCT / NODE / REL / PATH, the parts of INTERVAL (months, days, micros) and PERIOD
 * (start, end), and of UNION the UINT8 tag followed by one value per member. */
CREEKDB_C_API uint64_t creekdb_value_get_child_count(const creekdb_value* value);
CREEKDB_C_API creekdb_state creekdb_value_get_child(const creekdb_value* value, uint64_t index, creekdb_value** out);
/* Field names of STRUCT / NODE / REL / PATH. */
CREEKDB_C_API creekdb_state creekdb_value_get_field_name(const creekdb_value* value, uint64_t index, char** out);
CREEKDB_C_API creekdb_state creekdb_value_get_field(const creekdb_value* value, const char* name, creekdb_value** out);

/* Graph values. Properties are the fields after the system fields (see creekdb_type_id). */
CREEKDB_C_API creekdb_state creekdb_node_get_id(const creekdb_value* node, creekdb_internal_id* out);
CREEKDB_C_API creekdb_state creekdb_node_get_label(const creekdb_value* node, char** out);
CREEKDB_C_API creekdb_state creekdb_rel_get_id(const creekdb_value* rel, creekdb_internal_id* out);
CREEKDB_C_API creekdb_state creekdb_rel_get_src_id(const creekdb_value* rel, creekdb_internal_id* out);
CREEKDB_C_API creekdb_state creekdb_rel_get_dst_id(const creekdb_value* rel, creekdb_internal_id* out);
CREEKDB_C_API creekdb_state creekdb_rel_get_label(const creekdb_value* rel, char** out);
/* NODE and REL: number of properties, and the i-th property's name and value. */
CREEKDB_C_API uint64_t creekdb_graph_value_get_property_count(const creekdb_value* value);
CREEKDB_C_API creekdb_state creekdb_graph_value_get_property_name(const creekdb_value* value, uint64_t index, char** out);
CREEKDB_C_API creekdb_state creekdb_graph_value_get_property_value(const creekdb_value* value, uint64_t index, creekdb_value** out);
/* PATH: LIST of NODE and LIST of REL. */
CREEKDB_C_API creekdb_state creekdb_path_get_nodes(const creekdb_value* path, creekdb_value** out_list);
CREEKDB_C_API creekdb_state creekdb_path_get_rels(const creekdb_value* path, creekdb_value** out_list);

CREEKDB_C_API char* creekdb_value_to_string(const creekdb_value* value);
CREEKDB_C_API creekdb_value* creekdb_value_clone(const creekdb_value* value);
CREEKDB_C_API void creekdb_value_destroy(creekdb_value* value);

/* Values built by the caller, e.g. for creekdb_prepared_statement_bind_value. */
CREEKDB_C_API creekdb_value* creekdb_value_create_null(void);
CREEKDB_C_API creekdb_value* creekdb_value_create_bool(bool v);
CREEKDB_C_API creekdb_value* creekdb_value_create_int8(int8_t v);
CREEKDB_C_API creekdb_value* creekdb_value_create_int16(int16_t v);
CREEKDB_C_API creekdb_value* creekdb_value_create_int32(int32_t v);
CREEKDB_C_API creekdb_value* creekdb_value_create_int64(int64_t v);
CREEKDB_C_API creekdb_value* creekdb_value_create_uint8(uint8_t v);
CREEKDB_C_API creekdb_value* creekdb_value_create_uint16(uint16_t v);
CREEKDB_C_API creekdb_value* creekdb_value_create_uint32(uint32_t v);
CREEKDB_C_API creekdb_value* creekdb_value_create_uint64(uint64_t v);
CREEKDB_C_API creekdb_value* creekdb_value_create_float(float v);
CREEKDB_C_API creekdb_value* creekdb_value_create_double(double v);
CREEKDB_C_API creekdb_value* creekdb_value_create_string(const char* v);
CREEKDB_C_API creekdb_value* creekdb_value_create_blob(const uint8_t* data, uint64_t size);
CREEKDB_C_API creekdb_value* creekdb_value_create_date(int32_t days);
CREEKDB_C_API creekdb_value* creekdb_value_create_timestamp(int64_t micros);
CREEKDB_C_API creekdb_value* creekdb_value_create_int128(creekdb_int128 v);
CREEKDB_C_API creekdb_value* creekdb_value_create_uint128(creekdb_uint128 v);
CREEKDB_C_API creekdb_value* creekdb_value_create_timestamp_sec(int64_t seconds);
CREEKDB_C_API creekdb_value* creekdb_value_create_timestamp_ms(int64_t millis);
CREEKDB_C_API creekdb_value* creekdb_value_create_timestamp_ns(int64_t nanos);
CREEKDB_C_API creekdb_value* creekdb_value_create_timestamp_tz(int64_t micros);
CREEKDB_C_API creekdb_value* creekdb_value_create_interval(creekdb_interval v);
/* A LIST of copies of the elements; all non-NULL elements must have the same type (NULL on
 * mismatch, see creekdb_get_last_error). */
CREEKDB_C_API creekdb_value* creekdb_value_create_list(const creekdb_value* const* elements, uint64_t count);
/* A STRUCT with the given field names and copies of the values. */
CREEKDB_C_API creekdb_value* creekdb_value_create_struct(const char* const* names,
    const creekdb_value* const* values, uint64_t count);

/* ------------------------------------------------------------------------------------------------
 * Logical types
 */
CREEKDB_C_API creekdb_type_id creekdb_logical_type_get_id(const creekdb_logical_type* type);
/* LIST / ARRAY: the element type; MAP: STRUCT(key, value). */
CREEKDB_C_API creekdb_state creekdb_logical_type_get_child_type(const creekdb_logical_type* type,
    creekdb_logical_type** out);
CREEKDB_C_API uint64_t creekdb_logical_type_get_array_size(const creekdb_logical_type* type);
/* STRUCT / NODE / REL / PATH fields; UNION members. */
CREEKDB_C_API uint64_t creekdb_logical_type_get_field_count(const creekdb_logical_type* type);
CREEKDB_C_API creekdb_state creekdb_logical_type_get_field_name(const creekdb_logical_type* type,
    uint64_t index, char** out);
CREEKDB_C_API creekdb_state creekdb_logical_type_get_field_type(const creekdb_logical_type* type,
    uint64_t index, creekdb_logical_type** out);
CREEKDB_C_API uint8_t creekdb_logical_type_get_decimal_precision(const creekdb_logical_type* type);
CREEKDB_C_API uint8_t creekdb_logical_type_get_decimal_scale(const creekdb_logical_type* type);
CREEKDB_C_API char* creekdb_logical_type_to_string(const creekdb_logical_type* type);
CREEKDB_C_API void creekdb_logical_type_destroy(creekdb_logical_type* type);

#ifdef __cplusplus
}
#endif

#endif /* CREEKDB_C_H */
