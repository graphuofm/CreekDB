// The C API (include/creekdb/creekdb_c.h) over the C++ client API. No exception crosses the boundary:
// every entry point catches and turns failures into CREEKDB_ERROR + creekdb_get_last_error().
#define CREEKDB_C_API_IMPLEMENTATION
#include "creekdb/creekdb_c.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "c_api/arrow_export.h"
#include "extension/arrow_import.h"
#include "c_api/c_api_handles.h"
#include "common/log.h"
#include "creekdb/diagnostics.h"
#include "creekdb/creekdb.h"
#include "creekdb/version.h"

// A-11: connections and pools share the database, so closing the handle first keeps it open until
// the last of them is closed, and their calls stay defined.
struct creekdb_database {
    std::shared_ptr<creekdb::Database> database;
};

struct creekdb_connection {
    std::shared_ptr<creekdb::Database> database;    // first member: destroyed after the connection
    std::unique_ptr<creekdb::Connection> owned;     // from creekdb_connection_open
    creekdb::ConnectionPool::Lease lease;           // or from a pool
    creekdb::Connection* connection = nullptr;      // which of the two
};

struct creekdb_query_future {
    std::future<std::unique_ptr<creekdb::QueryResult>> future;
};

struct creekdb_connection_pool {
    std::shared_ptr<creekdb::Database> database;    // first member: destroyed after the pool
    std::unique_ptr<creekdb::ConnectionPool> pool;
};

struct creekdb_prepared_statement {
    std::unique_ptr<creekdb::PreparedStatement> statement;
    creekdb::Parameters bindings;
    std::vector<creekdb::Parameters> batch;
};

struct creekdb_query_result {
    std::shared_ptr<creekdb::QueryResult> root; // owns the chain of results of one query call
    creekdb::QueryResult* result = nullptr;     // this statement's result (root or a later one)
    uint64_t cursor = 0;
};

struct creekdb_flat_tuple {
    std::vector<creekdb::Value> values;
};


namespace {

using creekdb::LogicalType;
using creekdb::TypeID;
using creekdb::Value;

thread_local std::string lastError;

creekdb_state fail(std::string message) {
    lastError = std::move(message);
    return CREEKDB_ERROR;
}

creekdb_state ok() {
    return CREEKDB_SUCCESS;
}

// Runs f, turning exceptions into CREEKDB_ERROR.
template <typename F> creekdb_state guarded(F&& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        return fail(e.what());
    } catch (...) {
        return fail("unknown error");
    }
}

char* copyString(const std::string& s) {
    auto* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (out == nullptr) {
        throw std::bad_alloc();
    }
    std::memcpy(out, s.data(), s.size());
    out[s.size()] = '\0';
    return out;
}

bool checkOut(const void* pointer, const char* what) {
    if (pointer == nullptr) {
        lastError = std::string(what) + " is NULL";
        return false;
    }
    return true;
}

creekdb_type_id typeIdOf(TypeID id) {
    switch (id) {
    case TypeID::ANY: return CREEKDB_TYPE_ANY;
    case TypeID::BOOL: return CREEKDB_TYPE_BOOL;
    case TypeID::INT8: return CREEKDB_TYPE_INT8;
    case TypeID::INT16: return CREEKDB_TYPE_INT16;
    case TypeID::INT32: return CREEKDB_TYPE_INT32;
    case TypeID::INT64: return CREEKDB_TYPE_INT64;
    case TypeID::UINT8: return CREEKDB_TYPE_UINT8;
    case TypeID::UINT16: return CREEKDB_TYPE_UINT16;
    case TypeID::UINT32: return CREEKDB_TYPE_UINT32;
    case TypeID::UINT64: return CREEKDB_TYPE_UINT64;
    case TypeID::FLOAT: return CREEKDB_TYPE_FLOAT;
    case TypeID::DOUBLE: return CREEKDB_TYPE_DOUBLE;
    case TypeID::DECIMAL: return CREEKDB_TYPE_DECIMAL;
    case TypeID::STRING: return CREEKDB_TYPE_STRING;
    case TypeID::BLOB: return CREEKDB_TYPE_BLOB;
    case TypeID::UUID: return CREEKDB_TYPE_UUID;
    case TypeID::JSON: return CREEKDB_TYPE_JSON;
    case TypeID::DATE: return CREEKDB_TYPE_DATE;
    case TypeID::TIMESTAMP: return CREEKDB_TYPE_TIMESTAMP;
    case TypeID::INTERVAL: return CREEKDB_TYPE_INTERVAL;
    case TypeID::LIST: return CREEKDB_TYPE_LIST;
    case TypeID::ARRAY: return CREEKDB_TYPE_ARRAY;
    case TypeID::STRUCT: return CREEKDB_TYPE_STRUCT;
    case TypeID::MAP: return CREEKDB_TYPE_MAP;
    case TypeID::PERIOD: return CREEKDB_TYPE_PERIOD;
    case TypeID::INTERNAL_ID: return CREEKDB_TYPE_INTERNAL_ID;
    case TypeID::NODE: return CREEKDB_TYPE_NODE;
    case TypeID::REL: return CREEKDB_TYPE_REL;
    case TypeID::PATH: return CREEKDB_TYPE_PATH;
    case TypeID::INT128: return CREEKDB_TYPE_INT128;
    case TypeID::UINT128: return CREEKDB_TYPE_UINT128;
    case TypeID::UNION: return CREEKDB_TYPE_UNION;
    case TypeID::TIMESTAMP_SEC: return CREEKDB_TYPE_TIMESTAMP_SEC;
    case TypeID::TIMESTAMP_MS: return CREEKDB_TYPE_TIMESTAMP_MS;
    case TypeID::TIMESTAMP_NS: return CREEKDB_TYPE_TIMESTAMP_NS;
    case TypeID::TIMESTAMP_TZ: return CREEKDB_TYPE_TIMESTAMP_TZ;
    }
    return CREEKDB_TYPE_ANY;
}

bool hasFields(TypeID id) {
    return id == TypeID::STRUCT || id == TypeID::NODE || id == TypeID::REL || id == TypeID::PATH;
}

constexpr __int128 INT128_MAXIMUM = static_cast<__int128>(~static_cast<unsigned __int128>(0) >> 1);

// The value of any integer type as a 128-bit integer; false for other types. UINT128 values above
// the largest INT128 come out as that largest value (they fit in no other integer type).
bool integerOf(const Value& v, __int128& out) {
    switch (v.type().id()) {
    case TypeID::INT128: out = v.get<__int128>(); return true;
    case TypeID::UINT128: {
        const auto u = v.get<unsigned __int128>();
        out = u > static_cast<unsigned __int128>(INT128_MAXIMUM) ? INT128_MAXIMUM : static_cast<__int128>(u);
        return true;
    }
    case TypeID::INT8: out = v.get<int8_t>(); return true;
    case TypeID::INT16: out = v.get<int16_t>(); return true;
    case TypeID::INT32: out = v.get<int32_t>(); return true;
    case TypeID::INT64: out = v.get<int64_t>(); return true;
    case TypeID::UINT8: out = v.get<uint8_t>(); return true;
    case TypeID::UINT16: out = v.get<uint16_t>(); return true;
    case TypeID::UINT32: out = v.get<uint32_t>(); return true;
    case TypeID::UINT64: out = v.get<uint64_t>(); return true;
    default: return false;
    }
}

bool checkValue(const creekdb_value* value, const void* out) {
    if (!checkOut(value, "value") || !checkOut(out, "output pointer")) {
        return false;
    }
    if (value->value.isNull()) {
        lastError = "the value is NULL";
        return false;
    }
    return true;
}

creekdb_state typeMismatch(const Value& v, const char* wanted) {
    return fail(std::string("cannot read a ") + v.type().toString() + " value as " + wanted);
}

template <typename T> creekdb_state getInteger(const creekdb_value* value, T* out, const char* name) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    __int128 v;
    if (!integerOf(value->value, v)) {
        return typeMismatch(value->value, name);
    }
    if (v < static_cast<__int128>(std::numeric_limits<T>::min()) ||
        v > static_cast<__int128>(std::numeric_limits<T>::max())) {
        return fail(value->value.toString() + " does not fit in " + name);
    }
    *out = static_cast<T>(v);
    return ok();
}

// A-13: `make` builds the value inside the try, so a length_error or bad_alloc of the construction
// becomes NULL plus creekdb_get_last_error like every other failure.
template<typename Make>
creekdb_value* newValue(Make&& make) {
    try {
        return new creekdb_value{Value(make())};
    } catch (const std::exception& e) {
        lastError = e.what();
        return nullptr;
    } catch (...) {
        lastError = "unknown error";
        return nullptr;
    }
}

creekdb_state outValue(Value v, creekdb_value** out) {
    *out = new creekdb_value{std::move(v)};
    return ok();
}

std::string parameterName(const char* name) {
    std::string n = name == nullptr ? "" : name;
    if (!n.empty() && n[0] == '$') {
        n.erase(0, 1);
    }
    if (n.empty()) {
        throw std::invalid_argument("empty parameter name");
    }
    return n;
}

creekdb_state bind(creekdb_prepared_statement* s, const char* name, Value v) {
    if (!checkOut(s, "statement")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        s->bindings[parameterName(name)] = std::move(v);
        return ok();
    });
}

// Wraps the outcome of a query / execute call.
creekdb_state wrapResult(std::unique_ptr<creekdb::QueryResult> result, creekdb_query_result** out) {
    auto* handle = new creekdb_query_result;
    handle->root = std::shared_ptr<creekdb::QueryResult>(std::move(result));
    handle->result = handle->root.get();
    *out = handle;
    if (!handle->result->isSuccess()) {
        return fail(handle->result->getErrorMessage());
    }
    // A later statement of the same query may have failed.
    for (creekdb::QueryResult* r = handle->result->getNextResult(); r != nullptr; r = r->getNextResult()) {
        if (!r->isSuccess()) {
            return fail(r->getErrorMessage());
        }
    }
    return ok();
}

// Field `name` of a STRUCT-like value.
const Value* fieldOf(const Value& v, const char* name) {
    if (!hasFields(v.type().id())) {
        return nullptr;
    }
    const auto& fields = v.type().fields();
    for (size_t i = 0; i < fields.size() && i < v.children().size(); ++i) {
        if (fields[i].name == name) {
            return &v.children()[i];
        }
    }
    return nullptr;
}

creekdb_state internalIdOf(const Value& v, creekdb_internal_id* out) {
    if (v.isNull()) {
        return fail("the value is NULL");
    }
    if (v.type().id() != TypeID::INTERNAL_ID) {
        return typeMismatch(v, "INTERNAL_ID");
    }
    const auto id = static_cast<uint64_t>(v.get<int64_t>());
    out->table_id = id >> 48;
    out->offset = id & ((uint64_t{1} << 48) - 1);
    return ok();
}

creekdb_state graphField(const creekdb_value* value, TypeID kind, const char* field, creekdb_internal_id* outId,
    char** outText) {
    if (!checkValue(value, outId != nullptr ? static_cast<const void*>(outId) : outText)) {
        return CREEKDB_ERROR;
    }
    if (value->value.type().id() != kind) {
        return typeMismatch(value->value, kind == TypeID::NODE ? "NODE" : "REL");
    }
    const Value* f = fieldOf(value->value, field);
    if (f == nullptr) {
        return fail(std::string("the value has no field ") + field);
    }
    if (outId != nullptr) {
        return internalIdOf(*f, outId);
    }
    *outText = copyString(f->toString());
    return ok();
}

// Number of system fields in front of the properties of a NODE (2) or REL (4).
size_t systemFieldCount(TypeID id) {
    return id == TypeID::NODE ? 2 : id == TypeID::REL ? 4 : 0;
}

std::string unsignedText(unsigned __int128 u) {
    std::string digits;
    do {
        digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(u % 10)));
        u /= 10;
    } while (u != 0);
    return digits;
}

// Ticks per second of a timestamp type; 0 for other types.
int64_t ticksPerSecond(TypeID id) {
    switch (id) {
    case TypeID::TIMESTAMP_SEC: return 1;
    case TypeID::TIMESTAMP_MS: return 1000;
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_TZ: return 1000000;
    case TypeID::TIMESTAMP_NS: return 1000000000;
    default: return 0;
    }
}

creekdb_state getTimestamp(const creekdb_value* value, int64_t* out, TypeID unit) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    const Value& v = value->value;
    const int64_t from = ticksPerSecond(v.type().id());
    if (from == 0) {
        return typeMismatch(v, LogicalType(unit).toString().c_str());
    }
    const int64_t to = ticksPerSecond(unit);
    const int64_t ticks = v.get<int64_t>();
    if (to >= from) {
        if (__builtin_mul_overflow(ticks, to / from, out)) {
            return fail(v.toString() + " does not fit in " + LogicalType(unit).toString());
        }
    } else {
        const int64_t ratio = from / to;
        int64_t q = ticks / ratio;
        if (ticks % ratio != 0 && ticks < 0) {
            --q;
        }
        *out = q;
    }
    return ok();
}

// The active member index of a UNION value; false (error set) otherwise.
bool unionTag(const creekdb_value* value, uint64_t& tag) {
    const Value& v = value->value;
    if (v.type().id() != TypeID::UNION || v.children().empty()) {
        typeMismatch(v, "UNION");
        return false;
    }
    __int128 t;
    if (v.children()[0].isNull() || !integerOf(v.children()[0], t) || t < 0 ||
        static_cast<uint64_t>(t) >= v.type().fields().size() ||
        static_cast<uint64_t>(t) + 1 >= v.children().size()) {
        fail("malformed UNION value");
        return false;
    }
    tag = static_cast<uint64_t>(t);
    return true;
}
} // namespace

extern "C" {

const char* creekdb_get_version(void) {
    return CREEKDB_VERSION;
}

uint32_t creekdb_get_storage_version(void) {
    return creekdb::storageVersion();
}

uint32_t creekdb_get_min_storage_version(void) {
    return creekdb::minStorageVersion();
}

void creekdb_set_log_level(creekdb_log_level level) {
    creekdb::setLogLevel(static_cast<creekdb::LogLevel>(level));
}

creekdb_log_level creekdb_get_log_level(void) {
    return static_cast<creekdb_log_level>(creekdb::getLogLevel());
}

void creekdb_set_log_callback(creekdb_log_callback callback, void* user_data) {
    if (callback == nullptr) {
        creekdb::setLogSink(nullptr);
        return;
    }
    creekdb::setLogSink([callback, user_data](creekdb::LogLevel level, const std::string& component, const std::string& message) {
        callback(static_cast<creekdb_log_level>(level), component.c_str(), message.c_str(), user_data);
    });
}

void creekdb_set_issue_ledger_path(const char* path) {
    creekdb::setIssueLedgerPath(path == nullptr ? "" : path);
}

const char* creekdb_get_last_error(void) {
    return lastError.c_str();
}

void creekdb_free(void* pointer) {
    std::free(pointer);
}

void creekdb_system_config_init(creekdb_system_config* config, uint32_t struct_size) {
    if (config == nullptr || struct_size < sizeof(config->struct_size)) {
        return;
    }
    creekdb_system_config c{};
    const creekdb::SystemConfig defaults;
    c.gpu_memory_limit = defaults.gpuMemoryLimit;
    c.host_memory_limit = defaults.hostMemoryLimit;
    c.read_only = defaults.readOnly;
    c.gpu_device = defaults.gpuDevice;
    c.gpu_direct_storage = defaults.gpuDirectStorage;
    c.gpu_cache_limit = defaults.gpuCacheLimit;
    c.segment_size_log2 = defaults.segmentSizeLog2;
    c.max_num_threads = defaults.maxNumThreads;
    c.enable_compression = defaults.enableCompression;
    c.max_db_size = defaults.maxDBSize;
    c.auto_checkpoint = defaults.autoCheckpoint;
    c.checkpoint_threshold = defaults.checkpointThreshold;
    c.force_checkpoint_on_close = defaults.forceCheckpointOnClose;
    c.throw_on_wal_replay_failure = defaults.throwOnWalReplayFailure;
    c.enable_checksums = defaults.enableChecksums;
    c.thread_qos = defaults.threadQos;
    c.upgrade_storage = defaults.upgradeStorage;
    std::memset(static_cast<void*>(config), 0, struct_size);
    const size_t known = std::min<size_t>(struct_size, sizeof(c));
    std::memcpy(static_cast<void*>(config), &c, known);
    config->struct_size = static_cast<uint32_t>(known);
}

// For callers without the header's inline function, see there. They made room for the struct as it was
// when this symbol appeared, so its result stays that size.
struct alignas(8) FirstSystemConfigLayout {
    unsigned char bytes[104];
};
CREEKDB_C_API FirstSystemConfigLayout creekdb_default_system_config(void) {
    FirstSystemConfigLayout c;
    creekdb_system_config_init(reinterpret_cast<creekdb_system_config*>(c.bytes), sizeof(c));
    return c;
}

creekdb_state creekdb_database_open(const char* path, const creekdb_system_config* config,
    creekdb_database** out_database, char** out_error) {
    if (!checkOut(out_database, "out_database")) {
        return CREEKDB_ERROR;
    }
    const creekdb_state state = guarded([&] {
        creekdb::SystemConfig c;
        if (config != nullptr) {
            // A-14: a zeroed struct would otherwise drop read_only and the memory limits unnoticed.
            if (config->struct_size < offsetof(creekdb_system_config, gpu_device) + sizeof(int32_t)) {
                return fail("config->struct_size is not set: call creekdb_system_config_init, or pass NULL for the defaults");
            }
            // Fields are read only if the caller's struct is large enough to have them.
            auto has = [&](size_t offset, size_t size) { return config->struct_size >= offset + size; };
            const auto read = [&](size_t offset, auto& target, const auto& value) {
                if (has(offset, sizeof(value))) {
                    target = value;
                }
            };
#define CREEKDB_CONFIG_FIELD(field, target) read(offsetof(creekdb_system_config, field), c.target, config->field)
            CREEKDB_CONFIG_FIELD(gpu_memory_limit, gpuMemoryLimit);
            CREEKDB_CONFIG_FIELD(host_memory_limit, hostMemoryLimit);
            CREEKDB_CONFIG_FIELD(read_only, readOnly);
            CREEKDB_CONFIG_FIELD(gpu_device, gpuDevice);
            CREEKDB_CONFIG_FIELD(gpu_direct_storage, gpuDirectStorage);
            CREEKDB_CONFIG_FIELD(gpu_cache_limit, gpuCacheLimit);
            CREEKDB_CONFIG_FIELD(segment_size_log2, segmentSizeLog2);
            CREEKDB_CONFIG_FIELD(max_num_threads, maxNumThreads);
            CREEKDB_CONFIG_FIELD(enable_compression, enableCompression);
            CREEKDB_CONFIG_FIELD(max_db_size, maxDBSize);
            CREEKDB_CONFIG_FIELD(auto_checkpoint, autoCheckpoint);
            CREEKDB_CONFIG_FIELD(checkpoint_threshold, checkpointThreshold);
            CREEKDB_CONFIG_FIELD(force_checkpoint_on_close, forceCheckpointOnClose);
            CREEKDB_CONFIG_FIELD(throw_on_wal_replay_failure, throwOnWalReplayFailure);
            CREEKDB_CONFIG_FIELD(enable_checksums, enableChecksums);
            CREEKDB_CONFIG_FIELD(thread_qos, threadQos);
            CREEKDB_CONFIG_FIELD(upgrade_storage, upgradeStorage);
#undef CREEKDB_CONFIG_FIELD
        }
        auto db = std::make_unique<creekdb::Database>(path == nullptr ? std::string() : std::string(path), c);
        *out_database = new creekdb_database{std::move(db)};
        return ok();
    });
    if (state != CREEKDB_SUCCESS && out_error != nullptr) {
        try {
            *out_error = copyString(lastError);
        } catch (...) {
            *out_error = nullptr;
        }
    }
    return state;
}

void creekdb_database_close(creekdb_database* database) {
    if (database != nullptr && database->database.use_count() > 1) {
        try {
            CREEKDB_LOG(Warn, "client", "creekdb_database_close: connections or pools of the database are still open; "
                                     "it closes with the last of them.");
        } catch (...) {
        }
    }
    delete database;
}

creekdb_state creekdb_connection_open(creekdb_database* database, creekdb_connection** out_connection) {
    if (!checkOut(database, "database") || !checkOut(out_connection, "out_connection")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        auto handle = std::make_unique<creekdb_connection>();
        handle->database = database->database;
        handle->owned = std::make_unique<creekdb::Connection>(database->database.get());
        handle->connection = handle->owned.get();
        *out_connection = handle.release();
        return ok();
    });
}

void creekdb_connection_close(creekdb_connection* connection) {
    delete connection;
}

creekdb_state creekdb_connection_query(creekdb_connection* connection, const char* query,
    creekdb_query_result** out_result) {
    if (!checkOut(connection, "connection") || !checkOut(query, "query") ||
        !checkOut(out_result, "out_result")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] { return wrapResult(connection->connection->query(query), out_result); });
}

// The void entry points keep the header's promise too: an exception (the connection's async runner
// rethrows, a validator refuses the value) ends in lastError, not across the C ABI.
void creekdb_connection_set_query_timeout(creekdb_connection* connection, uint64_t timeout_ms) {
    if (connection != nullptr) {
        guarded([&] {
            connection->connection->setQueryTimeout(timeout_ms);
            return ok();
        });
    }
}

creekdb_state creekdb_connection_set_restricted(creekdb_connection* connection) {
    if (!checkOut(connection, "connection")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        connection->connection->setRestricted();
        return ok();
    });
}

bool creekdb_connection_is_restricted(const creekdb_connection* connection) {
    if (connection == nullptr) {
        return false;
    }
    try {
        return connection->connection->isRestricted();
    } catch (...) {
        return false;
    }
}

void creekdb_connection_interrupt(creekdb_connection* connection) {
    if (connection != nullptr) {
        guarded([&] {
            connection->connection->interrupt();
            return ok();
        });
    }
}

creekdb_state creekdb_connection_prepare(creekdb_connection* connection, const char* query,
    creekdb_prepared_statement** out_statement) {
    if (!checkOut(connection, "connection") || !checkOut(query, "query") ||
        !checkOut(out_statement, "out_statement")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        auto s = std::make_unique<creekdb_prepared_statement>(); // freed if prepare throws
        s->statement = connection->connection->prepare(query);
        const creekdb_state state = s->statement->isSuccess() ? ok() : fail(s->statement->getErrorMessage());
        *out_statement = s.release();
        return state;
    });
}

bool creekdb_prepared_statement_is_success(const creekdb_prepared_statement* statement) {
    return statement != nullptr && statement->statement->isSuccess();
}

char* creekdb_prepared_statement_get_error_message(const creekdb_prepared_statement* statement) {
    try {
        return copyString(statement == nullptr ? "statement is NULL" : statement->statement->getErrorMessage());
    } catch (...) {
        return nullptr;
    }
}

void creekdb_prepared_statement_destroy(creekdb_prepared_statement* statement) {
    delete statement;
}

creekdb_state creekdb_prepared_statement_bind_null(creekdb_prepared_statement* s, const char* name) {
    return bind(s, name, Value());
}
creekdb_state creekdb_prepared_statement_bind_bool(creekdb_prepared_statement* s, const char* name, bool value) {
    return bind(s, name, Value(value));
}
creekdb_state creekdb_prepared_statement_bind_int8(creekdb_prepared_statement* s, const char* name, int8_t value) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::INT8), value));
}
creekdb_state creekdb_prepared_statement_bind_int16(creekdb_prepared_statement* s, const char* name, int16_t value) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::INT16), value));
}
creekdb_state creekdb_prepared_statement_bind_int32(creekdb_prepared_statement* s, const char* name, int32_t value) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::INT32), value));
}
creekdb_state creekdb_prepared_statement_bind_int64(creekdb_prepared_statement* s, const char* name, int64_t value) {
    return bind(s, name, Value(value));
}
creekdb_state creekdb_prepared_statement_bind_uint8(creekdb_prepared_statement* s, const char* name, uint8_t value) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::UINT8), value));
}
creekdb_state creekdb_prepared_statement_bind_uint16(creekdb_prepared_statement* s, const char* name, uint16_t value) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::UINT16), value));
}
creekdb_state creekdb_prepared_statement_bind_uint32(creekdb_prepared_statement* s, const char* name, uint32_t value) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::UINT32), value));
}
creekdb_state creekdb_prepared_statement_bind_uint64(creekdb_prepared_statement* s, const char* name, uint64_t value) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::UINT64), value));
}
creekdb_state creekdb_prepared_statement_bind_float(creekdb_prepared_statement* s, const char* name, float value) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::FLOAT), value));
}
creekdb_state creekdb_prepared_statement_bind_double(creekdb_prepared_statement* s, const char* name, double value) {
    return bind(s, name, Value(value));
}
creekdb_state creekdb_prepared_statement_bind_string(creekdb_prepared_statement* s, const char* name, const char* value) {
    if (!checkOut(value, "value")) {
        return CREEKDB_ERROR;
    }
    return bind(s, name, Value(std::string(value)));
}
creekdb_state creekdb_prepared_statement_bind_date(creekdb_prepared_statement* s, const char* name, int32_t days) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::DATE), days));
}
creekdb_state creekdb_prepared_statement_bind_timestamp(creekdb_prepared_statement* s, const char* name, int64_t micros) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::TIMESTAMP), micros));
}
creekdb_state creekdb_prepared_statement_bind_int128(creekdb_prepared_statement* s, const char* name, creekdb_int128 value) {
    const auto bits = (static_cast<unsigned __int128>(static_cast<uint64_t>(value.high)) << 64) | value.low;
    return bind(s, name, Value::fixed(LogicalType(TypeID::INT128), static_cast<__int128>(bits)));
}
creekdb_state creekdb_prepared_statement_bind_uint128(creekdb_prepared_statement* s, const char* name, creekdb_uint128 value) {
    return bind(s, name,
                Value::fixed(LogicalType(TypeID::UINT128), (static_cast<unsigned __int128>(value.high) << 64) | value.low));
}
creekdb_state creekdb_prepared_statement_bind_timestamp_sec(creekdb_prepared_statement* s, const char* name, int64_t seconds) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::TIMESTAMP_SEC), seconds));
}
creekdb_state creekdb_prepared_statement_bind_timestamp_ms(creekdb_prepared_statement* s, const char* name, int64_t millis) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::TIMESTAMP_MS), millis));
}
creekdb_state creekdb_prepared_statement_bind_timestamp_ns(creekdb_prepared_statement* s, const char* name, int64_t nanos) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::TIMESTAMP_NS), nanos));
}
creekdb_state creekdb_prepared_statement_bind_timestamp_tz(creekdb_prepared_statement* s, const char* name, int64_t micros) {
    return bind(s, name, Value::fixed(LogicalType(TypeID::TIMESTAMP_TZ), micros));
}
creekdb_state creekdb_prepared_statement_bind_interval(creekdb_prepared_statement* s, const char* name, creekdb_interval value) {
    creekdb_value* v = creekdb_value_create_interval(value);
    if (v == nullptr) {
        return CREEKDB_ERROR;
    }
    const creekdb_state state = bind(s, name, v->value);
    delete v;
    return state;
}
creekdb_state creekdb_prepared_statement_bind_value(creekdb_prepared_statement* s, const char* name, const creekdb_value* value) {
    if (!checkOut(value, "value")) {
        return CREEKDB_ERROR;
    }
    return bind(s, name, value->value);
}

void creekdb_prepared_statement_clear_bindings(creekdb_prepared_statement* s) {
    if (s != nullptr) {
        s->bindings.clear();
    }
}

void creekdb_connection_set_progress_callback(creekdb_connection* connection, creekdb_progress_callback callback,
    void* user_data) {
    if (connection == nullptr) {
        return;
    }
    guarded([&] {
        if (callback == nullptr) {
            connection->connection->setProgressHandler(nullptr);
            return ok();
        }
        connection->connection->setProgressHandler([callback, user_data](const creekdb::QueryProgress& p) {
            creekdb_query_progress progress{};
            progress.struct_size = sizeof(progress);
            progress.operators_finished = p.operatorsFinished;
            progress.operators_total = p.operatorsTotal;
            progress.rows_produced = p.rowsProduced;
            progress.elapsed_ms = p.elapsedMs;
            return callback(&progress, user_data);
        });
        return ok();
    });
}

creekdb_state creekdb_prepared_statement_add_batch(creekdb_prepared_statement* s) {
    if (!checkOut(s, "statement")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        s->batch.push_back(std::move(s->bindings));
        s->bindings.clear();
        return ok();
    });
}

uint64_t creekdb_prepared_statement_get_batch_size(const creekdb_prepared_statement* s) {
    return s == nullptr ? 0 : s->batch.size();
}

void creekdb_prepared_statement_clear_batch(creekdb_prepared_statement* s) {
    if (s != nullptr) {
        s->batch.clear();
    }
}

creekdb_state creekdb_connection_execute(creekdb_connection* connection, creekdb_prepared_statement* statement,
    creekdb_query_result** out_result) {
    if (!checkOut(connection, "connection") || !checkOut(statement, "statement") ||
        !checkOut(out_result, "out_result")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        return wrapResult(connection->connection->execute(statement->statement.get(), statement->bindings),
                          out_result);
    });
}

creekdb_state creekdb_connection_execute_batch(creekdb_connection* connection, creekdb_prepared_statement* statement,
    creekdb_query_result** out_result) {
    if (!checkOut(connection, "connection") || !checkOut(statement, "statement") ||
        !checkOut(out_result, "out_result")) {
        return CREEKDB_ERROR;
    }
    if (statement->batch.empty()) {
        return fail("the batch is empty: add parameter sets with creekdb_prepared_statement_add_batch");
    }
    return guarded([&] {
        return wrapResult(connection->connection->executeBatch(statement->statement.get(), statement->batch),
                          out_result);
    });
}

namespace {
creekdb_state wrapFuture(std::future<std::unique_ptr<creekdb::QueryResult>> future, creekdb_query_future** out_future) {
    *out_future = new creekdb_query_future{std::move(future)};
    return ok();
}

// Waits for at most timeout_ms, as far as a chrono duration can say; true when the future is ready.
bool waitFor(std::future<std::unique_ptr<creekdb::QueryResult>>& future, uint64_t timeout_ms) {
    constexpr uint64_t YEAR_MS = 365ull * 24 * 3600 * 1000;
    if (timeout_ms >= YEAR_MS) {
        future.wait();
        return true;
    }
    return future.wait_for(std::chrono::milliseconds(timeout_ms)) == std::future_status::ready;
}
} // namespace

creekdb_state creekdb_connection_query_async(creekdb_connection* connection, const char* query, creekdb_query_future** out_future) {
    if (!checkOut(connection, "connection") || !checkOut(query, "query") || !checkOut(out_future, "out_future")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] { return wrapFuture(connection->connection->queryAsync(query), out_future); });
}

creekdb_state creekdb_connection_execute_async(creekdb_connection* connection, creekdb_prepared_statement* statement,
    creekdb_query_future** out_future) {
    if (!checkOut(connection, "connection") || !checkOut(statement, "statement") || !checkOut(out_future, "out_future")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        return wrapFuture(connection->connection->executeAsync(statement->statement.get(), statement->bindings), out_future);
    });
}

creekdb_state creekdb_connection_execute_batch_async(creekdb_connection* connection, creekdb_prepared_statement* statement,
    creekdb_query_future** out_future) {
    if (!checkOut(connection, "connection") || !checkOut(statement, "statement") || !checkOut(out_future, "out_future")) {
        return CREEKDB_ERROR;
    }
    if (statement->batch.empty()) {
        return fail("the batch is empty: add parameter sets with creekdb_prepared_statement_add_batch");
    }
    return guarded([&] {
        return wrapFuture(connection->connection->executeBatchAsync(statement->statement.get(), statement->batch), out_future);
    });
}

bool creekdb_query_future_wait(creekdb_query_future* future, uint64_t timeout_ms) {
    if (future == nullptr || !future->future.valid()) {
        return true; // nothing to wait for: creekdb_query_future_get says why
    }
    try {
        return waitFor(future->future, timeout_ms);
    } catch (const std::exception& e) {
        fail(e.what());
        return true;
    }
}

creekdb_state creekdb_query_future_get(creekdb_query_future* future, creekdb_query_result** out_result) {
    if (!checkOut(future, "future") || !checkOut(out_result, "out_result")) {
        return CREEKDB_ERROR;
    }
    if (!future->future.valid()) {
        return fail("the result of this future was already taken");
    }
    return guarded([&] { return wrapResult(future->future.get(), out_result); });
}

void creekdb_query_future_destroy(creekdb_query_future* future) {
    delete future;
}

creekdb_state creekdb_connection_pool_open(creekdb_database* database, uint64_t size, creekdb_connection_pool** out_pool) {
    if (!checkOut(database, "database") || !checkOut(out_pool, "out_pool")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        *out_pool = new creekdb_connection_pool{database->database,
            std::make_unique<creekdb::ConnectionPool>(database->database.get(), static_cast<size_t>(size))};
        return ok();
    });
}

void creekdb_connection_pool_close(creekdb_connection_pool* pool) {
    delete pool;
}

creekdb_state creekdb_connection_pool_acquire(creekdb_connection_pool* pool, uint64_t timeout_ms, creekdb_connection** out_connection) {
    if (!checkOut(pool, "pool") || !checkOut(out_connection, "out_connection")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        constexpr uint64_t YEAR_MS = 365ull * 24 * 3600 * 1000;
        std::optional<creekdb::ConnectionPool::Lease> lease;
        const auto database = pool->database; // A-5: `pool` may be closed while this call waits
        if (timeout_ms >= YEAR_MS) {
            lease = pool->pool->acquire();
        } else {
            lease = pool->pool->tryAcquire(std::chrono::milliseconds(timeout_ms));
        }
        if (!lease) {
            return fail("no connection of the pool came free within " + std::to_string(timeout_ms) + " ms");
        }
        auto handle = std::make_unique<creekdb_connection>();
        handle->database = database;
        handle->connection = lease->get();
        handle->lease = std::move(*lease);
        *out_connection = handle.release();
        return ok();
    });
}

creekdb_state creekdb_connection_pool_query_async(creekdb_connection_pool* pool, const char* query, creekdb_query_future** out_future) {
    if (!checkOut(pool, "pool") || !checkOut(query, "query") || !checkOut(out_future, "out_future")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] { return wrapFuture(pool->pool->queryAsync(query), out_future); });
}

creekdb_state creekdb_connection_pool_execute_async(creekdb_connection_pool* pool, creekdb_prepared_statement* statement,
    creekdb_query_future** out_future) {
    if (!checkOut(pool, "pool") || !checkOut(statement, "statement") || !checkOut(out_future, "out_future")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        return wrapFuture(pool->pool->executeAsync(statement->statement.get(), statement->bindings), out_future);
    });
}

creekdb_state creekdb_connection_pool_execute_batch_async(creekdb_connection_pool* pool, creekdb_prepared_statement* statement,
    creekdb_query_future** out_future) {
    if (!checkOut(pool, "pool") || !checkOut(statement, "statement") || !checkOut(out_future, "out_future")) {
        return CREEKDB_ERROR;
    }
    if (statement->batch.empty()) {
        return fail("the batch is empty: add parameter sets with creekdb_prepared_statement_add_batch");
    }
    return guarded([&] {
        return wrapFuture(pool->pool->executeBatchAsync(statement->statement.get(), statement->batch), out_future);
    });
}

void creekdb_connection_pool_interrupt_all(creekdb_connection_pool* pool) {
    if (pool != nullptr) {
        pool->pool->interruptAll();
    }
}

uint64_t creekdb_connection_pool_get_size(const creekdb_connection_pool* pool) {
    return pool == nullptr ? 0 : pool->pool->size();
}

uint64_t creekdb_connection_pool_get_available(const creekdb_connection_pool* pool) {
    return pool == nullptr ? 0 : pool->pool->available();
}

uint64_t creekdb_query_result_get_batch_error_count(const creekdb_query_result* result) {
    return result == nullptr ? 0 : result->result->getBatchErrors().size();
}

creekdb_state creekdb_query_result_get_batch_error(const creekdb_query_result* result, uint64_t index, uint64_t* out_set,
    char** out_message) {
    if (!checkOut(result, "result") || !checkOut(out_set, "out_set") || !checkOut(out_message, "out_message")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        const auto& errors = result->result->getBatchErrors();
        if (index >= errors.size()) {
            return fail("the batch has " + std::to_string(errors.size()) + " failed parameter sets, no " +
                        std::to_string(index));
        }
        auto it = std::next(errors.begin(), static_cast<std::ptrdiff_t>(index));
        char* message = copyString(it->second);
        *out_set = static_cast<uint64_t>(it->first);
        *out_message = message;
        return ok();
    });
}

bool creekdb_query_result_is_success(const creekdb_query_result* result) {
    return result != nullptr && result->result->isSuccess();
}

char* creekdb_query_result_get_error_message(const creekdb_query_result* result) {
    try {
        return copyString(result == nullptr ? "result is NULL" : result->result->getErrorMessage());
    } catch (...) {
        return nullptr;
    }
}

uint64_t creekdb_query_result_get_num_columns(const creekdb_query_result* result) {
    return result == nullptr ? 0 : result->result->getNumColumns();
}

uint64_t creekdb_query_result_get_num_rows(const creekdb_query_result* result) {
    return result == nullptr ? 0 : result->result->getNumRows();
}

creekdb_state creekdb_query_result_get_column_name(const creekdb_query_result* result, uint64_t column, char** out_name) {
    if (!checkOut(result, "result") || !checkOut(out_name, "out_name")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        const auto& names = result->result->getColumnNames();
        if (column >= names.size()) {
            return fail("column " + std::to_string(column) + " is out of range");
        }
        *out_name = copyString(names[column]);
        return ok();
    });
}

creekdb_state creekdb_query_result_get_column_type(const creekdb_query_result* result, uint64_t column,
    creekdb_logical_type** out_type) {
    if (!checkOut(result, "result") || !checkOut(out_type, "out_type")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        const auto& types = result->result->getColumnTypes();
        if (column >= types.size()) {
            return fail("column " + std::to_string(column) + " is out of range");
        }
        *out_type = new creekdb_logical_type{types[column]};
        return ok();
    });
}

creekdb_state creekdb_query_result_get_value(const creekdb_query_result* result, uint64_t row, uint64_t column,
    creekdb_value** out_value) {
    if (!checkOut(result, "result") || !checkOut(out_value, "out_value")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        if (row >= result->result->getNumRows() || column >= result->result->getNumColumns()) {
            return fail("cell (" + std::to_string(row) + ", " + std::to_string(column) + ") is out of range");
        }
        return outValue(result->result->getValue(row, column), out_value);
    });
}

double creekdb_query_result_get_compile_time_ms(const creekdb_query_result* result) {
    return result == nullptr ? 0 : result->result->getCompileTimeMs();
}

double creekdb_query_result_get_execution_time_ms(const creekdb_query_result* result) {
    return result == nullptr ? 0 : result->result->getExecutionTimeMs();
}

char* creekdb_query_result_to_string(const creekdb_query_result* result) {
    try {
        return copyString(result == nullptr ? "" : result->result->toString());
    } catch (const std::exception& e) {
        lastError = e.what();
        return nullptr;
    }
}

bool creekdb_query_result_has_next(const creekdb_query_result* result) {
    return result != nullptr && result->cursor < result->result->getNumRows();
}

creekdb_state creekdb_query_result_get_next(creekdb_query_result* result, creekdb_flat_tuple** out_tuple) {
    if (!checkOut(result, "result") || !checkOut(out_tuple, "out_tuple")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        if (result->cursor >= result->result->getNumRows()) {
            return fail("no more rows");
        }
        auto tuple = std::make_unique<creekdb_flat_tuple>();
        for (uint64_t c = 0; c < result->result->getNumColumns(); ++c) {
            tuple->values.push_back(result->result->getValue(result->cursor, c));
        }
        ++result->cursor;
        *out_tuple = tuple.release();
        return ok();
    });
}

void creekdb_query_result_reset_iterator(creekdb_query_result* result) {
    if (result != nullptr) {
        result->cursor = 0;
    }
}

uint64_t creekdb_flat_tuple_get_num_values(const creekdb_flat_tuple* tuple) {
    return tuple == nullptr ? 0 : tuple->values.size();
}

creekdb_state creekdb_flat_tuple_get_value(const creekdb_flat_tuple* tuple, uint64_t column, creekdb_value** out_value) {
    if (!checkOut(tuple, "tuple") || !checkOut(out_value, "out_value")) {
        return CREEKDB_ERROR;
    }
    if (column >= tuple->values.size()) {
        return fail("column " + std::to_string(column) + " is out of range");
    }
    return guarded([&] { return outValue(tuple->values[column], out_value); });
}

char* creekdb_flat_tuple_to_string(const creekdb_flat_tuple* tuple) {
    try {
        std::string s;
        for (size_t i = 0; tuple != nullptr && i < tuple->values.size(); ++i) {
            s += (i ? "|" : "") + tuple->values[i].toString();
        }
        return copyString(s);
    } catch (...) {
        return nullptr;
    }
}

void creekdb_flat_tuple_destroy(creekdb_flat_tuple* tuple) {
    delete tuple;
}

bool creekdb_query_result_has_next_query_result(const creekdb_query_result* result) {
    return result != nullptr && result->result->getNextResult() != nullptr;
}

creekdb_state creekdb_query_result_get_next_query_result(const creekdb_query_result* result, creekdb_query_result** out_result) {
    if (!checkOut(result, "result") || !checkOut(out_result, "out_result")) {
        return CREEKDB_ERROR;
    }
    creekdb::QueryResult* next = result->result->getNextResult();
    if (next == nullptr) {
        return fail("there is no next query result");
    }
    return guarded([&] {
        auto* handle = new creekdb_query_result;
        handle->root = result->root;
        handle->result = next;
        *out_result = handle;
        return ok();
    });
}

creekdb_state creekdb_query_result_release_arrow_device(creekdb_query_result* result, ArrowSchema* out_schema,
    ArrowDeviceArray* out_array) {
    if (!checkOut(result, "result") || !checkOut(out_schema, "out_schema") || !checkOut(out_array, "out_array")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        creekdb::capi::exportArrowDevice(*result->result, out_schema, out_array);
        return ok();
    });
}

creekdb_state creekdb_connection_register_arrow(creekdb_connection* connection, const char* name, const ArrowSchema* schema,
    const ArrowArray* array) {
    if (!checkOut(connection, "connection") || !checkOut(name, "name") || !checkOut(schema, "schema") ||
        !checkOut(array, "array")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        connection->connection->registerArrow(name, *schema, *array);
        return ok();
    });
}

creekdb_state creekdb_connection_register_table(creekdb_connection* connection, const char* name, const ArrowSchema* schema,
    const ArrowDeviceArray* array) {
    if (!checkOut(connection, "connection") || !checkOut(name, "name") || !checkOut(schema, "schema") ||
        !checkOut(array, "array")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        creekdb::Chunk chunk = creekdb::extension::chunkFromArrowDevice(*schema, *array);
        connection->connection->registerTable(name, std::move(chunk.table), std::move(chunk.names),
                                              std::move(chunk.types));
        return ok();
    });
}

creekdb_state creekdb_connection_unregister_table(creekdb_connection* connection, const char* name) {
    if (!checkOut(connection, "connection") || !checkOut(name, "name")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        connection->connection->unregisterTable(name);
        return ok();
    });
}

void creekdb_query_result_destroy(creekdb_query_result* result) {
    delete result;
}

bool creekdb_value_is_null(const creekdb_value* value) {
    return value == nullptr || value->value.isNull();
}

creekdb_type_id creekdb_value_get_type_id(const creekdb_value* value) {
    return value == nullptr ? CREEKDB_TYPE_ANY : typeIdOf(value->value.type().id());
}

creekdb_state creekdb_value_get_type(const creekdb_value* value, creekdb_logical_type** out_type) {
    if (!checkOut(value, "value") || !checkOut(out_type, "out_type")) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        *out_type = new creekdb_logical_type{value->value.type()};
        return ok();
    });
}

creekdb_state creekdb_value_get_bool(const creekdb_value* value, bool* out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    if (value->value.type().id() != TypeID::BOOL) {
        return typeMismatch(value->value, "BOOL");
    }
    *out = value->value.get<uint8_t>() != 0;
    return ok();
}

creekdb_state creekdb_value_get_int8(const creekdb_value* value, int8_t* out) { return getInteger(value, out, "INT8"); }
creekdb_state creekdb_value_get_int16(const creekdb_value* value, int16_t* out) { return getInteger(value, out, "INT16"); }
creekdb_state creekdb_value_get_int32(const creekdb_value* value, int32_t* out) { return getInteger(value, out, "INT32"); }
creekdb_state creekdb_value_get_int64(const creekdb_value* value, int64_t* out) { return getInteger(value, out, "INT64"); }
creekdb_state creekdb_value_get_uint8(const creekdb_value* value, uint8_t* out) { return getInteger(value, out, "UINT8"); }
creekdb_state creekdb_value_get_uint16(const creekdb_value* value, uint16_t* out) { return getInteger(value, out, "UINT16"); }
creekdb_state creekdb_value_get_uint32(const creekdb_value* value, uint32_t* out) { return getInteger(value, out, "UINT32"); }
creekdb_state creekdb_value_get_uint64(const creekdb_value* value, uint64_t* out) { return getInteger(value, out, "UINT64"); }

creekdb_state creekdb_value_get_int128(const creekdb_value* value, creekdb_int128* out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    const Value& v = value->value;
    __int128 i;
    if (!integerOf(v, i)) {
        return typeMismatch(v, "INT128");
    }
    if (v.type().id() == TypeID::UINT128 &&
        v.get<unsigned __int128>() > static_cast<unsigned __int128>(INT128_MAXIMUM)) {
        return fail(v.toString() + " does not fit in INT128");
    }
    out->low = static_cast<uint64_t>(static_cast<unsigned __int128>(i));
    out->high = static_cast<int64_t>(i >> 64);
    return ok();
}

creekdb_state creekdb_value_get_uint128(const creekdb_value* value, creekdb_uint128* out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    const Value& v = value->value;
    unsigned __int128 u;
    if (v.type().id() == TypeID::UINT128) {
        u = v.get<unsigned __int128>();
    } else {
        __int128 i;
        if (!integerOf(v, i)) {
            return typeMismatch(v, "UINT128");
        }
        if (i < 0) {
            return fail(v.toString() + " does not fit in UINT128");
        }
        u = static_cast<unsigned __int128>(i);
    }
    out->low = static_cast<uint64_t>(u);
    out->high = static_cast<uint64_t>(u >> 64);
    return ok();
}


char* creekdb_int128_to_string(creekdb_int128 value) {
    try {
        const auto bits = (static_cast<unsigned __int128>(static_cast<uint64_t>(value.high)) << 64) | value.low;
        const auto i = static_cast<__int128>(bits);
        // Two's complement magnitude also covers the smallest value.
        return copyString(i < 0 ? "-" + unsignedText(~bits + 1) : unsignedText(bits));
    } catch (...) {
        return nullptr;
    }
}

char* creekdb_uint128_to_string(creekdb_uint128 value) {
    try {
        return copyString(unsignedText((static_cast<unsigned __int128>(value.high) << 64) | value.low));
    } catch (...) {
        return nullptr;
    }
}

creekdb_state creekdb_value_get_float(const creekdb_value* value, float* out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    switch (value->value.type().id()) {
    case TypeID::FLOAT: *out = value->value.get<float>(); return ok();
    case TypeID::DOUBLE: *out = static_cast<float>(value->value.get<double>()); return ok();
    default: return typeMismatch(value->value, "FLOAT");
    }
}

creekdb_state creekdb_value_get_double(const creekdb_value* value, double* out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    const Value& v = value->value;
    __int128 i;
    switch (v.type().id()) {
    case TypeID::FLOAT: *out = v.get<float>(); return ok();
    case TypeID::DOUBLE: *out = v.get<double>(); return ok();
    case TypeID::DECIMAL: *out = std::strtod(v.toString().c_str(), nullptr); return ok();
    case TypeID::UINT128: *out = static_cast<double>(v.get<unsigned __int128>()); return ok();
    default:
        if (integerOf(v, i)) {
            *out = static_cast<double>(i);
            return ok();
        }
        return typeMismatch(v, "DOUBLE");
    }
}

creekdb_state creekdb_value_get_decimal_string(const creekdb_value* value, char** out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    if (value->value.type().id() != TypeID::DECIMAL) {
        return typeMismatch(value->value, "DECIMAL");
    }
    return guarded([&] {
        *out = copyString(value->value.toString());
        return ok();
    });
}

creekdb_state creekdb_value_get_string(const creekdb_value* value, char** out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    const TypeID id = value->value.type().id();
    if (id != TypeID::STRING && id != TypeID::UUID && id != TypeID::JSON) {
        return typeMismatch(value->value, "STRING");
    }
    return guarded([&] {
        *out = copyString(value->value.str());
        return ok();
    });
}

creekdb_state creekdb_value_get_blob(const creekdb_value* value, uint8_t** out_data, uint64_t* out_size) {
    if (!checkValue(value, out_data) || !checkOut(out_size, "out_size")) {
        return CREEKDB_ERROR;
    }
    const TypeID id = value->value.type().id();
    if (id != TypeID::BLOB && id != TypeID::STRING) {
        return typeMismatch(value->value, "BLOB");
    }
    return guarded([&] {
        *out_data = reinterpret_cast<uint8_t*>(copyString(value->value.str()));
        *out_size = value->value.str().size();
        return ok();
    });
}

creekdb_state creekdb_value_get_date(const creekdb_value* value, int32_t* out_days) {
    if (!checkValue(value, out_days)) {
        return CREEKDB_ERROR;
    }
    if (value->value.type().id() != TypeID::DATE) {
        return typeMismatch(value->value, "DATE");
    }
    *out_days = value->value.get<int32_t>();
    return ok();
}


creekdb_state creekdb_value_get_timestamp(const creekdb_value* value, int64_t* out_micros) {
    return getTimestamp(value, out_micros, TypeID::TIMESTAMP);
}
creekdb_state creekdb_value_get_timestamp_sec(const creekdb_value* value, int64_t* out_seconds) {
    return getTimestamp(value, out_seconds, TypeID::TIMESTAMP_SEC);
}
creekdb_state creekdb_value_get_timestamp_ms(const creekdb_value* value, int64_t* out_millis) {
    return getTimestamp(value, out_millis, TypeID::TIMESTAMP_MS);
}
creekdb_state creekdb_value_get_timestamp_ns(const creekdb_value* value, int64_t* out_nanos) {
    return getTimestamp(value, out_nanos, TypeID::TIMESTAMP_NS);
}
creekdb_state creekdb_value_get_timestamp_tz(const creekdb_value* value, int64_t* out_micros) {
    return getTimestamp(value, out_micros, TypeID::TIMESTAMP_TZ);
}


creekdb_state creekdb_value_get_union_tag(const creekdb_value* value, uint64_t* out_index) {
    if (!checkValue(value, out_index)) {
        return CREEKDB_ERROR;
    }
    uint64_t tag;
    if (!unionTag(value, tag)) {
        return CREEKDB_ERROR;
    }
    *out_index = tag;
    return ok();
}

creekdb_state creekdb_value_get_union_member_name(const creekdb_value* value, char** out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    uint64_t tag;
    if (!unionTag(value, tag)) {
        return CREEKDB_ERROR;
    }
    return guarded([&] {
        *out = copyString(value->value.type().fields()[tag].name);
        return ok();
    });
}

creekdb_state creekdb_value_get_union_value(const creekdb_value* value, creekdb_value** out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    uint64_t tag;
    if (!unionTag(value, tag)) {
        return CREEKDB_ERROR;
    }
    return guarded([&] { return outValue(value->value.children()[tag + 1], out); });
}

creekdb_state creekdb_value_get_interval(const creekdb_value* value, creekdb_interval* out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    const Value& v = value->value;
    if (v.type().id() != TypeID::INTERVAL || v.children().size() != 3) {
        return typeMismatch(v, "INTERVAL");
    }
    out->months = v.children()[0].get<int32_t>();
    out->days = v.children()[1].get<int32_t>();
    out->micros = v.children()[2].get<int64_t>();
    return ok();
}

creekdb_state creekdb_value_get_period(const creekdb_value* value, int64_t* out_start, int64_t* out_end) {
    if (!checkValue(value, out_start) || !checkOut(out_end, "out_end")) {
        return CREEKDB_ERROR;
    }
    const Value& v = value->value;
    if (v.type().id() != TypeID::PERIOD || v.children().size() != 2) {
        return typeMismatch(v, "PERIOD");
    }
    *out_start = v.children()[0].get<int64_t>();
    *out_end = v.children()[1].isNull() ? INT64_MAX : v.children()[1].get<int64_t>();
    return ok();
}

creekdb_state creekdb_value_get_internal_id(const creekdb_value* value, creekdb_internal_id* out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    return internalIdOf(value->value, out);
}

uint64_t creekdb_value_get_child_count(const creekdb_value* value) {
    return value == nullptr || value->value.isNull() ? 0 : value->value.children().size();
}

creekdb_state creekdb_value_get_child(const creekdb_value* value, uint64_t index, creekdb_value** out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    if (index >= value->value.children().size()) {
        return fail("child " + std::to_string(index) + " is out of range for a " + value->value.type().toString() +
                    " value with " + std::to_string(value->value.children().size()) + " children");
    }
    return guarded([&] { return outValue(value->value.children()[index], out); });
}

creekdb_state creekdb_value_get_field_name(const creekdb_value* value, uint64_t index, char** out) {
    if (!checkOut(value, "value") || !checkOut(out, "out")) {
        return CREEKDB_ERROR;
    }
    if (!hasFields(value->value.type().id())) {
        return typeMismatch(value->value, "STRUCT");
    }
    const auto& fields = value->value.type().fields();
    if (index >= fields.size()) {
        return fail("field " + std::to_string(index) + " is out of range");
    }
    return guarded([&] {
        *out = copyString(fields[index].name);
        return ok();
    });
}

creekdb_state creekdb_value_get_field(const creekdb_value* value, const char* name, creekdb_value** out) {
    if (!checkValue(value, out) || !checkOut(name, "name")) {
        return CREEKDB_ERROR;
    }
    if (!hasFields(value->value.type().id())) {
        return typeMismatch(value->value, "STRUCT");
    }
    const Value* f = fieldOf(value->value, name);
    if (f == nullptr) {
        return fail(std::string("no field named ") + name);
    }
    return guarded([&] { return outValue(*f, out); });
}

creekdb_state creekdb_node_get_id(const creekdb_value* node, creekdb_internal_id* out) {
    return graphField(node, TypeID::NODE, "_ID", out, nullptr);
}
creekdb_state creekdb_node_get_label(const creekdb_value* node, char** out) {
    return guarded([&] { return graphField(node, TypeID::NODE, "_LABEL", nullptr, out); });
}
creekdb_state creekdb_rel_get_id(const creekdb_value* rel, creekdb_internal_id* out) {
    return graphField(rel, TypeID::REL, "_ID", out, nullptr);
}
creekdb_state creekdb_rel_get_src_id(const creekdb_value* rel, creekdb_internal_id* out) {
    return graphField(rel, TypeID::REL, "_SRC", out, nullptr);
}
creekdb_state creekdb_rel_get_dst_id(const creekdb_value* rel, creekdb_internal_id* out) {
    return graphField(rel, TypeID::REL, "_DST", out, nullptr);
}
creekdb_state creekdb_rel_get_label(const creekdb_value* rel, char** out) {
    return guarded([&] { return graphField(rel, TypeID::REL, "_LABEL", nullptr, out); });
}

uint64_t creekdb_graph_value_get_property_count(const creekdb_value* value) {
    if (value == nullptr || value->value.isNull()) {
        return 0;
    }
    const TypeID id = value->value.type().id();
    if (id != TypeID::NODE && id != TypeID::REL) {
        return 0;
    }
    const size_t total = value->value.type().fields().size();
    return total > systemFieldCount(id) ? total - systemFieldCount(id) : 0;
}

creekdb_state creekdb_graph_value_get_property_name(const creekdb_value* value, uint64_t index, char** out) {
    if (!checkOut(value, "value") || !checkOut(out, "out")) {
        return CREEKDB_ERROR;
    }
    const TypeID id = value->value.type().id();
    if (id != TypeID::NODE && id != TypeID::REL) {
        return typeMismatch(value->value, "NODE or REL");
    }
    if (index >= creekdb_graph_value_get_property_count(value)) {
        return fail("property " + std::to_string(index) + " is out of range");
    }
    return creekdb_value_get_field_name(value, index + systemFieldCount(id), out);
}

creekdb_state creekdb_graph_value_get_property_value(const creekdb_value* value, uint64_t index, creekdb_value** out) {
    if (!checkValue(value, out)) {
        return CREEKDB_ERROR;
    }
    const TypeID id = value->value.type().id();
    if (id != TypeID::NODE && id != TypeID::REL) {
        return typeMismatch(value->value, "NODE or REL");
    }
    if (index >= creekdb_graph_value_get_property_count(value)) {
        return fail("property " + std::to_string(index) + " is out of range");
    }
    return creekdb_value_get_child(value, index + systemFieldCount(id), out);
}

creekdb_state creekdb_path_get_nodes(const creekdb_value* path, creekdb_value** out_list) {
    if (!checkValue(path, out_list)) {
        return CREEKDB_ERROR;
    }
    if (path->value.type().id() != TypeID::PATH) {
        return typeMismatch(path->value, "PATH");
    }
    return creekdb_value_get_field(path, "_NODES", out_list);
}

creekdb_state creekdb_path_get_rels(const creekdb_value* path, creekdb_value** out_list) {
    if (!checkValue(path, out_list)) {
        return CREEKDB_ERROR;
    }
    if (path->value.type().id() != TypeID::PATH) {
        return typeMismatch(path->value, "PATH");
    }
    return creekdb_value_get_field(path, "_RELS", out_list);
}

char* creekdb_value_to_string(const creekdb_value* value) {
    try {
        return copyString(value == nullptr ? "" : value->value.toString());
    } catch (const std::exception& e) {
        lastError = e.what();
        return nullptr;
    }
}

creekdb_value* creekdb_value_clone(const creekdb_value* value) {
    return value == nullptr ? nullptr : newValue([&]() -> Value { return value->value; });
}

void creekdb_value_destroy(creekdb_value* value) {
    delete value;
}

creekdb_value* creekdb_value_create_null(void) { return newValue([&]() -> Value { return Value(); }); }
creekdb_value* creekdb_value_create_bool(bool v) { return newValue([&]() -> Value { return Value(v); }); }
creekdb_value* creekdb_value_create_int8(int8_t v) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::INT8), v); }); }
creekdb_value* creekdb_value_create_int16(int16_t v) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::INT16), v); }); }
creekdb_value* creekdb_value_create_int32(int32_t v) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::INT32), v); }); }
creekdb_value* creekdb_value_create_int64(int64_t v) { return newValue([&]() -> Value { return Value(v); }); }
creekdb_value* creekdb_value_create_uint8(uint8_t v) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::UINT8), v); }); }
creekdb_value* creekdb_value_create_uint16(uint16_t v) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::UINT16), v); }); }
creekdb_value* creekdb_value_create_uint32(uint32_t v) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::UINT32), v); }); }
creekdb_value* creekdb_value_create_uint64(uint64_t v) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::UINT64), v); }); }
creekdb_value* creekdb_value_create_float(float v) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::FLOAT), v); }); }
creekdb_value* creekdb_value_create_double(double v) { return newValue([&]() -> Value { return Value(v); }); }
creekdb_value* creekdb_value_create_string(const char* v) {
    if (v == nullptr) {
        lastError = "string is NULL";
        return nullptr;
    }
    return newValue([&]() -> Value { return Value(std::string(v)); });
}
creekdb_value* creekdb_value_create_blob(const uint8_t* data, uint64_t size) {
    if (data == nullptr && size > 0) {
        lastError = "data is NULL";
        return nullptr;
    }
    return newValue([&]() -> Value { return Value::text(LogicalType(TypeID::BLOB),
                                std::string(reinterpret_cast<const char*>(data), static_cast<size_t>(size))); });
}
creekdb_value* creekdb_value_create_date(int32_t days) { return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::DATE), days); }); }
creekdb_value* creekdb_value_create_timestamp(int64_t micros) {
    return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::TIMESTAMP), micros); });
}
creekdb_value* creekdb_value_create_int128(creekdb_int128 v) {
    const auto bits = (static_cast<unsigned __int128>(static_cast<uint64_t>(v.high)) << 64) | v.low;
    return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::INT128), static_cast<__int128>(bits)); });
}
creekdb_value* creekdb_value_create_uint128(creekdb_uint128 v) {
    return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::UINT128), (static_cast<unsigned __int128>(v.high) << 64) | v.low); });
}
creekdb_value* creekdb_value_create_timestamp_sec(int64_t seconds) {
    return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::TIMESTAMP_SEC), seconds); });
}
creekdb_value* creekdb_value_create_timestamp_ms(int64_t millis) {
    return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::TIMESTAMP_MS), millis); });
}
creekdb_value* creekdb_value_create_timestamp_ns(int64_t nanos) {
    return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::TIMESTAMP_NS), nanos); });
}
creekdb_value* creekdb_value_create_timestamp_tz(int64_t micros) {
    return newValue([&]() -> Value { return Value::fixed(LogicalType(TypeID::TIMESTAMP_TZ), micros); });
}
creekdb_value* creekdb_value_create_interval(creekdb_interval v) {
    return newValue([&]() -> Value { return Value::nested(LogicalType(TypeID::INTERVAL),
                                  {Value::fixed(LogicalType(TypeID::INT32), v.months),
                                   Value::fixed(LogicalType(TypeID::INT32), v.days),
                                   Value::fixed(LogicalType(TypeID::INT64), v.micros)}); });
}

creekdb_value* creekdb_value_create_list(const creekdb_value* const* elements, uint64_t count) {
    if (elements == nullptr && count > 0) {
        lastError = "elements is NULL";
        return nullptr;
    }
    try {
        LogicalType elementType;
        std::vector<Value> children;
        for (uint64_t i = 0; i < count; ++i) {
            if (elements[i] == nullptr) {
                lastError = "element " + std::to_string(i) + " is NULL";
                return nullptr;
            }
            const Value& v = elements[i]->value;
            if (!v.isNull() || v.type().id() != TypeID::ANY) {
                if (elementType.id() == TypeID::ANY) {
                    elementType = v.type();
                } else if (v.type() != elementType && !(v.isNull() && v.type().id() == TypeID::ANY)) {
                    lastError = "list elements have different types: " + elementType.toString() + " and " +
                                v.type().toString();
                    return nullptr;
                }
            }
            children.push_back(v);
        }
        return newValue([&]() -> Value { return Value::nested(LogicalType::list(elementType), std::move(children)); });
    } catch (const std::exception& e) {
        lastError = e.what();
        return nullptr;
    }
}

creekdb_value* creekdb_value_create_struct(const char* const* names, const creekdb_value* const* values, uint64_t count) {
    if ((names == nullptr || values == nullptr) && count > 0) {
        lastError = "names or values is NULL";
        return nullptr;
    }
    try {
        std::vector<creekdb::StructField> fields;
        std::vector<Value> children;
        for (uint64_t i = 0; i < count; ++i) {
            if (names[i] == nullptr || values[i] == nullptr) {
                lastError = "field " + std::to_string(i) + " has a NULL name or value";
                return nullptr;
            }
            fields.emplace_back(names[i], values[i]->value.type());
            children.push_back(values[i]->value);
        }
        return newValue([&]() -> Value { return Value::nested(LogicalType::structOf(std::move(fields)), std::move(children)); });
    } catch (const std::exception& e) {
        lastError = e.what();
        return nullptr;
    }
}

creekdb_type_id creekdb_logical_type_get_id(const creekdb_logical_type* type) {
    return type == nullptr ? CREEKDB_TYPE_ANY : typeIdOf(type->type.id());
}

creekdb_state creekdb_logical_type_get_child_type(const creekdb_logical_type* type, creekdb_logical_type** out) {
    if (!checkOut(type, "type") || !checkOut(out, "out")) {
        return CREEKDB_ERROR;
    }
    const TypeID id = type->type.id();
    if (id != TypeID::LIST && id != TypeID::ARRAY && id != TypeID::MAP) {
        return fail(type->type.toString() + " has no child type");
    }
    return guarded([&] {
        *out = new creekdb_logical_type{type->type.childType()};
        return ok();
    });
}

uint64_t creekdb_logical_type_get_array_size(const creekdb_logical_type* type) {
    return type != nullptr && type->type.id() == TypeID::ARRAY ? type->type.arraySize() : 0;
}

uint64_t creekdb_logical_type_get_field_count(const creekdb_logical_type* type) {
    return type != nullptr && (hasFields(type->type.id()) || type->type.id() == TypeID::UNION)
               ? type->type.fields().size()
               : 0;
}

creekdb_state creekdb_logical_type_get_field_name(const creekdb_logical_type* type, uint64_t index, char** out) {
    if (!checkOut(type, "type") || !checkOut(out, "out")) {
        return CREEKDB_ERROR;
    }
    if (index >= creekdb_logical_type_get_field_count(type)) {
        return fail("field " + std::to_string(index) + " is out of range for " + type->type.toString());
    }
    return guarded([&] {
        *out = copyString(type->type.fields()[index].name);
        return ok();
    });
}

creekdb_state creekdb_logical_type_get_field_type(const creekdb_logical_type* type, uint64_t index, creekdb_logical_type** out) {
    if (!checkOut(type, "type") || !checkOut(out, "out")) {
        return CREEKDB_ERROR;
    }
    if (index >= creekdb_logical_type_get_field_count(type)) {
        return fail("field " + std::to_string(index) + " is out of range for " + type->type.toString());
    }
    return guarded([&] {
        *out = new creekdb_logical_type{*type->type.fields()[index].type};
        return ok();
    });
}

uint8_t creekdb_logical_type_get_decimal_precision(const creekdb_logical_type* type) {
    return type == nullptr ? 0 : type->type.precision();
}

uint8_t creekdb_logical_type_get_decimal_scale(const creekdb_logical_type* type) {
    return type == nullptr ? 0 : type->type.scale();
}

char* creekdb_logical_type_to_string(const creekdb_logical_type* type) {
    try {
        return copyString(type == nullptr ? "" : type->type.toString());
    } catch (...) {
        return nullptr;
    }
}

void creekdb_logical_type_destroy(creekdb_logical_type* type) {
    delete type;
}

} // extern "C"
