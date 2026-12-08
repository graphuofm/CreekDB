// Node.js binding (AP-11): N-API over the C API (include/creekdb/creekdb_c.h). The JavaScript surface is
// described in ../index.js. Handles keep their parents alive through shared_ptr, so the garbage
// collector can finalize them in any order and close() on a parent never strands a child.
#include <node_api.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "creekdb/creekdb_c.h"

namespace {

// A JavaScript exception is already pending; unwinds to the entry point.
struct Pending {};
// Becomes a JavaScript Error with code 'CREEKDB_ERROR'.
struct Failure {
    std::string message;
};

void check(napi_env env, napi_status status) {
    if (status == napi_ok) {
        return;
    }
    bool pending = false;
    napi_is_exception_pending(env, &pending);
    if (!pending) {
        const napi_extended_error_info* info = nullptr;
        napi_get_last_error_info(env, &info);
        napi_throw_error(env, nullptr, info && info->error_message ? info->error_message : "N-API call failed");
    }
    throw Pending{};
}

void checkState(creekdb_state state) {
    if (state != CREEKDB_SUCCESS) {
        throw Failure{creekdb_get_last_error()};
    }
}

std::string takeString(char* text) {
    if (text == nullptr) {
        throw Failure{creekdb_get_last_error()};
    }
    std::string out(text);
    creekdb_free(text);
    return out;
}

struct ValueDeleter {
    void operator()(creekdb_value* v) const { creekdb_value_destroy(v); }
};
using ValuePtr = std::unique_ptr<creekdb_value, ValueDeleter>;

struct DatabaseHandle {
    creekdb_database* database;
    ~DatabaseHandle() { creekdb_database_close(database); }
};
struct ConnectionHandle {
    std::shared_ptr<DatabaseHandle> parent;
    creekdb_connection* connection;
    ~ConnectionHandle() { creekdb_connection_close(connection); }
};
struct StatementHandle {
    std::shared_ptr<ConnectionHandle> parent;
    creekdb_prepared_statement* statement;
    ~StatementHandle() { creekdb_prepared_statement_destroy(statement); }
};
struct ResultHandle {
    std::shared_ptr<ConnectionHandle> parent;
    creekdb_query_result* result;
    ~ResultHandle() { creekdb_query_result_destroy(result); }
};

// ---- small N-API helpers

napi_value str(napi_env env, const std::string& s) {
    napi_value out;
    check(env, napi_create_string_utf8(env, s.data(), s.size(), &out));
    return out;
}

napi_value num(napi_env env, double d) {
    napi_value out;
    check(env, napi_create_double(env, d, &out));
    return out;
}

napi_value boolean(napi_env env, bool b) {
    napi_value out;
    check(env, napi_get_boolean(env, b, &out));
    return out;
}

napi_value jsNull(napi_env env) {
    napi_value out;
    check(env, napi_get_null(env, &out));
    return out;
}

napi_value bigI64(napi_env env, int64_t v) {
    napi_value out;
    check(env, napi_create_bigint_int64(env, v, &out));
    return out;
}

napi_value bigU64(napi_env env, uint64_t v) {
    napi_value out;
    check(env, napi_create_bigint_uint64(env, v, &out));
    return out;
}

void setField(napi_env env, napi_value object, const std::string& name, napi_value value) {
    check(env, napi_set_property(env, object, str(env, name), value));
}

std::string toStdString(napi_env env, napi_value value) {
    size_t length = 0;
    check(env, napi_get_value_string_utf8(env, value, nullptr, 0, &length));
    std::string out(length, '\0');
    check(env, napi_get_value_string_utf8(env, value, out.data(), length + 1, &length));
    return out;
}

// Text for the C API, which takes NUL-terminated strings: refuses to truncate silently.
std::string toCString(napi_env env, napi_value value) {
    std::string out = toStdString(env, value);
    if (out.find('\0') != std::string::npos) {
        throw Failure{"a string containing NUL cannot be passed to the database"};
    }
    return out;
}

napi_valuetype typeOf(napi_env env, napi_value value) {
    napi_valuetype type;
    check(env, napi_typeof(env, value, &type));
    return type;
}

struct CallInfo {
    napi_value self = nullptr;
    std::vector<napi_value> args;
    size_t count = 0; // arguments actually passed
    bool has(size_t i) const {
        return i < count;
    }
};

CallInfo callInfo(napi_env env, napi_callback_info info) {
    CallInfo call;
    size_t n = 8;
    call.args.resize(n);
    check(env, napi_get_cb_info(env, info, &n, call.args.data(), &call.self, nullptr));
    call.count = n;
    return call;
}

// A wrapped native handle: close() empties it. Parents stay alive in the children's shared_ptr.
template <typename T> struct Wrapped {
    std::shared_ptr<T> handle;
};

template <typename T> void finalizeWrapped(napi_env, void* data, void*) {
    delete static_cast<Wrapped<T>*>(data);
}

// Tags tell the wrapped kinds apart, so that an unrelated object is an error and not a bad cast.
const napi_type_tag DATABASE_TAG = {0x67676462646174ULL, 0x0a11};
const napi_type_tag CONNECTION_TAG = {0x67676462636f6eULL, 0x0a11};
const napi_type_tag STATEMENT_TAG = {0x6767646273746dULL, 0x0a11};
const napi_type_tag RESULT_TAG = {0x67676462726573ULL, 0x0a11};

template <typename T> const napi_type_tag& tagOf();
template <> const napi_type_tag& tagOf<DatabaseHandle>() { return DATABASE_TAG; }
template <> const napi_type_tag& tagOf<ConnectionHandle>() { return CONNECTION_TAG; }
template <> const napi_type_tag& tagOf<StatementHandle>() { return STATEMENT_TAG; }
template <> const napi_type_tag& tagOf<ResultHandle>() { return RESULT_TAG; }

template <typename T> void wrapInto(napi_env env, napi_value object, std::shared_ptr<T> handle) {
    auto* wrapped = new Wrapped<T>{std::move(handle)};
    check(env, napi_wrap(env, object, wrapped, finalizeWrapped<T>, nullptr, nullptr));
    check(env, napi_type_tag_object(env, object, &tagOf<T>()));
}

template <typename T> Wrapped<T>& wrappedOf(napi_env env, napi_value object, const char* what) {
    bool matches = false;
    if (typeOf(env, object) == napi_object) {
        check(env, napi_check_object_type_tag(env, object, &tagOf<T>(), &matches));
    }
    if (!matches) {
        throw Failure{std::string("expected a ") + what};
    }
    void* data = nullptr;
    check(env, napi_unwrap(env, object, &data));
    return *static_cast<Wrapped<T>*>(data);
}

template <typename T> std::shared_ptr<T> handleOf(napi_env env, napi_value object, const char* what) {
    auto& wrapped = wrappedOf<T>(env, object, what);
    if (!wrapped.handle) {
        throw Failure{std::string("the ") + what + " is closed"};
    }
    return wrapped.handle;
}

// Every native function goes through this: C++ exceptions become JavaScript exceptions.
template <napi_value (*F)(napi_env, const CallInfo&)>
napi_value entry(napi_env env, napi_callback_info info) {
    try {
        return F(env, callInfo(env, info));
    } catch (const Pending&) {
    } catch (const Failure& failure) {
        napi_throw_error(env, "CREEKDB_ERROR", failure.message.c_str());
    } catch (const std::exception& e) {
        napi_throw_error(env, "CREEKDB_ERROR", e.what());
    }
    return nullptr;
}

template <napi_value (*F)(napi_env, const CallInfo&)> napi_property_descriptor method(const char* name) {
    return {name, nullptr, entry<F>, nullptr, nullptr, nullptr, napi_default_method, nullptr};
}

template <napi_value (*F)(napi_env, const CallInfo&)> napi_property_descriptor getter(const char* name) {
    return {name, nullptr, nullptr, entry<F>, nullptr, nullptr, napi_default, nullptr};
}

// ---- database value -> JavaScript

napi_value toJs(napi_env env, const creekdb_value* value);

napi_value childToJs(napi_env env, const creekdb_value* value, uint64_t index) {
    creekdb_value* child = nullptr;
    checkState(creekdb_value_get_child(value, index, &child));
    ValuePtr owned(child);
    return toJs(env, child);
}

// A JavaScript Date (millisecond resolution) carrying the exact time in `micros`, and `nanos` for
// TIMESTAMP_NS. Binding it again uses the exact value.
napi_value timestampToJs(napi_env env, const creekdb_value* value, creekdb_type_id id) {
    int64_t micros = 0;
    int64_t nanos = 0;
    int64_t millis = 0;
    checkState(creekdb_value_get_timestamp_ms(value, &millis));
    napi_value date;
    check(env, napi_create_date(env, static_cast<double>(millis), &date));
    if (id == CREEKDB_TYPE_TIMESTAMP_NS) {
        checkState(creekdb_value_get_timestamp_ns(value, &nanos));
        setField(env, date, "nanos", bigI64(env, nanos));
    }
    if (creekdb_value_get_timestamp(value, &micros) == CREEKDB_SUCCESS) {
        setField(env, date, "micros", bigI64(env, micros));
    } // else out of range in microseconds: the Date alone (SEC / MS far from 1970).
    return date;
}

napi_value toJs(napi_env env, const creekdb_value* value) {
    if (creekdb_value_is_null(value)) {
        return jsNull(env);
    }
    const creekdb_type_id id = creekdb_value_get_type_id(value);
    switch (id) {
    case CREEKDB_TYPE_ANY: return jsNull(env);
    case CREEKDB_TYPE_BOOL: {
        bool v = false;
        checkState(creekdb_value_get_bool(value, &v));
        return boolean(env, v);
    }
    case CREEKDB_TYPE_INT8:
    case CREEKDB_TYPE_INT16:
    case CREEKDB_TYPE_INT32:
    case CREEKDB_TYPE_UINT8:
    case CREEKDB_TYPE_UINT16:
    case CREEKDB_TYPE_UINT32: {
        int64_t v = 0;
        checkState(creekdb_value_get_int64(value, &v));
        return num(env, static_cast<double>(v));
    }
    // 64-bit and wider integers are BigInt: a Number would lose precision above 2^53.
    case CREEKDB_TYPE_INT64: {
        int64_t v = 0;
        checkState(creekdb_value_get_int64(value, &v));
        return bigI64(env, v);
    }
    case CREEKDB_TYPE_UINT64: {
        uint64_t v = 0;
        checkState(creekdb_value_get_uint64(value, &v));
        return bigU64(env, v);
    }
    case CREEKDB_TYPE_INT128: {
        creekdb_int128 v{};
        checkState(creekdb_value_get_int128(value, &v));
        const bool negative = v.high < 0;
        uint64_t words[2] = {v.low, static_cast<uint64_t>(v.high)};
        if (negative) { // two's complement to magnitude
            words[0] = ~words[0] + 1;
            words[1] = ~words[1] + (words[0] == 0 ? 1 : 0);
        }
        napi_value out;
        check(env, napi_create_bigint_words(env, negative ? 1 : 0, 2, words, &out));
        return out;
    }
    case CREEKDB_TYPE_UINT128: {
        creekdb_uint128 v{};
        checkState(creekdb_value_get_uint128(value, &v));
        const uint64_t words[2] = {v.low, v.high};
        napi_value out;
        check(env, napi_create_bigint_words(env, 0, 2, words, &out));
        return out;
    }
    case CREEKDB_TYPE_FLOAT: {
        float v = 0;
        checkState(creekdb_value_get_float(value, &v));
        return num(env, v);
    }
    case CREEKDB_TYPE_DOUBLE: {
        double v = 0;
        checkState(creekdb_value_get_double(value, &v));
        return num(env, v);
    }
    case CREEKDB_TYPE_DECIMAL: { // exact text; a Number could not hold it
        char* text = nullptr;
        checkState(creekdb_value_get_decimal_string(value, &text));
        return str(env, takeString(text));
    }
    case CREEKDB_TYPE_STRING:
    case CREEKDB_TYPE_UUID:
    case CREEKDB_TYPE_JSON: {
        char* text = nullptr;
        checkState(creekdb_value_get_string(value, &text));
        return str(env, takeString(text));
    }
    case CREEKDB_TYPE_BLOB: {
        uint8_t* data = nullptr;
        uint64_t size = 0;
        checkState(creekdb_value_get_blob(value, &data, &size));
        napi_value out;
        void* unused = nullptr;
        const napi_status status = napi_create_buffer_copy(env, size, data, &unused, &out);
        creekdb_free(data);
        check(env, status);
        return out;
    }
    case CREEKDB_TYPE_DATE: {
        int32_t days = 0;
        checkState(creekdb_value_get_date(value, &days));
        napi_value out;
        check(env, napi_create_date(env, days * 86400000.0, &out));
        return out;
    }
    case CREEKDB_TYPE_TIMESTAMP:
    case CREEKDB_TYPE_TIMESTAMP_SEC:
    case CREEKDB_TYPE_TIMESTAMP_MS:
    case CREEKDB_TYPE_TIMESTAMP_NS:
    case CREEKDB_TYPE_TIMESTAMP_TZ: return timestampToJs(env, value, id);
    case CREEKDB_TYPE_INTERVAL: {
        creekdb_interval v{};
        checkState(creekdb_value_get_interval(value, &v));
        napi_value out;
        check(env, napi_create_object(env, &out));
        setField(env, out, "months", num(env, v.months));
        setField(env, out, "days", num(env, v.days));
        setField(env, out, "micros", bigI64(env, v.micros));
        return out;
    }
    case CREEKDB_TYPE_PERIOD: {
        int64_t start = 0, end = 0;
        checkState(creekdb_value_get_period(value, &start, &end));
        napi_value out;
        check(env, napi_create_object(env, &out));
        setField(env, out, "start", bigI64(env, start));
        setField(env, out, "end", bigI64(env, end));
        return out;
    }
    case CREEKDB_TYPE_INTERNAL_ID: { // table ids have 16 bits and offsets 48: both safe as Number
        creekdb_internal_id v{};
        checkState(creekdb_value_get_internal_id(value, &v));
        napi_value out;
        check(env, napi_create_object(env, &out));
        setField(env, out, "tableId", num(env, static_cast<double>(v.table_id)));
        setField(env, out, "offset", num(env, static_cast<double>(v.offset)));
        return out;
    }
    case CREEKDB_TYPE_LIST:
    case CREEKDB_TYPE_ARRAY: {
        const uint64_t count = creekdb_value_get_child_count(value);
        napi_value out;
        check(env, napi_create_array_with_length(env, count, &out));
        for (uint64_t i = 0; i < count; ++i) {
            check(env, napi_set_element(env, out, static_cast<uint32_t>(i), childToJs(env, value, i)));
        }
        return out;
    }
    case CREEKDB_TYPE_MAP: { // keys of any type: an array of {key, value}
        const uint64_t count = creekdb_value_get_child_count(value);
        napi_value out;
        check(env, napi_create_array_with_length(env, count, &out));
        for (uint64_t i = 0; i < count; ++i) {
            check(env, napi_set_element(env, out, static_cast<uint32_t>(i), childToJs(env, value, i)));
        }
        return out;
    }
    case CREEKDB_TYPE_STRUCT:
    case CREEKDB_TYPE_NODE:
    case CREEKDB_TYPE_REL:
    case CREEKDB_TYPE_PATH: {
        napi_value out;
        check(env, napi_create_object(env, &out));
        const uint64_t count = creekdb_value_get_child_count(value);
        for (uint64_t i = 0; i < count; ++i) {
            char* name = nullptr;
            checkState(creekdb_value_get_field_name(value, i, &name));
            setField(env, out, takeString(name), childToJs(env, value, i));
        }
        return out;
    }
    case CREEKDB_TYPE_UNION: {
        char* name = nullptr;
        creekdb_value* member = nullptr;
        checkState(creekdb_value_get_union_member_name(value, &name));
        const std::string tag = takeString(name);
        checkState(creekdb_value_get_union_value(value, &member));
        ValuePtr owned(member);
        napi_value out;
        check(env, napi_create_object(env, &out));
        setField(env, out, "tag", str(env, tag));
        setField(env, out, "value", toJs(env, member));
        return out;
    }
    }
    throw Failure{"unknown value type " + std::to_string(static_cast<int>(id))};
}

// ---- JavaScript -> database value

ValuePtr checked(creekdb_value* value) {
    if (value == nullptr) {
        throw Failure{creekdb_get_last_error()};
    }
    return ValuePtr(value);
}

ValuePtr bigintToValue(napi_env env, napi_value value) {
    int sign = 0;
    size_t count = 0;
    check(env, napi_get_value_bigint_words(env, value, nullptr, &count, nullptr));
    uint64_t words[3] = {0, 0, 0};
    if (count > 2) {
        throw Failure{"a BigInt parameter does not fit in 128 bits"};
    }
    check(env, napi_get_value_bigint_words(env, value, &sign, &count, words));
    constexpr uint64_t TOP = uint64_t{1} << 63;
    if (sign == 0) {
        if (words[1] == 0 && words[0] < TOP) {
            return checked(creekdb_value_create_int64(static_cast<int64_t>(words[0])));
        }
        if (words[1] == 0) {
            return checked(creekdb_value_create_uint64(words[0]));
        }
        if (words[1] < TOP) {
            return checked(creekdb_value_create_int128({words[0], static_cast<int64_t>(words[1])}));
        }
        return checked(creekdb_value_create_uint128({words[0], words[1]}));
    }
    if (words[1] == 0 && words[0] <= TOP) {
        return checked(creekdb_value_create_int64(static_cast<int64_t>(~words[0] + 1)));
    }
    if (words[1] > TOP || (words[1] == TOP && words[0] != 0)) {
        throw Failure{"a BigInt parameter does not fit in 128 bits"};
    }
    const uint64_t low = ~words[0] + 1; // two's complement of the magnitude
    const uint64_t high = ~words[1] + (low == 0 ? 1 : 0);
    return checked(creekdb_value_create_int128({low, static_cast<int64_t>(high)}));
}

ValuePtr toValue(napi_env env, napi_value value);

ValuePtr dateToValue(napi_env env, napi_value value) {
    // A Date read from the database keeps its exact time.
    bool hasNanos = false, hasMicros = false;
    check(env, napi_has_named_property(env, value, "nanos", &hasNanos));
    check(env, napi_has_named_property(env, value, "micros", &hasMicros));
    bool lossless = false;
    int64_t ticks = 0;
    napi_value exact;
    if (hasNanos) {
        check(env, napi_get_named_property(env, value, "nanos", &exact));
        check(env, napi_get_value_bigint_int64(env, exact, &ticks, &lossless));
        return checked(creekdb_value_create_timestamp_ns(ticks));
    }
    if (hasMicros) {
        check(env, napi_get_named_property(env, value, "micros", &exact));
        check(env, napi_get_value_bigint_int64(env, exact, &ticks, &lossless));
        return checked(creekdb_value_create_timestamp(ticks));
    }
    double millis = 0;
    check(env, napi_get_date_value(env, value, &millis));
    if (millis != millis) {
        throw Failure{"an invalid Date cannot be a parameter"};
    }
    return checked(creekdb_value_create_timestamp(static_cast<int64_t>(millis) * 1000));
}

ValuePtr toValue(napi_env env, napi_value value) {
    switch (typeOf(env, value)) {
    case napi_undefined:
    case napi_null: return checked(creekdb_value_create_null());
    case napi_boolean: {
        bool v = false;
        check(env, napi_get_value_bool(env, value, &v));
        return checked(creekdb_value_create_bool(v));
    }
    case napi_number: { // integral Numbers are INT64, the type of Cypher's integer literals
        double v = 0;
        check(env, napi_get_value_double(env, value, &v));
        const bool integral = v >= -9007199254740992.0 && v <= 9007199254740992.0 && v == static_cast<double>(static_cast<int64_t>(v));
        return checked(integral ? creekdb_value_create_int64(static_cast<int64_t>(v)) : creekdb_value_create_double(v));
    }
    case napi_bigint: return bigintToValue(env, value);
    case napi_string: return checked(creekdb_value_create_string(toCString(env, value).c_str()));
    case napi_object: break;
    default: throw Failure{"this JavaScript type cannot be a parameter"};
    }
    bool is = false;
    check(env, napi_is_date(env, value, &is));
    if (is) {
        return dateToValue(env, value);
    }
    check(env, napi_is_buffer(env, value, &is));
    if (is) {
        void* data = nullptr;
        size_t size = 0;
        check(env, napi_get_buffer_info(env, value, &data, &size));
        return checked(creekdb_value_create_blob(static_cast<const uint8_t*>(data), size));
    }
    check(env, napi_is_typedarray(env, value, &is));
    if (is) {
        napi_typedarray_type type;
        size_t size = 0;
        void* data = nullptr;
        check(env, napi_get_typedarray_info(env, value, &type, &size, &data, nullptr, nullptr));
        if (type != napi_uint8_array) {
            throw Failure{"only a Uint8Array or Buffer can be a BLOB parameter"};
        }
        return checked(creekdb_value_create_blob(static_cast<const uint8_t*>(data), size));
    }
    check(env, napi_is_array(env, value, &is));
    if (is) {
        uint32_t count = 0;
        check(env, napi_get_array_length(env, value, &count));
        std::vector<ValuePtr> owned;
        std::vector<const creekdb_value*> elements;
        for (uint32_t i = 0; i < count; ++i) {
            napi_value element;
            check(env, napi_get_element(env, value, i, &element));
            owned.push_back(toValue(env, element));
            elements.push_back(owned.back().get());
        }
        return checked(creekdb_value_create_list(elements.data(), count));
    }
    // A plain object is a STRUCT of its own enumerable string keys.
    napi_value keys;
    check(env, napi_get_all_property_names(env, value, napi_key_own_only,
                   static_cast<napi_key_filter>(napi_key_enumerable | napi_key_skip_symbols),
                   napi_key_numbers_to_strings, &keys));
    uint32_t count = 0;
    check(env, napi_get_array_length(env, keys, &count));
    std::vector<std::string> names;
    std::vector<const char*> namePointers;
    std::vector<ValuePtr> owned;
    std::vector<const creekdb_value*> fields;
    names.reserve(count); // the c_str() pointers must stay valid
    for (uint32_t i = 0; i < count; ++i) {
        napi_value key, field;
        check(env, napi_get_element(env, keys, i, &key));
        check(env, napi_get_property(env, value, key, &field));
        names.push_back(toCString(env, key));
        namePointers.push_back(names.back().c_str());
        owned.push_back(toValue(env, field));
        fields.push_back(owned.back().get());
    }
    return checked(creekdb_value_create_struct(namePointers.data(), fields.data(), count));
}

// ---- bindings

// Per environment, not static: each worker thread that loads the addon has its own classes.
struct InstanceData {
    napi_ref resultConstructor = nullptr;
    napi_ref statementConstructor = nullptr;
};

InstanceData& instanceData(napi_env env) {
    void* data = nullptr;
    check(env, napi_get_instance_data(env, &data));
    return *static_cast<InstanceData*>(data);
}

// `new QueryResult()` from JavaScript gives an empty, closed object; the real ones are made here.
template <typename T> napi_value newWrapped(napi_env env, napi_ref constructor, std::shared_ptr<T> handle) {
    napi_value ctor, object;
    check(env, napi_get_reference_value(env, constructor, &ctor));
    check(env, napi_new_instance(env, ctor, 0, nullptr, &object));
    wrappedOf<T>(env, object, "wrapped object").handle = std::move(handle);
    return object;
}

template <typename T> napi_value emptyConstructor(napi_env env, const CallInfo& call) {
    wrapInto<T>(env, call.self, nullptr);
    return call.self;
}

template <typename T> napi_value closeHandle(napi_env env, const CallInfo& call) {
    wrappedOf<T>(env, call.self, "handle").handle.reset();
    return nullptr;
}

// new Database(path = ':memory:', {gpuMemoryLimit, hostMemoryLimit, readOnly, gpuDevice})
uint64_t optionU64(napi_env env, napi_value options, const char* name, uint64_t otherwise) {
    bool has = false;
    check(env, napi_has_named_property(env, options, name, &has));
    if (!has) {
        return otherwise;
    }
    napi_value field;
    check(env, napi_get_named_property(env, options, name, &field));
    if (typeOf(env, field) == napi_bigint) {
        uint64_t v = 0;
        bool lossless = false;
        check(env, napi_get_value_bigint_uint64(env, field, &v, &lossless));
        return v;
    }
    double d = 0;
    check(env, napi_get_value_double(env, field, &d));
    if (d < 0) {
        throw Failure{std::string(name) + " must not be negative"};
    }
    return static_cast<uint64_t>(d);
}

napi_value databaseNew(napi_env env, const CallInfo& call) {
    std::string path = ":memory:";
    if (call.has(0) && typeOf(env, call.args[0]) != napi_undefined) {
        if (typeOf(env, call.args[0]) != napi_string) {
            throw Failure{"new Database(path, options): the path must be a string"};
        }
        path = toCString(env, call.args[0]);
    }
    creekdb_system_config config = creekdb_default_system_config();
    if (call.has(1) && typeOf(env, call.args[1]) == napi_object) {
        napi_value options = call.args[1];
        config.gpu_memory_limit = optionU64(env, options, "gpuMemoryLimit", config.gpu_memory_limit);
        config.host_memory_limit = optionU64(env, options, "hostMemoryLimit", config.host_memory_limit);
        config.gpu_device = static_cast<int32_t>(optionU64(env, options, "gpuDevice", static_cast<uint64_t>(config.gpu_device)));
        bool has = false;
        check(env, napi_has_named_property(env, options, "readOnly", &has));
        if (has) {
            napi_value field;
            check(env, napi_get_named_property(env, options, "readOnly", &field));
            check(env, napi_get_value_bool(env, field, &config.read_only));
        }
    }
    creekdb_database* database = nullptr;
    char* error = nullptr;
    if (creekdb_database_open(path.c_str(), &config, &database, &error) != CREEKDB_SUCCESS) {
        throw Failure{takeString(error)};
    }
    wrapInto<DatabaseHandle>(env, call.self, std::shared_ptr<DatabaseHandle>(new DatabaseHandle{database}));
    return call.self;
}

// new Connection(database)
napi_value connectionNew(napi_env env, const CallInfo& call) {
    if (!call.has(0)) {
        throw Failure{"new Connection(database): the database is missing"};
    }
    auto database = handleOf<DatabaseHandle>(env, call.args[0], "Database");
    creekdb_connection* connection = nullptr;
    checkState(creekdb_connection_open(database->database, &connection));
    wrapInto<ConnectionHandle>(env, call.self,
        std::shared_ptr<ConnectionHandle>(new ConnectionHandle{std::move(database), connection}));
    return call.self;
}

// A failed query still hands out a result, which only says what went wrong.
napi_value finishResult(napi_env env, const std::shared_ptr<ConnectionHandle>& connection, creekdb_state state,
    creekdb_query_result* result) {
    if (state != CREEKDB_SUCCESS) {
        std::string message = creekdb_get_last_error();
        creekdb_query_result_destroy(result);
        throw Failure{std::move(message)};
    }
    return newWrapped<ResultHandle>(env, instanceData(env).resultConstructor,
        std::shared_ptr<ResultHandle>(new ResultHandle{connection, result}));
}

napi_value connectionQuery(napi_env env, const CallInfo& call) {
    auto connection = handleOf<ConnectionHandle>(env, call.self, "Connection");
    if (!call.has(0) || typeOf(env, call.args[0]) != napi_string) {
        throw Failure{"query(text): the query must be a string"};
    }
    const std::string text = toCString(env, call.args[0]);
    creekdb_query_result* result = nullptr;
    const creekdb_state state = creekdb_connection_query(connection->connection, text.c_str(), &result);
    return finishResult(env, connection, state, result);
}

napi_value connectionPrepare(napi_env env, const CallInfo& call) {
    auto connection = handleOf<ConnectionHandle>(env, call.self, "Connection");
    if (!call.has(0) || typeOf(env, call.args[0]) != napi_string) {
        throw Failure{"prepare(text): the query must be a string"};
    }
    const std::string text = toCString(env, call.args[0]);
    creekdb_prepared_statement* statement = nullptr;
    if (creekdb_connection_prepare(connection->connection, text.c_str(), &statement) != CREEKDB_SUCCESS) {
        std::string message = creekdb_get_last_error();
        creekdb_prepared_statement_destroy(statement);
        throw Failure{std::move(message)};
    }
    return newWrapped<StatementHandle>(env, instanceData(env).statementConstructor,
        std::shared_ptr<StatementHandle>(new StatementHandle{connection, statement}));
}

void bindParameters(napi_env env, creekdb_prepared_statement* statement, napi_value parameters) {
    if (typeOf(env, parameters) != napi_object) {
        throw Failure{"parameters must be an object of name: value"};
    }
    napi_value keys;
    check(env, napi_get_all_property_names(env, parameters, napi_key_own_only,
                   static_cast<napi_key_filter>(napi_key_enumerable | napi_key_skip_symbols),
                   napi_key_numbers_to_strings, &keys));
    uint32_t count = 0;
    check(env, napi_get_array_length(env, keys, &count));
    for (uint32_t i = 0; i < count; ++i) {
        napi_value key, field;
        check(env, napi_get_element(env, keys, i, &key));
        check(env, napi_get_property(env, parameters, key, &field));
        const ValuePtr value = toValue(env, field);
        checkState(creekdb_prepared_statement_bind_value(statement, toCString(env, key).c_str(), value.get()));
    }
}

// connection.execute(statement, parameters?)
napi_value connectionExecute(napi_env env, const CallInfo& call) {
    auto connection = handleOf<ConnectionHandle>(env, call.self, "Connection");
    if (!call.has(0)) {
        throw Failure{"execute(statement, parameters): the statement is missing"};
    }
    auto statement = handleOf<StatementHandle>(env, call.args[0], "PreparedStatement");
    if (call.has(1)) {
        bindParameters(env, statement->statement, call.args[1]);
    }
    creekdb_query_result* result = nullptr;
    const creekdb_state state = creekdb_connection_execute(connection->connection, statement->statement, &result);
    return finishResult(env, connection, state, result);
}

// connection.executeBatch(statement, parameterSets?): the sets given here and those already added
// with statement.addBatch(). The result has a leading BigInt column "q", the index of the set.
// The batch is empty afterwards, as with JDBC.
napi_value connectionExecuteBatch(napi_env env, const CallInfo& call) {
    auto connection = handleOf<ConnectionHandle>(env, call.self, "Connection");
    if (!call.has(0)) {
        throw Failure{"executeBatch(statement, parameterSets): the statement is missing"};
    }
    auto statement = handleOf<StatementHandle>(env, call.args[0], "PreparedStatement");
    if (call.has(1)) {
        bool isArray = false;
        check(env, napi_is_array(env, call.args[1], &isArray));
        if (!isArray) {
            throw Failure{"executeBatch: parameter sets must be an array of objects"};
        }
        uint32_t count = 0;
        check(env, napi_get_array_length(env, call.args[1], &count));
        try {
            for (uint32_t i = 0; i < count; ++i) {
                napi_value set;
                check(env, napi_get_element(env, call.args[1], i, &set));
                creekdb_prepared_statement_clear_bindings(statement->statement);
                bindParameters(env, statement->statement, set);
                checkState(creekdb_prepared_statement_add_batch(statement->statement));
            }
        } catch (...) { // a bad set does not leave the earlier ones for the next executeBatch
            creekdb_prepared_statement_clear_batch(statement->statement);
            throw;
        }
    }
    creekdb_query_result* result = nullptr;
    const creekdb_state state = creekdb_connection_execute_batch(connection->connection, statement->statement, &result);
    creekdb_prepared_statement_clear_batch(statement->statement);
    return finishResult(env, connection, state, result);
}

napi_value connectionSetQueryTimeout(napi_env env, const CallInfo& call) {
    auto connection = handleOf<ConnectionHandle>(env, call.self, "Connection");
    double ms = 0;
    if (call.has(0)) {
        check(env, napi_get_value_double(env, call.args[0], &ms));
    }
    creekdb_connection_set_query_timeout(connection->connection, static_cast<uint64_t>(ms));
    return nullptr;
}

napi_value connectionInterrupt(napi_env env, const CallInfo& call) {
    creekdb_connection_interrupt(handleOf<ConnectionHandle>(env, call.self, "Connection")->connection);
    return nullptr;
}

// statement.bind(name, value) or statement.bind({name: value, ...})
napi_value statementBind(napi_env env, const CallInfo& call) {
    auto statement = handleOf<StatementHandle>(env, call.self, "PreparedStatement");
    if (call.count == 2) {
        const ValuePtr value = toValue(env, call.args[1]);
        checkState(creekdb_prepared_statement_bind_value(statement->statement, toCString(env, call.args[0]).c_str(), value.get()));
    } else if (call.count == 1) {
        bindParameters(env, statement->statement, call.args[0]);
    } else {
        throw Failure{"bind(name, value) or bind({name: value})"};
    }
    return call.self;
}

napi_value statementClearBindings(napi_env env, const CallInfo& call) {
    creekdb_prepared_statement_clear_bindings(handleOf<StatementHandle>(env, call.self, "PreparedStatement")->statement);
    return call.self;
}

// statement.addBatch(parameters?): adds the current bindings, after applying `parameters`.
napi_value statementAddBatch(napi_env env, const CallInfo& call) {
    auto statement = handleOf<StatementHandle>(env, call.self, "PreparedStatement");
    if (call.has(0)) {
        bindParameters(env, statement->statement, call.args[0]);
    }
    checkState(creekdb_prepared_statement_add_batch(statement->statement));
    return call.self;
}

napi_value statementClearBatch(napi_env env, const CallInfo& call) {
    creekdb_prepared_statement_clear_batch(handleOf<StatementHandle>(env, call.self, "PreparedStatement")->statement);
    return call.self;
}

napi_value statementBatchSize(napi_env env, const CallInfo& call) {
    auto statement = handleOf<StatementHandle>(env, call.self, "PreparedStatement");
    return num(env, static_cast<double>(creekdb_prepared_statement_get_batch_size(statement->statement)));
}

// ---- results

napi_value resultNumRows(napi_env env, const CallInfo& call) {
    return num(env, static_cast<double>(creekdb_query_result_get_num_rows(handleOf<ResultHandle>(env, call.self, "QueryResult")->result)));
}

napi_value resultNumColumns(napi_env env, const CallInfo& call) {
    return num(env, static_cast<double>(creekdb_query_result_get_num_columns(handleOf<ResultHandle>(env, call.self, "QueryResult")->result)));
}

std::vector<std::string> columnNames(creekdb_query_result* result) {
    std::vector<std::string> names;
    const uint64_t count = creekdb_query_result_get_num_columns(result);
    for (uint64_t i = 0; i < count; ++i) {
        char* name = nullptr;
        checkState(creekdb_query_result_get_column_name(result, i, &name));
        names.push_back(takeString(name));
    }
    return names;
}

napi_value resultColumns(napi_env env, const CallInfo& call) {
    const auto names = columnNames(handleOf<ResultHandle>(env, call.self, "QueryResult")->result);
    napi_value out;
    check(env, napi_create_array_with_length(env, names.size(), &out));
    for (size_t i = 0; i < names.size(); ++i) {
        check(env, napi_set_element(env, out, static_cast<uint32_t>(i), str(env, names[i])));
    }
    return out;
}

napi_value resultColumnTypes(napi_env env, const CallInfo& call) {
    auto result = handleOf<ResultHandle>(env, call.self, "QueryResult")->result;
    const uint64_t count = creekdb_query_result_get_num_columns(result);
    napi_value out;
    check(env, napi_create_array_with_length(env, count, &out));
    for (uint64_t i = 0; i < count; ++i) {
        creekdb_logical_type* type = nullptr;
        checkState(creekdb_query_result_get_column_type(result, i, &type));
        std::string text = takeString(creekdb_logical_type_to_string(type));
        creekdb_logical_type_destroy(type);
        check(env, napi_set_element(env, out, static_cast<uint32_t>(i), str(env, text)));
    }
    return out;
}

napi_value resultCompileTime(napi_env env, const CallInfo& call) {
    return num(env, creekdb_query_result_get_compile_time_ms(handleOf<ResultHandle>(env, call.self, "QueryResult")->result));
}

napi_value resultExecutionTime(napi_env env, const CallInfo& call) {
    return num(env, creekdb_query_result_get_execution_time_ms(handleOf<ResultHandle>(env, call.self, "QueryResult")->result));
}

napi_value resultGetValue(napi_env env, const CallInfo& call) {
    auto result = handleOf<ResultHandle>(env, call.self, "QueryResult")->result;
    double row = 0, column = 0;
    check(env, napi_get_value_double(env, call.args[0], &row));
    check(env, napi_get_value_double(env, call.args[1], &column));
    creekdb_value* value = nullptr;
    checkState(creekdb_query_result_get_value(result, static_cast<uint64_t>(row), static_cast<uint64_t>(column), &value));
    ValuePtr owned(value);
    return toJs(env, value);
}

napi_value resultHasNext(napi_env env, const CallInfo& call) {
    return boolean(env, creekdb_query_result_has_next(handleOf<ResultHandle>(env, call.self, "QueryResult")->result));
}

// The next row as an array, null after the last.
napi_value resultNext(napi_env env, const CallInfo& call) {
    auto result = handleOf<ResultHandle>(env, call.self, "QueryResult")->result;
    if (!creekdb_query_result_has_next(result)) {
        return jsNull(env);
    }
    creekdb_flat_tuple* tuple = nullptr;
    checkState(creekdb_query_result_get_next(result, &tuple));
    std::unique_ptr<creekdb_flat_tuple, void (*)(creekdb_flat_tuple*)> owned(tuple, creekdb_flat_tuple_destroy);
    const uint64_t count = creekdb_flat_tuple_get_num_values(tuple);
    napi_value row;
    check(env, napi_create_array_with_length(env, count, &row));
    for (uint64_t i = 0; i < count; ++i) {
        creekdb_value* value = nullptr;
        checkState(creekdb_flat_tuple_get_value(tuple, i, &value));
        ValuePtr ownedValue(value);
        check(env, napi_set_element(env, row, static_cast<uint32_t>(i), toJs(env, value)));
    }
    return row;
}

napi_value resultReset(napi_env env, const CallInfo& call) {
    creekdb_query_result_reset_iterator(handleOf<ResultHandle>(env, call.self, "QueryResult")->result);
    return call.self;
}

napi_value resultToString(napi_env env, const CallInfo& call) {
    auto& wrapped = wrappedOf<ResultHandle>(env, call.self, "QueryResult");
    if (!wrapped.handle) {
        return str(env, "[closed QueryResult]");
    }
    return str(env, takeString(creekdb_query_result_to_string(wrapped.handle->result)));
}

napi_value resultHasNextResult(napi_env env, const CallInfo& call) {
    return boolean(env, creekdb_query_result_has_next_query_result(handleOf<ResultHandle>(env, call.self, "QueryResult")->result));
}

// The result of the next statement of a multi-statement query, null after the last.
napi_value resultNextResult(napi_env env, const CallInfo& call) {
    auto handle = handleOf<ResultHandle>(env, call.self, "QueryResult");
    if (!creekdb_query_result_has_next_query_result(handle->result)) {
        return jsNull(env);
    }
    creekdb_query_result* next = nullptr;
    checkState(creekdb_query_result_get_next_query_result(handle->result, &next));
    return newWrapped<ResultHandle>(env, instanceData(env).resultConstructor,
        std::shared_ptr<ResultHandle>(new ResultHandle{handle->parent, next}));
}

napi_value version(napi_env env, const CallInfo&) {
    return str(env, creekdb_get_version());
}

napi_value defineClass(napi_env env, napi_value exports, const char* name, napi_callback constructor,
    const std::vector<napi_property_descriptor>& members, napi_ref* outRef = nullptr) {
    napi_value cls;
    check(env, napi_define_class(env, name, NAPI_AUTO_LENGTH, constructor, nullptr, members.size(), members.data(), &cls));
    check(env, napi_set_named_property(env, exports, name, cls));
    if (outRef != nullptr) {
        check(env, napi_create_reference(env, cls, 1, outRef));
    }
    return cls;
}

napi_value init(napi_env env, napi_value exports) {
    try {
        auto* data = new InstanceData;
        check(env, napi_set_instance_data(env, data,
                       [](napi_env finalizing, void* instance, void*) {
                           auto* d = static_cast<InstanceData*>(instance);
                           napi_delete_reference(finalizing, d->resultConstructor);
                           napi_delete_reference(finalizing, d->statementConstructor);
                           delete d;
                       },
                       nullptr));
        defineClass(env, exports, "Database", entry<databaseNew>, {method<closeHandle<DatabaseHandle>>("close")});
        defineClass(env, exports, "Connection", entry<connectionNew>,
            {method<connectionQuery>("query"), method<connectionPrepare>("prepare"),
                method<connectionExecute>("execute"), method<connectionExecuteBatch>("executeBatch"),
                method<connectionSetQueryTimeout>("setQueryTimeout"), method<connectionInterrupt>("interrupt"),
                method<closeHandle<ConnectionHandle>>("close")});
        defineClass(env, exports, "PreparedStatement", entry<emptyConstructor<StatementHandle>>,
            {method<statementBind>("bind"), method<statementClearBindings>("clearBindings"),
                method<statementAddBatch>("addBatch"), method<statementClearBatch>("clearBatch"),
                getter<statementBatchSize>("batchSize"), method<closeHandle<StatementHandle>>("close")},
            &data->statementConstructor);
        defineClass(env, exports, "QueryResult", entry<emptyConstructor<ResultHandle>>,
            {getter<resultNumRows>("numRows"), getter<resultNumColumns>("numColumns"),
                getter<resultColumns>("columns"), getter<resultColumnTypes>("columnTypes"),
                getter<resultCompileTime>("compileTimeMs"), getter<resultExecutionTime>("executionTimeMs"),
                method<resultGetValue>("getValue"), method<resultHasNext>("hasNext"), method<resultNext>("next"),
                method<resultReset>("resetIterator"), method<resultToString>("toString"),
                method<resultHasNextResult>("hasNextResult"), method<resultNextResult>("nextResult"),
                method<closeHandle<ResultHandle>>("close")},
            &data->resultConstructor);
        napi_value versionFunction;
        check(env, napi_create_function(env, "version", NAPI_AUTO_LENGTH, entry<version>, nullptr, &versionFunction));
        check(env, napi_set_named_property(env, exports, "version", versionFunction));
    } catch (const Pending&) {
    }
    return exports;
}

} // namespace

NAPI_MODULE(creekdb_node, init)
