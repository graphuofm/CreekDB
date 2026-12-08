// Java binding (AP-12): the native methods of org.creekdb.Native, one for each C API function
// used. Handles are jlongs; all type conversion lives on the Java side. On CREEKDB_ERROR a method throws
// org.creekdb.CreekdbException with creekdb_get_last_error(), read on the same thread as the failure.
#include <jni.h>

#include <cstdint>
#include <string>
#include <vector>

#include "creekdb/creekdb_c.h"

namespace {

template <typename T> T* ptr(jlong handle) {
    return reinterpret_cast<T*>(static_cast<intptr_t>(handle));
}

template <typename T> jlong toHandle(T* pointer) {
    return static_cast<jlong>(reinterpret_cast<intptr_t>(pointer));
}

void throwMessage(JNIEnv* env, const char* message) {
    if (env->ExceptionCheck()) {
        return; // a Java exception is already on its way
    }
    jclass cls = env->FindClass("org/creekdb/CreekdbException");
    if (cls != nullptr) {
        env->ThrowNew(cls, message);
    }
}

void throwLast(JNIEnv* env) {
    throwMessage(env, creekdb_get_last_error());
}

// Java strings as UTF-8. GetStringUTFChars gives "modified UTF-8", which is wrong for U+0000 and
// characters beyond the BMP, so go through String.getBytes. ok = false: an exception is pending.
struct Utf8 {
    std::string text;
    bool ok = false;
    Utf8(JNIEnv* env, jstring s) {
        if (s == nullptr) {
            throwMessage(env, "a string argument is null");
            return;
        }
        if (env->PushLocalFrame(8) != JNI_OK) {
            return;
        }
        jclass cls = env->GetObjectClass(s);
        jmethodID getBytes = env->GetMethodID(cls, "getBytes", "(Ljava/lang/String;)[B");
        jstring charset = env->NewStringUTF("UTF-8");
        auto bytes = static_cast<jbyteArray>(env->CallObjectMethod(s, getBytes, charset));
        if (env->ExceptionCheck()) {
            env->PopLocalFrame(nullptr);
            return;
        }
        const jsize size = env->GetArrayLength(bytes);
        text.resize(static_cast<size_t>(size));
        env->GetByteArrayRegion(bytes, 0, size, reinterpret_cast<jbyte*>(text.data()));
        env->PopLocalFrame(nullptr);
        if (text.find('\0') != std::string::npos) {
            throwMessage(env, "a string containing NUL cannot be passed to the database");
            return;
        }
        ok = true;
    }
    const char* c_str() const { return text.c_str(); }
};

// Library text (valid UTF-8) to a Java string, through the String(byte[], String) constructor.
jstring toJava(JNIEnv* env, const char* text, size_t size) {
    jbyteArray bytes = env->NewByteArray(static_cast<jsize>(size));
    if (bytes == nullptr) {
        return nullptr;
    }
    env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(size), reinterpret_cast<const jbyte*>(text));
    jclass cls = env->FindClass("java/lang/String");
    jmethodID constructor = env->GetMethodID(cls, "<init>", "([BLjava/lang/String;)V");
    jstring charset = env->NewStringUTF("UTF-8");
    return static_cast<jstring>(env->NewObject(cls, constructor, bytes, charset));
}

jstring toJava(JNIEnv* env, const char* text) {
    return toJava(env, text, std::char_traits<char>::length(text));
}

// A library-allocated string, or the pending last error if it is NULL.
jstring takeString(JNIEnv* env, char* text) {
    if (text == nullptr) {
        throwLast(env);
        return nullptr;
    }
    jstring out = toJava(env, text);
    creekdb_free(text);
    return out;
}

template <typename F> jstring stringOut(JNIEnv* env, F call) {
    char* text = nullptr;
    if (call(&text) != CREEKDB_SUCCESS) {
        throwLast(env);
        return nullptr;
    }
    return takeString(env, text);
}

template <typename T, typename F> T valueOut(JNIEnv* env, F call) {
    T out{};
    if (call(&out) != CREEKDB_SUCCESS) {
        throwLast(env);
        return T{};
    }
    return out;
}

jlongArray longs(JNIEnv* env, std::initializer_list<jlong> values) {
    jlongArray out = env->NewLongArray(static_cast<jsize>(values.size()));
    if (out != nullptr) {
        env->SetLongArrayRegion(out, 0, static_cast<jsize>(values.size()), values.begin());
    }
    return out;
}

// A failed query or statement hands out a handle that only says what went wrong.
jlong finishResult(JNIEnv* env, creekdb_state state, creekdb_query_result* result) {
    if (state != CREEKDB_SUCCESS) {
        throwLast(env);
        creekdb_query_result_destroy(result);
        return 0;
    }
    return toHandle(result);
}

jlong checkedValue(JNIEnv* env, creekdb_value* value) {
    if (value == nullptr) {
        throwLast(env);
    }
    return toHandle(value);
}

} // namespace

#define NATIVE(ret, name) extern "C" JNIEXPORT ret JNICALL Java_org_creekdb_Native_##name
#define ARGS JNIEnv* env, jclass

// ---- library, database, connection

NATIVE(jstring, version)(ARGS) {
    return toJava(env, creekdb_get_version());
}

NATIVE(jlong, databaseOpen)(ARGS, jstring path, jlong gpuMemoryLimit, jlong hostMemoryLimit, jboolean readOnly, jint gpuDevice) {
    const Utf8 text(env, path);
    if (!text.ok) {
        return 0;
    }
    creekdb_system_config config = creekdb_default_system_config();
    config.gpu_memory_limit = static_cast<uint64_t>(gpuMemoryLimit);
    config.host_memory_limit = static_cast<uint64_t>(hostMemoryLimit);
    config.read_only = readOnly;
    config.gpu_device = gpuDevice;
    creekdb_database* database = nullptr;
    char* error = nullptr;
    if (creekdb_database_open(text.c_str(), &config, &database, &error) != CREEKDB_SUCCESS) {
        if (error != nullptr) {
            throwMessage(env, error);
            creekdb_free(error);
        } else {
            throwLast(env);
        }
        return 0;
    }
    return toHandle(database);
}

NATIVE(void, databaseClose)(ARGS, jlong database) {
    (void)env;
    creekdb_database_close(ptr<creekdb_database>(database));
}

NATIVE(jlong, connectionOpen)(ARGS, jlong database) {
    return toHandle(valueOut<creekdb_connection*>(env, [&](creekdb_connection** out) { return creekdb_connection_open(ptr<creekdb_database>(database), out); }));
}

NATIVE(void, connectionClose)(ARGS, jlong connection) {
    (void)env;
    creekdb_connection_close(ptr<creekdb_connection>(connection));
}

NATIVE(jlong, connectionQuery)(ARGS, jlong connection, jstring query) {
    const Utf8 text(env, query);
    if (!text.ok) {
        return 0;
    }
    creekdb_query_result* result = nullptr;
    const creekdb_state state = creekdb_connection_query(ptr<creekdb_connection>(connection), text.c_str(), &result);
    return finishResult(env, state, result);
}

NATIVE(void, connectionSetQueryTimeout)(ARGS, jlong connection, jlong timeoutMs) {
    (void)env;
    creekdb_connection_set_query_timeout(ptr<creekdb_connection>(connection), static_cast<uint64_t>(timeoutMs));
}

NATIVE(void, connectionInterrupt)(ARGS, jlong connection) {
    (void)env;
    creekdb_connection_interrupt(ptr<creekdb_connection>(connection));
}

NATIVE(jlong, connectionPrepare)(ARGS, jlong connection, jstring query) {
    const Utf8 text(env, query);
    if (!text.ok) {
        return 0;
    }
    creekdb_prepared_statement* statement = nullptr;
    if (creekdb_connection_prepare(ptr<creekdb_connection>(connection), text.c_str(), &statement) != CREEKDB_SUCCESS) {
        throwLast(env);
        creekdb_prepared_statement_destroy(statement);
        return 0;
    }
    return toHandle(statement);
}

NATIVE(jlong, connectionExecute)(ARGS, jlong connection, jlong statement) {
    creekdb_query_result* result = nullptr;
    const creekdb_state state = creekdb_connection_execute(ptr<creekdb_connection>(connection), ptr<creekdb_prepared_statement>(statement), &result);
    return finishResult(env, state, result);
}

NATIVE(jlong, connectionExecuteBatch)(ARGS, jlong connection, jlong statement) {
    creekdb_query_result* result = nullptr;
    const creekdb_state state = creekdb_connection_execute_batch(ptr<creekdb_connection>(connection), ptr<creekdb_prepared_statement>(statement), &result);
    return finishResult(env, state, result);
}

// ---- prepared statements

NATIVE(void, statementDestroy)(ARGS, jlong statement) {
    (void)env;
    creekdb_prepared_statement_destroy(ptr<creekdb_prepared_statement>(statement));
}

NATIVE(void, statementBindValue)(ARGS, jlong statement, jstring name, jlong value) {
    const Utf8 text(env, name);
    if (text.ok && creekdb_prepared_statement_bind_value(ptr<creekdb_prepared_statement>(statement), text.c_str(), ptr<creekdb_value>(value)) != CREEKDB_SUCCESS) {
        throwLast(env);
    }
}

NATIVE(void, statementClearBindings)(ARGS, jlong statement) {
    (void)env;
    creekdb_prepared_statement_clear_bindings(ptr<creekdb_prepared_statement>(statement));
}

NATIVE(void, statementAddBatch)(ARGS, jlong statement) {
    if (creekdb_prepared_statement_add_batch(ptr<creekdb_prepared_statement>(statement)) != CREEKDB_SUCCESS) {
        throwLast(env);
    }
}

NATIVE(jlong, statementBatchSize)(ARGS, jlong statement) {
    (void)env;
    return static_cast<jlong>(creekdb_prepared_statement_get_batch_size(ptr<creekdb_prepared_statement>(statement)));
}

NATIVE(void, statementClearBatch)(ARGS, jlong statement) {
    (void)env;
    creekdb_prepared_statement_clear_batch(ptr<creekdb_prepared_statement>(statement));
}

// ---- results

NATIVE(void, resultDestroy)(ARGS, jlong result) {
    (void)env;
    creekdb_query_result_destroy(ptr<creekdb_query_result>(result));
}

NATIVE(jlong, resultNumColumns)(ARGS, jlong result) {
    (void)env;
    return static_cast<jlong>(creekdb_query_result_get_num_columns(ptr<creekdb_query_result>(result)));
}

NATIVE(jlong, resultNumRows)(ARGS, jlong result) {
    (void)env;
    return static_cast<jlong>(creekdb_query_result_get_num_rows(ptr<creekdb_query_result>(result)));
}

NATIVE(jstring, resultColumnName)(ARGS, jlong result, jlong column) {
    return stringOut(env, [&](char** out) { return creekdb_query_result_get_column_name(ptr<creekdb_query_result>(result), static_cast<uint64_t>(column), out); });
}

NATIVE(jlong, resultColumnType)(ARGS, jlong result, jlong column) {
    return toHandle(valueOut<creekdb_logical_type*>(env, [&](creekdb_logical_type** out) { return creekdb_query_result_get_column_type(ptr<creekdb_query_result>(result), static_cast<uint64_t>(column), out); }));
}

NATIVE(jlong, resultValue)(ARGS, jlong result, jlong row, jlong column) {
    return toHandle(valueOut<creekdb_value*>(env, [&](creekdb_value** out) { return creekdb_query_result_get_value(ptr<creekdb_query_result>(result), static_cast<uint64_t>(row), static_cast<uint64_t>(column), out); }));
}

NATIVE(jdouble, resultCompileTimeMs)(ARGS, jlong result) {
    (void)env;
    return creekdb_query_result_get_compile_time_ms(ptr<creekdb_query_result>(result));
}

NATIVE(jdouble, resultExecutionTimeMs)(ARGS, jlong result) {
    (void)env;
    return creekdb_query_result_get_execution_time_ms(ptr<creekdb_query_result>(result));
}

NATIVE(jstring, resultToString)(ARGS, jlong result) {
    return takeString(env, creekdb_query_result_to_string(ptr<creekdb_query_result>(result)));
}

NATIVE(jboolean, resultHasNextResult)(ARGS, jlong result) {
    (void)env;
    return creekdb_query_result_has_next_query_result(ptr<creekdb_query_result>(result));
}

NATIVE(jlong, resultNextResult)(ARGS, jlong result) {
    return toHandle(valueOut<creekdb_query_result*>(env, [&](creekdb_query_result** out) { return creekdb_query_result_get_next_query_result(ptr<creekdb_query_result>(result), out); }));
}

// ---- values

NATIVE(void, valueDestroy)(ARGS, jlong value) {
    (void)env;
    creekdb_value_destroy(ptr<creekdb_value>(value));
}

NATIVE(jboolean, valueIsNull)(ARGS, jlong value) {
    (void)env;
    return creekdb_value_is_null(ptr<creekdb_value>(value));
}

NATIVE(jint, valueTypeId)(ARGS, jlong value) {
    (void)env;
    return static_cast<jint>(creekdb_value_get_type_id(ptr<creekdb_value>(value)));
}

NATIVE(jboolean, valueBool)(ARGS, jlong value) {
    return valueOut<bool>(env, [&](bool* out) { return creekdb_value_get_bool(ptr<creekdb_value>(value), out); });
}

NATIVE(jlong, valueInt64)(ARGS, jlong value) {
    return valueOut<int64_t>(env, [&](int64_t* out) { return creekdb_value_get_int64(ptr<creekdb_value>(value), out); });
}

// The bits of a UINT64.
NATIVE(jlong, valueUint64)(ARGS, jlong value) {
    return static_cast<jlong>(valueOut<uint64_t>(env, [&](uint64_t* out) { return creekdb_value_get_uint64(ptr<creekdb_value>(value), out); }));
}

// INT128 and UINT128 as decimal text.
NATIVE(jstring, valueInt128Text)(ARGS, jlong value) {
    const auto v = ptr<creekdb_value>(value);
    if (creekdb_value_get_type_id(v) == CREEKDB_TYPE_UINT128) {
        creekdb_uint128 out{};
        if (creekdb_value_get_uint128(v, &out) != CREEKDB_SUCCESS) {
            throwLast(env);
            return nullptr;
        }
        return takeString(env, creekdb_uint128_to_string(out));
    }
    creekdb_int128 out{};
    if (creekdb_value_get_int128(v, &out) != CREEKDB_SUCCESS) {
        throwLast(env);
        return nullptr;
    }
    return takeString(env, creekdb_int128_to_string(out));
}

NATIVE(jfloat, valueFloat)(ARGS, jlong value) {
    return valueOut<float>(env, [&](float* out) { return creekdb_value_get_float(ptr<creekdb_value>(value), out); });
}

NATIVE(jdouble, valueDouble)(ARGS, jlong value) {
    return valueOut<double>(env, [&](double* out) { return creekdb_value_get_double(ptr<creekdb_value>(value), out); });
}

NATIVE(jstring, valueDecimalText)(ARGS, jlong value) {
    return stringOut(env, [&](char** out) { return creekdb_value_get_decimal_string(ptr<creekdb_value>(value), out); });
}

NATIVE(jstring, valueString)(ARGS, jlong value) {
    return stringOut(env, [&](char** out) { return creekdb_value_get_string(ptr<creekdb_value>(value), out); });
}

NATIVE(jbyteArray, valueBlob)(ARGS, jlong value) {
    uint8_t* data = nullptr;
    uint64_t size = 0;
    if (creekdb_value_get_blob(ptr<creekdb_value>(value), &data, &size) != CREEKDB_SUCCESS) {
        throwLast(env);
        return nullptr;
    }
    jbyteArray out = env->NewByteArray(static_cast<jsize>(size));
    if (out != nullptr) {
        env->SetByteArrayRegion(out, 0, static_cast<jsize>(size), reinterpret_cast<const jbyte*>(data));
    }
    creekdb_free(data);
    return out;
}

NATIVE(jint, valueDate)(ARGS, jlong value) {
    return valueOut<int32_t>(env, [&](int32_t* out) { return creekdb_value_get_date(ptr<creekdb_value>(value), out); });
}

// Exact time as {seconds, nanos}, whatever the unit of the timestamp type, with 0 <= nanos < 10^9.
NATIVE(jlongArray, valueTimestamp)(ARGS, jlong value) {
    const auto v = ptr<creekdb_value>(value);
    const creekdb_type_id id = creekdb_value_get_type_id(v);
    int64_t ticks = 0;
    int64_t perSecond = 1;
    creekdb_state state;
    switch (id) {
    case CREEKDB_TYPE_TIMESTAMP_SEC: state = creekdb_value_get_timestamp_sec(v, &ticks); break;
    case CREEKDB_TYPE_TIMESTAMP_MS: state = creekdb_value_get_timestamp_ms(v, &ticks); perSecond = 1000; break;
    case CREEKDB_TYPE_TIMESTAMP_NS: state = creekdb_value_get_timestamp_ns(v, &ticks); perSecond = 1000000000; break;
    default: state = creekdb_value_get_timestamp(v, &ticks); perSecond = 1000000; break;
    }
    if (state != CREEKDB_SUCCESS) {
        throwLast(env);
        return nullptr;
    }
    int64_t seconds = ticks / perSecond;
    int64_t rest = ticks % perSecond;
    if (rest < 0) {
        rest += perSecond;
        seconds -= 1;
    }
    return longs(env, {seconds, rest * (1000000000 / perSecond)});
}

NATIVE(jlongArray, valueInterval)(ARGS, jlong value) {
    creekdb_interval v{};
    if (creekdb_value_get_interval(ptr<creekdb_value>(value), &v) != CREEKDB_SUCCESS) {
        throwLast(env);
        return nullptr;
    }
    return longs(env, {v.months, v.days, v.micros});
}

NATIVE(jlongArray, valuePeriod)(ARGS, jlong value) {
    int64_t start = 0, end = 0;
    if (creekdb_value_get_period(ptr<creekdb_value>(value), &start, &end) != CREEKDB_SUCCESS) {
        throwLast(env);
        return nullptr;
    }
    return longs(env, {start, end});
}

NATIVE(jlongArray, valueInternalId)(ARGS, jlong value) {
    creekdb_internal_id v{};
    if (creekdb_value_get_internal_id(ptr<creekdb_value>(value), &v) != CREEKDB_SUCCESS) {
        throwLast(env);
        return nullptr;
    }
    return longs(env, {static_cast<jlong>(v.table_id), static_cast<jlong>(v.offset)});
}

NATIVE(jstring, valueUnionMemberName)(ARGS, jlong value) {
    return stringOut(env, [&](char** out) { return creekdb_value_get_union_member_name(ptr<creekdb_value>(value), out); });
}

NATIVE(jlong, valueUnionValue)(ARGS, jlong value) {
    return toHandle(valueOut<creekdb_value*>(env, [&](creekdb_value** out) { return creekdb_value_get_union_value(ptr<creekdb_value>(value), out); }));
}

NATIVE(jlong, valueChildCount)(ARGS, jlong value) {
    (void)env;
    return static_cast<jlong>(creekdb_value_get_child_count(ptr<creekdb_value>(value)));
}

NATIVE(jlong, valueChild)(ARGS, jlong value, jlong index) {
    return toHandle(valueOut<creekdb_value*>(env, [&](creekdb_value** out) { return creekdb_value_get_child(ptr<creekdb_value>(value), static_cast<uint64_t>(index), out); }));
}

NATIVE(jstring, valueFieldName)(ARGS, jlong value, jlong index) {
    return stringOut(env, [&](char** out) { return creekdb_value_get_field_name(ptr<creekdb_value>(value), static_cast<uint64_t>(index), out); });
}

NATIVE(jstring, valueToString)(ARGS, jlong value) {
    return takeString(env, creekdb_value_to_string(ptr<creekdb_value>(value)));
}

// ---- values built from Java

NATIVE(jlong, createNull)(ARGS) { return checkedValue(env, creekdb_value_create_null()); }
NATIVE(jlong, createBool)(ARGS, jboolean v) { return checkedValue(env, creekdb_value_create_bool(v)); }
NATIVE(jlong, createInt8)(ARGS, jbyte v) { return checkedValue(env, creekdb_value_create_int8(v)); }
NATIVE(jlong, createInt16)(ARGS, jshort v) { return checkedValue(env, creekdb_value_create_int16(v)); }
NATIVE(jlong, createInt32)(ARGS, jint v) { return checkedValue(env, creekdb_value_create_int32(v)); }
NATIVE(jlong, createInt64)(ARGS, jlong v) { return checkedValue(env, creekdb_value_create_int64(v)); }
NATIVE(jlong, createUint64)(ARGS, jlong bits) { return checkedValue(env, creekdb_value_create_uint64(static_cast<uint64_t>(bits))); }
NATIVE(jlong, createInt128)(ARGS, jlong low, jlong high) { return checkedValue(env, creekdb_value_create_int128({static_cast<uint64_t>(low), high})); }
NATIVE(jlong, createUint128)(ARGS, jlong low, jlong high) { return checkedValue(env, creekdb_value_create_uint128({static_cast<uint64_t>(low), static_cast<uint64_t>(high)})); }
NATIVE(jlong, createFloat)(ARGS, jfloat v) { return checkedValue(env, creekdb_value_create_float(v)); }
NATIVE(jlong, createDouble)(ARGS, jdouble v) { return checkedValue(env, creekdb_value_create_double(v)); }
NATIVE(jlong, createDate)(ARGS, jint days) { return checkedValue(env, creekdb_value_create_date(days)); }
NATIVE(jlong, createTimestamp)(ARGS, jlong micros) { return checkedValue(env, creekdb_value_create_timestamp(micros)); }
NATIVE(jlong, createTimestampNs)(ARGS, jlong nanos) { return checkedValue(env, creekdb_value_create_timestamp_ns(nanos)); }
NATIVE(jlong, createInterval)(ARGS, jint months, jint days, jlong micros) {
    return checkedValue(env, creekdb_value_create_interval({months, days, micros}));
}

NATIVE(jlong, createString)(ARGS, jstring v) {
    const Utf8 text(env, v);
    return text.ok ? checkedValue(env, creekdb_value_create_string(text.c_str())) : 0;
}

NATIVE(jlong, createBlob)(ARGS, jbyteArray v) {
    const jsize size = env->GetArrayLength(v);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    env->GetByteArrayRegion(v, 0, size, reinterpret_cast<jbyte*>(bytes.data()));
    return checkedValue(env, creekdb_value_create_blob(bytes.data(), bytes.size()));
}

namespace {
std::vector<const creekdb_value*> valueArray(JNIEnv* env, jlongArray handles) {
    const jsize count = env->GetArrayLength(handles);
    std::vector<jlong> raw(static_cast<size_t>(count));
    env->GetLongArrayRegion(handles, 0, count, raw.data());
    std::vector<const creekdb_value*> out;
    out.reserve(raw.size());
    for (const jlong h : raw) {
        out.push_back(ptr<creekdb_value>(h));
    }
    return out;
}
} // namespace

NATIVE(jlong, createList)(ARGS, jlongArray elements) {
    const auto values = valueArray(env, elements);
    return checkedValue(env, creekdb_value_create_list(values.data(), values.size()));
}

NATIVE(jlong, createStruct)(ARGS, jobjectArray names, jlongArray fields) {
    const auto values = valueArray(env, fields);
    std::vector<std::string> texts;
    std::vector<const char*> pointers;
    texts.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        auto name = static_cast<jstring>(env->GetObjectArrayElement(names, static_cast<jsize>(i)));
        const Utf8 text(env, name);
        if (!text.ok) {
            return 0;
        }
        texts.push_back(text.text);
        pointers.push_back(texts.back().c_str());
        env->DeleteLocalRef(name);
    }
    return checkedValue(env, creekdb_value_create_struct(pointers.data(), values.data(), values.size()));
}

// ---- logical types

NATIVE(void, typeDestroy)(ARGS, jlong type) {
    (void)env;
    creekdb_logical_type_destroy(ptr<creekdb_logical_type>(type));
}

NATIVE(jint, typeId)(ARGS, jlong type) {
    (void)env;
    return static_cast<jint>(creekdb_logical_type_get_id(ptr<creekdb_logical_type>(type)));
}

NATIVE(jstring, typeToString)(ARGS, jlong type) {
    return takeString(env, creekdb_logical_type_to_string(ptr<creekdb_logical_type>(type)));
}
