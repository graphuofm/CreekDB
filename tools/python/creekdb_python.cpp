// Python client binding (guide/00 section 4: Python only as a client shell over the C++ core). This
// is the module creekdb._creekdb; the package around it (tools/python/creekdb/) adds the data frames and the
// graph objects.
//
//   import creekdb
//   db = creekdb.Database()                      # in-memory; creekdb.Database("path", gpu_memory_limit=1 << 30)
//   conn = creekdb.Connection(db)
//   result = conn.execute("MATCH (p:Person) WHERE p.age > $a RETURN p.name, p.age", {"a": 30})
//   for name, age in result: ...
//   stmt = conn.prepare("MATCH (p:Person {id: $id}) RETURN p.name")
//   batch = conn.execute_batch(stmt, [{"id": 1}, {"id": 2}])   # leading column "q"
//
// Results reach cuDF and other Arrow consumers without copying through the Arrow PyCapsule interface:
// QueryResult.__arrow_c_device_array__ exports the columns, still in device memory, as an
// ArrowDeviceArray; the export holds the result, which stays readable. Single columns and CSR arrays
// are DeviceArray objects: CUDA array interface, DLPack, Arrow device interface.
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <cudf/concatenate.hpp>
#include <cudf/interop.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/traits.hpp>
#include <dlpack/dlpack.h>

#include "c_api/arrow_export.h"
#include "common/gpu.h"
#include "extension/arrow_import.h"
#include "expression/cast.h"
#include "creekdb/exception.h"
#include "creekdb/creekdb.h"
#include "creekdb/graph_export.h"
#include "creekdb/version.h"
#include "expression/fusion.h"
#include "main/connection_impl.h"
#include "main/query_result_impl.h"
#include "ml/sampling.h"
#include "plugins/loader.h"

// From the Arrow C stream interface, which creekdb_c.h does not need.
#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE
struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using creekdb::LogicalType;
using creekdb::TypeID;
using creekdb::Value;

// Python types used for conversions, looked up once.
struct PyTypes {
    nb::object date, datetime, timedelta, timezone, decimal, uuid;
    nb::object epochDate, epochDatetime;
};

PyTypes& pyTypes() {
    static PyTypes* types = [] {
        auto* t = new PyTypes;
        nb::module_ dt = nb::module_::import_("datetime");
        t->date = dt.attr("date");
        t->datetime = dt.attr("datetime");
        t->timedelta = dt.attr("timedelta");
        t->timezone = dt.attr("timezone");
        t->decimal = nb::module_::import_("decimal").attr("Decimal");
        t->uuid = nb::module_::import_("uuid").attr("UUID");
        t->epochDate = t->date(1970, 1, 1);
        t->epochDatetime = t->datetime(1970, 1, 1);
        return t;
    }();
    return *types;
}

nb::object toPython(const Value& v);

nb::object listToPython(const Value& v) {
    nb::list out;
    for (const Value& c : v.children()) {
        out.append(toPython(c));
    }
    return out;
}

nb::object fieldsToPython(const Value& v) {
    nb::dict out;
    const auto& fields = v.type().fields();
    for (size_t i = 0; i < fields.size() && i < v.children().size(); ++i) {
        out[fields[i].name.c_str()] = toPython(v.children()[i]);
    }
    return out;
}

// NULL -> None, BOOL -> bool, integers -> int, FLOAT/DOUBLE -> float, DECIMAL -> Decimal,
// STRING -> str, BLOB -> bytes, UUID -> uuid.UUID, DATE -> date, TIMESTAMP -> naive UTC datetime,
// INTERVAL -> timedelta (a month counts 30 days), PERIOD -> (start, end or None),
// INTERNAL_ID -> {"table", "offset"}, LIST/ARRAY -> list, STRUCT/NODE/REL/PATH -> dict,
// MAP -> dict (list of (key, value) pairs when the keys are not hashable), INT128 / UINT128 -> int,
// TIMESTAMP_SEC / MS / NS -> naive UTC datetime (NS rounded down to microseconds), TIMESTAMP_TZ ->
// datetime in UTC, UNION -> the active member's value.
nb::object toPython(const Value& v) {
    if (v.isNull()) {
        return nb::none();
    }
    PyTypes& t = pyTypes();
    switch (v.type().id()) {
    case TypeID::ANY: return nb::none();
    case TypeID::BOOL: return nb::bool_(v.get<uint8_t>() != 0);
    case TypeID::INT8: return nb::int_(v.get<int8_t>());
    case TypeID::INT16: return nb::int_(v.get<int16_t>());
    case TypeID::INT32: return nb::int_(v.get<int32_t>());
    case TypeID::INT64: return nb::int_(v.get<int64_t>());
    case TypeID::UINT8: return nb::int_(v.get<uint8_t>());
    case TypeID::UINT16: return nb::int_(v.get<uint16_t>());
    case TypeID::UINT32: return nb::int_(v.get<uint32_t>());
    case TypeID::UINT64: return nb::int_(v.get<uint64_t>());
    case TypeID::FLOAT: return nb::float_(v.get<float>());
    case TypeID::DOUBLE: return nb::float_(v.get<double>());
    case TypeID::DECIMAL: return t.decimal(v.toString());
    case TypeID::JSON:
    case TypeID::STRING: return nb::str(v.str().c_str(), v.str().size());
    case TypeID::BLOB: return nb::bytes(v.str().data(), v.str().size());
    case TypeID::UUID: return t.uuid(v.str());
    case TypeID::DATE: return t.epochDate + t.timedelta("days"_a = v.get<int32_t>());
    case TypeID::TIMESTAMP: return t.epochDatetime + t.timedelta("microseconds"_a = v.get<int64_t>());
    case TypeID::INTERVAL: {
        const auto& c = v.children();
        return t.timedelta("days"_a = int64_t{c[0].get<int32_t>()} * 30 + c[1].get<int32_t>(),
                           "microseconds"_a = c[2].get<int64_t>());
    }
    case TypeID::PERIOD: {
        const auto& c = v.children();
        const bool unbounded = c[1].isNull() || c[1].get<int64_t>() == INT64_MAX;
        return nb::make_tuple(toPython(c[0]), unbounded ? nb::none() : toPython(c[1]));
    }
    case TypeID::INTERNAL_ID: {
        const auto id = static_cast<uint64_t>(v.get<int64_t>());
        nb::dict d;
        d["table"] = id >> 48;
        d["offset"] = id & ((uint64_t{1} << 48) - 1);
        return d;
    }
    case TypeID::LIST:
    case TypeID::ARRAY: return listToPython(v);
    case TypeID::MAP: {
        nb::list pairs;
        for (const Value& entry : v.children()) {
            pairs.append(nb::make_tuple(toPython(entry.children()[0]), toPython(entry.children()[1])));
        }
        try {
            nb::dict d;
            for (nb::handle pair : pairs) {
                d[pair[0]] = pair[1];
            }
            return d;
        } catch (const nb::python_error&) {
            return pairs; // unhashable keys
        }
    }
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: return fieldsToPython(v);
    case TypeID::INT128:
    case TypeID::UINT128: return nb::steal(PyLong_FromString(v.toString().c_str(), nullptr, 10));
    case TypeID::TIMESTAMP_SEC: return t.epochDatetime + t.timedelta("seconds"_a = v.get<int64_t>());
    case TypeID::TIMESTAMP_MS: return t.epochDatetime + t.timedelta("milliseconds"_a = v.get<int64_t>());
    case TypeID::TIMESTAMP_NS: {
        // datetime has microseconds: nanoseconds are rounded down.
        const int64_t ns = v.get<int64_t>();
        return t.epochDatetime + t.timedelta("microseconds"_a = ns / 1000 - (ns % 1000 < 0 ? 1 : 0));
    }
    case TypeID::TIMESTAMP_TZ:
        return (t.epochDatetime + t.timedelta("microseconds"_a = v.get<int64_t>()))
            .attr("replace")("tzinfo"_a = t.timezone.attr("utc"));
    case TypeID::UNION: {
        // The active member's value (child 0 is its index).
        const auto& c = v.children();
        if (c.empty() || c[0].isNull()) {
            return nb::none();
        }
        const auto tag = static_cast<size_t>(c[0].get<uint8_t>());
        return tag + 1 < c.size() ? toPython(c[tag + 1]) : nb::none();
    }
    }
    return nb::none();
}

// An integer beyond 64 bits as INT128 (or UINT128 above the INT128 range).
Value wideIntegerFromPython(nb::handle o) {
    const std::string text = nb::cast<std::string>(nb::str(o));
    const bool negative = !text.empty() && text[0] == '-';
    unsigned __int128 magnitude = 0;
    const unsigned __int128 limit = ~static_cast<unsigned __int128>(0);
    for (size_t i = negative ? 1 : 0; i < text.size(); ++i) {
        const unsigned digit = static_cast<unsigned>(text[i] - '0');
        if (magnitude > (limit - digit) / 10) {
            throw nb::value_error("integer parameter does not fit in 128 bits");
        }
        magnitude = magnitude * 10 + digit;
    }
    const unsigned __int128 int128Max = limit >> 1;
    if (negative) {
        if (magnitude > int128Max + 1) {
            throw nb::value_error("integer parameter does not fit in 128 bits");
        }
        return Value::fixed(LogicalType(TypeID::INT128), static_cast<__int128>(~magnitude + 1));
    }
    if (magnitude > int128Max) {
        return Value::fixed(LogicalType(TypeID::UINT128), magnitude);
    }
    return Value::fixed(LogicalType(TypeID::INT128), static_cast<__int128>(magnitude));
}

Value fromPython(nb::handle o);

// A LIST of converted elements; the element type is the first non-NULL element's.
Value listFromPython(nb::handle sequence) {
    std::vector<Value> children;
    LogicalType elementType;
    for (nb::handle item : sequence) {
        Value v = fromPython(item);
        if (elementType.id() == TypeID::ANY && !(v.isNull() && v.type().id() == TypeID::ANY)) {
            elementType = v.type();
        } else if (!v.isNull() && v.type() != elementType) {
            throw nb::type_error(("list elements have different types: " + elementType.toString() + " and " +
                                  v.type().toString()).c_str());
        }
        children.push_back(std::move(v));
    }
    return Value::nested(LogicalType::list(elementType), std::move(children));
}

Value decimalFromPython(nb::handle o) {
    // sign, digits, exponent
    nb::tuple parts = nb::cast<nb::tuple>(o.attr("as_tuple")());
    const int sign = nb::cast<int>(parts[0]);
    nb::tuple digits = nb::cast<nb::tuple>(parts[1]);
    if (!nb::isinstance<nb::int_>(parts[2])) {
        throw nb::value_error("cannot pass a NaN or infinite Decimal");
    }
    const int exponent = nb::cast<int>(parts[2]);
    // A-25: before any loop; 1E+2000000000 used to multiply two billion times with the GIL held.
    if (nb::len(digits) > 38 || exponent > 38 || exponent < -38 ||
        (exponent > 0 && nb::len(digits) + static_cast<size_t>(exponent) > 38)) {
        throw nb::value_error("Decimal has more than 38 digits");
    }
    __int128 unscaled = 0;
    size_t count = 0;
    for (nb::handle d : digits) {
        unscaled = unscaled * 10 + nb::cast<int>(d);
        ++count;
    }
    int scale = exponent < 0 ? -exponent : 0;
    for (int i = 0; i < exponent; ++i) {
        unscaled *= 10;
        ++count;
    }
    if (sign) {
        unscaled = -unscaled;
    }
    const size_t precision = std::max<size_t>({count, static_cast<size_t>(scale), 1});
    if (precision > 38) {
        throw nb::value_error("Decimal has more than 38 digits");
    }
    const LogicalType type = LogicalType::decimal(static_cast<uint8_t>(precision), static_cast<uint8_t>(scale));
    if (precision <= 18) {
        return Value::fixed(type, static_cast<int64_t>(unscaled));
    }
    return Value::fixed(type, unscaled);
}

// None, bool, int, float, str, bytes, datetime, date, timedelta, Decimal, uuid.UUID, list / tuple,
// dict (a STRUCT; keys must be strings), anything with tolist() (numpy, torch).
// A-20: a cyclic or very deep value is an error instead of a stack overflow.
struct NestingGuard {
    static inline thread_local int depth = 0;
    NestingGuard() {
        if (++depth > 64) {
            --depth;
            throw nb::value_error("the value is nested deeper than 64 levels (or contains itself)");
        }
    }
    ~NestingGuard() { --depth; }
};

Value fromPython(nb::handle o) {
    const NestingGuard nesting;
    PyTypes& t = pyTypes();
    if (o.is_none()) {
        return Value();
    }
    if (nb::isinstance<nb::bool_>(o)) {
        return Value(nb::cast<bool>(o));
    }
    if (nb::isinstance<nb::int_>(o)) {
        try {
            return Value(nb::cast<int64_t>(o));
        } catch (const nb::cast_error&) {
            try {
                return Value::fixed(LogicalType(TypeID::UINT64), nb::cast<uint64_t>(o));
            } catch (const nb::cast_error&) {
                return wideIntegerFromPython(o);
            }
        }
    }
    if (nb::isinstance<nb::float_>(o)) {
        return Value(nb::cast<double>(o));
    }
    if (nb::isinstance<nb::str>(o)) {
        return Value(nb::cast<std::string>(o));
    }
    if (nb::isinstance<nb::bytes>(o)) {
        nb::bytes b = nb::borrow<nb::bytes>(o);
        return Value::text(LogicalType(TypeID::BLOB), std::string(b.c_str(), b.size()));
    }
    if (PyObject_IsInstance(o.ptr(), t.datetime.ptr()) == 1) {
        nb::object dt = nb::borrow(o);
        if (!dt.attr("tzinfo").is_none()) {
            dt = dt.attr("astimezone")(t.timezone.attr("utc")).attr("replace")("tzinfo"_a = nb::none());
        }
        nb::object delta = dt - t.epochDatetime;
        const int64_t micros = nb::cast<int64_t>(delta.attr("__floordiv__")(t.timedelta("microseconds"_a = 1)));
        return Value::fixed(LogicalType(TypeID::TIMESTAMP), micros);
    }
    if (PyObject_IsInstance(o.ptr(), t.date.ptr()) == 1) {
        const auto days = nb::cast<int64_t>((nb::borrow(o) - t.epochDate).attr("days"));
        return Value::fixed(LogicalType(TypeID::DATE), static_cast<int32_t>(days));
    }
    if (PyObject_IsInstance(o.ptr(), t.timedelta.ptr()) == 1) {
        const auto days = nb::cast<int64_t>(o.attr("days"));
        const auto micros = nb::cast<int64_t>(o.attr("seconds")) * 1000000 + nb::cast<int64_t>(o.attr("microseconds"));
        return Value::nested(LogicalType(TypeID::INTERVAL),
                             {Value::fixed(LogicalType(TypeID::INT32), int32_t{0}),
                              Value::fixed(LogicalType(TypeID::INT32), static_cast<int32_t>(days)),
                              Value::fixed(LogicalType(TypeID::INT64), micros)});
    }
    if (PyObject_IsInstance(o.ptr(), t.decimal.ptr()) == 1) {
        return decimalFromPython(o);
    }
    if (PyObject_IsInstance(o.ptr(), t.uuid.ptr()) == 1) {
        return Value::text(LogicalType(TypeID::UUID), nb::cast<std::string>(nb::str(o)));
    }
    if (nb::isinstance<nb::list>(o) || nb::isinstance<nb::tuple>(o)) {
        return listFromPython(o);
    }
    if (nb::isinstance<nb::dict>(o)) {
        std::vector<creekdb::StructField> fields;
        std::vector<Value> children;
        for (auto [key, item] : nb::borrow<nb::dict>(o)) {
            if (!nb::isinstance<nb::str>(key)) {
                throw nb::type_error("dict parameters become STRUCTs: keys must be strings");
            }
            Value v = fromPython(item);
            fields.emplace_back(nb::cast<std::string>(key), v.type());
            children.push_back(std::move(v));
        }
        return Value::nested(LogicalType::structOf(std::move(fields)), std::move(children));
    }
    // numpy scalars and arrays, torch tensors: what they are as plain Python values.
    if (nb::hasattr(o, "tolist")) {
        return fromPython(o.attr("tolist")());
    }
    throw nb::type_error(("cannot pass a " + nb::cast<std::string>(nb::str(o.type())) + " as a parameter").c_str());
}

creekdb::Parameters parametersFromPython(const nb::handle& parameters) {
    creekdb::Parameters out;
    if (parameters.is_none()) {
        return out;
    }
    if (!nb::isinstance<nb::dict>(parameters)) {
        throw nb::type_error("parameters must be a dict");
    }
    for (auto [key, value] : nb::borrow<nb::dict>(parameters)) {
        std::string name = nb::cast<std::string>(key);
        if (!name.empty() && name[0] == '$') {
            name.erase(0, 1);
        }
        out[name] = fromPython(value);
    }
    return out;
}

// ---------------------------------------------------------------------------------- wrappers

// A connection's engine object, shared between the PyConnection and the database it was opened on, so
// that closing the database closes the connections first (review C1, 2026-11-10): a Connection that
// outlived its Database held a dangling Database* and crashed on its next call or at GC.
struct PyConnectionHandle {
    std::unique_ptr<creekdb::Connection> connection;
};

struct PyDatabase {
    struct Shared {
        explicit Shared(std::unique_ptr<creekdb::Database> db) : database(std::move(db)) {}
        std::unique_ptr<creekdb::Database> database;
        std::vector<std::weak_ptr<PyConnectionHandle>> connections;
    };
    std::shared_ptr<Shared> shared;

    creekdb::Database& get() {
        if (!shared || !shared->database) {
            throw nb::value_error("the database is closed");
        }
        return *shared->database;
    }
    // Closes the open connections (their next call raises "the connection is closed"), then the database.
    // A-2: a statement running on another thread is interrupted and waited for, without the GIL (it
    // may be inside a Python function); from inside a statement of one of the connections it raises.
    void close() {
        if (!shared || !shared->database) {
            return;
        }
        std::vector<std::unique_ptr<creekdb::Connection>> closing;
        for (auto& weak : shared->connections) {
            if (auto handle = weak.lock(); handle && handle->connection && handle->connection->isRunningOnThisThread()) {
                throw std::runtime_error("the database cannot be closed from inside a statement of one of its connections");
            }
        }
        for (auto& weak : shared->connections) {
            if (auto handle = weak.lock(); handle && handle->connection) {
                closing.push_back(std::move(handle->connection));
            }
        }
        shared->connections.clear();
        auto database = std::move(shared->database);
        {
            nb::gil_scoped_release release;
            closing.clear();
        }
        database.reset();
    }
};

struct PyPreparedStatement {
    std::unique_ptr<creekdb::PreparedStatement> statement;
};

// ------------------------------------------------------------------------------ device arrays

void releaseSchemaCapsule(PyObject* capsule);
void releaseDeviceArrayCapsule(PyObject* capsule);

// A release callback that keeps `owner` alive until it runs. It wraps a node of a cuDF-made array and
// its children, each on its own, so a consumer may move a child out and keep it longer than the
// parent, as the Arrow C data interface allows.
struct ExportNode {
    std::shared_ptr<const void> owner;
    void (*release)(ArrowArray*);
    void* privateData;
};

void releaseExportNode(ArrowArray* array) {
    auto* node = static_cast<ExportNode*>(array->private_data);
    array->private_data = node->privateData;
    array->release = node->release;
    array->release(array);
    array->release = nullptr;
    delete node;
}

void holdOwner(ArrowArray* array, const std::shared_ptr<const void>& owner) {
    for (int64_t i = 0; i < array->n_children; ++i) {
        holdOwner(array->children[i], owner);
    }
    array->private_data = new ExportNode{owner, array->release, array->private_data};
    array->release = &releaseExportNode;
}

nb::tuple arrowCapsulePair(std::unique_ptr<ArrowSchema> schema, std::unique_ptr<ArrowDeviceArray> array) {
    nb::object schemaCapsule = nb::steal(PyCapsule_New(schema.get(), "arrow_schema", &releaseSchemaCapsule));
    if (!schemaCapsule.is_valid()) {
        schema->release(schema.get());
        array->array.release(&array->array);
        throw nb::python_error();
    }
    schema.release();
    nb::object arrayCapsule = nb::steal(PyCapsule_New(array.get(), "arrow_device_array", &releaseDeviceArrayCapsule));
    if (!arrayCapsule.is_valid()) {
        array->array.release(&array->array);
        throw nb::python_error();
    }
    array.release();
    return nb::make_tuple(schemaCapsule, arrayCapsule);
}

// Moves a cudf::unique_schema_t into a plain struct the capsule owns: the holder's deleter then has
// nothing left to release.
std::unique_ptr<ArrowSchema> movedSchema(cudf::unique_schema_t schema) {
    auto out = std::make_unique<ArrowSchema>();
    *out = *schema;
    schema->release = nullptr;
    return out;
}

std::unique_ptr<ArrowDeviceArray> movedArray(cudf::unique_device_array_t array) {
    auto out = std::make_unique<ArrowDeviceArray>();
    *out = *array;
    array->array.release = nullptr;
    return out;
}

const char* arrowFormat(DLDataType type) {
    switch (type.code) {
    case kDLInt: return type.bits == 8 ? "c" : type.bits == 16 ? "s" : type.bits == 32 ? "i" : "l";
    case kDLUInt: return type.bits == 8 ? "C" : type.bits == 16 ? "S" : type.bits == 32 ? "I" : "L";
    case kDLFloat: return type.bits == 32 ? "f" : "g";
    default: return nullptr;
    }
}

// A tensor in device memory that some owner keeps alive: the CUDA array interface, DLPack and (one
// dimension, not BOOL: an Arrow boolean is a bit) the Arrow device interface, all over the same
// memory.
class PyDeviceArray {
public:
    PyDeviceArray(std::shared_ptr<const void> owner, const void* data, std::vector<int64_t> shape, DLDataType type)
        : owner_(std::move(owner)), data_(data), shape_(std::move(shape)), type_(type),
          device_(creekdb::gpu::primaryDevice()) {
        // Consumers read at once, on their own streams.
        creekdb::gpu::stream().sync();
    }

    uintptr_t ptr() const { return reinterpret_cast<uintptr_t>(data_); }
    nb::tuple shape() const {
        nb::list out;
        for (int64_t s : shape_) {
            out.append(s);
        }
        return nb::tuple(out);
    }
    int64_t length() const { return shape_.empty() ? 0 : shape_[0]; }
    std::string typestr() const {
        const int bytes = type_.bits / 8;
        if (type_.code == kDLBool) {
            return "|b1";
        }
        const char kind = type_.code == kDLFloat ? 'f' : type_.code == kDLUInt ? 'u' : 'i';
        return std::string(bytes == 1 ? "|" : "<") + kind + std::to_string(bytes);
    }
    nb::object dtype() const { return nb::module_::import_("numpy").attr("dtype")(typestr()); }
    nb::dict cudaArrayInterface() const {
        nb::dict out;
        out["version"] = 3;
        out["shape"] = shape();
        out["typestr"] = typestr();
        out["data"] = nb::make_tuple(ptr(), false);
        out["strides"] = nb::none();
        return out;
    }

    nb::object dlpack() const {
        struct Holder {
            std::shared_ptr<const void> owner;
            std::vector<int64_t> shape;
        };
        auto holder = std::make_unique<Holder>(Holder{owner_, shape_});
        auto tensor = std::make_unique<DLManagedTensor>();
        tensor->dl_tensor.data = const_cast<void*>(data_);
        tensor->dl_tensor.device = DLDevice{kDLCUDA, device_};
        tensor->dl_tensor.ndim = static_cast<int32_t>(holder->shape.size());
        tensor->dl_tensor.dtype = type_;
        tensor->dl_tensor.shape = holder->shape.data();
        tensor->dl_tensor.strides = nullptr;
        tensor->dl_tensor.byte_offset = 0;
        tensor->manager_ctx = holder.release();
        tensor->deleter = [](DLManagedTensor* t) {
            delete static_cast<Holder*>(t->manager_ctx);
            delete t;
        };
        // The consumer renames the capsule to used_dltensor and takes over the deleter.
        nb::object capsule = nb::steal(PyCapsule_New(tensor.get(), "dltensor", [](PyObject* c) {
            if (PyCapsule_IsValid(c, "dltensor")) {
                auto* t = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(c, "dltensor"));
                t->deleter(t);
            }
        }));
        if (!capsule.is_valid()) {
            tensor->deleter(tensor.get());
            tensor.release();
            throw nb::python_error();
        }
        tensor.release();
        return capsule;
    }

    nb::tuple arrowDeviceArray() const {
        const char* format = arrowFormat(type_);
        if (format == nullptr || shape_.size() != 1) {
            throw nb::type_error("an Arrow array has one dimension and no bytes for booleans");
        }
        struct Holder {
            std::shared_ptr<const void> owner;
            const void* buffers[2];
        };
        auto array = std::make_unique<ArrowDeviceArray>();
        std::memset(array.get(), 0, sizeof(ArrowDeviceArray));
        auto* holder = new Holder{owner_, {nullptr, data_}};
        array->array.length = shape_[0];
        array->array.n_buffers = 2;
        array->array.buffers = holder->buffers;
        array->array.private_data = holder;
        array->array.release = [](ArrowArray* a) {
            delete static_cast<Holder*>(a->private_data);
            a->release = nullptr;
        };
        array->device_id = device_;
        array->device_type = ARROW_DEVICE_CUDA;
        return arrowCapsulePair(plainSchema(format), std::move(array));
    }
    nb::object arrowSchema() const {
        const char* format = arrowFormat(type_);
        if (format == nullptr || shape_.size() != 1) {
            throw nb::type_error("an Arrow array has one dimension and no bytes for booleans");
        }
        auto schema = plainSchema(format);
        nb::object capsule = nb::steal(PyCapsule_New(schema.get(), "arrow_schema", &releaseSchemaCapsule));
        if (!capsule.is_valid()) {
            throw nb::python_error();
        }
        schema.release();
        return capsule;
    }

    int device() const { return device_; }

private:
    static std::unique_ptr<ArrowSchema> plainSchema(const char* format) {
        auto schema = std::make_unique<ArrowSchema>();
        std::memset(schema.get(), 0, sizeof(ArrowSchema));
        schema->format = format;
        schema->name = "";
        schema->release = [](ArrowSchema* s) { s->release = nullptr; };
        return schema;
    }

    std::shared_ptr<const void> owner_;
    const void* data_;
    std::vector<int64_t> shape_;
    DLDataType type_;
    int32_t device_;
};

DLDataType dlTypeOf(cudf::data_type type) {
    if (!cudf::is_fixed_width(type) || cudf::is_fixed_point(type)) {
        throw nb::type_error("this column has no tensor form: it needs numbers, BOOL, DATE, TIMESTAMP or INTERNAL_ID");
    }
    DLDataType t{};
    t.lanes = 1;
    t.bits = static_cast<uint8_t>(cudf::size_of(type) * 8);
    if (type.id() == cudf::type_id::BOOL8) {
        t.code = kDLBool;
    } else if (cudf::is_floating_point(type)) {
        t.code = kDLFloat;
    } else if (cudf::is_unsigned(type)) {
        t.code = kDLUInt;
    } else if (cudf::is_integral(type) || cudf::is_timestamp(type) || cudf::is_duration(type)) {
        t.code = kDLInt;
    } else {
        throw nb::type_error("this column has no tensor form: it needs numbers, BOOL, DATE, TIMESTAMP or INTERNAL_ID");
    }
    return t;
}

// Host or device pointers of a column's buffers: what a test compares with the consumer's pointers.
nb::dict columnBuffers(const cudf::column_view& column) {
    const char* const head = column.head<char>();
    nb::dict out;
    out["type"] = static_cast<int>(column.type().id());
    out["size"] = column.size();
    out["data"] = reinterpret_cast<uintptr_t>(head);
    out["null_mask"] = reinterpret_cast<uintptr_t>(column.null_mask());
    nb::list children;
    for (auto c = column.child_begin(); c != column.child_end(); ++c) {
        children.append(columnBuffers(*c));
    }
    out["children"] = children;
    return out;
}

// {field: child names}, nested like the column, as cudf.DataFrame.from_pylibcudf wants them.
nb::dict childNames(const cudf::column_metadata& metadata, const cudf::column_view& column) {
    nb::dict out;
    size_t i = 0;
    for (auto c = column.child_begin(); c != column.child_end(); ++c, ++i) {
        if (i < metadata.children_meta.size()) {
            out[metadata.children_meta[i].name.c_str()] = childNames(metadata.children_meta[i], *c);
        } else {
            out[("f" + std::to_string(i)).c_str()] = childNames(cudf::column_metadata{}, *c);
        }
    }
    return out;
}

// format[0] u -> z, U -> Z, in place: BLOB and STRING have the same layout on the device, but only
// Arrow on the host can tell them apart. The bytes are nanoarrow's, of the same length.
void markBlobs(ArrowSchema& schema, const LogicalType& type) {
    switch (type.id()) {
    case TypeID::BLOB: {
        auto* format = const_cast<char*>(schema.format);
        if (format[0] == 'u') {
            format[0] = 'z';
        } else if (format[0] == 'U') {
            format[0] = 'Z';
        }
        return;
    }
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP:
        if (schema.n_children == 1) {
            markBlobs(*schema.children[0], type.childType());
        }
        return;
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        const auto& fields = type.fields();
        for (size_t i = 0; i < fields.size() && static_cast<int64_t>(i) < schema.n_children; ++i) {
            markBlobs(*schema.children[i], *fields[i].type);
        }
        return;
    }
    default: return;
    }
}

class PyQueryResult {
public:
    PyQueryResult(std::shared_ptr<creekdb::QueryResult> root, creekdb::QueryResult* result)
        : root_(std::move(root)), result_(result) {}

    creekdb::QueryResult& get() const { return *result_; }

    nb::list row(uint64_t r) const {
        nb::list out;
        for (uint64_t c = 0; c < result_->getNumColumns(); ++c) {
            out.append(toPython(result_->getValue(r, c)));
        }
        return out;
    }
    bool hasNext() const { return cursor_ < result_->getNumRows(); }
    nb::list next() {
        if (!hasNext()) {
            throw nb::stop_iteration();
        }
        return row(cursor_++);
    }
    void reset() { cursor_ = 0; }
    std::unique_ptr<PyQueryResult> nextResult() const {
        creekdb::QueryResult* n = result_->getNextResult();
        return n == nullptr ? nullptr : std::make_unique<PyQueryResult>(root_, n);
    }

    const std::shared_ptr<creekdb::QueryResult>& root() const { return root_; }
    // The result's columns; a statement that returned nothing has an empty table.
    cudf::table_view device() const {
        // CW-01: host results made on demand. G-10: exported buffers carry zeros under NULLs.
        const auto& table = result_->impl().exportTable();
        if (!table) {
            throw std::runtime_error("the result has no columns on the device (released to C++?)");
        }
        return table->view();
    }
    cudf::unique_schema_t schema() const {
        return cudf::to_arrow_schema(device(), creekdb::capi::arrowMetadata(result_->getColumnNames(), result_->getColumnTypes()));
    }
    size_t columnIndex(nb::handle column) const {
        const auto& names = result_->getColumnNames();
        if (nb::isinstance<nb::str>(column)) {
            const std::string name = nb::cast<std::string>(column);
            const auto it = std::find(names.begin(), names.end(), name);
            if (it == names.end()) {
                throw nb::key_error(name.c_str());
            }
            return static_cast<size_t>(it - names.begin());
        }
        const auto i = nb::cast<int64_t>(column);
        if (i < 0 || static_cast<size_t>(i) >= names.size()) {
            throw nb::index_error("no such column");
        }
        return static_cast<size_t>(i);
    }
    // A column as a tensor over its own memory; equal-length lists give two dimensions.
    std::unique_ptr<PyDeviceArray> columnArray(nb::handle which) const {
        const size_t index = columnIndex(which);
        const cudf::column_view column = device().column(static_cast<cudf::size_type>(index));
        const std::string& name = result_->getColumnNames()[index];
        if (column.null_count() > 0) {
            throw nb::value_error(("column " + name + " has NULLs and a tensor has no validity: use coalesce() in the "
                                   "query").c_str());
        }
        const int64_t rows = column.size();
        if (column.type().id() == cudf::type_id::LIST) {
            const cudf::lists_column_view lists(column);
            const cudf::column_view child = lists.get_sliced_child(creekdb::gpu::stream());
            if (child.null_count() > 0) {
                throw nb::value_error(("column " + name + " has NULL list elements and a tensor has no validity").c_str());
            }
            int64_t perRow = 0;
            if (rows > 0) {
                auto counts = cudf::lists::count_elements(lists, creekdb::gpu::stream(), creekdb::gpu::memoryResource());
                auto [least, most] = cudf::minmax(counts->view(), creekdb::gpu::stream(), creekdb::gpu::memoryResource());
                const auto& low = static_cast<cudf::numeric_scalar<int32_t>&>(*least);
                const auto& high = static_cast<cudf::numeric_scalar<int32_t>&>(*most);
                if (low.value(creekdb::gpu::stream()) != high.value(creekdb::gpu::stream())) {
                    throw nb::value_error(("column " + name + " holds lists of different lengths").c_str());
                }
                perRow = low.value(creekdb::gpu::stream());
            }
            const DLDataType type = dlTypeOf(child.type());
            const char* data = child.head<char>() == nullptr
                                   ? nullptr
                                   : child.head<char>() + child.offset() * cudf::size_of(child.type());
            return std::make_unique<PyDeviceArray>(root_, data, std::vector<int64_t>{rows, perRow}, type);
        }
        const DLDataType type = dlTypeOf(column.type());
        const char* data = column.head<char>() == nullptr
                               ? nullptr
                               : column.head<char>() + column.offset() * cudf::size_of(column.type());
        return std::make_unique<PyDeviceArray>(root_, data, std::vector<int64_t>{rows}, type);
    }

private:
    std::shared_ptr<creekdb::QueryResult> root_;
    creekdb::QueryResult* result_;
    uint64_t cursor_ = 0;
};

// Checks the result chain and raises RuntimeError with the first error.
std::unique_ptr<PyQueryResult> wrap(std::unique_ptr<creekdb::QueryResult> result) {
    std::shared_ptr<creekdb::QueryResult> root(std::move(result));
    for (creekdb::QueryResult* r = root.get(); r != nullptr; r = r->getNextResult()) {
        if (!r->isSuccess()) {
            throw std::runtime_error(r->getErrorMessage());
        }
    }
    return std::make_unique<PyQueryResult>(root, root.get());
}

class PyConnection {
public:
    explicit PyConnection(PyDatabase& db)
        : handle_(std::make_shared<PyConnectionHandle>()), database_(db.shared) {
        handle_->connection = std::make_unique<creekdb::Connection>(&db.get());
        auto& open = database_->connections;
        std::erase_if(open, [](const std::weak_ptr<PyConnectionHandle>& w) { return w.expired(); });
        open.push_back(handle_);
    }

    creekdb::Connection& get() {
        if (!handle_->connection) {
            throw nb::value_error("the connection is closed");
        }
        return *handle_->connection;
    }
    // A-2: see PyDatabase::close.
    void close() {
        if (!handle_->connection) {
            return;
        }
        if (handle_->connection->isRunningOnThisThread()) {
            throw std::runtime_error("the connection is running a statement: it cannot be closed from inside it");
        }
        auto closing = std::move(handle_->connection);
        nb::gil_scoped_release release;
        closing.reset();
    }

private:
    std::shared_ptr<PyConnectionHandle> handle_;
    // Keeps the engine's Database alive while this connection exists, whatever Python does with the
    // Database object; Database.close() still closes both.
    std::shared_ptr<PyDatabase::Shared> database_;
};

void releaseSchemaCapsule(PyObject* capsule) {
    auto* schema = static_cast<ArrowSchema*>(PyCapsule_GetPointer(capsule, "arrow_schema"));
    if (schema != nullptr) {
        if (schema->release != nullptr) {
            schema->release(schema);
        }
        delete schema;
    }
}

void releaseDeviceArrayCapsule(PyObject* capsule) {
    auto* array = static_cast<ArrowDeviceArray*>(PyCapsule_GetPointer(capsule, "arrow_device_array"));
    if (array != nullptr) {
        if (array->array.release != nullptr) {
            array->array.release(&array->array);
        }
        delete array;
    }
}

// A pointer out of a capsule returned by the Arrow PyCapsule interface; raises if it is another kind.
template<typename T>
const T* arrowCapsule(nb::handle capsule, const char* name) {
    auto* pointer = static_cast<const T*>(PyCapsule_GetPointer(capsule.ptr(), name));
    if (pointer == nullptr) {
        throw nb::python_error();
    }
    return pointer;
}

// (schema capsule, array capsule) from an object's Arrow PyCapsule method.
nb::tuple arrowCapsules(nb::handle data, const char* method, const char* function) {
    if (!nb::hasattr(data, method)) {
        throw nb::type_error((std::string(function) + " needs an object with " + method).c_str());
    }
    return nb::cast<nb::tuple>(data.attr(method)());
}

// The columns in device memory without copying. The export keeps the whole result alive, and the
// result stays readable. BOOL columns are converted on the device (Arrow booleans are bits).
nb::tuple exportArrowDevice(PyQueryResult& result) {
    cudf::unique_schema_t schema = result.schema();
    creekdb::gpu::stream().sync();
    cudf::unique_device_array_t array = cudf::to_arrow_device(result.device());
    auto out = movedArray(std::move(array));
    holdOwner(&out->array, result.root());
    return arrowCapsulePair(movedSchema(std::move(schema)), std::move(out));
}

// The columns copied to the host: self-contained, with the logical types Arrow can tell apart.
cudf::unique_schema_t hostSchema(const PyQueryResult& result) {
    cudf::unique_schema_t schema = result.schema();
    const auto& types = result.get().getColumnTypes();
    for (size_t i = 0; i < types.size() && static_cast<int64_t>(i) < schema->n_children; ++i) {
        markBlobs(*schema->children[i], types[i]);
    }
    return schema;
}

nb::object schemaCapsule(cudf::unique_schema_t schema) {
    auto out = movedSchema(std::move(schema));
    nb::object capsule = nb::steal(PyCapsule_New(out.get(), "arrow_schema", &releaseSchemaCapsule));
    if (!capsule.is_valid()) {
        throw nb::python_error();
    }
    out.release();
    return capsule;
}

void releaseHostArrayCapsule(PyObject* capsule) {
    auto* array = static_cast<ArrowArray*>(PyCapsule_GetPointer(capsule, "arrow_array"));
    if (array != nullptr) {
        if (array->release != nullptr) {
            array->release(array);
        }
        delete array;
    }
}

std::unique_ptr<ArrowArray> hostArray(const PyQueryResult& result) {
    creekdb::gpu::stream().sync();
    cudf::unique_device_array_t device = cudf::to_arrow_host(result.device());
    auto out = std::make_unique<ArrowArray>();
    *out = device->array;
    device->array.release = nullptr;
    return out;
}

nb::tuple exportArrowHost(const PyQueryResult& result) {
    nb::object schema = schemaCapsule(hostSchema(result));
    auto array = hostArray(result);
    nb::object capsule = nb::steal(PyCapsule_New(array.get(), "arrow_array", &releaseHostArrayCapsule));
    if (!capsule.is_valid()) {
        array->release(array.get());
        throw nb::python_error();
    }
    array.release();
    return nb::make_tuple(schema, capsule);
}

// ArrowArrayStream of one batch.
struct OneBatchStream {
    ArrowSchema schema;
    ArrowArray array;
    std::string error;

    static int getSchema(ArrowArrayStream* stream, ArrowSchema* out) {
        // A deep copy would need nanoarrow: a stream hands out its schema once, the usual consumers
        // ask once, and a second request is an error rather than a wrong answer.
        auto* self = static_cast<OneBatchStream*>(stream->private_data);
        if (self->schema.release == nullptr) {
            self->error = "the schema of this stream was already taken";
            return EINVAL;
        }
        *out = self->schema;
        self->schema.release = nullptr;
        return 0;
    }
    static int getNext(ArrowArrayStream* stream, ArrowArray* out) {
        auto* self = static_cast<OneBatchStream*>(stream->private_data);
        *out = self->array;
        self->array.release = nullptr;
        return 0; // a released array is the end of the stream
    }
    static const char* getLastError(ArrowArrayStream* stream) {
        return static_cast<OneBatchStream*>(stream->private_data)->error.c_str();
    }
    static void release(ArrowArrayStream* stream) {
        auto* self = static_cast<OneBatchStream*>(stream->private_data);
        if (self->schema.release != nullptr) {
            self->schema.release(&self->schema);
        }
        if (self->array.release != nullptr) {
            self->array.release(&self->array);
        }
        delete self;
        stream->release = nullptr;
    }
};

void releaseStreamCapsule(PyObject* capsule) {
    auto* stream = static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(capsule, "arrow_array_stream"));
    if (stream != nullptr) {
        if (stream->release != nullptr) {
            stream->release(stream);
        }
        delete stream;
    }
}

nb::object exportArrowStream(const PyQueryResult& result) {
    auto batch = std::make_unique<OneBatchStream>();
    cudf::unique_schema_t schema = hostSchema(result);
    batch->schema = *schema;
    schema->release = nullptr;
    auto array = hostArray(result);
    batch->array = *array;
    array->release = nullptr;
    auto stream = std::make_unique<ArrowArrayStream>();
    stream->get_schema = &OneBatchStream::getSchema;
    stream->get_next = &OneBatchStream::getNext;
    stream->get_last_error = &OneBatchStream::getLastError;
    stream->release = &OneBatchStream::release;
    stream->private_data = batch.release();
    nb::object capsule = nb::steal(PyCapsule_New(stream.get(), "arrow_array_stream", &releaseStreamCapsule));
    if (!capsule.is_valid()) {
        stream->release(stream.get());
        throw nb::python_error();
    }
    stream.release();
    return capsule;
}

// Every batch of an Arrow stream on the GPU as one chunk.
creekdb::Chunk chunkFromArrowStream(ArrowArrayStream& stream) {
    const auto failed = [&](int code) {
        const char* message = stream.get_last_error(&stream);
        throw std::runtime_error("reading an Arrow stream: " +
                                 (message != nullptr && *message != 0 ? std::string(message) : std::to_string(code)));
    };
    ArrowSchema schema{};
    if (const int code = stream.get_schema(&stream, &schema); code != 0) {
        failed(code);
    }
    struct Release {
        ArrowSchema& schema;
        ~Release() {
            if (schema.release != nullptr) {
                schema.release(&schema);
            }
        }
    } releaseSchema{schema};
    std::vector<creekdb::Chunk> chunks;
    for (;;) {
        ArrowArray array{};
        if (const int code = stream.get_next(&stream, &array); code != 0) {
            failed(code);
        }
        if (array.release == nullptr) {
            break;
        }
        struct ReleaseArray {
            ArrowArray& array;
            ~ReleaseArray() { array.release(&array); }
        } releaseArray{array};
        chunks.push_back(creekdb::extension::chunkFromArrowHost(schema, array));
    }
    if (chunks.empty()) {
        throw nb::value_error("the Arrow stream has no batches: register an empty record batch instead");
    }
    if (chunks.size() == 1) {
        return std::move(chunks[0]);
    }
    std::vector<cudf::table_view> views;
    for (const auto& c : chunks) {
        views.push_back(c.table->view());
    }
    creekdb::Chunk out;
    out.names = chunks[0].names;
    out.types = chunks[0].types;
    out.table = cudf::concatenate(views, creekdb::gpu::stream(), creekdb::gpu::memoryResource());
    return out;
}

// The names in `names` (see frames._field_names: dict for a struct, one-entry list for a list column)
// in a logical type read from cuDF columns, whose struct fields have none.
LogicalType withFieldNames(const LogicalType& type, nb::handle names) {
    if (names.is_none()) {
        return type;
    }
    if (type.id() == TypeID::STRUCT && nb::isinstance<nb::dict>(names)) {
        std::vector<creekdb::StructField> fields;
        size_t i = 0;
        for (auto [name, child] : nb::borrow<nb::dict>(names)) {
            if (i >= type.fields().size()) {
                break;
            }
            fields.emplace_back(nb::cast<std::string>(name), withFieldNames(*type.fields()[i].type, child));
            ++i;
        }
        return LogicalType::structOf(std::move(fields));
    }
    if (type.id() == TypeID::LIST && nb::isinstance<nb::list>(names)) {
        return LogicalType::list(withFieldNames(type.childType(), nb::borrow<nb::list>(names)[0]));
    }
    return type;
}

// The arrays of a projected graph (creekdb/graph_export.h) for the package's CsrGraph.
struct PyGraphExport {
    int64_t numVertices;
    int64_t numEdges;
    bool sharesStorage;
    bool symmetric;
    nb::object offsets, indices, edgeIds, nodeIds, weights;
    creekdb::GraphExport native; // ML-01: what the sampler reads
};

// ML-01: one call of the GNN sampler (ml/sampling.h) over an exported graph. seeds (int64) and
// batches (int32, or 0 for one minibatch) are device addresses of numSeeds elements, written and
// synchronized by the caller. The arrays of the result are DeviceArrays over one SampleResult.
nb::dict sampleNeighbors(const PyGraphExport& g, uintptr_t seeds, int64_t numSeeds, uintptr_t batches,
    std::vector<int32_t> fanouts, bool replace, bool weighted, uint64_t rngSeed) {
    if (weighted && g.native.weights == nullptr) {
        throw nb::value_error("sample: the graph was exported without a weight property");
    }
    auto result = std::make_shared<creekdb::ml::SampleResult>();
    {
        nb::gil_scoped_release release;
        creekdb::gpu::bindThread();
        creekdb::ml::SampleOptions o;
        o.fanouts = std::move(fanouts);
        o.replace = replace;
        o.rngSeed = rngSeed;
        o.weights = weighted ? g.native.weights : nullptr;
        creekdb::graph::CsrView csr;
        csr.numSources = csr.numTargets = g.native.numVertices;
        csr.numEdges = g.native.numEdges;
        csr.offsets = g.native.offsets;
        csr.indices = g.native.indices;
        csr.edgeIds = g.native.edgeIds;
        *result = creekdb::ml::sampleNeighbors(csr, reinterpret_cast<const int64_t*>(seeds),
            reinterpret_cast<const int32_t*>(batches), numSeeds, o);
        creekdb::gpu::stream().sync();
    }
    // The sample and the graph it indexes stay alive while any array does.
    auto owner = std::make_shared<std::pair<std::shared_ptr<creekdb::ml::SampleResult>, std::shared_ptr<const void>>>(
        result, g.native.owner);
    nb::dict out;
    const auto array = [&](const char* name, const auto& v, cudf::type_id id) {
        out[name] = nb::cast(std::make_unique<PyDeviceArray>(owner, v.data(),
            std::vector<int64_t>{static_cast<int64_t>(v.size())}, dlTypeOf(cudf::data_type{id})));
    };
    array("nodes", result->nodes, cudf::type_id::INT64);
    array("node_offsets", result->nodeOffsets, cudf::type_id::INT64);
    array("level_offsets", result->levelOffsets, cudf::type_id::INT64);
    array("major_offsets", result->majorOffsets, cudf::type_id::INT64);
    array("major_local", result->majorLocal, cudf::type_id::INT64);
    array("minor_local", result->minorLocal, cudf::type_id::INT64);
    array("major", result->major, cudf::type_id::INT64);
    array("minor", result->minor, cudf::type_id::INT64);
    array("position", result->position, cudf::type_id::INT64);
    array("hop", result->hop, cudf::type_id::INT32);
    array("batch", result->batch, cudf::type_id::INT32);
    out["num_batches"] = result->numBatches;
    out["num_hops"] = result->numHops;
    return out;
}

// FN-UDF: a Python callable the engine holds; released with the GIL even when the database closes
// on another thread, and never after the interpreter is gone.
struct PyCallable {
    explicit PyCallable(nb::callable f) : function(std::move(f)) {}
    ~PyCallable() {
        if (Py_IsInitialized()) {
            nb::gil_scoped_acquire gil;
            function.reset();
        } else {
            function.release();
        }
    }
    nb::callable function;
};

// int, 'INT64', ... -> logical type.
LogicalType udfType(nb::handle type) {
    PyTypes& t = pyTypes();
    if (nb::isinstance<nb::str>(type)) {
        return creekdb::parseTypeName(nb::cast<std::string>(type));
    }
    if (type.is(reinterpret_cast<PyObject*>(&PyBool_Type))) {
        return TypeID::BOOL;
    }
    if (type.is(reinterpret_cast<PyObject*>(&PyLong_Type))) {
        return TypeID::INT64;
    }
    if (type.is(reinterpret_cast<PyObject*>(&PyFloat_Type))) {
        return TypeID::DOUBLE;
    }
    if (type.is(reinterpret_cast<PyObject*>(&PyUnicode_Type))) {
        return TypeID::STRING;
    }
    if (type.is(reinterpret_cast<PyObject*>(&PyBytes_Type))) {
        return TypeID::BLOB;
    }
    if (type.is(t.datetime)) {
        return TypeID::TIMESTAMP;
    }
    if (type.is(t.date)) {
        return TypeID::DATE;
    }
    throw nb::type_error(("create_function: no database type for " + nb::cast<std::string>(nb::repr(type))).c_str());
}

std::pair<std::vector<LogicalType>, LogicalType> udfSignature(nb::callable function, nb::handle paramsType,
    nb::handle returnType) {
    nb::dict hints;
    if (paramsType.is_none() || returnType.is_none()) {
        hints = nb::cast<nb::dict>(nb::module_::import_("typing").attr("get_type_hints")(function));
    }
    std::vector<LogicalType> params;
    if (!paramsType.is_none()) {
        for (nb::handle p : paramsType) {
            params.push_back(udfType(p));
        }
    } else {
        nb::object signature = nb::module_::import_("inspect").attr("signature")(function);
        for (nb::handle name : signature.attr("parameters")) {
            if (!hints.contains(name)) {
                throw nb::type_error(("create_function: parameter " + nb::cast<std::string>(name) +
                                      " has no annotation; pass params_type")
                                         .c_str());
            }
            params.push_back(udfType(hints[name]));
        }
    }
    if (!returnType.is_none()) {
        return {std::move(params), udfType(returnType)};
    }
    if (!hints.contains("return")) {
        throw nb::type_error("create_function: the function has no return annotation; pass return_type");
    }
    return {std::move(params), udfType(hints["return"])};
}

// The Python callable that loads the RAPIDS wheels a plug-in needs (creekdb/__init__.py), run by
// plugins::setPreloadHook before the plug-in is opened. Kept for the life of the process.
PyObject* pluginPreload = nullptr;

// Runs without any lock of the loader held (plugins/loader.cpp), so taking the GIL here cannot deadlock with
// a Python thread that holds the GIL and waits for the loader. Not during interpreter shutdown, when the GIL
// may no longer be taken; the plug-in then loads without the hook (its wheels already loaded or not).
bool interpreterFinalizing() {
#if PY_VERSION_HEX >= 0x030D0000
    return Py_IsFinalizing() != 0;
#else
    return _Py_IsFinalizing() != 0;
#endif
}

void preloadPlugin(const char* name, void*) {
    if (pluginPreload == nullptr || !Py_IsInitialized() || interpreterFinalizing()) {
        return;
    }
    nb::gil_scoped_acquire gil;
    try {
        nb::handle hook(pluginPreload);
        hook(name);
    } catch (...) {
        // A wheel that cannot be loaded shows up as the plug-in's own load error, which names the package.
    }
}

} // namespace

NB_MODULE(_creekdb, m) {
    m.doc() = "creekdb: GPU graph database client (Database, Connection, PreparedStatement, QueryResult)";
    m.attr("__version__") = CREEKDB_VERSION;
    m.def("_memory_used", [] { return creekdb::gpu::memoryUsed(); }, "Bytes the engine's device resource holds now.");
    m.def(
        "_jit_stats",
        [] {
            const auto st = creekdb::fusion::stats();
            nb::dict d;
            d["compilations"] = st.compilations;
            d["compile_failures"] = st.compileFailures;
            d["launches"] = st.launches;
            d["last_error"] = st.lastError;
            return d;
        },
        "Counters of the fused-expression JIT (NVRTC): compilations, compile_failures, launches, last_error.");
    m.def(
        "_set_plugin_preload",
        [](nb::object hook) {
            if (hook.is_none()) { // at exit (creekdb/__init__.py): no more calls into Python
                creekdb::plugins::setPreloadHook(nullptr, nullptr);
                return;
            }
            Py_XINCREF(hook.ptr());
            pluginPreload = hook.ptr();
            creekdb::plugins::setPreloadHook(&preloadPlugin, nullptr);
        },
        "hook"_a.none(), "hook(name) runs before the plug-in `name` (cugraph, cuvs) is loaded; None removes it.");
    m.def(
        "_add_plugin_path", [](const std::string& directory) { creekdb::plugins::addSearchDirectory(directory); },
        "directory"_a, "Also look for plug-ins (libcreekdb_*.so) in this directory (an absolute path).");
    m.def(
        "_plugin_available",
        [](const std::string& name) {
            nb::gil_scoped_release release; // the loader runs the preload hook, which takes the GIL
            return creekdb::plugins::available(name);
        },
        "name"_a,
        "Whether the plug-in `name` (cugraph, cuvs) and its RAPIDS library can be loaded; loads it if so.");
    m.def("_sample_neighbors", &sampleNeighbors, "graph"_a, "seeds"_a, "num_seeds"_a, "batches"_a, "fanouts"_a,
        "replace"_a, "weighted"_a, "rng_seed"_a, "ML-01: GNN neighbour sampling over an exported graph; see creekdb.ml.");

    nb::class_<PyDeviceArray>(m, "DeviceArray",
        "A tensor in device memory over the engine's own buffers: torch.from_dlpack, cupy.asarray and "
        "pylibcudf.Column.from_arrow read it without copying. It keeps the buffers alive.")
        .def_prop_ro("ptr", &PyDeviceArray::ptr, "The device address of the first element.")
        .def_prop_ro("shape", &PyDeviceArray::shape)
        .def_prop_ro("dtype", &PyDeviceArray::dtype, "numpy.dtype of the elements.")
        .def("__len__", &PyDeviceArray::length)
        .def_prop_ro("__cuda_array_interface__", &PyDeviceArray::cudaArrayInterface)
        .def("__dlpack_device__", [](const PyDeviceArray& a) { return nb::make_tuple(static_cast<int>(kDLCUDA), a.device()); })
        .def(
            "__dlpack__",
            [](const PyDeviceArray& a, nb::kwargs) { return a.dlpack(); },
            "kwargs"_a, "A DLPack capsule (dltensor); stream, max_version and the rest are not needed.")
        .def("__arrow_c_schema__", &PyDeviceArray::arrowSchema)
        .def(
            "__arrow_c_device_array__",
            [](const PyDeviceArray& a, nb::handle /*requested_schema*/, nb::kwargs) { return a.arrowDeviceArray(); },
            "requested_schema"_a = nb::none(), "kwargs"_a);

    nb::class_<PyGraphExport>(m, "_GraphExport")
        .def_ro("num_vertices", &PyGraphExport::numVertices)
        .def_ro("num_edges", &PyGraphExport::numEdges)
        .def_ro("shares_storage", &PyGraphExport::sharesStorage)
        .def_ro("symmetric", &PyGraphExport::symmetric)
        .def_ro("offsets", &PyGraphExport::offsets)
        .def_ro("indices", &PyGraphExport::indices)
        .def_ro("edge_ids", &PyGraphExport::edgeIds)
        .def_ro("node_ids", &PyGraphExport::nodeIds)
        .def_ro("weights", &PyGraphExport::weights);

    nb::class_<PyDatabase>(m, "Database", "A database directory, or an in-memory database when path is empty.")
        .def(
            "__init__",
            [](PyDatabase* self, const std::string& path, uint64_t gpu_memory_limit, uint64_t host_memory_limit,
               bool read_only, int gpu_device, bool gpu_direct_storage, uint64_t gpu_cache_limit,
               uint32_t segment_size_log2, uint64_t max_num_threads, bool enable_compression, uint64_t max_db_size,
               bool auto_checkpoint, uint64_t checkpoint_threshold, bool force_checkpoint_on_close,
               bool throw_on_wal_replay_failure, bool enable_checksums, uint32_t thread_qos, bool upgrade_storage) {
                creekdb::SystemConfig config;
                config.gpuMemoryLimit = gpu_memory_limit;
                config.hostMemoryLimit = host_memory_limit;
                config.readOnly = read_only;
                config.gpuDevice = gpu_device;
                config.gpuDirectStorage = gpu_direct_storage;
                config.gpuCacheLimit = gpu_cache_limit;
                config.segmentSizeLog2 = segment_size_log2;
                config.maxNumThreads = max_num_threads;
                config.enableCompression = enable_compression;
                config.maxDBSize = max_db_size;
                config.autoCheckpoint = auto_checkpoint;
                config.checkpointThreshold = checkpoint_threshold;
                config.forceCheckpointOnClose = force_checkpoint_on_close;
                config.throwOnWalReplayFailure = throw_on_wal_replay_failure;
                config.enableChecksums = enable_checksums;
                config.threadQos = thread_qos;
                config.upgradeStorage = upgrade_storage;
                std::unique_ptr<creekdb::Database> db;
                {
                    nb::gil_scoped_release release;
                    db = std::make_unique<creekdb::Database>(path, config);
                }
                new (self) PyDatabase{std::make_shared<PyDatabase::Shared>(std::move(db))};
            },
            "path"_a = "", "gpu_memory_limit"_a = 0, "host_memory_limit"_a = 0, "read_only"_a = false,
            "gpu_device"_a = 0, "gpu_direct_storage"_a = false, "gpu_cache_limit"_a = 0, "segment_size_log2"_a = 0,
            "max_num_threads"_a = 0, "enable_compression"_a = true, "max_db_size"_a = 0, "auto_checkpoint"_a = true,
            "checkpoint_threshold"_a = 0, "force_checkpoint_on_close"_a = true, "throw_on_wal_replay_failure"_a = true,
            "enable_checksums"_a = true, "thread_qos"_a = 0, "upgrade_storage"_a = false,
            "gpu_memory_limit: bytes of device memory (0 = 80% of what is free, less 256 MiB); host_memory_limit: bytes "
            "of host cache (0 = 25% of physical memory); gpu_cache_limit: bytes of column-chunk cache on the GPU "
            "(0 = half of gpu_memory_limit); segment_size_log2: log2 of rows per segment for a new database "
            "(0 = 20); max_num_threads: host worker threads (0 = hardware); max_db_size: bytes on disk a "
            "checkpoint may reach (0 = no limit); checkpoint_threshold: WAL bytes before an automatic "
            "checkpoint (0 = 64 MiB); thread_qos: macOS QoS class of host threads (0 = default); "
            "upgrade_storage: open an older storage format for writing by upgrading it in place, which cannot "
            "be undone")
        .def("close", [](PyDatabase& self) { self.close(); },
             "Closes the database, and first the connections still open on it: their next call raises.")
        .def("__enter__", [](PyDatabase& self) -> PyDatabase& { return self; }, nb::rv_policy::reference)
        .def("__exit__", [](PyDatabase& self, nb::args) { self.close(); });

    nb::class_<PyPreparedStatement>(m, "PreparedStatement")
        .def("is_success", [](const PyPreparedStatement& s) { return s.statement->isSuccess(); })
        .def("get_error_message", [](const PyPreparedStatement& s) { return s.statement->getErrorMessage(); });

    nb::class_<PyQueryResult>(m, "QueryResult")
        .def("get_column_names", [](const PyQueryResult& r) { return r.get().getColumnNames(); })
        .def("get_column_data_types",
             [](const PyQueryResult& r) {
                 std::vector<std::string> types;
                 for (const auto& t : r.get().getColumnTypes()) {
                     types.push_back(t.toString());
                 }
                 return types;
             })
        .def("get_num_tuples", [](const PyQueryResult& r) { return r.get().getNumRows(); })
        .def("__len__", [](const PyQueryResult& r) { return r.get().getNumRows(); })
        .def_prop_ro("num_columns", [](const PyQueryResult& r) { return r.get().getNumColumns(); })
        .def("has_next", &PyQueryResult::hasNext)
        .def("get_next", &PyQueryResult::next, "The next row as a list.")
        .def("reset_iterator", &PyQueryResult::reset)
        .def("__iter__", [](PyQueryResult& r) -> PyQueryResult& { return r; }, nb::rv_policy::reference)
        .def("__next__", &PyQueryResult::next)
        .def(
            "get_all",
            [](PyQueryResult& r) {
                nb::list rows;
                for (uint64_t i = 0; i < r.get().getNumRows(); ++i) {
                    rows.append(r.row(i));
                }
                return rows;
            },
            "All rows as lists.")
        .def(
            "get_value",
            [](const PyQueryResult& r, uint64_t row, uint64_t column) {
                if (row >= r.get().getNumRows() || column >= r.get().getNumColumns()) {
                    throw nb::index_error("cell out of range");
                }
                return toPython(r.get().getValue(row, column));
            },
            "row"_a, "column"_a)
        .def("get_compiling_time", [](const PyQueryResult& r) { return r.get().getCompileTimeMs(); },
             "Milliseconds.")
        .def("get_execution_time", [](const PyQueryResult& r) { return r.get().getExecutionTimeMs(); },
             "Milliseconds.")
        .def("has_next_query_result", [](const PyQueryResult& r) { return r.get().getNextResult() != nullptr; })
        .def("get_next_query_result", &PyQueryResult::nextResult,
             "The result of the next statement when the query held several, or None.")
        .def("__str__", [](const PyQueryResult& r) { return r.get().toString(); })
        .def(
            "get_batch_errors",
            [](const PyQueryResult& r) { return r.get().impl().batchErrors; },
            "execute_batch: {parameter set index (q): error message} for the sets that failed on their own. "
            "Their rows are absent; the other sets' rows are complete.")
        .def(
            "__arrow_c_device_array__",
            [](PyQueryResult& r, nb::handle /*requested_schema*/, nb::kwargs) { return exportArrowDevice(r); },
            "requested_schema"_a = nb::none(), "kwargs"_a,
            "Arrow PyCapsule interface: (schema capsule, device array capsule) of a struct array with one "
            "child per column, in CUDA device memory, without copying (BOOL columns are converted: an Arrow "
            "boolean is a bit). The export holds the result's buffers; the result stays readable.")
        .def(
            "__arrow_c_schema__",
            [](const PyQueryResult& r) { return schemaCapsule(hostSchema(r)); },
            "Arrow PyCapsule interface: the schema of __arrow_c_array__ and __arrow_c_stream__.")
        .def(
            "__arrow_c_array__",
            [](const PyQueryResult& r, nb::handle /*requested_schema*/) { return exportArrowHost(r); },
            "requested_schema"_a = nb::none(),
            "Arrow PyCapsule interface: (schema capsule, array capsule), copied to the host.")
        .def(
            "__arrow_c_stream__",
            [](const PyQueryResult& r, nb::handle /*requested_schema*/) { return exportArrowStream(r); },
            "requested_schema"_a = nb::none(),
            "Arrow PyCapsule interface: a stream of one batch, copied to the host.")
        .def(
            "column_array",
            [](const PyQueryResult& r, nb::handle column) { return r.columnArray(column); },
            "column"_a,
            "A column (name or index) as a DeviceArray over its own device memory, no copy: one dimension "
            "for numbers, BOOL, DATE, TIMESTAMP, INTERNAL_ID, two for lists of equal length. NULLs raise "
            "ValueError, other types TypeError.")
        .def(
            "_device_buffers",
            [](const PyQueryResult& r) {
                nb::list out;
                for (const auto& column : r.device()) {
                    out.append(columnBuffers(column));
                }
                return out;
            },
            "The device addresses of each column's buffers, for comparing with what a consumer holds.")
        .def(
            "_child_names",
            [](const PyQueryResult& r) {
                const auto metadata = creekdb::capi::arrowMetadata(r.get().getColumnNames(), r.get().getColumnTypes());
                nb::list out;
                size_t i = 0;
                for (const auto& column : r.device()) {
                    out.append(childNames(metadata[i++], column));
                }
                return out;
            },
            "Names inside each column, nested, as cudf.DataFrame.from_pylibcudf takes them.");

    nb::class_<PyConnection>(m, "Connection")
        .def(nb::init<PyDatabase&>(), "database"_a, nb::keep_alive<1, 2>())
        .def(
            "execute",
            [](PyConnection& c, nb::handle query, nb::handle parameters) {
                const creekdb::Parameters params = parametersFromPython(parameters);
                std::unique_ptr<creekdb::QueryResult> result;
                if (nb::isinstance<nb::str>(query)) {
                    const std::string text = nb::cast<std::string>(query);
                    if (!params.empty()) {
                        auto statement = c.get().prepare(text);
                        if (!statement->isSuccess()) {
                            throw std::runtime_error(statement->getErrorMessage());
                        }
                        nb::gil_scoped_release release;
                        result = c.get().execute(statement.get(), params);
                    } else {
                        nb::gil_scoped_release release;
                        result = c.get().query(text);
                    }
                } else {
                    auto& statement = nb::cast<PyPreparedStatement&>(query);
                    if (!statement.statement->isSuccess()) {
                        throw std::runtime_error(statement.statement->getErrorMessage());
                    }
                    nb::gil_scoped_release release;
                    result = c.get().execute(statement.statement.get(), params);
                }
                return wrap(std::move(result));
            },
            "query"_a, "parameters"_a = nb::none(), nb::keep_alive<0, 1>(),
            "Runs a query string (several statements: see QueryResult.get_next_query_result) or a "
            "PreparedStatement, with parameters given as a dict. Raises RuntimeError if it fails.")
        .def(
            "prepare",
            [](PyConnection& c, const std::string& query) {
                return std::make_unique<PyPreparedStatement>(PyPreparedStatement{c.get().prepare(query)});
            },
            "query"_a)
        .def(
            "execute_batch",
            [](PyConnection& c, nb::handle query, nb::handle parameterSets) {
                std::unique_ptr<creekdb::PreparedStatement> own;
                creekdb::PreparedStatement* statement = nullptr;
                if (nb::isinstance<nb::str>(query)) {
                    own = c.get().prepare(nb::cast<std::string>(query));
                    statement = own.get();
                } else {
                    statement = nb::cast<PyPreparedStatement&>(query).statement.get();
                }
                if (!statement->isSuccess()) {
                    throw std::runtime_error(statement->getErrorMessage());
                }
                std::vector<creekdb::Parameters> sets;
                for (nb::handle p : parameterSets) {
                    sets.push_back(parametersFromPython(p));
                }
                if (sets.empty()) {
                    throw nb::value_error("execute_batch needs at least one parameter set");
                }
                std::unique_ptr<creekdb::QueryResult> result;
                {
                    nb::gil_scoped_release release;
                    result = c.get().executeBatch(statement, sets);
                }
                return wrap(std::move(result));
            },
            "statement"_a, "parameter_sets"_a, nb::keep_alive<0, 1>(),
            "Runs a prepared read-only statement (or a query string) once for all parameter sets, against "
            "one snapshot; the result has a leading column \"q\" with the index of each row's parameter set. "
            "A set that fails on its own loses its rows and appears in QueryResult.get_batch_errors(); the "
            "others are complete. RuntimeError if every set fails.")
        // expression hook: FN-UDF.
        .def(
            "create_function",
            [](PyConnection& c, const std::string& name, nb::callable function, nb::handle paramsType,
                nb::handle returnType, bool defaultNullHandling, bool deterministic) {
                auto [params, result] = udfSignature(function, paramsType, returnType);
                creekdb::UdfOptions options;
                options.callOnNull = !defaultNullHandling;
                options.deterministic = deterministic;
                // The function may outlive this call's GIL: the engine calls it from a query, with
                // the GIL released by execute(), and drops it when the database closes.
                auto holder = std::make_shared<PyCallable>(std::move(function));
                c.get().createValueFunction(name, std::move(params), std::move(result),
                    [holder](const std::vector<Value>& args) {
                        nb::gil_scoped_acquire gil;
                        nb::list arguments;
                        for (const Value& a : args) {
                            arguments.append(toPython(a));
                        }
                        return fromPython(holder->function(*arguments));
                    },
                    options);
            },
            "name"_a, "function"_a, "params_type"_a = nb::none(), "return_type"_a = nb::none(),
            "default_null_handling"_a = true, "deterministic"_a = false,
            "Makes a Python function callable from Cypher (FN-UDF). Types are type names as written in "
            "CAST ('INT64', 'DOUBLE[]') or int, float, str, bool, bytes, datetime.date and "
            "datetime.datetime; left out, they come from the function's annotations. With "
            "default_null_handling a row with a None argument gives NULL without a call. Runs on the host.")
        .def(
            "create_cuda_function",
            [](PyConnection& c, const std::string& name, const std::string& source, nb::list paramsType,
                nb::handle returnType, const std::string& entry) {
                std::vector<LogicalType> params;
                for (nb::handle p : paramsType) {
                    params.push_back(udfType(p));
                }
                auto result = udfType(returnType);
                nb::gil_scoped_release release; // NVRTC compiles it now
                c.get().createCudaFunction(name, std::move(params), std::move(result), source, entry);
            },
            "name"_a, "source"_a, "params_type"_a, "return_type"_a, "entry"_a = "",
            "Makes a CUDA function callable from Cypher (FN-UDF): `source` defines `__device__ R entry(A...)` "
            "for fixed-width types (int64_t for 'INT64', double for 'DOUBLE', bool for 'BOOL'); `entry` "
            "defaults to `name`. Compiled by NVRTC now (a compile error raises with its log); runs on the GPU.")
        .def(
            "register_arrow",
            [](PyConnection& c, const std::string& name, nb::handle data) {
                const nb::tuple capsules = arrowCapsules(data, "__arrow_c_array__", "register_arrow");
                const auto* schema = arrowCapsule<ArrowSchema>(capsules[0], "arrow_schema");
                const auto* array = arrowCapsule<ArrowArray>(capsules[1], "arrow_array");
                nb::gil_scoped_release release;
                c.get().registerArrow(name, *schema, *array);
            },
            "name"_a, "data"_a,
            "Makes a record batch on the host (any object with __arrow_c_array__, such as a "
            "pyarrow.RecordBatch) readable as LOAD FROM name on this connection. It is copied to the GPU.")
        .def(
            "_register_stream",
            [](PyConnection& c, const std::string& name, nb::handle data) {
                if (!nb::hasattr(data, "__arrow_c_stream__")) {
                    throw nb::type_error("the object has no __arrow_c_stream__");
                }
                nb::object capsule = data.attr("__arrow_c_stream__")();
                auto* stream = static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(capsule.ptr(), "arrow_array_stream"));
                if (stream == nullptr) {
                    throw nb::python_error();
                }
                nb::gil_scoped_release release;
                creekdb::Chunk chunk = chunkFromArrowStream(*stream);
                c.get().registerTable(name, std::move(chunk.table), std::move(chunk.names), std::move(chunk.types));
            },
            "name"_a, "data"_a, "Every batch of an Arrow stream on the host, as one client table.")
        .def(
            "register_table",
            [](PyConnection& c, const std::string& name, nb::handle data) {
                const nb::tuple capsules = arrowCapsules(data, "__arrow_c_device_array__", "register_table");
                const auto* schema = arrowCapsule<ArrowSchema>(capsules[0], "arrow_schema");
                const auto* array = arrowCapsule<ArrowDeviceArray>(capsules[1], "arrow_device_array");
                nb::gil_scoped_release release;
                creekdb::Chunk chunk = creekdb::extension::chunkFromArrowDevice(*schema, *array);
                c.get().registerTable(name, std::move(chunk.table), std::move(chunk.names), std::move(chunk.types));
            },
            "name"_a, "data"_a,
            "Makes a table in device memory (any object with __arrow_c_device_array__, such as a "
            "pylibcudf.Table or a QueryResult) readable as LOAD FROM name on this connection. It is copied "
            "within device memory.")
        .def(
            "_register_device",
            [](PyConnection& c, const std::string& name, nb::handle data, std::vector<std::string> names,
                nb::handle fieldNames) {
                const nb::tuple capsules = arrowCapsules(data, "__arrow_c_device_array__", "register");
                const auto* schema = arrowCapsule<ArrowSchema>(capsules[0], "arrow_schema");
                const auto* array = arrowCapsule<ArrowDeviceArray>(capsules[1], "arrow_device_array");
                creekdb::Chunk chunk;
                {
                    nb::gil_scoped_release release;
                    chunk = creekdb::extension::chunkFromArrowDevice(*schema, *array);
                }
                if (names.size() != chunk.types.size()) {
                    throw nb::value_error("register: one name per column");
                }
                size_t i = 0;
                for (nb::handle fields : fieldNames) {
                    chunk.types.at(i) = withFieldNames(chunk.types.at(i), fields);
                    ++i;
                }
                c.get().registerTable(name, std::move(chunk.table), std::move(names), std::move(chunk.types));
            },
            "name"_a, "data"_a, "names"_a, "field_names"_a,
            "A device table whose schema has no names (pylibcudf.Table), with the names given.")
        .def(
            "_export_graph",
            [](PyConnection& c, const std::string& name, const std::string& weight) {
                creekdb::GraphExport g;
                {
                    nb::gil_scoped_release release;
                    g = creekdb::exportGraph(c.get(), name, weight);
                }
                const auto array = [&](const void* data, int64_t n, cudf::type_id id) {
                    return nb::cast(std::make_unique<PyDeviceArray>(g.owner, data, std::vector<int64_t>{n},
                        dlTypeOf(cudf::data_type{id})));
                };
                auto out = std::make_unique<PyGraphExport>();
                out->numVertices = g.numVertices;
                out->numEdges = g.numEdges;
                out->sharesStorage = g.sharesStorage;
                out->symmetric = g.symmetric;
                out->offsets = array(g.offsets, g.numVertices + 1, cudf::type_id::INT64);
                out->indices = array(g.indices, g.numEdges, cudf::type_id::INT64);
                out->edgeIds = array(g.edgeIds, g.numEdges, cudf::type_id::INT64);
                out->nodeIds = array(g.nodeIds, g.numVertices, cudf::type_id::INT64);
                out->weights = g.weights == nullptr ? nb::none()
                                                    : array(g.weights, g.numEdges, cudf::type_id::FLOAT64);
                out->native = std::move(g);
                return out;
            },
            "name"_a, "weight"_a = "", "The arrays of a projected graph; see creekdb.Connection.export_graph.")
        .def("unregister_table", [](PyConnection& c, const std::string& name) { c.get().unregisterTable(name); },
             "name"_a, "Forgets a table given to register_arrow or register_table.")
        .def("remove_function", [](PyConnection& c, const std::string& name) { c.get().dropFunction(name); }, "name"_a)
        .def("set_query_timeout", [](PyConnection& c, uint64_t ms) { c.get().setQueryTimeout(ms); }, "timeout_ms"_a)
        .def("in_transaction", [](PyConnection& c) { return c.get().inTransaction(); },
             "True between BEGIN TRANSACTION and its COMMIT / ROLLBACK on this connection.")
        .def("interrupt", [](PyConnection& c) { c.get().interrupt(); },
             "Interrupts the running query (call from another thread).")
        .def("close", &PyConnection::close);
}
