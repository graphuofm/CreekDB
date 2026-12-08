// The postgres extension (guide/09 XT-63): ATTACH 'dbname=x host=h port=p user=u password=w' AS p
// (dbtype postgres), through libpq, read-only (the session runs with
// default_transaction_read_only). Tables are p.table (schema public) or p.schema.table, read with
// ATTACHED_SCAN; SQL_QUERY('p', sql) sends SQL to the server as is.
//
// Values arrive in PostgreSQL's text format and are moved to the GPU as STRING columns that the
// cast from STRING parses there (booleans, numbers, NUMERIC, dates, timestamps, intervals, UUIDs);
// on the host only bytea (hex) and arrays are decoded. Types by OID:
//   bool BOOL, int2 INT16, int4 INT32, int8 INT64, oid UINT32, float4 FLOAT, float8 DOUBLE,
//   numeric(p, s) DECIMAL(p, s) (DOUBLE without a precision), text / varchar / bpchar / name /
//   json / jsonb / everything else STRING, bytea BLOB, date DATE, timestamp / timestamptz
//   TIMESTAMP (UTC), interval INTERVAL, uuid UUID, one-dimensional arrays of these LIST.
// Arrays of more than one dimension are an error. The dates and timestamps 'infinity' and
// '-infinity' become NULL (the engine has no such values); BC dates are an error.
// Large tables are read through a cursor, 50000 rows per round trip. A connection string without
// connect_timeout waits at most 30 seconds. SQL_QUERY results name duplicate output columns
// name, name_1, name_2, ...
#include <libpq-fe.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>

#include "extension/attach.h"
#include "extension/extension.h"
#include "extension/host_table.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"

namespace creekdb::extension {
namespace {

std::string quoteIdentifier(const std::string& name) {
    std::string out = "\"";
    for (char c : name) {
        out += c;
        if (c == '"') {
            out += '"';
        }
    }
    return out + "\"";
}

std::string qualifiedName(const std::string& table) {
    const auto dot = table.find('.');
    if (dot == std::string::npos) {
        return quoteIdentifier(table);
    }
    return quoteIdentifier(table.substr(0, dot)) + "." + quoteIdentifier(table.substr(dot + 1));
}

class Result {
public:
    explicit Result(PGresult* r) : r_(r) {}
    ~Result() { PQclear(r_); }
    Result(const Result&) = delete;
    Result& operator=(const Result&) = delete;
    PGresult* get() const { return r_; }

private:
    PGresult* r_;
};

// Scalar types by OID; 0 when not a scalar we map.
LogicalType scalarType(Oid oid, int typmod) {
    switch (oid) {
    case 16: return TypeID::BOOL;
    case 21: return TypeID::INT16;
    case 23: return TypeID::INT32;
    case 20: return TypeID::INT64;
    case 26: return TypeID::UINT32;
    case 700: return TypeID::FLOAT;
    case 701: return TypeID::DOUBLE;
    case 1700: {
        if (typmod < 4) {
            return TypeID::DOUBLE;
        }
        const int precision = ((typmod - 4) >> 16) & 0xffff;
        const int scale = (typmod - 4) & 0xffff;
        if (precision < 1 || precision > 38 || scale > precision) {
            return TypeID::DOUBLE;
        }
        return LogicalType::decimal(static_cast<uint8_t>(precision), static_cast<uint8_t>(scale));
    }
    case 17: return TypeID::BLOB;
    case 1082: return TypeID::DATE;
    case 1114:
    case 1184: return TypeID::TIMESTAMP;
    case 1186: return TypeID::INTERVAL;
    case 2950: return TypeID::UUID;
    default: return TypeID::STRING;
    }
}

// Element OIDs of the array types we map.
Oid arrayElement(Oid oid) {
    switch (oid) {
    case 1000: return 16;   // _bool
    case 1005: return 21;   // _int2
    case 1007: return 23;   // _int4
    case 1016: return 20;   // _int8
    case 1021: return 700;  // _float4
    case 1022: return 701;  // _float8
    case 1009: return 25;   // _text
    case 1015: return 1043; // _varchar
    case 1182: return 1082; // _date
    case 2951: return 2950; // _uuid
    default: return 0;
    }
}

LogicalType typeOf(Oid oid, int typmod) {
    if (const Oid element = arrayElement(oid)) {
        return LogicalType::list(scalarType(element, -1));
    }
    return scalarType(oid, typmod);
}

std::string decodeBytea(const char* text) {
    std::string out;
    if (text[0] == '\\' && text[1] == 'x') {
        auto hex = [](char c) { return c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10; };
        for (const char* p = text + 2; p[0] && p[1]; p += 2) {
            out += static_cast<char>(hex(p[0]) * 16 + hex(p[1]));
        }
        return out;
    }
    return text; // escape format: not produced with bytea_output = hex
}

// A one-dimensional array in text form, {a,"b c",NULL}, as its elements' texts.
std::vector<std::optional<std::string>> arrayElements(const char* text) {
    std::vector<std::optional<std::string>> out;
    const char* p = text;
    if (*p == '[') { // explicit bounds: [0:2]={...}
        while (*p && *p != '=') {
            ++p;
        }
        if (*p) {
            ++p;
        }
    }
    if (*p != '{') {
        throw RuntimeException(std::string("PostgreSQL: unexpected array text ") + text);
    }
    ++p;
    while (*p && *p != '}') {
        if (*p == '{') { // before the element is read: {{a,b},{c,d}} is not ['{a', 'b']
            throw NotImplementedException("PostgreSQL arrays of more than one dimension are not supported.");
        }
        std::string element;
        bool quoted = false;
        if (*p == '"') {
            quoted = true;
            ++p;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) {
                    ++p;
                }
                element += *p++;
            }
            if (*p == '"') {
                ++p;
            }
        } else {
            while (*p && *p != ',' && *p != '}') {
                element += *p++;
            }
        }
        if (!quoted && element == "NULL") {
            out.emplace_back(std::nullopt);
        } else {
            out.emplace_back(std::move(element));
        }
        if (*p == ',') {
            ++p;
        }
    }
    return out;
}

// An integer of the element type, or an error that names the text (std::sto* would throw a bare
// std::invalid_argument / std::out_of_range).
int64_t integerElement(const std::string& text, int64_t low, int64_t high, const LogicalType& type) {
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0' || errno == ERANGE || v < low || v > high) {
        throw RuntimeException("PostgreSQL: array element '" + text + "' is not a " + type.toString() + ".");
    }
    return v;
}

Value scalarValue(const std::optional<std::string>& text, const LogicalType& type) {
    if (!text) {
        return Value::null(type);
    }
    switch (type.id()) {
    case TypeID::BOOL: return Value(*text == "t" || *text == "true");
    case TypeID::INT16: return Value::fixed(type, static_cast<int16_t>(integerElement(*text, INT16_MIN, INT16_MAX, type)));
    case TypeID::INT32: return Value::fixed(type, static_cast<int32_t>(integerElement(*text, INT32_MIN, INT32_MAX, type)));
    case TypeID::INT64: return Value(integerElement(*text, INT64_MIN, INT64_MAX, type));
    // Not std::stof, std::stod: they refuse the subnormal values a column can hold.
    case TypeID::FLOAT: return Value::fixed(type, std::strtof(text->c_str(), nullptr));
    case TypeID::DOUBLE: return Value(std::strtod(text->c_str(), nullptr));
    case TypeID::DATE:
    case TypeID::UUID: return Value(*text); // staged as text below
    default: return Value(*text);
    }
}

struct ConnectionDeleter {
    void operator()(PGconn* c) const { PQfinish(c); }
};

class PostgresDatabase final : public AttachedDatabase {
public:
    explicit PostgresDatabase(const AttachRequest& request) : connInfo_(request.path) {
        std::string info = connInfo_;
        if (info.find("connect_timeout") == std::string::npos && info.rfind("postgres", 0) != 0) {
            info += " connect_timeout=30"; // not the kernel's TCP timeout for an unreachable host
        }
        conn_.reset(PQconnectdb(info.c_str()));
        if (PQstatus(conn_.get()) != CONNECTION_OK) {
            throw RuntimeException("Cannot attach PostgreSQL database: " + std::string(PQerrorMessage(conn_.get())));
        }
        // conn_ is released by its deleter if this throws.
        Result(exec("SET default_transaction_read_only = on; SET TimeZone = 'UTC'; SET DateStyle = 'ISO, YMD'; "
                    "SET IntervalStyle = 'postgres'; SET bytea_output = 'hex'; SET extra_float_digits = 3"));
    }

    std::string dbType() const override { return "postgres"; }

    std::vector<std::string> tableNames() override {
        std::lock_guard lock(mutex_);
        Result r(exec("SELECT CASE WHEN table_schema = 'public' THEN table_name ELSE table_schema || '.' || "
                      "table_name END FROM information_schema.tables WHERE table_schema NOT IN "
                      "('pg_catalog', 'information_schema') ORDER BY 1"));
        std::vector<std::string> names;
        for (int i = 0; i < PQntuples(r.get()); ++i) {
            names.emplace_back(PQgetvalue(r.get(), i, 0));
        }
        return names;
    }

    processor::Schema tableSchema(const std::string& table) override {
        std::lock_guard lock(mutex_);
        return schemaLocked(table);
    }

    Chunk scan(const std::string& table) override {
        std::lock_guard lock(mutex_);
        const processor::Schema schema = schemaLocked(table);
        Result(exec("BEGIN"));
        try {
            Result(exec("DECLARE creekdb_scan NO SCROLL CURSOR FOR SELECT * FROM " + qualifiedName(table)));
            HostTableBuilder builder(schema, stagingOf(schema));
            while (true) {
                Result batch(exec("FETCH 50000 FROM creekdb_scan"));
                if (PQntuples(batch.get()) == 0) {
                    break;
                }
                addRows(builder, batch.get(), schema);
            }
            Result(exec("CLOSE creekdb_scan"));
            Result(exec("COMMIT"));
            return builder.finish("postgres scan (src/extension/postgres/postgres_extension.cpp)");
        } catch (...) {
            PQclear(PQexec(conn_.get(), "ROLLBACK"));
            throw;
        }
    }

    Chunk query(const std::string& text) override {
        std::lock_guard lock(mutex_);
        Result r(exec(text));
        processor::Schema schema;
        std::set<std::string> names;
        for (int c = 0; c < PQnfields(r.get()); ++c) {
            std::string name = PQfname(r.get(), c);
            for (int k = 1; !names.insert(name).second; ++k) { // SELECT 1, 1: ?column?, ?column?_1
                name = std::string(PQfname(r.get(), c)) + "_" + std::to_string(k);
            }
            schema.add(name, typeOf(PQftype(r.get(), c), PQfmod(r.get(), c)));
        }
        HostTableBuilder builder(schema, stagingOf(schema));
        addRows(builder, r.get(), schema);
        return builder.finish("postgres query (src/extension/postgres/postgres_extension.cpp)");
    }

    void clearCache() override {
        std::lock_guard lock(mutex_);
        schemas_.clear();
    }

private:
    PGresult* exec(const std::string& sql) {
        PGresult* r = PQexec(conn_.get(), sql.c_str());
        const auto status = PQresultStatus(r);
        if (status != PGRES_COMMAND_OK && status != PGRES_TUPLES_OK) {
            const std::string message = PQresultErrorMessage(r);
            PQclear(r);
            throw RuntimeException("PostgreSQL: " + message);
        }
        return r;
    }

    processor::Schema schemaLocked(const std::string& table) {
        if (auto it = schemas_.find(table); it != schemas_.end()) {
            return it->second;
        }
        processor::Schema schema;
        try {
            Result r(exec("SELECT * FROM " + qualifiedName(table) + " LIMIT 0"));
            for (int c = 0; c < PQnfields(r.get()); ++c) {
                schema.add(PQfname(r.get(), c), typeOf(PQftype(r.get(), c), PQfmod(r.get(), c)));
            }
        } catch (const RuntimeException& e) {
            throw BinderException("Table " + table + " cannot be read from the attached PostgreSQL database: " +
                                  e.what());
        }
        schemas_[table] = schema;
        return schema;
    }

    // Text for scalar columns (parsed on the GPU), the decoded value for BLOB and LIST.
    static std::vector<LogicalType> stagingOf(const processor::Schema& schema) {
        std::vector<LogicalType> staging;
        for (const auto& t : schema.types) {
            staging.push_back(t.id() == TypeID::BLOB || t.id() == TypeID::LIST ? t : LogicalType(TypeID::STRING));
        }
        return staging;
    }

    static void addRows(HostTableBuilder& builder, PGresult* r, const processor::Schema& schema) {
        const int n = PQntuples(r);
        for (int i = 0; i < n; ++i) {
            std::vector<Value> row;
            for (size_t c = 0; c < schema.size(); ++c) {
                const int col = static_cast<int>(c);
                const auto& type = schema.types[c];
                if (PQgetisnull(r, i, col)) {
                    row.push_back(Value::null(builder.stagingType(c)));
                    continue;
                }
                const char* text = PQgetvalue(r, i, col);
                if ((type.id() == TypeID::DATE || type.id() == TypeID::TIMESTAMP) &&
                    (std::strcmp(text, "infinity") == 0 || std::strcmp(text, "-infinity") == 0)) {
                    row.push_back(Value::null(builder.stagingType(c))); // no such value here
                    continue;
                }
                if (type.id() == TypeID::BLOB) {
                    row.push_back(Value::text(type, decodeBytea(text)));
                } else if (type.id() == TypeID::LIST) {
                    const auto& child = type.childType();
                    std::vector<Value> elements;
                    for (const auto& e : arrayElements(text)) {
                        if (HostTableBuilder::stagedAsText(child) && child.id() != TypeID::STRING) {
                            throw NotImplementedException("PostgreSQL arrays of " + child.toString() +
                                                          " are not supported.");
                        }
                        elements.push_back(scalarValue(e, child));
                    }
                    row.push_back(Value::nested(type, std::move(elements)));
                } else {
                    row.push_back(Value(std::string(text)));
                }
            }
            builder.addRow(std::move(row));
        }
    }

    std::string connInfo_;
    std::unique_ptr<PGconn, ConnectionDeleter> conn_;
    std::mutex mutex_;
    std::map<std::string, processor::Schema> schemas_;
};

} // namespace
} // namespace creekdb::extension

// The plug-in libcreekdb_postgres.so: libcreekdb registers the name and opens this on LOAD (plugin_extensions.cpp).
CREEKDB_EXTENSION_ENTRY {
    context.addAttachHandler("postgres", [](const creekdb::extension::AttachRequest& request) {
        return std::make_shared<creekdb::extension::PostgresDatabase>(request);
    });
}
