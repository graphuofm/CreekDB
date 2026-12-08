// The sqlite extension (guide/09 XT-64): ATTACH 'file.db' AS s (dbtype sqlite), read-only. Tables
// are read with ATTACHED_SCAN('s.table') (LOAD FROM s.table once the binder resolves it) and
// SQL_QUERY('s', 'SELECT ...'). Column types follow SQLite's type affinity of the declared type:
//   BOOL*                         BOOL
//   *INT*                         INT64
//   *CHAR*, *CLOB*, *TEXT*, none  STRING
//   *BLOB*                        BLOB
//   *REAL*, *FLOA*, *DOUB*        DOUBLE
//   DATE                          DATE      (text parsed on the GPU)
//   DATETIME, TIMESTAMP*          TIMESTAMP (text parsed on the GPU)
//   anything else (NUMERIC...)    DOUBLE
// A DATE / DATETIME cell stored as an INTEGER is Unix seconds (milliseconds past 1e11), as a REAL a
// Julian day, formatted on the host. A value whose storage class does not fit its column (text in
// an INTEGER column, a REAL that is not a whole number in range in an INTEGER column) is an error.
// SQL_QUERY results name duplicate output columns name, name_1, name_2, ...
#include <sqlite3.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <set>

#include "extension/attach.h"
#include "extension/extension.h"
#include "extension/host_table.h"
#include "creekdb/exception.h"

namespace creekdb::extension {
namespace {

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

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

LogicalType typeOfDeclared(const std::string& declared) {
    const std::string t = upper(declared);
    auto has = [&](const char* s) { return t.find(s) != std::string::npos; };
    if (t.rfind("BOOL", 0) == 0) {
        return TypeID::BOOL;
    }
    if (has("INT")) {
        return TypeID::INT64;
    }
    if (t.empty() || has("CHAR") || has("CLOB") || has("TEXT")) {
        return TypeID::STRING;
    }
    if (has("BLOB")) {
        return TypeID::BLOB;
    }
    if (t == "DATE") {
        return TypeID::DATE;
    }
    if (t == "DATETIME" || t.rfind("TIMESTAMP", 0) == 0) {
        return TypeID::TIMESTAMP;
    }
    return TypeID::DOUBLE; // REAL, FLOAT, DOUBLE and NUMERIC affinity
}

class Statement {
public:
    Statement(sqlite3* db, const std::string& sql) {
        if (sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt_, nullptr) != SQLITE_OK) {
            const std::string message = sqlite3_errmsg(db);
            sqlite3_finalize(stmt_);
            throw RuntimeException("SQLite: " + message);
        }
    }
    ~Statement() { sqlite3_finalize(stmt_); }
    sqlite3_stmt* get() const { return stmt_; }
    bool step(sqlite3* db) {
        const int rc = sqlite3_step(stmt_);
        if (rc == SQLITE_ROW) {
            return true;
        }
        if (rc != SQLITE_DONE) {
            throw RuntimeException(std::string("SQLite: ") + sqlite3_errmsg(db));
        }
        return false;
    }

private:
    sqlite3_stmt* stmt_ = nullptr;
};

// One cell as SQLite stores it.
struct Cell {
    int storage = SQLITE_NULL;
    int64_t integer = 0;
    double real = 0;
    std::string bytes;
};

Cell cellAt(sqlite3_stmt* s, int c) {
    Cell cell;
    cell.storage = sqlite3_column_type(s, c);
    switch (cell.storage) {
    case SQLITE_INTEGER: cell.integer = sqlite3_column_int64(s, c); break;
    case SQLITE_FLOAT: cell.real = sqlite3_column_double(s, c); break;
    case SQLITE_TEXT:
    case SQLITE_BLOB: {
        const auto* data = static_cast<const char*>(sqlite3_column_blob(s, c));
        cell.bytes.assign(data ? data : "", static_cast<size_t>(sqlite3_column_bytes(s, c)));
        break;
    }
    default: break;
    }
    return cell;
}

const char* storageName(int storage) {
    switch (storage) {
    case SQLITE_INTEGER: return "INTEGER";
    case SQLITE_FLOAT: return "REAL";
    case SQLITE_TEXT: return "TEXT";
    case SQLITE_BLOB: return "BLOB";
    default: return "NULL";
    }
}

// The text of a date or timestamp stored as a number: Unix seconds (milliseconds when too large
// for seconds), or a Julian day when REAL, as SQLite's own date functions read them.
std::string timeText(const Cell& cell, bool date) {
    double seconds = 0;
    if (cell.storage == SQLITE_INTEGER) {
        seconds = static_cast<double>(cell.integer);
        if (std::fabs(seconds) >= 1e11) { // milliseconds: beyond the year 5138 in seconds
            seconds /= 1000;
        }
    } else {
        seconds = (cell.real - 2440587.5) * 86400.0; // Julian day
    }
    const double whole = std::floor(seconds);
    const auto t = static_cast<time_t>(whole);
    const auto micros = static_cast<long>(std::llround((seconds - whole) * 1e6)) % 1000000;
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[64];
    if (date) {
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
    } else if (micros) {
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d.%06ld", tm.tm_year + 1900, tm.tm_mon + 1,
                      tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, micros);
    } else {
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                      tm.tm_hour, tm.tm_min, tm.tm_sec);
    }
    return buf;
}

Value valueOf(const Cell& cell, const LogicalType& staging, const LogicalType& target, const std::string& column) {
    if (cell.storage == SQLITE_NULL) {
        return Value::null(staging);
    }
    auto mismatch = [&]() -> Value {
        throw RuntimeException("SQLite column " + column + " of type " + target.toString() + " holds a " +
                               storageName(cell.storage) + " value.");
    };
    switch (staging.id()) {
    case TypeID::BOOL:
        return cell.storage == SQLITE_INTEGER ? Value(cell.integer != 0) : mismatch();
    case TypeID::INT64:
        if (cell.storage == SQLITE_FLOAT) { // a whole number in range; 1e300, NaN and 0.5 are not INT64
            if (std::isfinite(cell.real) && cell.real >= -9223372036854775808.0 && cell.real < 9223372036854775808.0 &&
                cell.real == std::floor(cell.real)) {
                return Value(static_cast<int64_t>(cell.real));
            }
            throw RuntimeException("SQLite column " + column + " of type INT64 holds the REAL value " +
                                   std::to_string(cell.real) + ".");
        }
        return cell.storage == SQLITE_INTEGER ? Value(cell.integer) : mismatch();
    case TypeID::DOUBLE:
        return cell.storage == SQLITE_FLOAT     ? Value(cell.real)
               : cell.storage == SQLITE_INTEGER ? Value(static_cast<double>(cell.integer))
                                                : mismatch();
    case TypeID::BLOB: return Value::text(LogicalType(TypeID::BLOB), cell.bytes);
    default: // STRING (also the text of dates and timestamps)
        if ((target.id() == TypeID::DATE || target.id() == TypeID::TIMESTAMP) &&
            (cell.storage == SQLITE_INTEGER || cell.storage == SQLITE_FLOAT)) {
            return Value(timeText(cell, target.id() == TypeID::DATE));
        }
        if (cell.storage == SQLITE_INTEGER) {
            return Value(std::to_string(cell.integer));
        }
        if (cell.storage == SQLITE_FLOAT) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.17g", cell.real);
            return Value(std::string(buf));
        }
        return Value(cell.bytes);
    }
}

struct DatabaseDeleter {
    void operator()(sqlite3* db) const { sqlite3_close(db); }
};

class SqliteDatabase final : public AttachedDatabase {
public:
    explicit SqliteDatabase(const AttachRequest& request) : path_(request.path) {
        sqlite3* db = nullptr;
        const int rc = sqlite3_open_v2(path_.c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr);
        db_.reset(db); // closed by the deleter from here on, also when tableNames() throws
        if (rc != SQLITE_OK) {
            throw RuntimeException("Cannot attach SQLite database " + path_ + ": " +
                                   (db ? sqlite3_errmsg(db) : "out of memory"));
        }
        tableNames(); // fails here for files that are not SQLite databases
    }

    std::string dbType() const override { return "sqlite"; }

    std::vector<std::string> tableNames() override {
        std::lock_guard lock(mutex_);
        Statement s(db_.get(), "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE "
                               "'sqlite_%' ORDER BY name");
        std::vector<std::string> names;
        while (s.step(db_.get())) {
            names.emplace_back(reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 0)));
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
        std::string sql = "SELECT ";
        for (size_t c = 0; c < schema.size(); ++c) {
            sql += (c ? ", " : "") + quoteIdentifier(schema.names[c]);
        }
        sql += " FROM " + quoteIdentifier(table);
        Statement s(db_.get(), sql);
        HostTableBuilder builder(schema);
        while (s.step(db_.get())) {
            std::vector<Value> row;
            for (size_t c = 0; c < schema.size(); ++c) {
                row.push_back(valueOf(cellAt(s.get(), static_cast<int>(c)), builder.stagingType(c), schema.types[c],
                                      schema.names[c]));
            }
            builder.addRow(std::move(row));
        }
        return builder.finish("sqlite scan (src/extension/sqlite/sqlite_extension.cpp)");
    }

    Chunk query(const std::string& text) override {
        std::lock_guard lock(mutex_);
        Statement s(db_.get(), text);
        const int n = sqlite3_column_count(s.get());
        std::vector<std::vector<Cell>> cells;
        while (s.step(db_.get())) {
            std::vector<Cell> row;
            for (int c = 0; c < n; ++c) {
                row.push_back(cellAt(s.get(), c));
            }
            cells.push_back(std::move(row));
        }
        processor::Schema schema;
        std::set<std::string> names;
        for (int c = 0; c < n; ++c) {
            const char* declared = sqlite3_column_decltype(s.get(), c);
            LogicalType type;
            if (declared) {
                type = typeOfDeclared(declared);
            } else { // an expression: from the values
                int seen = SQLITE_NULL;
                for (const auto& row : cells) {
                    const int st = row[static_cast<size_t>(c)].storage;
                    if (st == SQLITE_NULL || st == seen) {
                        continue;
                    }
                    seen = seen == SQLITE_NULL ? st
                           : ((seen == SQLITE_INTEGER && st == SQLITE_FLOAT) || (seen == SQLITE_FLOAT && st == SQLITE_INTEGER))
                               ? SQLITE_FLOAT
                               : SQLITE_TEXT;
                }
                type = seen == SQLITE_INTEGER ? TypeID::INT64
                       : seen == SQLITE_FLOAT ? TypeID::DOUBLE
                       : seen == SQLITE_BLOB  ? TypeID::BLOB
                                              : TypeID::STRING;
            }
            std::string name = sqlite3_column_name(s.get(), c);
            for (int k = 1; !names.insert(name).second; ++k) { // SELECT 1, 1: "1", "1_1"
                name = std::string(sqlite3_column_name(s.get(), c)) + "_" + std::to_string(k);
            }
            schema.add(name, type);
        }
        HostTableBuilder builder(schema);
        for (const auto& row : cells) {
            std::vector<Value> values;
            for (size_t c = 0; c < row.size(); ++c) {
                values.push_back(valueOf(row[c], builder.stagingType(c), schema.types[c], schema.names[c]));
            }
            builder.addRow(std::move(values));
        }
        return builder.finish("sqlite query (src/extension/sqlite/sqlite_extension.cpp)");
    }

    void clearCache() override {
        std::lock_guard lock(mutex_);
        schemas_.clear();
    }

private:
    processor::Schema schemaLocked(const std::string& table) {
        if (auto it = schemas_.find(table); it != schemas_.end()) {
            return it->second;
        }
        Statement s(db_.get(), "PRAGMA table_info(" + quoteIdentifier(table) + ")");
        processor::Schema schema;
        while (s.step(db_.get())) {
            const auto* name = reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 1));
            const auto* declared = reinterpret_cast<const char*>(sqlite3_column_text(s.get(), 2));
            schema.add(name, typeOfDeclared(declared ? declared : ""));
        }
        if (schema.size() == 0) {
            throw BinderException("Table " + table + " does not exist in the attached SQLite database " + path_ + ".");
        }
        schemas_[table] = schema;
        return schema;
    }

    std::string path_;
    std::unique_ptr<sqlite3, DatabaseDeleter> db_;
    std::mutex mutex_;
    std::map<std::string, processor::Schema> schemas_;
};

} // namespace
} // namespace creekdb::extension

// The plug-in libcreekdb_sqlite.so: libcreekdb registers the name and opens this on LOAD (plugin_extensions.cpp).
CREEKDB_EXTENSION_ENTRY {
    context.addAttachHandler("sqlite", [](const creekdb::extension::AttachRequest& request) {
        return std::make_shared<creekdb::extension::SqliteDatabase>(request);
    });
}
