// The duckdb extension (guide/09 XT-62): ATTACH 'file.duckdb' AS d (dbtype duckdb), read-only and
// without external access (no file functions, no extensions, no network from DuckDB SQL).
// Tables (and views) of the main schema are d.table, others d.schema.table; SQL_QUERY('d', sql)
// runs DuckDB SQL. Results come out of DuckDB as Arrow record batches, are copied to the GPU by
// libcudf's Arrow reader and conformed to the engine's types (extension/arrow_import.h); nothing is
// converted row by row on the host. CLEAR_ATTACHED_DB_CACHE drops the cached table schemas.
#include <cudf/concatenate.hpp>
#include <cudf/interop.hpp>

#include <duckdb.h>

#include "creekdb/creekdb_c.h" // the Arrow C data interface structs

#include <algorithm>
#include <cctype>
#include <map>
#include <mutex>

#include "extension/arrow_import.h"
#include "extension/attach.h"
#include "extension/extension.h"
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

// DuckDB types that come out of Arrow as something libcudf's reader does not take (ENUM is a
// dictionary; INTERVAL, TIME, MAP, UNION, BIT, VARINT have no engine type): the scan reads them as
// VARCHAR, so one such column does not make the whole table unscannable.
bool scannedAsVarchar(std::string type) {
    std::transform(type.begin(), type.end(), type.begin(), [](unsigned char c) { return std::toupper(c); });
    for (size_t p = type.find(" WITH TIME ZONE"); p != std::string::npos; p = type.find(" WITH TIME ZONE")) {
        type.erase(p, 15); // TIMESTAMP WITH TIME ZONE is a TIMESTAMP
    }
    std::string token;
    for (size_t i = 0; i <= type.size(); ++i) {
        if (i < type.size() && (std::isalnum(static_cast<unsigned char>(type[i])) || type[i] == '_')) {
            token += type[i];
            continue;
        }
        if (token == "ENUM" || token == "INTERVAL" || token == "TIME" || token == "TIMETZ" || token == "MAP" ||
            token == "UNION" || token == "BIT" || token == "VARINT") {
            return true;
        }
        token.clear();
    }
    return false;
}

// "table" or "schema.table" as a quoted DuckDB name.
std::string qualifiedName(const std::string& table) {
    const auto dot = table.find('.');
    if (dot == std::string::npos) {
        return quoteIdentifier(table);
    }
    return quoteIdentifier(table.substr(0, dot)) + "." + quoteIdentifier(table.substr(dot + 1));
}

class ArrowResult {
public:
    ArrowResult(duckdb_connection con, const std::string& sql) {
        if (duckdb_query_arrow(con, sql.c_str(), &result_) == DuckDBError) {
            const std::string message = duckdb_query_arrow_error(result_);
            duckdb_destroy_arrow(&result_);
            throw RuntimeException("DuckDB: " + message);
        }
        auto* out = &schema_;
        auto* handle = reinterpret_cast<duckdb_arrow_schema*>(&out);
        if (duckdb_query_arrow_schema(result_, handle) == DuckDBError) {
            duckdb_destroy_arrow(&result_); // the destructor does not run for a constructor that throws
            throw RuntimeException("DuckDB: cannot read the schema of the result.");
        }
    }
    ~ArrowResult() {
        if (schema_.release) {
            schema_.release(&schema_);
        }
        duckdb_destroy_arrow(&result_);
    }
    const ArrowSchema& schema() const { return schema_; }

    // All record batches as one chunk.
    Chunk read() {
        std::vector<Chunk> chunks;
        processor::Schema schema;
        for (int64_t i = 0; i < schema_.n_children; ++i) {
            schema.add(schema_.children[i]->name, logicalTypeOfArrow(*schema_.children[i]));
        }
        while (true) {
            ArrowArray array{};
            auto* out = &array;
            auto* handle = reinterpret_cast<duckdb_arrow_array*>(&out);
            if (duckdb_query_arrow_array(result_, handle) == DuckDBError) {
                throw RuntimeException("DuckDB: cannot read the result.");
            }
            if (array.release == nullptr || array.length == 0) {
                if (array.release) {
                    array.release(&array);
                }
                break;
            }
            try {
                chunks.push_back(chunkFromArrowHost(schema_, array));
            } catch (...) {
                array.release(&array);
                throw;
            }
            array.release(&array);
        }
        return processor::concatChunks(chunks, schema);
    }

private:
    duckdb_arrow result_ = nullptr;
    ArrowSchema schema_{};
};

class DuckDbDatabase final : public AttachedDatabase {
public:
    explicit DuckDbDatabase(const AttachRequest& request) : path_(request.path) {
        duckdb_config config;
        duckdb_create_config(&config);
        duckdb_set_config(config, "access_mode", "READ_ONLY");
        // SQL_QUERY sends SQL as is: without this, read_text('/etc/passwd'), glob('/**') and
        // INSTALL httpfs; COPY TO 's3://' would run as this process, past our file settings.
        duckdb_set_config(config, "enable_external_access", "false");
        duckdb_set_config(config, "autoinstall_known_extensions", "false");
        duckdb_set_config(config, "autoload_known_extensions", "false");
        char* error = nullptr;
        const auto state = duckdb_open_ext(path_.c_str(), &db_, config, &error);
        duckdb_destroy_config(&config);
        if (state == DuckDBError) {
            const std::string message = error ? error : "unknown error";
            duckdb_free(error);
            throw RuntimeException("Cannot attach DuckDB database " + path_ + ": " + message);
        }
        if (duckdb_connect(db_, &con_) == DuckDBError) {
            duckdb_close(&db_);
            throw RuntimeException("Cannot connect to DuckDB database " + path_ + ".");
        }
    }
    ~DuckDbDatabase() override {
        duckdb_disconnect(&con_);
        duckdb_close(&db_);
    }

    std::string dbType() const override { return "duckdb"; }

    std::vector<std::string> tableNames() override {
        std::lock_guard lock(mutex_);
        duckdb_result result;
        if (duckdb_query(con_, "SELECT CASE WHEN table_schema = 'main' THEN table_name ELSE table_schema || '.' || "
                               "table_name END FROM information_schema.tables ORDER BY 1",
                         &result) == DuckDBError) {
            const std::string message = duckdb_result_error(&result);
            duckdb_destroy_result(&result);
            throw RuntimeException("DuckDB: " + message);
        }
        std::vector<std::string> names;
        const idx_t n = duckdb_row_count(&result);
        for (idx_t r = 0; r < n; ++r) {
            char* name = duckdb_value_varchar(&result, 0, r);
            names.emplace_back(name ? name : "");
            duckdb_free(name);
        }
        duckdb_destroy_result(&result);
        return names;
    }

    processor::Schema tableSchema(const std::string& table) override {
        std::lock_guard lock(mutex_);
        if (auto it = schemas_.find(table); it != schemas_.end()) {
            return it->second;
        }
        processor::Schema schema;
        try {
            ArrowResult r(con_, scanSelect(table) + " LIMIT 0");
            for (int64_t i = 0; i < r.schema().n_children; ++i) {
                schema.add(r.schema().children[i]->name, logicalTypeOfArrow(*r.schema().children[i]));
            }
        } catch (const RuntimeException& e) {
            throw BinderException("Table " + table + " cannot be read from the attached DuckDB database " + path_ +
                                  ": " + e.what());
        }
        schemas_[table] = schema;
        return schema;
    }

    Chunk scan(const std::string& table) override {
        const processor::Schema schema = tableSchema(table);
        std::lock_guard lock(mutex_);
        ArrowResult r(con_, scanSelect(table));
        Chunk c = r.read();
        c.names = schema.names;
        return c;
    }

    Chunk query(const std::string& text) override {
        std::lock_guard lock(mutex_);
        ArrowResult r(con_, text);
        return r.read();
    }

    void clearCache() override {
        std::lock_guard lock(mutex_);
        schemas_.clear();
    }

private:
    // The scan's SELECT: every column by name, those of types we cannot import as VARCHAR.
    std::string scanSelect(const std::string& table) {
        duckdb_result result;
        if (duckdb_query(con_, ("DESCRIBE SELECT * FROM " + qualifiedName(table)).c_str(), &result) == DuckDBError) {
            const std::string message = duckdb_result_error(&result);
            duckdb_destroy_result(&result);
            throw RuntimeException("DuckDB: " + message);
        }
        std::string items;
        const idx_t n = duckdb_row_count(&result);
        for (idx_t r = 0; r < n; ++r) {
            char* name = duckdb_value_varchar(&result, 0, r);
            char* type = duckdb_value_varchar(&result, 1, r);
            const std::string column = quoteIdentifier(name ? name : "");
            items += (r ? ", " : "") +
                     (scannedAsVarchar(type ? type : "") ? "CAST(" + column + " AS VARCHAR) AS " + column : column);
            duckdb_free(name);
            duckdb_free(type);
        }
        duckdb_destroy_result(&result);
        return "SELECT " + (items.empty() ? std::string("*") : items) + " FROM " + qualifiedName(table);
    }

    std::string path_;
    duckdb_database db_ = nullptr;
    duckdb_connection con_ = nullptr;
    std::mutex mutex_;
    std::map<std::string, processor::Schema> schemas_;
};

} // namespace
} // namespace creekdb::extension

// The plug-in libcreekdb_duckdb.so: libcreekdb registers the name and opens this on LOAD (plugin_extensions.cpp).
CREEKDB_EXTENSION_ENTRY {
    context.addAttachHandler("duckdb", [](const creekdb::extension::AttachRequest& request) {
        return std::make_shared<creekdb::extension::DuckDbDatabase>(request);
    });
}
