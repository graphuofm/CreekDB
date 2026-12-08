// TF-06, TF-07: the readers and writers under LOAD FROM, COPY FROM and COPY TO as table functions:
// READ_CSV_SERIAL, READ_CSV_PARALLEL, READ_PARQUET, READ_NPY, COPY_CSV, COPY_PARQUET. They take the
// same options as the statements, as named arguments:
//   CALL READ_CSV_PARALLEL('a*.csv', header := true) RETURN *
//   CALL COPY_CSV('MATCH (n:T) RETURN n.*', 'out.csv', delim := '|') RETURN *
// SC-03: INFER_SCHEMA and INFER_CREATE, the schema of a CSV, JSON or Parquet file from a sample:
//   CALL INFER_SCHEMA('people.csv') RETURN *
//   CALL INFER_CREATE('people.csv', 'Person', primary_key := 'id') RETURN statement
#include <algorithm>
#include <cctype>
#include <map>

#include "binder/binder.h"
#include "extension/json/json_file.h"
#include "creekdb/exception.h"
#include "parser/parser.h"
#include "planner/planner.h"
#include "processor/chunk_util.h"
#include "processor/operator/file_scan.h"
#include "processor/table_function.h"
#include "storage/file_reader.h"
#include "storage/file_writer.h"
#include "storage/npy_reader.h"

namespace creekdb::binder {

namespace {

using processor::BoundTableFunction;
using processor::TableFunction;
using processor::TableFunctionContext;

using Options = std::vector<std::pair<std::string, Value>>;

// The file names of the first arguments, with `~` and file_search_path applied, and the options.
std::vector<std::string> filesOf(const std::vector<Value>& args, const TableFunctionContext& ctx, Options& options) {
    std::vector<std::string> patterns;
    for (size_t i = 0; i < args.size(); i++) {
        if (i < ctx.argNames.size() && !ctx.argNames[i].empty()) {
            options.emplace_back(ctx.argNames[i], args[i]);
        } else if (args[i].type().id() == TypeID::LIST) {
            for (const auto& v : args[i].children()) {
                patterns.push_back(v.toString());
            }
        } else if (args[i].type().id() == TypeID::STRING) {
            patterns.push_back(args[i].str());
        } else {
            throw BinderException("File arguments must be strings or lists of strings.");
        }
    }
    if (patterns.empty()) {
        throw BinderException("Expected a file name.");
    }
    std::vector<std::string> files;
    for (const auto& pattern : patterns) {
        auto resolved = resolveFilePath(pattern, ctx.setting ? ctx.setting("home_directory") : "",
            ctx.setting ? ctx.setting("file_search_path") : "");
        for (auto& f : storage::expandFilePattern(resolved)) {
            files.push_back(std::move(f));
        }
    }
    return files;
}

BoundTableFunction readFiles(const std::string& name, std::vector<std::string> files, const Options& options,
    storage::FileFormat format) {
    auto read = processor::readOptions(options);
    read.format = format;
    auto sniffed = storage::sniffFile(files.at(0), read);
    BoundTableFunction f;
    f.name = name;
    for (size_t i = 0; i < sniffed.names.size(); i++) {
        f.schema.add(sniffed.names[i], sniffed.types[i]);
    }
    f.produce = [files, read, sniffed, schema = f.schema](processor::ExecContext& ctx) {
        std::vector<Chunk> parts;
        for (const auto& file : files) {
            storage::FileScanner scanner(file, read, &sniffed);
            while (auto block = scanner.next()) {
                if (ctx.warnings && !block->warnings.empty()) {
                    ctx.warnings(block->warnings);
                }
                parts.push_back(std::move(block->chunk));
            }
        }
        return processor::concatChunks(parts, schema);
    };
    return f;
}

// ---- SC-03

// JSON lines sampled for their types: the first 4 MB, as much as CSV sniffing reads.
constexpr uint64_t JSON_SAMPLE_BYTES = uint64_t{4} << 20;

// The type a table column should get for a column read as `t` from a sample: integers widen to INT64
// (UINT64 stays) and FLOAT to DOUBLE, so that rows past the sample still fit; DECIMAL keeps its scale
// with room for 18 digits. Nested types widen inside.
LogicalType tableType(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32: return TypeID::INT64;
    case TypeID::FLOAT: return TypeID::DOUBLE;
    case TypeID::DECIMAL:
        return t.precision() < 18 ? LogicalType::decimal(18, t.scale()) : t;
    case TypeID::LIST: return LogicalType::list(tableType(t.childType()));
    case TypeID::MAP: {
        const auto& f = t.childType().fields();
        return LogicalType::map(tableType(*f[0].type), tableType(*f[1].type));
    }
    case TypeID::STRUCT: {
        std::vector<StructField> fields;
        for (const auto& f : t.fields()) {
            fields.emplace_back(f.name, tableType(*f.type));
        }
        return LogicalType::structOf(std::move(fields));
    }
    default: return t;
    }
}

// The names and types the reader gives the first file, from a sample: CSV sniffs the first rows
// (SAMPLE_SIZE, 1024 by default; the sample's text is typed on the host and checked by parsing it on the
// GPU), JSON lines the first 4 MB on the GPU, Parquet has them in its footer.
storage::FileSchema inferFileSchema(const std::string& name, const std::vector<std::string>& files, const Options& options) {
    auto read = processor::readOptions(options);
    const auto format = storage::formatOf(files.at(0), read.format);
    if (format == storage::FileFormat::NPY) {
        throw BinderException(name + " reads CSV, JSON and Parquet files; the columns of an NPY file are in READ_NPY.");
    }
    if (format == storage::FileFormat::JSON) {
        auto s = json::sniffJsonFile(files.at(0), JSON_SAMPLE_BYTES);
        return storage::FileSchema{s.names, s.types};
    }
    read.format = format;
    auto schema = storage::sniffFile(files.at(0), read);
    if (schema.names.empty()) {
        throw BinderException(name + ": " + files.at(0) + " has no columns to infer.");
    }
    return schema;
}

// A name as Cypher reads it: backquoted unless it is a plain identifier that is not reserved.
std::string identifier(const std::string& name) {
    bool plain = !name.empty() && (std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_') &&
                 std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; }) &&
                 !parser::isReservedWord(name);
    if (plain) {
        return name;
    }
    std::string quoted = "`";
    for (char c : name) {
        quoted += c;
        if (c == '`') {
            quoted += '`';
        }
    }
    return quoted + "`";
}

// Options for the reader, without the ones INFER_CREATE takes.
Options readerOptions(const Options& options, std::map<std::string, std::string>& own) {
    Options rest;
    for (const auto& [name, value] : options) {
        std::string n = name;
        std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return std::tolower(c); });
        if (n == "primary_key" || n == "from" || n == "to") {
            own[n] = value.toString();
        } else {
            rest.emplace_back(name, value);
        }
    }
    return rest;
}

BoundTableFunction bindInferSchema(const std::vector<Value>& args, const TableFunctionContext& ctx) {
    Options options;
    auto files = filesOf(args, ctx, options);
    std::map<std::string, std::string> own;
    auto schema = inferFileSchema("INFER_SCHEMA", files, readerOptions(options, own));
    processor::Schema s;
    s.add("column_name", TypeID::STRING);
    s.add("column_type", TypeID::STRING);
    s.add("file_type", TypeID::STRING);
    std::vector<std::vector<Value>> rows;
    for (size_t i = 0; i < schema.names.size(); i++) {
        rows.push_back({Value(schema.names[i]), Value(tableType(schema.types[i]).toString()),
            Value(schema.types[i].toString())});
    }
    return processor::constantTableFunction("INFER_SCHEMA", std::move(s), std::move(rows));
}

BoundTableFunction bindInferCreate(const std::vector<Value>& args, const TableFunctionContext& ctx) {
    // INFER_CREATE(file..., table): the last positional argument names the table.
    size_t last = args.size();
    for (size_t i = args.size(); i-- > 0;) {
        if (i >= ctx.argNames.size() || ctx.argNames[i].empty()) {
            last = i;
            break;
        }
    }
    if (last == args.size() || last == 0 || args[last].type().id() != TypeID::STRING) {
        throw BinderException("INFER_CREATE expects a file name and a table name.");
    }
    const auto table = args[last].str();
    std::vector<Value> fileArgs(args.begin(), args.begin() + static_cast<std::ptrdiff_t>(last));
    fileArgs.insert(fileArgs.end(), args.begin() + static_cast<std::ptrdiff_t>(last) + 1, args.end());
    auto names = ctx.argNames;
    if (last < names.size()) {
        names.erase(names.begin() + static_cast<std::ptrdiff_t>(last));
    }
    auto fileCtx = ctx;
    fileCtx.argNames = names;
    Options options;
    auto files = filesOf(fileArgs, fileCtx, options);
    std::map<std::string, std::string> own;
    auto schema = inferFileSchema("INFER_CREATE", files, readerOptions(options, own));
    std::string statement;
    if (own.count("from") || own.count("to")) {
        if (!own.count("from") || !own.count("to")) {
            throw BinderException("INFER_CREATE of a rel table needs both from := and to :=.");
        }
        if (schema.names.size() < 2) {
            throw BinderException("INFER_CREATE of a rel table needs a file whose first two columns are the FROM and TO keys.");
        }
        statement = "CREATE REL TABLE " + identifier(table) + "(FROM " + identifier(own["from"]) + " TO " + identifier(own["to"]);
        for (size_t i = 2; i < schema.names.size(); i++) {
            statement += ", " + identifier(schema.names[i]) + " " + tableType(schema.types[i]).toString();
        }
        statement += ")";
    } else {
        const auto key = own.count("primary_key") ? own["primary_key"] : schema.names[0];
        if (std::find(schema.names.begin(), schema.names.end(), key) == schema.names.end()) {
            throw BinderException("INFER_CREATE: the file has no column " + key + " for the primary key.");
        }
        statement = "CREATE NODE TABLE " + identifier(table) + "(";
        for (size_t i = 0; i < schema.names.size(); i++) {
            statement += identifier(schema.names[i]) + " " + tableType(schema.types[i]).toString() + ", ";
        }
        statement += "PRIMARY KEY(" + identifier(key) + "))";
    }
    processor::Schema s;
    s.add("statement", TypeID::STRING);
    return processor::constantTableFunction("INFER_CREATE", std::move(s), {{Value(statement)}});
}

BoundTableFunction bindCopyFunction(const std::string& name, const std::vector<Value>& args,
    const TableFunctionContext& ctx, storage::FileFormat format) {
    if (args.size() < 2 || args[0].type().id() != TypeID::STRING || args[1].type().id() != TypeID::STRING) {
        throw BinderException(name + " expects a query and a file name.");
    }
    auto statements = std::make_shared<std::vector<std::unique_ptr<parser::Statement>>>(parser::parse(args[0].str()));
    if (statements->size() != 1 || statements->at(0)->kind != parser::StatementKind::QUERY) {
        throw BinderException(name + " expects one query.");
    }
    BindOptions options;
    options.tableFunctions = ctx;
    Binder binder(*ctx.catalog, options);
    auto query = std::static_pointer_cast<BoundQuery>(binder.bind(*statements->at(0)));
    if (!query->readOnly) {
        throw BinderException(name + " expects a read-only query.");
    }
    Options written;
    for (size_t i = 2; i < args.size(); i++) {
        if (i >= ctx.argNames.size() || ctx.argNames[i].empty()) {
            throw BinderException(name + ": options are named arguments.");
        }
        written.emplace_back(ctx.argNames[i], args[i]);
    }
    storage::WriteOptions w = processor::fileWriteOptions(written);
    w.format = format;
    auto path = resolveFilePath(args[1].str(), ctx.setting ? ctx.setting("home_directory") : "",
        ctx.setting ? ctx.setting("file_search_path") : "");
    BoundTableFunction f;
    f.name = name;
    f.schema.add("rows", TypeID::INT64);
    f.estimatedRows = 1;
    f.produce = [statements, query, w, path, schema = f.schema](processor::ExecContext& ec) {
        auto rows = planner::runQuery(*query, ec);
        const auto n = static_cast<int64_t>(rows.numRows());
        storage::FileWriter writer(path, query->outputNames, query->outputTypes, w);
        writer.write(rows);
        writer.close();
        return processor::chunkFromRows(schema, {{Value(n)}});
    };
    return f;
}

const bool registered = [] {
    auto reader = [](const char* name, storage::FileFormat format) {
        processor::registerTableFunction(TableFunction{name, 1, 16,
            [name, format](const std::vector<Value>& args, const TableFunctionContext& ctx) {
                Options options;
                auto files = filesOf(args, ctx, options);
                return readFiles(name, std::move(files), options, format);
            }});
    };
    reader("READ_CSV_SERIAL", storage::FileFormat::CSV);
    reader("READ_CSV_PARALLEL", storage::FileFormat::CSV);
    reader("READ_PARQUET", storage::FileFormat::PARQUET);
    processor::registerTableFunction(TableFunction{"READ_NPY", 1, 16,
        [](const std::vector<Value>& args, const TableFunctionContext& ctx) {
            Options options;
            auto files = filesOf(args, ctx, options);
            BoundTableFunction f;
            f.name = "READ_NPY";
            for (size_t i = 0; i < files.size(); i++) {
                f.schema.add("column" + std::to_string(i), storage::readNpyHeader(files[i]).columnType());
            }
            f.produce = [files](processor::ExecContext&) { return storage::readNpyColumns(files); };
            return f;
        }});
    auto writer = [](const char* name, storage::FileFormat format) {
        processor::registerTableFunction(TableFunction{name, 2, 16,
            [name, format](const std::vector<Value>& args, const TableFunctionContext& ctx) {
                return bindCopyFunction(name, args, ctx, format);
            }});
    };
    writer("COPY_CSV", storage::FileFormat::CSV);
    writer("COPY_PARQUET", storage::FileFormat::PARQUET);
    processor::registerTableFunction(TableFunction{"INFER_SCHEMA", 1, 16, bindInferSchema});
    processor::registerTableFunction(TableFunction{"INFER_CREATE", 2, 16, bindInferCreate});
    return true;
}();

} // namespace

} // namespace creekdb::binder
