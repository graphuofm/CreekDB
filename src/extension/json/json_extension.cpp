// The json extension (guide/09 XT-40..XT-42): preinstalled, so its functions are always available.
#include <memory>
#include <mutex>

#include "expression/function_registry.h"
#include "extension/extension.h"
#include "extension/json/json_file.h"
#include "extension/json/json_functions.h"
#include "extension/remote_files.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "processor/table_function.h"

namespace {

using namespace creekdb;

// JSON_SCAN(path) / READ_JSON(path): the rows of a JSON file (an array of objects or JSON lines),
// parsed on the GPU. Binding parses the file once for its schema; the first execution uses that
// parse, later executions read the file again.
processor::TableFunction jsonScan(const char* name) {
    processor::TableFunction f;
    f.name = name;
    f.minArgs = 1;
    f.maxArgs = 1;
    f.bind = [name = std::string(name)](const std::vector<Value>& args, const processor::TableFunctionContext&) {
        if (args[0].isNull() || args[0].type().id() != TypeID::STRING) {
            throw BinderException(name + " expects the path of a JSON file.");
        }
        // http(s):// and s3:// files through httpfs (downloaded to its cache).
        const std::string path = extension::localPath(args[0].str());
        auto first = std::make_shared<Chunk>(json::readJsonFile(path));
        if (first->names.empty()) {
            throw BinderException("JSON file " + path + " has no columns.");
        }
        processor::BoundTableFunction bound;
        bound.name = name;
        for (size_t i = 0; i < first->names.size(); ++i) {
            bound.schema.add(first->names[i], first->types[i]);
        }
        bound.estimatedRows = first->numRows();
        auto mutex = std::make_shared<std::mutex>();
        bound.produce = [path, first, mutex, schema = bound.schema](processor::ExecContext&) {
            {
                std::lock_guard lock(*mutex);
                if (first->table) {
                    Chunk out = std::move(*first);
                    first->table.reset();
                    return out;
                }
            }
            json::JsonSchema s{schema.names, schema.types};
            return json::readJsonFile(path, &s);
        };
        return bound;
    };
    return f;
}

} // namespace

CREEKDB_BUILTIN_EXTENSION(json, "JSON values: functions, and reading / writing JSON files", true) {
    creekdb::json::registerJsonFunctions(context.functions());
    context.addTableFunction(jsonScan("JSON_SCAN"));
    context.addTableFunction(jsonScan("READ_JSON"));
}
