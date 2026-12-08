#pragma once

// The extension framework (guide/09 XT-01..XT-05). An extension adds scalar / aggregate functions
// (whose exec runs CUDA kernels on cuDF columns, see expression/function_registry.h), table
// functions and handlers for ATTACH ... (dbtype x).
//
// Two kinds:
//   - built-in extensions, compiled into libcreekdb (json, llm, httpfs, sqlite, ...). The preinstalled
//     ones (algo, fts, json, vector) are always active; the others become active with LOAD x.
//     INSTALL of a built-in extension does nothing (it is linked in, or a plug-in shipped with creekdb).
//   - dynamic extensions: a shared library lib<name>.creekdb_extension built against this version of
//     libcreekdb, exporting the two functions of CREEKDB_EXTENSION_ENTRY. INSTALL copies it from a
//     repository (a directory, a file:// URL or an http(s):// server laid out as
//     <repo>/v<version>/<platform>/<name>/lib<name>.creekdb_extension) into the extension directory;
//     LOAD opens it and runs its init function.
//
// Extensions are loaded into the process: functions they register are visible to every database.

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "creekdb/version.h"

namespace creekdb {
class FunctionRegistry;
}
namespace creekdb::processor {
struct TableFunction;
}

namespace creekdb::extension {

class AttachedDatabase;

// What ATTACH 'path' AS alias (dbtype x, ...) asks a database-type handler for.
struct AttachRequest {
    std::string path;
    std::string alias;
    std::string dbType;                                     // lower case
    std::vector<std::pair<std::string, std::string>> options; // name (lower case), value as text
};

// A handler for one database type, registered by an extension (sqlite, duckdb, postgres, ...).
using AttachHandler = std::function<std::shared_ptr<AttachedDatabase>(const AttachRequest&)>;

// Handed to an extension's init function.
class ExtensionContext {
public:
    explicit ExtensionContext(std::string name) : name_(std::move(name)) {}

    const std::string& name() const { return name_; }
    // Scalar and aggregate functions; an exec function receives cuDF columns on the GPU.
    FunctionRegistry& functions();
    void addTableFunction(processor::TableFunction function);
    void addAttachHandler(std::string dbType, AttachHandler handler);

private:
    std::string name_;
};

// Built-in extensions register themselves from a static initializer (CREEKDB_BUILTIN_EXTENSION).
struct BuiltinExtension {
    std::string name; // lower case
    std::string description;
    bool preinstalled = false; // active without LOAD (algo, fts, json, vector)
    std::function<void(ExtensionContext&)> load;
};
void registerBuiltinExtension(BuiltinExtension extension);

} // namespace creekdb::extension

// Registers a built-in extension when libcreekdb loads:
//   CREEKDB_BUILTIN_EXTENSION(httpfs, "Read and write files over HTTP(S) and S3", false) { ... }
// The body receives `creekdb::extension::ExtensionContext& context`.
#define CREEKDB_BUILTIN_EXTENSION(NAME, DESCRIPTION, PREINSTALLED)                                    \
    static void creekdbLoadExtension_##NAME(::creekdb::extension::ExtensionContext& context);           \
    [[maybe_unused]] static const bool creekdbExtensionRegistered_##NAME = [] {                       \
        ::creekdb::extension::registerBuiltinExtension(                                               \
            {#NAME, DESCRIPTION, PREINSTALLED, &creekdbLoadExtension_##NAME});                        \
        return true;                                                                               \
    }();                                                                                           \
    static void creekdbLoadExtension_##NAME([[maybe_unused]] ::creekdb::extension::ExtensionContext& context)

// The entry points of a dynamic extension (one per shared library):
//   CREEKDB_EXTENSION_ENTRY { context.functions().addScalar(...); }
#define CREEKDB_EXTENSION_ENTRY                                                                       \
    extern "C" __attribute__((visibility("default"))) const char* creekdb_extension_version() {      \
        return CREEKDB_VERSION;                                                                       \
    }                                                                                              \
    static void creekdbExtensionInit(::creekdb::extension::ExtensionContext& context);                  \
    extern "C" __attribute__((visibility("default"))) void creekdb_extension_init(                   \
        ::creekdb::extension::ExtensionContext* context) {                                            \
        creekdbExtensionInit(*context);                                                               \
    }                                                                                              \
    static void creekdbExtensionInit([[maybe_unused]] ::creekdb::extension::ExtensionContext& context)
