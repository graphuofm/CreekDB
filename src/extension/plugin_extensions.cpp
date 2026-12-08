// The connector extensions (duckdb, sqlite, postgres, httpfs, llm) are built-in names whose code is a
// plug-in: libcreekdb_<name>.so next to libcreekdb (src/plugins/loader.h), with the entry points of a dynamic
// extension (CREEKDB_EXTENSION_ENTRY). LOAD x, or an ATTACH / URL that needs x, opens it. So libcreekdb itself
// links none of DuckDB, libpq, SQLite (with ICU) or libcurl, and an install without them still runs
// everything else; using one without its plug-in fails with a message naming what to install.
#include <dlfcn.h>

#include <string>

#include "extension/extension.h"
#include "creekdb/exception.h"
#include "creekdb/version.h"
#include "plugins/loader.h"

namespace creekdb::extension {
namespace {

void loadPlugin(ExtensionContext& context, const char* title, const char* needs, const char* condaPackage) {
    const std::string name = context.name();
    const std::string install =
        "pip install 'creekdb[connectors]' (conda: conda install " + std::string(condaPackage) + ")";
    void* handle = plugins::openLibrary(name, title, needs, install, "LOAD " + name);
    using VersionFn = const char* (*)();
    using InitFn = void (*)(ExtensionContext*);
    auto version = reinterpret_cast<VersionFn>(dlsym(handle, "creekdb_extension_version"));
    auto init = reinterpret_cast<InitFn>(dlsym(handle, "creekdb_extension_init"));
    if (version == nullptr || init == nullptr) {
        throw RuntimeException("LOAD " + name + ": libcreekdb_" + name + ".so is not a CreekDB extension.");
    }
    if (std::string(version()) != CREEKDB_VERSION) {
        throw RuntimeException("LOAD " + name + ": libcreekdb_" + name + ".so was built for CreekDB " + version() +
                               ", this is " + CREEKDB_VERSION + ". Install the plug-in of the same release.");
    }
    init(&context); // the library stays open: what it registered points into it
}

} // namespace
} // namespace creekdb::extension

CREEKDB_BUILTIN_EXTENSION(duckdb, "ATTACH DuckDB databases (read-only)", false) {
    creekdb::extension::loadPlugin(context, "DuckDB", "libduckdb", "libduckdb");
}
CREEKDB_BUILTIN_EXTENSION(sqlite, "ATTACH SQLite databases (read-only)", false) {
    creekdb::extension::loadPlugin(context, "SQLite", "libsqlite3", "libsqlite");
}
CREEKDB_BUILTIN_EXTENSION(postgres, "ATTACH PostgreSQL databases (read-only)", false) {
    creekdb::extension::loadPlugin(context, "PostgreSQL", "libpq", "libpq");
}
CREEKDB_BUILTIN_EXTENSION(httpfs, "Read and write files over HTTP(S), S3 and GCS", false) {
    creekdb::extension::loadPlugin(context, "httpfs", "libcurl", "libcurl");
}
CREEKDB_BUILTIN_EXTENSION(llm, "CREATE_EMBEDDING: text embeddings from LLM providers", false) {
    creekdb::extension::loadPlugin(context, "llm", "libcurl", "libcurl");
}
