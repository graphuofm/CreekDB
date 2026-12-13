#pragma once

// Loads the plug-ins of plugin_api.h on first use. Where: the directories of CREEKDB_PLUGIN_PATH (':'
// separated; relative entries are ignored) if it is set, else the directory libcreekdb itself was loaded from
// (realpath; the build tree, an installed lib/, a wheel's package directory) and those of addSearchDirectory.
// The working directory is never searched. A plug-in that is missing, or whose RAPIDS library is
// missing, makes the query fail with a RuntimeException that names what to install; nothing is loaded
// until a query needs it, so the base library starts and runs ordinary queries without them.

#include <string>

#include "plugins/plugin_api.h"

namespace creekdb::plugins {

// `what` names the feature in the error message, e.g. "CALL wcc" or "vector indexes". No query needs either:
// vector indexes use cuVS (CAGRA) only when it is available (plugins::available).
const creekdb_cugraph_api& cugraph(const char* what);
const creekdb_cuvs_api& cuvs(const char* what);

// The library libcreekdb_<name>.so from the plug-in path, dlopen()ed and left open: the connector extensions
// (LOAD duckdb, sqlite, postgres, httpfs, llm; extension/plugin_extensions.cpp) use the extension ABI of
// extension.h on it. Throws like cugraph(); `needs` and `install` go into the message.
void* openLibrary(const std::string& name, const std::string& title, const std::string& needs,
    const std::string& install, const std::string& what);

// Also search this directory (after libcreekdb's own; not when CREEKDB_PLUGIN_PATH is set): the Python package
// adds the directory of a companion wheel that holds plug-ins. Throws unless it is an absolute path of a
// directory.
void addSearchDirectory(const std::string& directory);

// Whether a plug-in could be loaded ("cugraph" or "cuvs"); loads it if so. For tests and diagnostics.
bool available(const std::string& name);

// Called before a plug-in (cugraph, cuvs; not the connectors) is opened, with its name and no lock of the
// loader held: the Python package loads the RAPIDS wheels the plug-in needs here (their libraries are
// outside the loader's path), so `import creekdb` loads only the base ones. The hook must not throw and must
// be idempotent (it may run more than once). setPreloadHook(nullptr, nullptr) removes it.
using PreloadHook = void (*)(const char* name, void* context);
void setPreloadHook(PreloadHook hook, void* context);

// A plug-in call's error buffer, and the check after it: OUT_OF_MEMORY becomes gpu::OutOfMemoryError
// (a std::bad_alloc, which the memory governor retries), ERROR a RuntimeException.
struct Error {
    char text[2048] = {0};
    creekdb_plugin_error buffer{text, sizeof(text)};
    creekdb_plugin_error* get() { return &buffer; }
};
void check(int status, const Error& error, const char* what);

} // namespace creekdb::plugins
