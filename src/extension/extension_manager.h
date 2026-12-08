#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "extension/extension.h"

namespace creekdb::parser {
struct Statement;
}
namespace creekdb::binder {
struct BoundStatement;
}

namespace creekdb::extension {

// Process-wide state of the extension framework: what is known, installed and loaded.
class ExtensionManager {
public:
    static ExtensionManager& instance();

    // INSTALL name [FROM repo]. Built-in extensions need no installation. `repository` empty means
    // the default repository ($CREEKDB_EXTENSION_REPOSITORY). Returns the statement's message.
    std::string install(const std::string& name, const std::string& repository, bool force);
    // LOAD name: a built-in extension, or an installed dynamic one. LOAD 'path': a shared library.
    std::string load(const std::string& nameOrPath, bool isPath);
    std::string uninstall(const std::string& name);
    // UPDATE name: installs again from the repository it came from.
    std::string update(const std::string& name);

    struct Official {
        std::string name;
        std::string description;
        bool preinstalled;
    };
    std::vector<Official> officialExtensions() const;
    struct Loaded {
        std::string name;
        std::string source; // OFFICIAL or USER
        std::string path;   // shared library, "" for built-in ones
    };
    std::vector<Loaded> loadedExtensions() const;
    bool isLoaded(const std::string& name) const;
    // Activates a built-in extension if it is not active yet (e.g. ATTACH with its dbtype after an
    // explicit LOAD); throws if `name` is not built in.
    void ensureLoaded(const std::string& name);

    // Where installed dynamic extensions live: $CREEKDB_EXTENSION_DIR, else
    // ~/.creekdb/extension/<version>/<platform>.
    std::string extensionDirectory() const;
    // "linux_amd64", "linux_arm64".
    static std::string platform();

    // Called by registerBuiltinExtension.
    void addBuiltin(BuiltinExtension extension);
    // Called by ExtensionContext::addAttachHandler.
    void addAttachHandler(std::string dbType, AttachHandler handler);
    // The handler for a database type, or nullptr.
    AttachHandler attachHandler(const std::string& dbType) const;

private:
    ExtensionManager() = default;
    std::string loadBuiltin(const BuiltinExtension& extension);
    std::string loadLibrary(const std::string& name, const std::string& path, const std::string& source);

    mutable std::recursive_mutex mutex_;
    std::map<std::string, BuiltinExtension> builtins_;
    std::map<std::string, Loaded> loaded_;
    std::map<std::string, AttachHandler> attachHandlers_;
};

// The binder's hook for INSTALL / LOAD / UNINSTALL / UPDATE, ATTACH / DETACH and USE: returns a
// bound statement (a BoundDdl that does not modify the database) whose apply runs the statement.
// In binder.cpp:  case K::EXTENSION: case K::ATTACH: case K::DETACH: case K::USE:
//                     return extension::bindStatement(statement);
std::shared_ptr<binder::BoundStatement> bindStatement(const parser::Statement& statement);
// Runs one of those statements right away and returns its message.
std::string runStatement(const parser::Statement& statement);

// Downloads (http, https) or copies (file:// or a path) `source` to the file `target`.
void fetch(const std::string& source, const std::string& target);

} // namespace creekdb::extension
