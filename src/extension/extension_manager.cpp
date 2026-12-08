#include "extension/extension_manager.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>

#include <dlfcn.h>

#include "binder/bound_statement.h"
#include "common/redact.h"
#include "expression/function_registry.h"
#include "extension/attach.h"
#include "extension/remote_files.h"
#include "creekdb/exception.h"
#include "parser/ast/statement.h"
#include "processor/table_function.h"

namespace creekdb::extension {

namespace fs = std::filesystem;

namespace {

std::string lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool isUrl(const std::string& s) {
    const std::string l = lower(s);
    return l.rfind("http://", 0) == 0 || l.rfind("https://", 0) == 0;
}

std::string withoutTrailingSlash(std::string s) {
    while (s.size() > 1 && s.back() == '/') {
        s.pop_back();
    }
    return s;
}

// F-5 (review of 2026-11-17): an extension name becomes a directory under the extension directory that INSTALL
// creates and UNINSTALL removes with everything in it. A name with '/' or ".." (or an absolute one, which
// replaces the directory altogether) would do that anywhere, so only plain names are names.
void requirePlainName(const std::string& name) {
    const bool plain = !name.empty() && name.size() <= 64 &&
                       std::all_of(name.begin(), name.end(), [](unsigned char c) {
                           return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
                       });
    if (!plain) {
        throw BinderException("Invalid extension name " + name.substr(0, 80) +
                              ": a name has letters, digits and underscores only (to load a file, write LOAD "
                              "EXTENSION '<path>').");
    }
}

std::string libraryFileName(const std::string& name) {
    return "lib" + name + ".creekdb_extension";
}

// Extensions that are not built into this library but listed by SHOW_OFFICIAL_EXTENSIONS (none at
// the moment: every official extension is compiled in).
const std::vector<ExtensionManager::Official>& externalOfficial() {
    static const std::vector<ExtensionManager::Official> list;
    return list;
}

// INSTALL downloads a binary and dlopen()s it: over the network only https:// is accepted. Plain
// http:// is for the loopback interface (local test servers), everything else is a local path.
void requireTrustedRepository(const std::string& repo) {
    const std::string l = lower(repo);
    if (l.rfind("http://", 0) != 0) {
        return;
    }
    std::string host = l.substr(7, l.find_first_of("/?#", 7) - 7);
    host = host.substr(host.rfind('@') == std::string::npos ? 0 : host.rfind('@') + 1);
    if (host.rfind("[::1]", 0) == 0) {
        return;
    }
    host = host.substr(0, host.find(':'));
    if (host == "127.0.0.1" || host == "localhost") {
        return;
    }
    throw RuntimeException("Cannot install from " + displayUrl(repo) + ": extension binaries are downloaded and "
                           "loaded, so the repository must be an https:// URL or a local directory (http:// only "
                           "for 127.0.0.1 / localhost).");
}

std::string readFile(const fs::path& path) {
    std::ifstream in(path);
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
        s.pop_back();
    }
    return s;
}

} // namespace

FunctionRegistry& ExtensionContext::functions() {
    return FunctionRegistry::instance();
}

void ExtensionContext::addTableFunction(processor::TableFunction function) {
    processor::registerTableFunction(std::move(function));
}

void ExtensionContext::addAttachHandler(std::string dbType, AttachHandler handler) {
    ExtensionManager::instance().addAttachHandler(lower(std::move(dbType)), std::move(handler));
}

void registerBuiltinExtension(BuiltinExtension extension) {
    ExtensionManager::instance().addBuiltin(std::move(extension));
}

ExtensionManager& ExtensionManager::instance() {
    static ExtensionManager* manager = new ExtensionManager(); // never destroyed: loaded code stays
    return *manager;
}

void ExtensionManager::addBuiltin(BuiltinExtension extension) {
    std::lock_guard lock(mutex_);
    extension.name = lower(extension.name);
    const std::string name = extension.name;
    const bool preinstalled = extension.preinstalled;
    builtins_[name] = std::move(extension);
    if (preinstalled) {
        loadBuiltin(builtins_[name]);
    }
}

void ExtensionManager::addAttachHandler(std::string dbType, AttachHandler handler) {
    std::lock_guard lock(mutex_);
    attachHandlers_[std::move(dbType)] = std::move(handler);
}

AttachHandler ExtensionManager::attachHandler(const std::string& dbType) const {
    std::lock_guard lock(mutex_);
    const auto it = attachHandlers_.find(lower(dbType));
    return it == attachHandlers_.end() ? AttachHandler() : it->second;
}

std::string ExtensionManager::platform() {
#if defined(__x86_64__)
    return "linux_amd64";
#elif defined(__aarch64__)
    return "linux_arm64";
#else
    return "linux_unknown";
#endif
}

std::string ExtensionManager::extensionDirectory() const {
    if (const char* dir = std::getenv("CREEKDB_EXTENSION_DIR"); dir != nullptr && *dir != '\0') {
        return dir;
    }
    const char* home = std::getenv("HOME");
    return std::string(home ? home : ".") + "/.creekdb/extension/" + CREEKDB_VERSION + "/" + platform();
}

std::vector<ExtensionManager::Official> ExtensionManager::officialExtensions() const {
    std::lock_guard lock(mutex_);
    std::vector<Official> out;
    for (const auto& [name, b] : builtins_) {
        out.push_back({name, b.description, b.preinstalled});
    }
    for (const auto& o : externalOfficial()) {
        out.push_back(o);
    }
    std::sort(out.begin(), out.end(), [](const Official& a, const Official& b) { return a.name < b.name; });
    return out;
}

std::vector<ExtensionManager::Loaded> ExtensionManager::loadedExtensions() const {
    std::lock_guard lock(mutex_);
    std::vector<Loaded> out;
    for (const auto& [_, l] : loaded_) {
        out.push_back(l);
    }
    return out;
}

bool ExtensionManager::isLoaded(const std::string& name) const {
    std::lock_guard lock(mutex_);
    return loaded_.count(lower(name)) != 0;
}

void ExtensionManager::ensureLoaded(const std::string& name) {
    std::lock_guard lock(mutex_);
    const auto it = builtins_.find(lower(name));
    if (it == builtins_.end()) {
        throw BinderException("Extension " + name + " is not built in.");
    }
    if (!loaded_.count(it->first)) {
        loadBuiltin(it->second);
    }
}

std::string ExtensionManager::loadBuiltin(const BuiltinExtension& extension) {
    if (loaded_.count(extension.name)) {
        return "Extension: " + extension.name + " is already loaded. You can use it now.";
    }
    ExtensionContext context(extension.name);
    if (extension.load) {
        extension.load(context);
    }
    loaded_[extension.name] = Loaded{extension.name, "OFFICIAL", ""};
    return "Extension: " + extension.name + " has been loaded.";
}

std::string ExtensionManager::loadLibrary(const std::string& name, const std::string& path,
    const std::string& source) {
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* why = dlerror();
        throw RuntimeException("Cannot load extension " + name + " from " + path + ": " +
                               (why ? why : "unknown error"));
    }
    using VersionFn = const char* (*)();
    using InitFn = void (*)(ExtensionContext*);
    auto version = reinterpret_cast<VersionFn>(dlsym(handle, "creekdb_extension_version"));
    auto init = reinterpret_cast<InitFn>(dlsym(handle, "creekdb_extension_init"));
    if (version == nullptr || init == nullptr) {
        dlclose(handle);
        throw RuntimeException(path + " is not a creekdb extension (creekdb_extension_version / "
                                      "creekdb_extension_init missing).");
    }
    if (std::string(version()) != CREEKDB_VERSION) {
        const std::string built = version();
        dlclose(handle);
        throw RuntimeException("Extension " + name + " was built for creekdb " + built + ", this is " +
                               CREEKDB_VERSION + ".");
    }
    ExtensionContext context(name);
    init(&context); // the library stays open: the functions it registered point into it
    loaded_[name] = Loaded{name, source, path};
    return "Extension: " + name + " has been loaded.";
}

std::string ExtensionManager::install(const std::string& rawName, const std::string& repository, bool force) {
    std::lock_guard lock(mutex_);
    const std::string name = lower(rawName);
    requirePlainName(name);
    if (builtins_.count(name)) {
        return "Extension " + name + " is built into creekdb or ships with it as a plug-in. No need to INSTALL.";
    }
    std::string repo = repository;
    if (repo.empty()) {
        if (const char* env = std::getenv("CREEKDB_EXTENSION_REPOSITORY"); env != nullptr && *env != '\0') {
            repo = env;
        } else {
            throw RuntimeException("Extension " + name + " is not built in and no repository is configured: use "
                                   "INSTALL " + name + " FROM '<url or directory>' or set "
                                   "CREEKDB_EXTENSION_REPOSITORY.");
        }
    }
    repo = withoutTrailingSlash(repo);
    requireTrustedRepository(repo);
    const fs::path dir = fs::path(extensionDirectory()) / name;
    const fs::path target = dir / libraryFileName(name);
    if (fs::exists(target) && !force) {
        return "Extension " + name + " is already installed. Use FORCE INSTALL to install it again.";
    }
    const std::string source =
        repo + "/v" + CREEKDB_VERSION + "/" + platform() + "/" + name + "/" + libraryFileName(name);
    fs::create_directories(dir);
    const fs::path partial = dir / (libraryFileName(name) + ".download");
    if (isUrl(source) && !loaded_.count("httpfs")) {
        loadBuiltin(builtins_.at("httpfs")); // downloads go through it
    }
    try {
        fetch(source, partial.string());
    } catch (...) {
        std::error_code ignored;
        fs::remove(partial, ignored);
        throw;
    }
    fs::rename(partial, target);
    std::ofstream(dir / "repository") << repo << "\n";
    return "Extension: " + name + " has been installed from repo: " + repo + ".";
}

std::string ExtensionManager::load(const std::string& nameOrPath, bool isPath) {
    std::lock_guard lock(mutex_);
    if (isPath) {
        const fs::path path(nameOrPath);
        std::string name = path.filename().string();
        if (name.rfind("lib", 0) == 0) {
            name = name.substr(3);
        }
        name = lower(name.substr(0, name.find('.')));
        if (!fs::exists(path)) {
            throw RuntimeException("Extension file " + nameOrPath + " does not exist.");
        }
        if (loaded_.count(name)) {
            return "Extension: " + name + " is already loaded. You can use it now.";
        }
        return loadLibrary(name, fs::absolute(path).string(), "USER");
    }
    const std::string name = lower(nameOrPath);
    requirePlainName(name);
    if (const auto it = builtins_.find(name); it != builtins_.end()) {
        return loadBuiltin(it->second);
    }
    if (loaded_.count(name)) {
        return "Extension: " + name + " is already loaded. You can use it now.";
    }
    const fs::path path = fs::path(extensionDirectory()) / name / libraryFileName(name);
    if (!fs::exists(path)) {
        throw BinderException("Extension " + name + " is not installed: run INSTALL " + name + " first.");
    }
    return loadLibrary(name, path.string(), "USER");
}

std::string ExtensionManager::uninstall(const std::string& rawName) {
    std::lock_guard lock(mutex_);
    const std::string name = lower(rawName);
    requirePlainName(name);
    if (builtins_.count(name)) {
        throw RuntimeException("Extension " + name + " is built into creekdb or ships with it as a plug-in and "
                               "cannot be uninstalled.");
    }
    const fs::path dir = fs::path(extensionDirectory()) / name;
    if (!fs::exists(dir / libraryFileName(name))) {
        throw RuntimeException("Extension " + name + " is not installed.");
    }
    fs::remove_all(dir);
    return "Extension: " + name + " has been uninstalled";
}

std::string ExtensionManager::update(const std::string& rawName) {
    std::lock_guard lock(mutex_);
    const std::string name = lower(rawName);
    requirePlainName(name);
    if (builtins_.count(name)) {
        return "Extension " + name + " is built into creekdb or ships with it as a plug-in: it is updated with creekdb.";
    }
    const fs::path dir = fs::path(extensionDirectory()) / name;
    if (!fs::exists(dir / libraryFileName(name))) {
        throw RuntimeException("Extension " + name + " is not installed.");
    }
    const std::string repo = fs::exists(dir / "repository") ? readFile(dir / "repository") : std::string();
    install(name, repo, true);
    return "Extension: " + name + " has been updated from repo: " + (repo.empty() ? "(default)" : repo) + ".";
}

void fetch(const std::string& source, const std::string& target) {
    if (!isUrl(source)) {
        std::string path = source;
        if (lower(path).rfind("file://", 0) == 0) {
            path = path.substr(7);
        }
        if (!fs::exists(path)) {
            throw RuntimeException("Cannot install: " + path + " does not exist.");
        }
        fs::copy_file(path, target, fs::copy_options::overwrite_existing);
        return;
    }
    // Over the network through httpfs (a plug-in: libcreekdb does not link libcurl); install() loaded it.
    fetchUrl(source, target);
}

namespace {

// What an extension statement does, without the parse tree (which the bound statement outlives).
std::function<std::string()> statementAction(const parser::Statement& statement) {
    using K = parser::StatementKind;
    switch (statement.kind) {
    case K::EXTENSION: {
        const auto& s = statement.as<parser::ExtensionStatement>();
        const auto action = s.action;
        const std::string name = s.name;
        const bool isPath = s.isPath;
        const bool force = s.force;
        const std::string from = s.fromUrl;
        return [=] {
            auto& m = ExtensionManager::instance();
            switch (action) {
            case parser::ExtensionAction::INSTALL: return m.install(name, from, force);
            case parser::ExtensionAction::LOAD: return m.load(name, isPath);
            case parser::ExtensionAction::UNINSTALL: return m.uninstall(name);
            case parser::ExtensionAction::UPDATE: return m.update(name);
            }
            return std::string();
        };
    }
    case K::ATTACH:
    case K::DETACH:
    case K::USE: return attachStatementAction(statement);
    default: throw InternalException("not an extension statement");
    }
}

} // namespace

std::shared_ptr<binder::BoundStatement> bindStatement(const parser::Statement& statement) {
    auto bound = std::make_shared<binder::BoundDdl>();
    bound->readOnly = true; // nothing in the database changes
    bound->description = redactSecrets(statement.text); // shown by EXPLAIN
    bound->apply = [action = statementAction(statement)](storage::Transaction&) { return action(); };
    return bound;
}

std::string runStatement(const parser::Statement& statement) {
    return statementAction(statement)();
}

// SHOW_OFFICIAL_EXTENSIONS() and SHOW_LOADED_EXTENSIONS() (XT-04).
static const bool showFunctionsRegistered = [] {
    processor::registerTableFunction(processor::TableFunction{
        "SHOW_OFFICIAL_EXTENSIONS", 0, 0, [](const std::vector<Value>&, const processor::TableFunctionContext&) {
            processor::Schema s;
            s.add("name", TypeID::STRING);
            s.add("description", TypeID::STRING);
            s.add("preinstalled", TypeID::BOOL);
            std::vector<std::vector<Value>> rows;
            for (const auto& e : ExtensionManager::instance().officialExtensions()) {
                rows.push_back({Value(e.name), Value(e.description), Value(e.preinstalled)});
            }
            auto f = processor::constantTableFunction("SHOW_OFFICIAL_EXTENSIONS", std::move(s), std::move(rows));
            f.partialYield = true; // YIELD name, description leaves preinstalled out
            return f;
        }});
    processor::registerTableFunction(processor::TableFunction{
        "SHOW_LOADED_EXTENSIONS", 0, 0, [](const std::vector<Value>&, const processor::TableFunctionContext&) {
            processor::Schema s;
            s.add("extension name", TypeID::STRING);
            s.add("extension source", TypeID::STRING);
            s.add("extension path", TypeID::STRING);
            std::vector<std::vector<Value>> rows;
            for (const auto& e : ExtensionManager::instance().loadedExtensions()) {
                rows.push_back({Value(e.name), Value(e.source), Value(e.path)});
            }
            return processor::constantTableFunction("SHOW_LOADED_EXTENSIONS", std::move(s), std::move(rows));
        }});
    return true;
}();

} // namespace creekdb::extension
