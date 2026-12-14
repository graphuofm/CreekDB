#include "plugins/loader.h"

#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "common/gpu.h"
#include "common/log.h"
#include "creekdb/exception.h"
#include "creekdb/version.h"

namespace creekdb::plugins {

namespace {

struct Plugin {
    const char* name;    // cugraph, cuvs
    const char* title;   // cuGraph, cuVS
    const char* file;    // libcreekdb_cugraph.so
    const char* entry;   // creekdb_cugraph_plugin
    const char* library; // what it needs, for the messages
    const char* install;
};

// No query uses the cuGraph plug-in: only the comparison tests do, in a build with CREEKDB_BUILD_CUGRAPH. It is
// not installed or packaged.
const Plugin kCugraph{"cugraph", "cuGraph", "libcreekdb_cugraph.so", "creekdb_cugraph_plugin", "libcugraph 26.10",
    "a source build with libcugraph 26.10 and -DCREEKDB_BUILD_CUGRAPH=ON (comparison tests only)"};
const Plugin kCuvs{"cuvs", "cuVS", "libcreekdb_cuvs.so", "creekdb_cuvs_plugin", "libcuvs 26.10",
    "pip install 'creekdb[vector]' (conda: conda install libcuvs=26.10)"};

std::mutex mutex;
PreloadHook preloadHook = nullptr;
void* preloadContext = nullptr;
std::vector<std::string> extraDirs; // addSearchDirectory

std::vector<std::string> searchPath();

// The directory libcreekdb was loaded from, made absolute once (realpath): the plug-ins next to it. Empty if it
// cannot be told, in which case only CREEKDB_PLUGIN_PATH and addSearchDirectory count; the working directory
// is never searched.
const std::string& ownDirectory() {
    static const std::string dir = [] {
        Dl_info info{};
        if (dladdr(reinterpret_cast<void*>(&searchPath), &info) == 0 || info.dli_fname == nullptr) {
            return std::string();
        }
        char* resolved = ::realpath(info.dli_fname, nullptr);
        if (resolved == nullptr) return std::string();
        std::string path = resolved;
        std::free(resolved);
        const auto slash = path.rfind('/');
        return slash == std::string::npos || slash == 0 ? std::string() : path.substr(0, slash);
    }();
    return dir;
}

bool isAbsolute(const std::string& dir) {
    return !dir.empty() && dir[0] == '/';
}

std::vector<std::string> searchPath() {
    std::vector<std::string> dirs;
    const char* env = std::getenv("CREEKDB_PLUGIN_PATH");
    if (env != nullptr) {
        std::string list = env;
        size_t start = 0;
        while (start <= list.size()) {
            size_t end = list.find(':', start);
            if (end == std::string::npos) end = list.size();
            // Only absolute directories: a relative one would depend on the working directory.
            if (end > start && isAbsolute(list.substr(start, end - start))) {
                dirs.push_back(list.substr(start, end - start));
            }
            start = end + 1;
        }
        return dirs;
    }
    if (!ownDirectory().empty()) dirs.push_back(ownDirectory());
    std::lock_guard lock(mutex);
    dirs.insert(dirs.end(), extraDirs.begin(), extraDirs.end());
    return dirs;
}

bool isFile(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string joined(const std::vector<std::string>& dirs) {
    std::string out;
    for (const auto& d : dirs) out += (out.empty() ? "" : ":") + d;
    return out.empty() ? std::string("(no directory)") : out;
}

// Runs the preload hook for p (Python: loads the RAPIDS wheels it needs). Called without any lock of ours
// held: the hook takes the GIL, and a Python thread holding the GIL may be waiting for one of our locks.
void preload(const Plugin& p) {
    PreloadHook hook = nullptr;
    void* context = nullptr;
    {
        std::lock_guard lock(mutex);
        hook = preloadHook;
        context = preloadContext;
    }
    if (hook != nullptr) {
        hook(p.name, context);
    }
}

// dlopen()s p.file from the search path, or throws the message for `what`. path: where it was found.
void* openFile(const Plugin& p, const std::string& what, std::string& path) {
    const auto dirs = searchPath();
    for (const auto& d : dirs) {
        if (isFile(d + "/" + p.file)) {
            path = d + "/" + p.file;
            break;
        }
    }
    const std::string feature = what + ": needs the " + p.title + " plug-in";
    if (path.empty()) {
        throw RuntimeException(feature + ", which is not installed (" + p.file + " is not in " + joined(dirs) +
                               "). Install it with: " + p.install + ".");
    }
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* why = dlerror();
        throw RuntimeException(feature + ", which cannot be loaded from " + path + ": " +
                               (why ? why : "unknown error") + ". It needs " + p.library +
                               "; install it with: " + p.install + ".");
    }
    CREEKDB_LOG(Info, "plugins", std::string("loaded ") + path);
    return handle;
}

// Loads p and returns its table, or throws the message for `what`.
const void* open(const Plugin& p, const char* what) {
    std::string path;
    void* handle = openFile(p, what, path);
    const std::string feature = std::string(what) + ": needs the " + p.title + " plug-in";
    auto entry = reinterpret_cast<creekdb_plugin_entry>(dlsym(handle, p.entry));
    const void* table = entry ? entry() : nullptr;
    if (table == nullptr) {
        dlclose(handle);
        throw RuntimeException(feature + ", but " + path + " is not one (no " + p.entry + ").");
    }
    // Both tables start with abi and version.
    struct Head {
        int abi;
        const char* version;
    };
    const auto* head = static_cast<const Head*>(table);
    if (head->abi != CREEKDB_PLUGIN_ABI || head->version == nullptr || std::string(head->version) != CREEKDB_VERSION) {
        const std::string built = head->version ? head->version : "?";
        dlclose(handle);
        throw RuntimeException(feature + ", but " + path + " was built for CreekDB " + built + ", this is " +
                               CREEKDB_VERSION + ". Install the plug-in of the same release.");
    }
    return table; // the library stays open
}

std::mutex openMutex; // one plug-in opened at a time; held across dlopen, never across the preload hook

template <typename Api>
const Api& get(const Plugin& p, const Api*& cache, const char* what) {
#ifdef CREEKDB_SELF_CONTAINED
    // slim: the self-contained engine (CREEKDB_STATIC_DEPS) has libcudf, RMM, the CUDA runtime and libstdc++
    // inside it. A RAPIDS plug-in -- say a libcreekdb_cuvs.so an earlier conda install left next to it --
    // would bring shared copies of all of them into the process, so none is ever opened. Vector indexes then
    // stay exact (plugins::available("cuvs") is false).
    (void)cache;
    throw RuntimeException(std::string(what) + ": needs the " + p.title +
                           " plug-in, which the self-contained CreekDB build does not load (it would bring " +
                           "shared RAPIDS libraries and a second libstdc++ into the process). Use the conda " +
                           "release for " + p.title + ".");
#endif
    {
        std::lock_guard lock(openMutex);
        if (cache != nullptr) return *cache;
    }
    preload(p); // idempotent; outside openMutex (see preload)
    std::lock_guard lock(openMutex);
    if (cache == nullptr) {
        cache = static_cast<const Api*>(open(p, what));
    }
    return *cache;
}

const creekdb_cugraph_api* cugraphApi = nullptr;
const creekdb_cuvs_api* cuvsApi = nullptr;

} // namespace

const creekdb_cugraph_api& cugraph(const char* what) {
    return get(kCugraph, cugraphApi, what);
}

const creekdb_cuvs_api& cuvs(const char* what) {
    return get(kCuvs, cuvsApi, what);
}

bool available(const std::string& name) {
    try {
        if (name == "cugraph") return (cugraph("test"), true);
        if (name == "cuvs") return (cuvs("test"), true);
    } catch (const RuntimeException&) {
    }
    return false;
}

void* openLibrary(const std::string& name, const std::string& title, const std::string& needs,
    const std::string& install, const std::string& what) {
    const std::string file = "libcreekdb_" + name + ".so";
    const Plugin p{name.c_str(), title.c_str(), file.c_str(), "", needs.c_str(), install.c_str()};
    std::lock_guard lock(openMutex);
    std::string path;
    return openFile(p, what, path);
}

void addSearchDirectory(const std::string& path) {
    // Absolute and resolved once: never relative to the working directory.
    char* resolved = isAbsolute(path) ? ::realpath(path.c_str(), nullptr) : nullptr;
    if (resolved == nullptr) {
        throw RuntimeException("plug-in directory " + path + " is not an absolute path of a directory.");
    }
    const std::string directory = resolved;
    std::free(resolved);
    std::lock_guard lock(mutex);
    if (std::find(extraDirs.begin(), extraDirs.end(), directory) == extraDirs.end()) {
        extraDirs.push_back(directory);
    }
}

void setPreloadHook(PreloadHook hook, void* context) {
    std::lock_guard lock(mutex);
    preloadHook = hook;
    preloadContext = context;
}

void check(int status, const Error& error, const char* what) {
    if (status == CREEKDB_PLUGIN_OK) return;
    const std::string message = std::string(what) + ": " + (error.text[0] ? error.text : "failed");
    if (status == CREEKDB_PLUGIN_OUT_OF_MEMORY) {
        throw gpu::OutOfMemoryError(message);
    }
    throw RuntimeException(message);
}

} // namespace creekdb::plugins
