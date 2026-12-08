// ATTACH another creekdb database (guide/09 XT-69; core, no extension needed): ATTACH 'dir' AS g
// [(dbtype creekdb)] opens the database read-only in this process. ATTACHED_SCAN('g.Label') reads a
// node table's properties (a rel table's properties for rel tables) and SQL_QUERY('g', 'MATCH ...')
// runs Cypher against it; results stay on the GPU (QueryResult::releaseDeviceTable). The
// reference's dbtype name kuzu is accepted as well, and a missing dbtype means creekdb. The path may be
// a URL (http(s)://, s3://, gs://): the current version of the database is copied through the httpfs
// cache, so later attaches download only what changed. Old versions (time travel) stay remote.
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>

#include "extension/attach.h"
#include "extension/extension_manager.h"
#include "extension/remote_files.h"
#include "creekdb/exception.h"
#include "creekdb/creekdb.h"
#include "main/connection_impl.h"
#include "main/database_impl.h"
#include "storage/buffer_manager.h"
#include "storage/db_header.h"
#include "storage/storage_manager.h"
#include "storage/table_data.h"
#include "storage/transaction.h"

namespace creekdb::extension {
namespace {

namespace fs = std::filesystem;

// The text of a single-quoted Cypher string literal.
std::string escapeLiteral(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\' || c == '\'') {
            out += '\\';
        }
        out += c;
    }
    return out;
}

std::string quoteName(const std::string& name) {
    std::string out = "`";
    for (char c : name) {
        out += c;
        if (c == '`') {
            out += '`';
        }
    }
    return out + "`";
}

// A remote database (http(s)://, s3://, gs://, through httpfs): its files are downloaded into the
// httpfs cache, which revalidates them on every attach, and hard-linked into a private directory
// opened read-only like a local database. The files after the first few come from the manifest.
class RemoteDatabaseCopy {
public:
    explicit RemoteDatabaseCopy(const std::string& url) : url_(url) {
        while (url_.size() > 1 && url_.back() == '/') {
            url_.pop_back();
        }
        ExtensionManager::instance().ensureLoaded("httpfs");
        static std::atomic<uint64_t> counter{0};
        const char* cache = std::getenv("CREEKDB_HTTPFS_CACHE_DIR");
        const char* home = std::getenv("HOME");
        const fs::path root = cache && *cache ? fs::path(cache) : fs::path(home ? home : ".") / ".creekdb" / "httpfs_cache";
        removeDeadAttachDirectories(root / "attached");
        dir_ = root / "attached" / (std::to_string(getpid()) + "-" + std::to_string(counter++));
        fs::create_directories(dir_ / "data");
        try {
            if (!fetch(storage::HEADER_FILE, false)) {
                throw RuntimeException("no " + std::string(storage::HEADER_FILE));
            }
            fetch("pages", true);
            fetch("wal", true);
            if (fetch("CURRENT", true)) {
                std::ifstream in(dir_ / "CURRENT");
                std::string manifest;
                in >> manifest;
                fetch(manifest, false);
                fetchDataFiles();
            }
        } catch (const std::exception& e) {
            std::error_code ignored;
            fs::remove_all(dir_, ignored);
            throw RuntimeException("Cannot attach " + displayUrl(url_) + ": " + e.what());
        }
    }
    ~RemoteDatabaseCopy() {
        std::error_code ignored;
        fs::remove_all(dir_, ignored);
    }
    std::string path() const { return dir_.string(); }

private:
    // The directories of attaches a process that is gone left behind (its pid is in the name): a
    // crash leaves a full copy of the database otherwise.
    static void removeDeadAttachDirectories(const fs::path& attached) {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(attached, ec)) {
            const std::string name = entry.path().filename().string();
            const auto dash = name.find('-');
            if (dash == std::string::npos || !entry.is_directory(ec)) {
                continue;
            }
            const long pid = std::strtol(name.substr(0, dash).c_str(), nullptr, 10);
            if (pid <= 0 || pid == getpid()) {
                continue;
            }
            if (kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH) {
                fs::remove_all(entry.path(), ec);
            }
        }
    }

    // Where a file the server names (CURRENT's manifest, the manifest's data files) is placed: a
    // relative path without ".." that stays under dir_, so a hostile server cannot write elsewhere.
    fs::path targetOf(const std::string& relative) const {
        const fs::path rel(relative);
        bool escapes = relative.empty() || rel.is_absolute() || rel.has_root_name();
        for (const auto& part : rel) {
            escapes = escapes || part == "..";
        }
        const fs::path target = (dir_ / rel).lexically_normal();
        const std::string inside = dir_.lexically_normal().string() + "/";
        if (escapes || target.string().compare(0, inside.size(), inside) != 0) {
            throw RuntimeException("the server names a file outside the database directory: " + relative);
        }
        return target;
    }

    // Links <url>/<relative> into the directory; false if it does not exist and may be absent.
    bool fetch(const std::string& relative, bool optional) {
        const fs::path target = targetOf(relative);
        std::string local;
        try {
            local = localPath(url_ + "/" + relative);
        } catch (const std::exception& e) {
            if (optional && std::string(e.what()).find("HTTP 404") != std::string::npos) {
                return false;
            }
            throw;
        }
        fs::create_directories(target.parent_path());
        std::error_code linkError;
        fs::create_hard_link(local, target, linkError);
        if (linkError) {
            fs::copy_file(local, target, fs::copy_options::overwrite_existing);
        }
        return true;
    }
    // The data files of the current manifest, read through a storage manager opened on what is
    // here so far (metadata only: segments are read on first use).
    void fetchDataFiles() {
        std::set<std::string> files;
        const auto add = [&files](const std::string& path) {
            if (!path.empty()) { // rows only in the WAL have no file
                files.insert(path);
            }
        };
        {
            storage::StorageConfig config;
            config.path = dir_.string();
            config.readOnly = true;
            auto manager = storage::StorageManager::open(config);
            auto transaction = manager->beginReadOnly();
            for (const auto& [id, table] : transaction->state().tables) {
                for (const auto& segment : table->segments) {
                    if (segment->liveChunk) {
                        add(segment->liveChunk->file().path);
                    }
                    for (const auto& [property, chunk] : segment->columns) {
                        add(chunk->file().path);
                    }
                }
            }
            manager->commit(*transaction);
        }
        for (const auto& file : files) {
            fetch(file, false);
        }
    }

    std::string url_;
    fs::path dir_;
};
class CreekdbDatabase final : public AttachedDatabase {
public:
    explicit CreekdbDatabase(const AttachRequest& request) : path_(request.path) {
        std::string local = path_;
        if (isRemotePath(path_)) {
            copy_ = std::make_unique<RemoteDatabaseCopy>(path_);
            local = copy_->path();
        }
        SystemConfig config;
        config.readOnly = true;
        database_ = std::make_unique<Database>(local, config);
        connection_ = std::make_unique<Connection>(database_.get());
        connection_->impl().ignoreUse();
        tables(); // fails here for directories that are not databases
    }

    std::string dbType() const override { return "creekdb"; }
    std::string databaseId() const override { return database_->impl().storage().databaseId().toString(); }

    std::vector<std::string> tableNames() override {
        std::lock_guard lock(mutex_);
        std::vector<std::string> names;
        for (const auto& [name, _] : tables()) {
            names.push_back(name);
        }
        return names;
    }

    processor::Schema tableSchema(const std::string& table) override {
        std::lock_guard lock(mutex_);
        auto result = run(scanQuery(table) + " LIMIT 0");
        processor::Schema schema;
        for (size_t i = 0; i < result->getColumnNames().size(); ++i) {
            schema.add(result->getColumnNames()[i], result->getColumnTypes()[i]);
        }
        return schema;
    }

    Chunk scan(const std::string& table) override {
        std::lock_guard lock(mutex_);
        return chunkOf(*run(scanQuery(table)));
    }

    Chunk query(const std::string& text) override {
        std::lock_guard lock(mutex_);
        return chunkOf(*run(text));
    }

private:
    std::unique_ptr<QueryResult> run(const std::string& cypher) {
        auto result = connection_->query(cypher);
        if (!result->isSuccess()) {
            throw RuntimeException("Attached database " + path_ + ": " + result->getErrorMessage());
        }
        return result;
    }

    static Chunk chunkOf(QueryResult& result) {
        Chunk out;
        out.names = result.getColumnNames();
        out.types = result.getColumnTypes();
        out.table = result.releaseDeviceTable();
        if (!out.table) {
            throw InternalException("attached database: the result has no device table");
        }
        return out;
    }

    // name -> NODE / REL
    std::map<std::string, std::string> tables() {
        auto result = run("CALL SHOW_TABLES() RETURN name, type");
        std::map<std::string, std::string> out;
        for (uint64_t i = 0; i < result->getNumRows(); ++i) {
            out[result->getValue(i, 0).toString()] = result->getValue(i, 1).toString();
        }
        return out;
    }

    std::string scanQuery(const std::string& table) {
        const auto all = tables();
        const auto it = all.find(table);
        if (it == all.end() || (it->second != "NODE" && it->second != "REL")) {
            throw BinderException("Table " + table + " does not exist in the attached database " + path_ + ".");
        }
        auto info = run("CALL TABLE_INFO('" + escapeLiteral(table) + "') RETURN name");
        std::string items;
        const char* var = it->second == "NODE" ? "n" : "r";
        for (uint64_t i = 0; i < info->getNumRows(); ++i) {
            const std::string p = info->getValue(i, 0).toString();
            items += (i ? ", " : "") + std::string(var) + "." + quoteName(p) + " AS " + quoteName(p);
        }
        if (items.empty()) {
            throw BinderException("Table " + table + " of the attached database has no properties to read.");
        }
        return it->second == "NODE" ? "MATCH (n:" + quoteName(table) + ") RETURN " + items
                                    : "MATCH ()-[r:" + quoteName(table) + "]->() RETURN " + items;
    }

    std::string path_;
    std::unique_ptr<RemoteDatabaseCopy> copy_; // outlives database_
    std::unique_ptr<Database> database_;
    std::unique_ptr<Connection> connection_;
    std::mutex mutex_;
};

const bool registered = [] {
    auto handler = [](const AttachRequest& request) -> std::shared_ptr<AttachedDatabase> {
        return std::make_shared<CreekdbDatabase>(request);
    };
    ExtensionManager::instance().addAttachHandler("creekdb", handler);
    ExtensionManager::instance().addAttachHandler("kuzu", handler);
    return true;
}();

} // namespace
} // namespace creekdb::extension
