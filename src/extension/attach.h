#pragma once

// ATTACH 'path' AS alias (dbtype x, ...), DETACH alias, USE alias (guide/07 CY-72, guide/09 XT-6x).
// A database-type handler (registered by an extension with ExtensionContext::addAttachHandler)
// opens the external database; its tables are read with LOAD FROM alias.table or the table
// functions ATTACHED_SCAN('alias.table') and SQL_QUERY('alias', 'native query').

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/cudf_types.h"
#include "extension/extension.h"
#include "processor/physical_operator.h"

namespace creekdb::parser {
struct Statement;
}
namespace creekdb::binder {
struct BoundStatement;
}

namespace creekdb::extension {

class AttachedDatabase {
public:
    virtual ~AttachedDatabase() = default;
    virtual std::string dbType() const = 0;
    // What identifies the database wherever its files are ("" when it has no such thing): the same
    // database cannot be attached twice, not even as a copy under another path (ST-18).
    virtual std::string databaseId() const { return {}; }
    virtual std::vector<std::string> tableNames() = 0;
    // The columns of a table, mapped to our logical types; throws for an unknown table.
    virtual processor::Schema tableSchema(const std::string& table) = 0;
    // All rows of a table, as one device chunk with tableSchema(table).
    virtual Chunk scan(const std::string& table) = 0;
    // A query in the external database's own language (SQL); throws if not supported.
    virtual Chunk query(const std::string& text);
    // Drops cached metadata (CLEAR_ATTACHED_DB_CACHE).
    virtual void clearCache() {}
};

// The attached databases of one Database, by lower-case alias: (alias as written, database); the database
// is nullptr while an ATTACH of that alias is in progress. All connections of the Database share it; another
// Database in the process has its own (F-4 of the 2026-11-17 review). DatabaseImpl keeps it in its module
// state under "attach_registry".
struct AttachRegistry {
    struct Entry {
        std::string alias; // as written
        std::shared_ptr<AttachedDatabase> database;
        uint64_t generation = 0; // unique per ATTACH in the process
    };
    std::mutex mutex;
    std::map<std::string, Entry> databases;
};

// The attached databases of the session of this thread (its Database's), by alias (case-insensitive);
// none outside a session.
std::shared_ptr<AttachedDatabase> findAttached(const std::string& alias);
std::vector<std::pair<std::string, std::shared_ptr<AttachedDatabase>>> attachedDatabases();
// The database the session of this thread chose with USE ("" when none). USE belongs to a session: one
// connection's USE never redirects another's statements (F-4 / G-2 of the 2026-11-17 review). When the
// chosen database was detached (or the alias attached again) by another connection, this throws, for the
// rest of the API call (UseTarget::revoked), so the statement does not silently run on another database.
std::string defaultAttached();
// A session's USE target. ConnectionImpl owns one and sets a UseScope around every statement it binds
// or runs; USE and DETACH on that thread write it. Outside a scope there is no USE target.
struct UseTarget {
    std::shared_ptr<AttachRegistry> registry; // the Database's attached databases
    std::string alias;
    std::weak_ptr<AttachedDatabase> database; // a DETACH, or the alias attached again, ends the USE
    uint64_t generation = 0; // of the ATTACH this USE chose (batch keys tell USE targets apart by it)
    // Another connection detached what this USE chose: every statement fails with that error until the
    // connection's next API call (ConnectionImpl::beginCall resets the USE), so no retry inside the call
    // (runIsolated's set-by-set rerun) quietly runs on the local database instead.
    bool revoked = false;
};
// Ends a revoked USE (at the start of an API call, after its error was delivered).
void resetRevokedUse(UseTarget& use);
class UseScope {
public:
    // The USE target of this thread's session (nullptr outside a scope): for worker threads (ARCH-H3).
    static UseTarget* current();
    explicit UseScope(UseTarget* target);
    ~UseScope();
    UseScope(const UseScope&) = delete;
    UseScope& operator=(const UseScope&) = delete;

private:
    UseTarget* previous_;
};
// Splits "alias.table" (or "table" with the USE default) into the database and the table name.
std::pair<std::shared_ptr<AttachedDatabase>, std::string> resolveAttachedTable(const std::string& name);

// What ATTACH / DETACH / USE do (used by bindStatement / runStatement in extension_manager.h).
std::function<std::string()> attachStatementAction(const parser::Statement& statement);

} // namespace creekdb::extension
