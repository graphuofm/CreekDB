#include "extension/attach.h"

#include <atomic>
#include <cctype>
#include <map>
#include <mutex>

#include "extension/extension_manager.h"
#include "creekdb/exception.h"
#include "parser/ast/statement.h"
#include "parser/printer.h"
#include "processor/table_function.h"

namespace creekdb::extension {

namespace {

std::string lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

thread_local UseTarget* sessionUse = nullptr;

// The attached databases of this thread's session (its Database's), or nullptr outside a session.
AttachRegistry* currentRegistry() {
    return sessionUse ? sessionUse->registry.get() : nullptr;
}

AttachRegistry& requireRegistry() {
    auto* r = currentRegistry();
    if (!r) {
        throw RuntimeException("ATTACH, DETACH and USE need a connection.");
    }
    return *r;
}

// An option value as text: strings unquoted, bare words (dbtype duckdb) by name.
std::string optionText(const parser::Expr& e) {
    if (e.kind == parser::ExprKind::LITERAL) {
        return e.as<parser::LiteralExpr>().literalKind == parser::LiteralKind::BOOLEAN
                   ? (e.as<parser::LiteralExpr>().boolValue ? "true" : "false")
                   : e.as<parser::LiteralExpr>().text;
    }
    if (e.kind == parser::ExprKind::VARIABLE) {
        return e.as<parser::VariableExpr>().name;
    }
    return parser::toString(e);
}

} // namespace

Chunk AttachedDatabase::query(const std::string&) {
    throw BinderException("Databases of type " + dbType() + " do not run native queries.");
}

std::shared_ptr<AttachedDatabase> findAttached(const std::string& alias) {
    auto* registry = currentRegistry();
    if (!registry) {
        return nullptr;
    }
    auto& r = *registry;
    std::lock_guard lock(r.mutex);
    const auto it = r.databases.find(lower(alias));
    return it == r.databases.end() ? nullptr : it->second.database; // nullptr while an ATTACH is in progress
}

std::vector<std::pair<std::string, std::shared_ptr<AttachedDatabase>>> attachedDatabases() {
    std::vector<std::pair<std::string, std::shared_ptr<AttachedDatabase>>> out;
    auto* registry = currentRegistry();
    if (!registry) {
        return out;
    }
    auto& r = *registry;
    std::lock_guard lock(r.mutex);
    for (const auto& [_, entry] : r.databases) {
        if (entry.database) { // not the placeholder of an ATTACH in progress
            out.emplace_back(entry.alias, entry.database);
        }
    }
    return out;
}

UseTarget* UseScope::current() {
    return sessionUse;
}

UseScope::UseScope(UseTarget* target) : previous_(sessionUse) {
    sessionUse = target;
}

UseScope::~UseScope() {
    sessionUse = previous_;
}

void resetRevokedUse(UseTarget& use) {
    if (use.revoked) {
        use.alias.clear();
        use.database.reset();
        use.generation = 0;
        use.revoked = false;
    }
}

std::string defaultAttached() {
    auto* use = sessionUse;
    if (!use || use->alias.empty()) {
        return {};
    }
    // Still the database this session chose: not detached, not another one under the same alias.
    if (!use->revoked) {
        const auto chosen = use->database.lock();
        use->revoked = !chosen || findAttached(use->alias) != chosen;
    }
    if (use->revoked) {
        // Another connection detached it (this connection's own DETACH ends its USE at once): say so
        // instead of running the statement on the local database.
        throw RuntimeException("The database " + use->alias + " this connection was using (USE " + use->alias +
                               ") has been detached or replaced; USE was reset. Run the statement again to use "
                               "the local database, or USE another attached database.");
    }
    return use->alias;
}

std::pair<std::shared_ptr<AttachedDatabase>, std::string> resolveAttachedTable(const std::string& name) {
    const auto dot = name.find('.');
    std::string alias = dot == std::string::npos ? defaultAttached() : name.substr(0, dot);
    std::string table = dot == std::string::npos ? name : name.substr(dot + 1);
    if (alias.empty()) {
        throw BinderException("No attached database for " + name + ": write <alias>.<table> or run USE <alias>.");
    }
    auto db = findAttached(alias);
    if (!db) {
        throw BinderException("No database named " + alias + " is attached.");
    }
    return {db, table};
}

std::function<std::string()> attachStatementAction(const parser::Statement& statement) {
    using K = parser::StatementKind;
    if (statement.kind == K::ATTACH) {
        const auto& s = statement.as<parser::AttachStatement>();
        AttachRequest request;
        request.path = s.path;
        request.alias = s.alias;
        for (const auto& o : s.options) {
            request.options.emplace_back(lower(o.name), optionText(*o.value));
            if (lower(o.name) == "dbtype") {
                request.dbType = lower(optionText(*o.value));
            }
        }
        if (request.dbType.empty()) {
            request.dbType = "creekdb"; // another database of ours (XT-69), as the reference defaults to kuzu
        }
        if (request.alias.empty()) {
            // The file name without directory and extension; for a conninfo string (host=h dbname=d ...)
            // the dbname, not the last word of a socket directory.
            std::string base = s.path.substr(s.path.find_last_of('/') + 1);
            if (const auto key = s.path.find("dbname="); key != std::string::npos && s.path.find('=') != std::string::npos) {
                base = s.path.substr(key + 7);
                base = base.substr(0, base.find_first_of(" \t'\"&"));
            }
            request.alias = base.substr(0, base.find('.'));
        }
        return [request]() -> std::string {
            AttachHandler handler = ExtensionManager::instance().attachHandler(request.dbType);
            if (!handler) {
                throw RuntimeException("No loaded extension can handle database type: " + request.dbType +
                                       ". Did you forget to load the " + request.dbType +
                                       " extension? You can load it by: LOAD " + request.dbType + ";");
            }
            auto& r = requireRegistry();
            const std::string key = lower(request.alias);
            {
                // A placeholder holds the alias while the handler runs (it may take a while), so two
                // concurrent ATTACHes of one alias do not both succeed with the second replacing the first.
                std::lock_guard lock(r.mutex);
                if (r.databases.count(key)) {
                    throw BinderException("Duplicate attached database name: " + request.alias + ".");
                }
                r.databases[key] = {request.alias, nullptr, 0};
            }
            std::shared_ptr<AttachedDatabase> db;
            try {
                db = handler(request);
            } catch (...) {
                std::lock_guard lock(r.mutex);
                r.databases.erase(key);
                throw;
            }
            std::lock_guard lock(r.mutex);
            if (!db->databaseId().empty()) {
                for (const auto& [_, entry] : r.databases) {
                    if (entry.database && entry.database->databaseId() == db->databaseId()) {
                        r.databases.erase(key);
                        throw BinderException("Database " + request.path + " (id " + db->databaseId() +
                                              ") is already attached as " + entry.alias + ".");
                    }
                }
            }
            static std::atomic<uint64_t> generations{0};
            r.databases[key] = {request.alias, std::move(db), ++generations};
            return "Attached database successfully.";
        };
    }
    const std::string name = statement.kind == K::DETACH ? statement.as<parser::DetachStatement>().name
                                                         : statement.as<parser::UseStatement>().name;
    const bool detach = statement.kind == K::DETACH;
    return [name, detach]() -> std::string {
        auto& r = requireRegistry();
        std::lock_guard lock(r.mutex);
        const auto it = r.databases.find(lower(name));
        if (it == r.databases.end() || !it->second.database) {
            throw RuntimeException("No database named " + name + " is attached.");
        }
        if (detach) {
            if (sessionUse && sessionUse->database.lock() == it->second.database) {
                sessionUse->alias.clear(); // this connection's own DETACH ends its USE quietly
                sessionUse->database.reset();
                sessionUse->generation = 0;
                sessionUse->revoked = false;
            }
            r.databases.erase(it); // other sessions that USE it get an error in defaultAttached()
            return std::string("Detached database successfully.");
        }
        sessionUse->alias = it->second.alias;
        sessionUse->database = it->second.database;
        sessionUse->generation = it->second.generation;
        sessionUse->revoked = false;
        return std::string("Used database successfully.");
    };
}

// ATTACHED_SCAN('alias.table'), SQL_QUERY('alias', 'native query'), SHOW_ATTACHED_DATABASES(),
// CLEAR_ATTACHED_DB_CACHE().
static const bool attachFunctionsRegistered = [] {
    using processor::BoundTableFunction;
    using processor::TableFunction;
    using processor::TableFunctionContext;
    processor::registerTableFunction(TableFunction{
        "ATTACHED_SCAN", 1, 1, [](const std::vector<Value>& args, const TableFunctionContext&) {
            auto [db, table] = resolveAttachedTable(args.at(0).toString());
            BoundTableFunction f;
            f.name = "ATTACHED_SCAN";
            f.schema = db->tableSchema(table);
            f.produce = [db = db, table = table](processor::ExecContext&) { return db->scan(table); };
            return f;
        }});
    processor::registerTableFunction(TableFunction{
        "SQL_QUERY", 2, 2, [](const std::vector<Value>& args, const TableFunctionContext&) {
            auto db = findAttached(args.at(0).toString());
            if (!db) {
                throw BinderException("No database named " + args.at(0).toString() + " is attached.");
            }
            // The schema is known only after running the query: run it once while binding.
            auto chunk = std::make_shared<Chunk>(db->query(args.at(1).toString()));
            BoundTableFunction f;
            f.name = "SQL_QUERY";
            for (size_t i = 0; i < chunk->names.size(); ++i) {
                f.schema.add(chunk->names[i], chunk->types[i]);
            }
            f.produce = [chunk](processor::ExecContext&) {
                Chunk copy;
                copy.names = chunk->names;
                copy.types = chunk->types;
                copy.table = std::make_unique<cudf::table>(chunk->table->view());
                return copy;
            };
            return f;
        }});
    processor::registerTableFunction(TableFunction{
        "SHOW_ATTACHED_DATABASES", 0, 0, [](const std::vector<Value>&, const TableFunctionContext&) {
            processor::Schema s;
            s.add("name", TypeID::STRING);
            s.add("database type", TypeID::STRING);
            std::vector<std::vector<Value>> rows;
            for (const auto& [alias, db] : attachedDatabases()) {
                rows.push_back({Value(alias), Value(db->dbType())});
            }
            return processor::constantTableFunction("SHOW_ATTACHED_DATABASES", std::move(s), std::move(rows));
        }});
    // ST-18: what identifies each attached database.
    processor::registerTableFunction(TableFunction{
        "ATTACHED_DATABASE_IDS", 0, 0, [](const std::vector<Value>&, const TableFunctionContext&) {
            processor::Schema s;
            s.add("name", TypeID::STRING);
            s.add("database id", TypeID::STRING);
            std::vector<std::vector<Value>> rows;
            for (const auto& [alias, db] : attachedDatabases()) {
                rows.push_back({Value(alias), Value(db->databaseId())});
            }
            return processor::constantTableFunction("ATTACHED_DATABASE_IDS", std::move(s), std::move(rows));
        }});
    processor::registerTableFunction(TableFunction{
        "CLEAR_ATTACHED_DB_CACHE", 0, 0, [](const std::vector<Value>&, const TableFunctionContext&) {
            for (const auto& [_, db] : attachedDatabases()) {
                db->clearCache();
            }
            processor::Schema s;
            s.add("message", TypeID::STRING);
            return processor::constantTableFunction("CLEAR_ATTACHED_DB_CACHE", std::move(s),
                                                    {{Value("All attached database caches have been cleared.")}});
        }});
    return true;
}();

} // namespace creekdb::extension
