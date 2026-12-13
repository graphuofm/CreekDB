#include "binder/binder.h"

#include <chrono>
#include "expression/function_registry.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <functional>

#include "binder/temporal_sequenced.h"
#include "common/gpu.h"
#include "expression/evaluator.h"
#include "extension/attach.h"
#include "extension/extension_manager.h"
#include "planner/planner.h"
#include "processor/chunk_util.h"
#include "processor/operator/file_scan.h"
#include "storage/file_reader.h"
#include "storage/npy_reader.h"
#include "storage/transaction.h"
#include "creekdb/exception.h"

namespace creekdb::binder {

static bool containsAggregate(const ExprPtr& e) {
    bool found = false;
    visit(e, [&](const ExprPtr& x) { found |= x->kind == ExprKind::AGGREGATE; });
    return found;
}

static bool containsWindow(const ExprPtr& e) {
    bool found = false;
    visit(e, [&](const ExprPtr& x) { found |= x->kind == ExprKind::WINDOW; });
    return found;
}

// Window functions may be bound while this lives (RETURN and WITH items, their ORDER BY).
namespace {
struct WindowsAllowed {
    const char*& slot;
    const char* saved;
    explicit WindowsAllowed(const char*& s) : slot(s), saved(s) { slot = nullptr; }
    ~WindowsAllowed() { slot = saved; }
};
} // namespace

// ---- small helpers ---------------------------------------------------------------------------

static std::string fileExtension(const std::string& path);
static void checkFileType(const std::string& path, const std::vector<std::pair<std::string, Value>>& options);

const PropertyColumn* NodeVariable::findProperty(const std::string& column) const {
    for (const auto& p : properties) {
        if (p.column == column) {
            return &p;
        }
    }
    return nullptr;
}

const PropertyColumn* RelVariable::findProperty(const std::string& column) const {
    for (const auto& p : properties) {
        if (p.column == column) {
            return &p;
        }
    }
    return nullptr;
}

bool QueryGraph::contains(const NodeVariable* n) const {
    for (const auto& x : nodes) {
        if (x.get() == n) {
            return true;
        }
    }
    return false;
}

std::vector<ExprPtr> conjuncts(const ExprPtr& e) {
    std::vector<ExprPtr> out;
    if (!e) {
        return out;
    }
    std::vector<ExprPtr> stack{e};
    while (!stack.empty()) {
        auto x = stack.back();
        stack.pop_back();
        if (x->kind == ExprKind::AND) {
            stack.push_back(x->children[1]);
            stack.push_back(x->children[0]);
        } else {
            out.push_back(x);
        }
    }
    return out;
}

// Names are case-insensitive (CY-80); an exact match wins over one differing in case only.
const Binder::Entry* Binder::Scope::find(const std::string& name) const {
    auto found = [&](const Entry& e) {
        if (outerReads) {
            for (int d = e.depth + 1; d <= depth; d++) {
                (*outerReads)[static_cast<size_t>(d)] = 1;
            }
        }
        return &e;
    };
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        if (it->first == name) {
            return found(it->second);
        }
    }
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        if (catalog::Catalog::namesEqual(it->first, name)) {
            return found(it->second);
        }
    }
    return nullptr;
}

void Binder::Scope::put(const std::string& name, Entry entry) {
    entry.depth = depth;
    keep(name, std::move(entry));
}

void Binder::Scope::keep(const std::string& name, Entry entry) {
    for (auto& e : entries) {
        if (e.first == name) {
            e.second = std::move(entry);
            return;
        }
    }
    entries.emplace_back(name, std::move(entry));
}

Binder::Binder(const catalog::Catalog& catalog, BindOptions options)
    : catalog_(catalog), options_(std::move(options)) {}

std::string Binder::uniqueId(const std::string& name, const char* anonymousPrefix) {
    std::string base = name.empty() ? std::string(anonymousPrefix) + std::to_string(nextAnonymous_++)
                                    : name;
    std::string id = base;
    for (int k = 1; usedIds_.count(id); k++) {
        id = base + "#" + std::to_string(k);
    }
    usedIds_.insert(id);
    return id;
}

std::string Binder::newColumn() {
    return "_c" + std::to_string(nextColumn_++);
}

void Binder::splitConjuncts(const ExprPtr& e, std::vector<ExprPtr>& out) const {
    for (auto& c : conjuncts(e)) {
        out.push_back(std::move(c));
    }
}

// ---- statements ------------------------------------------------------------------------------

std::shared_ptr<BoundStatement> Binder::bind(const parser::Statement& statement) {
    // expression hook: RANDOM() / GEN_RANDOM_UUID() call sites numbered per statement.
    beginStatementCallSites();
    auto bound = bindStatement(statement);
    for (const auto& [name, type] : parameters_) {
        bound->parameters.emplace(name, type);
    }
    bound->asOfSystemTime = asOfSystemTime_; // temporal hook
    return bound;
}

std::shared_ptr<BoundStatement> Binder::bindStatement(const parser::Statement& statement) {
    statement_ = &statement;
    using K = parser::StatementKind;
    switch (statement.kind) {
    case K::QUERY: return bindQuery(statement.as<parser::QueryStatement>());
    case K::EXPLAIN: {
        const auto& e = statement.as<parser::ExplainStatement>();
        auto bound = std::make_shared<BoundExplain>();
        bound->kind = static_cast<ExplainKind>(e.explain);
        bound->statement = bindStatement(*e.statement);
        statement_ = &statement;
        bound->readOnly = bound->statement->readOnly || e.explain != parser::ExplainKind::PROFILE;
        return bound;
    }
    case K::CREATE_NODE_TABLE:
        return bindCreateNodeTable(statement.as<parser::CreateNodeTableStatement>());
    case K::CREATE_REL_TABLE:
        return bindCreateRelTable(statement.as<parser::CreateRelTableStatement>());
    case K::CREATE_SEQUENCE:
        return bindCreateSequence(statement.as<parser::CreateSequenceStatement>());
    case K::CREATE_TYPE: {
        const auto& s = statement.as<parser::CreateTypeStatement>();
        auto type = bindType(s.type);
        auto bound = std::make_shared<BoundDdl>();
        bound->description = "CREATE TYPE " + s.name;
        auto name = s.name;
        bound->apply = [name, type](storage::Transaction& t) {
            t.catalogForWrite().createType(name, type);
            return "Type " + name + "(" + type.toString() + ") has been created.";
        };
        return bound;
    }
    case K::CREATE_MACRO: return bindCreateMacro(statement.as<parser::CreateMacroStatement>());
    case K::CREATE_INDEX: return bindCreateIndex(statement.as<parser::CreateIndexStatement>());
    case K::DROP: return bindDrop(statement.as<parser::DropStatement>());
    case K::ALTER_TABLE: return bindAlter(statement.as<parser::AlterTableStatement>());
    case K::COMMENT_ON: {
        const auto& s = statement.as<parser::CommentOnStatement>();
        const auto& table = catalog_.getTable(s.tableName);
        auto bound = std::make_shared<BoundDdl>();
        bound->description = "COMMENT ON TABLE " + table.name;
        auto id = table.id;
        auto comment = s.comment;
        auto name = table.name;
        bound->apply = [id, comment, name](storage::Transaction& t) {
            t.catalogForWrite().setComment(id, comment);
            return "Table " + name + " comment updated.";
        };
        return bound;
    }
    case K::COPY_FROM: {
        const auto& s = statement.as<parser::CopyFromStatement>();
        auto bound = std::make_shared<BoundCopyFrom>();
        Scope noScope;
        std::vector<std::pair<std::string, Value>> given;
        for (const auto& o : s.options) {
            given.emplace_back(o.name, constantValue(*o.value, noScope, "COPY option"));
        }
        if (s.source.kind == parser::DataSourceKind::FUNCTION && !s.options.empty()) {
            throw BinderException("No option is supported when copying from table functions.");
        }
        // A FROM-TO pair by its legacy name <rel>_<from>_<to> (REL TABLE GROUP, CY-52).
        const catalog::TableEntry* legacyOwner = nullptr;
        if (!catalog_.findTable(s.tableName)) {
            for (const auto* t : catalog_.relTables()) {
                for (const auto& c : t->connections) {
                    const auto& from = catalog_.getTable(c.src).name;
                    const auto& to = catalog_.getTable(c.dst).name;
                    if (catalog::Catalog::namesEqual(t->name + "_" + from + "_" + to, s.tableName)) {
                        legacyOwner = t;
                        given.emplace_back("from", Value(from));
                        given.emplace_back("to", Value(to));
                    }
                }
            }
        }
        const auto& copyTarget = legacyOwner ? *legacyOwner : catalog_.getTable(s.tableName);
        bound->table = copyTarget.id;
        bound->columns = s.columns;
        // OP-22d: NPY files are copied column by column, with or without BY COLUMN (as the
        // reference); nothing else is.
        bool npy = false;
        if (s.source.kind == parser::DataSourceKind::FILES) {
            std::string named;
            for (const auto& [name, v] : given) {
                if (catalog::Catalog::namesEqual(name, "FILE_FORMAT") || catalog::Catalog::namesEqual(name, "FORMAT")) {
                    named = v.toString();
                }
            }
            for (const auto& path : s.source.paths) {
                npy |= catalog::Catalog::namesEqual(named, "npy") || (named.empty() && storage::isNpyPath(path));
            }
        }
        if (s.byColumn && !npy) {
            throw BinderException("Copy by column with csv file type is not supported.");
        }
        if (npy) {
            if (copyTarget.isRel()) {
                throw BinderException("Copy by column is not supported for relationship table.");
            }
            for (const auto& [name, v] : given) {
                if (!catalog::Catalog::namesEqual(name, "IGNORE_ERRORS") &&
                    !catalog::Catalog::namesEqual(name, "FILE_FORMAT") && !catalog::Catalog::namesEqual(name, "FORMAT")) {
                    throw BinderException("Copy from numpy cannot have options other than IGNORE_ERRORS.");
                }
            }
        }
        bound->byColumn = npy;
        if (s.source.kind == parser::DataSourceKind::FILES) {
            for (const auto& path : s.source.paths) {
                for (auto& pattern : resolvePatterns(path)) {
                    checkFileType(pattern, given);
                    bound->files.push_back(std::move(pattern));
                }
            }
        } else if (s.source.kind == parser::DataSourceKind::QUERY) {
            bound->query = bindQuery(*s.source.query);
            statement_ = &statement;
        } else {
            Scope none;
            bound->source = bindDataSource(s.source, none);
        }
        bound->options = given;
        // PL-08: the rel table's FROM / TO options name a pair it connects.
        const auto& target = catalog_.getTable(bound->table);
        std::string from, to;
        for (const auto& [name, v] : bound->options) {
            if (catalog::Catalog::namesEqual(name, "from")) {
                from = v.toString();
            } else if (catalog::Catalog::namesEqual(name, "to")) {
                to = v.toString();
            }
        }
        if (!from.empty() || !to.empty()) {
            if (!target.isRel()) {
                throw BinderException("COPY options FROM and TO apply to relationship tables; " +
                                      s.tableName + " is a node table.");
            }
            if (from.empty() || to.empty()) {
                throw BinderException("COPY into " + s.tableName + " needs both the FROM and TO options.");
            }
            for (const auto* name : {&from, &to}) {
                if (!catalog_.findTable(*name)) {
                    throw BinderException("Table " + *name + " does not exist.");
                }
            }
            if (!target.findConnection(catalog_.getTable(from).id, catalog_.getTable(to).id)) {
                throw BinderException("Table " + target.name + " has no connection from " + from + " to " + to + ".");
            }
        }
        for (const auto& c : s.columns) {
            if (!target.findProperty(c)) {
                throw BinderException("Table " + target.name + " has no property " + c + ".");
            }
        }
        bindTemporalCopyOptions(*bound); // tstorage hook (TU-08)
        return bound;
    }
    case K::COPY_TO: {
        const auto& s = statement.as<parser::CopyToStatement>();
        if (!s.query) {
            throw BinderException("COPY " + s.tableName + " TO is not supported: copy a query, "
                                  "e.g. COPY (MATCH (n:" + s.tableName + ") RETURN n.*) TO '...'.");
        }
        auto bound = std::make_shared<BoundCopyTo>();
        bound->query = bindQuery(*s.query);
        statement_ = &statement;
        if (!bound->query->readOnly) {
            throw BinderException("COPY TO needs a read-only query.");
        }
        bound->path = resolvePath(s.path);
        Scope empty;
        bool namesFormat = false;
        for (const auto& o : s.options) {
            bound->options.emplace_back(o.name, constantValue(*o.value, empty, "COPY option"));
            namesFormat |= catalog::Catalog::namesEqual(o.name, "FILE_FORMAT") ||
                           catalog::Catalog::namesEqual(o.name, "FORMAT");
        }
        if (!namesFormat) {
            auto extension = fileExtension(bound->path);
            if (extension != "csv" && extension != "parquet" && extension != "json" && extension != "jsonl" &&
                extension != "ndjson") {
                throw RuntimeException("Exporting query result to the '" + extension +
                                       "' file is currently not supported.");
            }
        }
        return bound;
    }
    case K::SET_CONFIG: {
        const auto& s = statement.as<parser::SetConfigStatement>();
        auto bound = std::make_shared<BoundSetConfig>();
        bound->option = s.option;
        Scope empty;
        bound->value = constantValue(*s.value, empty, "setting value");
        return bound;
    }
    case K::EXTENSION:
    case K::ATTACH:
    case K::DETACH:
    case K::USE: return extension::bindStatement(statement);
    case K::EXPORT_DATABASE: {
        const auto& s = statement.as<parser::ExportDatabaseStatement>();
        auto bound = std::make_shared<BoundExportDatabase>();
        bound->path = resolvePath(s.path);
        Scope empty;
        for (const auto& o : s.options) {
            auto value = constantValue(*o.value, empty, "EXPORT DATABASE option");
            std::string name = o.name;
            std::transform(name.begin(), name.end(), name.begin(),
                [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (name == "format") {
                auto format = value.isNull() ? std::string() : value.toString();
                std::transform(format.begin(), format.end(), format.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (format != "parquet" && format != "csv" && format != "json") {
                    throw BinderException("EXPORT DATABASE supports the formats parquet, csv and json, not " +
                                          format + ".");
                }
                bound->extension = format;
            } else if (name == "schema_only") {
                if (value.type().id() != TypeID::BOOL) {
                    throw BinderException("SCHEMA_ONLY must be a boolean.");
                }
                bound->schemaOnly = value.get<uint8_t>() != 0;
            } else if (name == "temporal") { // tstorage hook (TD-13)
                auto mode = value.isNull() ? std::string() : value.toString();
                std::transform(mode.begin(), mode.end(), mode.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (mode != "plain" && mode != "keep") {
                    throw BinderException("EXPORT DATABASE: TEMPORAL is 'keep' or 'plain', not " + value.toString() + ".");
                }
                bound->plainTemporal = mode == "plain";
            } else if (name == "compression") {
                bound->writeOptions.emplace_back(o.name, value);
            } else if (name == "header" || name == "delim" || name == "delimiter" || name == "quote" ||
                       name == "escape") {
                bound->options.emplace_back(o.name, value);
            } else {
                throw BinderException("Unsupported EXPORT DATABASE option " + o.name + ".");
            }
        }
        if (bound->extension != "csv" && !bound->options.empty()) {
            throw BinderException("EXPORT DATABASE: " + bound->options[0].first + " applies to CSV only.");
        }
        return bound;
    }
    case K::IMPORT_DATABASE: {
        auto bound = std::make_shared<BoundImportDatabase>();
        bound->path = resolvePath(statement.as<parser::ImportDatabaseStatement>().path);
        return bound;
    }
    case K::TRANSACTION: {
        auto bound = std::make_shared<BoundTransaction>();
        bound->action = static_cast<TransactionAction>(statement.as<parser::TransactionStatement>().action);
        bound->readOnly = bound->action != TransactionAction::CHECKPOINT;
        return bound;
    }
    default:
        throw NotImplementedException("This statement is not supported yet.");
    }
}

std::string resolveFilePath(const std::string& path, const std::string& homeDirectory,
    const std::string& fileSearchPath) {
    auto hasMatch = [](const std::string& pattern) {
        try {
            return !storage::expandFilePattern(pattern).empty();
        } catch (const Exception&) {
            return false;
        }
    };
    if (path.empty() || path.find("://") != std::string::npos) {
        return path;
    }
    if (path[0] == '~' && (path.size() == 1 || path[1] == '/')) {
        std::string home = homeDirectory;
        if (home.empty()) {
            const char* env = std::getenv("HOME");
            home = env ? env : "";
        }
        return home + path.substr(1);
    }
    if (path[0] == '/' || fileSearchPath.empty() || hasMatch(path)) {
        return path;
    }
    size_t start = 0;
    while (start <= fileSearchPath.size()) {
        auto comma = fileSearchPath.find(',', start);
        auto dir = fileSearchPath.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!dir.empty()) {
            auto candidate = resolveFilePath(dir, homeDirectory, "") + "/" + path;
            if (hasMatch(candidate)) {
                return candidate;
            }
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return path;
}

// The extension of a file name, lower case; "" when it has none.
static std::string fileExtension(const std::string& path) {
    auto slash = path.find_last_of('/');
    auto dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return "";
    }
    auto extension = path.substr(dot + 1);
    std::transform(extension.begin(), extension.end(), extension.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return extension;
}

// COPY and LOAD FROM read files by extension unless FILE_FORMAT says what they hold (as the
// reference; a .tsv needs FILE_FORMAT='csv').
static void checkFileType(const std::string& path, const std::vector<std::pair<std::string, Value>>& options) {
    for (const auto& [name, v] : options) {
        if (catalog::Catalog::namesEqual(name, "FILE_FORMAT") || catalog::Catalog::namesEqual(name, "FORMAT")) {
            return;
        }
    }
    if (path.find("://") != std::string::npos) {
        return;
    }
    auto named = path;
    if (path.find_first_of("*?[") != std::string::npos) {
        // A wildcard: the type of what it matches. No match: reported when it is expanded.
        try {
            named = storage::expandFilePattern(path).at(0);
        } catch (const Exception&) {
            return;
        }
    }
    const auto extension = fileExtension(named);
    if (extension.empty()) {
        throw BinderException("Cannot infer the format of the given file. Please set the file format "
                              "explicitly by (file_format=<type>).");
    }
    static const std::vector<std::string> known = {"csv", "parquet", "pq", "npy", "json", "jsonl", "ndjson", "gz", "zst"};
    if (std::find(known.begin(), known.end(), extension) == known.end()) {
        throw BinderException("Cannot load from file type " + extension + ".");
    }
}

std::vector<std::string> Binder::resolvePatterns(const std::string& path) const {
    // Every directory of file_search_path that has matches contributes.
    std::vector<std::string> out;
    auto hasMatch = [](const std::string& pattern) {
        try {
            return !storage::expandFilePattern(pattern).empty();
        } catch (const Exception&) {
            return false;
        }
    };
    const auto& search = options_.fileSearchPath;
    if (!options_.importDirectory.empty() || path.empty() || path[0] == '/' || path[0] == '~' ||
        path.find("://") != std::string::npos || search.empty()) {
        out.push_back(resolvePath(path));
    } else {
        if (hasMatch(path)) {
            out.push_back(path);
        }
        size_t start = 0;
        while (start <= search.size()) {
            auto comma = search.find(',', start);
            auto dir = search.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            if (!dir.empty()) {
                auto candidate = resolveFilePath(dir, options_.homeDirectory, "") + "/" + path;
                if (hasMatch(candidate)) {
                    out.push_back(std::move(candidate));
                }
            }
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }
        if (out.empty()) {
            out.push_back(path); // reports that nothing matches
        }
        // The working directory can also be on the search path: each file counts once.
        std::vector<std::string> seen, unique;
        for (auto& p : out) {
            std::error_code ec;
            auto canonical = std::filesystem::weakly_canonical(p, ec).string();
            if (std::find(seen.begin(), seen.end(), canonical) == seen.end()) {
                seen.push_back(std::move(canonical));
                unique.push_back(std::move(p));
            }
        }
        out = std::move(unique);
    }
    return out;
}

std::string Binder::resolvePath(const std::string& path) const {
    if (!options_.importDirectory.empty() && !path.empty() && path[0] != '/' && path[0] != '~' &&
        path.find("://") == std::string::npos) {
        return options_.importDirectory + "/" + path;
    }
    return resolveFilePath(path, options_.homeDirectory, options_.fileSearchPath);
}

// ---- queries ---------------------------------------------------------------------------------

std::vector<SetOperator> Binder::checkSetOperators(const parser::QueryStatement& query) {
    const bool onlyUnions = std::all_of(query.setOps.begin(), query.setOps.end(),
        [](parser::SetOperator op) { return op == parser::SetOperator::UNION; });
    for (size_t i = 1; onlyUnions && i < query.unionAll.size(); i++) {
        if (query.unionAll[i] != query.unionAll[0]) {
            throw BinderException("UNION and UNION ALL cannot be used together.");
        }
    }
    std::vector<SetOperator> bound;
    for (auto op : query.setOps) {
        bound.push_back(static_cast<SetOperator>(op));
    }
    return bound;
}

std::shared_ptr<BoundQuery> Binder::bindQuery(const parser::QueryStatement& query) {
    auto bound = std::make_shared<BoundQuery>();
    auto saved = std::move(subqueries_);
    subqueries_.clear();
    auto savedCtes = std::move(ctes_);
    ctes_.clear();
    bindCtes(query);
    for (const auto& part : query.parts) {
        bound->singles.push_back(bindSingleQuery(part));
    }
    bound->unionAll = query.unionAll;
    bound->setOps = checkSetOperators(query);
    for (const auto& single : bound->singles) {
        for (const auto& part : single.parts) {
            if (!part.updates.empty()) {
                bound->readOnly = false;
            }
            for (const auto& r : part.reading) {
                const auto* call = std::get_if<BoundSubqueryCall>(&r);
                if (call && call->writes) {
                    bound->readOnly = false;
                }
            }
        }
    }
    bindCallInTransactions(query, *bound);
    bound->subqueries = std::move(subqueries_);
    subqueries_ = std::move(saved);
    bound->ctes = std::move(ctes_);
    ctes_ = std::move(savedCtes);
    bound->paths = std::move(paths_);
    paths_.clear();
    unifyOutputs(bound->singles, bound->outputNames, bound->outputTypes);
    return bound;
}

BoundSingleQuery Binder::bindSingleQuery(const parser::SingleQuery& single, const Scope* outer) {
    if (single.sequenced && (single.clauses.empty() || single.clauses.back()->kind != parser::ClauseKind::RETURN)) {
        throw NotImplementedException("A SEQUENCED query must end with RETURN."); // temporal hook
    }
    if (single.sequenced && outer) {
        throw NotImplementedException("SEQUENCED is not supported inside VALUE or COLLECT."); // temporal hook
    }
    // temporal hook: query-level time qualifiers apply to every MATCH of this single query, and of
    // a subquery in it that has none of its own.
    struct RestoreQualifiers {
        const std::vector<parser::TemporalQualifier>*& slot;
        const std::vector<parser::TemporalQualifier>* saved;
        bool& sequenced;
        bool savedSequenced;
        ~RestoreQualifiers() {
            slot = saved;
            sequenced = savedSequenced;
        }
    } restoreQualifiers{queryQualifiers_, queryQualifiers_, sequencedQuery_, sequencedQuery_};
    if (!single.temporal.empty()) {
        queryQualifiers_ = &single.temporal;
    } else if (!outer) {
        queryQualifiers_ = nullptr;
    }
    sequencedQuery_ = single.sequenced != nullptr;
    BoundSingleQuery bound;
    Scope scope;
    if (outer) {
        scope = *outer;
        scope.depth = outer->depth + 1;
        scope.outerReads = &outerReads_;
    }
    bindSystemTime(single.temporal, scope); // temporal hook: query-level AS OF SYSTEM TIME
    QueryPart part;
    bool ended = false;
    for (const auto& clause : single.clauses) {
        using CK = parser::ClauseKind;
        switch (clause->kind) {
        case CK::MATCH: {
            auto match = bindMatch(clause->as<parser::MatchClause>(), scope);
            // Consecutive plain MATCH clauses mean the same as one with all the patterns (matching has
            // no uniqueness between patterns here), and as one they go through the same join
            // enumeration instead of being joined in the order they were written.
            const auto plain = [](const BoundMatch& m) { return !m.optional && !m.hint && !m.systemRange; };
            auto* previous = part.reading.empty() ? nullptr : std::get_if<BoundMatch>(&part.reading.back());
            if (previous && plain(*previous) && plain(match)) {
                for (auto& n : match.graph.nodes) {
                    if (!previous->graph.contains(n.get())) {
                        previous->graph.nodes.push_back(std::move(n));
                    }
                }
                for (auto& r : match.graph.rels) {
                    previous->graph.rels.push_back(std::move(r));
                }
                for (auto& e : match.predicates) {
                    previous->predicates.push_back(std::move(e));
                }
            } else {
                part.reading.emplace_back(std::move(match));
            }
            break;
        }
        case CK::UNWIND:
            part.reading.emplace_back(bindUnwind(*clause->as<parser::UnwindClause>().list, clause->as<parser::UnwindClause>().alias, scope));
            break;
        case CK::CALL:
            part.reading.emplace_back(bindCall(clause->as<parser::CallClause>(), scope));
            break;
        case CK::CALL_SUBQUERY:
            part.reading.emplace_back(bindSubqueryCall(clause->as<parser::SubqueryCallClause>(), scope));
            break;
        case CK::WITH: {
            const auto& w = clause->as<parser::WithClause>();
            part.projection = bindProjection(w.body, w.where.get(), scope, false);
            bound.parts.push_back(std::move(part));
            part = QueryPart{};
            break;
        }
        case CK::RETURN: {
            const auto& r = clause->as<parser::ReturnClause>();
            // temporal hook: SEQUENCED adds _valid (TQ-07, TQ-08).
            auto sequenced = single.sequenced ? bindSequencedRows(*single.sequenced, bound, part, scope) : nullptr;
            part.projection = bindProjection(r.body, nullptr, scope, true, sequenced.get());
            if (sequenced) {
                finishSequenced(sequenced, part.projection);
            }
            bound.parts.push_back(std::move(part));
            part = QueryPart{};
            ended = true;
            break;
        }
        case CK::LOAD_FROM:
            part.reading.push_back(bindLoadFrom(clause->as<parser::LoadFromClause>(), scope));
            break;
        case CK::CREATE:
        case CK::SET:
        case CK::DELETE:
        case CK::MERGE:
        case CK::REMOVE:
        case CK::FOREACH:
            part.updates.push_back(bindUpdate(*clause, scope));
            break;
        default:
            throw NotImplementedException("This clause is not supported.");
        }
    }
    if (!ended && !part.updates.empty()) {
        // A query ending with an updating clause returns nothing.
        part.projection.isReturn = true;
        bound.parts.push_back(std::move(part));
        ended = true;
    }
    const auto* lastCall = !ended && !part.reading.empty() ? std::get_if<BoundSubqueryCall>(&part.reading.back()) : nullptr;
    if (lastCall) {
        // A query ending with CALL { } returns what the subquery returns, as with a table function.
        BoundProjection proj;
        proj.isReturn = true;
        for (size_t i = 0; i < lastCall->outputs.size(); i++) {
            const auto& output = lastCall->outputs[i];
            ProjectionItem item;
            item.expr = expr::column(0, output.type, output.column);
            item.column = newColumn();
            item.alias = lastCall->subquery->body.names[i];
            proj.items.push_back(std::move(item));
        }
        part.projection = std::move(proj);
        bound.parts.push_back(std::move(part));
        ended = true;
    }
    if (!ended) {
        // A query ending with CALL returns what the call yields.
        if (part.reading.empty() || !std::holds_alternative<BoundCall>(part.reading.back())) {
            throw BinderException("Query must conclude with a RETURN clause.");
        }
        const auto& call = std::get<BoundCall>(part.reading.back());
        BoundProjection proj;
        proj.isReturn = true;
        for (const auto& [out, col] : call.columns) {
            const auto& s = call.function.schema;
            ProjectionItem item;
            item.expr = expr::column(0, s.types[s.require(out)], col);
            for (const auto& n : call.nodes) {
                if (n->idColumn() == col) {
                    Entry e;
                    e.kind = Entry::Kind::NODE;
                    e.node = n;
                    item.expr = variableValue(e);
                }
            }
            item.column = newColumn();
            item.alias = out;
            proj.items.push_back(std::move(item));
        }
        part.projection = std::move(proj);
        bound.parts.push_back(std::move(part));
    }
    return bound;
}

BoundMatch Binder::bindMatch(const parser::MatchClause& match, Scope& scope) {
    BoundMatch bound;
    bound.optional = match.optional;
    for (const auto& p : match.patterns) {
        bindPattern(p, scope, bound.graph, bound.predicates);
    }
    if (match.hint) {
        // PL-30: the planner follows the hint's join order.
        std::function<std::shared_ptr<BoundJoinHint>(const parser::JoinHint&)> convert =
            [&](const parser::JoinHint& h) {
                auto b = std::make_shared<BoundJoinHint>();
                if (h.isLeaf()) {
                    const auto* e = scope.find(h.variable);
                    if (!e || (e->kind != Entry::Kind::NODE && e->kind != Entry::Kind::REL)) {
                        throw BinderException("Cannot bind " + h.variable + " to a node or relationship pattern");
                    }
                    b->node = e->node;
                    b->rel = e->rel;
                    return b;
                }
                for (const auto& c : h.children) {
                    b->children.push_back(convert(*c));
                }
                return b;
            };
        bound.hint = convert(*match.hint);
        // PL-30: the hint names every variable of the pattern.
        std::vector<std::string> named;
        std::function<void(const BoundJoinHint&)> collect = [&](const BoundJoinHint& h) {
            if (h.node) {
                named.push_back(h.node->id);
            }
            if (h.rel) {
                named.push_back(h.rel->id);
            }
            for (const auto& c : h.children) {
                collect(*c);
            }
        };
        collect(*bound.hint);
        auto check = [&](const std::string& name, const std::string& id) {
            if (name.empty()) {
                throw BinderException("Cannot hint join order in a match pattern with an anonymous node or "
                                      "relationship.");
            }
            if (std::find(named.begin(), named.end(), id) == named.end()) {
                throw BinderException("Cannot find " + name + " in join hint.");
            }
        };
        for (const auto& n : bound.graph.nodes) {
            check(n->name, n->id);
        }
        for (const auto& r : bound.graph.rels) {
            check(r->name, r->id);
        }
    }
    if (match.where) {
        auto where = bindExpr(*match.where, scope);
        if (containsAggregate(where)) {
            throw BinderException("Aggregates are not allowed in WHERE: " + where->toString() + ".");
        }
        where = expr::castIfNeeded(where, TypeID::BOOL);
        splitConjuncts(where, bound.predicates);
    }
    bindTemporalQualifiers(match.temporal, bound, scope); // temporal hook
    return bound;
}

std::shared_ptr<PathVariable> Binder::bindPattern(const parser::PatternElement& pattern, Scope& scope,
    QueryGraph& graph, std::vector<ExprPtr>& predicates) {
    if (!pattern.pathVariable.empty() && scope.find(pattern.pathVariable)) {
        throw BinderException("Variable " + pattern.pathVariable + " already exists.");
    }
    auto path = std::make_shared<PathVariable>();
    path->name = pattern.pathVariable;
    if (!pattern.pathVariable.empty()) {
        path->id = uniqueId(pattern.pathVariable, "_p");
    }
    auto left = bindNodePattern(pattern.nodes[0], scope, graph, predicates);
    path->nodes.push_back(left);
    for (size_t i = 0; i < pattern.rels.size(); i++) {
        auto right = bindNodePattern(pattern.nodes[i + 1], scope, graph, predicates);
        path->rels.push_back(bindRelPattern(pattern.rels[i], left, right, scope, graph, predicates));
        path->nodes.push_back(right);
        left = right;
    }
    if (!pattern.pathVariable.empty()) {
        Entry e;
        e.kind = Entry::Kind::PATH;
        e.path = path;
        scope.put(pattern.pathVariable, e);
    }
    return path;
}

std::vector<table_id_t> Binder::labelExprTables(const parser::LabelExpr& e, bool rels, std::vector<table_id_t>& named) const {
    std::vector<table_id_t> all;
    for (const auto* t : rels ? catalog_.relTables() : catalog_.nodeTables()) {
        all.push_back(t->id);
    }
    using K = parser::LabelExpr::Kind;
    auto has = [](const std::vector<table_id_t>& v, table_id_t t) { return std::find(v.begin(), v.end(), t) != v.end(); };
    switch (e.kind) {
    case K::WILDCARD: return all;
    case K::NAME: {
        const auto* t = catalog_.findTable(e.name);
        if (!t) {
            throw BinderException("Table " + e.name + " does not exist.");
        }
        if (rels ? !t->isRel() : !t->isNode()) {
            throw BinderException("Cannot bind " + t->name + (rels ? " as a relationship pattern label." : " as a node pattern label."));
        }
        named.push_back(t->id);
        return {t->id};
    }
    case K::NOT: {
        auto inner = labelExprTables(*e.children[0], rels, named);
        std::vector<table_id_t> out;
        for (auto t : all) {
            if (!has(inner, t)) {
                out.push_back(t);
            }
        }
        return out;
    }
    case K::AND:
    case K::OR: {
        std::vector<std::vector<table_id_t>> parts;
        for (const auto& c : e.children) {
            parts.push_back(labelExprTables(*c, rels, named));
        }
        std::vector<table_id_t> out;
        for (auto t : all) {
            const auto holds = [&](const std::vector<table_id_t>& p) { return has(p, t); };
            if (e.kind == K::AND ? std::all_of(parts.begin(), parts.end(), holds) : std::any_of(parts.begin(), parts.end(), holds)) {
                out.push_back(t);
            }
        }
        return out;
    }
    }
    return {};
}

std::shared_ptr<NodeVariable> Binder::bindNodePattern(const parser::NodePattern& node, Scope& scope,
    QueryGraph& graph, std::vector<ExprPtr>& predicates) {
    std::shared_ptr<NodeVariable> var;
    if (!node.variable.empty()) {
        if (const auto* e = scope.find(node.variable)) {
            if (e->kind != Entry::Kind::NODE) {
                throw BinderException(node.variable + " is not a node variable.");
            }
            var = e->node;
            // Labels written again for a bound node are a condition of this clause (S29): the rows of
            // the earlier clauses are what they were, so the variable keeps its tables. A LIMIT in
            // between or an enclosing query still sees those rows.
            std::vector<table_id_t> wanted;
            std::vector<table_id_t> named;
            const bool anyLabel = node.labels.empty() && !node.labelExpr;
            if (node.labelExpr) {
                wanted = labelExprTables(*node.labelExpr, false, named);
            }
            for (const auto& label : node.labels) {
                const auto* t = catalog_.findTable(label);
                if (!t) {
                    throw BinderException("Table " + label + " does not exist.");
                }
                if (!t->isNode()) {
                    throw BinderException("Cannot bind " + t->name + " as a node pattern label.");
                }
                wanted.push_back(t->id);
            }
            const bool holdsAlways = anyLabel || std::all_of(var->tables.begin(), var->tables.end(), [&](table_id_t t) {
                return std::find(wanted.begin(), wanted.end(), t) != wanted.end();
            });
            if (!holdsAlways && wanted.empty()) {
                predicates.push_back(expr::literal(Value(false)));
            } else if (!holdsAlways) {
                std::vector<ExprPtr> names;
                for (auto t : wanted) {
                    names.push_back(expr::literal(Value(catalog_.getTable(t).name)));
                }
                var->label = true;
                predicates.push_back(expr::in(expr::column(0, TypeID::STRING, var->labelColumn()), expr::list(std::move(names))));
            }
        }
    }
    if (!var) {
        var = std::make_shared<NodeVariable>();
        var->name = node.variable;
        var->id = uniqueId(node.variable, "_n");
        if (node.labelExpr) {
            // CY-93. No table can match (`A&B`): the variable keeps the tables named, so its properties
            // bind as usual, and there are no rows.
            std::vector<table_id_t> named;
            var->tables = labelExprTables(*node.labelExpr, false, named);
            if (var->tables.empty()) {
                var->tables = named;
                if (var->tables.empty()) {
                    for (const auto* t : catalog_.nodeTables()) {
                        var->tables.push_back(t->id);
                    }
                }
                std::sort(var->tables.begin(), var->tables.end());
                var->tables.erase(std::unique(var->tables.begin(), var->tables.end()), var->tables.end());
                predicates.push_back(expr::literal(Value(false)));
            }
        } else if (node.labels.empty()) {
            for (const auto* t : catalog_.nodeTables()) {
                var->tables.push_back(t->id);
            }
        } else {
            for (const auto& label : node.labels) {
                const auto* t = catalog_.findTable(label);
                if (!t) {
                    throw BinderException("Table " + label + " does not exist.");
                }
                if (!t->isNode()) {
                    throw BinderException("Cannot bind " + t->name + " as a node pattern label.");
                }
                if (std::find(var->tables.begin(), var->tables.end(), t->id) == var->tables.end()) {
                    var->tables.push_back(t->id);
                }
            }
        }
        if (!node.variable.empty()) {
            Entry e;
            e.kind = Entry::Kind::NODE;
            e.node = var;
            scope.put(node.variable, e);
        }
    }
    if (!graph.contains(var.get())) {
        graph.nodes.push_back(var);
    }
    for (const auto& entry : node.properties) {
        auto lhs = nodeProperty(*var, entry.key);
        auto rhs = bindExpr(*entry.value, scope);
        predicates.push_back(expr::comparison(CmpOp::EQ, lhs, rhs));
    }
    return var;
}

// A constant expression that is NULL because a NULL operand makes it so: NULL, NULL + 1.
static bool isNullConstant(const ExprPtr& e) {
    if (e->kind == ExprKind::LITERAL) {
        return e->value.isNull();
    }
    if (e->kind != ExprKind::FUNCTION || (e->function && (e->function->flags & FN_SPECIAL_NULLS))) {
        return false;
    }
    return std::any_of(e->children.begin(), e->children.end(), isNullConstant);
}

// CY-90: a rel variable of paths whose hops are the rows of the inner pattern, which is bound on its own:
// it reads no variable from outside. Its names mean lists of what the hops bound from here on.
std::shared_ptr<RelVariable> Binder::bindQuantifiedPattern(const parser::RelPattern& rel, std::shared_ptr<NodeVariable> left,
    std::shared_ptr<NodeVariable> right, Scope& scope, QueryGraph& graph) {
    const auto& q = *rel.quantified;
    const auto& spec = *rel.recursive;
    auto hop = std::make_shared<BoundMatch>();
    Scope inner = scope.emptyLike();
    auto innerPath = bindPattern(*q.pattern, inner, hop->graph, hop->predicates);
    const auto hopLeft = innerPath->nodes[0];
    const auto hopRight = innerPath->nodes[1];
    const auto hopRel = innerPath->rels[0];
    if (q.where) {
        auto where = bindExpr(*q.where, inner);
        if (containsAggregate(where)) {
            throw BinderException("Aggregates are not allowed in WHERE: " + where->toString() + ".");
        }
        splitConjuncts(expr::castIfNeeded(where, TypeID::BOOL), hop->predicates);
    }
    RecursiveInfo info;
    info.semantic = options_.defaultSemantic;
    info.lower = spec.lowerBound.value_or(1);
    info.upper = spec.upperBound.value_or(options_.maxVarLengthDepth);
    if (info.lower > info.upper) {
        throw BinderException("The lower bound of a quantified path pattern is greater than its upper bound.");
    }
    // The connections say which tables a hop goes between. What they cannot say: conditions, and which
    // way an undirected hop takes an edge when its ends differ.
    const bool sameEnds = hopLeft->tables == hopRight->tables;
    if (!hop->predicates.empty() || (hopRel->direction == Direction::BOTH && !sameEnds) || hopLeft == hopRight) {
        info.hop = hop;
    }
    info.hopRel = hopRel;
    info.hopLeft = hopLeft;
    auto var = std::make_shared<RelVariable>();
    var->id = uniqueId("", "_r");
    var->left = left;
    var->right = right;
    var->direction = hopRel->direction;
    var->connections = hopRel->connections;
    var->declaredTables = hopRel->declaredTables;
    var->recursive = std::move(info);
    // Without a zero-length path an anchor nobody labelled is where the hops start or end.
    if (var->recursive->lower > 0) {
        auto narrow = [&](const std::shared_ptr<NodeVariable>& anchor, bool isLeft) {
            if (!anchor->name.empty()) {
                return;
            }
            std::vector<table_id_t> ends;
            for (auto c : var->connections) {
                const auto* conn = catalog_.findRelTableOfConnection(c)->findConnection(c);
                std::vector<table_id_t> mine;
                if (var->direction != Direction::BACKWARD) {
                    mine.push_back(isLeft ? conn->src : conn->dst);
                }
                if (var->direction != Direction::FORWARD) {
                    mine.push_back(isLeft ? conn->dst : conn->src);
                }
                for (auto t : mine) {
                    if (std::find(anchor->tables.begin(), anchor->tables.end(), t) != anchor->tables.end() &&
                        std::find(ends.begin(), ends.end(), t) == ends.end()) {
                        ends.push_back(t);
                    }
                }
            }
            if (!ends.empty()) {
                anchor->tables = std::move(ends);
            }
        };
        narrow(left, true);
        narrow(right, false);
    }
    graph.rels.push_back(var);
    // One path value per quantified pattern, which the names read when they are used.
    auto path = std::make_shared<PathVariable>();
    path->id = uniqueId("", "_p");
    path->nodes = {left, right};
    path->rels = {var};
    auto group = [&](const std::string& name, Entry::Group which) {
        if (name.empty()) {
            return;
        }
        if (scope.find(name)) {
            throw BinderException("Variable " + name + " already exists: a variable of a quantified path pattern is a list of what its hops bind.");
        }
        Entry e;
        e.kind = Entry::Kind::GROUP;
        e.group = which;
        e.path = path;
        scope.put(name, e);
    };
    group(hopLeft->name, Entry::Group::LEFT_NODES);
    group(hopRight->name, Entry::Group::RIGHT_NODES);
    group(hopRel->name, Entry::Group::RELS);
    return var;
}

std::shared_ptr<RelVariable> Binder::bindRelPattern(const parser::RelPattern& rel,
    std::shared_ptr<NodeVariable> left, std::shared_ptr<NodeVariable> right, Scope& scope,
    QueryGraph& graph, std::vector<ExprPtr>& predicates) {
    if (rel.quantified) {
        return bindQuantifiedPattern(rel, std::move(left), std::move(right), scope, graph);
    }
    if (!rel.variable.empty() && scope.find(rel.variable)) {
        throw BinderException("Bind relationship " + rel.variable +
                              " to relationship with same name is not supported.");
    }
    auto var = std::make_shared<RelVariable>();
    var->name = rel.variable;
    var->id = uniqueId(rel.variable, "_r");
    var->left = left;
    var->right = right;
    switch (rel.direction) {
    case parser::RelDirection::RIGHT: var->direction = Direction::FORWARD; break;
    case parser::RelDirection::LEFT: var->direction = Direction::BACKWARD; break;
    case parser::RelDirection::BOTH: var->direction = Direction::BOTH; break;
    }
    std::vector<const catalog::TableEntry*> tables;
    if (rel.typeExpr) {
        // CY-93. No type can match: no connections, and the properties of the types named still bind.
        std::vector<table_id_t> named;
        auto ids = labelExprTables(*rel.typeExpr, true, named);
        for (auto t : ids) {
            tables.push_back(&catalog_.getTable(t));
        }
        if (tables.empty()) {
            for (auto t : named) {
                var->declaredTables.push_back(&catalog_.getTable(t));
            }
        }
    } else if (rel.types.empty()) {
        tables = catalog_.relTables();
    } else {
        for (const auto& type : rel.types) {
            const auto* t = catalog_.findTable(type);
            if (!t) {
                throw BinderException("Table " + type + " does not exist.");
            }
            if (!t->isRel()) {
                throw BinderException("Cannot bind " + t->name + " as a relationship pattern label.");
            }
            if (std::find(tables.begin(), tables.end(), t) == tables.end()) {
                tables.push_back(t);
            }
        }
    }
    auto in = [](const std::vector<table_id_t>& v, table_id_t t) {
        return std::find(v.begin(), v.end(), t) != v.end();
    };
    if (!tables.empty() || !rel.typeExpr) {
        var->declaredTables = tables;
    }
    for (const auto* t : tables) {
        for (const auto& c : t->connections) {
            if (rel.recursive) {
                // Intermediate hops may pass through any table of these rels; the end nodes'
                // labels only restrict where paths start and end.
                var->connections.push_back(c.id);
                continue;
            }
            bool forward = in(left->tables, c.src) && in(right->tables, c.dst);
            bool backward = in(left->tables, c.dst) && in(right->tables, c.src);
            bool ok = var->direction == Direction::FORWARD    ? forward
                      : var->direction == Direction::BACKWARD ? backward
                                                              : (forward || backward);
            if (ok) {
                var->connections.push_back(c.id);
            }
        }
    }
    if (rel.recursive) {
        const auto& r = *rel.recursive;
        RecursiveInfo info;
        if (r.temporal) {
            info.temporal = bindTemporalPath(*r.temporal, *var, scope); // temporal hook
        }
        info.kind = static_cast<PathKind>(r.kind);
        switch (r.semantic) {
        case parser::PathSemantic::DEFAULT: info.semantic = options_.defaultSemantic; break;
        case parser::PathSemantic::WALK: info.semantic = PathSemantic::WALK; break;
        case parser::PathSemantic::TRAIL: info.semantic = PathSemantic::TRAIL; break;
        case parser::PathSemantic::ACYCLIC: info.semantic = PathSemantic::ACYCLIC; break;
        }
        info.lower = r.lowerBound.value_or(1);
        // guide/07 CY-05: the setting is only the bound of a pattern that omits one.
        info.upper = r.upperBound.value_or(options_.maxVarLengthDepth);
        if (info.lower > info.upper) {
            throw BinderException("Lower bound of rel " + rel.variable +
                                  " is greater than upperBound.");
        }
        if ((info.kind == PathKind::SHORTEST || info.kind == PathKind::ALL_SHORTEST) && info.lower != 1) {
            throw BinderException("Lower bound of shortest/all_shortest path must be 1.");
        }
        info.weightProperty = r.weightProperty;
        if (r.where || !rel.properties.empty()) {
            // (r, n | WHERE p): p's conjuncts over n filter intermediate nodes, over r every rel.
            // [:T* {key: value}] is the same as a condition on r.
            Scope inner;
            auto nodeVar = std::make_shared<NodeVariable>();
            nodeVar->name = r.nodeVariable;
            nodeVar->id = uniqueId(r.nodeVariable, "_n");
            for (auto c : var->connections) {
                const auto* conn = catalog_.findRelTableOfConnection(c)->findConnection(c);
                for (auto t : {conn->src, conn->dst}) {
                    if (std::find(nodeVar->tables.begin(), nodeVar->tables.end(), t) == nodeVar->tables.end()) {
                        nodeVar->tables.push_back(t);
                    }
                }
            }
            auto relVar = std::make_shared<RelVariable>();
            relVar->name = r.relVariable;
            relVar->id = uniqueId(r.relVariable, "_r");
            relVar->connections = var->connections;
            if (!r.nodeVariable.empty()) {
                Entry e;
                e.kind = Entry::Kind::NODE;
                e.node = nodeVar;
                inner.put(r.nodeVariable, e);
            }
            if (!r.relVariable.empty()) {
                Entry e;
                e.kind = Entry::Kind::REL;
                e.rel = relVar;
                inner.put(r.relVariable, e);
            }
            auto addConjuncts = [&](const ExprPtr& where) {
                for (auto& c : conjuncts(where)) {
                    bool onNode = false, onRel = false;
                    visit(c, [&](const ExprPtr& x) {
                        if (x->kind == ExprKind::COLUMN) {
                            onNode |= x->name.rfind(nodeVar->id + ".", 0) == 0;
                            onRel |= x->name.rfind(relVar->id + ".", 0) == 0;
                        }
                        onNode |= x->kind == ExprKind::SUBQUERY; // a subquery matches from the node
                    });
                    if (onNode && onRel) {
                        throw BinderException("A recursive pattern predicate must read either the "
                                              "relationship or the node, not both.");
                    }
                    // A condition on neither holds or fails for every hop.
                    auto& target = onNode ? info.nodePredicate : info.relPredicate;
                    target = target ? expr::andOf(target, c) : c;
                }
            };
            if (r.where) {
                auto bound = bindExpr(*r.where, inner);
                // WHERE NULL + 1: no type says BOOL, but NULL never holds.
                addConjuncts(isNullConstant(bound) ? expr::literal(Value::null(TypeID::BOOL))
                                                   : expr::castIfNeeded(bound, TypeID::BOOL));
            }
            for (const auto& entry : rel.properties) {
                addConjuncts(expr::comparison(CmpOp::EQ, relProperty(*relVar, entry.key), bindExpr(*entry.value, scope)));
            }
            info.nodeVar = nodeVar;
            info.relVar = relVar;
        }
        if (r.hasProjection) {
            // (r, n | ... | {r.a, r.b}, {n.c}): what path values carry.
            auto names = [&](const std::vector<parser::ExprPtr>& items, const std::string& variable,
                             const std::vector<StructField>& fields) {
                std::vector<std::string> out;
                for (const auto& item : items) {
                    bool ok = item->kind == parser::ExprKind::PROPERTY;
                    if (ok) {
                        const auto& p = item->as<parser::PropertyExpr>();
                        ok = p.object->kind == parser::ExprKind::VARIABLE &&
                             catalog::Catalog::namesEqual(p.object->as<parser::VariableExpr>().name, variable);
                        if (ok && std::none_of(fields.begin(), fields.end(), [&](const StructField& f) {
                                return catalog::Catalog::namesEqual(f.name, p.name);
                            })) {
                            throw BinderException("Cannot find property " + p.name + " for " + variable + ".");
                        }
                        if (ok) {
                            out.push_back(p.name);
                        }
                    }
                    if (!ok) {
                        throw BinderException("A recursive projection lists properties of " + variable + ".");
                    }
                }
                return out;
            };
            var->recursive = info; // the field helpers read connections only
            info.relProjection = names(r.relProjection, r.relVariable, recursiveRelFields(catalog_, *var));
            info.nodeProjection = names(r.nodeProjection, r.nodeVariable, recursiveNodeFields(catalog_, *var));
        }
        var->recursive = std::move(info);
    }
    if (!rel.variable.empty()) {
        Entry e;
        e.kind = Entry::Kind::REL;
        e.rel = var;
        scope.put(rel.variable, e);
    }
    graph.rels.push_back(var);
    if (!rel.recursive) {
        for (const auto& entry : rel.properties) {
            auto lhs = relProperty(*var, entry.key);
            auto rhs = bindExpr(*entry.value, scope);
            predicates.push_back(expr::comparison(CmpOp::EQ, lhs, rhs));
        }
    }
    return var;
}

BoundUpdate Binder::bindUpdate(const parser::Clause& clause, Scope& scope) {
    using CK = parser::ClauseKind;
    switch (clause.kind) {
    case CK::CREATE: return bindCreate(clause.as<parser::CreateClause>(), scope);
    case CK::SET: return bindSet(clause.as<parser::SetClause>(), scope);
    case CK::DELETE: return bindDelete(clause.as<parser::DeleteClause>(), scope);
    case CK::MERGE: return bindMerge(clause.as<parser::MergeClause>(), scope);
    case CK::REMOVE: return bindRemove(clause.as<parser::RemoveClause>(), scope);
    case CK::FOREACH: return bindForeach(clause.as<parser::ForeachClause>(), scope);
    default: throw InternalException("not an updating clause");
    }
}

// CY-92. What the clauses bind stays inside: they work on their own copy of the scope.
std::shared_ptr<const BoundForeach> Binder::bindForeach(const parser::ForeachClause& foreach, const Scope& scope) {
    auto bound = std::make_shared<BoundForeach>();
    Scope inner = scope;
    bound->unwind = bindUnwind(*foreach.list, foreach.variable, inner, true);
    for (const auto& clause : foreach.clauses) {
        bound->updates.push_back(bindUpdate(*clause, inner));
    }
    return bound;
}

BoundUnwind Binder::bindUnwind(const parser::Expr& list, const std::string& alias, Scope& scope, bool relsAreVariables) {
    BoundUnwind bound;
    bound.list = bindExpr(list, scope);
    auto id = bound.list->type.id();
    const bool untypedParameter = id == TypeID::ANY && bound.list->kind == ExprKind::PARAMETER;
    if (untypedParameter && options_.preparing) {
        // CT-2: prepare() does not know the parameter's type yet; execution binds again with the value's
        // type. Until then the elements are ANY, as a bare parameter is (not INT64: `timestamp(x)` of a
        // list of strings would fail to prepare).
        bound.list = expr::parameter(bound.list->name, LogicalType::list(TypeID::ANY));
        id = TypeID::LIST;
    } else if (id == TypeID::ANY) {
        // UNWIND NULL / an untyped parameter: a list of ANY.
        bound.list = expr::castIfNeeded(bound.list, LogicalType::list(TypeID::INT64));
        id = TypeID::LIST;
    }
    if (id != TypeID::LIST && id != TypeID::ARRAY) {
        throw BinderException("UNWIND expects a list, got " + bound.list->type.toString() + ".");
    }
    bound.elementType = bound.list->type.childType();
    bound.column = newColumn();
    if (scope.find(alias)) {
        throw BinderException("Variable " + alias + " already exists.");
    }
    Entry e;
    e.kind = Entry::Kind::VALUE;
    e.value = expr::column(0, bound.elementType, bound.column);
    if (bound.elementType.id() == TypeID::NODE) {
        auto var = std::make_shared<NodeVariable>();
        var->name = alias;
        var->id = uniqueId(alias, "_n");
        for (const auto* t : catalog_.nodeTables()) {
            var->tables.push_back(t->id);
        }
        bound.nodeVar = var;
        e.kind = Entry::Kind::NODE;
        e.node = var;
    } else if (bound.elementType.id() == TypeID::REL && relsAreVariables) {
        auto var = std::make_shared<RelVariable>();
        var->name = alias;
        var->id = uniqueId(alias, "_r");
        var->declaredTables = catalog_.relTables();
        for (const auto* t : catalog_.relTables()) {
            for (const auto& c : t->connections) {
                var->connections.push_back(c.id);
            }
        }
        bound.relVar = var;
        e.kind = Entry::Kind::REL;
        e.rel = var;
    }
    scope.put(alias, e);
    return bound;
}

processor::BoundTableFunction Binder::bindTableFunction(const parser::FunctionCallExpr& f, Scope& scope) {
    const auto* function = processor::findTableFunction(f.name);
    if (!function) {
        throw CatalogException("function " + f.name + " does not exist.");
    }
    if (f.args.size() < function->minArgs || f.args.size() > function->maxArgs) {
        throw BinderException("Function " + function->name + " expects between " +
                              std::to_string(function->minArgs) + " and " +
                              std::to_string(function->maxArgs) + " arguments, got " +
                              std::to_string(f.args.size()) + ".");
    }
    std::vector<Value> args;
    bool deferred = false;
    for (const auto& a : f.args) {
        // temporal hook: a parameter not known yet (PREPARE) is bound again at execution.
        bool unknownParameter = false;
        visit(bindExpr(*a, scope), [&](const ExprPtr& n) {
            unknownParameter |= n->kind == ExprKind::PARAMETER && !options_.parameterValues.count(n->name);
        });
        deferred |= unknownParameter;
        args.push_back(unknownParameter ? Value() : constantValue(*a, scope, "table function argument"));
    }
    auto ctx = options_.tableFunctions;
    ctx.catalog = &catalog_;
    ctx.argNames = f.argNames; // temporal hook: named table-function arguments
    if (deferred && options_.batchParameters && !function->bindBatch) {
        // ARCH-R4: no batch form, so this binding could only fail at run time. Failing here, before planning,
        // lets the connection remember the statement as unbatchable: later batches go set by set at once.
        throw NotImplementedException(function->name + " has no batch form: the batch runs set by set.");
    }
    if (deferred && options_.batchParameters) {
        // aiwork hook: one binding for every parameter set of the batch. Anything that fails here (a set
        // without the parameter, a value the function rejects) leaves the batch to run set by set, where
        // each set gets its own error.
        struct Restore {
            std::map<std::string, Value>& slot;
            std::map<std::string, Value> saved;
            bool used;
            bool& usedSlot;
            ~Restore() {
                slot = std::move(saved);
                usedSlot = used;
            }
        } restore{options_.parameterValues, options_.parameterValues, usedParameterValues_, usedParameterValues_};
        try {
            std::vector<bool> reads;
            for (const auto& a : f.args) {
                bool parameter = false;
                visit(bindExpr(*a, scope), [&](const ExprPtr& n) { parameter |= n->kind == ExprKind::PARAMETER; });
                reads.push_back(parameter);
            }
            std::vector<std::vector<Value>> sets;
            sets.reserve(options_.batchParameters->size());
            for (const auto& set : *options_.batchParameters) {
                options_.parameterValues = std::map<std::string, Value>(set.begin(), set.end());
                std::vector<Value> values;
                for (size_t i = 0; i < f.args.size(); i++) {
                    values.push_back(reads[i] || sets.empty() ? constantValue(*f.args[i], scope, "table function argument")
                                                              : sets.front()[i]);
                }
                sets.push_back(std::move(values));
            }
            ctx.deferred = false;
            if (auto batched = function->bindBatch(sets, ctx)) {
                batched->perQuery = true;
                restore.used = true; // OPS-05: the binding holds the batch's values
                return std::move(*batched);
            }
        } catch (const Exception&) {
        }
    }
    ctx.deferred = deferred;
    auto bound = function->bind(args, ctx);
    if (deferred) {
        // Bound for its schema only: the parameters were passed as NULL, which a function reads as "not
        // given" (no seeds, the option's default). Such a plan must not run: execute() binds again with
        // the values, and a batch (executeBatch runs the prepared plan) fails here and runs set by set,
        // each bound with its values. Without this the batch answered for the defaults (review 3, B-W1).
        bound.hostRows = nullptr;
        bound.produce = [name = function->name](processor::ExecContext&) -> Chunk {
            throw InternalException(name + ": executed without its parameters");
        };
    }
    return bound;
}

BoundCall Binder::bindCall(const parser::CallClause& call, Scope& scope) {
    const auto& f = *call.function;
    BoundCall bound;
    bound.function = bindTableFunction(f, scope);
    const auto* function = processor::findTableFunction(f.name);
    const auto& schema = bound.function.schema;
    std::vector<std::pair<std::string, std::string>> picked; // function column, query name
    if (call.yield.empty()) {
        for (const auto& n : schema.names) {
            picked.emplace_back(n, n);
        }
    } else {
        // CY-21: every output column must be listed, under its own name (temporal functions may
        // leave some out, guide/01 section 11).
        for (const auto& y : call.yield) {
            if (!schema.contains(y.name)) {
                throw BinderException("Cannot find column " + y.name + " in the output of " +
                                      function->name + ".");
            }
            const auto& name = y.alias.empty() ? y.name : y.alias;
            for (const auto& [_, seen] : picked) {
                if (catalog::Catalog::namesEqual(seen, name)) {
                    throw BinderException("Variable " + name + " already exists.");
                }
            }
            picked.emplace_back(y.name, name);
        }
        if (!bound.function.partialYield && call.yield.size() != schema.size()) {
            throw BinderException("Output variables must all appear in the YIELD clause of " +
                                  function->name + ".");
        }
    }
    for (const auto& [out, name] : picked) {
        if (scope.find(name)) {
            throw BinderException("Variable " + name + " already exists.");
        }
        if (auto nc = bound.function.nodeColumns.find(out); nc != bound.function.nodeColumns.end()) {
            // A node column: the name is a node variable over the given tables.
            auto var = std::make_shared<NodeVariable>();
            var->name = name;
            var->id = uniqueId(name, "_n");
            var->tables = nc->second;
            bound.columns.emplace_back(out, var->idColumn());
            bound.nodes.push_back(var);
            Entry e;
            e.kind = Entry::Kind::NODE;
            e.node = var;
            scope.put(name, e);
            continue;
        }
        auto col = newColumn();
        bound.columns.emplace_back(out, col);
        Entry e;
        e.kind = Entry::Kind::VALUE;
        e.value = expr::column(0, schema.types[schema.require(out)], col);
        scope.put(name, e);
    }
    if (call.where) {
        auto where = expr::castIfNeeded(bindExpr(*call.where, scope), TypeID::BOOL);
        splitConjuncts(where, bound.predicates);
    }
    return bound;
}

// The type with every unresolved (ANY) part replaced by STRING: a bare NULL is a STRING NULL
// (as in the reference), also inside lists and structs.
static LogicalType concrete(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::ANY: return TypeID::STRING;
    case TypeID::LIST: return LogicalType::list(concrete(t.childType()));
    case TypeID::ARRAY: return LogicalType::array(concrete(t.childType()), t.arraySize());
    case TypeID::STRUCT: {
        std::vector<StructField> fields;
        for (const auto& f : t.fields()) {
            fields.emplace_back(f.name, concrete(*f.type));
        }
        return LogicalType::structOf(std::move(fields));
    }
    default: return t;
    }
}

static ExprPtr withConcreteType(const ExprPtr& e) {
    auto target = concrete(e->type);
    if (target == e->type) {
        return e;
    }
    if (e->kind == ExprKind::LITERAL && e->value.isNull()) {
        return expr::literal(Value::null(target));
    }
    // Struct and list constructors are rebuilt over NULLs typed STRING.
    auto rebuilt = rewrite(e, [](const ExprPtr& x) -> ExprPtr {
        if (x->kind == ExprKind::LITERAL && x->value.isNull() && x->type.id() == TypeID::ANY) {
            return expr::literal(Value::null(TypeID::STRING));
        }
        if (x->kind == ExprKind::STRUCT) {
            std::vector<std::string> names;
            for (const auto& f : x->type.fields()) {
                names.push_back(f.name);
            }
            return expr::structOf(std::move(names), x->children);
        }
        if (x->kind == ExprKind::LIST && !x->children.empty()) {
            return expr::list(x->children);
        }
        return x;
    });
    if (rebuilt->type == target) {
        return rebuilt;
    }
    try {
        return expr::castIfNeeded(e, target);
    } catch (const BinderException&) {
        return e;
    }
}

static Chunk copyOf(const Chunk& chunk) {
    Chunk copy;
    copy.table = std::make_unique<cudf::table>(chunk.table->view(), gpu::stream(), gpu::memoryResource());
    copy.names = chunk.names;
    copy.types = chunk.types;
    return copy;
}

processor::BoundTableFunction Binder::bindDataSource(const parser::DataSource& source, Scope& scope) {
    using Kind = parser::DataSourceKind;
    processor::BoundTableFunction f;
    switch (source.kind) {
    case Kind::FUNCTION: return bindTableFunction(*source.function, scope);
    case Kind::QUERY:
        throw BinderException("LOAD FROM subquery is not supported.");
    case Kind::VARIABLE:
    case Kind::PARAMETER: {
        if (options_.clientTables) {
            std::string key = source.name;
            std::transform(key.begin(), key.end(), key.begin(),
                [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            auto it = options_.clientTables->find(key);
            if (it != options_.clientTables->end()) {
                auto table = it->second;
                f.name = "client table " + source.name;
                f.schema = processor::schemaOf(*table);
                f.estimatedRows = static_cast<double>(table->numRows());
                f.produce = [table](processor::ExecContext&) { return copyOf(*table); };
                return f;
            }
        }
        if (source.kind == Kind::PARAMETER) {
            throw BinderException("No client table is registered as $" + source.name + ".");
        }
        if (source.name.find('.') == std::string::npos && extension::defaultAttached().empty()) {
            throw BinderException("Variable " + source.name + " is not a registered client table or "
                                  "a table of an attached database.");
        }
        auto [database, table] = extension::resolveAttachedTable(source.name);
        f.name = "attached table " + source.name;
        f.schema = database->tableSchema(table);
        f.produce = [database = database, table = table, schema = f.schema](processor::ExecContext&) {
            auto chunk = database->scan(table);
            chunk.names = schema.names;
            chunk.types = schema.types;
            return chunk;
        };
        return f;
    }
    case Kind::FILES: break;
    }
    throw InternalException("not a table source");
}

BoundReading Binder::bindLoadFrom(const parser::LoadFromClause& load, Scope& scope) {
    if (auto cte = bindCteRead(load, scope)) {
        return std::move(*cte);
    }
    if (load.source.kind != parser::DataSourceKind::FILES) {
        if (!load.headers.empty() || !load.options.empty()) {
            throw BinderException("WITH HEADERS and options apply to LOAD FROM files only.");
        }
        BoundCall call;
        call.function = bindDataSource(load.source, scope);
        const auto& schema = call.function.schema;
        for (size_t i = 0; i < schema.size(); i++) {
            auto col = newColumn();
            call.columns.emplace_back(schema.names[i], col);
            Entry e;
            e.value = expr::column(0, schema.types[i], col);
            scope.put(schema.names[i], e);
        }
        if (load.where) {
            auto w = expr::castIfNeeded(bindExpr(*load.where, scope), TypeID::BOOL);
            splitConjuncts(w, call.predicates);
        }
        return call;
    }
    BoundLoadFrom bound;
    Scope empty;
    for (const auto& o : load.options) {
        bound.options.emplace_back(o.name, constantValue(*o.value, empty, "LOAD option"));
    }
    for (const auto& p : load.source.paths) {
        for (const auto& pattern : resolvePatterns(p)) {
            checkFileType(pattern, bound.options);
            for (auto& f : storage::expandFilePattern(pattern)) {
                bound.files.push_back(std::move(f));
            }
        }
    }
    // NPY files: one column per file.
    auto namedFormat = [&]() -> std::string {
        for (const auto& [name, v] : bound.options) {
            std::string n = name;
            std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return std::tolower(c); });
            if (n == "file_format" || n == "format") {
                auto f = v.toString();
                std::transform(f.begin(), f.end(), f.begin(), [](unsigned char c) { return std::tolower(c); });
                return f;
            }
        }
        return "";
    }();
    const bool npy = namedFormat == "npy" ||
                     (namedFormat.empty() && storage::isNpyPath(bound.files.at(0)));
    if (npy) {
        BoundCall call;
        auto files = bound.files;
        auto& f = call.function;
        f.name = "READ_NPY";
        // Files of one LOAD are columns of one table.
        for (size_t i = 0; i < files.size(); i++) {
            f.schema.add("column" + std::to_string(i), storage::readNpyHeader(files[i]).columnType());
        }
        f.produce = [files](processor::ExecContext&) { return storage::readNpyColumns(files); };
        // WITH HEADERS names and types the columns.
        std::vector<LogicalType> given;
        if (!load.headers.empty()) {
            if (load.headers.size() != f.schema.size()) {
                throw BinderException("WITH HEADERS lists " + std::to_string(load.headers.size()) +
                                      " columns, the file has " + std::to_string(f.schema.size()) + ".");
            }
            auto produce = f.produce;
            processor::Schema renamed;
            for (const auto& h : load.headers) {
                renamed.add(h.name, bindType(h.type));
            }
            f.produce = [produce, renamed](processor::ExecContext& ctx) {
                auto chunk = produce(ctx);
                auto columns = chunk.table->release();
                for (size_t i = 0; i < columns.size(); i++) {
                    columns[i] = storage::convertColumn(columns[i]->view(), renamed.types[i]);
                }
                return processor::makeChunk(std::make_unique<cudf::table>(std::move(columns)), renamed);
            };
            f.schema = renamed;
        }
        const auto& schema = f.schema;
        for (size_t i = 0; i < schema.size(); i++) {
            auto col = newColumn();
            call.columns.emplace_back(schema.names[i], col);
            Entry e;
            e.value = expr::column(0, schema.types[i], col);
            scope.put(schema.names[i], e);
        }
        if (load.where) {
            auto w = expr::castIfNeeded(bindExpr(*load.where, scope), TypeID::BOOL);
            splitConjuncts(w, call.predicates);
        }
        return call;
    }
    if (!load.headers.empty()) {
        for (const auto& h : load.headers) {
            bound.fileNames.push_back(h.name);
            bound.types.push_back(bindType(h.type));
        }
        // A Parquet file's columns have their own types: WITH HEADERS must say the same.
        if (storage::formatOf(bound.files.at(0), processor::readOptions(bound.options).format) ==
            storage::FileFormat::PARQUET) {
            auto schema = storage::sniffFile(bound.files.at(0), processor::readOptions(bound.options));
            if (schema.types.size() != bound.types.size()) {
                throw BinderException("WITH HEADERS lists " + std::to_string(bound.types.size()) +
                                      " columns, the file has " + std::to_string(schema.types.size()) + ".");
            }
            for (size_t i = 0; i < schema.types.size(); i++) {
                // Names in nested types compare without case.
                if (schema.types[i] != bound.types[i] &&
                    !catalog::Catalog::namesEqual(schema.types[i].toString(), bound.types[i].toString())) {
                    throw BinderException(schema.names[i] + " has data type " + schema.types[i].toString() + " but " +
                                          bound.types[i].toString() + " was expected.");
                }
            }
        }
    } else {
        auto schema = storage::sniffFile(bound.files.at(0), processor::readOptions(bound.options));
        // A header cell may say its type: `name:TYPE`.
        for (size_t i = 0; i < schema.names.size(); i++) {
            auto colon = schema.names[i].find(':');
            if (colon != std::string::npos && colon > 0 && colon + 1 < schema.names[i].size()) {
                parser::TypeName typeName;
                typeName.kind = parser::TypeName::Kind::NAMED;
                typeName.name = schema.names[i].substr(colon + 1);
                schema.types[i] = bindType(typeName);
                schema.names[i] = schema.names[i].substr(0, colon);
            }
        }
        // Repeated names get a suffix: a, a_1, a_2.
        std::vector<std::string> taken;
        auto isTaken = [&](const std::string& n) {
            return std::any_of(taken.begin(), taken.end(),
                [&](const std::string& t) { return catalog::Catalog::namesEqual(t, n); });
        };
        for (auto& name : schema.names) {
            auto unique = name;
            for (int k = 1; isTaken(unique); k++) {
                unique = name + "_" + std::to_string(k);
            }
            name = unique;
            taken.push_back(unique);
        }
        bound.fileNames = schema.names;
        bound.types = schema.types;
    }
    for (size_t i = 0; i < bound.fileNames.size(); i++) {
        auto col = newColumn();
        bound.columns.push_back(col);
        Entry e;
        e.value = expr::column(0, bound.types[i], col);
        scope.put(bound.fileNames[i], e);
    }
    if (load.where) {
        auto w = expr::castIfNeeded(bindExpr(*load.where, scope), TypeID::BOOL);
        splitConjuncts(w, bound.predicates);
    }
    return bound;
}


// COST of a path with one weighted shortest path part; null when it has none, or several.
static ExprPtr pathCostColumn(const PathVariable& path) {
    ExprPtr cost;
    for (const auto& r : path.rels) {
        if (r->recursive && (r->recursive->kind == PathKind::WEIGHTED_SHORTEST ||
                                r->recursive->kind == PathKind::ALL_WEIGHTED_SHORTEST)) {
            if (cost) {
                return nullptr;
            }
            cost = expr::column(0, TypeID::DOUBLE, r->costColumn());
        }
    }
    return cost;
}

BoundProjection Binder::bindProjection(const parser::ProjectionBody& body, const parser::Expr* where,
    Scope& scope, bool isReturn, const SequencedInfo* sequenced) {
    BoundProjection bound;
    bound.isReturn = isReturn;
    bound.distinct = body.distinct;
    // CY-98: these names mean something in this projection only, also not in a subquery of it.
    struct RestoreWindows {
        const std::vector<parser::NamedWindow>*& slot;
        const std::vector<parser::NamedWindow>* saved;
        ~RestoreWindows() { slot = saved; }
    } restoreWindows{namedWindows_, namedWindows_};
    namedWindows_ = &body.windows;
    checkNamedWindows(scope);
    Scope next = scope.emptyLike();
    // Item texts, to resolve ORDER BY expressions written like an item.
    std::vector<std::string> itemTexts;
    auto addVariableItem = [&](const std::string& name, const Entry& entry,
                               const std::string& text) {
        ProjectionItem item;
        item.alias = name;
        if (!isReturn && entry.kind == Entry::Kind::NODE) {
            item.node = entry.node;
            item.expr = expr::column(0, TypeID::INTERNAL_ID, entry.node->idColumn());
            item.column = entry.node->idColumn();
        } else if (!isReturn && entry.kind == Entry::Kind::REL) {
            item.rel = entry.rel;
            item.expr = expr::column(0, TypeID::INTERNAL_ID, entry.rel->idColumn());
            item.column = entry.rel->idColumn();
        } else {
            item.expr = variableValue(entry);
            item.column = newColumn();
        }
        bound.items.push_back(item);
        itemTexts.push_back(text);
        Entry n = entry;
        if (entry.kind == Entry::Kind::VALUE) {
            n.value = expr::column(0, item.expr->type, item.column);
        } else if (!isReturn && (entry.kind == Entry::Kind::PATH || entry.kind == Entry::Kind::GROUP)) {
            // The path value is built here: the pattern's variables may not pass this projection,
            // so later clauses read the value's column (LENGTH, NODES and RELS work on the value).
            n = Entry{};
            n.value = expr::column(0, item.expr->type, item.column);
        }
        auto cost = entry.kind == Entry::Kind::PATH ? pathCostColumn(*entry.path) : entry.pathCost;
        if (!isReturn && cost) { // a hidden item: it is not in the path value
            ProjectionItem hidden;
            hidden.expr = cost;
            hidden.column = newColumn();
            n.pathCost = expr::column(0, TypeID::DOUBLE, hidden.column);
            bound.items.push_back(std::move(hidden));
            itemTexts.emplace_back();
        }
        next.put(name, n);
    };
    if (body.star) {
        for (const auto& [name, entry] : scope.entries) {
            if (!name.empty() && entry.depth == scope.depth) { // not the variables around a subquery
                addVariableItem(name, entry, name);
            }
        }
        if (bound.items.empty()) {
            throw BinderException("RETURN or WITH * is not allowed when there are no variables in scope.");
        }
    }
    for (const auto& item : body.items) {
        const auto& e = *item.expr;
        if (e.kind == parser::ExprKind::ALL_PROPERTIES) {
            const auto& obj = *e.as<parser::AllPropertiesExpr>().object;
            const Entry* entry = nullptr;
            std::string name;
            if (obj.kind == parser::ExprKind::VARIABLE) {
                name = obj.as<parser::VariableExpr>().name;
                entry = scope.find(name);
            }
            if (!entry || (entry->kind != Entry::Kind::NODE && entry->kind != Entry::Kind::REL)) {
                // x.* of a STRUCT value: one item per field.
                auto value = bindExpr(obj, scope);
                if (value->type.id() != TypeID::STRUCT) {
                    throw BinderException("Expected a node, relationship or struct before .*");
                }
                std::string text(statement_->sourceOf(obj));
                for (const auto& f : value->type.fields()) {
                    ProjectionItem pi;
                    pi.expr = expr::field(value, f.name);
                    pi.column = newColumn();
                    pi.alias = text + "." + f.name;
                    Entry n;
                    n.value = expr::column(0, pi.expr->type, pi.column);
                    next.put(pi.alias, n);
                    itemTexts.push_back(pi.alias);
                    bound.items.push_back(std::move(pi));
                }
                continue;
            }
            std::vector<std::string> props;
            auto collect = [&](const std::vector<table_id_t>& tables) {
                for (auto t : tables) {
                    for (const auto& p : catalog_.getTable(t).properties) {
                        if (std::none_of(props.begin(), props.end(),
                                [&](const std::string& x) { return catalog::Catalog::namesEqual(x, p.name); })) {
                            props.push_back(p.name);
                        }
                    }
                }
            };
            if (entry->kind == Entry::Kind::NODE) {
                collect(entry->node->tables);
            } else {
                std::vector<table_id_t> owners;
                for (auto c : entry->rel->connections) {
                    owners.push_back(catalog_.findRelTableOfConnection(c)->id);
                }
                collect(owners);
            }
            for (const auto& p : props) {
                ProjectionItem pi;
                pi.expr = entry->kind == Entry::Kind::NODE ? nodeProperty(*entry->node, p)
                                                           : relProperty(*entry->rel, p);
                pi.column = newColumn();
                pi.alias = name + "." + p;
                Entry n;
                n.value = expr::column(0, pi.expr->type, pi.column);
                next.put(pi.alias, n);
                itemTexts.push_back(pi.alias);
                bound.items.push_back(std::move(pi));
            }
            continue;
        }
        if (e.kind == parser::ExprKind::VARIABLE) {
            const auto& name = e.as<parser::VariableExpr>().name;
            const auto* entry = scope.find(name);
            if (!entry) {
                throw BinderException("Variable " + name + " is not in scope.");
            }
            addVariableItem(item.alias.empty() ? name : item.alias, *entry, item.text);
            continue;
        }
        if (!isReturn && item.alias.empty()) {
            throw BinderException("Expression in WITH must be aliased (use AS).");
        }
        ProjectionItem pi;
        {
            WindowsAllowed windows(windowProblem_);
            pi.expr = withConcreteType(bindExpr(e, scope));
        }
        pi.column = newColumn();
        pi.alias = item.alias.empty() ? item.text : item.alias;
        Entry n;
        n.value = expr::column(0, pi.expr->type, pi.column);
        next.put(pi.alias, n);
        itemTexts.push_back(item.text);
        bound.items.push_back(std::move(pi));
    }
    for (const auto& item : bound.items) {
        bound.aggregating |= containsAggregate(item.expr);
    }
    if (sequenced && std::none_of(bound.items.begin(), bound.items.end(),
                         [&](const ProjectionItem& i) { return isSequencedValid(*sequenced, i); })) {
        // _valid is always a result column, first unless the RETURN places it; ORDER BY can read it.
        ProjectionItem item;
        item.expr = expr::column(0, sequenced->validType, sequenced->inputColumn);
        item.column = newColumn();
        item.alias = "_valid";
        Entry n;
        n.value = expr::column(0, sequenced->validType, item.column);
        next.put("_valid", n);
        itemTexts.insert(itemTexts.begin(), "_valid");
        bound.items.insert(bound.items.begin(), std::move(item));
    }
    // Column names must be unique in a result and among the variables WITH passes on.
    for (size_t i = 0; i < bound.items.size(); i++) {
        for (size_t j = 0; j < i; j++) {
            if (bound.items[i].alias == bound.items[j].alias) {
                throw BinderException("Multiple result columns with the same name " +
                                      bound.items[i].alias + " are not supported.");
            }
        }
    }
    // The body of VALUE / COLLECT reads the variables around it after a WITH as well.
    for (const auto& [name, entry] : scope.entries) {
        const bool shadowed = std::any_of(next.entries.begin(), next.entries.end(), [&, &name = name](const auto& e) {
            return catalog::Catalog::namesEqual(e.first, name);
        });
        if (entry.depth < scope.depth && !shadowed) {
            next.keep(name, entry);
        }
    }
    // ORDER BY: an expression written like an item refers to that item; otherwise names resolve
    // to the items first and (without aggregation or DISTINCT) to the variables before the
    // projection. A coalesced SEQUENCED result is like DISTINCT: a row merges several input rows,
    // and a hidden column would keep them apart.
    const bool coalesced = sequenced && sequenced->coalesce;
    Scope orderScope = scope.emptyLike();
    if (!bound.aggregating && !bound.distinct && !coalesced) {
        orderScope = scope;
    }
    for (const auto& [name, entry] : next.entries) {
        orderScope.keep(name, entry);
    }
    for (const auto& s : body.orderBy) {
        std::string text(statement_->sourceOf(*s.expr));
        ExprPtr key;
        for (size_t i = 0; i < itemTexts.size(); i++) {
            if (itemTexts[i] == text) {
                const auto& item = bound.items[i];
                key = expr::column(0, item.expr->type, item.column);
                break;
            }
        }
        if (!key) {
            try {
                WindowsAllowed windows(windowProblem_);
                key = bindExpr(*s.expr, orderScope);
            } catch (const BinderException& e) {
                if (!coalesced) {
                    throw;
                }
                throw BinderException(std::string(e.what()) + " ORDER BY of a coalesced SEQUENCED query reads only "
                                                              "what its RETURN returns; return it, or use "
                                                              "SEQUENCED UNCOALESCED.");
            }
            if (containsAggregate(key) && !bound.aggregating) {
                throw BinderException("Order by expression " + text +
                                      " must be returned (aggregates in ORDER BY must appear in "
                                      "RETURN or WITH).");
            }
            if (containsWindow(key) && (bound.distinct || coalesced)) {
                throw BinderException("Order by expression " + text + " must be returned: a window function in ORDER BY "
                                      "of a DISTINCT or coalesced query reads rows the result no longer has.");
            }
        }
        bound.orderBy.push_back({key, !s.descending, nullsSortLargest(s.nulls, s.descending)});
    }
    for (const auto& item : bound.items) {
        bound.windowed |= item.expr && containsWindow(item.expr);
    }
    for (const auto& k : bound.orderBy) {
        bound.windowed |= containsWindow(k.expr);
    }
    Scope empty;
    auto bindCount = [&](const parser::ExprPtr& e, const char* what) -> ExprPtr {
        if (!e) {
            return nullptr;
        }
        auto x = bindExpr(*e, empty);
        if (x->kind != ExprKind::PARAMETER) {
            x = foldConstants(x);
            if (x->kind != ExprKind::LITERAL) {
                throw BinderException(std::string("The number of rows to ") + what +
                                      " must be a constant or a parameter.");
            }
        }
        return expr::castIfNeeded(x, TypeID::INT64);
    };
    bound.skip = bindCount(body.skip, "skip");
    bound.limit = bindCount(body.limit, "limit");
    scope = std::move(next);
    if (where) {
        auto w = expr::castIfNeeded(bindExpr(*where, scope), TypeID::BOOL);
        splitConjuncts(w, bound.where);
    }
    return bound;
}

bool Binder::waitsForParameter(const parser::Expr& e, const Scope& scope) {
    bool waits = false;
    if (options_.preparing) {
        visit(bindExpr(e, scope), [&](const ExprPtr& n) {
            waits |= n->kind == ExprKind::PARAMETER && !options_.parameterValues.count(n->name);
        });
    }
    return waits;
}

Value Binder::constantValue(const parser::Expr& e, const Scope& scope, const char* what) {
    auto x = bindExpr(e, scope);
    // KERN-E7: a bare parameter of its own type is its value. The general path below copies it three times
    // and evaluates it as a literal: 0.3 s for a list of 4096 query vectors of 384 numbers.
    if (x->kind == ExprKind::PARAMETER) {
        auto it = options_.parameterValues.find(x->name);
        if (it != options_.parameterValues.end() && !it->second.isNull() && it->second.type() == x->type) {
            usedParameterValues_ = true;
            return it->second;
        }
    }
    std::map<std::string, Value> known;
    bool ok = true;
    visit(x, [&](const ExprPtr& n) {
        if (n->kind == ExprKind::PARAMETER) {
            auto it = options_.parameterValues.find(n->name);
            if (it == options_.parameterValues.end()) {
                ok = false;
            } else {
                known.emplace(n->name, it->second);
            }
        } else if (n->kind == ExprKind::COLUMN || n->kind == ExprKind::AGGREGATE ||
                   n->kind == ExprKind::SUBQUERY) {
            ok = false;
        }
    });
    if (!ok) {
        throw BinderException(std::string("Expected a constant for the ") + what + ".");
    }
    usedParameterValues_ |= !known.empty();
    std::unordered_map<std::string, Value> params(known.begin(), known.end());
    EvalContext ctx;
    ctx.parameters = &params;
    // temporal hook: a constant may read NOW() (AS OF SYSTEM TIME NOW() - INTERVAL('1 day')).
    ctx.queryTimestamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    // Parameters become literals so that the expression is constant.
    auto folded = rewrite(x, [&](const ExprPtr& n) -> ExprPtr {
        if (n->kind == ExprKind::PARAMETER) {
            return expr::castIfNeeded(expr::literal(params.at(n->name)), n->type);
        }
        return n;
    });
    return evaluateConstant(*folded, ctx);
}

} // namespace creekdb::binder

namespace creekdb::binder {

// ---- updating clauses ------------------------------------------------------------------------

// CY-93: a label expression says what matches, not which table to write to.
static void requireListLabels(const std::vector<parser::PatternElement>& patterns, const char* clause) {
    for (const auto& p : patterns) {
        for (const auto& n : p.nodes) {
            if (n.labelExpr) {
                throw BinderException(std::string(clause) + " needs one label, not a label expression.");
            }
        }
        for (const auto& r : p.rels) {
            if (r.typeExpr) {
                throw BinderException(std::string(clause) + " needs one relationship type, not a label expression.");
            }
        }
    }
}

std::vector<std::pair<property_id_t, ExprPtr>> Binder::bindPropertyValues(
    const catalog::TableEntry& table, const std::vector<parser::MapEntry>& entries, const Scope& scope) {
    std::vector<std::pair<property_id_t, ExprPtr>> out;
    for (const auto& e : entries) {
        const auto* p = table.findProperty(e.key);
        if (!p) {
            throw BinderException("Cannot find property " + e.key + " for table " + table.name + ".");
        }
        out.emplace_back(p->id, expr::castIfNeeded(bindExpr(*e.value, scope), p->type));
    }
    return out;
}

// Properties not given whose DEFAULT is not a constant (e.g. NEXTVAL) get the default bound as their
// value (constant defaults are filled by storage).
void Binder::addDefaults(const catalog::TableEntry& table, std::vector<std::pair<property_id_t, ExprPtr>>& values) {
    for (const auto& p : table.properties) {
        bool given = std::any_of(values.begin(), values.end(), [&](const auto& v) { return v.first == p.id; });
        if (given || p.defaultExpression.empty() || !p.defaultValue.isNull() || p.serial) {
            continue;
        }
        values.emplace_back(p.id, bindDefault(p));
    }
}

// The defaults addDefaults would add to `given`, on their own: the simple MERGE forms match on the
// given properties and set these only on the rows they create (review W12).
std::vector<std::pair<property_id_t, ExprPtr>> Binder::createDefaults(const catalog::TableEntry& table,
    const std::vector<std::pair<property_id_t, ExprPtr>>& given) {
    auto all = given;
    addDefaults(table, all);
    return {all.begin() + static_cast<std::ptrdiff_t>(given.size()), all.end()};
}

BoundCreate Binder::bindCreate(const parser::CreateClause& create, Scope& scope) {
    BoundCreate bound;
    requireListLabels(create.patterns, "CREATE");
    // A node without a label takes it from the rel type next to it, when that type has one pair of
    // end tables (as the reference infers): CREATE (a)-[:T]->(b).
    std::map<const parser::NodePattern*, const catalog::TableEntry*> inferred;
    std::map<std::string, const catalog::TableEntry*> inferredByName;
    for (const auto& p : create.patterns) {
        for (size_t i = 0; i < p.rels.size(); i++) {
            const auto& r = p.rels[i];
            const auto* rt = r.types.size() == 1 ? catalog_.findTable(r.types[0]) : nullptr;
            if (!rt || !rt->isRel() || rt->connections.size() != 1 ||
                r.direction == parser::RelDirection::BOTH) {
                continue;
            }
            const auto& conn = rt->connections[0];
            const bool right = r.direction == parser::RelDirection::RIGHT;
            const auto* from = catalog_.findTable(right ? conn.src : conn.dst);
            const auto* to = catalog_.findTable(right ? conn.dst : conn.src);
            for (auto [node, table] : {std::pair(&p.nodes[i], from), std::pair(&p.nodes[i + 1], to)}) {
                if (node->labels.empty()) {
                    inferred.emplace(node, table);
                    if (!node->variable.empty()) {
                        inferredByName.emplace(node->variable, table);
                    }
                }
            }
        }
    }
    auto bindNode = [&](const parser::NodePattern& n) -> std::shared_ptr<NodeVariable> {
        if (!n.variable.empty()) {
            if (const auto* e = scope.find(n.variable)) {
                if (e->kind != Entry::Kind::NODE) {
                    throw BinderException(n.variable + " is not a node variable.");
                }
                // The label of the variable can be written again; new properties cannot.
                bool sameLabels = std::all_of(n.labels.begin(), n.labels.end(), [&](const std::string& label) {
                    const auto* t = catalog_.findTable(label);
                    return t && std::find(e->node->tables.begin(), e->node->tables.end(), t->id) != e->node->tables.end();
                });
                if (!sameLabels || !n.properties.empty()) {
                    throw BinderException("Variable " + n.variable + " already exists.");
                }
                return e->node;
            }
        }
        const catalog::TableEntry* t = nullptr;
        auto guess = inferred.find(&n);
        auto guessByName = n.variable.empty() ? inferredByName.end() : inferredByName.find(n.variable);
        if (n.labels.empty() && catalog_.nodeTables().size() == 1) {
            t = catalog_.nodeTables()[0]; // the only node table (as the reference infers)
        } else if (n.labels.empty() && guess != inferred.end()) {
            t = guess->second;
        } else if (n.labels.empty() && guessByName != inferredByName.end()) {
            t = guessByName->second;
        } else if (n.labels.size() != 1) {
            throw BinderException("Create node " + n.variable + " with multiple node labels or no "
                                                                "node label is not supported.");
        } else {
            t = catalog_.findTable(n.labels[0]);
        }
        if (!t || !t->isNode()) {
            throw BinderException("Table " + n.labels[0] + " does not exist.");
        }
        auto var = std::make_shared<NodeVariable>();
        var->name = n.variable;
        var->id = uniqueId(n.variable, "_n");
        var->tables = {t->id};
        BoundCreateNode cn;
        cn.var = var;
        cn.table = t->id;
        cn.properties = bindPropertyValues(*t, n.properties, scope);
        addDefaults(*t, cn.properties);
        for (auto keyColumn : t->keyColumns()) {
            const bool hasKey = std::any_of(cn.properties.begin(), cn.properties.end(),
                [&](const auto& p) { return p.first == keyColumn; });
            const auto& key = *t->findProperty(keyColumn);
            if (!hasKey && !key.serial) {
                throw BinderException("Create node " + (n.variable.empty() ? "" : n.variable + " ") +
                                      "expects primary key " + key.name + " as input.");
            }
        }
        bound.nodes.push_back(std::move(cn));
        if (!n.variable.empty()) {
            Entry e;
            e.kind = Entry::Kind::NODE;
            e.node = var;
            scope.put(n.variable, e);
        }
        return var;
    };
    for (const auto& p : create.patterns) {
        if (!p.pathVariable.empty()) {
            throw NotImplementedException("Named paths in CREATE are not supported.");
        }
        auto left = bindNode(p.nodes[0]);
        for (size_t i = 0; i < p.rels.size(); i++) {
            auto right = bindNode(p.nodes[i + 1]);
            const auto& r = p.rels[i];
            if (r.recursive) {
                throw BinderException("Cannot create a variable-length relationship.");
            }
            if (r.direction == parser::RelDirection::BOTH) {
                throw BinderException("Only directed relationships are allowed in CREATE.");
            }
            if (!r.variable.empty() && scope.find(r.variable)) {
                throw BinderException("Variable " + r.variable + " already exists.");
            }
            BoundCreateRel cr;
            cr.src = r.direction == parser::RelDirection::RIGHT ? left : right;
            cr.dst = r.direction == parser::RelDirection::RIGHT ? right : left;
            auto pairsOf = [&](const catalog::TableEntry& rt) {
                std::vector<table_id_t> pairs;
                for (const auto& c : rt.connections) {
                    bool srcOk = std::find(cr.src->tables.begin(), cr.src->tables.end(), c.src) != cr.src->tables.end();
                    bool dstOk = std::find(cr.dst->tables.begin(), cr.dst->tables.end(), c.dst) != cr.dst->tables.end();
                    if (srcOk && dstOk) {
                        pairs.push_back(c.id);
                    }
                }
                return pairs;
            };
            const catalog::TableEntry* t = nullptr;
            if (r.types.empty()) {
                // No type: the only rel table that connects the end nodes (as the reference infers).
                for (const auto* rt : catalog_.relTables()) {
                    if (!pairsOf(*rt).empty()) {
                        if (t) {
                            throw BinderException("Create rel " + r.variable +
                                                  " with multiple rel labels or no rel label is not supported.");
                        }
                        t = rt;
                    }
                }
                if (!t) {
                    throw BinderException("Create rel " + r.variable + ": no rel table connects its end nodes.");
                }
            } else if (r.types.size() != 1) {
                throw BinderException("Create rel " + r.variable +
                                      " with multiple rel labels or no rel label is not supported.");
            } else {
                t = catalog_.findTable(r.types[0]);
                if (!t || !t->isRel()) {
                    throw BinderException("Table " + r.types[0] + " does not exist.");
                }
            }
            cr.connections = pairsOf(*t);
            if (cr.connections.empty()) {
                throw BinderException("Table " + t->name + " has no connection between the tables of the "
                                                           "relationship's end nodes.");
            }
            const auto* conn = t->findConnection(cr.connections[0]);
            auto var = std::make_shared<RelVariable>();
            var->name = r.variable;
            var->id = uniqueId(r.variable, "_r");
            var->connections = {conn->id};
            var->left = left;
            var->right = right;
            var->direction = r.direction == parser::RelDirection::RIGHT ? Direction::FORWARD
                                                                        : Direction::BACKWARD;
            var->connections = cr.connections;
            cr.var = var;
            cr.connection = conn->id;
            cr.properties = bindPropertyValues(*t, r.properties, scope);
            addDefaults(*t, cr.properties);
            bound.rels.push_back(std::move(cr));
            if (!r.variable.empty()) {
                Entry e;
                e.kind = Entry::Kind::REL;
                e.rel = var;
                scope.put(r.variable, e);
            }
            left = right;
        }
    }
    if (bound.nodes.empty() && bound.rels.empty()) {
        throw BinderException("Cannot resolve any node or relationship to create.");
    }
    bindCreateValidTime(create, bound, scope); // tstorage hook (TU-01)
    return bound;
}

BoundSetProperty Binder::bindSetProperty(const Entry& entry, const std::string& variable,
    const std::string& property, ExprPtr value) {
    BoundSetProperty sp;
    auto col = entry.kind == Entry::Kind::NODE ? nodeProperty(*entry.node, property)
                                               : relProperty(*entry.rel, property);
    sp.column = col->name;
    if (entry.kind == Entry::Kind::NODE) {
        sp.node = entry.node;
        sp.perTable = entry.node->findProperty(sp.column)->perTable;
        for (size_t t = 0; t < sp.node->tables.size(); t++) {
            const auto& table = catalog_.getTable(sp.node->tables[t]);
            if (table.isPrimaryKeyColumn(sp.perTable[t])) {
                throw BinderException("Cannot set property " + property + " in table " + table.name +
                                      " because it is used as primary key.");
            }
        }
    } else {
        sp.rel = entry.rel;
        sp.perTable = entry.rel->findProperty(sp.column)->perTable;
    }
    (void)variable;
    sp.value = value ? expr::castIfNeeded(value, col->type) : expr::literal(Value::null(col->type));
    return sp;
}

const Binder::Entry& Binder::graphVariable(const std::string& name, const Scope& scope) const {
    const auto* entry = scope.find(name);
    if (!entry || (entry->kind != Entry::Kind::NODE && entry->kind != Entry::Kind::REL)) {
        throw BinderException("Variable " + name + " is not a node or relationship in scope.");
    }
    return *entry;
}

BoundSet Binder::bindSet(const parser::SetClause& set, Scope& scope) {
    BoundSet bound;
    bound.items = bindSetItems(set.items, scope);
    if (set.portion) { // temporal hook: FOR PORTION OF VALID TIME (TU-02)
        std::vector<const catalog::TableEntry*> tables;
        for (const auto& i : bound.items) {
            if (i.node) {
                for (auto t : i.node->tables) {
                    tables.push_back(&catalog_.getTable(t));
                }
            } else {
                for (auto c : i.rel->connections) {
                    tables.push_back(catalog_.findRelTableOfConnection(c));
                }
            }
        }
        bound.portion = bindPortion(*set.portion, tables, scope);
    }
    return bound;
}

std::vector<BoundSetProperty> Binder::bindSetItems(const std::vector<parser::SetItem>& setItems, Scope& scope) {
    struct {
        std::vector<BoundSetProperty> items;
    } bound;
    for (const auto& item : setItems) {
        switch (item.kind) {
        case parser::SetItemKind::PROPERTY: {
            const auto& target = item.target->as<parser::PropertyExpr>();
            if (target.object->kind != parser::ExprKind::VARIABLE) {
                throw BinderException("SET expects a node or relationship property.");
            }
            const auto& name = target.object->as<parser::VariableExpr>().name;
            const auto& entry = graphVariable(name, scope);
            bound.items.push_back(bindSetProperty(entry, name, target.name, bindExpr(*item.value, scope)));
            break;
        }
        case parser::SetItemKind::REPLACE_ALL:
        case parser::SetItemKind::MERGE_MAP: {
            // x = {map}: every property takes the map's value or NULL; x += {map}: only the map's.
            const auto& entry = graphVariable(item.variable, scope);
            auto value = bindExpr(*item.value, scope);
            if (value->type.id() != TypeID::STRUCT) {
                throw BinderException("SET " + item.variable + " expects a map of property values.");
            }
            std::vector<std::string> given;
            for (const auto& f : value->type.fields()) {
                given.push_back(f.name);
                bound.items.push_back(bindSetProperty(entry, item.variable, f.name, expr::field(value, f.name)));
            }
            if (item.kind == parser::SetItemKind::REPLACE_ALL) {
                std::vector<table_id_t> tables;
                if (entry.kind == Entry::Kind::NODE) {
                    tables = entry.node->tables;
                } else {
                    for (auto c : entry.rel->connections) {
                        tables.push_back(catalog_.findRelTableOfConnection(c)->id);
                    }
                }
                for (auto t : tables) {
                    const auto& table = catalog_.getTable(t);
                    for (const auto& p : table.properties) {
                        bool listed = std::any_of(given.begin(), given.end(),
                            [&](const std::string& g) { return catalog::Catalog::namesEqual(g, p.name); });
                        if (listed || table.isPrimaryKeyColumn(p.id)) {
                            continue;
                        }
                        given.push_back(p.name);
                        bound.items.push_back(bindSetProperty(entry, item.variable, p.name, nullptr));
                    }
                }
            }
            break;
        }
        case parser::SetItemKind::LABELS:
            throw BinderException("Cannot SET labels of " + item.variable +
                                  ": a node's label is its table.");
        }
    }
    return bound.items;
}

BoundSet Binder::bindRemove(const parser::RemoveClause& remove, Scope& scope) {
    BoundSet bound;
    for (const auto& item : remove.items) {
        if (item.kind == parser::RemoveItemKind::LABELS) {
            throw BinderException("Cannot REMOVE labels of " + item.variable +
                                  ": a node's label is its table.");
        }
        const auto& target = item.target->as<parser::PropertyExpr>();
        if (target.object->kind != parser::ExprKind::VARIABLE) {
            throw BinderException("REMOVE expects a node or relationship property.");
        }
        const auto& name = target.object->as<parser::VariableExpr>().name;
        bound.items.push_back(bindSetProperty(graphVariable(name, scope), name, target.name, nullptr));
    }
    return bound;
}

BoundDelete Binder::bindDelete(const parser::DeleteClause& del, Scope& scope) {
    BoundDelete bound;
    bound.detach = del.detach;
    for (const auto& t : del.targets) {
        if (t->kind != parser::ExprKind::VARIABLE) {
            throw BinderException("DELETE expects node or relationship variables.");
        }
        const auto& name = t->as<parser::VariableExpr>().name;
        const auto* entry = scope.find(name);
        if (!entry || (entry->kind != Entry::Kind::NODE && entry->kind != Entry::Kind::REL)) {
            throw BinderException("Variable " + name + " is not a node or relationship in scope.");
        }
        if (entry->kind == Entry::Kind::NODE) {
            bound.nodes.push_back(entry->node);
        } else {
            if (entry->rel->recursive) {
                throw BinderException("Cannot delete a variable-length relationship.");
            }
            if (entry->rel->direction == Direction::BOTH) {
                throw BinderException("Delete undirected rel is not supported.");
            }
            if (del.detach) {
                throw BinderException("Detach delete on rel tables is not supported.");
            }
            bound.rels.push_back(entry->rel);
        }
    }
    if (del.portion) { // temporal hook: FOR PORTION OF VALID TIME (TU-03)
        std::vector<const catalog::TableEntry*> tables;
        for (const auto& n : bound.nodes) {
            for (auto t : n->tables) {
                tables.push_back(&catalog_.getTable(t));
            }
        }
        for (const auto& r : bound.rels) {
            for (auto c : r->connections) {
                tables.push_back(catalog_.findRelTableOfConnection(c));
            }
        }
        bound.portion = bindPortion(*del.portion, tables, scope);
    }
    return bound;
}

// CY-31: the general form. Bound like a MATCH of the whole pattern; what a row without a match
// creates is every node of the pattern that is not bound yet, and every rel.
BoundMergePattern Binder::bindMergePattern(const parser::MergeClause& merge, Scope& scope) {
    BoundMergePattern bound;
    std::vector<std::shared_ptr<PathVariable>> paths;
    // Nodes already bound before the clause, in the order the patterns name them.
    std::vector<std::vector<bool>> bindsNew;
    for (const auto& p : merge.patterns) {
        std::vector<bool> fresh;
        Scope names = scope;
        for (const auto& n : p.nodes) {
            fresh.push_back(!(!n.variable.empty() && names.find(n.variable)));
            if (!n.variable.empty() && !names.find(n.variable)) {
                Entry e;
                e.kind = Entry::Kind::VALUE;
                names.put(n.variable, e);
            }
        }
        bindsNew.push_back(std::move(fresh));
        paths.push_back(bindPattern(p, scope, bound.match.graph, bound.match.predicates));
    }
    std::vector<const NodeVariable*> created;
    for (size_t pi = 0; pi < merge.patterns.size(); pi++) {
        const auto& p = merge.patterns[pi];
        const auto& path = *paths[pi];
        for (size_t i = 0; i < p.nodes.size(); i++) {
            const auto& n = p.nodes[i];
            const auto& var = path.nodes[i];
            if (!bindsNew[pi][i] || std::find(created.begin(), created.end(), var.get()) != created.end()) {
                continue;
            }
            created.push_back(var.get());
            if (var->tables.size() != 1) {
                throw BinderException("MERGE node " + n.variable + " needs exactly one label.");
            }
            const auto& t = catalog_.getTable(var->tables[0]);
            BoundCreateNode cn;
            cn.var = var;
            cn.table = t.id;
            cn.properties = bindPropertyValues(t, n.properties, scope);
            addDefaults(t, cn.properties);
            for (auto keyColumn : t.keyColumns()) {
                const bool hasKey = std::any_of(cn.properties.begin(), cn.properties.end(),
                    [&](const auto& v) { return v.first == keyColumn; });
                const auto& key = *t.findProperty(keyColumn);
                if (!hasKey && !key.serial) {
                    throw BinderException("MERGE node " + (n.variable.empty() ? "" : n.variable + " ") +
                                          "expects primary key " + key.name + " as input.");
                }
            }
            bound.nodes.push_back(std::move(cn));
        }
        for (size_t i = 0; i < p.rels.size(); i++) {
            const auto& r = p.rels[i];
            const auto& var = path.rels[i];
            if (r.recursive) {
                throw BinderException("Cannot MERGE a variable-length relationship.");
            }
            if (r.direction == parser::RelDirection::BOTH) {
                throw BinderException("MERGE needs directed relationships.");
            }
            BoundCreateRel cr;
            cr.var = var;
            cr.src = r.direction == parser::RelDirection::RIGHT ? path.nodes[i] : path.nodes[i + 1];
            cr.dst = r.direction == parser::RelDirection::RIGHT ? path.nodes[i + 1] : path.nodes[i];
            cr.connections = var->connections;
            const catalog::TableEntry* owner = nullptr;
            for (auto c : cr.connections) {
                const auto* t = catalog_.findRelTableOfConnection(c);
                if (owner && owner != t) {
                    throw BinderException("MERGE rel " + r.variable + " with several rel tables is not supported.");
                }
                owner = t;
            }
            if (!owner) {
                throw BinderException("MERGE rel " + r.variable + ": no rel table connects its end nodes.");
            }
            cr.connection = cr.connections[0];
            cr.properties = bindPropertyValues(*owner, r.properties, scope);
            addDefaults(*owner, cr.properties);
            bound.rels.push_back(std::move(cr));
        }
    }
    if (bound.nodes.empty() && bound.rels.empty()) {
        throw BinderException("MERGE needs a node or relationship to create.");
    }
    return bound;
}

BoundMerge Binder::bindMerge(const parser::MergeClause& merge, Scope& scope) {
    BoundMerge bound;
    requireListLabels(merge.patterns, "MERGE");
    // A single rel between nodes bound without labels or properties has its own operator, so has
    // a single new node; everything else is the general form.
    auto boundEnd = [&](const parser::NodePattern& n) {
        const auto* e = n.variable.empty() ? nullptr : scope.find(n.variable);
        return e && e->kind == Entry::Kind::NODE && n.labels.empty() && n.properties.empty() &&
               e->node->tables.size() == 1;
    };
    const auto& first = merge.patterns[0];
    const bool simpleRel = merge.patterns.size() == 1 && first.pathVariable.empty() && first.rels.size() == 1 &&
                           boundEnd(first.nodes[0]) && boundEnd(first.nodes[1]) && first.rels[0].types.size() == 1 &&
                           !first.rels[0].recursive;
    const bool simpleNode = merge.patterns.size() == 1 && first.pathVariable.empty() && first.rels.empty();
    if (!simpleRel && !simpleNode) {
        bound.pattern = bindMergePattern(merge, scope);
        bound.createdColumn = "_merge" + std::to_string(nextColumn_++) + "._CREATED";
    }
    const auto& pattern = first;
    if (bound.pattern) {
        // The ON CREATE / ON MATCH items below.
    } else if (pattern.rels.size() == 1) {
        // MERGE (a)-[r:R {k: v}]->(b) with a and b bound.
        auto endpoint = [&](const parser::NodePattern& n) {
            return scope.find(n.variable)->node;
        };
        auto left = endpoint(pattern.nodes[0]);
        auto right = endpoint(pattern.nodes[1]);
        const auto& r = pattern.rels[0];
        if (r.recursive || r.types.size() != 1 || r.direction == parser::RelDirection::BOTH) {
            throw BinderException("MERGE of a relationship needs one type and a direction.");
        }
        if (!r.variable.empty() && scope.find(r.variable)) {
            throw BinderException("Variable " + r.variable + " already exists.");
        }
        const auto* t = catalog_.findTable(r.types[0]);
        if (!t || !t->isRel()) {
            throw BinderException("Table " + r.types[0] + " does not exist.");
        }
        BoundCreateRel cr;
        cr.src = r.direction == parser::RelDirection::RIGHT ? left : right;
        cr.dst = r.direction == parser::RelDirection::RIGHT ? right : left;
        if (cr.src->tables.size() != 1 || cr.dst->tables.size() != 1) {
            throw BinderException("MERGE of a relationship needs end nodes of one table.");
        }
        const auto* conn = t->findConnection(cr.src->tables[0], cr.dst->tables[0]);
        if (!conn) {
            throw BinderException("Table " + t->name + " has no connection from " +
                                  catalog_.getTable(cr.src->tables[0]).name + " to " +
                                  catalog_.getTable(cr.dst->tables[0]).name + ".");
        }
        auto var = std::make_shared<RelVariable>();
        var->name = r.variable;
        var->id = uniqueId(r.variable, "_r");
        var->connections = {conn->id};
        var->left = left;
        var->right = right;
        var->direction = r.direction == parser::RelDirection::RIGHT ? Direction::FORWARD : Direction::BACKWARD;
        cr.var = var;
        cr.connection = conn->id;
        cr.properties = bindPropertyValues(*t, r.properties, scope);
        bound.createDefaults = createDefaults(*t, cr.properties); // review W12
        bound.rel = std::move(cr);
        bound.createdColumn = var->id + "._CREATED";
        if (!r.variable.empty()) {
            Entry e;
            e.kind = Entry::Kind::REL;
            e.rel = var;
            scope.put(r.variable, e);
        }
    } else {
        const auto& n = pattern.nodes[0];
        if (!n.variable.empty() && scope.find(n.variable)) {
            throw BinderException("MERGE needs a node or relationship to create: " + n.variable +
                                  " is already bound.");
        }
        if (n.labels.size() != 1) {
            throw BinderException("MERGE node " + n.variable + " needs exactly one label.");
        }
        const auto* t = catalog_.findTable(n.labels[0]);
        if (!t || !t->isNode()) {
            throw BinderException("Table " + n.labels[0] + " does not exist.");
        }
        if (n.properties.empty()) {
            throw BinderException("MERGE node " + n.variable + " expects its primary key as input.");
        }
        // Every column of a key of several (CY-97); with one column the operator reports what is missing.
        if (t->hasCompositeKey()) {
            for (auto keyColumn : t->compositeKey) {
                const auto& key = *t->findProperty(keyColumn);
                const bool given = std::any_of(n.properties.begin(), n.properties.end(),
                    [&](const parser::MapEntry& e) { return catalog::Catalog::namesEqual(e.key, key.name); });
                if (!given && !key.serial) {
                    throw BinderException("MERGE node " + (n.variable.empty() ? "" : n.variable + " ") +
                                          "expects primary key " + key.name + " as input.");
                }
            }
        }
        auto var = std::make_shared<NodeVariable>();
        var->name = n.variable;
        var->id = uniqueId(n.variable, "_n");
        var->tables = {t->id};
        bound.node.var = var;
        bound.node.table = t->id;
        bound.node.properties = bindPropertyValues(*t, n.properties, scope);
        bound.createDefaults = createDefaults(*t, bound.node.properties); // review W12
        bound.createdColumn = var->id + "._CREATED";
        if (!n.variable.empty()) {
            Entry e;
            e.kind = Entry::Kind::NODE;
            e.node = var;
            scope.put(n.variable, e);
        }
    }
    for (const auto& action : merge.actions) {
        auto& target = action.onCreate ? bound.onCreate : bound.onMatch;
        // SET x.p = v, x = map, x += map, as in the SET clause.
        auto items = bindSetItems(action.items, scope);
        target.items.insert(target.items.end(), items.begin(), items.end());
    }
    return bound;
}

} // namespace creekdb::binder
