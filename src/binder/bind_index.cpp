// IX-10..IX-12 (CREATE INDEX, DROP INDEX) and CN-01..CN-03 (CREATE CONSTRAINT, DROP CONSTRAINT, and the
// constraints of CREATE NODE / REL TABLE). The rows already in a table are checked against a new constraint
// by the connection after the statement, like the rows any statement writes (main/constraint_check.h).
#include <algorithm>
#include <functional>
#include <set>

#include "binder/binder.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "parser/printer.h"
#include "storage/secondary_index.h"
#include "storage/transaction.h"

namespace creekdb::binder {

namespace {

std::string lowerName(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::string joined(const std::vector<std::string>& names, const std::string& separator) {
    std::string out;
    for (size_t i = 0; i < names.size(); i++) {
        out += (i ? separator : "") + names[i];
    }
    return out;
}

// `base`, or base_2, base_3, ... : the first name no index or constraint has (nor one of `taken`).
std::string freeName(const catalog::Catalog& catalog, const std::string& base, const std::set<std::string>& taken = {}) {
    auto used = [&](const std::string& n) {
        return catalog.findSortedIndex(n) || catalog.findConstraint(n) || taken.count(lowerName(n));
    };
    if (!used(base)) {
        return base;
    }
    for (int i = 2;; i++) {
        auto name = base + "_" + std::to_string(i);
        if (!used(name)) {
            return name;
        }
    }
}

// Property ids of `names` in `table`, each once.
std::vector<property_id_t> propertyIds(const catalog::TableEntry& table, const std::vector<std::string>& names,
    bool needOrder, const std::string& what) {
    std::vector<property_id_t> ids;
    for (const auto& n : names) {
        const auto& p = table.getProperty(n);
        if (std::find(ids.begin(), ids.end(), p.id) != ids.end()) {
            throw BinderException("Property " + p.name + " is named twice in the " + what + ".");
        }
        if (needOrder && !storage::indexableType(p.type)) {
            throw BinderException("Property " + table.name + "." + p.name + " of type " + p.type.toString() +
                                  " cannot be in an index: only numbers, strings, dates and times and the like can.");
        }
        ids.push_back(p.id);
    }
    return ids;
}

// A CHECK reads plain values of the row: no aggregates, subqueries, parameters or functions with side
// effects, and nothing of the row but its properties. What is a property is the table's to say, not the
// spelling: a property may start with an underscore (G18), and the engine's own columns of a row (_ID,
// _LABEL, _SRC, _DST, the system-time columns) are never properties.
void checkCondition(const Expr& e, const catalog::TableEntry& table, std::vector<std::string>& columns) {
    switch (e.kind) {
    case ExprKind::AGGREGATE:
    case ExprKind::WINDOW: throw BinderException("A CHECK condition cannot aggregate.");
    case ExprKind::SUBQUERY: throw BinderException("A CHECK condition cannot hold a subquery.");
    case ExprKind::PARAMETER: throw BinderException("A CHECK condition cannot read parameters.");
    case ExprKind::FUNCTION:
        if (e.function && (e.function->flags & FN_VOLATILE)) {
            throw BinderException("A CHECK condition cannot call " + e.function->name +
                                  ": its result is not a function of the row.");
        }
        break;
    case ExprKind::COLUMN: {
        const std::string prefix = std::string(Binder::ROW_PREFIX) + ".";
        if (e.name.rfind(prefix, 0) != 0 || e.name.find('.', prefix.size()) != std::string::npos ||
            e.name.size() == prefix.size() || !table.findProperty(e.name.substr(prefix.size()))) {
            throw BinderException("A CHECK condition can read only the properties of the row.");
        }
        columns.push_back(e.name.substr(prefix.size()));
        break;
    }
    default: break;
    }
    for (const auto& c : e.children) {
        if (c) {
            checkCondition(*c, table, columns);
        }
    }
}

std::string patternText(bool rel, const std::string& variable, const std::string& table) {
    const auto v = parser::quoteName(variable);
    const auto t = parser::quoteName(table);
    return rel ? "()-[" + v + ":" + t + "]-()" : "(" + v + ":" + t + ")";
}

// A variable name for the row that is no property name: in a CHECK, bare property names stay properties.
std::string rowVariable(const catalog::TableEntry& table) {
    std::string name = "x";
    for (int i = 1; table.findProperty(name); i++) {
        name = "x" + std::to_string(i);
    }
    return name;
}

} // namespace

std::string constraintStatement(const catalog::Catalog& catalog, const catalog::ConstraintDefinition& c) {
    const auto& table = catalog.getTable(c.table);
    const auto variable = c.kind == catalog::ConstraintKind::CHECK && !c.variable.empty() ? c.variable : rowVariable(table);
    std::string out = "CREATE CONSTRAINT " + parser::quoteName(c.name) + " FOR " +
                      patternText(table.isRel(), variable, table.name) + " REQUIRE ";
    if (c.kind == catalog::ConstraintKind::CHECK) {
        return out + "CHECK (" + c.expression + ")";
    }
    std::vector<std::string> props;
    for (auto p : c.properties) {
        props.push_back(parser::quoteName(variable) + "." + parser::quoteName(table.findProperty(p)->name));
    }
    return out + "(" + joined(props, ", ") + ")" + (c.kind == catalog::ConstraintKind::UNIQUE ? " IS UNIQUE" : " IS NOT NULL");
}

// Review W13: generated from the catalog, as constraints are, so that a RENAME of the table or of an
// indexed property does not leave EXPORT DATABASE with a statement that cannot be imported.
std::string indexStatement(const catalog::Catalog& catalog, const catalog::IndexDefinition& ix) {
    const auto& table = catalog.getTable(ix.table);
    const auto variable = rowVariable(table);
    std::vector<std::string> props;
    for (auto p : ix.properties) {
        props.push_back(parser::quoteName(variable) + "." + parser::quoteName(table.findProperty(p)->name));
    }
    return "CREATE INDEX " + parser::quoteName(ix.name) + " FOR " + patternText(table.isRel(), variable, table.name) +
           " ON (" + joined(props, ", ") + ")";
}

ExprPtr Binder::bindRowCondition(const catalog::TableEntry& table, const std::string& variable,
    const parser::Expr& condition, const parser::Statement& statement, std::vector<property_id_t>* read) {
    const auto* saved = statement_;
    statement_ = &statement;
    struct Restore {
        const parser::Statement*& target;
        const parser::Statement* value;
        ~Restore() { target = value; }
    } restore{statement_, saved};
    Scope scope;
    for (const auto& p : table.properties) {
        Entry e;
        e.kind = Entry::Kind::VALUE;
        e.value = expr::column(0, p.type, std::string(ROW_PREFIX) + "." + p.name);
        scope.put(p.name, e);
    }
    if (!variable.empty()) {
        Entry e;
        if (table.isNode()) {
            auto n = std::make_shared<NodeVariable>();
            n->name = variable;
            n->id = ROW_PREFIX;
            n->tables = {table.id};
            e.kind = Entry::Kind::NODE;
            e.node = n;
        } else {
            auto r = std::make_shared<RelVariable>();
            r->name = variable;
            r->id = ROW_PREFIX;
            for (const auto& c : table.connections) {
                r->connections.push_back(c.id);
            }
            r->declaredTables = {&table};
            e.kind = Entry::Kind::REL;
            e.rel = r;
        }
        scope.put(variable, e);
    }
    auto bound = bindExpr(condition, scope);
    if (bound->type.id() != TypeID::BOOL) {
        throw BinderException("A CHECK condition must be a BOOL, not " + bound->type.toString() + ".");
    }
    std::vector<std::string> columns;
    checkCondition(*bound, table, columns);
    if (read) {
        read->clear();
        for (const auto& c : columns) {
            const auto* p = table.findProperty(c);
            if (!p) {
                throw BinderException("A CHECK condition can read only the properties of the row.");
            }
            if (std::find(read->begin(), read->end(), p->id) == read->end()) {
                read->push_back(p->id);
            }
        }
    }
    return bound;
}

std::shared_ptr<BoundStatement> Binder::bindCreateIndex(const parser::CreateIndexStatement& s) {
    const auto& table = catalog_.getTable(s.label);
    if (s.rel != table.isRel()) {
        throw BinderException(table.name + " is a " + (table.isRel() ? "rel" : "node") + " table: write FOR " +
                              (table.isRel() ? "()-[r:" + table.name + "]-()" : "(n:" + table.name + ")") + ".");
    }
    auto bound = std::make_shared<BoundDdl>();
    bound->description = std::string("CREATE ") + (s.constraint ? "CONSTRAINT" : "INDEX");
    if (!s.name.empty() && (catalog_.findSortedIndex(s.name) || catalog_.findConstraint(s.name))) {
        if (!s.ifNotExists) {
            throw BinderException("An index or constraint named " + s.name + " already exists.");
        }
        auto name = s.name;
        bound->apply = [name](storage::Transaction&) { return "Index or constraint " + name + " already exists."; };
        return bound;
    }
    std::vector<table_id_t> storageIds;
    if (table.isNode()) {
        storageIds.push_back(table.id);
    } else {
        for (const auto& c : table.connections) {
            storageIds.push_back(c.id);
        }
    }
    std::vector<std::string> propNames;
    if (!s.constraint) {
        // IX-10..IX-12.
        auto ids = propertyIds(table, s.properties, true, "index");
        for (auto id : ids) {
            propNames.push_back(table.findProperty(id)->name);
        }
        for (const auto* ix : catalog_.sortedIndexes(table.id)) {
            if (ix->properties == ids) {
                if (!s.ifNotExists) {
                    throw BinderException("Index " + ix->name + " already indexes " + table.name + "(" +
                                          joined(propNames, ", ") + ").");
                }
                auto name = ix->name;
                bound->apply = [name](storage::Transaction&) { return "Index " + name + " already exists."; };
                return bound;
            }
        }
        catalog::IndexDefinition def;
        def.name = s.name.empty() ? freeName(catalog_, table.name + "_" + joined(propNames, "_") + "_index") : s.name;
        def.table = table.id;
        def.indexType = catalog::SORTED_INDEX_TYPE;
        def.properties = ids;
        std::vector<std::string> props;
        for (const auto& p : propNames) {
            props.push_back("x." + parser::quoteName(p));
        }
        def.options = "CREATE INDEX " + parser::quoteName(def.name) + " FOR " + patternText(table.isRel(), "x", table.name) +
                      " ON (" + joined(props, ", ") + ")";
        bound->apply = [def, storageIds](storage::Transaction& t) {
            t.catalogForWrite().createIndex(def);
            for (auto id : storageIds) {
                t.buildIndex(id, def.properties); // on the GPU now, not at the first lookup
            }
            return "Index " + def.name + " has been created.";
        };
        return bound;
    }
    // CN-01..CN-03.
    std::vector<catalog::ConstraintDefinition> defs;
    switch (s.constraintKind) {
    case parser::ConstraintKind::UNIQUE: {
        if (table.isRel()) {
            throw BinderException("UNIQUE constraints are on node tables only: " + table.name + " is a rel table.");
        }
        if (table.temporal.withoutOverlaps) {
            throw BinderException("Table " + table.name +
                                  " keeps several versions of a node (WITHOUT OVERLAPS): a UNIQUE constraint would "
                                  "compare the versions with each other.");
        }
        catalog::ConstraintDefinition def;
        def.kind = catalog::ConstraintKind::UNIQUE;
        def.table = table.id;
        def.properties = propertyIds(table, s.properties, true, "constraint");
        for (auto id : def.properties) {
            propNames.push_back(table.findProperty(id)->name);
        }
        if (def.properties.size() == 1 && table.isPrimaryKeyColumn(def.properties[0]) && !table.hasCompositeKey()) {
            throw BinderException("Property " + propNames[0] + " is the primary key of " + table.name +
                                  ": it is unique already.");
        }
        def.name = s.name.empty() ? freeName(catalog_, table.name + "_" + joined(propNames, "_") + "_unique") : s.name;
        defs.push_back(def);
        break;
    }
    case parser::ConstraintKind::NOT_NULL: {
        auto ids = propertyIds(table, s.properties, false, "constraint");
        std::set<std::string> taken;
        for (auto id : ids) {
            catalog::ConstraintDefinition def;
            def.kind = catalog::ConstraintKind::NOT_NULL;
            def.table = table.id;
            def.properties = {id};
            const auto& pname = table.findProperty(id)->name;
            if (!s.name.empty()) {
                def.name = ids.size() == 1 ? s.name : freeName(catalog_, s.name + "_" + pname, taken);
            } else {
                def.name = freeName(catalog_, table.name + "_" + pname + "_not_null", taken);
            }
            taken.insert(lowerName(def.name));
            defs.push_back(def);
        }
        break;
    }
    case parser::ConstraintKind::CHECK: {
        catalog::ConstraintDefinition def;
        def.kind = catalog::ConstraintKind::CHECK;
        def.table = table.id;
        bindRowCondition(table, s.variable, *s.check, *statement_, &def.properties);
        def.expression = std::string(statement_->sourceOf(*s.check));
        def.variable = s.variable;
        def.name = s.name.empty() ? freeName(catalog_, table.name + "_check") : s.name;
        defs.push_back(def);
        break;
    }
    }
    bound->apply = [defs](storage::Transaction& t) {
        auto& catalog = t.catalogForWrite();
        std::string names;
        for (const auto& d : defs) {
            catalog.createConstraint(d);
            names += (names.empty() ? "" : ", ") + d.name;
        }
        return std::string(defs.size() > 1 ? "Constraints " : "Constraint ") + names + " has been created.";
    };
    return bound;
}

std::shared_ptr<BoundStatement> Binder::bindDropIndexOrConstraint(const parser::DropStatement& s) {
    auto bound = std::make_shared<BoundDdl>();
    const bool index = s.dropKind == parser::DropKind::INDEX;
    const std::string what = index ? "Index" : "Constraint";
    bound->description = std::string("DROP ") + (index ? "INDEX " : "CONSTRAINT ") + s.name;
    auto name = s.name;
    if (index) {
        const auto* ix = catalog_.findSortedIndex(name);
        if (!ix) {
            if (!s.ifExists) {
                throw BinderException("Index " + name + " does not exist.");
            }
            bound->apply = [name](storage::Transaction&) { return "Index " + name + " does not exist."; };
            return bound;
        }
        auto table = ix->table;
        name = ix->name;
        bound->apply = [table, name](storage::Transaction& t) {
            t.catalogForWrite().dropIndex(table, name);
            return "Index " + name + " has been dropped.";
        };
        return bound;
    }
    const auto* c = catalog_.findConstraint(name);
    if (!c) {
        if (!s.ifExists) {
            throw BinderException("Constraint " + name + " does not exist.");
        }
        bound->apply = [name](storage::Transaction&) { return "Constraint " + name + " does not exist."; };
        return bound;
    }
    name = c->name;
    bound->apply = [name](storage::Transaction& t) {
        t.catalogForWrite().dropConstraint(name);
        return "Constraint " + name + " has been dropped.";
    };
    return bound;
}

std::function<void(storage::Transaction&, table_id_t)> Binder::bindTableConstraints(const std::string& tableName,
    bool rel, const std::vector<catalog::PropertyDefinition>& properties, const std::vector<parser::ColumnDefinition>& columns,
    const std::vector<parser::TableConstraint>& constraints, const std::vector<std::string>& primaryKey) {
    // What each constraint is, by property names; ids exist once the table does.
    struct Spec {
        catalog::ConstraintKind kind;
        std::vector<std::string> properties;
        std::string expression;
        std::string base; // of the name
    };
    std::vector<Spec> specs;
    // A stand-in for the table, to bind CHECK conditions against.
    catalog::TableEntry entry;
    entry.type = rel ? catalog::TableType::REL : catalog::TableType::NODE;
    entry.name = tableName;
    entry.properties = properties;
    for (size_t i = 0; i < entry.properties.size(); i++) {
        entry.properties[i].id = static_cast<property_id_t>(i);
    }
    auto find = [&](const std::string& name) -> const catalog::PropertyDefinition& { return entry.getProperty(name); };
    auto addUnique = [&](const std::vector<std::string>& names) {
        if (rel) {
            throw BinderException("UNIQUE constraints are on node tables only: " + tableName + " is a rel table.");
        }
        std::vector<std::string> canonical;
        for (const auto& n : names) {
            const auto& p = find(n);
            if (!storage::indexableType(p.type)) {
                throw BinderException("Property " + tableName + "." + p.name + " of type " + p.type.toString() +
                                      " cannot be UNIQUE: only numbers, strings, dates and times and the like can.");
            }
            if (std::find(canonical.begin(), canonical.end(), p.name) != canonical.end()) {
                throw BinderException("Property " + p.name + " is named twice in UNIQUE.");
            }
            canonical.push_back(p.name);
        }
        if (canonical.size() == 1 && primaryKey.size() == 1 && catalog::Catalog::namesEqual(primaryKey[0], canonical[0])) {
            return; // the key is unique already
        }
        specs.push_back({catalog::ConstraintKind::UNIQUE, canonical, "", tableName + "_" + joined(canonical, "_") + "_unique"});
    };
    auto addCheck = [&](const parser::Expr& condition, const std::string& base) {
        std::vector<property_id_t> read;
        bindRowCondition(entry, "", condition, *statement_, &read);
        std::vector<std::string> names;
        for (auto id : read) {
            names.push_back(entry.properties[id].name);
        }
        specs.push_back({catalog::ConstraintKind::CHECK, names, std::string(statement_->sourceOf(condition)), base});
    };
    for (const auto& c : columns) {
        if (c.notNull) {
            const auto& p = find(c.name);
            specs.push_back({catalog::ConstraintKind::NOT_NULL, {p.name}, "", tableName + "_" + p.name + "_not_null"});
        }
        if (c.unique) {
            addUnique({c.name});
        }
        if (c.check) {
            addCheck(*c.check, tableName + "_" + find(c.name).name + "_check");
        }
    }
    for (const auto& c : constraints) {
        if (c.check) {
            addCheck(*c.check, tableName + "_check");
        } else {
            addUnique(c.unique);
        }
    }
    if (specs.empty()) {
        return nullptr;
    }
    return [specs](storage::Transaction& t, table_id_t id) {
        auto& catalog = t.catalogForWrite();
        const auto& table = catalog.getTable(id);
        for (const auto& spec : specs) {
            catalog::ConstraintDefinition def;
            def.name = freeName(catalog, spec.base);
            def.table = id;
            def.kind = spec.kind;
            for (const auto& n : spec.properties) {
                def.properties.push_back(table.getProperty(n).id);
            }
            def.expression = spec.expression;
            catalog.createConstraint(def);
        }
    };
}

} // namespace creekdb::binder
