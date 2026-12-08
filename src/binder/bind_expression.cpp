#include <algorithm>
#include <cstdlib>
#include <cctype>
#include <charconv>
#include <map>

#include "binder/binder.h"
#include "common/limits.h"
#include <unordered_map>
#include "expression/function_registry.h"
#include "parser/parser.h"
#include "storage/transaction.h"
#include "creekdb/exception.h"

namespace creekdb::binder {

namespace {

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

} // namespace

LogicalType unifiedPropertyType(const LogicalType& a, const LogicalType& b) {
    if (a == b) {
        return a;
    }
    if (!(a.id() == TypeID::STRING || b.id() == TypeID::STRING)) {
        try {
            return commonType(a, b);
        } catch (const BinderException&) {
        }
    }
    return LogicalType(TypeID::STRING);
}

namespace {

std::vector<StructField> mergedProperties(const catalog::Catalog& catalog,
    const std::vector<table_id_t>& tables) {
    std::vector<StructField> fields;
    for (auto t : tables) {
        for (const auto& p : catalog.getTable(t).properties) {
            auto seen = std::find_if(fields.begin(), fields.end(), [&](const StructField& f) {
                return catalog::Catalog::namesEqual(f.name, p.name);
            });
            if (seen == fields.end()) {
                fields.emplace_back(p.name, p.type);
            } else if (*seen->type != p.type) {
                *seen = StructField(seen->name, unifiedPropertyType(*seen->type, p.type));
            }
        }
    }
    return fields;
}

std::vector<table_id_t> relOwners(const catalog::Catalog& catalog, const RelVariable& rel) {
    std::vector<table_id_t> owners;
    for (auto c : rel.connections) {
        owners.push_back(catalog.findRelTableOfConnection(c)->id);
    }
    return owners;
}

// Finds (or adds) the property column `name` of a variable over the given tables.
template<typename Var>
const PropertyColumn& propertyOf(const catalog::Catalog& catalog, Var& var,
    const std::vector<table_id_t>& tables, const std::string& name) {
    for (const auto& p : var.properties) {
        if (catalog::Catalog::namesEqual(p.name, name)) {
            return p;
        }
    }
    PropertyColumn col;
    bool found = false;
    for (auto t : tables) {
        const auto* def = catalog.getTable(t).findProperty(name);
        if (!def) {
            col.perTable.push_back(catalog::INVALID_PROPERTY_ID);
            continue;
        }
        if (!found) {
            col.name = def->name;
            col.type = def->type;
            found = true;
        } else if (def->type != col.type) {
            col.type = unifiedPropertyType(col.type, def->type);
            col.mixedTypes = true;
        }
        col.perTable.push_back(def->id);
    }
    if (!found) {
        throw BinderException("Cannot find property " + name + " for " +
                              (var.name.empty() ? var.id : var.name) + ".");
    }
    col.column = var.id + "." + col.name;
    var.properties.push_back(std::move(col));
    return var.properties.back();
}

} // namespace

std::vector<table_id_t> recursionNodeTables(const catalog::Catalog& catalog, const RelVariable& rel) {
    std::vector<table_id_t> tables;
    for (auto c : rel.connections) {
        const auto* conn = catalog.findRelTableOfConnection(c)->findConnection(c);
        for (auto t : {conn->src, conn->dst}) {
            if (std::find(tables.begin(), tables.end(), t) == tables.end()) {
                tables.push_back(t);
            }
        }
    }
    return tables;
}

// `fields` restricted to the names of a recursive projection (nullopt keeps all).
static std::vector<StructField> projected(std::vector<StructField> fields,
    const std::optional<std::vector<std::string>>& only) {
    if (!only) {
        return fields;
    }
    std::vector<StructField> kept;
    for (auto& f : fields) {
        if (std::any_of(only->begin(), only->end(),
                [&](const std::string& n) { return catalog::Catalog::namesEqual(n, f.name); })) {
            kept.push_back(std::move(f));
        }
    }
    return kept;
}

static void addFields(std::vector<StructField>& to, std::vector<StructField> from) {
    for (auto& f : from) {
        if (std::none_of(to.begin(), to.end(),
                [&](const StructField& x) { return catalog::Catalog::namesEqual(x.name, f.name); })) {
            to.push_back(std::move(f));
        }
    }
}

std::vector<StructField> recursiveNodeFields(const catalog::Catalog& catalog, const RelVariable& rel) {
    return projected(mergedProperties(catalog, recursionNodeTables(catalog, rel)), rel.recursive->nodeProjection);
}

std::vector<StructField> recursiveRelFields(const catalog::Catalog& catalog, const RelVariable& rel) {
    return projected(mergedProperties(catalog, relOwners(catalog, rel)), rel.recursive->relProjection);
}

std::vector<StructField> pathNodeFields(const catalog::Catalog& catalog, const PathVariable& path) {
    std::vector<StructField> fields;
    for (const auto& n : path.nodes) {
        addFields(fields, mergedProperties(catalog, n->tables));
    }
    for (const auto& r : path.rels) {
        if (r->recursive) {
            addFields(fields, recursiveNodeFields(catalog, *r));
        }
    }
    return fields;
}

std::vector<StructField> pathRelFields(const catalog::Catalog& catalog, const PathVariable& path) {
    std::vector<StructField> fields;
    for (const auto& r : path.rels) {
        addFields(fields, r->recursive ? recursiveRelFields(catalog, *r)
                                       : mergedProperties(catalog, relOwners(catalog, *r)));
    }
    return fields;
}

ExprPtr Binder::nodeProperty(NodeVariable& node, const std::string& name) {
    const auto& p = propertyOf(catalog_, node, node.tables, name);
    return expr::column(0, p.type, p.column);
}

ExprPtr Binder::relProperty(RelVariable& rel, const std::string& name) {
    if (rel.recursive) {
        throw BinderException("Cannot read property " + name + " of the variable-length "
                                                               "relationship " + rel.name + ".");
    }
    auto owners = relOwners(catalog_, rel);
    bool known = std::any_of(owners.begin(), owners.end(),
        [&](table_id_t t) { return catalog_.getTable(t).findProperty(name) != nullptr; });
    if (!known) {
        // A table of the pattern the end nodes rule out: NULL in every row.
        for (const auto* t : rel.declaredTables) {
            if (const auto* def = t->findProperty(name)) {
                for (const auto& p : rel.properties) {
                    if (catalog::Catalog::namesEqual(p.name, name)) {
                        return expr::column(0, p.type, p.column);
                    }
                }
                PropertyColumn col;
                col.name = def->name;
                col.type = def->type;
                col.column = rel.id + "." + def->name;
                col.perTable.assign(rel.connections.size(), catalog::INVALID_PROPERTY_ID);
                rel.properties.push_back(col);
                return expr::column(0, col.type, col.column);
            }
        }
    }
    const auto& p = propertyOf(catalog_, rel, owners, name);
    return expr::column(0, p.type, p.column);
}

namespace {

template<typename Var>
ExprPtr txColumn(const catalog::Catalog& catalog, Var& var, const std::vector<table_id_t>& tables, bool from) {
    const std::string name = from ? "_TX_FROM" : "_TX_TO";
    LogicalType type(TypeID::TIMESTAMP);
    auto it = std::find_if(var.properties.begin(), var.properties.end(), [&](const auto& p) { return p.name == name; });
    if (it == var.properties.end()) {
        PropertyColumn col;
        col.name = name;
        col.type = type;
        for (auto t : tables) {
            col.perTable.push_back(catalog.getTable(t).temporal.systemVersioning
                                       ? (from ? storage::TX_FROM_COLUMN : storage::TX_TO_COLUMN)
                                       : catalog::INVALID_PROPERTY_ID);
        }
        col.column = var.id + "." + name;
        var.properties.push_back(std::move(col));
        it = std::prev(var.properties.end());
    }
    return expr::column(0, type, it->column);
}

} // namespace

ExprPtr Binder::nodeTxColumn(NodeVariable& node, bool from) {
    return txColumn(catalog_, node, node.tables, from);
}

ExprPtr Binder::relTxColumn(RelVariable& rel, bool from) {
    return txColumn(catalog_, rel, relOwners(catalog_, rel), from);
}

ExprPtr Binder::variableValue(const Entry& entry) {
    switch (entry.kind) {
    case Entry::Kind::NODE: {
        auto& n = *entry.node;
        n.whole = true;
        for (const auto& f : mergedProperties(catalog_, n.tables)) {
            propertyOf(catalog_, n, n.tables, f.name);
        }
        return expr::column(0, LogicalType::node(mergedProperties(catalog_, n.tables)), n.id);
    }
    case Entry::Kind::REL: {
        auto& r = *entry.rel;
        if (r.recursive) {
            // The value of a variable-length rel: its intermediate nodes and its rels.
            r.whole = true;
            return expr::column(0,
                LogicalType::path(LogicalType::node(recursiveNodeFields(catalog_, r)),
                    LogicalType::rel(recursiveRelFields(catalog_, r))),
                r.id);
        }
        r.whole = true;
        auto owners = relOwners(catalog_, r);
        for (const auto& f : mergedProperties(catalog_, owners)) {
            propertyOf(catalog_, r, owners, f.name);
        }
        return expr::column(0, LogicalType::rel(mergedProperties(catalog_, owners)), r.id);
    }
    case Entry::Kind::VALUE: return entry.value;
    case Entry::Kind::GROUP: {
        // CY-90: nodes p1 .. pk of the path are hop 1's left, then hop 1's right and hop 2's left, ...
        Entry whole;
        whole.kind = Entry::Kind::PATH;
        whole.path = entry.path;
        auto value = variableValue(whole);
        if (entry.group == Entry::Group::RELS) {
            return expr::function("RELS", {value});
        }
        auto nodes = expr::function("NODES", {value});
        return entry.group == Entry::Group::LEFT_NODES
                   ? expr::slice(nodes, expr::literal(Value(int64_t{1})), expr::literal(Value(int64_t{-2})))
                   : expr::slice(nodes, expr::literal(Value(int64_t{2})), nullptr);
    }
    case Entry::Kind::PATH: {
        // PATH = (_NODES: NODE[], _RELS: REL[]) with one node / rel layout for the whole path:
        // the properties of all its tables.
        auto& path = *entry.path;
        for (const auto& r : path.rels) {
            if (r->recursive) {
                r->whole = true;
            }
        }
        auto nodeFields = pathNodeFields(catalog_, path);
        auto relFields = pathRelFields(catalog_, path);
        for (const auto& n : path.nodes) {
            for (const auto& f : nodeFields) {
                bool has = std::any_of(n->tables.begin(), n->tables.end(),
                    [&](table_id_t t) { return catalog_.getTable(t).findProperty(f.name) != nullptr; });
                if (has) {
                    propertyOf(catalog_, *n, n->tables, f.name);
                }
            }
        }
        for (const auto& r : path.rels) {
            if (r->recursive) {
                continue; // its rels are read when the value is built
            }
            auto owners = relOwners(catalog_, *r);
            for (const auto& f : relFields) {
                bool has = std::any_of(owners.begin(), owners.end(),
                    [&](table_id_t t) { return catalog_.getTable(t).findProperty(f.name) != nullptr; });
                if (has) {
                    propertyOf(catalog_, *r, owners, f.name);
                }
            }
        }
        if (std::find(paths_.begin(), paths_.end(), entry.path) == paths_.end()) {
            paths_.push_back(entry.path);
        }
        return expr::column(0,
            LogicalType::path(LogicalType::node(std::move(nodeFields)), LogicalType::rel(std::move(relFields))),
            path.id);
    }
    }
    return entry.value;
}

ExprPtr Binder::bindLiteral(const parser::LiteralExpr& l) {
    switch (l.literalKind) {
    case parser::LiteralKind::NULL_VALUE: return expr::nullLiteral();
    case parser::LiteralKind::BOOLEAN: return expr::literal(Value(l.boolValue));
    case parser::LiteralKind::INTEGER: {
        int64_t v = 0;
        auto [ptr, ec] = std::from_chars(l.text.data(), l.text.data() + l.text.size(), v);
        if (ec == std::errc() && ptr == l.text.data() + l.text.size()) {
            return expr::literal(Value(v));
        }
        // Beyond INT64: an INT128 literal (as in the reference).
        bool negative = !l.text.empty() && l.text[0] == '-';
        unsigned __int128 magnitude = 0;
        const unsigned __int128 limit = negative ? (static_cast<unsigned __int128>(1) << 127)
                                                 : (static_cast<unsigned __int128>(1) << 127) - 1;
        for (size_t i = negative ? 1 : 0; i < l.text.size(); i++) {
            char c = l.text[i];
            if (c < '0' || c > '9') {
                throw BinderException("Invalid integer literal " + l.text + ".");
            }
            if (magnitude > (limit - static_cast<unsigned>(c - '0')) / 10) {
                throw BinderException("Integer literal " + l.text + " is out of the INT128 range.");
            }
            magnitude = magnitude * 10 + static_cast<unsigned>(c - '0');
        }
        auto value = negative ? -static_cast<__int128>(magnitude - 1) - 1 : static_cast<__int128>(magnitude);
        return expr::literal(Value::fixed(LogicalType{TypeID::INT128}, value));
    }
    // Not std::stod: it refuses 5e-324, a DOUBLE that exists. Past the range the nearest value, infinity or
    // 0, as in DuckDB and the reference.
    case parser::LiteralKind::DOUBLE: return expr::literal(Value(std::strtod(l.text.c_str(), nullptr)));
    case parser::LiteralKind::STRING: return expr::literal(Value(l.text));
    }
    throw InternalException("unknown literal");
}

ExprPtr Binder::bindProperty(const parser::PropertyExpr& p, const Scope& scope) {
    if (p.object->kind == parser::ExprKind::VARIABLE) {
        const auto& name = p.object->as<parser::VariableExpr>().name;
        if (!lambdaVars_.count(name)) {
            const auto* entry = scope.find(name);
            if (!entry) {
                throw BinderException("Variable " + name + " is not in scope.");
            }
            if (entry->kind == Entry::Kind::NODE) {
                return nodeProperty(*entry->node, p.name);
            }
            if (entry->kind == Entry::Kind::REL) {
                return relProperty(*entry->rel, p.name);
            }
        }
    }
    return expr::field(bindExpr(*p.object, scope), p.name);
}

ExprPtr Binder::bindSubquery(const parser::SubqueryExpr& s, const Scope& scope) {
    if (s.query) {
        return bindBodySubquery(s, scope, nullptr);
    }
    Scope inner = scope;
    BoundSubquery sq;
    sq.kind = s.subquery == parser::SubqueryKind::EXISTS ? SubqueryKind::EXISTS : SubqueryKind::COUNT;
    sq.match = bindMatch(*s.match, inner);
    if (sq.match.optional) {
        throw BinderException("OPTIONAL MATCH is not allowed in a subquery.");
    }
    if (s.returnDistinct) {
        for (const auto& item : s.returnItems) {
            sq.distinctItems.push_back(bindExpr(*item, inner));
        }
    }
    for (const auto& n : sq.match.graph.nodes) {
        for (const auto& [name, entry] : scope.entries) {
            if (entry.kind == Entry::Kind::NODE && entry.node == n) {
                sq.correlated.push_back(n);
                break;
            }
        }
    }
    sq.id = static_cast<uint32_t>(subqueries_.size());
    sq.column = "_sq" + std::to_string(nextColumn_++);
    auto type = s.subquery == parser::SubqueryKind::EXISTS ? LogicalType(TypeID::BOOL)
                                                          : LogicalType(TypeID::INT64);
    subqueries_.push_back(std::move(sq));
    return expr::subquery(subqueries_.back().id, type);
}

ExprPtr Binder::bindLambdaCall(const parser::FunctionCallExpr& f, const Scope& scope) {
    std::vector<ExprPtr> args;
    LogicalType element = TypeID::ANY;
    for (size_t i = 0; i < f.args.size(); i++) {
        const auto& a = *f.args[i];
        if (a.kind != parser::ExprKind::LAMBDA) {
            args.push_back(bindExpr(a, scope));
            if (i == 0) {
                auto t = args[0]->type;
                if (t.id() == TypeID::LIST || t.id() == TypeID::ARRAY) {
                    element = t.childType();
                }
            }
            continue;
        }
        const auto& lambda = a.as<parser::LambdaExpr>();
        auto saved = lambdaVars_;
        std::vector<uint32_t> ids;
        for (const auto& p : lambda.params) {
            auto id = nextLambdaVar_++;
            ids.push_back(id);
            lambdaVars_[p] = {id, element};
        }
        auto body = bindExpr(*lambda.body, scope);
        lambdaVars_ = std::move(saved);
        args.push_back(expr::lambda(std::move(ids), std::move(body)));
    }
    return expr::function(f.name, std::move(args));
}

std::pair<std::unique_ptr<parser::Statement>, const parser::Expr*> parseExpressionText(
    const std::string& text, const std::string& what) {
    std::vector<std::unique_ptr<parser::Statement>> statements;
    try {
        statements = parser::parse("RETURN " + text);
    } catch (const Exception& e) {
        throw BinderException("Cannot parse " + what + ": " + e.what());
    }
    if (statements.size() != 1 || statements[0]->kind != parser::StatementKind::QUERY) {
        throw BinderException("Cannot parse " + what + ".");
    }
    const auto& q = statements[0]->as<parser::QueryStatement>();
    const auto& ret = q.parts.at(0).clauses.at(0)->as<parser::ReturnClause>();
    const auto* e = ret.body.items.at(0).expr.get();
    return {std::move(statements[0]), e};
}

ExprPtr Binder::bindDefault(const catalog::PropertyDefinition& p) {
    auto [stmt, expr] = parseExpressionText(p.defaultExpression, "default of " + p.name);
    Scope empty;
    auto saved = statement_;
    statement_ = stmt.get();
    auto e = expr::castIfNeeded(bindExpr(*expr, empty), p.type);
    statement_ = saved;
    return e;
}

namespace {

// Size and depth of the tree an expression evaluates as. Macro parameters are shared subtrees, so
// the bound expression is a DAG: sizes are computed per distinct node and saturate.
struct TreeMeasure {
    uint64_t nodes = 0;
    uint64_t depth = 0;
};
TreeMeasure measureTree(const Expr& e, std::unordered_map<const Expr*, TreeMeasure>& seen) {
    limits::checkStack("The expression");
    if (auto it = seen.find(&e); it != seen.end()) {
        return it->second;
    }
    TreeMeasure m{1, 1};
    for (const auto& c : e.children) {
        if (!c) {
            continue;
        }
        const auto child = measureTree(*c, seen);
        m.nodes = std::min<uint64_t>(m.nodes + child.nodes, uint64_t{1} << 40);
        m.depth = std::max(m.depth, child.depth + 1);
    }
    seen.emplace(&e, m);
    return m;
}

struct MacroDepth {
    explicit MacroDepth(size_t& depth) : depth(depth) { ++depth; }
    ~MacroDepth() { --depth; }
    size_t& depth;
};

} // namespace

ExprPtr Binder::bindMacro(const catalog::MacroDefinition& macro, const parser::FunctionCallExpr& f,
    const Scope& scope) {
    // M-10: a macro that calls itself (directly or through others) never stops expanding, and
    // nested macros that repeat their parameter expand exponentially. Both are bounded here.
    MacroDepth nesting(macroDepth_);
    if (macroDepth_ > limits::MAX_MACRO_DEPTH) {
        throw BinderException("Macro " + macro.name + " is recursive or expands through more than " +
                              std::to_string(limits::MAX_MACRO_DEPTH) + " macros.");
    }
    const size_t total = macro.parameters.size() + macro.defaultParameters.size();
    if (f.args.size() < macro.parameters.size() || f.args.size() > total) {
        throw BinderException("Invalid number of arguments for macro " + macro.name + ".");
    }
    Scope params;
    std::vector<bool> given(total, false);
    for (size_t i = 0; i < f.args.size(); i++) {
        size_t slot = i;
        if (!f.argNames[i].empty()) {
            slot = total;
            for (size_t d = 0; d < macro.defaultParameters.size(); d++) {
                if (catalog::Catalog::namesEqual(macro.defaultParameters[d].first, f.argNames[i])) {
                    slot = macro.parameters.size() + d;
                }
            }
            if (slot == total) {
                throw BinderException("Macro " + macro.name + " has no parameter " + f.argNames[i] + ".");
            }
        }
        Entry e;
        e.value = bindExpr(*f.args[i], scope);
        const auto& pname = slot < macro.parameters.size()
                                ? macro.parameters[slot]
                                : macro.defaultParameters[slot - macro.parameters.size()].first;
        params.put(pname, e);
        given[slot] = true;
    }
    for (size_t d = 0; d < macro.defaultParameters.size(); d++) {
        if (given[macro.parameters.size() + d]) {
            continue;
        }
        auto [stmt, expr] = parseExpressionText(macro.defaultParameters[d].second, "macro default");
        Scope empty;
        auto saved = statement_;
        statement_ = stmt.get();
        Entry e;
        e.value = bindExpr(*expr, empty);
        statement_ = saved;
        params.put(macro.defaultParameters[d].first, e);
    }
    auto [stmt, body] = parseExpressionText(macro.body, "macro " + macro.name);
    auto saved = statement_;
    statement_ = stmt.get();
    auto result = bindExpr(*body, params);
    statement_ = saved;
    std::unordered_map<const Expr*, TreeMeasure> seen;
    const auto measure = measureTree(*result, seen);
    if (measure.nodes > limits::MAX_EXPANDED_NODES || measure.depth > limits::MAX_EXPRESSION_DEPTH) {
        throw BinderException("Macro " + macro.name + " expands to an expression that is too large (" +
                              (measure.nodes > limits::MAX_EXPANDED_NODES
                                      ? "more than " + std::to_string(limits::MAX_EXPANDED_NODES) + " nodes"
                                      : "nested more than " + std::to_string(limits::MAX_EXPRESSION_DEPTH) + " deep") +
                              ").");
    }
    return result;
}

ExprPtr Binder::bindFunction(const parser::FunctionCallExpr& f, const Scope& scope) {
    auto name = upper(f.name);
    if (f.over) {
        return bindWindowFunction(f, scope);
    }
    if (const auto* macro = catalog_.findMacro(f.name)) {
        return bindMacro(*macro, f, scope);
    }
    // STRUCT_PACK of values without names: nothing to call the fields.
    if (name == "STRUCT_PACK" && !f.args.empty() && f.argNames.at(0).empty()) {
        throw BinderException("Cannot infer field name for STRUCT_PACK: write name := value.");
    }
    // STRUCT_PACK(name := value, ...) and UNION_VALUE(name := value): the names are the fields.
    if ((name == "STRUCT_PACK" || name == "UNION_VALUE") && !f.args.empty() &&
        std::all_of(f.argNames.begin(), f.argNames.end(), [](const std::string& n) { return !n.empty(); }) &&
        f.argNames.size() == f.args.size()) {
        std::vector<ExprPtr> values;
        for (const auto& a : f.args) {
            values.push_back(bindExpr(*a, scope));
        }
        if (name == "STRUCT_PACK") {
            return expr::structOf(f.argNames, std::move(values));
        }
        if (values.size() != 1) {
            throw BinderException("UNION_VALUE takes exactly one name := value argument.");
        }
        return expr::unionValue(f.argNames[0], std::move(values[0]));
    }
    for (const auto& n : f.argNames) {
        if (!n.empty()) {
            throw BinderException("Named arguments are only allowed in table functions.");
        }
    }
    if (f.star) {
        if (name != "COUNT") {
            throw BinderException(f.name + "(*) is not a function.");
        }
        return expr::aggregate("COUNT_STAR", {}, false);
    }
    // temporal hook: VALID_PERIOD(x), VALID_FROM(x), VALID_TO(x), EVENT_TIME(r).
    if (auto e = bindTemporalPseudoFunction(f, scope)) {
        return e;
    }
    // ID(n), LABEL(n): read from the variable's columns, without materializing the node.
    if ((name == "ID" || name == "LABEL" || name == "LABELS") && f.args.size() == 1 &&
        f.args[0]->kind == parser::ExprKind::VARIABLE) {
        const auto* entry = scope.find(f.args[0]->as<parser::VariableExpr>().name);
        if (entry && (entry->kind == Entry::Kind::NODE || entry->kind == Entry::Kind::REL)) {
            bool node = entry->kind == Entry::Kind::NODE;
            if (name == "ID") {
                return expr::column(0, TypeID::INTERNAL_ID,
                    node ? entry->node->idColumn() : entry->rel->idColumn());
            }
            if (node) {
                entry->node->label = true;
                return expr::column(0, TypeID::STRING, entry->node->labelColumn());
            }
            entry->rel->label = true;
            return expr::column(0, TypeID::STRING, entry->rel->labelColumn());
        }
    }
    // expression hook: START_NODE(r) / END_NODE(r) of a directed rel of the pattern are its end
    // node variables, with all their properties (undirected rels use the function: id and label).
    if ((name == "START_NODE" || name == "END_NODE") && f.args.size() == 1 &&
        f.args[0]->kind == parser::ExprKind::VARIABLE) {
        const auto* entry = scope.find(f.args[0]->as<parser::VariableExpr>().name);
        if (entry && entry->kind == Entry::Kind::REL && !entry->rel->recursive && entry->rel->left &&
            entry->rel->right) {
            const auto& r = *entry->rel;
            Entry left, right;
            left.kind = right.kind = Entry::Kind::NODE;
            left.node = r.left;
            right.node = r.right;
            if (r.direction != Direction::BOTH) {
                const bool forward = r.direction == Direction::FORWARD;
                return variableValue((name == "START_NODE") == forward ? left : right);
            }
            // Undirected: whichever end node is the stored FROM (TO) node of the row.
            auto l = variableValue(left);
            auto rr = variableValue(right);
            if (l->type == rr->type) {
                auto endpoint = expr::field(variableValue(*entry), name == "START_NODE" ? "_SRC" : "_DST");
                auto isLeft = expr::comparison(CmpOp::EQ, endpoint, expr::column(0, TypeID::INTERNAL_ID,
                                                                       r.left->idColumn()));
                return expr::caseWhen({{isLeft, l}}, rr);
            }
        }
    }
    // LENGTH(path) / LENGTH(recursive rel): the number of edges.
    if (name == "LENGTH" && f.args.size() == 1 && f.args[0]->kind == parser::ExprKind::VARIABLE) {
        const auto* entry = scope.find(f.args[0]->as<parser::VariableExpr>().name);
        auto relLength = [](const RelVariable& r) {
            return r.recursive ? expr::column(0, TypeID::INT64, r.lengthColumn())
                               : expr::literal(Value(int64_t{1}));
        };
        if (entry && entry->kind == Entry::Kind::PATH) {
            ExprPtr sum = expr::literal(Value(int64_t{0}));
            for (const auto& r : entry->path->rels) {
                sum = expr::function("+", {sum, relLength(*r)});
            }
            return sum;
        }
        if (entry && entry->kind == Entry::Kind::REL) {
            return relLength(*entry->rel);
        }
    }
    // graph hook: COST(e) of a weighted shortest path rel, or of a path with one such rel.
    if (name == "COST" && f.args.size() == 1 && f.args[0]->kind == parser::ExprKind::VARIABLE) {
        const auto* entry = scope.find(f.args[0]->as<parser::VariableExpr>().name);
        auto weighted = [](const RelVariable& r) {
            return r.recursive && (r.recursive->kind == PathKind::WEIGHTED_SHORTEST ||
                                      r.recursive->kind == PathKind::ALL_WEIGHTED_SHORTEST);
        };
        if (entry && entry->pathCost) {
            return entry->pathCost; // a path value after WITH
        }
        const RelVariable* rel = nullptr;
        if (entry && entry->kind == Entry::Kind::REL && weighted(*entry->rel)) {
            rel = entry->rel.get();
        } else if (entry && entry->kind == Entry::Kind::PATH) {
            for (const auto& r : entry->path->rels) {
                if (weighted(*r)) {
                    if (rel) {
                        throw BinderException("COST of a path with several weighted parts.");
                    }
                    rel = r.get();
                }
            }
        }
        if (rel) {
            return expr::column(0, TypeID::DOUBLE, rel->costColumn());
        }
        if (entry && (entry->kind == Entry::Kind::REL || entry->kind == Entry::Kind::PATH ||
                         entry->value->type.id() == TypeID::PATH)) {
            throw BinderException("COST is only defined for weighted shortest paths.");
        }
    }
    if (processor::findTableFunction(name)) {
        throw BinderException(f.name + " is a table function; call it with CALL.");
    }
    for (const auto& a : f.args) {
        if (a->kind == parser::ExprKind::LAMBDA) {
            return bindLambdaCall(f, scope);
        }
    }
    // RL-07: no window function inside an aggregate's argument.
    const char* outerWindowProblem = windowProblem_;
    if (FunctionRegistry::instance().hasAggregate(name)) {
        windowProblem_ = "Window functions are not allowed inside an aggregate's argument.";
    }
    struct RestoreProblem {
        const char*& slot;
        const char* value;
        ~RestoreProblem() { slot = value; }
    } restoreProblem{windowProblem_, outerWindowProblem};
    std::vector<ExprPtr> args;
    for (const auto& a : f.args) {
        // COUNT(n) of a node / rel counts its non-NULL IDs (no need to build the value).
        if (name == "COUNT" && f.args.size() == 1 && a->kind == parser::ExprKind::VARIABLE) {
            const auto* entry = scope.find(a->as<parser::VariableExpr>().name);
            if (entry && entry->kind == Entry::Kind::NODE) {
                args.push_back(expr::column(0, TypeID::INTERNAL_ID, entry->node->idColumn()));
                continue;
            }
            if (entry && entry->kind == Entry::Kind::REL && !entry->rel->recursive) {
                args.push_back(expr::column(0, TypeID::INTERNAL_ID, entry->rel->idColumn()));
                continue;
            }
        }
        args.push_back(bindExpr(*a, scope));
    }
    // Aggregates: the expression module's registry is the single source (built-in and
    // registered by other modules).
    if (FunctionRegistry::instance().hasAggregate(name)) {
        for (const auto& a : args) {
            bool nested = false;
            visit(a, [&](const ExprPtr& x) { nested |= x->kind == ExprKind::AGGREGATE; });
            if (nested) {
                throw BinderException("Aggregate function calls cannot be nested.");
            }
        }
        return expr::aggregate(name, std::move(args), f.distinct);
    }
    if (f.distinct) {
        throw BinderException("DISTINCT is only allowed in aggregate functions.");
    }
    if (isWindowOnlyFunction(name)) {
        try {
            return expr::function(f.name, args); // a user function of that name
        } catch (const BinderException&) {
            throw BinderException(name + " is a window function: it needs an OVER clause.");
        }
    }
    return expr::function(f.name, std::move(args));
}

ExprPtr Binder::bindExpr(const parser::Expr& e, const Scope& scope) {
    limits::checkStack("The expression");
    using K = parser::ExprKind;
    switch (e.kind) {
    case K::LITERAL: return bindLiteral(e.as<parser::LiteralExpr>());
    case K::PARAMETER: {
        const auto& name = e.as<parser::ParameterExpr>().name;
        auto it = options_.parameterTypes.find(name);
        LogicalType type = it == options_.parameterTypes.end() ? LogicalType(TypeID::ANY) : it->second;
        parameters_[name] = type;
        parameterReads_++;
        return expr::parameter(name, type);
    }
    case K::VARIABLE: {
        const auto& name = e.as<parser::VariableExpr>().name;
        if (auto it = lambdaVars_.find(name); it != lambdaVars_.end()) {
            return expr::lambdaVar(it->second.first, it->second.second, name);
        }
        const auto* entry = scope.find(name);
        if (!entry) {
            throw BinderException("Variable " + name + " is not in scope.");
        }
        return variableValue(*entry);
    }
    case K::PROPERTY: return bindProperty(e.as<parser::PropertyExpr>(), scope);
    case K::ALL_PROPERTIES:
        throw BinderException("n.* is only allowed as a WITH or RETURN item.");
    case K::LIST: {
        std::vector<ExprPtr> elements;
        for (const auto& x : e.as<parser::ListExpr>().elements) {
            elements.push_back(bindExpr(*x, scope));
        }
        return expr::list(std::move(elements));
    }
    case K::MAP: {
        std::vector<std::string> names;
        std::vector<ExprPtr> values;
        for (const auto& entry : e.as<parser::MapExpr>().entries) {
            names.push_back(entry.key);
            values.push_back(bindExpr(*entry.value, scope));
        }
        return expr::structOf(std::move(names), std::move(values));
    }
    case K::UNARY: {
        const auto& u = e.as<parser::UnaryExpr>();
        auto x = bindExpr(*u.operand, scope);
        switch (u.op) {
        case parser::UnaryOp::NOT: return expr::notOf(x);
        case parser::UnaryOp::NEGATE: return expr::function("NEGATE", {x});
        case parser::UnaryOp::PLUS: return x;
        case parser::UnaryOp::FACTORIAL: return expr::function("FACTORIAL", {x});
        case parser::UnaryOp::IS_NULL: return expr::isNull(x);
        case parser::UnaryOp::IS_NOT_NULL: return expr::isNotNull(x);
        }
        break;
    }
    case K::BINARY: {
        const auto& b = e.as<parser::BinaryExpr>();
        if (b.op == parser::BinaryOp::IN && b.right->kind == K::SUBQUERY &&
            b.right->as<parser::SubqueryExpr>().subquery == parser::SubqueryKind::COLLECT) {
            return bindBodySubquery(b.right->as<parser::SubqueryExpr>(), scope, b.left.get()); // RL-02
        }
        // Comparing node / rel variables compares their IDs.
        auto idOf = [&](const parser::Expr& x) -> ExprPtr {
            if (x.kind != K::VARIABLE) {
                return nullptr;
            }
            const auto* entry = scope.find(x.as<parser::VariableExpr>().name);
            if (!entry || (entry->kind != Entry::Kind::NODE && entry->kind != Entry::Kind::REL)) {
                return nullptr;
            }
            return expr::column(0, TypeID::INTERNAL_ID, entry->kind == Entry::Kind::NODE
                                                            ? entry->node->idColumn()
                                                            : entry->rel->idColumn());
        };
        using B = parser::BinaryOp;
        bool isCmp = b.op == B::EQ || b.op == B::NE || b.op == B::LT || b.op == B::LE ||
                     b.op == B::GT || b.op == B::GE;
        ExprPtr l, r;
        if (isCmp) {
            l = idOf(*b.left);
            r = idOf(*b.right);
            if (!l || !r) {
                l = r = nullptr;
            }
        }
        if (!l) {
            l = bindExpr(*b.left, scope);
            r = bindExpr(*b.right, scope);
        }
        switch (b.op) {
        case B::OR: return expr::orOf(l, r);
        case B::XOR: return expr::xorOf(l, r);
        case B::AND: return expr::andOf(l, r);
        case B::EQ: return expr::comparison(CmpOp::EQ, l, r);
        case B::NE: return expr::comparison(CmpOp::NE, l, r);
        case B::LT: return expr::comparison(CmpOp::LT, l, r);
        case B::LE: return expr::comparison(CmpOp::LE, l, r);
        case B::GT: return expr::comparison(CmpOp::GT, l, r);
        case B::GE: return expr::comparison(CmpOp::GE, l, r);
        case B::BIT_OR: return expr::function("|", {l, r});
        case B::BIT_AND: return expr::function("&", {l, r});
        case B::SHIFT_LEFT: return expr::function("<<", {l, r});
        case B::SHIFT_RIGHT: return expr::function(">>", {l, r});
        case B::ADD: return expr::function("+", {l, r});
        case B::SUBTRACT: return expr::function("-", {l, r});
        case B::MULTIPLY: return expr::function("*", {l, r});
        case B::DIVIDE: return expr::function("/", {l, r});
        case B::MODULO: return expr::function("%", {l, r});
        case B::POWER: return expr::function("^", {l, r});
        case B::STARTS_WITH: return expr::function("STARTS_WITH", {l, r});
        case B::ENDS_WITH: return expr::function("ENDS_WITH", {l, r});
        case B::CONTAINS: return expr::function("CONTAINS", {l, r});
        case B::REGEX_MATCH: return expr::function("REGEXP_FULL_MATCH", {l, r});
        case B::IN: return expr::in(l, r);
        case B::OVERLAPS: return expr::function("OVERLAPS", {l, r});
        case B::PRECEDES: return expr::function("PRECEDES", {l, r});
        case B::SUCCEEDS: return expr::function("SUCCEEDS", {l, r});
        case B::IMMEDIATELY_PRECEDES: return expr::function("IMMEDIATELY_PRECEDES", {l, r});
        case B::IMMEDIATELY_SUCCEEDS: return expr::function("IMMEDIATELY_SUCCEEDS", {l, r});
        case B::EQUALS: return expr::function("EQUALS", {l, r});
        }
        break;
    }
    case K::FUNCTION_CALL: return bindFunction(e.as<parser::FunctionCallExpr>(), scope);
    case K::CASE: {
        const auto& c = e.as<parser::CaseExpr>();
        std::vector<std::pair<ExprPtr, ExprPtr>> whens;
        for (const auto& alt : c.alternatives) {
            whens.emplace_back(bindExpr(*alt.when, scope), bindExpr(*alt.then, scope));
        }
        ExprPtr elseExpr = c.elseExpr ? bindExpr(*c.elseExpr, scope) : nullptr;
        if (c.subject) {
            return expr::simpleCase(bindExpr(*c.subject, scope), std::move(whens), elseExpr);
        }
        return expr::caseWhen(std::move(whens), elseExpr);
    }
    case K::CAST: {
        const auto& c = e.as<parser::CastExpr>();
        return expr::cast(bindExpr(*c.operand, scope), bindType(c.type));
    }
    case K::SUBSCRIPT: {
        const auto& s = e.as<parser::SubscriptExpr>();
        return expr::subscript(bindExpr(*s.object, scope), bindExpr(*s.index, scope));
    }
    case K::SLICE: {
        const auto& s = e.as<parser::SliceExpr>();
        return expr::slice(bindExpr(*s.object, scope), s.from ? bindExpr(*s.from, scope) : nullptr,
            s.to ? bindExpr(*s.to, scope) : nullptr);
    }
    case K::LIST_COMPREHENSION: {
        const auto& c = e.as<parser::ListComprehensionExpr>();
        auto list = bindExpr(*c.list, scope);
        LogicalType element = TypeID::ANY;
        if (list->type.id() == TypeID::LIST || list->type.id() == TypeID::ARRAY) {
            element = list->type.childType();
        }
        auto withVar = [&](const parser::Expr& body) {
            auto saved = lambdaVars_;
            auto id = nextLambdaVar_++;
            lambdaVars_[c.variable] = {id, element};
            auto bound = bindExpr(body, scope);
            lambdaVars_ = std::move(saved);
            return expr::lambda({id}, bound);
        };
        if (c.where) {
            list = expr::function("LIST_FILTER", {list, withVar(*c.where)});
        }
        if (c.projection) {
            list = expr::function("LIST_TRANSFORM", {list, withVar(*c.projection)});
        }
        return list;
    }
    case K::QUANTIFIER: {
        const auto& q = e.as<parser::QuantifierExpr>();
        auto list = bindExpr(*q.list, scope);
        LogicalType element = TypeID::ANY;
        if (list->type.id() == TypeID::LIST || list->type.id() == TypeID::ARRAY) {
            element = list->type.childType();
        }
        auto saved = lambdaVars_;
        auto id = nextLambdaVar_++;
        lambdaVars_[q.variable] = {id, element};
        auto pred = bindExpr(*q.where, scope);
        lambdaVars_ = std::move(saved);
        expr::Quantifier kind = expr::Quantifier::ALL;
        switch (q.quantifier) {
        case parser::QuantifierKind::ALL: kind = expr::Quantifier::ALL; break;
        case parser::QuantifierKind::ANY: kind = expr::Quantifier::ANY; break;
        case parser::QuantifierKind::NONE: kind = expr::Quantifier::NONE; break;
        case parser::QuantifierKind::SINGLE: kind = expr::Quantifier::SINGLE; break;
        }
        return expr::quantifier(kind, list, id, pred);
    }
    case K::SUBQUERY: {
        const char* outer = windowProblem_;
        windowProblem_ = "Window functions are only allowed in RETURN and WITH items and in their ORDER BY.";
        struct Restore {
            const char*& slot;
            const char* value;
            ~Restore() { slot = value; }
        } restore{windowProblem_, outer};
        return bindSubquery(e.as<parser::SubqueryExpr>(), scope);
    }
    case K::PATTERN_COMPREHENSION:
        throw NotImplementedException("Pattern comprehensions are not supported yet.");
    case K::LAMBDA:
        throw BinderException("A lambda expression is only allowed as a function argument.");
    }
    throw InternalException("unknown expression kind");
}

} // namespace creekdb::binder
