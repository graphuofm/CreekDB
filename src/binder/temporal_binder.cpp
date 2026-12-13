// Temporal binding hooks (owner: temporal). Valid-time qualifiers of MATCH clauses and single
// queries (guide/10 TQ-01, TQ-04, TQ-09, TQ-10) become conditions on the valid-time columns of every
// pattern node and rel whose table declares VALID TIME (TD-03), so a MATCH ... AT VALID TIME t sees
// exactly the snapshot G(t): a version is visible iff vf <= t < vt (vt NULL = +infinity), and a rel
// row is only produced together with its end nodes, which carry their own conditions (TD-05).
// Tables without VALID TIME are not filtered (guide/10 §0: they behave like plain tables).

#include <algorithm>
#include <cctype>
#include <limits>
#include <set>

#include "binder/binder.h"
#include "binder/temporal_path.h"
#include "binder/temporal_sequenced.h"
#include "expression/evaluator.h"
#include "expression/expr.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "parser/parser.h"
#include "parser/printer.h"

namespace creekdb::binder {

namespace {

std::string upperName(std::string_view s) {
    std::string r(s);
    std::transform(r.begin(), r.end(), r.begin(), [](unsigned char c) { return std::toupper(c); });
    return r;
}

struct TemporalColumns {
    bool any = false; // some table of the variable has the columns
    bool mixed = false; // and some has not: its rows hold at every instant (withoutValidTime)
    std::string first, second;
};

// The valid-time (or event-time) column names shared by the tables of a variable.
TemporalColumns columnsOf(const catalog::Catalog& catalog, const std::vector<const catalog::TableEntry*>& tables,
    bool eventTime, const std::string& variable) {
    TemporalColumns c;
    bool without = false;
    for (const auto* t : tables) {
        const auto& d = t->temporal;
        const bool has = eventTime ? d.hasEventTime() : d.hasValidTime();
        if (!has) {
            without = true;
            continue;
        }
        const auto first = t->findProperty(eventTime ? d.eventTime : d.validFrom)->name;
        const auto second = eventTime ? std::string() : t->findProperty(d.validTo)->name;
        if (c.any && (first != c.first || second != c.second)) {
            throw NotImplementedException("The tables of " + variable +
                                          " name their time columns differently.");
        }
        c = TemporalColumns{true, false, first, second};
    }
    if (c.any && without) {
        if (eventTime) {
            throw NotImplementedException("Variable " + variable + " mixes tables with and without EVENT TIME.");
        }
        c.mixed = true;
    }
    (void)catalog;
    return c;
}

// In a variable over tables with and without VALID TIME: true on the rows of the tables without,
// which hold at every instant. The test is on the table, not on a NULL start: in a table with VALID
// TIME a NULL start is never valid (V20, CT-1), as in a pattern over that table alone.
template <typename Variable>
ExprPtr withoutValidTime(Variable& var, const std::vector<const catalog::TableEntry*>& tables) {
    std::vector<ExprPtr> names;
    for (const auto* t : tables) {
        if (!t->temporal.hasValidTime()) {
            names.push_back(expr::literal(Value(t->name)));
        }
    }
    var.label = true;
    return expr::in(expr::column(0, TypeID::STRING, var.labelColumn()), expr::list(std::move(names)));
}

std::vector<const catalog::TableEntry*> nodeTablesOf(const catalog::Catalog& catalog, const NodeVariable& n) {
    std::vector<const catalog::TableEntry*> out;
    for (auto t : n.tables) {
        out.push_back(&catalog.getTable(t));
    }
    return out;
}

std::vector<const catalog::TableEntry*> relTablesOf(const catalog::Catalog& catalog, const RelVariable& r) {
    std::vector<const catalog::TableEntry*> out;
    for (auto c : r.connections) {
        const auto* t = catalog.findRelTableOfConnection(c);
        if (t && std::find(out.begin(), out.end(), t) == out.end()) {
            out.push_back(t);
        }
    }
    return out;
}

// A constant of system time as microseconds.
int64_t systemTimeOf(const Value& v, const char* what) {
    switch (v.isNull() ? TypeID::ANY : v.type().id()) {
    case TypeID::TIMESTAMP:
    case TypeID::INT64:
        return v.get<int64_t>();
    case TypeID::INT32:
        return v.get<int32_t>();
    case TypeID::DATE:
        return int64_t{v.get<int32_t>()} * 86'400'000'000;
    default:
        throw BinderException(std::string(what) + " needs a TIMESTAMP (or microseconds), got " + v.toString() + ".");
    }
}

std::string nameOf(const std::string& written, const std::string& id) {
    return written.empty() ? "(anonymous " + id + ")" : written;
}

// A bound of a valid-time column (integer, DATE or TIMESTAMP) as a number, for ordering.
__int128 timeOrdinal(const Value& v) {
    switch (v.type().id()) {
    case TypeID::INT8: return v.get<int8_t>();
    case TypeID::INT16: return v.get<int16_t>();
    case TypeID::INT32:
    case TypeID::DATE: return v.get<int32_t>();
    case TypeID::UINT8: return v.get<uint8_t>();
    case TypeID::UINT16: return v.get<uint16_t>();
    case TypeID::UINT32: return v.get<uint32_t>();
    case TypeID::UINT64: return v.get<uint64_t>();
    default: return v.get<int64_t>();
    }
}

} // namespace

void Binder::addRecursiveValidity(RelVariable& rel, const std::function<ExprPtr(const ExprPtr&, const ExprPtr&)>& valid) {
    auto& info = *rel.recursive;
    if (!info.relVar) {
        info.relVar = std::make_shared<RelVariable>();
        info.relVar->id = uniqueId("", "_r");
        info.relVar->connections = rel.connections;
    }
    if (!info.nodeVar) {
        info.nodeVar = std::make_shared<NodeVariable>();
        info.nodeVar->id = uniqueId("", "_n");
        for (auto c : rel.connections) {
            const auto* conn = catalog_.findRelTableOfConnection(c)->findConnection(c);
            for (auto t : {conn->src, conn->dst}) {
                if (std::find(info.nodeVar->tables.begin(), info.nodeVar->tables.end(), t) == info.nodeVar->tables.end()) {
                    info.nodeVar->tables.push_back(t);
                }
            }
        }
    }
    auto add = [](ExprPtr& target, const ExprPtr& condition) { target = target ? expr::andOf(target, condition) : condition; };
    const auto relTables = relTablesOf(catalog_, *info.relVar);
    const auto relColumns = columnsOf(catalog_, relTables, false, nameOf(rel.name, rel.id));
    if (relColumns.any) {
        const auto from = relProperty(*info.relVar, relColumns.first);
        const auto ok = valid(from, relProperty(*info.relVar, relColumns.second));
        add(info.relPredicate, relColumns.mixed ? expr::orOf(withoutValidTime(*info.relVar, relTables), ok) : ok);
    }
    const auto nodeTables = nodeTablesOf(catalog_, *info.nodeVar);
    const auto nodeColumns = columnsOf(catalog_, nodeTables, false, nameOf(rel.name, rel.id));
    if (nodeColumns.any) {
        const auto from = nodeProperty(*info.nodeVar, nodeColumns.first);
        const auto ok = valid(from, nodeProperty(*info.nodeVar, nodeColumns.second));
        add(info.nodePredicate, nodeColumns.mixed ? expr::orOf(withoutValidTime(*info.nodeVar, nodeTables), ok) : ok);
    }
}

void Binder::bindTemporalQualifiers(const std::vector<parser::TemporalQualifier>& own, BoundMatch& match,
    Scope& scope) {
    std::vector<const parser::TemporalQualifier*> all;
    if (queryQualifiers_) {
        for (const auto& q : *queryQualifiers_) {
            all.push_back(&q);
        }
    }
    for (const auto& q : own) {
        all.push_back(&q);
    }
    bindSystemTime(own, scope);
    // TQ-01: CALL valid_time = t is the default of a MATCH without a valid-time qualifier.
    const bool qualified = std::any_of(all.begin(), all.end(), [](const parser::TemporalQualifier* q) {
        using K = parser::TemporalQualifierKind;
        return q->kind == K::AT_VALID_TIME || q->kind == K::DURING_VALID_TIME || q->kind == K::THROUGHOUT_VALID_TIME ||
               q->kind == K::ALL_VERSIONS;
    });
    if (!qualified && !options_.sessionValidTime.empty() && !sequencedQuery_) {
        auto timeFor = [&](const LogicalType& type) {
            const auto& text = options_.sessionValidTime;
            if (type.isInteger()) {
                return expr::castIfNeeded(expr::literal(Value(static_cast<int64_t>(std::stoll(text)))), type);
            }
            return expr::cast(expr::literal(Value(text)), type);
        };
        auto validAt = [&](const ExprPtr& from, const ExprPtr& to) {
            const auto at = timeFor(from->type);
            return expr::andOf(expr::comparison(CmpOp::LE, from, at), expr::orOf(expr::isNull(to), expr::comparison(CmpOp::LT, at, to)));
        };
        for (auto& n : match.graph.nodes) {
            const auto tables = nodeTablesOf(catalog_, *n);
            auto c = columnsOf(catalog_, tables, false, nameOf(n->name, n->id));
            if (c.any) {
                const auto ok = validAt(nodeProperty(*n, c.first), nodeProperty(*n, c.second));
                match.predicates.push_back(c.mixed ? expr::orOf(withoutValidTime(*n, tables), ok) : ok);
            }
        }
        for (auto& r : match.graph.rels) {
            if (r->recursive) {
                if (!r->recursive->temporal) { // A temporal path has its own idea of time.
                    addRecursiveValidity(*r, validAt);
                }
                continue;
            }
            const auto tables = relTablesOf(catalog_, *r);
            auto c = columnsOf(catalog_, tables, false, nameOf(r->name, r->id));
            if (c.any) {
                const auto ok = validAt(relProperty(*r, c.first), relProperty(*r, c.second));
                match.predicates.push_back(c.mixed ? expr::orOf(withoutValidTime(*r, tables), ok) : ok);
            }
        }
    }
    for (const auto* q : all) {
        using K = parser::TemporalQualifierKind;
        if (q->kind == K::SYSTEM_TIME_FROM_TO || q->kind == K::SYSTEM_TIME_BETWEEN) { // TQ-05
            if (waitsForParameter(*q->first, scope) || waitsForParameter(*q->second, scope)) {
                continue;
            }
            int64_t from = systemTimeOf(constantValue(*q->first, scope, "FOR SYSTEM TIME"), "FOR SYSTEM TIME");
            const Value toValue = constantValue(*q->second, scope, "FOR SYSTEM TIME");
            std::optional<int64_t> to;
            if (!toValue.isNull()) {
                const int64_t t = systemTimeOf(toValue, "FOR SYSTEM TIME");
                // BETWEEN includes its end: [a, b + 1), saturated.
                to = q->kind == K::SYSTEM_TIME_BETWEEN && t < INT64_MAX ? t + 1 : t;
                if (*to <= from) { // SQL:2011: FROM a TO b with a >= b (BETWEEN with a > b) is empty
                    from = INT64_MAX;
                    to = INT64_MIN;
                }
            }
            match.systemRange = std::make_pair(from, to);
            continue;
        }
        if (q->kind != K::AT_VALID_TIME && q->kind != K::DURING_VALID_TIME &&
            q->kind != K::THROUGHOUT_VALID_TIME) {
            continue; // FOR ALL VERSIONS: no condition; system time: bindSystemTime
        }
        auto arg = bindExpr(*q->first, scope);
        // TQ-10 / TO-03 / TE-05: a time per row (UNWIND $times AS t ... AT VALID TIME t) is a snapshot
        // sequence: all elements' conditions become one range on t, which the planner runs as a range
        // join (the times sorted once, every version binary-searching its interval).
        if (q->kind == K::AT_VALID_TIME && bindSnapshotSequence(arg, match)) {
            continue;
        }
        // The conditions on one variable's [from, to). Conjuncts are separate so that the planner
        // can fuse them into the scan and prune by zone maps (TE-01, TO-01); a constant period gets
        // bounds of that shape besides the exact predicate.
        auto exact = [&](const ExprPtr& from, const ExprPtr& to) -> ExprPtr {
            if (q->kind == K::AT_VALID_TIME) {
                return expr::andOf(expr::comparison(CmpOp::LE, from, arg), expr::orOf(expr::isNull(to), expr::comparison(CmpOp::LT, arg, to)));
            }
            return expr::function(q->kind == K::DURING_VALID_TIME ? "OVERLAPS" : "CONTAINS", {expr::function("PERIOD", {from, to}), arg});
        };
        // `always`: in a mixed variable, the rows of its tables without VALID TIME.
        auto condition = [&](ExprPtr from, ExprPtr to, ExprPtr always) {
            if (always) { // One predicate: rows of the tables without the period pass it.
                match.predicates.push_back(expr::orOf(always, exact(from, to)));
                return;
            }
            if (q->kind == K::AT_VALID_TIME) {
                match.predicates.push_back(expr::comparison(CmpOp::LE, from, arg));
                match.predicates.push_back(expr::orOf(expr::isNull(to), expr::comparison(CmpOp::LT, arg, to)));
                return;
            }
            match.predicates.push_back(exact(from, to));
            if (!arg->isConstant() || arg->type.id() != TypeID::PERIOD ||
                (from->type.id() != TypeID::INT64 && from->type.id() != TypeID::TIMESTAMP)) {
                return;
            }
            Value constant;
            try {
                EvalContext ctx;
                constant = evaluateConstant(*arg, ctx);
            } catch (const Exception&) {
                return; // the exact predicate reports it at run time
            }
            if (constant.isNull()) {
                return;
            }
            const auto bound = [&](int child) { return expr::literal(Value::fixed(from->type, constant.children()[child].get<int64_t>())); };
            const bool unbounded = constant.children()[1].get<int64_t>() == std::numeric_limits<int64_t>::max();
            if (q->kind == K::DURING_VALID_TIME) {
                if (!unbounded) {
                    match.predicates.push_back(expr::comparison(CmpOp::LT, from, bound(1)));
                }
                match.predicates.push_back(expr::orOf(expr::isNull(to), expr::comparison(CmpOp::LT, bound(0), to)));
            } else {
                match.predicates.push_back(expr::comparison(CmpOp::LE, from, bound(0)));
                if (!unbounded) {
                    match.predicates.push_back(expr::orOf(expr::isNull(to), expr::comparison(CmpOp::LE, bound(1), to)));
                }
            }
        };
        for (auto& n : match.graph.nodes) {
            const auto tables = nodeTablesOf(catalog_, *n);
            auto c = columnsOf(catalog_, tables, false, nameOf(n->name, n->id));
            if (c.any) {
                condition(nodeProperty(*n, c.first), nodeProperty(*n, c.second),
                    c.mixed ? withoutValidTime(*n, tables) : nullptr);
            }
        }
        for (auto& r : match.graph.rels) {
            if (r->recursive) {
                if (r->recursive->temporal) {
                    throw NotImplementedException("Valid-time qualifiers on temporal paths are not supported.");
                }
                // The snapshot of a variable-length pattern is a filter on every rel and every
                // intermediate node. Masks are computed once, so the time cannot depend on the row.
                if (!arg->isConstant() && arg->kind != ExprKind::PARAMETER) {
                    throw NotImplementedException("A valid time per row on a variable-length relationship is not "
                                                  "supported; use a constant or a parameter.");
                }
                addRecursiveValidity(*r, exact);
                continue;
            }
            const auto tables = relTablesOf(catalog_, *r);
            auto c = columnsOf(catalog_, tables, false, nameOf(r->name, r->id));
            if (c.any) {
                condition(relProperty(*r, c.first), relProperty(*r, c.second),
                    c.mixed ? withoutValidTime(*r, tables) : nullptr);
            }
        }
    }
}

bool Binder::bindSnapshotSequence(const ExprPtr& time, BoundMatch& match) {
    // A column of an earlier clause, compared without a cast; anything else stays per variable.
    if (time->kind != ExprKind::COLUMN) {
        return false;
    }
    std::vector<ExprPtr> from, to;
    for (auto& n : match.graph.nodes) {
        auto c = columnsOf(catalog_, nodeTablesOf(catalog_, *n), false, nameOf(n->name, n->id));
        if (c.mixed) {
            return false;
        }
        if (c.any) {
            from.push_back(nodeProperty(*n, c.first));
            to.push_back(nodeProperty(*n, c.second));
        }
    }
    for (auto& r : match.graph.rels) {
        if (r->recursive) {
            return false; // refused by the caller's per-variable path
        }
        auto c = columnsOf(catalog_, relTablesOf(catalog_, *r), false, nameOf(r->name, r->id));
        if (c.mixed) {
            return false;
        }
        if (!c.any) {
            continue;
        }
        from.push_back(relProperty(*r, c.first));
        to.push_back(relProperty(*r, c.second));
    }
    if (from.empty()) {
        return true; // no table with VALID TIME: nothing to filter (guide/10 §0)
    }
    const LogicalType& type = from[0]->type;
    if (type != time->type) {
        return false;
    }
    Value infinity;
    switch (type.id()) {
    case TypeID::INT64:
    case TypeID::TIMESTAMP:
        infinity = Value::fixed(type, std::numeric_limits<int64_t>::max());
        break;
    case TypeID::INT32:
    case TypeID::DATE:
        infinity = Value::fixed(type, std::numeric_limits<int32_t>::max());
        break;
    default:
        return false;
    }
    for (size_t i = 0; i < from.size(); i++) {
        if (from[i]->type != type || to[i]->type != type) {
            return false;
        }
    }
    // A NULL start is never valid, a NULL end is +infinity. COALESCE keeps GREATEST and LEAST NULL
    // free: a NULL start gives lower = infinity, and t < upper <= infinity then rejects t = infinity.
    auto lit = expr::literal(infinity);
    ExprPtr lower = from.size() == 1 ? from[0] : expr::function("COALESCE", {from[0], lit});
    ExprPtr upper = expr::function("COALESCE", {to[0], lit});
    for (size_t i = 1; i < from.size(); i++) {
        lower = expr::function("GREATEST", {lower, expr::function("COALESCE", {from[i], lit})});
        upper = expr::function("LEAST", {upper, expr::function("COALESCE", {to[i], lit})});
    }
    match.predicates.push_back(expr::comparison(CmpOp::GE, time, lower));
    match.predicates.push_back(expr::comparison(CmpOp::LT, time, upper));
    return true;
}

void Binder::bindSystemTime(const std::vector<parser::TemporalQualifier>& qualifiers, Scope& scope) {
    for (const auto& q : qualifiers) {
        using K = parser::TemporalQualifierKind;
        if (q.kind != K::AS_OF_SYSTEM_TIME || waitsForParameter(*q.first, scope)) {
            continue;
        }
        const int64_t t = systemTimeOf(constantValue(*q.first, scope, "AS OF SYSTEM TIME"), "AS OF SYSTEM TIME");
        if (asOfSystemTime_ && *asOfSystemTime_ != t) {
            throw NotImplementedException("A query reads one system time; it names two.");
        }
        asOfSystemTime_ = t;
    }
}

std::shared_ptr<const TemporalPathInfo> Binder::bindTemporalPath(const parser::TemporalPathSpec& spec,
    const RelVariable& rel, const Scope& scope) {
    using PM = parser::TemporalPathMode;
    auto info = std::make_shared<TemporalPathInfo>();
    const std::string var = nameOf(rel.name, rel.id);
    switch (spec.mode) {
    case PM::REACH: info->mode = TemporalPathMode::REACH; break;
    case PM::EARLIEST: info->mode = TemporalPathMode::EARLIEST; break;
    case PM::LATEST: info->mode = TemporalPathMode::LATEST; break;
    case PM::FASTEST: info->mode = TemporalPathMode::FASTEST; break;
    case PM::SHORTEST: info->mode = TemporalPathMode::SHORTEST; break;
    case PM::WSHORTEST: info->mode = TemporalPathMode::WSHORTEST; break;
    case PM::INTERVAL: info->mode = TemporalPathMode::INTERVAL; break;
    }
    info->nonStrict = spec.nonStrict;
    if (rel.direction == Direction::BOTH) {
        throw BinderException("The temporal path pattern " + var + " needs a direction (-> or <-).");
    }
    auto tables = relTablesOf(catalog_, rel);
    if (tables.empty()) {
        throw BinderException("The temporal path pattern " + var + " matches no relationship table.");
    }
    const bool interval = info->mode == TemporalPathMode::INTERVAL;
    auto c = columnsOf(catalog_, tables, !interval, var);
    if (!c.any) {
        throw BinderException("The relationships of the temporal path pattern " + var + " need " +
                              (interval ? "VALID TIME (their availability)." : "EVENT TIME."));
    }
    if (interval) {
        info->validFrom = c.first;
        info->validTo = c.second;
    } else {
        info->timeProperty = c.first;
    }
    info->timeType = tables[0]->findProperty(c.first)->type;
    if (info->mode == TemporalPathMode::WSHORTEST) {
        info->weightProperty = spec.weightProperty;
        for (const auto* t : tables) {
            const auto* w = t->findProperty(spec.weightProperty);
            if (!w || !w->type.isNumeric()) {
                throw BinderException("WSHORTEST needs a numeric property " + spec.weightProperty +
                                      " of " + t->name + ".");
            }
        }
    }
    auto addParam = [&](const char* name, const parser::ExprPtr& e) {
        if (e) {
            info->params.push_back({name, bindExpr(*e, scope), rel.id + "._T_" + name});
        }
    };
    addParam("from", spec.from);
    addParam("by", spec.by);
    addParam("deadline", spec.deadline);
    addParam("wait", spec.wait);
    addParam("within", spec.within);
    if (spec.duration) {
        // A bare name that is not a variable names a relationship property.
        if (spec.duration->kind == parser::ExprKind::VARIABLE &&
            !scope.find(spec.duration->as<parser::VariableExpr>().name)) {
            info->durationProperty = spec.duration->as<parser::VariableExpr>().name;
            for (const auto* t : tables) {
                const auto* d = t->findProperty(info->durationProperty);
                if (!d || !d->type.isInteger()) {
                    throw BinderException("DURATION " + info->durationProperty +
                                          " must be an integer property of " + t->name + ".");
                }
            }
        } else {
            addParam("duration", spec.duration);
        }
    }
    if (info->mode == TemporalPathMode::LATEST) {
        if (!info->param("by")) {
            throw BinderException("TEMPORAL LATEST needs BY d (the arrival deadline).");
        }
    } else if (!info->param("from")) {
        throw BinderException("The temporal path pattern " + var + " needs FROM t0.");
    }
    if (info->param("within") && (info->param("wait") || info->param("deadline"))) {
        throw BinderException("WITHIN (towards the past) cannot be combined with WAIT or DEADLINE.");
    }
    info->arrivalColumn = rel.id + "._ARRIVAL";
    if (info->mode == TemporalPathMode::LATEST || info->mode == TemporalPathMode::FASTEST) {
        info->departureColumn = rel.id + "._DEPARTURE";
    }
    if (info->mode == TemporalPathMode::FASTEST) {
        info->travelColumn = rel.id + "._TRAVEL";
    }
    if (info->mode == TemporalPathMode::WSHORTEST) {
        info->costColumn = rel.id + "._COST";
    }
    return info;
}

std::pair<Value, Value> Binder::bindPortion(const parser::PortionSpec& portion,
    const std::vector<const catalog::TableEntry*>& tables, const Scope& scope) {
    std::optional<LogicalType> type;
    for (const auto* t : tables) {
        if (!t->temporal.hasValidTime()) {
            throw BinderException("FOR PORTION OF VALID TIME needs VALID TIME on " + t->name + ".");
        }
        const auto& vt = t->findProperty(t->temporal.validFrom)->type;
        if (type && *type != vt) {
            throw BinderException("FOR PORTION OF: the valid-time columns of the targets differ in type.");
        }
        type = vt;
    }
    if (!type) {
        throw BinderException("FOR PORTION OF needs a target.");
    }
    if (waitsForParameter(*portion.from, scope) || (portion.to && waitsForParameter(*portion.to, scope))) {
        return {Value::null(*type), Value::null(*type)};
    }
    auto bound = [&](const parser::ExprPtr& e, const char* what) {
        const Value v = constantValue(*e, scope, what);
        if (v.isNull()) {
            return Value::null(*type);
        }
        EvalContext ctx;
        return evaluateConstant(*expr::castIfNeeded(expr::literal(v), *type), ctx);
    };
    auto from = bound(portion.from, "FOR PORTION OF ... FROM");
    if (from.isNull()) {
        throw BinderException("FOR PORTION OF ... FROM must not be NULL.");
    }
    auto to = bound(portion.to, "FOR PORTION OF ... TO");
    // [FROM, TO) must be a real period: an inverted or empty portion would leave overlapping or
    // zero-length versions (P6 makes start > end an error for PERIOD as well).
    if (!to.isNull() && timeOrdinal(to) <= timeOrdinal(from)) {
        throw BinderException("FOR PORTION OF VALID TIME: FROM must be before TO, got FROM " + from.toString() +
                              " TO " + to.toString() + ".");
    }
    return {from, to};
}

std::shared_ptr<SequencedInfo> Binder::bindSequencedRows(const parser::SequencedSpec& spec,
    const BoundSingleQuery& bound, QueryPart& part, Scope& scope) {
    if (!bound.parts.empty() || !part.updates.empty()) {
        throw NotImplementedException("SEQUENCED queries with WITH or updating clauses are not supported yet.");
    }
    auto info = std::make_shared<SequencedInfo>();
    info->coalesce = !spec.uncoalesced;
    // The valid period of every pattern element with VALID TIME, each variable once.
    std::vector<ExprPtr> periods;
    std::set<std::string> seen;
    BoundMatch* last = nullptr;
    for (auto& r : part.reading) {
        auto* m = std::get_if<BoundMatch>(&r);
        if (!m) {
            continue; // UNWIND, CALL, LOAD FROM rows hold at every instant
        }
        if (m->optional) {
            throw NotImplementedException("SEQUENCED queries with OPTIONAL MATCH are not supported yet.");
        }
        last = m;
        for (const auto& n : m->graph.nodes) {
            auto c = columnsOf(catalog_, nodeTablesOf(catalog_, *n), false, nameOf(n->name, n->id));
            if (c.any && seen.insert(n->id).second) {
                periods.push_back(expr::function("PERIOD", {nodeProperty(*n, c.first), nodeProperty(*n, c.second)}));
            }
        }
        for (const auto& rel : m->graph.rels) {
            auto c = columnsOf(catalog_, relTablesOf(catalog_, *rel), false, nameOf(rel->name, rel->id));
            if (!c.any || !seen.insert(rel->id).second) {
                continue;
            }
            if (rel->recursive) {
                throw NotImplementedException("SEQUENCED over variable-length relationships with VALID TIME "
                                              "is not supported yet.");
            }
            periods.push_back(expr::function("PERIOD", {relProperty(*rel, c.first), relProperty(*rel, c.second)}));
        }
    }
    if (!last || periods.empty()) {
        throw BinderException("SEQUENCED needs a MATCH with a node or relationship of a table with VALID TIME.");
    }
    if (spec.during && !waitsForParameter(*spec.during, scope)) {
        Value d = constantValue(*spec.during, scope, "SEQUENCED DURING");
        if (d.type().id() != TypeID::PERIOD || d.isNull()) {
            throw BinderException("SEQUENCED DURING expects a PERIOD, got " + d.type().toString() + ".");
        }
        const auto& end = d.children()[1];
        info->domain = std::make_pair(d.children()[0].get<int64_t>(),
            end.isNull() ? std::numeric_limits<int64_t>::max() : end.get<int64_t>());
        periods.push_back(expr::literal(d));
    }
    // _valid = the intersection; NULL (no row) when empty (P2).
    ExprPtr valid = periods[0];
    for (size_t i = 1; i < periods.size(); i++) {
        valid = expr::function("PERIOD_INTERSECT", {valid, periods[i]});
    }
    last->predicates.push_back(expr::isNotNull(valid));
    BoundUnwind unwind;
    unwind.list = expr::list({valid});
    unwind.elementType = valid->type;
    unwind.column = newColumn();
    info->inputColumn = unwind.column;
    info->validType = valid->type;
    Entry e;
    e.kind = Entry::Kind::VALUE;
    e.value = expr::column(0, valid->type, unwind.column);
    part.reading.emplace_back(std::move(unwind));
    scope.put("_valid", e);
    return info;
}

void Binder::finishSequenced(const std::shared_ptr<SequencedInfo>& info, BoundProjection& projection) {
    auto& items = projection.items;
    auto isValid = [&](const ProjectionItem& i) { return isSequencedValid(*info, i); };
    info->outputColumn = std::find_if(items.begin(), items.end(), isValid)->column;
    info->aggregating = projection.aggregating;
    // ORDER BY _valid reads the result's column: a hidden copy of the input would stop rows coalescing.
    for (auto& key : projection.orderBy) {
        key.expr = rewrite(key.expr, [&](const ExprPtr& x) -> ExprPtr {
            return x->kind == ExprKind::COLUMN && x->name == info->inputColumn ? expr::column(0, x->type, info->outputColumn) : x;
        });
    }
    auto hasAggregate = [](const ExprPtr& e) {
        bool found = false;
        visit(e, [&](const ExprPtr& x) { found |= x->kind == ExprKind::AGGREGATE; });
        return found;
    };
    if (projection.aggregating &&
        std::all_of(items.begin(), items.end(), [&](const ProjectionItem& i) {
            return isValid(i) || hasAggregate(i.expr);
        })) {
        // Ungrouped: an instant without rows still has one result row, with the aggregates of the
        // empty set (count 0, every other aggregate NULL, as the snapshot query gives).
        info->fillGaps = true;
        for (const auto& i : items) {
            if (isValid(i)) {
                continue;
            }
            auto empty = rewrite(i.expr, [](const ExprPtr& x) -> ExprPtr {
                if (x->kind != ExprKind::AGGREGATE) {
                    return x;
                }
                const std::string name = x->aggregate ? x->aggregate->name : x->name;
                if (name == "COUNT" || name == "COUNT_STAR") {
                    return expr::castIfNeeded(expr::literal(Value(int64_t{0})), x->type);
                }
                return expr::literal(Value::null(x->type));
            });
            EvalContext ctx;
            Value v;
            try {
                v = evaluateConstant(*expr::castIfNeeded(empty, i.expr->type), ctx);
            } catch (const Exception&) {
                throw NotImplementedException("SEQUENCED: cannot compute " + i.alias + " for an instant without rows.");
            }
            info->gapValues.emplace_back(i.column, std::move(v));
        }
    }
    projection.sequenced = info;
}

ExprPtr Binder::bindTemporalReachable(const parser::FunctionCallExpr& f, const Scope& scope) {
    if (f.args.size() < 4 || f.args.size() > 5 || f.args[0]->kind != parser::ExprKind::VARIABLE ||
        f.args[1]->kind != parser::ExprKind::VARIABLE) {
        throw BinderException("TEMPORAL_REACHABLE(a, b, t0, t1 [, rel tables]) takes two node variables and two times.");
    }
    const auto& a = f.args[0]->as<parser::VariableExpr>().name;
    const auto& b = f.args[1]->as<parser::VariableExpr>().name;
    for (const auto* v : {&a, &b}) {
        const auto* e = scope.find(*v);
        if (!e || e->kind != Entry::Kind::NODE) {
            throw BinderException("TEMPORAL_REACHABLE: " + *v + " is not a node variable in scope.");
        }
    }
    // The graph: the named rel tables, else every rel table with EVENT TIME.
    std::vector<std::string> tables;
    if (f.args.size() == 5) {
        const Value v = constantValue(*f.args[4], scope, "TEMPORAL_REACHABLE rel tables");
        if (v.type().id() == TypeID::STRING) {
            tables.push_back(v.str());
        } else if (v.type().id() == TypeID::LIST) {
            for (const auto& x : v.children()) {
                tables.push_back(x.str());
            }
        } else {
            throw BinderException("TEMPORAL_REACHABLE: rel tables must be a name or a list of names.");
        }
    } else {
        for (const auto* t : catalog_.tables()) {
            if (t->isRel() && t->temporal.hasEventTime()) {
                tables.push_back(t->name);
            }
        }
    }
    if (tables.empty()) {
        throw BinderException("TEMPORAL_REACHABLE needs a relationship table with EVENT TIME.");
    }
    std::string labels;
    for (const auto& t : tables) {
        labels += (labels.empty() ? "`" : "|`") + t + "`";
    }
    // Written as a subquery; the binder and planner do the rest: the input rows, one batch.
    const std::string text = "RETURN EXISTS { MATCH (`" + a + "`)-[:" + labels + "* TEMPORAL EARLIEST FROM " +
                             parser::toString(*f.args[2]) + " DEADLINE " + parser::toString(*f.args[3]) +
                             " 0..4294967295]->(`" + b + "`) }";
    auto statements = parser::parse(text);
    const auto& query = statements.at(0)->as<parser::QueryStatement>();
    const auto& ret = static_cast<const parser::ReturnClause&>(*query.parts.at(0).clauses.at(0));
    return bindSubquery(ret.body.items.at(0).expr->as<parser::SubqueryExpr>(), scope);
}

ExprPtr Binder::bindEntityHistory(const std::string& name, const parser::FunctionCallExpr& f, const Scope& scope) {
    const size_t want = name == "HISTORY" ? 1 : name == "VALUE_AT" ? 2 : name == "PROPERTY_HISTORY" ? 1 : 4;
    if (f.args.size() != want) {
        throw BinderException(name + " takes " + std::to_string(want) + " argument(s).");
    }
    // HISTORY(x), or a property x.p first.
    const parser::Expr* variable = f.args[0].get();
    std::string property;
    if (name != "HISTORY") {
        if (f.args[0]->kind != parser::ExprKind::PROPERTY) {
            throw BinderException(name + ": the first argument must be a property of a node or relationship, like n.balance.");
        }
        const auto& p = f.args[0]->as<parser::PropertyExpr>();
        variable = p.object.get();
        property = p.name;
    }
    const Entry* entry = variable->kind == parser::ExprKind::VARIABLE ?
                             scope.find(variable->as<parser::VariableExpr>().name) :
                             nullptr;
    if (!entry || (entry->kind != Entry::Kind::NODE && entry->kind != Entry::Kind::REL) ||
        (entry->kind == Entry::Kind::REL && entry->rel->recursive)) {
        throw BinderException(name + " needs a node or relationship variable of the pattern.");
    }
    const bool node = entry->kind == Entry::Kind::NODE;
    const auto tables = node ? nodeTablesOf(catalog_, *entry->node) : relTablesOf(catalog_, *entry->rel);
    const std::string var = variable->as<parser::VariableExpr>().name;
    auto c = columnsOf(catalog_, tables, false, var);
    if (!c.any) {
        throw BinderException(name + ": the table of " + var + " has no VALID TIME.");
    }
    const LogicalType timeType = tables[0]->findProperty(tables[0]->temporal.validFrom)->type;
    auto ids = expr::column(0, TypeID::INTERNAL_ID, node ? entry->node->idColumn() : entry->rel->idColumn());
    auto typeOnly = [](const LogicalType& t) { return expr::literal(Value::null(t)); };
    if (name == "HISTORY") {
        auto value = variableValue(*entry);
        return expr::function("_HISTORY", {typeOnly(LogicalType::list(value->type)), ids});
    }
    const LogicalType valueType = (node ? nodeProperty(*entry->node, property) : relProperty(*entry->rel, property))->type;
    auto prop = expr::literal(Value(property));
    const LogicalType point = timeType.id() == TypeID::DATE ? TypeID::DATE :
                              timeType.id() == TypeID::TIMESTAMP ? TypeID::TIMESTAMP : TypeID::INT64;
    if (name == "VALUE_AT") {
        return expr::function("_VALUE_AT",
            {typeOnly(valueType), ids, prop, expr::castIfNeeded(bindExpr(*f.args[1], scope), timeType)});
    }
    if (name == "PROPERTY_HISTORY") {
        auto element = LogicalType::structOf({StructField("valid", LogicalType::period(point.id())),
            StructField("value", valueType)});
        return expr::function("_PROPERTY_HISTORY", {typeOnly(LogicalType::list(element)), ids, prop});
    }
    auto element = LogicalType::structOf({StructField("t", timeType), StructField("value", valueType)});
    auto step = bindExpr(*f.args[3], scope);
    if (step->type.id() != TypeID::INTERVAL) {
        step = expr::castIfNeeded(step, TypeID::INT64);
    }
    return expr::function("_PROPERTY_SERIES",
        {typeOnly(LogicalType::list(element)), ids, prop, expr::castIfNeeded(bindExpr(*f.args[1], scope), timeType),
            expr::castIfNeeded(bindExpr(*f.args[2], scope), timeType), step});
}

ExprPtr Binder::bindTemporalPseudoFunction(const parser::FunctionCallExpr& f, const Scope& scope) {
    const auto name = upperName(f.name);
    if (name == "TEMPORAL_REACHABLE") {
        return bindTemporalReachable(f, scope);
    }
    if (name == "SESSIONS" || name == "SESSION_WINDOWS") {
        // TA-04: events at most gap apart form one session. [t, t + gap) per event, coalesced (TE-04):
        // two meet or overlap iff their times are at most gap apart. A session is [first, last + gap).
        if (f.args.size() != 2) {
            throw BinderException(name + "(time, gap) takes the event time and the largest gap inside a session.");
        }
        auto ts = bindExpr(*f.args[0], scope);
        auto gap = bindExpr(*f.args[1], scope);
        return expr::aggregate("COALESCE_PERIODS", {expr::function("PERIOD", {ts, expr::function("+", {ts, gap})})}, false);
    }
    if (name == "HISTORY" || name == "VALUE_AT" || name == "PROPERTY_HISTORY" || name == "PROPERTY_SERIES") {
        return bindEntityHistory(name, f, scope);
    }
    // TT-09: ARRIVAL, DEPARTURE, TRAVEL_TIME, WAITS, IS_TIME_RESPECTING of a path; COST of a temporal
    // one. An optimising TEMPORAL pattern has the answer in its columns; everything else reads the
    // event times of the path's rels.
    if (name == "ARRIVAL" || name == "DEPARTURE" || name == "TRAVEL_TIME" || name == "COST" || name == "WAITS" ||
        name == "IS_TIME_RESPECTING") {
        if (f.args.empty()) {
            return nullptr;
        }
        const Entry* entry = f.args[0]->kind == parser::ExprKind::VARIABLE ?
                                 scope.find(f.args[0]->as<parser::VariableExpr>().name) :
                                 nullptr;
        const std::string var = f.args[0]->kind == parser::ExprKind::VARIABLE ?
                                    f.args[0]->as<parser::VariableExpr>().name :
                                    std::string("the path");
        std::vector<const RelVariable*> rels; // of the pattern
        if (entry && entry->kind == Entry::Kind::REL && entry->rel->recursive) {
            rels.push_back(entry->rel.get());
        } else if (entry && entry->kind == Entry::Kind::PATH) {
            for (const auto& r : entry->path->rels) {
                rels.push_back(r.get());
            }
        }
        const TemporalPathInfo* t = nullptr;
        for (const auto* r : rels) {
            if (r->recursive && r->recursive->temporal) {
                if (t) {
                    throw BinderException(name + "(" + var + "): the path has several temporal parts.");
                }
                t = r->recursive->temporal.get();
            }
        }
        const std::string* column = !t ? nullptr :
                                    name == "ARRIVAL"   ? &t->arrivalColumn :
                                    name == "DEPARTURE" ? &t->departureColumn :
                                    name == "COST"      ? &t->costColumn :
                                    name == "TRAVEL_TIME" ? &t->travelColumn :
                                                            nullptr;
        if (column && !column->empty() && f.args.size() == 1) {
            const LogicalType type = name == "COST"        ? LogicalType(TypeID::DOUBLE) :
                                     name == "TRAVEL_TIME" ? LogicalType(TypeID::INT64) :
                                                             t->timeType;
            return expr::column(0, type, *column);
        }
        if (name == "COST") {
            if (t) {
                throw BinderException("COST(" + var + ") is not defined for this temporal path mode.");
            }
            return nullptr; // COST of a weighted shortest path
        }
        if (t && t->mode != TemporalPathMode::REACH) {
            throw BinderException(name + "(" + var + ") is not defined for this temporal path mode.");
        }
        // The second argument names the time property (needed when the tables are not known, e.g.
        // after WITH) or, for IS_TIME_RESPECTING, says strict (default) or not.
        std::string property;
        bool strict = true;
        for (size_t i = 1; i < f.args.size(); ++i) {
            const Value v = constantValue(*f.args[i], scope, name.c_str());
            if (v.type().id() == TypeID::STRING) {
                property = v.str();
            } else if (v.type().id() == TypeID::BOOL && name == "IS_TIME_RESPECTING") {
                strict = v.get<bool>();
            } else {
                throw BinderException(name + ": unexpected argument " + v.toString() + ".");
            }
        }
        if (property.empty()) {
            std::vector<const catalog::TableEntry*> tables;
            for (const auto* r : rels) {
                for (const auto* owner : relTablesOf(catalog_, *r)) {
                    tables.push_back(owner);
                }
            }
            auto c = columnsOf(catalog_, tables, true, var);
            if (!c.any) {
                throw BinderException(name + "(" + var + ") needs the path's rel tables to declare EVENT TIME, or the "
                                                          "time property as second argument.");
            }
            property = c.first;
        }
        auto path = bindExpr(*f.args[0], scope);
        if (path->type.id() != TypeID::PATH) {
            throw BinderException(name + " takes a path, got " + path->type.toString() + ".");
        }
        auto times = expr::function("PROPERTIES", {expr::function("RELS", {path}), expr::literal(Value(property))});
        // A pattern written against the arrows travels from its last rel to its first.
        const bool backward = !rels.empty() && std::all_of(rels.begin(), rels.end(), [](const RelVariable* r) {
            return r->direction == Direction::BACKWARD;
        });
        if (backward) {
            times = expr::function("LIST_REVERSE", {times});
        }
        const std::string fn = name == "ARRIVAL"     ? "_PATH_ARRIVAL" :
                               name == "DEPARTURE"   ? "_PATH_DEPARTURE" :
                               name == "TRAVEL_TIME" ? "_PATH_TRAVEL_TIME" :
                               name == "WAITS"       ? "_PATH_WAITS" :
                               strict                ? "_PATH_RESPECTING" :
                                                       "_PATH_RESPECTING_NONSTRICT";
        return expr::function(fn, {times});
    }
    const bool valid = name == "VALID_PERIOD" || name == "VALID_FROM" || name == "VALID_TO";
    const bool tx = name == "TX_PERIOD" || name == "TX_FROM" || name == "TX_TO";
    if (!valid && !tx && name != "EVENT_TIME") {
        return nullptr;
    }
    if (f.args.size() != 1 || f.args[0]->kind != parser::ExprKind::VARIABLE) {
        throw BinderException(name + " takes one node or relationship variable.");
    }
    const auto& var = f.args[0]->as<parser::VariableExpr>().name;
    const auto* entry = scope.find(var);
    if (!entry || (entry->kind != Entry::Kind::NODE && entry->kind != Entry::Kind::REL)) {
        throw BinderException(name + " takes one node or relationship variable, " + var + " is not.");
    }
    const bool node = entry->kind == Entry::Kind::NODE;
    auto tables = node ? nodeTablesOf(catalog_, *entry->node) : relTablesOf(catalog_, *entry->rel);
    if (tx) { // TT-07: the hidden columns of a system-versioned table (TD-06)
        if (std::none_of(tables.begin(), tables.end(), [](const auto* t) { return t->temporal.systemVersioning; })) {
            throw BinderException("The table of " + var + " is not system-versioned.");
        }
        auto column = [&](bool from) {
            return node ? nodeTxColumn(*entry->node, from) : relTxColumn(*entry->rel, from);
        };
        if (name == "TX_PERIOD") {
            return expr::function("PERIOD", {column(true), column(false)});
        }
        return column(name == "TX_FROM");
    }
    auto c = columnsOf(catalog_, tables, !valid, var);
    if (!c.any) {
        throw BinderException("The table of " + var + " has no " + (valid ? "VALID TIME." : "EVENT TIME."));
    }
    auto prop = [&](const std::string& col) {
        return node ? nodeProperty(*entry->node, col) : relProperty(*entry->rel, col);
    };
    if (name == "EVENT_TIME" || name == "VALID_FROM") {
        return prop(c.first);
    }
    if (name == "VALID_TO") {
        return prop(c.second);
    }
    return expr::function("PERIOD", {prop(c.first), prop(c.second)});
}

} // namespace creekdb::binder
