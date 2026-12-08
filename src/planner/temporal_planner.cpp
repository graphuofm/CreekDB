#include "planner/temporal_planner.h"

#include <algorithm>
#include <cmath>

#include "binder/temporal_path.h"
#include "binder/temporal_sequenced.h"
#include "expression/evaluator.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "processor/expr_adapter.h"
#include "processor/operator/scan.h"
#include "storage/table_data.h"
#include "storage/transaction.h"
#include "temporal/time_stats.h"
#include "temporal/paths.h"
#include "temporal/sequenced.h"
#include "temporal/interval_join.h"
#include "temporal/temporal_extend.h"
#include "temporal/window_aggregate.h"

namespace creekdb::planner {

TemporalExtendPlan temporalExtend(processor::OperatorPtr child, double inputRows,
    const binder::RelVariable& rel, bool fromLeft, const std::string& dstColumn,
    const catalog::Catalog& catalog, const processor::GraphReader* reader) {
    const auto& info = *rel.recursive;
    const auto& t = *info.temporal;
    using binder::TemporalPathMode;
    temporal::TemporalExtendSpec spec;
    spec.mode = t.mode;
    for (auto c : rel.connections) {
        const auto* owner = catalog.findRelTableOfConnection(c);
        if (std::find(spec.relTables.begin(), spec.relTables.end(), owner->name) == spec.relTables.end()) {
            spec.relTables.push_back(owner->name);
        }
        const auto* conn = owner->findConnection(c);
        for (auto n : {conn->src, conn->dst}) {
            const auto& name = catalog.getTable(n).name;
            if (std::find(spec.nodeTables.begin(), spec.nodeTables.end(), name) == spec.nodeTables.end()) {
                spec.nodeTables.push_back(name);
            }
        }
    }
    spec.timeProperty = t.timeProperty;
    spec.weightProperty = t.weightProperty;
    spec.validFrom = t.validFrom;
    spec.validTo = t.validTo;
    spec.durationProperty = t.durationProperty;
    spec.timeType = t.timeType;
    const bool forward = (rel.direction == binder::Direction::FORWARD) == fromLeft;
    spec.dir = forward ? temporal::PathDirection::OUT : temporal::PathDirection::IN;
    spec.strict = !t.nonStrict;
    spec.lower = static_cast<int64_t>(info.lower);
    spec.upper = static_cast<int64_t>(info.upper);
    spec.semantics = info.semantic == binder::PathSemantic::TRAIL   ? temporal::PathSemantics::TRAIL :
                     info.semantic == binder::PathSemantic::ACYCLIC ? temporal::PathSemantics::ACYCLIC :
                                                                      temporal::PathSemantics::WALK;
    const auto& from = fromLeft ? *rel.left : *rel.right;
    const auto& to = fromLeft ? *rel.right : *rel.left;
    spec.srcColumn = from.idColumn();
    spec.dstColumn = dstColumn;
    spec.lengthColumn = rel.lengthColumn();
    for (const auto& p : t.params) {
        spec.paramColumns[p.name] = p.column;
    }
    spec.arrivalColumn = t.arrivalColumn;
    spec.departureColumn = t.departureColumn;
    spec.travelColumn = t.travelColumn;
    spec.costColumn = t.costColumn;
    spec.dstTables = to.tables;
    if (rel.whole) { // the value of e / p: only the enumerating form knows its paths
        if (t.mode != TemporalPathMode::REACH) {
            throw PlannerException("The path of a TEMPORAL " + std::string(t.mode == TemporalPathMode::EARLIEST ? "EARLIEST" : "optimising") +
                                   " pattern is not available: it keeps the best time per node, not a path. "
                                   "Use ARRIVAL / DEPARTURE / TRAVEL_TIME / COST, or `* TEMPORAL FROM t` to enumerate paths.");
        }
        spec.nodesColumn = rel.nodesColumn();
        spec.relsColumn = rel.relsColumn();
    }
    // TO-04: the Pareto modes are exact for monotone rules only (WAIT, WITHIN are not).
    const bool pareto = t.mode == TemporalPathMode::LATEST || t.mode == TemporalPathMode::FASTEST ||
                        t.mode == TemporalPathMode::SHORTEST || t.mode == TemporalPathMode::WSHORTEST;
    if (pareto && (t.param("wait") || t.param("within"))) {
        temporal::requireParetoLegal(t.param("wait") ? temporal::TimeRule::WAIT : temporal::TimeRule::BWD_WINDOW);
    }
    if (t.mode == TemporalPathMode::INTERVAL && (t.param("wait") || t.param("within"))) {
        throw PlannerException("TEMPORAL INTERVAL takes FROM, DEADLINE and DURATION only.");
    }
    // PL-T15: rows per input row = sum over hops h of (rels per vertex)^h x the fraction of time
    // sequences a path can use: with a fraction f of the rels inside the admissible window, h ordered
    // draws fit with probability f^h / h!. f comes from the time histogram when FROM (and DEADLINE)
    // are constants, else one half; the optimising modes give at most one row per vertex.
    double perSeed = 10;
    if (reader) {
        double edges = 0, vertices = 0;
        for (auto c : rel.connections) {
            edges += static_cast<double>(reader->numRows(c));
        }
        for (auto n : from.tables) {
            vertices += static_cast<double>(reader->numRows(n));
        }
        double usable = 0.5;
        const auto* begin = t.param("from");
        const auto* deadline = t.param("deadline");
        if (begin && begin->expr->kind == ExprKind::LITERAL && !t.timeProperty.empty() && edges > 0) {
            if (const auto t0 = temporal::timeValueOf(begin->expr->value, t.timeType)) {
                std::optional<int64_t> until;
                if (deadline && deadline->expr->kind == ExprKind::LITERAL) {
                    until = temporal::timeValueOf(deadline->expr->value, t.timeType);
                }
                double inside = 0;
                for (auto c : rel.connections) {
                    const auto* owner = catalog.findRelTableOfConnection(c);
                    const auto* prop = owner->findProperty(t.timeProperty);
                    auto h = temporal::timeHistogram(*reader, c, prop->id);
                    inside += (until ? h->rowsAtOrBelow(*until) : static_cast<double>(h->nonNull)) - h->rowsAtOrBelow(*t0);
                }
                usable = std::clamp(inside / edges, 0.0, 1.0);
            }
        }
        if (t.param("wait") || t.param("within")) {
            usable = std::min(usable, 0.5);
        }
        const double d = vertices > 0 ? usable * edges / vertices : 0;
        double sum = 0, power = 1, factorial = 1;
        for (uint64_t h = 1; h <= std::min<uint64_t>(info.upper, 64); ++h) {
            power *= d;
            factorial *= static_cast<double>(h);
            if (h >= info.lower || t.mode != TemporalPathMode::REACH) {
                sum += power / factorial;
            }
        }
        perSeed = t.mode == TemporalPathMode::REACH ? sum : std::min(sum, vertices);
    }
    const double rows = inputRows * perSeed;
    return TemporalExtendPlan{std::make_unique<temporal::TemporalExtend>(std::move(child), std::move(spec)), rows};
}

TemporalExtendPlan sequencedSplit(processor::OperatorPtr child, double inputRows,
    const binder::SequencedInfo& info) {
    // Each row is cut at the endpoints inside its period; a few pieces per row on typical data.
    return {std::make_unique<temporal::SequencedSplit>(std::move(child), info.inputColumn), inputRows * 4};
}

TemporalExtendPlan sequencedFinish(processor::OperatorPtr child, double inputRows,
    const binder::SequencedInfo& info) {
    temporal::SequencedFinishSpec spec;
    spec.validColumn = info.outputColumn;
    spec.coalesce = info.coalesce;
    spec.fillGaps = info.fillGaps;
    spec.domain = info.domain;
    spec.gapValues = info.gapValues;
    return {std::make_unique<temporal::SequencedFinish>(std::move(child), std::move(spec)), inputRows};
}

std::optional<HopWindowPlan> hopWindowPlan(const binder::BoundUnwind& unwind, const binder::BoundProjection& projection) {
    const auto& list = unwind.list;
    if (list->kind != ExprKind::FUNCTION || !list->function || list->function->name != "HOP_WINDOWS" ||
        list->children.size() != 3 || !projection.aggregating || projection.distinct) {
        return std::nullopt;
    }
    auto lengthOf = [](const ExprPtr& e) -> int64_t {
        if (!e->isConstant()) {
            return -1;
        }
        EvalContext ctx;
        const Value v = evaluateConstant(*e, ctx);
        if (v.isNull() || v.children()[0].get<int32_t>() != 0) {
            return -1;
        }
        return v.children()[1].get<int32_t>() * int64_t{86'400'000'000} + v.children()[2].get<int64_t>();
    };
    HopWindowPlan plan;
    plan.column = unwind.column;
    plan.size = lengthOf(list->children[1]);
    plan.slide = lengthOf(list->children[2]);
    if (plan.size <= 0 || plan.slide <= 0) {
        return std::nullopt;
    }
    plan.marker = expr::function("PERIOD", {list->children[0], list->children[0]});
    // w may only be a grouping key by itself; aggregates: COUNT and integer SUM of expressions
    // without w.
    auto readsWindow = [&](const ExprPtr& e) {
        bool found = false;
        visit(e, [&](const ExprPtr& x) { found |= x->kind == ExprKind::COLUMN && x->name == plan.column; });
        return found;
    };
    bool windowKey = false;
    for (const auto& item : projection.items) {
        if (item.node || item.rel) {
            continue;
        }
        if (item.expr->kind == ExprKind::COLUMN && item.expr->name == plan.column) {
            windowKey = true;
            plan.keyColumn = item.column;
            continue;
        }
        bool ok = true;
        visit(item.expr, [&](const ExprPtr& x) {
            if (x->kind != ExprKind::AGGREGATE) {
                return;
            }
            const std::string name = x->aggregate ? x->aggregate->name : x->name;
            const bool countLike = name == "COUNT" || name == "COUNT_STAR";
            const bool sum = name == "SUM" && x->children.size() == 1 && x->children[0]->type.isInteger() &&
                             x->children[0]->type.id() != TypeID::UINT64;
            ok = ok && !x->distinct && (countLike || sum);
        });
        if (!ok || readsWindow(item.expr)) {
            return std::nullopt;
        }
    }
    for (const auto& k : projection.orderBy) {
        bool aggregate = false;
        visit(k.expr, [&](const ExprPtr& x) { aggregate |= x->kind == ExprKind::AGGREGATE; });
        if (aggregate) {
            return std::nullopt; // ORDER BY sum(x) with an aggregate of its own: the general path
        }
    }
    if (!windowKey) {
        return std::nullopt;
    }
    return plan;
}

TemporalExtendPlan hopWindowAggregate(processor::OperatorPtr child, double rows, std::vector<std::string> keys,
    std::vector<processor::AggregateSpec> aggregates, const HopWindowPlan& plan) {
    return {std::make_unique<temporal::HopWindowAggregate>(std::move(child), std::move(keys), plan.keyColumn,
                std::move(aggregates), plan.size, plan.slide),
        rows};
}

std::vector<ExprPtr> fuseTemporalScan(processor::PhysicalOperator& scan, const std::vector<binder::PropertyColumn>& properties,
    const std::vector<catalog::table_id_t>& tables, std::vector<ExprPtr>& predicates, const catalog::Catalog& catalog,
    const processor::GraphReader* reader) {
    auto* table = dynamic_cast<processor::ScanTable*>(&scan);
    if (!table || tables.empty()) {
        return {};
    }
    auto entryOf = [&](catalog::table_id_t t) -> const catalog::TableEntry& {
        const auto* rel = catalog.findRelTableOfConnection(t);
        return rel ? *rel : catalog.getTable(t);
    };
    // The variable's VALID TIME columns, by column name.
    std::vector<const binder::PropertyColumn*> timeColumns;
    for (const auto& p : properties) {
        bool everywhere = true;
        for (size_t t = 0; t < tables.size(); ++t) {
            const auto& d = entryOf(tables[t]).temporal;
            everywhere = everywhere && d.hasValidTime() && (p.perTable[t] == d.validFrom || p.perTable[t] == d.validTo);
        }
        if (everywhere) {
            timeColumns.push_back(&p);
        }
    }
    auto isTime = [&](const std::string& c) {
        return std::any_of(timeColumns.begin(), timeColumns.end(), [&](const auto* p) { return p->column == c; });
    };
    std::vector<ExprPtr> fused, rest;
    for (const auto& p : predicates) {
        bool ok = p->type.id() == TypeID::BOOL;
        bool any = false;
        visit(p, [&](const ExprPtr& x) {
            if (x->kind == ExprKind::COLUMN) {
                any = true;
                ok = ok && isTime(x->name);
            }
            ok = ok && x->kind != ExprKind::AGGREGATE && x->kind != ExprKind::SUBQUERY && x->kind != ExprKind::LAMBDA;
        });
        (ok && any ? fused : rest).push_back(p);
    }
    // AS OF: in the kernel when every table has TX columns and one was rebuilt for that time. A table
    // whose last change is not after it is read from the current store with no time test (TO-02); in a
    // scan of versioned and other tables LIVE_COLUMN is exact on its own.
    std::optional<int64_t> asOf;
    bool allVersioned = reader != nullptr;
    for (auto t : tables) {
        allVersioned = allVersioned && entryOf(t).temporal.systemVersioning;
    }
    if (allVersioned) {
        for (auto t : tables) {
            if (const auto at = reader->rebuiltAsOf(t)) {
                asOf = at;
            }
        }
    }
    if (fused.empty() && !asOf) {
        return {};
    }
    const std::string base = scan.schema().names[0];
    const std::string liveName = base + "#live", fromName = base + "#tx_from", toName = base + "#tx_to";
    auto hiddenAll = [&](processor::property_id_t column) { return std::vector<processor::property_id_t>(tables.size(), column); };
    processor::ScanRowFilter filter;
    processor::Schema schema;
    schema.add(base, TypeID::INTERNAL_ID);
    filter.columns.push_back({liveName, LogicalType(TypeID::BOOL), hiddenAll(asOf ? storage::BASE_LIVE_COLUMN : storage::LIVE_COLUMN)});
    schema.add(liveName, TypeID::BOOL);
    // What runs over every offset, as one expression: deleted rows hold old values, so a conjunct that
    // could raise an error on them runs on the rows that pass instead.
    ExprPtr first = expr::column(0, TypeID::BOOL, liveName);
    if (asOf) {
        const LogicalType time(TypeID::TIMESTAMP);
        const auto at = expr::literal(Value::fixed(time, *asOf));
        filter.columns.push_back({fromName, time, hiddenAll(storage::TX_FROM_COLUMN)});
        schema.add(fromName, time);
        filter.columns.push_back({toName, time, hiddenAll(storage::TX_TO_COLUMN)});
        schema.add(toName, time);
        const auto from = expr::column(0, time, fromName);
        const auto to = expr::column(0, time, toName);
        first = expr::andOf(first, expr::comparison(CmpOp::LE, from, at));
        first = expr::andOf(first, expr::orOf(expr::isNull(to), expr::comparison(CmpOp::LT, at, to)));
        table->addZoneFilter({hiddenAll(storage::TX_FROM_COLUMN), processor::GraphReader::ZoneOp::LE, Value::fixed(time, *asOf), {}});
    }
    for (const auto* p : timeColumns) {
        filter.columns.push_back({p->column, p->type, p->perTable});
        schema.add(p->column, p->type);
    }
    ExprPtr residual;
    for (const auto& p : fused) {
        if (p->mayThrow()) {
            residual = residual ? expr::andOf(residual, p) : p;
        } else {
            first = expr::andOf(first, p);
        }
    }
    filter.predicate = processor::physicalExpr(first, schema);
    if (residual) {
        filter.residual = processor::physicalExpr(residual, schema);
    }
    table->setRowFilter(std::move(filter));
    predicates = std::move(rest);
    return fused;
}

std::optional<RelTimeCheck> takeRelTimeCheck(const binder::RelVariable& rel, std::vector<ExprPtr>& predicates,
    std::vector<ExprPtr>& moved, const catalog::Catalog& catalog, bool batched) {
    if (rel.recursive || rel.connections.empty() || batched) {
        return std::nullopt;
    }
    // The rel's time columns: the same names in every table, 64 bits (TD-03).
    std::string fromName, toName;
    LogicalType timeType;
    for (auto c : rel.connections) {
        const auto* owner = catalog.findRelTableOfConnection(c);
        const auto& t = owner->temporal;
        if (!t.hasValidTime()) {
            return std::nullopt;
        }
        const auto* vf = owner->findProperty(t.validFrom);
        const auto* vt = owner->findProperty(t.validTo);
        const std::string f = rel.id + "." + vf->name, e = rel.id + "." + vt->name;
        if (vf->type != vt->type || (vf->type.id() != TypeID::INT64 && vf->type.id() != TypeID::TIMESTAMP) ||
            (!fromName.empty() && (fromName != f || toName != e || timeType != vf->type))) {
            return std::nullopt;
        }
        fromName = f;
        toName = e;
        timeType = vf->type;
    }
    if (!rel.findProperty(fromName) || !rel.findProperty(toName)) {
        return std::nullopt;
    }
    auto isColumn = [](const ExprPtr& e, const std::string& name) { return e->kind == ExprKind::COLUMN && e->name == name; };
    auto noColumns = [](const ExprPtr& e) {
        bool none = true;
        visit(e, [&](const ExprPtr& x) { none = none && x->kind != ExprKind::COLUMN && x->kind != ExprKind::SUBQUERY && x->kind != ExprKind::AGGREGATE; });
        return none;
    };
    // `to IS NULL OR arg op to`: the argument, or null.
    auto endBound = [&](const ExprPtr& c, CmpOp op) -> ExprPtr {
        if (c->kind == ExprKind::OR && c->children[0]->kind == ExprKind::IS_NULL && isColumn(c->children[0]->children[0], toName) &&
            c->children[1]->kind == ExprKind::COMPARISON && c->children[1]->cmp == op && isColumn(c->children[1]->children[1], toName)) {
            return c->children[1]->children[0];
        }
        return nullptr;
    };
    auto startBound = [&](const ExprPtr& c, CmpOp op) -> ExprPtr {
        return c->kind == ExprKind::COMPARISON && c->cmp == op && isColumn(c->children[0], fromName) ? c->children[1] : nullptr;
    };
    RelTimeCheck out;
    std::vector<size_t> take;
    // DURING / THROUGHOUT: the exact predicate on PERIOD(from, to).
    for (size_t i = 0; i < predicates.size() && !out.arg; ++i) {
        const auto& p = predicates[i];
        if (p->kind != ExprKind::FUNCTION || !p->function || p->children.size() != 2 || p->children[1]->type.id() != TypeID::PERIOD ||
            !noColumns(p->children[1])) {
            continue;
        }
        const std::string fn = p->function->name;
        const auto& period = p->children[0];
        if ((fn != "OVERLAPS" && fn != "CONTAINS") || period->kind != ExprKind::FUNCTION || !period->function ||
            period->function->name != "PERIOD" || period->children.size() != 2 || !isColumn(period->children[0], fromName) ||
            !isColumn(period->children[1], toName)) {
            continue;
        }
        out.check = fn == "OVERLAPS" ? temporal::ValidTimeCheck::OVERLAPS : temporal::ValidTimeCheck::CONTAINS;
        out.arg = p->children[1];
        take.push_back(i);
        // The bounds the binder writes next to it for zone maps, implied by the exact predicate.
        if (out.arg->isConstant()) {
            EvalContext ctx;
            const Value constant = evaluateConstant(*out.arg, ctx);
            if (constant.isNull()) {
                continue;
            }
            const auto bound = [&](int child) { return expr::literal(Value::fixed(timeType, constant.children()[child].get<int64_t>())); };
            for (size_t j = 0; j < predicates.size(); ++j) {
                const auto& c = predicates[j];
                const ExprPtr s = startBound(c, fn == "OVERLAPS" ? CmpOp::LT : CmpOp::LE);
                const ExprPtr e = endBound(c, fn == "OVERLAPS" ? CmpOp::LT : CmpOp::LE);
                if ((s && s->toString() == bound(fn == "OVERLAPS" ? 1 : 0)->toString()) ||
                    (e && e->toString() == bound(fn == "OVERLAPS" ? 0 : 1)->toString())) {
                    take.push_back(j);
                }
            }
        }
    }
    // AT: the two conjuncts the binder writes.
    if (!out.arg) {
        for (size_t i = 0; i < predicates.size() && !out.arg; ++i) {
            const ExprPtr s = startBound(predicates[i], CmpOp::LE);
            if (!s || !noColumns(s) || s->type != timeType) {
                continue;
            }
            for (size_t j = 0; j < predicates.size(); ++j) {
                const ExprPtr e = endBound(predicates[j], CmpOp::LT);
                if (e && e->toString() == s->toString()) {
                    out.check = temporal::ValidTimeCheck::AT;
                    out.arg = s;
                    take = {i, j};
                    break;
                }
            }
        }
        if (out.arg && out.arg->isConstant()) {
            EvalContext ctx;
            const Value constant = evaluateConstant(*out.arg, ctx);
            if (!constant.isNull()) {
                out.snapshot = constant;
            }
        }
    }
    if (!out.arg) {
        return std::nullopt;
    }
    std::sort(take.begin(), take.end());
    take.erase(std::unique(take.begin(), take.end()), take.end());
    std::vector<ExprPtr> rest;
    for (size_t i = 0; i < predicates.size(); ++i) {
        (std::binary_search(take.begin(), take.end(), i) ? moved : rest).push_back(predicates[i]);
    }
    predicates = std::move(rest);
    return out;
}

double validTimeSelectivity(std::vector<ExprPtr>& predicates, const std::map<std::string, binder::NodeVariable*>& nodes,
    const std::map<std::string, binder::RelVariable*>& rels, const processor::GraphReader& reader) {
    // (vf <= t) pairs with (vt IS NULL OR t < vt) on the same variable and the same literal t.
    struct Bound {
        size_t index;
        Value t;
    };
    std::map<std::string, Bound> starts, ends; // by variable
    auto variableOf = [](const std::string& column) {
        const auto dot = column.find('.');
        return dot == std::string::npos ? std::string() : column.substr(0, dot);
    };
    std::map<std::string, std::string> startColumn, endColumn;
    for (size_t i = 0; i < predicates.size(); ++i) {
        const auto& p = predicates[i];
        if (p->kind == ExprKind::COMPARISON && p->cmp == CmpOp::LE && p->children[0]->kind == ExprKind::COLUMN &&
            p->children[1]->kind == ExprKind::LITERAL) {
            const auto v = variableOf(p->children[0]->name);
            starts.emplace(v, Bound{i, p->children[1]->value});
            startColumn.emplace(v, p->children[0]->name);
        } else if (p->kind == ExprKind::OR && p->children[0]->kind == ExprKind::IS_NULL &&
                   p->children[1]->kind == ExprKind::COMPARISON && p->children[1]->cmp == CmpOp::LT &&
                   p->children[1]->children[0]->kind == ExprKind::LITERAL && p->children[1]->children[1]->kind == ExprKind::COLUMN) {
            const auto v = variableOf(p->children[1]->children[1]->name);
            ends.emplace(v, Bound{i, p->children[1]->children[0]->value});
            endColumn.emplace(v, p->children[1]->children[1]->name);
        }
    }
    double selectivity = 1;
    std::vector<size_t> used;
    for (const auto& [v, start] : starts) {
        auto e = ends.find(v);
        if (e == ends.end() || !(e->second.t == start.t)) {
            continue;
        }
        // Tables of the variable and the two properties in each.
        std::vector<catalog::table_id_t> tables;
        const binder::PropertyColumn* from = nullptr;
        const binder::PropertyColumn* to = nullptr;
        if (auto n = nodes.find(v); n != nodes.end()) {
            tables = n->second->tables;
            from = n->second->findProperty(startColumn[v]);
            to = n->second->findProperty(endColumn[v]);
        } else if (auto r = rels.find(v); r != rels.end()) {
            tables = r->second->connections;
            from = r->second->findProperty(startColumn[v]);
            to = r->second->findProperty(endColumn[v]);
        }
        if (!from || !to) {
            continue;
        }
        const auto t = temporal::timeValueOf(start.t, from->type);
        if (!t) {
            continue;
        }
        double visible = 0, total = 0;
        for (size_t i = 0; i < tables.size(); ++i) {
            if (from->perTable[i] == catalog::INVALID_PROPERTY_ID || to->perTable[i] == catalog::INVALID_PROPERTY_ID) {
                continue;
            }
            auto started = temporal::timeHistogram(reader, tables[i], from->perTable[i]);
            auto ended = temporal::timeHistogram(reader, tables[i], to->perTable[i]);
            visible += std::max(0.0, started->rowsAtOrBelow(*t) - ended->rowsAtOrBelow(*t));
            total += static_cast<double>(started->rows);
        }
        selectivity *= total > 0 ? std::clamp(visible / total, 0.0, 1.0) : 1.0;
        used.push_back(start.index);
        used.push_back(e->second.index);
    }
    if (!used.empty()) {
        std::vector<ExprPtr> rest;
        for (size_t i = 0; i < predicates.size(); ++i) {
            if (std::find(used.begin(), used.end(), i) == used.end()) {
                rest.push_back(predicates[i]);
            }
        }
        predicates = std::move(rest);
    }
    return selectivity;
}

namespace {

// Leaves of a chain of PERIOD_INTERSECT.
void intersectLeaves(const ExprPtr& e, std::vector<ExprPtr>& out) {
    if (e->kind == ExprKind::FUNCTION && e->function && e->function->name == "PERIOD_INTERSECT") {
        intersectLeaves(e->children[0], out);
        intersectLeaves(e->children[1], out);
    } else {
        out.push_back(e);
    }
}

bool within(const ExprPtr& e, const processor::Schema& s) {
    bool inside = true, any = false;
    visit(e, [&](const ExprPtr& x) {
        if (x->kind == ExprKind::COLUMN) {
            any = true;
            inside = inside && s.contains(x->name);
        }
    });
    return any && inside;
}

ExprPtr intersectAll(const std::vector<ExprPtr>& leaves) {
    ExprPtr out = leaves[0];
    for (size_t i = 1; i < leaves.size(); ++i) {
        out = expr::function("PERIOD_INTERSECT", {out, leaves[i]});
    }
    return out;
}

} // namespace

std::optional<IntervalJoinPlan> takeIntervalJoin(std::vector<ExprPtr>& predicates, const processor::Schema& left,
    const processor::Schema& right) {
    for (size_t i = 0; i < predicates.size(); ++i) {
        const auto& p = predicates[i];
        std::vector<ExprPtr> leaves;
        if (p->kind == ExprKind::FUNCTION && p->function && p->function->name == "OVERLAPS" && p->children.size() == 2 &&
            p->children[0]->type.id() == TypeID::PERIOD && p->children[1]->type.id() == TypeID::PERIOD) {
            leaves = {p->children[0], p->children[1]};
        } else if (p->kind == ExprKind::IS_NOT_NULL) {
            const auto& inner = p->children[0];
            if (inner->kind == ExprKind::FUNCTION && inner->function && inner->function->name == "PERIOD_INTERSECT") {
                intersectLeaves(inner, leaves);
            }
        }
        if (leaves.size() < 2) {
            continue;
        }
        std::vector<ExprPtr> a, b;
        bool split = true;
        for (const auto& leaf : leaves) {
            if (within(leaf, left)) {
                a.push_back(leaf);
            } else if (within(leaf, right)) {
                b.push_back(leaf);
            } else {
                split = false;
            }
        }
        if (!split || a.empty() || b.empty()) {
            continue;
        }
        IntervalJoinPlan plan{intersectAll(a), intersectAll(b)};
        predicates.erase(predicates.begin() + static_cast<long>(i));
        return plan;
    }
    return std::nullopt;
}

processor::OperatorPtr intervalJoinOperator(processor::OperatorPtr left, processor::OperatorPtr right, const IntervalJoinPlan& plan) {
    auto lp = processor::physicalExpr(plan.left, left->schema());
    auto rp = processor::physicalExpr(plan.right, right->schema());
    return std::make_unique<temporal::IntervalJoin>(std::move(left), std::move(right), std::move(lp), std::move(rp));
}

bool sweepCountApplies(const binder::BoundProjection& projection) {
    if (!projection.sequenced || !projection.aggregating || !projection.sequenced->coalesce) {
        return false;
    }
    bool ok = !projection.distinct;
    for (const auto& item : projection.items) {
        visit(item.expr, [&](const ExprPtr& x) {
            if (x->kind == ExprKind::AGGREGATE) {
                const std::string name = x->aggregate ? x->aggregate->name : x->name;
                ok = ok && name == "COUNT_STAR" && !x->distinct;
            }
        });
    }
    for (const auto& k : projection.orderBy) {
        visit(k.expr, [&](const ExprPtr& x) { ok = ok && x->kind != ExprKind::AGGREGATE; });
    }
    return ok;
}

TemporalExtendPlan sweepCount(processor::OperatorPtr child, double rows, std::vector<std::string> keys, std::string output,
    const binder::BoundProjection& projection) {
    std::string validKey;
    for (const auto& item : projection.items) {
        if (item.column == projection.sequenced->outputColumn) {
            validKey = item.column;
        }
    }
    return {std::make_unique<temporal::SequencedSweepCount>(std::move(child), std::move(keys), validKey, std::move(output),
                projection.sequenced->domain),
        rows};
}

TemporalExtendPlan earlyCoalesce(processor::OperatorPtr child, double rows, const binder::SequencedInfo& info) {
    temporal::SequencedFinishSpec spec;
    spec.validColumn = info.inputColumn;
    spec.coalesce = true;
    return {std::make_unique<temporal::SequencedFinish>(std::move(child), std::move(spec)), rows};
}

void addBandBounds(std::vector<ExprPtr>& predicates) {
    std::vector<ExprPtr> bounds;
    for (const auto& p : predicates) {
        if (p->kind != ExprKind::COMPARISON || (p->cmp != CmpOp::LE && p->cmp != CmpOp::LT)) {
            continue;
        }
        const auto& a = p->children[0];
        if (a->kind != ExprKind::FUNCTION || !a->function || a->function->name != "ABS" || a->children.size() != 1) {
            continue;
        }
        const auto& diff = a->children[0];
        if (diff->kind != ExprKind::FUNCTION || !diff->function || diff->function->name != "-" || diff->children.size() != 2 ||
            diff->children[0]->kind != ExprKind::COLUMN || diff->children[1]->kind != ExprKind::COLUMN) {
            continue;
        }
        const auto& x = diff->children[0];
        const auto& y = diff->children[1];
        const auto& d = p->children[1];
        const auto lower = p->cmp == CmpOp::LE ? CmpOp::GE : CmpOp::GT;
        try {
            auto lo = expr::comparison(lower, y, expr::function("-", {x, d}));
            auto hi = expr::comparison(p->cmp, y, expr::function("+", {x, d}));
            bounds.push_back(std::move(lo));
            bounds.push_back(std::move(hi));
        } catch (const BinderException&) {
            // x - d has no meaning for these types: stays a filter.
        }
    }
    predicates.insert(predicates.end(), bounds.begin(), bounds.end());
}

} // namespace creekdb::planner
