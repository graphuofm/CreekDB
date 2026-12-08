// Window function calls: f(...) OVER (PARTITION BY ... ORDER BY ... frame) (RL-04..RL-07).
// The planner turns the WINDOW node into a processor::Window operator; see planner.cpp planWindows.
#include <algorithm>
#include <map>

#include "binder/binder.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"

namespace creekdb::binder {

namespace {

const std::map<std::string, WindowFunc>& windowOnly() {
    static const std::map<std::string, WindowFunc> functions{{"ROW_NUMBER", WindowFunc::ROW_NUMBER},
        {"RANK", WindowFunc::RANK}, {"DENSE_RANK", WindowFunc::DENSE_RANK}, {"PERCENT_RANK", WindowFunc::PERCENT_RANK},
        {"CUME_DIST", WindowFunc::CUME_DIST}, {"NTILE", WindowFunc::NTILE}, {"LAG", WindowFunc::LAG},
        {"LEAD", WindowFunc::LEAD}, {"FIRST_VALUE", WindowFunc::FIRST_VALUE}, {"LAST_VALUE", WindowFunc::LAST_VALUE},
        {"NTH_VALUE", WindowFunc::NTH_VALUE}};
    return functions;
}

FrameBoundKind boundKind(parser::WindowBoundKind k) {
    switch (k) {
    case parser::WindowBoundKind::UNBOUNDED_PRECEDING: return FrameBoundKind::UNBOUNDED_PRECEDING;
    case parser::WindowBoundKind::PRECEDING: return FrameBoundKind::PRECEDING;
    case parser::WindowBoundKind::CURRENT_ROW: return FrameBoundKind::CURRENT_ROW;
    case parser::WindowBoundKind::FOLLOWING: return FrameBoundKind::FOLLOWING;
    case parser::WindowBoundKind::UNBOUNDED_FOLLOWING: return FrameBoundKind::UNBOUNDED_FOLLOWING;
    }
    return FrameBoundKind::CURRENT_ROW;
}

// A row count or distance of the window: known for the whole query or per parameter set, never
// per row (SQL's rule for frames; NTILE and NTH_VALUE here too).
void requireRowIndependent(const ExprPtr& e, const char* what) {
    bool ok = true;
    visit(e, [&](const ExprPtr& x) {
        ok = ok && x->kind != ExprKind::COLUMN && x->kind != ExprKind::AGGREGATE && x->kind != ExprKind::SUBQUERY &&
             x->kind != ExprKind::WINDOW && x->kind != ExprKind::LAMBDA_VAR;
    });
    if (!ok) {
        throw BinderException(std::string(what) + " must be a constant or a parameter.");
    }
}

ExprPtr rowCount(ExprPtr e, const char* what) {
    requireRowIndependent(e, what);
    if (e->type.id() != TypeID::ANY && !e->type.isInteger()) {
        throw BinderException(std::string(what) + " must be an integer.");
    }
    return expr::castIfNeeded(std::move(e), TypeID::INT64);
}

bool isTimeType(const LogicalType& t) {
    return t.id() == TypeID::DATE || t.isTimestamp();
}

// A window specification with the named windows it starts from filled in (CY-98).
struct ResolvedWindow {
    const std::vector<parser::ExprPtr>* partitionBy;
    const std::vector<parser::WindowOrderItem>* orderBy;
    const parser::WindowSpec* frame; // null: no frame written
};

// `visible`: how many of the named windows it can refer to; SQL's rule: those declared before it.
ResolvedWindow resolveWindow(const parser::WindowSpec& spec, const std::vector<parser::NamedWindow>* named, size_t visible) {
    if (spec.baseName.empty()) {
        return {&spec.partitionBy, &spec.orderBy, spec.hasFrame ? &spec : nullptr};
    }
    size_t index = named ? named->size() : 0;
    for (size_t i = 0; named && i < named->size(); i++) {
        if (catalog::Catalog::namesEqual((*named)[i].name, spec.baseName)) {
            index = i;
        }
    }
    if (!named || index == named->size()) {
        throw BinderException("Window " + spec.baseName + " does not exist: declare it with WINDOW " + spec.baseName +
                              " AS (...) in this RETURN or WITH.");
    }
    if (index >= visible) {
        throw BinderException("Window " + spec.baseName + " is used before it is declared.");
    }
    auto base = resolveWindow(*(*named)[index].spec, named, index);
    if (!spec.bareName && base.frame) {
        throw BinderException("Window " + spec.baseName + " has a frame: use it as OVER " + spec.baseName + ", or move the frame out of it.");
    }
    if (!spec.partitionBy.empty()) {
        throw BinderException("A window based on " + spec.baseName + " takes its PARTITION BY from it.");
    }
    if (!spec.orderBy.empty() && !base.orderBy->empty()) {
        throw BinderException("A window based on " + spec.baseName + " cannot replace its ORDER BY.");
    }
    if (!spec.orderBy.empty()) {
        base.orderBy = &spec.orderBy;
    }
    if (spec.hasFrame) {
        base.frame = &spec;
    }
    return base;
}

} // namespace

void Binder::checkNamedWindows(const Scope& scope) {
    for (size_t i = 0; i < namedWindows_->size(); i++) {
        const auto& w = (*namedWindows_)[i];
        for (size_t j = 0; j < i; j++) {
            if (catalog::Catalog::namesEqual((*namedWindows_)[j].name, w.name)) {
                throw BinderException("Window " + w.name + " is declared twice.");
            }
        }
        resolveWindow(*w.spec, namedWindows_, i);
        // Also a window no function uses has to mean something.
        for (const auto& k : w.spec->partitionBy) {
            bindExpr(*k, scope);
        }
        for (const auto& k : w.spec->orderBy) {
            bindExpr(*k.expr, scope);
        }
    }
}

bool isWindowOnlyFunction(const std::string& upperName) {
    return windowOnly().count(upperName) > 0;
}

ExprPtr Binder::bindWindowFunction(const parser::FunctionCallExpr& f, const Scope& scope) {
    if (windowProblem_) {
        throw BinderException(windowProblem_);
    }
    if (!lambdaVars_.empty()) {
        throw BinderException("Window functions are not allowed in a list comprehension or lambda.");
    }
    for (const auto& n : f.argNames) {
        if (!n.empty()) {
            throw BinderException("Named arguments are only allowed in table functions.");
        }
    }
    auto name = f.name;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::toupper(c); });
    auto def = std::make_shared<WindowDef>();
    def->name = name;
    const auto only = windowOnly().find(name);
    const bool aggregate = only == windowOnly().end();
    if (aggregate) {
        static const std::vector<std::string> names{"COUNT", "SUM", "AVG", "MIN", "MAX"};
        if (std::find(names.begin(), names.end(), name) == names.end()) {
            throw BinderException(f.name + " is not a window function.");
        }
        def->func = WindowFunc::AGGREGATE;
    } else {
        def->func = only->second;
    }
    if (f.distinct) {
        throw BinderException("DISTINCT is not supported in window functions.");
    }
    if (f.star && name != "COUNT") {
        throw BinderException(f.name + "(*) is not a function.");
    }
    // Everything under the call: aggregates are fine (a window over the groups), windows are not.
    struct Restore {
        const char*& slot;
        const char* value;
        ~Restore() { slot = value; }
    } restore{windowProblem_, windowProblem_};
    windowProblem_ = "Window function calls cannot be nested.";

    std::vector<ExprPtr> args;
    for (const auto& a : f.args) {
        // COUNT(n) of a node / rel counts its non-NULL IDs, as the aggregate does.
        if (name == "COUNT" && a->kind == parser::ExprKind::VARIABLE) {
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
    auto arity = [&](size_t lo, size_t hi) {
        if (args.size() < lo || args.size() > hi) {
            throw BinderException(name + " takes " +
                                  (lo == hi ? std::to_string(lo) : std::to_string(lo) + " to " + std::to_string(hi)) +
                                  " argument" + (hi == 1 ? "" : "s") + ".");
        }
    };
    LogicalType type = TypeID::INT64;
    const AggregateFunction* aggregateFunction = nullptr;
    switch (def->func) {
    case WindowFunc::ROW_NUMBER:
    case WindowFunc::RANK:
    case WindowFunc::DENSE_RANK: arity(0, 0); break;
    case WindowFunc::PERCENT_RANK:
    case WindowFunc::CUME_DIST:
        arity(0, 0);
        type = TypeID::DOUBLE;
        break;
    case WindowFunc::NTILE:
        arity(1, 1);
        args[0] = rowCount(args[0], "The number of NTILE buckets");
        break;
    case WindowFunc::LAG:
    case WindowFunc::LEAD:
        arity(1, 3);
        if (args.size() > 1) {
            if (args[1]->type.id() != TypeID::ANY && !args[1]->type.isInteger()) {
                throw BinderException(name + ": the offset must be an integer.");
            }
            args[1] = expr::castIfNeeded(args[1], TypeID::INT64);
        }
        type = args[0]->type;
        if (args.size() > 2) {
            // As PostgreSQL: both go to their common type, LAG(i, 1, 0.5) is a DOUBLE.
            type = commonType(args[0]->type, args[2]->type);
            args[0] = expr::castIfNeeded(args[0], type);
            args[2] = expr::castIfNeeded(args[2], type);
        }
        break;
    case WindowFunc::FIRST_VALUE:
    case WindowFunc::LAST_VALUE:
        arity(1, 1);
        type = args[0]->type;
        break;
    case WindowFunc::NTH_VALUE:
        arity(2, 2);
        args[1] = rowCount(args[1], "The position of NTH_VALUE");
        type = args[0]->type;
        break;
    case WindowFunc::AGGREGATE: {
        // The aggregate's overloads, casts and result type: windowed SUM follows the same rules.
        auto bound = f.star ? expr::aggregate("COUNT_STAR", {}, false) : expr::aggregate(name, args, false);
        aggregateFunction = bound->aggregate;
        args = bound->children;
        type = bound->type;
        break;
    }
    }
    def->numArgs = static_cast<uint32_t>(args.size());

    std::vector<ExprPtr> children = args;
    const auto resolved = resolveWindow(*f.over, namedWindows_, namedWindows_ ? namedWindows_->size() : 0);
    const auto& partitionBy = *resolved.partitionBy;
    const auto& orderBy = *resolved.orderBy;
    // A node or rel as a key: its ID says the same, without building the value.
    auto keyOf = [&](const parser::Expr& k) -> ExprPtr {
        if (k.kind == parser::ExprKind::VARIABLE) {
            const auto* entry = scope.find(k.as<parser::VariableExpr>().name);
            if (entry && entry->kind == Entry::Kind::NODE) {
                return expr::column(0, TypeID::INTERNAL_ID, entry->node->idColumn());
            }
            if (entry && entry->kind == Entry::Kind::REL && !entry->rel->recursive) {
                return expr::column(0, TypeID::INTERNAL_ID, entry->rel->idColumn());
            }
        }
        return bindExpr(k, scope);
    };
    for (const auto& k : partitionBy) {
        children.push_back(keyOf(*k));
    }
    def->numPartition = static_cast<uint32_t>(partitionBy.size());
    std::vector<ExprPtr> orderKeys;
    for (const auto& k : orderBy) {
        orderKeys.push_back(keyOf(*k.expr));
        children.push_back(orderKeys.back());
        def->ascending.push_back(!k.descending);
        def->nullsLargest.push_back(nullsSortLargest(k.nulls, k.descending));
    }
    def->numOrder = static_cast<uint32_t>(orderBy.size());

    // Frame. Default: with ORDER BY from the start of the partition to the current row's last peer,
    // without it the whole partition (all rows are peers).
    const bool hasOrder = !orderBy.empty();
    if (!resolved.frame) {
        def->rangeFrame = true;
        def->start = FrameBoundKind::UNBOUNDED_PRECEDING;
        def->end = hasOrder ? FrameBoundKind::CURRENT_ROW : FrameBoundKind::UNBOUNDED_FOLLOWING;
    } else {
        const auto& spec = *resolved.frame;
        if (spec.groupsFrame && !hasOrder) {
            throw BinderException("A GROUPS frame needs an ORDER BY: it counts groups of rows equal on its keys.");
        }
        def->rangeFrame = spec.rangeFrame || spec.groupsFrame;
        def->groupsFrame = spec.groupsFrame;
        def->start = boundKind(spec.start.kind);
        def->end = boundKind(spec.end.kind);
        using B = FrameBoundKind;
        if (def->start == B::UNBOUNDED_FOLLOWING) {
            throw BinderException("A window frame cannot start at UNBOUNDED FOLLOWING.");
        }
        if (def->end == B::UNBOUNDED_PRECEDING) {
            throw BinderException("A window frame cannot end at UNBOUNDED PRECEDING.");
        }
        if (def->start == B::CURRENT_ROW && def->end == B::PRECEDING) {
            throw BinderException("A window frame starting at CURRENT ROW cannot end at a preceding row.");
        }
        if (def->start == B::FOLLOWING && (def->end == B::PRECEDING || def->end == B::CURRENT_ROW)) {
            throw BinderException("A window frame starting at a following row cannot end before it.");
        }
        const bool anyOffset = spec.start.offset || spec.end.offset;
        ExprPtr rangeKey;
        LogicalType common;
        const bool timeKey = anyOffset && spec.rangeFrame && orderKeys.size() == 1 && isTimeType(orderKeys[0]->type);
        if (anyOffset && spec.rangeFrame) {
            if (orderKeys.size() != 1) {
                throw BinderException("RANGE with an offset needs exactly one ORDER BY key.");
            }
            const auto& keyType = orderKeys[0]->type;
            if (timeKey) {
                // Calendar intervals (a month has no fixed length): the bounds come from the
                // engine's own date arithmetic, one value per row, in microseconds.
                common = TypeID::TIMESTAMP;
                rangeKey = expr::castIfNeeded(orderKeys[0], common);
            } else if (keyType.isNumeric()) {
                for (const auto* b : {&spec.start, &spec.end}) {
                    if (b->offset) {
                        auto probe = bindExpr(*b->offset, scope);
                        if (common.id() == TypeID::ANY) {
                            common = keyType;
                        }
                        common = commonType(common, probe->type);
                    }
                }
                if (!common.isNumeric()) {
                    throw BinderException("RANGE over " + keyType.toString() + " needs a numeric offset.");
                }
                rangeKey = expr::castIfNeeded(orderKeys[0], common);
            } else {
                throw BinderException("RANGE with an offset needs a numeric, DATE or TIMESTAMP ORDER BY key, not " +
                                      keyType.toString() + ".");
            }
            def->hasRangeKey = true;
            children.push_back(rangeKey);
        }
        auto offsetOf = [&](const parser::WindowBound& b) -> ExprPtr {
            auto e = bindExpr(*b.offset, scope);
            if (!spec.rangeFrame) {
                return rowCount(e, spec.groupsFrame ? "A GROUPS frame offset" : "A ROWS frame offset");
            }
            requireRowIndependent(e, "A RANGE frame offset");
            if (!timeKey) {
                return expr::castIfNeeded(e, common);
            }
            if (e->type.id() != TypeID::INTERVAL && e->type.id() != TypeID::ANY) {
                throw BinderException("RANGE over " + orderKeys[0]->type.toString() + " needs an INTERVAL offset, not " +
                                      e->type.toString() + ".");
            }
            e = expr::castIfNeeded(e, TypeID::INTERVAL);
            // Preceding rows of a descending key have larger values.
            const bool preceding = b.kind == parser::WindowBoundKind::PRECEDING;
            const bool ascending = def->ascending[0];
            return expr::castIfNeeded(expr::function(preceding == ascending ? "-" : "+", {rangeKey, e}), common);
        };
        if (spec.start.offset) {
            children.push_back(offsetOf(spec.start));
            def->hasStartOffset = true;
        }
        if (spec.end.offset) {
            children.push_back(offsetOf(spec.end));
            def->hasEndOffset = true;
        }
        def->boundsAreValues = timeKey;
    }
    return expr::window(std::move(def), aggregateFunction, type, std::move(children));
}

} // namespace creekdb::binder
