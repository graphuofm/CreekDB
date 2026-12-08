// VALUE { query }, COLLECT { query }, x IN COLLECT { query } and WITH name AS { query } (RL-01..RL-03).
//
// A body is bound like any query, with the scope around it visible throughout (also after a WITH).
// Column names are unique in a statement, so the planner tells outer reads from the columns it has.

#include <algorithm>
#include <cstdlib>

#include "binder/binder.h"
#include "creekdb/exception.h"

namespace creekdb::binder {

void Binder::unifyOutputs(std::vector<BoundSingleQuery>& singles, std::vector<std::string>& names,
    std::vector<LogicalType>& types) {
    // Output columns: those of the first RETURN; UNION operands must agree in number and names,
    // and are cast to common types.
    auto& first = singles[0].parts.back().projection;
    for (const auto& item : first.items) {
        names.push_back(item.alias);
        types.push_back(item.expr->type);
    }
    for (size_t s = 1; s < singles.size(); s++) {
        auto& proj = singles[s].parts.back().projection;
        if (proj.items.size() != first.items.size()) {
            throw BinderException(
                "The number of columns to union/union all must be the same.");
        }
        for (size_t i = 0; i < proj.items.size(); i++) {
            const auto& type = proj.items[i].expr->type;
            if (type != types[i] && type.id() != TypeID::ANY && types[i].id() != TypeID::ANY) {
                throw BinderException(proj.items[i].alias + " has data type " + type.toString() + " but " +
                                      types[i].toString() + " was expected.");
            }
            types[i] = commonType(types[i], type);
        }
    }
    if (singles.size() > 1) {
        for (auto& single : singles) {
            auto& items = single.parts.back().projection.items;
            for (size_t i = 0; i < items.size(); i++) {
                items[i].expr = expr::castIfNeeded(items[i].expr, types[i]);
            }
        }
    }
}

// Updating clauses anywhere in it, also in the CALLs it makes.
static bool singleWrites(const BoundSingleQuery& single);

static bool bodyWrites(const BoundBody& body) {
    return std::any_of(body.singles.begin(), body.singles.end(), singleWrites);
}

static bool singleWrites(const BoundSingleQuery& single) {
    for (const auto& part : single.parts) {
        if (!part.updates.empty()) {
            return true;
        }
        for (const auto& r : part.reading) {
            const auto* call = std::get_if<BoundSubqueryCall>(&r);
            if (call && call->writes) {
                return true;
            }
        }
    }
    return false;
}

BoundBody Binder::bindBody(const parser::QueryStatement& query, const Scope* outer, bool allowWrites) {
    BoundBody body;
    const int reads = parameterReads_;
    for (const auto& part : query.parts) {
        body.singles.push_back(bindSingleQuery(part, outer));
    }
    body.unionAll = query.unionAll;
    body.setOps = checkSetOperators(query);
    if (!allowWrites && bodyWrites(body)) {
        throw BinderException("A subquery or a CTE cannot update the database.");
    }
    unifyOutputs(body.singles, body.names, body.types);
    body.readsParameters = parameterReads_ != reads;
    return body;
}

// The nodes of a body's patterns that come from around it, also through the CALLs it makes.
std::vector<std::shared_ptr<NodeVariable>> Binder::sharedNodes(const BoundBody& body, const Scope& scope) const {
    std::vector<std::shared_ptr<NodeVariable>> out;
    auto add = [&](const std::shared_ptr<NodeVariable>& n) {
        const bool outer = std::any_of(scope.entries.begin(), scope.entries.end(),
            [&](const auto& e) { return e.second.kind == Entry::Kind::NODE && e.second.node == n; });
        if (outer && std::find(out.begin(), out.end(), n) == out.end()) {
            out.push_back(n);
        }
    };
    for (const auto& single : body.singles) {
        for (const auto& part : single.parts) {
            for (const auto& r : part.reading) {
                if (const auto* m = std::get_if<BoundMatch>(&r)) {
                    for (const auto& n : m->graph.nodes) {
                        add(n);
                    }
                } else if (const auto* c = std::get_if<BoundSubqueryCall>(&r)) {
                    for (const auto& n : c->subquery->correlated) {
                        add(n);
                    }
                }
            }
        }
    }
    return out;
}

ExprPtr Binder::bindBodySubquery(const parser::SubqueryExpr& s, const Scope& scope, const parser::Expr* inLeft) {
    const char* word = s.subquery == parser::SubqueryKind::VALUE ? "VALUE" : "COLLECT";
    if (!lambdaVars_.empty()) {
        // The body becomes a join with the rows around it, and these variables are not columns.
        throw BinderException(std::string(word) + " is not allowed inside a lambda or a list comprehension.");
    }
    BoundSubquery sq;
    sq.kind = s.subquery == parser::SubqueryKind::VALUE ? SubqueryKind::VALUE
              : inLeft                                  ? SubqueryKind::IN
                                                        : SubqueryKind::COLLECT;
    if (inLeft) {
        sq.lhs = bindExpr(*inLeft, scope);
    }
    const auto depth = static_cast<size_t>(scope.depth) + 1;
    if (outerReads_.size() <= depth) {
        outerReads_.resize(depth + 1, 0);
    }
    const char saved = outerReads_[depth];
    outerReads_[depth] = 0;
    sq.body = bindBody(*s.query, &scope);
    sq.correlatedBody = outerReads_[depth] != 0;
    outerReads_[depth] = saved;
    if (sq.body.names.size() != 1) {
        throw BinderException(std::string(word) + " must return exactly one column; this one returns " +
                              std::to_string(sq.body.names.size()) + ".");
    }
    sq.correlated = sharedNodes(sq.body, scope);
    LogicalType type = sq.body.types[0];
    if (sq.kind == SubqueryKind::COLLECT) {
        type = LogicalType::list(type);
    } else if (sq.kind == SubqueryKind::IN) {
        // Whole nodes and rels compare by ID.
        auto isEntity = [](const LogicalType& t) { return t.id() == TypeID::NODE || t.id() == TypeID::REL; };
        auto idOf = [](const ExprPtr& e) { return expr::column(0, TypeID::INTERNAL_ID, e->name + "._ID"); };
        const bool bothEntities = isEntity(sq.lhs->type) && isEntity(type) && sq.lhs->kind == ExprKind::COLUMN;
        auto valueOf = [&](const BoundSingleQuery& single) -> const ExprPtr& {
            return single.parts.back().projection.items[0].expr;
        };
        if (bothEntities) {
            sq.lhs = idOf(sq.lhs);
        }
        for (auto& single : sq.body.singles) {
            auto& item = single.parts.back().projection.items[0];
            if (bothEntities) {
                if (item.expr->kind != ExprKind::COLUMN) {
                    throw BinderException("IN COLLECT compares nodes and relationships by the ones the query returns.");
                }
                item.expr = idOf(item.expr);
            }
        }
        const auto& value = valueOf(sq.body.singles[0]);
        const auto valueType = value->type.id();
        if (valueType == TypeID::LIST || valueType == TypeID::ARRAY || valueType == TypeID::MAP) {
            throw BinderException("IN COLLECT compares single values, not " + value->type.toString() + ".");
        }
        // What = would compare them as.
        auto compared = expr::comparison(CmpOp::EQ, sq.lhs, value);
        sq.lhs = compared->children[0];
        const auto common = compared->children[1]->type;
        for (auto& single : sq.body.singles) {
            auto& item = single.parts.back().projection.items[0];
            item.expr = expr::castIfNeeded(item.expr, common);
        }
        sq.body.types[0] = common;
        type = TypeID::BOOL;
    }
    sq.id = static_cast<uint32_t>(subqueries_.size());
    sq.column = "_sq" + std::to_string(nextColumn_++);
    subqueries_.push_back(std::move(sq));
    return expr::subquery(subqueries_.back().id, type);
}

BoundSubqueryCall Binder::bindSubqueryCall(const parser::SubqueryCallClause& call, Scope& scope) {
    // What the body sees of the rows around it: what the brackets say.
    Scope imported = scope.emptyLike();
    if (call.importAll) {
        for (const auto& [name, entry] : scope.entries) {
            if (!name.empty()) {
                scope.find(name); // counts as a read of a variable around this query
                imported.keep(name, entry);
            }
        }
    }
    for (const auto& name : call.imports) {
        const auto* entry = scope.find(name);
        if (!entry) {
            throw BinderException("Variable " + name + " is not in scope.");
        }
        imported.keep(name, *entry);
    }
    // `WITH a` as a first clause imports nothing here: say what does.
    if (const auto& first = call.body->parts[0].clauses[0]; first->kind == parser::ClauseKind::WITH) {
        for (const auto& item : first->as<parser::WithClause>().body.items) {
            if (item.expr->kind == parser::ExprKind::VARIABLE) {
                const auto& name = item.expr->as<parser::VariableExpr>().name;
                if (!imported.find(name) && scope.find(name)) {
                    throw BinderException("Variable " + name + " is not in scope in the subquery: import it with CALL (" + name + ") { ... }.");
                }
            }
        }
    }
    auto sq = std::make_shared<BoundSubquery>();
    sq->kind = SubqueryKind::CALL;
    const auto depth = static_cast<size_t>(scope.depth) + 1;
    if (outerReads_.size() <= depth) {
        outerReads_.resize(depth + 1, 0);
    }
    const char saved = outerReads_[depth];
    outerReads_[depth] = 0;
    sq->body = bindBody(*call.body, &imported, true);
    sq->correlatedBody = outerReads_[depth] != 0;
    outerReads_[depth] = saved;
    sq->correlated = sharedNodes(sq->body, imported);
    sq->column = "_sq" + std::to_string(nextColumn_++);
    BoundSubqueryCall bound;
    bound.writes = bodyWrites(sq->body);
    bound.inTransactions = call.inTransactions;
    if (call.inTransactions && (scope.depth > 0 || statement_->kind != parser::StatementKind::QUERY)) {
        throw BinderException("CALL { ... } IN TRANSACTIONS commits on its own, so it can only be a clause of the statement itself.");
    }
    // The body's RETURN gives the variables after the call: they need names.
    const auto& firstReturn = call.body->parts[0].clauses.back();
    if (firstReturn->kind == parser::ClauseKind::RETURN) {
        for (const auto& item : firstReturn->as<parser::ReturnClause>().body.items) {
            if (item.alias.empty() && item.expr->kind != parser::ExprKind::VARIABLE) {
                throw BinderException("Expression " + item.text + " in the RETURN of a CALL subquery must be aliased (use AS).");
            }
        }
    }
    const auto& items = sq->body.singles[0].parts.back().projection.items;
    for (size_t i = 0; i < items.size(); i++) {
        const auto& name = sq->body.names[i];
        if (scope.find(name)) {
            throw BinderException("Variable " + name + " already exists: the subquery cannot return it under this name.");
        }
        BoundSubqueryCall::Output output;
        output.column = items[i].column;
        output.type = sq->body.types[i];
        Entry e;
        e.value = expr::column(0, output.type, output.column);
        if (output.type.id() == TypeID::NODE) {
            auto var = std::make_shared<NodeVariable>();
            var->name = name;
            var->id = uniqueId(name, "_n");
            for (const auto* t : catalog_.nodeTables()) {
                var->tables.push_back(t->id);
            }
            output.node = var;
            e.kind = Entry::Kind::NODE;
            e.node = var;
        }
        scope.put(name, e);
        bound.outputs.push_back(std::move(output));
    }
    bound.subquery = std::move(sq);
    return bound;
}

void Binder::bindCallInTransactions(const parser::QueryStatement& query, BoundQuery& bound) {
    const parser::SubqueryCallClause* found = nullptr;
    for (const auto& part : query.parts) {
        for (const auto& clause : part.clauses) {
            if (clause->kind == parser::ClauseKind::CALL_SUBQUERY && clause->as<parser::SubqueryCallClause>().inTransactions) {
                if (found) {
                    throw BinderException("A statement can have one CALL { ... } IN TRANSACTIONS.");
                }
                found = &clause->as<parser::SubqueryCallClause>();
            }
        }
    }
    if (!found) {
        return;
    }
    if (query.parts.size() > 1) {
        throw BinderException("CALL { ... } IN TRANSACTIONS cannot be part of a UNION, INTERSECT or EXCEPT.");
    }
    if (!query.ctes.empty()) {
        throw BinderException("CALL { ... } IN TRANSACTIONS cannot be used with a CTE of the statement.");
    }
    const auto& parts = bound.singles[0].parts;
    for (size_t p = 0; p < parts.size(); p++) {
        for (size_t r = 0; r < parts[p].reading.size(); r++) {
            const auto* call = std::get_if<BoundSubqueryCall>(&parts[p].reading[r]);
            if (call && call->inTransactions) {
                bound.callPart = p;
                bound.callReading = r;
            } else if (call && call->writes) {
                throw BinderException("A statement with CALL { ... } IN TRANSACTIONS writes in those transactions only.");
            }
        }
        if (!parts[p].updates.empty()) {
            throw BinderException("A statement with CALL { ... } IN TRANSACTIONS writes in those transactions only.");
        }
    }
    bound.callBatchRows = 1000;
    if (found->batchRows) {
        Scope empty;
        if (waitsForParameter(*found->batchRows, empty)) {
            return; // bound again when the execution knows it
        }
        auto value = constantValue(*found->batchRows, empty, "number of rows per transaction");
        const int64_t rows = value.isNull() || !value.type().isInteger() ? 0 : std::strtoll(value.toString().c_str(), nullptr, 10);
        if (rows <= 0) {
            throw BinderException("IN TRANSACTIONS OF n ROWS needs a positive integer, not " + value.toString() + ".");
        }
        bound.callBatchRows = rows;
    }
}

void Binder::bindCtes(const parser::QueryStatement& query) {
    for (const auto& cte : query.ctes) {
        for (const auto& other : ctes_) {
            if (catalog::Catalog::namesEqual(other.name, cte.name)) {
                throw BinderException("CTE " + cte.name + " is declared twice.");
            }
        }
        bindingCte_ = cte.name;
        BoundCte bound;
        bound.name = cte.name;
        bound.body = bindBody(*cte.query, nullptr);
        bindingCte_.clear();
        for (const auto& name : bound.body.names) {
            if (name.empty()) {
                throw BinderException("Every column of CTE " + cte.name + " needs a name.");
            }
        }
        ctes_.push_back(std::move(bound));
    }
}

std::optional<BoundCteRead> Binder::bindCteRead(const parser::LoadFromClause& load, Scope& scope) {
    if (load.source.kind != parser::DataSourceKind::VARIABLE) {
        return std::nullopt;
    }
    const auto& name = load.source.name;
    if (!bindingCte_.empty() && catalog::Catalog::namesEqual(bindingCte_, name)) {
        throw BinderException("CTE " + name + " cannot read itself: CTEs are not recursive.");
    }
    auto it = std::find_if(ctes_.begin(), ctes_.end(),
        [&](const BoundCte& c) { return catalog::Catalog::namesEqual(c.name, name); });
    if (it == ctes_.end()) {
        return std::nullopt;
    }
    if (!load.headers.empty() || !load.options.empty()) {
        throw BinderException("WITH HEADERS and options apply to LOAD FROM files only.");
    }
    if (it->body.readsParameters) {
        parameterReads_++;
    }
    BoundCteRead read;
    read.cte = static_cast<uint32_t>(it - ctes_.begin());
    for (size_t i = 0; i < it->body.names.size(); i++) {
        const auto& column = it->body.names[i];
        for (const auto& [n, entry] : scope.entries) {
            if (entry.depth == scope.depth && catalog::Catalog::namesEqual(n, column)) {
                throw BinderException("Variable " + column + " already exists. To read CTE " + name +
                                      " next to it, rename it first: WITH " + column + " AS other.");
            }
        }
        auto col = newColumn();
        read.columns.push_back(col);
        Entry e;
        e.value = expr::column(0, it->body.types[i], col);
        scope.put(column, e);
    }
    if (load.where) {
        auto w = expr::castIfNeeded(bindExpr(*load.where, scope), TypeID::BOOL);
        splitConjuncts(w, read.predicates);
    }
    return read;
}

} // namespace creekdb::binder
