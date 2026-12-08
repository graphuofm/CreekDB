#include "expression/cast.h"
#include "expression/evaluator.h"
#include "planner/planner.h"
#include "processor/result_collector.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>

#include <cudf/column/column_factories.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/filling.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/combine.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "expression/evaluator.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "graph/csr.h"
#include "graph/recursive.h"
#include "processor/expr_adapter.h"
#include "processor/operator/aggregate.h"
#include "processor/operator/extend.h"
#include "processor/operator/file_scan.h"
#include "processor/operator/filter.h"
#include "processor/operator/hash_join.h"
#include "processor/operator/host_to_device.h"
#include "processor/operator/index_lookup.h"
#include "processor/operator/order_by.h"
#include "processor/operator/projection.h"
#include "processor/operator/range_join.h"
#include "processor/operator/recursive_extend.h"
#include "planner/cost_model.h"
#include "planner/join_order.h"
#include "planner/plan_passes.h"
#include "planner/temporal_planner.h"
#include "temporal/system_time.h"
#include "binder/temporal_path.h"
#include "binder/temporal_sequenced.h"
#include "processor/operator/scan.h"
#include "processor/operator/set_op.h"
#include "processor/operator/shared.h"
#include "processor/operator/window.h"
#include "processor/operator/source.h"
#include "processor/operator/subquery.h"
#include "processor/operator/unwind.h"
#include "processor/operator/update.h"
#include "processor/table_function.h"

namespace creekdb::planner {

using namespace binder;
using processor::OperatorPtr;
using processor::Schema;
using processor::BATCH_COLUMN;

namespace {

// A subplan and its estimated output rows.
struct Sub {
    OperatorPtr op;
    double rows = 1;
    const Schema& schema() const { return op->schema(); }
};

// The rows a SKIP / LIMIT keeps (PL-22 hints, Limit operators). A parameter's count (KERN-O4) is read by
// the operator when it opens; skip / limit then hold this execution's value, for estimates only.
// KERN-O17: node / rel id spaces from this size on evaluate recursive predicates lazily.
constexpr int64_t kLazyMaskMinRows = int64_t{1} << 20;

struct RowWindow {
    int64_t skip = 0;
    int64_t limit = -1;
    std::string skipParameter, limitParameter;
    bool parameterized() const { return !skipParameter.empty() || !limitParameter.empty(); }
};

std::set<std::string> columnsOf(const ExprPtr& e) {
    std::set<std::string> out;
    visit(e, [&](const ExprPtr& x) {
        if (x->kind == ExprKind::COLUMN) {
            out.insert(x->name);
        }
    });
    return out;
}

bool hasAll(const Schema& s, const std::set<std::string>& cols) {
    return std::all_of(cols.begin(), cols.end(), [&](const std::string& c) { return s.contains(c); });
}

bool startsWith(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

processor::AggKind aggKind(const Expr& e) {
    std::string name = e.aggregate ? e.aggregate->name : e.name;
    if (name == "COUNT_STAR") return processor::AggKind::COUNT_STAR;
    if (name == "COUNT") return processor::AggKind::COUNT;
    if (name == "SUM") return processor::AggKind::SUM;
    if (name == "AVG") return processor::AggKind::AVG;
    if (name == "MIN") return processor::AggKind::MIN;
    if (name == "MAX") return processor::AggKind::MAX;
    if (name == "COLLECT") return processor::AggKind::COLLECT;
    // Registered by another module (expression/aggregate.h AggregateImpl).
    return processor::AggKind::CUSTOM;
}

std::string aggregateKey(const ExprPtr& e) {
    return e->toString() + (e->distinct ? "#distinct" : "");
}

// temporal hook: a TEMPORAL pattern reads outer values in its parameters, like predicates do.
std::vector<ExprPtr> withTemporalParams(const BoundMatch& match) {
    auto exprs = match.predicates;
    for (const auto& r : match.graph.rels) {
        if (r->recursive && r->recursive->temporal) {
            for (const auto& p : r->recursive->temporal->params) {
                exprs.push_back(p.expr);
            }
        }
    }
    return exprs;
}

// Every expression of a query inside another (RL-01..RL-03), as written.
void bodyExprs(const BoundBody& body, std::vector<ExprPtr>& out) {
    for (const auto& single : body.singles) {
        for (const auto& part : single.parts) {
            for (const auto& r : part.reading) {
                if (const auto* m = std::get_if<BoundMatch>(&r)) {
                    auto exprs = withTemporalParams(*m);
                    out.insert(out.end(), exprs.begin(), exprs.end());
                    for (const auto& rel : m->graph.rels) {
                        if (rel->recursive && rel->recursive->nodePredicate) {
                            out.push_back(rel->recursive->nodePredicate);
                        }
                        if (rel->recursive && rel->recursive->relPredicate) {
                            out.push_back(rel->recursive->relPredicate);
                        }
                    }
                } else if (const auto* u = std::get_if<BoundUnwind>(&r)) {
                    out.push_back(u->list);
                } else if (const auto* c = std::get_if<BoundCall>(&r)) {
                    out.insert(out.end(), c->predicates.begin(), c->predicates.end());
                } else if (const auto* l = std::get_if<BoundLoadFrom>(&r)) {
                    out.insert(out.end(), l->predicates.begin(), l->predicates.end());
                } else if (const auto* t = std::get_if<BoundCteRead>(&r)) {
                    out.insert(out.end(), t->predicates.begin(), t->predicates.end());
                } else if (const auto* s = std::get_if<BoundSubqueryCall>(&r)) {
                    bodyExprs(s->subquery->body, out);
                }
            }
            const auto& proj = part.projection;
            for (const auto& item : proj.items) {
                if (item.expr) {
                    out.push_back(item.expr);
                }
            }
            for (const auto& k : proj.orderBy) {
                out.push_back(k.expr);
            }
            out.insert(out.end(), proj.where.begin(), proj.where.end());
        }
    }
}

// What a subquery reads where it is computed: its pattern's values, its body, the left side of IN.
std::vector<ExprPtr> subqueryReads(const BoundSubquery& sq) {
    auto exprs = withTemporalParams(sq.match);
    bodyExprs(sq.body, exprs);
    if (sq.lhs) {
        exprs.push_back(sq.lhs);
    }
    return exprs;
}

// The rows of a body have at most one row per outer value by how it is written: an aggregate without
// keys, or LIMIT 1 or less.
bool bodyGivesOneRow(const BoundBody& body) {
    if (body.singles.size() != 1) {
        return false;
    }
    const auto& proj = body.singles[0].parts.back().projection;
    if (proj.aggregating) {
        const bool allAggregates = std::all_of(proj.items.begin(), proj.items.end(), [](const ProjectionItem& item) {
            bool agg = false;
            visit(item.expr, [&](const ExprPtr& x) { agg |= x->kind == ExprKind::AGGREGATE; });
            return agg && !item.node && !item.rel;
        });
        if (allAggregates) {
            return true;
        }
    }
    if (proj.limit) {
        auto folded = foldConstants(proj.limit);
        return folded->kind == ExprKind::LITERAL && !folded->value.isNull() && folded->value.get<int64_t>() <= 1;
    }
    return false;
}

class QueryPlanner {
public:
    QueryPlanner(const BoundQuery& query, const PlanOptions& options)
        : query_(query), options_(options) {
        // Every single query of the statement: the top level's, the bodies of subqueries, CTEs.
        std::vector<const BoundSingleQuery*> singles;
        for (const auto& single : query.singles) {
            singles.push_back(&single);
        }
        for (const auto& sq : query.subqueries) {
            for (const auto& single : sq.body.singles) {
                singles.push_back(&single);
            }
        }
        for (const auto& cte : query.ctes) {
            for (const auto& single : cte.body.singles) {
                singles.push_back(&single);
            }
        }
        // CY-91: the bodies of CALL { } are in their clauses.
        for (size_t i = 0; i < singles.size(); i++) {
            for (const auto& part : singles[i]->parts) {
                for (const auto& r : part.reading) {
                    if (const auto* c = std::get_if<BoundSubqueryCall>(&r)) {
                        for (const auto& single : c->subquery->body.singles) {
                            singles.push_back(&single);
                        }
                    }
                }
            }
        }
        for (const auto* single : singles) {
            for (const auto& part : single->parts) {
                for (const auto& r : part.reading) {
                    if (const auto* m = std::get_if<BoundMatch>(&r)) {
                        registerGraph(m->graph);
                    }
                    if (const auto* s = std::get_if<BoundSubqueryCall>(&r)) {
                        registerGraph(s->subquery->match.graph);
                        for (const auto& o : s->outputs) {
                            if (o.node) {
                                nodes_[o.node->id] = o.node.get();
                            }
                        }
                    }
                    if (const auto* c = std::get_if<BoundCall>(&r)) {
                        for (const auto& n : c->nodes) {
                            nodes_[n->id] = n.get();
                        }
                    }
                    if (const auto* u = std::get_if<BoundUnwind>(&r); u && u->nodeVar) {
                        nodes_[u->nodeVar->id] = u->nodeVar.get();
                    }
                }
                registerUpdates(part.updates);
            }
        }
        for (const auto& sq : query.subqueries) {
            registerGraph(sq.match.graph);
        }
        for (const auto& path : query.paths) {
            paths_[path->id] = path.get();
        }
        for (const auto* single : singles) {
            for (const auto& part : single->parts) {
                for (const auto& item : part.projection.items) {
                    if (item.expr && item.expr->kind == ExprKind::COLUMN && !item.node && !item.rel) {
                        aliases_[item.column] = item.expr->name;
                    }
                }
            }
        }
        // PL-21: late materialization and column pruning need to know every later reader of a
        // column, which is only simple for read-only queries without the temporal SEQUENCED cuts.
        lazy_ = options_.optimize && options_.reader && query.readOnly && options_.callStage == CallStage::WHOLE;
        for (const auto* single : singles) {
            for (const auto& part : single->parts) {
                lazy_ = lazy_ && !part.projection.sequenced;
            }
        }
        if (lazy_) {
            for (const auto* single : singles) {
                pushDownPredicates(*single);
            }
        }
    }

    Plan run();

private:
    Plan runCallStage();
    const BoundSubqueryCall* stageCall_ = nullptr; // CY-91: the CALL { } IN TRANSACTIONS of this step
    bool skipToCall_ = false;                      // AFTER_CALL: what comes before it ran already
    // Batched execution, unless the body being planned reads no parameter (RL-01..RL-03).
    bool isBatched() const { return options_.batched() && !unbatched_; }

    void registerGraph(const QueryGraph& g) {
        for (const auto& n : g.nodes) {
            nodes_[n->id] = n.get();
        }
        for (const auto& r : g.rels) {
            rels_[r->id] = r.get();
            if (r->recursive && r->recursive->hop) {
                registerGraph(r->recursive->hop->graph);
            }
        }
    }
    void registerUpdates(const std::vector<BoundUpdate>& updates) {
        for (const auto& u : updates) {
            if (const auto* m = std::get_if<BoundMerge>(&u)) {
                if (m->pattern) {
                    registerGraph(m->pattern->match.graph);
                } else if (m->rel) {
                    rels_[m->rel->var->id] = m->rel->var.get();
                } else {
                    nodes_[m->node.var->id] = m->node.var.get();
                }
            }
            if (const auto* c = std::get_if<BoundCreate>(&u)) {
                for (const auto& n : c->nodes) {
                    nodes_[n.var->id] = n.var.get();
                }
                for (const auto& r : c->rels) {
                    rels_[r.var->id] = r.var.get();
                }
            }
            if (const auto* f = std::get_if<std::shared_ptr<const BoundForeach>>(&u)) {
                if ((*f)->unwind.nodeVar) {
                    nodes_[(*f)->unwind.nodeVar->id] = (*f)->unwind.nodeVar.get();
                }
                if ((*f)->unwind.relVar) {
                    rels_[(*f)->unwind.relVar->id] = (*f)->unwind.relVar.get();
                }
                registerUpdates((*f)->updates);
            }
        }
    }

    const processor::GraphReader& reader() const {
        if (!options_.reader) {
            throw InternalException("planning a query that reads tables without a transaction");
        }
        return *options_.reader;
    }
    const catalog::Catalog& catalog() const { return reader().catalog(); }

    Sub make(OperatorPtr op, double rows) {
        op->setEstimatedRows(rows);
        return Sub{std::move(op), rows};
    }
    // PL-62: bytes of these columns that are not in GPU memory and a read of `rows` rows would
    // load: all of them for a scan; a gather loads only the segments its rows touch.
    double coldBytes(const std::vector<table_id_t>& tables, const std::vector<processor::ScanColumn>& columns,
        double rows, bool scan) const;
    void plannedTransfer(processor::PhysicalOperator& op, double bytes) const {
        auto e = op.estimate();
        e.transferBytes = bytes;
        op.setEstimate(e);
    }

    Sub start();
    // The single queries of a query with what joins them: UNION, and INTERSECT and EXCEPT (CY-96).
    Sub combineSingles(std::vector<Sub> subs, const std::vector<bool>& all, const std::vector<SetOperator>& ops);
    // input: the rows a correlated body starts from.
    Sub planSingle(const BoundSingleQuery& single, std::optional<Sub> input = std::nullopt);
    // PL-60: `MATCH (n:T) RETURN count(*)` and the like are answered from the row counts on the host.
    std::optional<Sub> countFromStatistics(const BoundSingleQuery& single);
    struct Component {
        Sub sub;
        std::set<const NodeVariable*> nodes;
    };
    // PL-24: `n.pk = x.pk` with x of the same table already bound: n is x, no join.
    bool aliasByPrimaryKey(std::vector<Component>& comps, const BoundMatch& match, std::vector<ExprPtr>& pending,
        const std::set<const NodeVariable*>& inputNodes, bool lazy);
    Sub planSystemRange(std::optional<Sub> current, const BoundMatch& match); // temporal hook
    // live: the columns later clauses read (lazy plans only; null: everything is materialized as
    // soon as its variable is bound). limitHint >= 0: only that many rows are needed from the
    // pattern (PL-22).
    Sub planMatch(std::optional<Sub> current, const BoundMatch& match,
        const std::set<std::string>* live = nullptr, std::optional<RowWindow> limitHint = std::nullopt);
    // PL-10, PL-66: the cheapest plan of a connected group of rels, as a tree over the query's
    // variables. Empty when the group has too many rels.
    struct PatternGraph {
        JoinGraph graph;
        std::vector<const NodeVariable*> nodes;
        std::vector<const RelVariable*> rels;
    };
    std::set<std::string> ownColumnsOf(const std::string& var, const std::vector<ExprPtr>& pending) const;
    JoinNodeInfo joinNodeInfo(const NodeVariable& n, const std::vector<ExprPtr>& pending) const;
    PatternGraph patternGraph(const std::vector<const RelVariable*>& rels,
        const std::set<const NodeVariable*>& bound, double inputRows, const std::vector<ExprPtr>& pending) const;
    double degree(const RelVariable& rel, bool fromLeft) const;
    double ownSelectivity(const std::string& varId, const std::vector<ExprPtr>& pending) const;
    bool lookupByPrimaryKey(std::vector<Component>& comps, const BoundMatch& match,
        std::vector<ExprPtr>& pending, const NodeVariable* only = nullptr, bool lazy = false);
    // `n.pk = constant` of a single-table node: reachable by one index lookup.
    bool hasConstantKey(const NodeVariable& n, const std::vector<ExprPtr>& pending) const;
    // Estimated distinct values of an equality join key, from both sides' rows.
    double joinKeyDistinct(const std::string& keyA, double rowsA, const std::string& keyB, double rowsB) const;
    // Estimated rows of an equality join on these key columns.
    double joinOutputRows(const std::vector<std::string>& keysA, double rowsA, const std::vector<std::string>& keysB,
        double rowsB) const;
    // PL-30: the HINT join tree as operators: errors name what cannot be joined.
    std::string hintText(const BoundJoinHint& h) const;
    Sub planOptionalMatch(Sub current, const BoundMatch& match, const std::set<std::string>* live = nullptr,
        int64_t limitHint = -1);
    // Keys and input columns that tie a correlated pattern (OPTIONAL MATCH, subquery) to the rows
    // so far: the shared nodes, and the outer values its predicates read.
    void correlation(const Schema& outer, const std::vector<std::shared_ptr<NodeVariable>>& nodes,
        const std::vector<ExprPtr>& predicates, std::vector<std::string>& keys,
        std::vector<std::string>& inputCols);
    Sub planUnwind(std::optional<Sub> current, const BoundUnwind& unwind);
    std::optional<HopWindowPlan> hopWindow_; // temporal hook: between the UNWIND and its aggregation
    Sub planCall(std::optional<Sub> current, const BoundCall& call);
    Sub planLoadFrom(std::optional<Sub> current, const BoundLoadFrom& load);
    template <typename PlanSet>
    Sub planMergePattern(Sub sub, const BoundMerge& merge, const PlanSet& planSet);
    // S18: after ON CREATE SET, the rows read again the properties it wrote, for ON MATCH SET of the rows that
    // matched what an earlier row of the statement created.
    Sub rereadAfterCreate(Sub sub, const BoundMerge& merge);
    Sub planProjection(Sub current, const BoundProjection& projection, bool last);
    // RL-04..RL-07: Window operators for the window functions of items and ORDER BY keys, one per
    // (PARTITION BY, ORDER BY); those expressions then read the result columns.
    Sub planWindows(Sub current, const BoundProjection& projection, std::vector<std::pair<ExprPtr, std::string>>& items,
        std::vector<ExprPtr>& orderKeys);
    Sub planUpdate(Sub current, const BoundUpdate& update);
    Sub planForeach(Sub current, const BoundForeach& foreach);
    // CY-91.
    Sub planSubqueryCall(Sub current, const BoundSubqueryCall& call);
    Sub planWritingCall(Sub current, const BoundSubqueryCall& call);
    Sub withCallOutputs(Sub current, const BoundSubqueryCall& call);
    // The rows after these updates ran on a copy of them: what they set is read again.
    Sub afterUpdatesOnCopy(Sub rows, const std::vector<BoundUpdate>& updates);
    Sub planAggregation(Sub current, const BoundProjection& projection,
        std::vector<std::pair<ExprPtr, std::string>>& items, std::vector<ExprPtr>& orderKeys);
    // PL-26: the variables an aggregation groups by entirely (the variable itself or a primary
    // key among its keys): other keys that read only these variables depend on them.
    std::set<std::string> determinedVariables(const BoundProjection& projection) const;
    bool dependsOnlyOn(const ExprPtr& key, const std::set<std::string>& variables) const;

    // Pattern building blocks.
    // An index lookup instead of the scan takes the conjuncts it answers exactly out of *predicates (IX-10).
    Sub scanNode(const NodeVariable& node, std::vector<ExprPtr>* predicates = nullptr,
        const std::set<std::string>* columns = nullptr);
    bool scanTemporalRel(const BoundMatch& match, std::vector<ExprPtr>& pending,
        std::vector<const RelVariable*>& rels, std::vector<Component>& comps);
    // IX-10..IX-12: a sorted index of `table` (CREATE INDEX, or a UNIQUE constraint's) whose columns the
    // conjuncts pin to constants: equal on all but the last, equal or bounded on the last. `position`: of the
    // table in the variable's PropertyColumn::perTable. Ranges only when estimated to keep few rows.
    struct IndexChoice {
        std::vector<property_id_t> columns;
        std::vector<ExprPtr> equal;
        std::optional<std::pair<ExprPtr, bool>> lower, upper; // value, inclusive
        std::vector<ExprPtr> used;
    };
    // `keyOk`: which key expressions may be used (default constantKey).
    std::optional<IndexChoice> chooseIndex(const catalog::TableEntry& table, const std::vector<PropertyColumn>& properties,
        size_t position, const std::vector<ExprPtr>& predicates,
        const std::function<bool(const Expr&)>* keyOk = nullptr) const;
    bool constantKey(const Expr& e) const;
    // KERN-O7: `n.p = $k` (or a range on $k) of a batch, `p` indexed: an IndexLookup probes every parameter
    // set's key at once over the component that holds the parameter columns; each match keeps its set's row.
    bool lookupByIndex(std::vector<Component>& comps, const BoundMatch& match, std::vector<ExprPtr>& pending,
        bool lazy);
    // IX-10, IX-11: the rows of a node variable from an index lookup instead of a scan.
    std::optional<Sub> indexScan(const NodeVariable& node, std::vector<ExprPtr>* predicates,
        const std::vector<processor::ScanColumn>& cols, const std::string& label);
    // The conjuncts an index lookup answers exactly leave `pending`: all but those on floating-point columns,
    // where NaN sorts above every number.
    void dropAnswered(const catalog::TableEntry& table, const IndexChoice& choice, std::vector<ExprPtr>& pending) const;
    // IX-12: a rel whose index the conjuncts can use, both end nodes unbound: its rels from the index, end
    // nodes from _SRC and _DST.
    bool scanRelByIndex(std::vector<ExprPtr>& pending, std::vector<const RelVariable*>& rels,
        std::vector<Component>& comps);
    void noteRelSnapshots(const BoundMatch& match, const std::vector<ExprPtr>& pending);
    std::map<const RelVariable*, Value> relSnapshots_; // rel -> AT VALID TIME constant (TK-07)
    // temporal hook (TE-01): time tests the extend of a rel makes itself, and those conjuncts for estimates.
    std::map<const RelVariable*, RelTimeCheck> relTimeChecks_;
    std::vector<ExprPtr> movedTimeConjuncts_;
    Sub withNodeExtras(Sub sub, const NodeVariable& node);
    Sub extend(Sub sub, const RelVariable& rel, bool fromLeft, const std::string& dstColumn,
        bool withRelId = true, const std::string& targetColumn = "");
    // targetColumn: the id column of the other end when it is bound already (graph hook: the operator
    // then returns each row's paths to that node only).
    Sub recursiveExtend(Sub sub, const RelVariable& rel, bool fromLeft, const std::string& dstColumn,
        const std::string& targetColumn = "");
    Sub withRelExtras(Sub sub, const RelVariable& rel);
    double nodeRows(const NodeVariable& node) const;
    double selectivity(const ExprPtr& predicate) const;
    // Estimated distinct values of a column of the plan (input rows when unknown).
    double distinctValues(const std::string& column, double inputRows) const;
    // Selectivity of conjuncts applied together: range predicates on the same property combine
    // into one interval estimated from the column's min / max with the actual constant or
    // parameter values (averaged over the parameter sets of a batch).
    double groupSelectivity(const std::vector<ExprPtr>& predicates) const;
    const std::vector<Value>& parameterValues(const std::string& name) const;
    // `bound`, when given: what the bound is (KERN-O6: a parameter, by name without "$", or a constant).
    bool rangeOf(const ExprPtr& p, size_t set, std::string& column, double& lo, double& hi,
        ParameterEstimate::Bound* bound = nullptr) const;
    std::optional<double> propertyFraction(const std::string& column, double lo, double hi) const;
    // The column's min, max and non-NULL rows per table (parts, total); none when a table's are unknown.
    std::optional<ParameterEstimate> columnShape(const std::string& column) const;
    // KERN-O6: a range estimate over `column` read a parameter: kept with the plan (once per signature).
    void noteParameterEstimate(const std::string& column, const std::vector<ParameterEstimate::Bound>& bounds) const;

    // PL-20: conjuncts of WITH ... WHERE and of later MATCHes that only read earlier columns move
    // to the earliest plain MATCH where all their columns exist.
    void pushDownPredicates(const BoundSingleQuery& single);
    bool pushConjunct(const BoundSingleQuery& single, ExprPtr conjunct, size_t part, int reading,
        const BoundMatch* origin);
    // PL-21: what the rest of a part reads after one of its reading clauses, and how a plan
    // materializes it late and drops everything else.
    std::set<std::string> liveAfter(const BoundSingleQuery& single, size_t part, size_t reading) const;
    void addLiveColumn(const std::string& column, std::set<std::string>& live) const;
    void addLiveExpr(const ExprPtr& e, std::set<std::string>& live) const;
    void addLiveNode(const NodeVariable& n, std::set<std::string>& live) const;
    void addLiveRel(const RelVariable& r, std::set<std::string>& live) const;
    // Column c can be read from this schema, or fetched by an id column it holds.
    bool available(const Schema& s, const std::string& c) const;
    bool allAvailable(const Schema& s, const std::set<std::string>& cols) const;
    // Fetches the columns in `wanted` that the schema's id columns can provide.
    Sub gatherColumns(Sub sub, const std::set<std::string>& wanted);
    Sub prune(Sub sub, const std::set<std::string>& needed);
    // A Limit that keeps the first `count` rows.
    Sub firstRows(Sub sub, int64_t skip, int64_t count);
    Sub firstRows(Sub sub, const RowWindow& window);
    // The SKIP / LIMIT of the projection being planned already applied below it (PL-22).
    bool limitApplied_ = false;

    // Expressions.
    ExprPtr prepare(const ExprPtr& e) const;
    Sub filter(Sub sub, const ExprPtr& predicate);
    Sub applyPredicates(Sub sub, std::vector<ExprPtr>& pending, bool all);
    Sub ensureColumns(Sub sub, const std::vector<ExprPtr>& exprs);
    Sub computeSubquery(Sub sub, const BoundSubquery& sq);

    // ---- RL-01..RL-03: VALUE, COLLECT, IN COLLECT, CTEs ------------------------------------------
    // A correlated body runs on the distinct outer values (the domain), not per row. Its rows carry
    // the columns below through every projection, the way a batch carries #q, and it groups, limits
    // and sorts per key; the outer rows then join its result on the keys.
    struct Correlation {
        std::vector<std::string> keys;    // identify the outer values; NULLs in them are equal
        std::vector<std::string> columns; // the keys and what else of the outer rows the body reads
        std::shared_ptr<processor::SharedTable> domain;
        double rows = 1;
    };
    std::optional<Correlation> correlated_; // of the body being planned
    bool unbatched_ = false;                // that body reads no parameter
    // What is saved around planning a body inside a plan.
    class BodyScope {
    public:
        explicit BodyScope(QueryPlanner& p)
            : p_(p), correlated_(std::move(p.correlated_)), unbatched_(p.unbatched_),
              limitApplied_(p.limitApplied_), hopWindow_(std::move(p.hopWindow_)) {
            p_.correlated_.reset();
            p_.hopWindow_.reset();
        }
        ~BodyScope() {
            p_.correlated_ = std::move(correlated_);
            p_.unbatched_ = unbatched_;
            p_.limitApplied_ = limitApplied_;
            p_.hopWindow_ = std::move(hopWindow_);
        }
        BodyScope(const BodyScope&) = delete;
        BodyScope& operator=(const BodyScope&) = delete;

    private:
        QueryPlanner& p_;
        std::optional<Correlation> correlated_;
        bool unbatched_, limitApplied_;
        std::optional<HopWindowPlan> hopWindow_;
    };
    struct BodyPlan {
        Sub left;                      // the outer rows
        Sub rows;                      // keys + value
        std::vector<std::string> keys; // empty: uncorrelated, one result for all outer rows
        std::string value;
    };
    bool isCarried(const std::string& column) const {
        return correlated_ &&
               std::find(correlated_->columns.begin(), correlated_->columns.end(), column) != correlated_->columns.end();
    }
    Sub domainScan() {
        return make(std::make_unique<processor::SharedScan>(correlated_->domain), correlated_->rows);
    }
    Sub planBodyQuery(const BoundBody& body);
    BodyPlan planBody(Sub sub, const BoundSubquery& sq);
    Sub computeValue(Sub sub, const BoundSubquery& sq);
    Sub computeList(Sub sub, const BoundSubquery& sq);
    // x IN COLLECT { ... } with its three-valued result, a BOOL column.
    Sub computeIn(Sub sub, const BoundSubquery& sq);
    // The same as a WHERE conjunct, where FALSE and NULL both drop the row: a semi join, or for NOT an
    // anti join behind the checks of what NULL means.
    Sub filterIn(Sub sub, const BoundSubquery& sq, bool negated);
    // The subquery of a conjunct `x IN COLLECT` or `NOT x IN COLLECT` not computed yet, if p is one.
    const BoundSubquery* inConjunct(const ExprPtr& p, bool& negated, const Schema& schema) const;
    // Puts the column of x on the rows and returns its name.
    std::string inValueColumn(Sub& sub, const BoundSubquery& sq);
    // The outer rows with what they need to know of their set: n rows, of which nn are not NULL.
    Sub withSetSizes(BodyPlan& plan, Sub rowsOfSet, const std::string& n, const std::string& nn);
    bool isSubqueryColumn(const std::string& column) const {
        return std::any_of(query_.subqueries.begin(), query_.subqueries.end(),
            [&](const BoundSubquery& q) { return q.column == column; });
    }
    // Uncorrelated `x IN COLLECT`: the distinct values become the input of a first MATCH of no rels, which
    // joins on x = value and can use every index and join order.
    void inputFromIn(std::optional<Sub>& current, const BoundMatch& match, std::vector<ExprPtr>& pending);
    // `WITH collect(x) AS l MATCH ... WHERE list_contains(l, y)`: a list in the single row of a global
    // aggregate. Carried through the MATCH, it would be copied to every row of its joins. Its distinct
    // elements take its place: the input of a MATCH of no rels, which joins on y = element and can use the
    // index (inputFromList), or joined to the rows of a pattern, planned alone (matchThenList).
    void inputFromList(std::optional<Sub>& current, const BoundMatch& match, std::vector<ExprPtr>& pending,
        const std::set<std::string>* live);
    std::optional<Sub> matchThenList(std::optional<Sub>& current, const BoundMatch& match, const std::set<std::string>* live,
        const std::optional<RowWindow>& limitHint);
    bool canReplaceList(const ExprPtr& p, const std::optional<Sub>& current, const BoundMatch& match,
        const std::vector<ExprPtr>& pending, const std::set<std::string>* live) const;
    Sub distinctElements(Sub current, const ExprPtr& list, const std::string& element);
    std::set<std::string> oneRowColumns_; // set when the rows so far are the single row of a global aggregate
    Sub limitPerKey(Sub sub, const std::vector<ExprPtr>& orderKeys, const BoundProjection& proj, int64_t skip,
        int64_t limit, const std::string& skipColumn, const std::string& limitColumn);
    struct PlannedCte {
        std::shared_ptr<processor::SharedTable> table;
        double rows = 0;
    };
    std::map<uint32_t, PlannedCte> plannedCtes_;
    Sub planCteRead(std::optional<Sub> current, const BoundCteRead& read);
    Sub addColumns(Sub sub, std::vector<std::pair<processor::ExprPtr, std::string>> extra);
    Sub project(Sub sub, const std::vector<std::pair<ExprPtr, std::string>>& items);
    Sub keepColumns(Sub sub, const std::vector<std::string>& names);
    std::vector<std::string> carriedColumns(const Schema& s, const std::string& varId) const;
    // Columns every row keeps through projections: those of the batch (parameterColumns) and of the
    // correlated body being planned.
    std::vector<std::string> batchColumns(const Schema& s) const;
    std::vector<std::string> parameterColumns(const Schema& s) const;
    int64_t countValue(const ExprPtr& e, const char* what) const;
    // KERN-O4: the parameter a SKIP / LIMIT count names in a single (not batched) execution; empty otherwise.
    std::string countParameter(const ExprPtr& e) const;
    std::vector<std::string> labelNames(bool rels) const;
    // The property columns of a node / rel value in field order: the tables' properties in
    // declaration order, each name once (as the binder types the value).
    std::vector<const PropertyColumn*> valueProperties(const std::vector<PropertyColumn>& props,
        const std::vector<table_id_t>& tables) const {
        std::vector<const PropertyColumn*> out;
        for (auto t : tables) {
            for (const auto& def : catalog().getTable(t).properties) {
                for (const auto& p : props) {
                    if (catalog::Catalog::namesEqual(p.name, def.name) &&
                        std::find(out.begin(), out.end(), &p) == out.end()) {
                        out.push_back(&p);
                    }
                }
            }
        }
        return out;
    }

    const BoundQuery& query_;
    const PlanOptions& options_;
    bool lazy_ = false;
    // PL-20: conjuncts moved by pushDownPredicates: added to these matches, dropped where they were.
    std::map<const BoundMatch*, std::vector<ExprPtr>> pushed_;
    std::set<const Expr*> moved_;
    // Projected columns that only rename another column (estimates follow them).
    std::map<std::string, std::string> aliases_;
    const std::string& resolveAlias(const std::string& column) const {
        const std::string* c = &column;
        for (auto it = aliases_.find(*c); it != aliases_.end(); it = aliases_.find(*c)) {
            c = &it->second;
        }
        return *c;
    }
    // The property a column reads and the tables it is in, when it is a property of a variable.
    struct PropertyRef {
        const PropertyColumn* property = nullptr;
        const std::vector<table_id_t>* tables = nullptr;
    };
    PropertyRef propertyOf(const std::string& column) const;
    // Fraction of NULLs of a property; -1 when unknown.
    double nullFraction(const std::string& column) const;
    // Distinct values of a property over its tables (0 when unknown).
    double propertyDistinct(const std::string& column) const;
    // PL-11: the fraction of a property's rows in segments whose zone maps admit `op value`.
    double zoneFraction(const std::string& column, processor::GraphReader::ZoneOp op, const Value& value) const;
    double recursiveDegree(const RelVariable& rel, double base) const;
    mutable std::map<std::string, std::vector<Value>> parameterValues_;
    mutable bool readsParameterValues_ = false; // OPS-05: countValue put a parameter's value in the plan
    mutable std::vector<ParameterEstimate> parameterEstimates_; // KERN-O6
    mutable std::set<std::string> parameterEstimateKeys_;
    std::map<std::string, NodeVariable*> nodes_;
    std::map<std::string, RelVariable*> rels_;
    std::map<std::string, PathVariable*> paths_;
    Sub buildPath(Sub sub, const PathVariable& path);
    std::vector<table_id_t> recursionTables(const RelVariable& r) const {
        std::vector<table_id_t> tables;
        for (auto c : r.connections) {
            const auto* conn = catalog().findRelTableOfConnection(c)->findConnection(c);
            for (auto t : {conn->src, conn->dst}) {
                if (std::find(tables.begin(), tables.end(), t) == tables.end()) {
                    tables.push_back(t);
                }
            }
        }
        return tables;
    }
    std::vector<StructField> mergedFields(const std::vector<table_id_t>& tables) const {
        std::vector<StructField> fields;
        for (auto t : tables) {
            for (const auto& p : catalog().getTable(t).properties) {
                bool seen = std::any_of(fields.begin(), fields.end(),
                    [&](const StructField& f) { return catalog::Catalog::namesEqual(f.name, p.name); });
                if (!seen) {
                    fields.emplace_back(p.name, p.type);
                }
            }
        }
        return fields;
    }
    int nextTemp_ = 0;
};

// ---- entry ----------------------------------------------------------------------------------

// CY-91: one step of a statement with CALL { } IN TRANSACTIONS.
Plan QueryPlanner::runCallStage() {
    const auto& single = query_.singles[0];
    stageCall_ = &std::get<BoundSubqueryCall>(single.parts[query_.callPart].reading[query_.callReading]);
    Sub sub;
    auto rows = [&] {
        return make(std::make_unique<processor::TableSource>(options_.callRows, options_.callSchema, "rows around the CALL"),
            static_cast<double>(options_.callRows->num_rows()));
    };
    switch (options_.callStage) {
    case CallStage::BEFORE_CALL: sub = planSingle(single); break;
    case CallStage::CALL_BATCH: sub = planSubqueryCall(rows(), *stageCall_); break;
    default:
        skipToCall_ = true;
        sub = planSingle(single, rows());
    }
    Plan plan;
    plan.names = sub.schema().names;
    plan.types = sub.schema().types;
    plan.root = std::move(sub.op);
    return plan;
}

Plan QueryPlanner::run() {
    if (options_.callStage != CallStage::WHOLE) {
        return runCallStage();
    }
    std::vector<OperatorPtr> roots;
    std::vector<double> rows;
    for (const auto& single : query_.singles) {
        auto sub = planSingle(single);
        rows.push_back(sub.rows);
        roots.push_back(std::move(sub.op));
    }
    Plan plan;
    if (isBatched()) {
        plan.names.push_back("q");
        plan.types.push_back(TypeID::INT64);
    }
    for (size_t i = 0; i < query_.outputNames.size(); i++) {
        plan.names.push_back(query_.outputNames[i]);
        plan.types.push_back(query_.outputTypes[i]);
    }
    std::vector<Sub> subs;
    for (size_t i = 0; i < roots.size(); i++) {
        subs.push_back(Sub{std::move(roots[i]), rows[i]});
    }
    plan.root = combineSingles(std::move(subs), query_.unionAll, query_.setOps).op;
    plan.readsParameterValues = readsParameterValues_;
    plan.parameterEstimates = parameterEstimates_;
    return plan;
}

Sub QueryPlanner::combineSingles(std::vector<Sub> subs, const std::vector<bool>& all, const std::vector<SetOperator>& ops) {
    if (subs.size() == 1) {
        return std::move(subs[0]);
    }
    const auto names = subs[0].schema().names;
    auto unionOf = [&](std::vector<Sub> inputs, bool distinct) {
        double total = 0;
        std::vector<OperatorPtr> roots;
        for (auto& s : inputs) {
            total += s.rows;
            roots.push_back(std::move(s.op));
        }
        auto u = make(std::make_unique<processor::UnionAll>(std::move(roots), names), total);
        return distinct ? make(std::make_unique<processor::Distinct>(std::move(u.op)), u.rows) : std::move(u);
    };
    if (std::all_of(ops.begin(), ops.end(), [](SetOperator op) { return op == SetOperator::UNION; })) {
        return unionOf(std::move(subs), std::any_of(all.begin(), all.end(), [](bool isAll) { return !isAll; }));
    }
    using SetOp = processor::SetOperation;
    auto setOperation = [&](SetOp::Kind kind, bool isAll, Sub left, Sub right) {
        const double rows = kind == SetOp::Kind::INTERSECT ? std::min(left.rows, right.rows) : left.rows;
        return make(std::make_unique<SetOp>(kind, isAll, std::move(left.op), std::move(right.op)), rows);
    };
    // CY-96: INTERSECT first, then the rest from the left.
    std::vector<Sub> terms;
    std::vector<size_t> between; // the operator before each term after the first
    terms.push_back(std::move(subs[0]));
    for (size_t i = 0; i < ops.size(); i++) {
        if (ops[i] == SetOperator::INTERSECT) {
            terms.back() = setOperation(SetOp::Kind::INTERSECT, all[i], std::move(terms.back()), std::move(subs[i + 1]));
        } else {
            between.push_back(i);
            terms.push_back(std::move(subs[i + 1]));
        }
    }
    Sub result = std::move(terms[0]);
    for (size_t t = 0; t < between.size(); t++) {
        const auto i = between[t];
        if (ops[i] == SetOperator::EXCEPT) {
            result = setOperation(SetOp::Kind::EXCEPT, all[i], std::move(result), std::move(terms[t + 1]));
        } else {
            std::vector<Sub> both;
            both.push_back(std::move(result));
            both.push_back(std::move(terms[t + 1]));
            result = unionOf(std::move(both), !all[i]);
        }
    }
    return result;
}

Sub QueryPlanner::start() {
    if (isBatched()) {
        return make(processor::TableSource::parameters(options_.parameterTable, options_.parameterSchema),
            static_cast<double>(options_.batchSize));
    }
    return make(std::make_unique<processor::SingleRowSource>(), 1);
}

Sub QueryPlanner::planSingle(const BoundSingleQuery& single, std::optional<Sub> input) {
    if (!input) {
        if (auto counted = countFromStatistics(single)) {
            return std::move(*counted);
        }
    }
    std::optional<Sub> current = std::move(input);
    if (!current && isBatched()) {
        current = start();
    }
    for (size_t p = 0; p < single.parts.size(); p++) {
        const auto& part = single.parts[p];
        // PL-22: a LIMIT without ORDER BY, DISTINCT or aggregation needs only that many rows of
        // the last reading clause.
        std::optional<RowWindow> limitHint;
        const auto& proj = part.projection;
        if (lazy_ && !isBatched() && !correlated_ && part.updates.empty() && proj.orderBy.empty() && !proj.distinct &&
            !proj.aggregating && !proj.windowed && proj.limit) {
            auto limit = countValue(proj.limit, "limit");
            auto skip = countValue(proj.skip, "skip");
            if (limit >= 0 && skip != -2) {
                limitHint = RowWindow{std::max<int64_t>(skip, 0), limit, countParameter(proj.skip),
                    countParameter(proj.limit)};
            }
        }
        limitApplied_ = false;
        for (size_t i = 0; i < part.reading.size(); i++) {
            const auto& r = part.reading[i];
            if (stageCall_ && std::get_if<BoundSubqueryCall>(&r) == stageCall_) {
                if (options_.callStage == CallStage::BEFORE_CALL) {
                    return current ? std::move(*current) : start();
                }
                skipToCall_ = false;
                continue;
            }
            if (skipToCall_) {
                continue;
            }
            std::set<std::string> live;
            if (lazy_) {
                live = liveAfter(single, p, i);
            }
            const auto* liveSet = lazy_ ? &live : nullptr;
            const auto hint = i + 1 == part.reading.size() ? limitHint : std::nullopt;
            if (const auto* m = std::get_if<BoundMatch>(&r)) {
                if (m->optional) {
                    // A count read at run time is not pushed below an OPTIONAL MATCH.
                    current = planOptionalMatch(current ? std::move(*current) : start(), *m, liveSet,
                        hint && !hint->parameterized() ? hint->skip + hint->limit : -1);
                } else {
                    current = planMatch(std::move(current), *m, liveSet, hint);
                    // NEW-4: a FOR SYSTEM TIME range is planned without the hint.
                    limitApplied_ = hint.has_value() && !m->systemRange;
                }
            } else if (const auto* u = std::get_if<BoundUnwind>(&r)) {
                // temporal hook (TE-07): a hop-window aggregation need not expand its rows.
                hopWindow_ = current && !isBatched() && !correlated_ && &r == &part.reading.back() && part.updates.empty() && !part.projection.windowed ?
                                 hopWindowPlan(*u, part.projection) :
                                 std::nullopt;
                if (hopWindow_) {
                    auto marker = prepare(hopWindow_->marker);
                    current = ensureColumns(std::move(*current), {marker});
                    current = addColumns(std::move(*current),
                        {{processor::physicalExpr(marker, current->schema()), hopWindow_->column}});
                } else {
                    current = planUnwind(std::move(current), *u);
                }
            } else if (const auto* l = std::get_if<BoundLoadFrom>(&r)) {
                current = planLoadFrom(std::move(current), *l);
            } else if (const auto* t = std::get_if<BoundCteRead>(&r)) {
                current = planCteRead(std::move(current), *t);
            } else if (const auto* s = std::get_if<BoundSubqueryCall>(&r)) {
                current = planSubqueryCall(current ? std::move(*current) : start(), *s);
            } else {
                current = planCall(std::move(current), std::get<BoundCall>(r));
            }
            oneRowColumns_.clear();
        }
        if (skipToCall_) {
            continue;
        }
        for (const auto& u : part.updates) {
            current = planUpdate(current ? std::move(*current) : start(), u);
        }
        if (!current) {
            current = start();
        }
        if (part.projection.isReturn && part.projection.items.empty()) {
            // The query ends with an updating clause: run everything, return nothing.
            current = make(std::make_unique<processor::Sink>(std::move(current->op)), 0);
            continue;
        }
        current = planProjection(std::move(*current), part.projection, p + 1 == single.parts.size());
        oneRowColumns_.clear();
        const auto isAggregate = [](const ProjectionItem& item) {
            bool found = false;
            if (item.expr) {
                visit(item.expr, [&](const ExprPtr& x) { found |= x->kind == ExprKind::AGGREGATE; });
            }
            return found;
        };
        if (proj.aggregating && !isBatched() && !correlated_ && std::all_of(proj.items.begin(), proj.items.end(), isAggregate)) {
            for (const auto& item : proj.items) {
                oneRowColumns_.insert(item.column);
            }
        }
    }
    return std::move(*current);
}

// ---- expressions ----------------------------------------------------------------------------

// Parameters become columns of the parameter table in batched execution; subquery placeholders
// become the columns that hold their results.
ExprPtr QueryPlanner::prepare(const ExprPtr& e) const {
    if (!e) {
        return e;
    }
    return rewrite(e, [&](const ExprPtr& x) -> ExprPtr {
        if (x->kind == ExprKind::PARAMETER && isBatched()) {
            auto name = "$" + x->name;
            auto idx = options_.parameterSchema.indexOf(name);
            if (idx < 0) {
                throw BinderException("Parameter " + x->name + " not found.");
            }
            return expr::castIfNeeded(
                expr::column(0, options_.parameterSchema.types[idx], name), x->type);
        }
        if (x->kind == ExprKind::SUBQUERY) {
            return expr::column(0, x->type, query_.subqueries.at(x->index).column);
        }
        return x;
    });
}

Sub QueryPlanner::filter(Sub sub, const ExprPtr& predicate) {
    auto rows = sub.rows * selectivity(predicate);
    auto pe = processor::physicalExpr(predicate, sub.schema());
    return make(std::make_unique<processor::Filter>(std::move(sub.op), pe), rows);
}

Sub QueryPlanner::applyPredicates(Sub sub, std::vector<ExprPtr>& pending, bool all) {
    std::vector<ExprPtr> later, ready;
    for (auto& p : pending) {
        if (all || (lazy_ ? allAvailable(sub.schema(), columnsOf(p)) : hasAll(sub.schema(), columnsOf(p)))) {
            ready.push_back(p);
        } else {
            later.push_back(p);
        }
    }
    pending = std::move(later);
    if (ready.empty()) {
        return sub;
    }
    // PL-20: a conjunct whose value is known decides nothing, or empties the plan.
    if (options_.optimize) {
        std::vector<ExprPtr> open;
        bool none = false;
        for (const auto& p : ready) {
            auto folded = foldConstants(p);
            if (folded->kind != ExprKind::LITERAL) {
                open.push_back(p);
            } else if (folded->value.isNull() || folded->type.id() != TypeID::BOOL || !folded->value.get<uint8_t>()) {
                none = true;
            }
        }
        if (none && query_.readOnly) {
            return make(std::make_unique<processor::EmptySource>(sub.schema()), 0);
        }
        ready = std::move(open);
        if (ready.empty()) {
            return sub;
        }
    }
    // Conjuncts that are ready together form one filter (one pass, one combined estimate). RL-02: what
    // reads no subquery goes first, then IN COLLECT as joins on what is left, then other subqueries,
    // which then run for fewer outer values.
    std::vector<ExprPtr> plain, inSubqueries, others;
    for (const auto& p : ready) {
        bool negated = false;
        auto cols = columnsOf(p);
        if (inConjunct(p, negated, sub.schema())) {
            inSubqueries.push_back(p);
        } else if (std::any_of(cols.begin(), cols.end(), [&](const std::string& c) { return isSubqueryColumn(c); })) {
            others.push_back(p);
        } else {
            plain.push_back(p);
        }
    }
    auto filterAll = [&](Sub in, const std::vector<ExprPtr>& conjuncts) {
        if (conjuncts.empty()) {
            return in;
        }
        in = ensureColumns(std::move(in), conjuncts);
        ExprPtr combined = conjuncts[0];
        for (size_t i = 1; i < conjuncts.size(); i++) {
            combined = expr::andOf(combined, conjuncts[i]);
        }
        auto rows = in.rows * groupSelectivity(conjuncts);
        auto pe = processor::physicalExpr(combined, in.schema());
        return make(std::make_unique<processor::Filter>(std::move(in.op), pe), rows);
    };
    sub = filterAll(std::move(sub), plain);
    for (const auto& p : inSubqueries) {
        bool negated = false;
        const auto* sq = inConjunct(p, negated, sub.schema());
        sub = filterIn(std::move(sub), *sq, negated);
    }
    return filterAll(std::move(sub), others);
}

const std::vector<Value>& QueryPlanner::parameterValues(const std::string& name) const {
    auto it = parameterValues_.find(name);
    if (it != parameterValues_.end()) {
        return it->second;
    }
    std::vector<Value> values;
    if (isBatched()) {
        // A sample of the batch's values (parameters, not query rows).
        auto idx = options_.parameterSchema.indexOf(name);
        if (idx >= 0) {
            auto all = processor::copyColumnToHost(options_.parameterTable->view().column(idx),
                options_.parameterSchema.types[idx]);
            const size_t step = std::max<size_t>(1, all.size() / 256);
            for (size_t i = 0; i < all.size(); i += step) {
                values.push_back(all[i]);
            }
        }
    } else if (options_.parameters) {
        auto key = name.size() > 1 && name[0] == '$' ? name.substr(1) : name;
        if (auto p = options_.parameters->find(key); p != options_.parameters->end()) {
            values.push_back(p->second);
        }
    }
    return parameterValues_[name] = std::move(values);
}

static std::optional<double> numericValue(const Value& v) {
    if (v.isNull()) {
        return std::nullopt;
    }
    switch (v.type().id()) {
    case TypeID::INT8: return v.get<int8_t>();
    case TypeID::INT16: return v.get<int16_t>();
    case TypeID::INT32:
    case TypeID::DATE: return v.get<int32_t>();
    case TypeID::INT64:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ: return static_cast<double>(v.get<int64_t>());
    case TypeID::INT128: return static_cast<double>(v.get<__int128>());
    case TypeID::UINT8: return v.get<uint8_t>();
    case TypeID::UINT16: return v.get<uint16_t>();
    case TypeID::UINT32: return v.get<uint32_t>();
    case TypeID::UINT64: return static_cast<double>(v.get<uint64_t>());
    case TypeID::FLOAT: return v.get<float>();
    case TypeID::DOUBLE: return v.get<double>();
    case TypeID::DECIMAL: {
        double unscaled = v.type().precision() <= 18 ? static_cast<double>(v.get<int64_t>())
                                                     : static_cast<double>(v.get<__int128>());
        return unscaled / std::pow(10.0, v.type().scale());
    }
    default: return std::nullopt;
    }
}

static const Expr* stripCasts(const Expr* e) {
    while (e->kind == ExprKind::CAST) {
        e = e->children[0].get();
    }
    return e;
}

bool QueryPlanner::rangeOf(const ExprPtr& p, size_t set, std::string& column, double& lo,
    double& hi, ParameterEstimate::Bound* bound) const {
    if (p->kind != ExprKind::COMPARISON || p->cmp == CmpOp::EQ || p->cmp == CmpOp::NE) {
        return false;
    }
    for (int side = 0; side < 2; side++) {
        const auto* col = stripCasts(p->children[side].get());
        const auto* val = stripCasts(p->children[1 - side].get());
        if (col->kind != ExprKind::COLUMN || startsWith(col->name, "$")) {
            continue;
        }
        Value v;
        if (val->kind == ExprKind::LITERAL) {
            v = val->value;
        } else if (val->kind == ExprKind::PARAMETER || (val->kind == ExprKind::COLUMN && startsWith(val->name, "$"))) {
            const auto& values = parameterValues(val->kind == ExprKind::PARAMETER ? val->name : val->name);
            if (values.empty()) {
                return false;
            }
            v = values[set % values.size()];
        } else {
            continue;
        }
        auto x = numericValue(v);
        if (!x) {
            return false;
        }
        // col < x, col <= x, col > x, col >= x (flipped when the column is on the right).
        bool upper = (p->cmp == CmpOp::LT || p->cmp == CmpOp::LE) == (side == 0);
        column = col->name;
        lo = upper ? -INFINITY : *x;
        hi = upper ? *x : INFINITY;
        if (bound) {
            std::string name; // the parameter's name without "$" (a batch's column is "$name")
            if (val->kind == ExprKind::PARAMETER || (isBatched() && val->kind == ExprKind::COLUMN)) {
                name = startsWith(val->name, "$") ? val->name.substr(1) : val->name;
            }
            *bound = {name, *x, upper};
        }
        return true;
    }
    return false;
}

std::optional<ParameterEstimate> QueryPlanner::columnShape(const std::string& column) const {
    auto ref = propertyOf(column);
    if (!ref.property) {
        return std::nullopt;
    }
    const auto* prop = ref.property;
    const auto* tables = ref.tables;
    if (prop->mixedTypes) {
        return std::nullopt;
    }
    ParameterEstimate shape;
    for (size_t t = 0; t < tables->size(); t++) {
        auto table = (*tables)[t];
        double rows = static_cast<double>(reader().numRows(table));
        shape.total += rows;
        if (prop->perTable[t] == catalog::INVALID_PROPERTY_ID || rows == 0) {
            continue;
        }
        auto stats = reader().columnStatistics(table, prop->perTable[t]);
        if (!stats) {
            return std::nullopt;
        }
        auto mn = numericValue(stats->min), mx = numericValue(stats->max);
        if (!mn || !mx) {
            return std::nullopt;
        }
        shape.parts.push_back({*mn, *mx, std::max(0.0, rows - static_cast<double>(stats->nullCount))});
    }
    return shape;
}

// The fraction of the shape's rows in [lo, hi] (uniform between each table's min and max).
static double shapeFraction(const ParameterEstimate& shape, double lo, double hi) {
    double matching = 0;
    for (const auto& part : shape.parts) {
        double frac;
        if (part.max <= part.min) {
            frac = (lo <= part.min && part.min <= hi) ? 1.0 : 0.0;
        } else {
            frac = std::clamp((std::min(hi, part.max) - std::max(lo, part.min)) / (part.max - part.min), 0.0, 1.0);
        }
        matching += frac * part.nonNull;
    }
    return shape.total > 0 ? matching / shape.total : 0.0;
}

std::optional<double> QueryPlanner::propertyFraction(const std::string& column, double lo, double hi) const {
    auto shape = columnShape(column);
    if (!shape) {
        return std::nullopt;
    }
    return shapeFraction(*shape, lo, hi);
}

void QueryPlanner::noteParameterEstimate(const std::string& column, const std::vector<ParameterEstimate::Bound>& bounds) const {
    if ((!isBatched() && !options_.parameters) ||
        std::none_of(bounds.begin(), bounds.end(), [](const auto& b) { return !b.parameter.empty(); })) {
        return;
    }
    auto shape = columnShape(column);
    if (!shape) {
        return; // a default selectivity, whatever the values
    }
    std::string key = column;
    for (const auto& b : bounds) {
        key += (b.upper ? "<" : ">") + (b.parameter.empty() ? std::to_string(b.value) : "$" + b.parameter);
    }
    if (!parameterEstimateKeys_.insert(key).second) {
        return;
    }
    shape->bounds = bounds;
    if (isBatched()) {
        // The sample of the batch's values the estimates read (parameterValues), as sets.
        std::vector<std::unordered_map<std::string, Value>> sets;
        for (const auto& b : bounds) {
            if (b.parameter.empty()) {
                continue;
            }
            const auto& values = parameterValues("$" + b.parameter);
            sets.resize(std::max(sets.size(), values.size()));
            for (size_t i = 0; i < values.size(); i++) {
                sets[i][b.parameter] = values[i];
            }
        }
        shape->planned = estimateClass(shape->fractionOf(sets));
    } else {
        shape->planned = estimateClass(shape->fractionOf(*options_.parameters));
    }
    parameterEstimates_.push_back(std::move(*shape));
}

double QueryPlanner::groupSelectivity(const std::vector<ExprPtr>& given) const {
    // temporal hook (TO-05): valid-time pairs from histograms.
    auto predicates = given;
    double temporalPart = 1;
    if (options_.reader) {
        temporalPart = validTimeSelectivity(predicates, nodes_, rels_, *options_.reader);
    }
    size_t sets = 1;
    if (isBatched()) {
        sets = std::min<size_t>(256, static_cast<size_t>(std::max<int64_t>(1, options_.batchSize)));
    }
    double total = 0;
    for (size_t s = 0; s < sets; s++) {
        std::map<std::string, std::pair<double, double>> ranges;
        std::map<std::string, std::vector<ParameterEstimate::Bound>> bounds; // KERN-O6
        double other = 1;
        for (const auto& p : predicates) {
            std::string col;
            double lo, hi;
            ParameterEstimate::Bound bound;
            if (rangeOf(p, s, col, lo, hi, &bound)) {
                bounds[col].push_back(bound);
                auto [it, fresh] = ranges.emplace(col, std::make_pair(lo, hi));
                if (!fresh) {
                    it->second.first = std::max(it->second.first, lo);
                    it->second.second = std::min(it->second.second, hi);
                }
                continue;
            }
            other *= selectivity(p);
        }
        double sel = other;
        for (const auto& [col, r] : ranges) {
            auto f = r.first > r.second ? std::optional<double>(0.0)
                                        : propertyFraction(resolveAlias(col), r.first, r.second);
            noteParameterEstimate(resolveAlias(col), bounds[col]);
            sel *= f ? *f : (std::isinf(r.first) || std::isinf(r.second) ? 1.0 / 3 : 1.0 / 9);
        }
        total += sel;
    }
    return temporalPart * total / static_cast<double>(sets);
}

QueryPlanner::PropertyRef QueryPlanner::propertyOf(const std::string& column) const {
    PropertyRef ref;
    auto dot = column.find('.');
    if (dot == std::string::npos || !options_.reader) {
        return ref;
    }
    auto var = column.substr(0, dot);
    if (auto it = nodes_.find(var); it != nodes_.end()) {
        ref.property = it->second->findProperty(column);
        ref.tables = &it->second->tables;
    } else if (auto r = rels_.find(var); r != rels_.end()) {
        ref.property = r->second->findProperty(column);
        ref.tables = &r->second->connections;
    }
    return ref;
}

double QueryPlanner::propertyDistinct(const std::string& column) const {
    auto ref = propertyOf(column);
    if (!ref.property) {
        return 0;
    }
    double distinct = 0;
    for (size_t t = 0; t < ref.tables->size(); t++) {
        auto table = (*ref.tables)[t];
        auto property = ref.property->perTable[t];
        if (property == catalog::INVALID_PROPERTY_ID) {
            continue;
        }
        const auto* entry = catalog().findTable(table);
        distinct += entry && entry->isNode() && entry->primaryKey == property
                        ? static_cast<double>(reader().numRows(table))
                        : static_cast<double>(reader().distinctCount(table, property));
    }
    return distinct;
}

double QueryPlanner::nullFraction(const std::string& column) const {
    auto ref = propertyOf(column);
    if (!ref.property) {
        return -1;
    }
    double nulls = 0, total = 0;
    for (size_t t = 0; t < ref.tables->size(); t++) {
        auto table = (*ref.tables)[t];
        double rows = static_cast<double>(reader().numRows(table));
        total += rows;
        if (ref.property->perTable[t] == catalog::INVALID_PROPERTY_ID) {
            nulls += rows;
        } else if (auto stats = reader().columnStatistics(table, ref.property->perTable[t])) {
            nulls += std::min(rows, static_cast<double>(stats->nullCount));
        } else {
            return -1;
        }
    }
    return total > 0 ? nulls / total : 0;
}

double QueryPlanner::zoneFraction(const std::string& column, processor::GraphReader::ZoneOp op, const Value& value) const {
    auto ref = propertyOf(column);
    if (!ref.property) {
        return 1;
    }
    if (ref.property->mixedTypes) {
        return 1;
    }
    double kept = 0, total = 0;
    for (size_t t = 0; t < ref.tables->size(); t++) {
        auto table = (*ref.tables)[t];
        double rows = static_cast<double>(reader().numRows(table));
        total += rows;
        auto segments = reader().numSegments(table);
        if (ref.property->perTable[t] == catalog::INVALID_PROPERTY_ID || segments == 0) {
            continue;
        }
        auto matching = reader().segmentsMatching(table, ref.property->perTable[t], op, value);
        kept += rows * static_cast<double>(matching.size()) / segments;
    }
    return total > 0 ? kept / total : 1;
}

double QueryPlanner::distinctValues(const std::string& rawColumn, double inputRows) const {
    const auto& column = resolveAlias(rawColumn);
    if (column == BATCH_COLUMN) {
        return static_cast<double>(std::max<int64_t>(1, options_.batchSize));
    }
    if (startsWith(column, "$")) {
        return 1; // constant per parameter set
    }
    auto dot = column.find('.');
    if (options_.reader) {
        auto var = dot == std::string::npos ? column : column.substr(0, dot);
        if (auto it = nodes_.find(var); it != nodes_.end()) {
            const auto& n = *it->second;
            if (column == n.idColumn() || column == n.id) {
                return std::min(inputRows, nodeRows(n));
            }
            if (column == n.labelColumn()) {
                return std::min(inputRows, static_cast<double>(n.tables.size()));
            }
        } else if (auto r = rels_.find(var); r != rels_.end()) {
            double edges = 0;
            for (auto c : r->second->connections) {
                edges += static_cast<double>(reader().numRows(c));
            }
            if (column == r->second->idColumn() || column == r->second->id) {
                return std::min(inputRows, edges);
            }
            if (column == r->second->labelColumn()) {
                return std::min(inputRows, static_cast<double>(r->second->connections.size()));
            }
        }
        double distinct = propertyDistinct(column);
        if (distinct > 0) {
            // + NULL. With fewer input rows than distinct values, nearly all rows differ.
            return std::min(inputRows, distinct + 1);
        }
    }
    return std::max(1.0, inputRows / 2);
}

double QueryPlanner::selectivity(const ExprPtr& p) const {
    using ZoneOp = processor::GraphReader::ZoneOp;
    const auto* e = stripCasts(p.get());
    switch (e->kind) {
    case ExprKind::COMPARISON: {
        const auto* lhs = stripCasts(e->children[0].get());
        const auto* rhs = stripCasts(e->children[1].get());
        // column OP column
        if (lhs->kind == ExprKind::COLUMN && rhs->kind == ExprKind::COLUMN && !startsWith(rhs->name, "$") &&
            !startsWith(lhs->name, "$")) {
            const double unknown = 1e6;
            double a = distinctValues(lhs->name, unknown), b = distinctValues(rhs->name, unknown);
            const double eq = 1 / std::max({1.0, a, b});
            return e->cmp == CmpOp::EQ ? eq : e->cmp == CmpOp::NE ? 1 - eq : 1.0 / 3;
        }
        // column OP constant, either way around
        const Expr* col = lhs->kind == ExprKind::COLUMN && !startsWith(lhs->name, "$") ? lhs
                          : rhs->kind == ExprKind::COLUMN && !startsWith(rhs->name, "$") ? rhs
                                                                                          : nullptr;
        if (!col) {
            return e->cmp == CmpOp::EQ ? 0.1 : e->cmp == CmpOp::NE ? 0.9 : 1.0 / 3;
        }
        const auto& name = resolveAlias(col->name);
        double distinct = propertyDistinct(name);
        double eq = distinct > 0 ? 1.0 / distinct : 0.1;
        // A literal the zone maps rule out, or that lies in few segments.
        const auto* other = col == lhs ? rhs : lhs;
        if (other->kind == ExprKind::LITERAL && !other->value.isNull() && other->type == col->type &&
            e->cmp == CmpOp::EQ && propertyOf(name).property) {
            eq = std::min(eq, zoneFraction(name, ZoneOp::EQ, other->value));
        }
        if (e->cmp == CmpOp::EQ) {
            return eq;
        }
        if (e->cmp == CmpOp::NE) {
            return 1 - eq;
        }
        // Ranges with known bounds go through groupSelectivity.
        std::string column;
        double lo, hi;
        ParameterEstimate::Bound bound;
        if (rangeOf(p, 0, column, lo, hi, &bound)) {
            noteParameterEstimate(resolveAlias(column), {bound});
            if (auto f = propertyFraction(resolveAlias(column), lo, hi)) {
                return *f;
            }
        }
        return 1.0 / 3;
    }
    case ExprKind::AND: return selectivity(e->children[0]) * selectivity(e->children[1]);
    case ExprKind::OR: {
        double a = selectivity(e->children[0]), b = selectivity(e->children[1]);
        return a + b - a * b;
    }
    case ExprKind::NOT: return 1 - selectivity(e->children[0]);
    case ExprKind::IS_NULL:
    case ExprKind::IS_NOT_NULL: {
        const auto* c = stripCasts(e->children[0].get());
        double f = c->kind == ExprKind::COLUMN ? nullFraction(resolveAlias(c->name)) : -1;
        if (f < 0) {
            f = 0.1;
        }
        return e->kind == ExprKind::IS_NULL ? f : 1 - f;
    }
    case ExprKind::LITERAL: {
        if (e->value.isNull() || e->type.id() != TypeID::BOOL) {
            return 0;
        }
        return e->value.get<uint8_t>() ? 1 : 0;
    }
    case ExprKind::FUNCTION: {
        if (!e->function) {
            return 0.5;
        }
        const std::string& fn = e->function->name;
        if (fn == "LIST_CONTAINS" && e->children.size() == 2) {
            // x IN [a, b, c]
            const auto* c = stripCasts(e->children[1].get());
            const auto* list = stripCasts(e->children[0].get());
            if (c->kind == ExprKind::COLUMN) {
                double distinct = propertyDistinct(resolveAlias(c->name));
                double size = list->kind == ExprKind::LITERAL && !list->value.isNull() ? static_cast<double>(list->value.children().size())
                              : list->kind == ExprKind::LIST                            ? static_cast<double>(list->children.size())
                                                                                        : 4;
                return std::min(1.0, size * (distinct > 0 ? 1 / distinct : 0.1));
            }
            return 0.5;
        }
        if (fn == "STARTS_WITH" || fn == "ENDS_WITH" || fn == "CONTAINS" || fn == "REGEXP_FULL_MATCH") {
            return 0.1;
        }
        return 0.5;
    }
    default: return 0.5;
    }
}

Sub QueryPlanner::addColumns(Sub sub, std::vector<std::pair<processor::ExprPtr, std::string>> extra) {
    std::vector<processor::ExprPtr> exprs;
    std::vector<std::string> names;
    const auto& s = sub.schema();
    for (size_t i = 0; i < s.size(); i++) {
        exprs.push_back(processor::columnRef(s.names[i], s.types[i]));
        names.push_back(s.names[i]);
    }
    for (auto& [e, n] : extra) {
        exprs.push_back(std::move(e));
        names.push_back(std::move(n));
    }
    auto rows = sub.rows;
    return make(std::make_unique<processor::Projection>(std::move(sub.op), exprs, names), rows);
}

Sub QueryPlanner::project(Sub sub, const std::vector<std::pair<ExprPtr, std::string>>& items) {
    std::vector<processor::ExprPtr> exprs;
    std::vector<std::string> names;
    for (const auto& [e, n] : items) {
        exprs.push_back(processor::physicalExpr(e, sub.schema()));
        names.push_back(n);
    }
    auto rows = sub.rows;
    return make(std::make_unique<processor::Projection>(std::move(sub.op), exprs, names), rows);
}

Sub QueryPlanner::keepColumns(Sub sub, const std::vector<std::string>& names) {
    if (names == sub.schema().names) {
        return sub;
    }
    std::vector<std::pair<ExprPtr, std::string>> items;
    for (const auto& n : names) {
        items.emplace_back(expr::column(0, sub.schema().types[sub.schema().require(n)], n), n);
    }
    return project(std::move(sub), items);
}

std::vector<std::string> QueryPlanner::carriedColumns(const Schema& s, const std::string& varId) const {
    std::vector<std::string> out;
    for (const auto& n : s.names) {
        if (startsWith(n, varId + ".") || n == varId) {
            out.push_back(n);
        }
    }
    return out;
}

std::vector<std::string> QueryPlanner::parameterColumns(const Schema& s) const {
    std::vector<std::string> out;
    if (!isBatched()) {
        return out;
    }
    for (const auto& n : s.names) {
        if (n == BATCH_COLUMN || startsWith(n, "$")) {
            out.push_back(n);
        }
    }
    return out;
}

std::vector<std::string> QueryPlanner::batchColumns(const Schema& s) const {
    auto out = parameterColumns(s);
    if (correlated_) {
        for (const auto& c : correlated_->columns) {
            if (s.contains(c) && std::find(out.begin(), out.end(), c) == out.end()) {
                out.push_back(c);
            }
        }
    }
    return out;
}

std::vector<std::string> QueryPlanner::labelNames(bool rels) const {
    std::vector<std::string> names;
    for (const auto* t : catalog().tables()) {
        if (rels != t->isRel()) {
            continue;
        }
        if (t->isNode()) {
            if (names.size() <= t->id) {
                names.resize(t->id + 1);
            }
            names[t->id] = t->name;
        } else {
            for (const auto& c : t->connections) {
                if (names.size() <= c.id) {
                    names.resize(c.id + 1);
                }
                names[c.id] = t->name;
            }
        }
    }
    return names;
}

// A STRUCT-backed value (NODE / REL) built from existing columns; NULL where idColumn is NULL.
processor::ExprPtr structValue(std::string text, LogicalType type, std::vector<std::string> fields,
    std::string idColumn) {
    return processor::functionExpr(std::move(text), type,
        [fields, idColumn](const Chunk& chunk, processor::ExecContext&) {
            std::vector<std::unique_ptr<cudf::column>> children;
            for (const auto& f : fields) {
                children.push_back(std::make_unique<cudf::column>(
                    chunk.table->view().column(processor::columnIndex(chunk, f)), gpu::stream()));
            }
            auto id = chunk.table->view().column(processor::columnIndex(chunk, idColumn));
            auto n = chunk.numRows();
            if (id.null_count() > 0) {
                auto mask = cudf::copy_bitmask(id, gpu::stream());
                return cudf::make_structs_column(n, std::move(children), id.null_count(),
                    std::move(mask), gpu::stream());
            }
            return cudf::make_structs_column(n, std::move(children), 0, rmm::device_buffer{},
                gpu::stream());
        });
}

// Columns an expression reads that are computed on demand: node / rel values, labels, rel
// endpoints, subquery results.
Sub QueryPlanner::ensureColumns(Sub sub, const std::vector<ExprPtr>& exprs) {
    std::set<std::string> missing;
    for (const auto& e : exprs) {
        if (!e) {
            continue;
        }
        for (const auto& c : columnsOf(e)) {
            if (!sub.schema().contains(c)) {
                missing.insert(c);
            }
        }
    }
    if (lazy_) {
        sub = gatherColumns(std::move(sub), missing);
    }
    for (const auto& c : missing) {
        if (sub.schema().contains(c)) {
            continue;
        }
        bool done = false;
        for (const auto& sq : query_.subqueries) {
            if (sq.column == c) {
                sub = computeSubquery(std::move(sub), sq);
                done = true;
                break;
            }
        }
        if (done) {
            continue;
        }
        if (auto it = paths_.find(c); it != paths_.end()) {
            sub = buildPath(std::move(sub), *it->second);
            continue;
        }
        auto dot = c.find('.');
        auto var = dot == std::string::npos ? c : c.substr(0, dot);
        if (auto it = nodes_.find(var); it != nodes_.end()) {
            const auto& n = *it->second;
            if (!sub.schema().contains(n.idColumn())) {
                throw InternalException("column " + c + " needs node " + n.id + ", which is not bound");
            }
            if (!sub.schema().contains(n.labelColumn())) {
                auto names = labelNames(false);
                auto idCol = n.idColumn();
                sub = addColumns(std::move(sub),
                    {{processor::functionExpr("LABEL(" + n.id + ")", TypeID::STRING,
                          [names, idCol](const Chunk& chunk, processor::ExecContext&) {
                              return processor::labelsOf(
                                  chunk.table->view().column(processor::columnIndex(chunk, idCol)), names);
                          }),
                        n.labelColumn()}});
            }
            if (c == n.id) {
                std::vector<StructField> fields;
                std::vector<std::string> cols{n.idColumn(), n.labelColumn()};
                for (const auto* p : valueProperties(n.properties, n.tables)) {
                    fields.emplace_back(p->name, p->type);
                    cols.push_back(p->column);
                }
                if (lazy_) {
                    sub = gatherColumns(std::move(sub), std::set<std::string>(cols.begin(), cols.end()));
                }
                auto type = LogicalType::node(std::move(fields));
                sub = addColumns(std::move(sub), {{structValue(n.id, type, cols, n.idColumn()), n.id}});
            }
            continue;
        }
        if (auto it = rels_.find(var); it != rels_.end() && it->second->recursive) {
            // Value of a variable-length rel: (_NODES: intermediate nodes, _RELS: rels).
            const auto& r = *it->second;
            if (c != r.id || !sub.schema().contains(r.nodesColumn())) {
                throw InternalException("column " + c + " of a variable-length relationship is not available");
            }
            auto nodeTables = recursionTables(r);
            std::vector<table_id_t> owners;
            for (auto conn : r.connections) {
                owners.push_back(catalog().findRelTableOfConnection(conn)->id);
            }
            auto nodeType = LogicalType::node(binder::recursiveNodeFields(catalog(), r));
            auto relType = LogicalType::rel(binder::recursiveRelFields(catalog(), r));
            auto nodeNames = labelNames(false), relNames = labelNames(true);
            auto nodesCol = r.nodesColumn(), relsCol = r.relsColumn();
            auto conns = r.connections;
            auto value = processor::functionExpr(r.id, LogicalType::path(nodeType, relType),
                [=](const Chunk& chunk, processor::ExecContext& ctx) {
                    std::vector<std::unique_ptr<cudf::column>> children;
                    children.push_back(processor::entityLists(*ctx.reader,
                        chunk.table->view().column(processor::columnIndex(chunk, nodesCol)), nodeTables, nodeType,
                        false, nodeNames));
                    children.push_back(processor::entityLists(*ctx.reader,
                        chunk.table->view().column(processor::columnIndex(chunk, relsCol)), conns, relType, true,
                        relNames));
                    return cudf::make_structs_column(chunk.numRows(), std::move(children), 0, rmm::device_buffer{},
                        gpu::stream());
                });
            sub = addColumns(std::move(sub), {{value, r.id}});
            continue;
        }
        if (auto it = rels_.find(var); it != rels_.end()) {
            const auto& r = *it->second;
            if (!sub.schema().contains(r.idColumn())) {
                throw InternalException("column " + c + " needs rel " + r.id + ", which is not bound");
            }
            if (!sub.schema().contains(r.labelColumn())) {
                auto names = labelNames(true);
                auto idCol = r.idColumn();
                sub = addColumns(std::move(sub),
                    {{processor::functionExpr("LABEL(" + r.id + ")", TypeID::STRING,
                          [names, idCol](const Chunk& chunk, processor::ExecContext&) {
                              return processor::labelsOf(
                                  chunk.table->view().column(processor::columnIndex(chunk, idCol)), names);
                          }),
                        r.labelColumn()}});
            }
            if (c == r.id || c == r.id + "._SRC" || c == r.id + "._DST") {
                if (!sub.schema().contains(r.id + "._SRC")) {
                    std::vector<processor::ScanColumn> cols{
                        {r.id + "._SRC", TypeID::INTERNAL_ID,
                            std::vector<property_id_t>(r.connections.size(), processor::SRC_COLUMN)},
                        {r.id + "._DST", TypeID::INTERNAL_ID,
                            std::vector<property_id_t>(r.connections.size(), processor::DST_COLUMN)}};
                    auto rows = sub.rows;
                    sub = make(std::make_unique<processor::GatherProperties>(std::move(sub.op),
                                   r.idColumn(), r.connections, cols),
                        rows);
                }
                if (c != r.id) {
                    continue;
                }
                std::vector<StructField> fields;
                std::vector<std::string> cols{r.id + "._SRC", r.id + "._DST", r.idColumn(), r.labelColumn()};
                std::vector<table_id_t> owners;
                for (auto conn : r.connections) {
                    owners.push_back(catalog().findRelTableOfConnection(conn)->id);
                }
                for (const auto* p : valueProperties(r.properties, owners)) {
                    fields.emplace_back(p->name, p->type);
                    cols.push_back(p->column);
                }
                auto type = LogicalType::rel(std::move(fields));
                if (lazy_) {
                    sub = gatherColumns(std::move(sub), std::set<std::string>(cols.begin(), cols.end()));
                }
                sub = addColumns(std::move(sub), {{structValue(r.id, type, cols, r.idColumn()), r.id}});
            }
            continue;
        }
        throw InternalException("column " + c + " is not available in " + sub.schema().toString());
    }
    return sub;
}

// PATH value of a fixed-length path: (_NODES: NODE[], _RELS: REL[]), every node / rel with the
// path's common layout (the properties of all its tables, NULL where a table lacks one). Built on
// the GPU: one struct column per variable, concatenated and gathered into row-major order, then
// cut into lists of k nodes / m rels.
Sub QueryPlanner::buildPath(Sub sub, const PathVariable& path) {
    // Node tables: the path's nodes and every table a variable-length rel can pass through (the
    // same layout as the binder's PATH type).
    auto nodeFields = binder::pathNodeFields(catalog(), path);
    auto relFields = binder::pathRelFields(catalog(), path);
    auto nodeType = LogicalType::node(nodeFields);
    auto relType = LogicalType::rel(relFields);
    // Pieces of each row's lists, in order: a single node / rel built from the row's columns, or
    // the lists of a variable-length rel.
    struct Piece {
        bool list = false;              // a variable-length rel's list column
        std::string listColumn;         // list: the INTERNAL_ID lists
        std::vector<table_id_t> tables; // list: tables of the ids
        std::optional<std::vector<std::string>> only; // list: recursive projection (CY-08)
        std::vector<std::string> fixed; // single: _ID, _LABEL (rels: _SRC, _DST, _ID, _LABEL)
        std::vector<std::optional<std::string>> fields;
        std::string id;
        // The node at the far end of a variable-length rel that can have length 0: when that rel's
        // list is empty the two ends are one node, listed once.
        std::string dropIfEmpty;
    };
    std::vector<ExprPtr> needed;
    auto single = [&](const std::vector<StructField>& fields, const std::vector<PropertyColumn>& props,
                      std::vector<std::string> fixed, const std::string& id) {
        Piece piece;
        piece.fixed = std::move(fixed);
        piece.id = id;
        for (const auto& f : fields) {
            std::optional<std::string> col;
            for (const auto& p : props) {
                if (catalog::Catalog::namesEqual(p.name, f.name)) {
                    col = p.column;
                }
            }
            piece.fields.push_back(col);
        }
        for (const auto& c : piece.fixed) {
            needed.push_back(expr::column(0, TypeID::ANY, c));
        }
        return piece;
    };
    std::vector<Piece> nodePieces, relPieces;
    for (size_t i = 0; i < path.nodes.size(); i++) {
        const auto& n = path.nodes[i];
        if (i > 0 && path.rels[i - 1]->recursive) {
            const auto& r = *path.rels[i - 1];
            Piece mid;
            mid.list = true;
            mid.listColumn = r.nodesColumn();
            mid.tables = recursionTables(r);
            mid.only = r.recursive->nodeProjection;
            nodePieces.push_back(std::move(mid));
        }
        nodePieces.push_back(single(nodeFields, n->properties, {n->idColumn(), n->labelColumn()}, n->idColumn()));
        if (i > 0 && path.rels[i - 1]->recursive && path.rels[i - 1]->recursive->lower == 0) {
            nodePieces.back().dropIfEmpty = path.rels[i - 1]->relsColumn();
        }
    }
    for (const auto& r : path.rels) {
        if (r->recursive) {
            Piece p;
            p.list = true;
            p.listColumn = r->relsColumn();
            p.tables = r->connections;
            p.only = r->recursive->relProjection;
            relPieces.push_back(std::move(p));
        } else {
            relPieces.push_back(single(relFields, r->properties,
                {r->id + "._SRC", r->id + "._DST", r->idColumn(), r->labelColumn()}, r->idColumn()));
        }
    }
    sub = ensureColumns(std::move(sub), needed);
    auto nodeNames = labelNames(false), relNames = labelNames(true);
    auto build = [](const Chunk& chunk, processor::ExecContext& ctx, const std::vector<Piece>& pieces,
                     const LogicalType& type, bool rel, const std::vector<std::string>& labels)
        -> std::unique_ptr<cudf::column> {
        const auto n = chunk.numRows();
        auto fieldTypes = type.fields();
        std::vector<std::unique_ptr<cudf::column>> lists;
        for (const auto& p : pieces) {
            if (p.list) {
                lists.push_back(processor::entityLists(*ctx.reader,
                    chunk.table->view().column(processor::columnIndex(chunk, p.listColumn)), p.tables, type, rel,
                    labels, p.only ? &*p.only : nullptr));
                continue;
            }
            std::vector<std::unique_ptr<cudf::column>> children;
            size_t f = 0;
            for (const auto& c : p.fixed) {
                children.push_back(std::make_unique<cudf::column>(
                    chunk.table->view().column(processor::columnIndex(chunk, c)), gpu::stream()));
                f++;
            }
            for (size_t i = 0; i < p.fields.size(); i++, f++) {
                children.push_back(p.fields[i]
                                       ? std::make_unique<cudf::column>(
                                             chunk.table->view().column(processor::columnIndex(chunk, *p.fields[i])),
                                             gpu::stream())
                                       : processor::constantColumn(Value::null(*fieldTypes[f].type), n));
            }
            auto id = chunk.table->view().column(processor::columnIndex(chunk, p.id));
            auto mask = id.null_count() > 0 ? cudf::copy_bitmask(id, gpu::stream()) : rmm::device_buffer{};
            auto s = cudf::make_structs_column(n, std::move(children), id.null_count(), std::move(mask), gpu::stream());
            // A one-element list per row.
            cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream()), one(1, true, gpu::stream());
            auto offsets = cudf::sequence(n + 1, zero, one, gpu::stream());
            lists.push_back(cudf::make_lists_column(n, std::move(offsets), std::move(s), 0, rmm::device_buffer{}));
            if (!p.dropIfEmpty.empty()) {
                auto sizes = cudf::lists::count_elements(cudf::lists_column_view(
                    chunk.table->view().column(processor::columnIndex(chunk, p.dropIfEmpty))), gpu::stream());
                cudf::numeric_scalar<int32_t> none(0, true, gpu::stream());
                auto nonEmpty = cudf::binary_operation(sizes->view(), none, cudf::binary_operator::NOT_EQUAL,
                    cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
                auto noOffsets = cudf::make_column_from_scalar(zero, n + 1, gpu::stream());
                auto empty = cudf::make_lists_column(n, std::move(noOffsets), processor::makeEmptyColumn(type), 0,
                    rmm::device_buffer{});
                lists.back() = cudf::copy_if_else(lists.back()->view(), empty->view(), nonEmpty->view(), gpu::stream());
            }
        }
        if (lists.empty()) {
            cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
            auto offsets = cudf::make_column_from_scalar(zero, n + 1, gpu::stream());
            return cudf::make_lists_column(n, std::move(offsets), processor::makeEmptyColumn(type), 0,
                rmm::device_buffer{});
        }
        if (lists.size() == 1) {
            return std::move(lists[0]);
        }
        std::vector<cudf::column_view> views;
        for (auto& l : lists) {
            views.push_back(l->view());
        }
        return cudf::lists::concatenate_rows(cudf::table_view(views),
            cudf::lists::concatenate_null_policy::IGNORE, gpu::stream());
    };
    // Columns that are NULL when OPTIONAL MATCH found nothing: the path is then NULL.
    std::vector<std::string> required;
    for (const auto* pieces : {&nodePieces, &relPieces}) {
        for (const auto& p : *pieces) {
            required.push_back(p.list ? p.listColumn : p.id);
        }
    }
    auto value = processor::functionExpr(path.name.empty() ? path.id : path.name,
        LogicalType::path(nodeType, relType),
        [build, nodePieces, relPieces, nodeType, relType, nodeNames, relNames, required](const Chunk& chunk,
            processor::ExecContext& ctx) {
            std::vector<std::unique_ptr<cudf::column>> children;
            children.push_back(build(chunk, ctx, nodePieces, nodeType, false, nodeNames));
            children.push_back(build(chunk, ctx, relPieces, relType, true, relNames));
            std::vector<cudf::column_view> views;
            for (const auto& c : required) {
                views.push_back(chunk.table->view().column(processor::columnIndex(chunk, c)));
            }
            auto [mask, nulls] = cudf::bitmask_and(cudf::table_view(views), gpu::stream());
            return cudf::make_structs_column(chunk.numRows(), std::move(children), nulls,
                nulls > 0 ? std::move(mask) : rmm::device_buffer{}, gpu::stream());
        });
    return addColumns(std::move(sub), {{value, path.id}});
}

int64_t QueryPlanner::countValue(const ExprPtr& e, const char* what) const {
    if (!e) {
        return -1;
    }
    Value v;
    const Expr* x = e.get();
    while (x->kind == ExprKind::CAST) {
        x = x->children[0].get();
    }
    if (x->kind == ExprKind::LITERAL) {
        v = x->value;
    } else if (x->kind == ExprKind::PARAMETER) {
        if (isBatched()) {
            return -2; // per parameter set: read from the parameter's column (boundColumn)
        }
        if (!options_.parameters || !options_.parameters->count(x->name)) {
            throw BinderException("Parameter " + x->name + " not found.");
        }
        // KERN-O4: for estimates and plan shape only; every caller hands the parameter's name to the
        // operator (countParameter), which reads the value when it opens.
        v = options_.parameters->at(x->name);
    } else {
        throw BinderException(std::string("The number of rows to ") + what +
                              " must be a constant or a parameter.");
    }
    return processor::rowCountValue(v, what);
}

std::string QueryPlanner::countParameter(const ExprPtr& e) const {
    if (!e || isBatched()) {
        return {};
    }
    const Expr* x = e.get();
    while (x->kind == ExprKind::CAST) {
        x = x->children[0].get();
    }
    return x->kind == ExprKind::PARAMETER ? x->name : std::string();
}

// ---- MATCH ----------------------------------------------------------------------------------

double QueryPlanner::nodeRows(const NodeVariable& node) const {
    double rows = 0;
    for (auto t : node.tables) {
        rows += static_cast<double>(reader().numRows(t));
    }
    return rows;
}

Sub QueryPlanner::withNodeExtras(Sub sub, const NodeVariable& node) {
    // Properties the query reads that are not there yet (after an extend: all of them).
    std::vector<processor::ScanColumn> cols;
    for (const auto& p : node.properties) {
        if (!sub.schema().contains(p.column)) {
            cols.push_back({p.column, p.type, p.perTable});
        }
    }
    if (!cols.empty()) {
        auto rows = sub.rows;
        sub = make(std::make_unique<processor::GatherProperties>(std::move(sub.op), node.idColumn(),
                       node.tables, cols),
            rows);
    }
    return sub;
}

// storage hook (GM-05): conjuncts `n.p <op> literal` / `n.p IS [NOT] NULL` on the scanned
// variable become zone-map filters of the scan; the Filter above still checks every row.
static size_t perTableCount(const NodeVariable& n) {
    return n.tables.size();
}
static size_t perTableCount(const RelVariable& r) {
    return r.connections.size();
}

template<typename Var>
static bool zoneFilterOf(const Var& var, const ExprPtr& p, processor::ZoneFilter& out, const Schema* parameters);

// tstorage hook (TK-02, TK-04): conjuncts nested in an AND, and ORs whose arms are all filters.
// `parameters`: the batch's parameter schema (KERN-O7: `column op $k` filters), or null.
template<typename Var>
static void collectZoneFilters(const Var& var, const ExprPtr& p, std::vector<processor::ZoneFilter>& result,
    const Schema* parameters) {
    if (p->kind == ExprKind::AND) {
        collectZoneFilters(var, p->children[0], result, parameters);
        collectZoneFilters(var, p->children[1], result, parameters);
        return;
    }
    processor::ZoneFilter f;
    if (zoneFilterOf(var, p, f, parameters)) {
        result.push_back(std::move(f));
    }
}

// KERN-O7: types whose parameter values order like the stored zone-map bounds (no NaN, no collation).
static bool zoneParameterType(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::INT8: case TypeID::INT16: case TypeID::INT32: case TypeID::INT64:
    case TypeID::UINT8: case TypeID::UINT16: case TypeID::UINT32: case TypeID::UINT64:
    case TypeID::DATE: case TypeID::TIMESTAMP: case TypeID::TIMESTAMP_SEC: case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS: case TypeID::STRING: return true;
    default: return false;
    }
}

template<typename Var>
static bool zoneFilterOf(const Var& var, const ExprPtr& p, processor::ZoneFilter& out, const Schema* parameters) {
    using ZoneOp = processor::GraphReader::ZoneOp;
    if (p->kind == ExprKind::OR) {
        processor::ZoneFilter a, b;
        if (!zoneFilterOf(var, p->children[0], a, parameters) || !zoneFilterOf(var, p->children[1], b, parameters)) {
            return false;
        }
        out.anyOf = {std::move(a), std::move(b)};
        return true;
    }
    if (p->kind == ExprKind::IS_NULL || p->kind == ExprKind::IS_NOT_NULL) {
        const auto& c = p->children[0];
        if (c->kind != ExprKind::COLUMN) {
            return false;
        }
        if (const auto* prop = var.findProperty(c->name); prop && !prop->mixedTypes) {
            out.perTable = prop->perTable;
            out.op = p->kind == ExprKind::IS_NULL ? ZoneOp::IS_NULL : ZoneOp::IS_NOT_NULL;
            return true;
        }
        return false;
    }
    if (p->kind != ExprKind::COMPARISON) {
        return false;
    }
    for (int side = 0; side < 2; side++) {
        const auto& c = p->children[side];
        if (c->kind != ExprKind::COLUMN) {
            continue;
        }
        auto v = foldConstants(p->children[1 - side]); // TIMESTAMP('...') and the like
        if (parameters && v->kind == ExprKind::COLUMN && v->type == c->type && zoneParameterType(c->type) &&
            p->cmp != CmpOp::NE) {
            // KERN-O7: `column op $k` of a batch: decided per execution from the parameter table's values.
            const auto index = parameters->indexOf(v->name);
            const auto* prop = var.findProperty(c->name);
            if (index > 0 && prop && !prop->mixedTypes) {
                static constexpr ZoneOp same[] = {ZoneOp::EQ, ZoneOp::NE, ZoneOp::LT, ZoneOp::LE, ZoneOp::GT, ZoneOp::GE};
                static constexpr ZoneOp flipped[] = {ZoneOp::EQ, ZoneOp::NE, ZoneOp::GT, ZoneOp::GE, ZoneOp::LT, ZoneOp::LE};
                out.perTable = prop->perTable;
                out.op = side == 0 ? same[static_cast<int>(p->cmp)] : flipped[static_cast<int>(p->cmp)];
                out.parameterColumn = index;
                out.parameterType = v->type;
                return true;
            }
        }
        if (v->kind == ExprKind::PARAMETER && v->type == c->type && zoneParameterType(c->type) && p->cmp != CmpOp::NE) {
            // KERN-O9: `column op $k` of a single run: decided per execution from ExecContext::parameters.
            const auto* prop = var.findProperty(c->name);
            if (prop && !prop->mixedTypes) {
                static constexpr ZoneOp same[] = {ZoneOp::EQ, ZoneOp::NE, ZoneOp::LT, ZoneOp::LE, ZoneOp::GT, ZoneOp::GE};
                static constexpr ZoneOp flipped[] = {ZoneOp::EQ, ZoneOp::NE, ZoneOp::GT, ZoneOp::GE, ZoneOp::LT, ZoneOp::LE};
                out.perTable = prop->perTable;
                out.op = side == 0 ? same[static_cast<int>(p->cmp)] : flipped[static_cast<int>(p->cmp)];
                out.parameterName = v->name;
                out.parameterType = v->type;
                return true;
            }
        }
        if (v->kind != ExprKind::LITERAL || v->value.isNull() || v->type != c->type) {
            continue;
        }
        const auto* prop = var.findProperty(c->name);
        if (prop && prop->mixedTypes) {
            continue; // the value's type is not the type stored in every table
        }
        std::vector<property_id_t> idColumn;
        if (!prop && c->name == var.idColumn()) {
            // tstorage hook (TC-02): new events are a range of rel ids.
            idColumn.assign(perTableCount(var), processor::ID_COLUMN);
        } else if (!prop) {
            continue;
        }
        // `literal op column` is `column op' literal`.
        static constexpr ZoneOp same[] = {ZoneOp::EQ, ZoneOp::NE, ZoneOp::LT, ZoneOp::LE,
            ZoneOp::GT, ZoneOp::GE};
        static constexpr ZoneOp flipped[] = {ZoneOp::EQ, ZoneOp::NE, ZoneOp::GT, ZoneOp::GE,
            ZoneOp::LT, ZoneOp::LE};
        auto op = static_cast<int>(p->cmp);
        out.perTable = prop ? prop->perTable : idColumn;
        out.op = side == 0 ? same[op] : flipped[op];
        out.value = v->value;
        return true;
    }
    return false;
}

template<typename Var>
static std::vector<processor::ZoneFilter> zoneFilters(const Var& var, const std::vector<ExprPtr>* predicates,
    const Schema* parameters = nullptr) {
    std::vector<processor::ZoneFilter> result;
    if (predicates) {
        for (const auto& p : *predicates) {
            collectZoneFilters(var, p, result, parameters);
        }
    }
    return result;
}

// tstorage hook (TK-02): segments of one table a list of zone filters admits.
// KERN-O9: a filter on a single run's parameter uses the planning execution's value (`values`): an estimate
// only, the scan chooses its segments again from each execution's value.
static std::vector<uint32_t> segmentsAdmitted(const processor::GraphReader& reader, table_id_t table,
    size_t index, const std::vector<processor::ZoneFilter>& filters, const std::unordered_map<std::string, Value>* values) {
    std::vector<uint32_t> all;
    for (uint32_t s = 0; s < reader.numSegments(table); s++) {
        all.push_back(s);
    }
    std::function<std::vector<uint32_t>(const processor::ZoneFilter&)> admitted =
        [&](const processor::ZoneFilter& f) -> std::vector<uint32_t> {
        if (!f.anyOf.empty()) {
            std::set<uint32_t> merged;
            for (const auto& a : f.anyOf) {
                auto ok = admitted(a);
                merged.insert(ok.begin(), ok.end());
            }
            return std::vector<uint32_t>(merged.begin(), merged.end());
        }
        auto p = f.perTable[index];
        if (p == catalog::INVALID_PROPERTY_ID || f.parameterColumn >= 0) {
            return all;
        }
        if (!f.parameterName.empty()) {
            if (!values) {
                return all;
            }
            auto it = values->find(f.parameterName);
            if (it == values->end() || it->second.isNull() || !(it->second.type() == f.parameterType)) {
                return all;
            }
            return reader.segmentsMatching(table, p, f.op, it->second);
        }
        return reader.segmentsMatching(table, p, f.op, f.value);
    };
    auto result = all;
    for (const auto& f : filters) {
        auto ok = admitted(f);
        std::vector<uint32_t> both;
        std::set_intersection(result.begin(), result.end(), ok.begin(), ok.end(), std::back_inserter(both));
        result = std::move(both);
    }
    return result;
}

// tstorage hook (TK-07): rels with `vf <= t AND (vt IS NULL OR t < vt)` on their own valid-time columns
// and a constant t, as AT VALID TIME writes it: Extend can read their snapshot CSR.
void QueryPlanner::noteRelSnapshots(const BoundMatch& match, const std::vector<ExprPtr>& pending) {
    for (const auto& rel : match.graph.rels) {
        if (rel->recursive || rel->connections.empty()) {
            continue;
        }
        const auto& t = catalog().findRelTableOfConnection(rel->connections[0])->temporal;
        if (!t.hasValidTime()) {
            continue;
        }
        const auto* owner = catalog().findRelTableOfConnection(rel->connections[0]);
        const auto* from = rel->findProperty(rel->id + "." + owner->findProperty(t.validFrom)->name);
        const auto* to = rel->findProperty(rel->id + "." + owner->findProperty(t.validTo)->name);
        if (!from || !to) {
            continue;
        }
        // One AND, or the two conjuncts the temporal binder writes (temporal hook).
        std::vector<ExprPtr> conjuncts;
        for (const auto& p : pending) {
            if (p->kind == ExprKind::AND) {
                conjuncts.push_back(p->children[0]);
                conjuncts.push_back(p->children[1]);
            } else {
                conjuncts.push_back(p);
            }
        }
        ExprPtr start, end;
        for (const auto& c : conjuncts) {
            if (c->kind == ExprKind::COMPARISON && c->cmp == CmpOp::LE && c->children[0]->kind == ExprKind::COLUMN &&
                c->children[0]->name == from->column) {
                start = c->children[1];
            } else if (c->kind == ExprKind::OR && c->children[0]->kind == ExprKind::IS_NULL &&
                       c->children[0]->children[0]->kind == ExprKind::COLUMN && c->children[0]->children[0]->name == to->column &&
                       c->children[1]->kind == ExprKind::COMPARISON && c->children[1]->children[1]->kind == ExprKind::COLUMN &&
                       c->children[1]->children[1]->name == to->column) {
                end = c->children[1]->children[0];
            }
        }
        if (start && end && start->toString() == end->toString()) {
            auto value = foldConstants(start);
            if (value->kind == ExprKind::LITERAL && !value->value.isNull()) {
                relSnapshots_[rel.get()] = value->value;
            }
        }
    }
}

// tstorage hook (TK-02): a rel of a table with a time column whose conjuncts rule out whole segments
// is scanned instead of extended: only the segments of that time range reach the GPU, where the
// topology would need every segment's end points. Both end nodes must still be unbound; they come
// out of _SRC and _DST.
// The same when the pattern is one rel, nothing is read of its end nodes, and the topology is too large for its share of the
// device (EE-30): every rel is wanted anyway, and the scan reads their properties in order, where going through a
// topology in host memory reads them scattered, over every segment for each piece.
bool QueryPlanner::scanTemporalRel(const BoundMatch& match, std::vector<ExprPtr>& pending,
    std::vector<const RelVariable*>& rels, std::vector<Component>& comps) {
    if (!options_.zoneMaps || !comps.empty()) {
        return false;
    }
    for (size_t i = 0; i < rels.size(); i++) {
        const auto& rel = *rels[i];
        if (rel.recursive || rel.direction == Direction::BOTH || rel.left == rel.right) {
            continue;
        }
        const auto& src = rel.direction == Direction::FORWARD ? *rel.left : *rel.right;
        const auto& dst = rel.direction == Direction::FORWARD ? *rel.right : *rel.left;
        auto filters = zoneFilters(rel, &pending);
        auto in = [](const std::vector<table_id_t>& v, table_id_t t) {
            return std::find(v.begin(), v.end(), t) != v.end();
        };
        bool wholeTable = false;
        if (filters.empty()) {
            if (rels.size() != 1 || !src.properties.empty() || !dst.properties.empty() || isBatched()) {
                continue;
            }
            uint64_t edges = 0;
            for (auto id : rel.connections) {
                const auto* conn = catalog().findRelTableOfConnection(id)->findConnection(id);
                if (in(src.tables, conn->src) && in(dst.tables, conn->dst)) {
                    edges += reader().numRows(id);
                }
            }
            wholeTable = edges > 0 && 4 * sizeof(int64_t) * edges > gpu::memoryLimit() / 4 * 3;
            if (!wholeTable) {
                continue;
            }
        }
        // The FROM-TO pairs between the end nodes' tables, with what is scanned of each.
        std::vector<table_id_t> tables;
        std::vector<size_t> positions;
        uint64_t total = 0, admitted = 0;
        for (size_t c = 0; c < rel.connections.size(); c++) {
            auto id = rel.connections[c];
            const auto* owner = catalog().findRelTableOfConnection(id);
            const auto* conn = owner->findConnection(id);
            if (!wholeTable && !owner->temporal.hasEventTime() && !owner->temporal.hasValidTime()) {
                total = 0;
                break;
            }
            if (!in(src.tables, conn->src) || !in(dst.tables, conn->dst)) {
                continue;
            }
            tables.push_back(id);
            positions.push_back(c);
            total += reader().numSegments(id);
            admitted += segmentsAdmitted(reader(), id, c, filters, isBatched() ? nullptr : options_.parameters).size();
        }
        // New events of a stream (an id range) are seeds even when no segment can be skipped.
        bool idRange = std::any_of(filters.begin(), filters.end(), [](const processor::ZoneFilter& f) {
            return f.anyOf.empty() && !f.perTable.empty() && f.perTable[0] == processor::ID_COLUMN;
        });
        if (total == 0 || (admitted >= total && !idRange && !wholeTable)) {
            continue;
        }
        auto pick = [&](const std::vector<property_id_t>& perTable) {
            std::vector<property_id_t> out;
            for (auto c : positions) {
                out.push_back(perTable[c]);
            }
            return out;
        };
        for (auto& f : filters) {
            std::function<void(processor::ZoneFilter&)> slice = [&](processor::ZoneFilter& z) {
                if (!z.anyOf.empty()) {
                    for (auto& a : z.anyOf) {
                        slice(a);
                    }
                } else {
                    z.perTable = pick(z.perTable);
                }
            };
            slice(f);
        }
        std::vector<processor::ScanColumn> cols;
        cols.push_back({src.idColumn(), LogicalType(TypeID::INTERNAL_ID),
            std::vector<property_id_t>(tables.size(), processor::SRC_COLUMN)});
        cols.push_back({dst.idColumn(), LogicalType(TypeID::INTERNAL_ID),
            std::vector<property_id_t>(tables.size(), processor::DST_COLUMN)});
        for (const auto& p : rel.properties) {
            cols.push_back({p.column, p.type, pick(p.perTable)});
        }
        double rows = 0;
        for (auto t : tables) {
            rows += static_cast<double>(reader().numRows(t));
        }
        rows *= static_cast<double>(admitted) / static_cast<double>(total);
        auto sub = make(std::make_unique<processor::ScanTable>(tables, rel.idColumn(), cols, rel.id + ":rels",
                            std::move(filters)),
            rows);
        // temporal hook (TE-01): the same kernel for the rel's scan.
        auto properties = rel.properties;
        for (auto& p : properties) {
            p.perTable = pick(p.perTable);
        }
        if (auto fused = fuseTemporalScan(*sub.op, properties, tables, pending, catalog(), options_.reader); !fused.empty()) {
            sub.rows *= groupSelectivity(fused);
            sub.op->setEstimatedRows(sub.rows);
        }
        sub = withNodeExtras(std::move(sub), *rel.left);
        sub = withNodeExtras(std::move(sub), *rel.right);
        Component comp{std::move(sub), {}};
        comp.nodes.insert(rel.left.get());
        comp.nodes.insert(rel.right.get());
        comp.sub = applyPredicates(std::move(comp.sub), pending, false);
        comps.push_back(std::move(comp));
        rels.erase(rels.begin() + static_cast<long>(i));
        (void)match;
        return true;
    }
    return false;
}

Sub QueryPlanner::scanNode(const NodeVariable& node, std::vector<ExprPtr>* predicates,
    const std::set<std::string>* columns) {
    std::vector<processor::ScanColumn> cols;
    for (const auto& p : node.properties) {
        if (!columns || columns->count(p.column)) {
            cols.push_back({p.column, p.type, p.perTable});
        }
    }
    std::string label;
    for (auto t : node.tables) {
        label += (label.empty() ? "" : "|") + catalog().getTable(t).name;
    }
    if (auto looked = indexScan(node, predicates, cols, label)) { // IX-10
        return std::move(*looked);
    }
    auto cold = coldBytes(node.tables, cols, nodeRows(node), true);
    auto scan = make(std::make_unique<processor::ScanTable>(node.tables, node.idColumn(), cols,
                         node.id + ":" + label,
                         options_.zoneMaps ? zoneFilters(node, predicates, isBatched() ? &options_.parameterSchema : nullptr)
                                           : std::vector<processor::ZoneFilter>{}),
        nodeRows(node));
    plannedTransfer(*scan.op, cold);
    return scan;
}

bool QueryPlanner::constantKey(const Expr& e) const {
    switch (e.kind) {
    case ExprKind::LITERAL: return true;
    case ExprKind::PARAMETER: return !isBatched(); // in a batch parameters are columns of the parameter table
    case ExprKind::CAST:
    case ExprKind::FUNCTION:
        if (e.kind == ExprKind::FUNCTION && (!e.function || (e.function->flags & FN_VOLATILE))) {
            return false;
        }
        for (const auto& c : e.children) {
            if (!c || !constantKey(*c)) {
                return false;
            }
        }
        return true;
    default: return false;
    }
}

std::optional<QueryPlanner::IndexChoice> QueryPlanner::chooseIndex(const catalog::TableEntry& table,
    const std::vector<PropertyColumn>& properties, size_t position, const std::vector<ExprPtr>& predicates,
    const std::function<bool(const Expr&)>* keyOk) const {
    // Tables with time clauses: their scans test visibility and time in their own kernel (TE-01).
    if (!options_.optimize || !options_.reader || table.temporal.isTemporal() || predicates.empty()) {
        return std::nullopt;
    }
    std::vector<std::vector<property_id_t>> keys;
    for (const auto* ix : catalog().sortedIndexes(table.id)) {
        keys.push_back(ix->properties);
    }
    for (const auto* c : catalog().constraints(table.id)) {
        if (c->kind == catalog::ConstraintKind::UNIQUE) {
            keys.push_back(c->properties);
        }
    }
    if (keys.empty()) {
        return std::nullopt;
    }
    struct Term {
        CmpOp op;
        ExprPtr key;
        ExprPtr conjunct;
    };
    std::map<property_id_t, std::vector<Term>> terms;
    std::vector<ExprPtr> conjuncts;
    std::function<void(const ExprPtr&)> flatten = [&](const ExprPtr& p) {
        if (p->kind == ExprKind::AND) {
            flatten(p->children[0]);
            flatten(p->children[1]);
        } else {
            conjuncts.push_back(p);
        }
    };
    for (const auto& p : predicates) {
        flatten(p);
    }
    static constexpr CmpOp flipped[] = {CmpOp::EQ, CmpOp::NE, CmpOp::GT, CmpOp::GE, CmpOp::LT, CmpOp::LE};
    for (const auto& c : conjuncts) {
        if (c->kind != ExprKind::COMPARISON || c->cmp == CmpOp::NE) {
            continue;
        }
        for (int side = 0; side < 2; side++) {
            const auto& col = c->children[side];
            const auto& key = c->children[1 - side];
            if (col->kind != ExprKind::COLUMN || key->type != col->type || !(keyOk ? (*keyOk)(*key) : constantKey(*key))) {
                continue;
            }
            const PropertyColumn* prop = nullptr;
            for (const auto& pc : properties) {
                if (pc.column == col->name) {
                    prop = &pc;
                }
            }
            if (!prop || prop->mixedTypes || position >= prop->perTable.size() ||
                prop->perTable[position] == catalog::INVALID_PROPERTY_ID) {
                continue;
            }
            terms[prop->perTable[position]].push_back(
                {side == 0 ? c->cmp : flipped[static_cast<int>(c->cmp)], key, c});
            break;
        }
    }
    std::optional<IndexChoice> best;
    int bestScore = 0;
    for (const auto& key : keys) {
        IndexChoice choice;
        choice.columns = key;
        bool ok = true;
        bool range = false;
        for (size_t i = 0; i < key.size() && ok; i++) {
            auto it = terms.find(key[i]);
            const Term* eq = nullptr;
            const Term *lo = nullptr, *hi = nullptr;
            if (it != terms.end()) {
                for (const auto& t : it->second) {
                    if (t.op == CmpOp::EQ && !eq) {
                        eq = &t;
                    } else if ((t.op == CmpOp::GT || t.op == CmpOp::GE) && !lo) {
                        lo = &t;
                    } else if ((t.op == CmpOp::LT || t.op == CmpOp::LE) && !hi) {
                        hi = &t;
                    }
                }
            }
            if (eq) {
                choice.equal.push_back(eq->key);
                choice.used.push_back(eq->conjunct);
            } else if (i + 1 == key.size() && (lo || hi)) {
                range = true;
                if (lo) {
                    choice.lower = std::make_pair(lo->key, lo->op == CmpOp::GE);
                    choice.used.push_back(lo->conjunct);
                }
                if (hi) {
                    choice.upper = std::make_pair(hi->key, hi->op == CmpOp::LE);
                    choice.used.push_back(hi->conjunct);
                }
            } else {
                ok = false;
            }
        }
        const int score = ok ? static_cast<int>(2 * key.size()) - (range ? 1 : 0) : 0;
        if (score > bestScore) {
            bestScore = score;
            best = std::move(choice);
        }
    }
    // A range that keeps many rows reads better as a scan, which zone maps prune.
    if (best && (best->lower || best->upper) && groupSelectivity(best->used) > 0.1) {
        return std::nullopt;
    }
    return best;
}

void QueryPlanner::dropAnswered(const catalog::TableEntry& table, const IndexChoice& choice,
    std::vector<ExprPtr>& pending) const {
    for (auto c : choice.columns) {
        const auto& type = table.findProperty(c)->type;
        if (type.id() == TypeID::FLOAT || type.id() == TypeID::DOUBLE) {
            return;
        }
    }
    for (const auto& used : choice.used) {
        auto it = std::find(pending.begin(), pending.end(), used);
        if (it != pending.end()) {
            pending.erase(it);
        }
    }
}

std::optional<Sub> QueryPlanner::indexScan(const NodeVariable& node, std::vector<ExprPtr>* predicates,
    const std::vector<processor::ScanColumn>& cols, const std::string& label) {
    if (!predicates || node.tables.size() != 1) {
        return std::nullopt;
    }
    auto choice = chooseIndex(catalog().getTable(node.tables[0]), node.properties, 0, *predicates);
    if (!choice) {
        return std::nullopt;
    }
    auto source = make(std::make_unique<processor::SingleRowSource>(), 1);
    const auto schema = source.schema();
    std::vector<processor::ExprPtr> equal;
    for (const auto& e : choice->equal) {
        equal.push_back(processor::physicalExpr(e, schema));
    }
    auto bound = [&](const std::optional<std::pair<ExprPtr, bool>>& b) -> std::optional<processor::IndexLookup::Bound> {
        if (!b) {
            return std::nullopt;
        }
        return processor::IndexLookup::Bound{processor::physicalExpr(b->first, schema), b->second};
    };
    const double rows = std::max(1.0, nodeRows(node) * groupSelectivity(choice->used));
    auto sub = make(std::make_unique<processor::IndexLookup>(std::move(source.op), node.tables, choice->columns,
                        std::move(equal), bound(choice->lower), bound(choice->upper), node.idColumn(),
                        node.id + ":" + label),
        rows);
    sub = keepColumns(std::move(sub), {node.idColumn()});
    if (!cols.empty()) {
        sub = make(std::make_unique<processor::GatherProperties>(std::move(sub.op), node.idColumn(), node.tables, cols), rows);
    }
    dropAnswered(catalog().getTable(node.tables[0]), *choice, *predicates);
    return sub;
}

bool QueryPlanner::scanRelByIndex(std::vector<ExprPtr>& pending, std::vector<const RelVariable*>& rels,
    std::vector<Component>& comps) {
    if (!comps.empty() || !options_.optimize || !options_.reader) {
        return false;
    }
    auto in = [](const std::vector<table_id_t>& v, table_id_t t) { return std::find(v.begin(), v.end(), t) != v.end(); };
    for (size_t i = 0; i < rels.size(); i++) {
        const auto& rel = *rels[i];
        if (rel.recursive || rel.direction == Direction::BOTH || rel.left == rel.right || rel.connections.empty()) {
            continue;
        }
        // An end node found by its primary key is the better start.
        if (hasConstantKey(*rel.left, pending) || hasConstantKey(*rel.right, pending)) {
            continue;
        }
        const auto* owner = catalog().findRelTableOfConnection(rel.connections[0]);
        const auto& src = rel.direction == Direction::FORWARD ? *rel.left : *rel.right;
        const auto& dst = rel.direction == Direction::FORWARD ? *rel.right : *rel.left;
        std::vector<table_id_t> tables;
        std::vector<size_t> positions;
        bool oneTable = true;
        for (size_t c = 0; c < rel.connections.size(); c++) {
            auto id = rel.connections[c];
            if (catalog().findRelTableOfConnection(id) != owner) {
                oneTable = false;
                break;
            }
            const auto* conn = owner->findConnection(id);
            if (in(src.tables, conn->src) && in(dst.tables, conn->dst)) {
                tables.push_back(id);
                positions.push_back(c);
            }
        }
        if (!oneTable || tables.empty()) {
            continue;
        }
        auto choice = chooseIndex(*owner, rel.properties, positions[0], pending);
        if (!choice) {
            continue;
        }
        auto source = make(std::make_unique<processor::SingleRowSource>(), 1);
        const auto schema = source.schema();
        std::vector<processor::ExprPtr> equal;
        for (const auto& e : choice->equal) {
            equal.push_back(processor::physicalExpr(e, schema));
        }
        auto bound = [&](const std::optional<std::pair<ExprPtr, bool>>& b) -> std::optional<processor::IndexLookup::Bound> {
            if (!b) {
                return std::nullopt;
            }
            return processor::IndexLookup::Bound{processor::physicalExpr(b->first, schema), b->second};
        };
        double edges = 0;
        for (auto t : tables) {
            edges += static_cast<double>(reader().numRows(t));
        }
        const double rows = std::max(1.0, edges * groupSelectivity(choice->used));
        auto sub = make(std::make_unique<processor::IndexLookup>(std::move(source.op), tables, choice->columns,
                            std::move(equal), bound(choice->lower), bound(choice->upper), rel.idColumn(),
                            rel.id + ":" + owner->name),
            rows);
        sub = keepColumns(std::move(sub), {rel.idColumn()});
        auto pick = [&](const std::vector<property_id_t>& perTable) {
            std::vector<property_id_t> out;
            for (auto c : positions) {
                out.push_back(perTable[c]);
            }
            return out;
        };
        std::vector<processor::ScanColumn> cols;
        cols.push_back({src.idColumn(), LogicalType(TypeID::INTERNAL_ID),
            std::vector<property_id_t>(tables.size(), processor::SRC_COLUMN)});
        cols.push_back({dst.idColumn(), LogicalType(TypeID::INTERNAL_ID),
            std::vector<property_id_t>(tables.size(), processor::DST_COLUMN)});
        for (const auto& p : rel.properties) {
            cols.push_back({p.column, p.type, pick(p.perTable)});
        }
        sub = make(std::make_unique<processor::GatherProperties>(std::move(sub.op), rel.idColumn(), tables, cols), rows);
        sub = withNodeExtras(std::move(sub), *rel.left);
        sub = withNodeExtras(std::move(sub), *rel.right);
        dropAnswered(*owner, *choice, pending);
        Component comp{std::move(sub), {}};
        comp.nodes.insert(rel.left.get());
        comp.nodes.insert(rel.right.get());
        comp.sub = applyPredicates(std::move(comp.sub), pending, false);
        comps.push_back(std::move(comp));
        rels.erase(rels.begin() + static_cast<long>(i));
        return true;
    }
    return false;
}

double QueryPlanner::coldBytes(const std::vector<table_id_t>& tables, const std::vector<processor::ScanColumn>& columns,
    double rows, bool scan) const {
    if (!options_.reader) {
        return 0;
    }
    double total = 0;
    for (size_t t = 0; t < tables.size(); t++) {
        const double tableRows = static_cast<double>(reader().numRows(tables[t]));
        const double segments = std::max<double>(1, reader().numSegments(tables[t]));
        const double touched = scan ? 1 : 1 - std::pow(1 - 1 / segments, rows);
        for (const auto& c : columns) {
            if (c.perTable[t] != catalog::INVALID_PROPERTY_ID) {
                total += (1 - reader().residentFraction(tables[t], c.perTable[t])) * tableRows * typeWidth(c.type) * touched;
            }
        }
    }
    return total;
}

Sub QueryPlanner::withRelExtras(Sub sub, const RelVariable& rel) {
    std::vector<processor::ScanColumn> cols;
    for (const auto& p : rel.properties) {
        if (!sub.schema().contains(p.column)) {
            cols.push_back({p.column, p.type, p.perTable});
        }
    }
    if (!cols.empty()) {
        auto rows = sub.rows;
        sub = make(std::make_unique<processor::GatherProperties>(std::move(sub.op), rel.idColumn(),
                       rel.connections, cols),
            rows);
    }
    return sub;
}

// Extends from the rel's left (fromLeft) or right node to the other end, writing the neighbor's
// INTERNAL_ID into dstColumn and the rel's into rel.idColumn().
Sub QueryPlanner::extend(Sub sub, const RelVariable& rel, bool fromLeft, const std::string& dstColumn,
    bool withRelId, const std::string& targetColumn) {
    if (rel.recursive && rel.recursive->temporal) {
        // temporal hook (planner/temporal_planner.cpp): parameters into columns, then a
        // TemporalExtend answering every input row as one batch.
        const auto& params = rel.recursive->temporal->params;
        std::vector<ExprPtr> exprs;
        for (const auto& p : params) {
            exprs.push_back(prepare(p.expr));
        }
        sub = ensureColumns(std::move(sub), exprs);
        std::vector<std::pair<processor::ExprPtr, std::string>> cols;
        for (size_t i = 0; i < params.size(); i++) {
            cols.emplace_back(processor::physicalExpr(exprs[i], sub.schema()), params[i].column);
        }
        if (!cols.empty()) {
            sub = addColumns(std::move(sub), std::move(cols));
        }
        auto t = temporalExtend(std::move(sub.op), sub.rows, rel, fromLeft, dstColumn, catalog(),
            options_.reader);
        return make(std::move(t.op), t.rows);
    }
    if (rel.recursive) {
        return recursiveExtend(std::move(sub), rel, fromLeft, dstColumn, targetColumn);
    }
    const auto& from = fromLeft ? *rel.left : *rel.right;
    const auto& to = fromLeft ? *rel.right : *rel.left;
    // Following the CSR goes FROM -> TO. From the left node that is the rel's FORWARD direction.
    bool useForward = false, useBackward = false;
    switch (rel.direction) {
    case Direction::FORWARD: (fromLeft ? useForward : useBackward) = true; break;
    case Direction::BACKWARD: (fromLeft ? useBackward : useForward) = true; break;
    case Direction::BOTH: useForward = useBackward = true; break;
    }
    auto in = [](const std::vector<table_id_t>& v, table_id_t t) {
        return std::find(v.begin(), v.end(), t) != v.end();
    };
    struct ViewSpec {
        table_id_t conn, src, dst;
        bool backward;
    };
    std::vector<ViewSpec> specs;
    double edges = 0, sources = 0;
    for (auto c : rel.connections) {
        const auto* owner = catalog().findRelTableOfConnection(c);
        const auto* conn = owner->findConnection(c);
        if (useForward && in(from.tables, conn->src) && in(to.tables, conn->dst)) {
            specs.push_back({c, conn->src, conn->dst, false});
            edges += static_cast<double>(reader().numRows(c));
        }
        if (useBackward && in(from.tables, conn->dst) && in(to.tables, conn->src)) {
            specs.push_back({c, conn->dst, conn->src, true});
            edges += static_cast<double>(reader().numRows(c));
        }
    }
    for (auto t : from.tables) {
        sources += static_cast<double>(reader().numRows(t));
    }
    double rows = sub.rows * (sources > 0 ? edges / sources : 0);
    // temporal hook (TE-01): the rel's time test inside the expand kernel.
    const auto timeCheck = relTimeChecks_.find(&rel);
    if (timeCheck != relTimeChecks_.end()) {
        rows *= ownSelectivity(rel.id, {});
    }
    if (timeCheck != relTimeChecks_.end() && !timeCheck->second.snapshot) {
        std::vector<processor::AdjacencySpec> adjacency;
        for (const auto& spec : specs) {
            adjacency.push_back({static_cast<uint16_t>(spec.conn), static_cast<uint16_t>(spec.src), static_cast<uint16_t>(spec.dst), spec.backward});
        }
        const auto& check = timeCheck->second;
        return make(std::make_unique<temporal::ValidTimeExtend>(std::move(sub.op), from.idColumn(), std::move(adjacency), dstColumn,
                        withRelId ? rel.idColumn() : std::string(), check.check, processor::physicalExpr(check.arg, processor::Schema{}),
                        check.arg->type, rel.id),
            rows);
    }
    auto ext = std::make_unique<processor::Extend>(std::move(sub.op), from.idColumn(),
        std::vector<processor::AdjacencyView>{}, dstColumn, withRelId ? rel.idColumn() : std::string(), rel.id);
    ext->setNeighborRows(nodeRows(to));
    // Adjacency is fetched when the plan runs (after any write below this operator).
    // tstorage hook (TK-07): AT VALID TIME <constant> on this rel: its snapshot CSR (the condition
    // stays above as a filter; this only leaves out rows it would drop).
    std::optional<Value> snapshot;
    if (auto it = relSnapshots_.find(&rel); it != relSnapshots_.end()) {
        snapshot = it->second;
    }
    std::vector<processor::AdjacencySpec> adjacency;
    for (const auto& spec : specs) {
        adjacency.push_back({static_cast<uint16_t>(spec.conn), static_cast<uint16_t>(spec.src),
            static_cast<uint16_t>(spec.dst), spec.backward, snapshot});
    }
    ext->setAdjacency(std::move(adjacency));
    return make(std::move(ext), rows);
}

Sub QueryPlanner::recursiveExtend(Sub sub, const RelVariable& rel, bool fromLeft,
    const std::string& dstColumn, const std::string& targetColumn) {
    const auto& info = *rel.recursive;
    const auto& from = fromLeft ? *rel.left : *rel.right;
    const auto& to = fromLeft ? *rel.right : *rel.left;
    graph::RecursiveOptions options;
    switch (info.kind) {
    case PathKind::VARIABLE_LENGTH: options.mode = graph::RecursiveMode::ALL_PATHS; break;
    case PathKind::SHORTEST: options.mode = graph::RecursiveMode::SHORTEST; break;
    case PathKind::ALL_SHORTEST: options.mode = graph::RecursiveMode::ALL_SHORTEST; break;
    case PathKind::WEIGHTED_SHORTEST: options.mode = graph::RecursiveMode::WEIGHTED_SHORTEST; break;
    case PathKind::ALL_WEIGHTED_SHORTEST:
        options.mode = graph::RecursiveMode::ALL_WEIGHTED_SHORTEST;
        break;
    }
    options.semantic = static_cast<graph::PathSemantic>(info.semantic);
    options.lowerBound = static_cast<int64_t>(info.lower);
    options.upperBound = static_cast<int64_t>(info.upper);
    options.denseFromVertices = options_.sparseFrontierThreshold;
    bool forward = (rel.direction == Direction::FORWARD) == fromLeft;
    options.direction = rel.direction == Direction::BOTH ? graph::Direction::BOTH
                        : forward                        ? graph::Direction::FORWARD
                                                         : graph::Direction::BACKWARD;
    // Vertices: every node table the rel tables connect; edges: the FROM-TO pairs, numbered one
    // after the other. Built when the plan runs (sizes and adjacency may change before that).
    struct Conn {
        table_id_t id, src, dst;
        property_id_t weight = catalog::INVALID_PROPERTY_ID;
    };
    std::vector<Conn> conns;
    std::vector<table_id_t> nodeTables;
    const bool weighted = graph::RecursiveColumns::isWeighted(options.mode);
    for (auto c : rel.connections) {
        const auto& owner = *catalog().findRelTableOfConnection(c);
        const auto* conn = owner.findConnection(c);
        Conn x{c, conn->src, conn->dst};
        if (weighted) {
            const auto* p = owner.findProperty(info.weightProperty);
            if (!p || !p->type.isNumeric()) {
                throw BinderException("Weight property " + info.weightProperty + " of " + owner.name +
                                      " must exist and be numeric.");
            }
            x.weight = p->id;
        }
        conns.push_back(x);
        for (auto t : {conn->src, conn->dst}) {
            if (std::find(nodeTables.begin(), nodeTables.end(), t) == nodeTables.end()) {
                nodeTables.push_back(t);
            }
        }
    }
    std::sort(nodeTables.begin(), nodeTables.end());
    // Recursive predicates (CY-07): evaluated over every node / rel of the tables into masks.
    struct MaskSpec {
        ExprPtr predicate;
        std::string idColumn;
        std::vector<PropertyColumn> properties;
        std::vector<table_id_t> tables; // the variable's tables, for perTable
        std::string labelColumn;        // LABEL(x) in the predicate reads this column
        std::vector<std::string> labels;
    };
    std::optional<MaskSpec> nodeMask, relMask;
    auto readsLabel = [](const ExprPtr& predicate, const std::string& column) {
        bool found = false;
        visit(predicate, [&](const ExprPtr& x) { found |= x->kind == ExprKind::COLUMN && x->name == column; });
        return found;
    };
    // A node predicate with a subquery cannot be evaluated column by column: a plan answers it, one
    // row per node (id, predicate), when this operator opens.
    std::shared_ptr<processor::PhysicalOperator> nodeMaskPlan;
    if (info.nodePredicate) {
        bool hasSubquery = false;
        visit(info.nodePredicate, [&](const ExprPtr& x) { hasSubquery |= x->kind == ExprKind::SUBQUERY; });
        if (hasSubquery) {
            const auto& var = *info.nodeVar;
            std::vector<processor::ScanColumn> cols;
            for (const auto& p : var.properties) {
                cols.push_back({p.column, p.type, p.perTable});
            }
            double total = 0;
            for (auto t : var.tables) {
                total += static_cast<double>(reader().numRows(t));
            }
            auto scan = make(std::make_unique<processor::ScanTable>(var.tables, var.idColumn(), cols, var.name), total);
            auto prepared = prepare(info.nodePredicate);
            scan = ensureColumns(std::move(scan), {prepared});
            const std::string keep = "_nodeMask" + std::to_string(nextTemp_++);
            scan = addColumns(std::move(scan), {{processor::physicalExpr(prepared, scan.schema()), keep}});
            scan = keepColumns(std::move(scan), {var.idColumn(), keep});
            nodeMaskPlan = std::shared_ptr<processor::PhysicalOperator>(std::move(scan.op));
        } else {
            nodeMask = MaskSpec{info.nodePredicate, info.nodeVar->idColumn(), info.nodeVar->properties,
                info.nodeVar->tables, info.nodeVar->labelColumn(), {}};
            if (readsLabel(info.nodePredicate, nodeMask->labelColumn)) {
                nodeMask->labels = labelNames(false);
            }
        }
    }
    if (info.relPredicate) {
        relMask = MaskSpec{info.relPredicate, info.relVar->idColumn(), info.relVar->properties,
            info.relVar->connections, info.relVar->labelColumn(), {}};
        if (readsLabel(info.relPredicate, relMask->labelColumn)) {
            relMask->labels = labelNames(true);
        }
    }
    for (const auto* m : {&nodeMask, &relMask}) {
        if (*m && isBatched()) {
            bool params = false;
            visit((*m)->predicate, [&](const ExprPtr& x) { params |= x->kind == ExprKind::PARAMETER; });
            if (params) {
                throw NotImplementedException("Parameters in recursive pattern predicates are not "
                                              "supported in batched execution yet.");
            }
        }
    }
    // The predicate on the rows of table t at `offsets` (INT64): BOOL per offset, NULL where it is NULL.
    // tag: t << 48, the INTERNAL_ID prefix of the table's rows (a scalar costs a wait to make).
    auto evaluateMaskAt = [](processor::ExecContext& ctx, const MaskSpec& spec, table_id_t t,
                              cudf::column_view offsets, const cudf::scalar& tag) -> std::unique_ptr<cudf::column> {
        const auto& r = *ctx.reader;
        const auto n = offsets.size();
        {
            size_t ti = static_cast<size_t>(std::find(spec.tables.begin(), spec.tables.end(), t) - spec.tables.begin());
            std::vector<property_id_t> props;
            std::vector<size_t> which;
            for (size_t i = 0; i < spec.properties.size(); i++) {
                if (ti < spec.tables.size() && spec.properties[i].perTable[ti] != catalog::INVALID_PROPERTY_ID) {
                    props.push_back(spec.properties[i].perTable[ti]);
                    which.push_back(i);
                }
            }
            Chunk chunk;
            auto gathered = r.gather(t, offsets, props).table->release();
            std::vector<std::unique_ptr<cudf::column>> cols(spec.properties.size());
            const auto& catalog = r.catalog();
            const auto* entry = catalog.isRelConnection(t) ? catalog.findRelTableOfConnection(t) : catalog.findTable(t);
            for (size_t k = 0; k < which.size(); k++) {
                // The variable's type for a property whose type differs between its tables (INT64 in one
                // rel table, DOUBLE in another): the predicate reads that type.
                const auto& want = spec.properties[which[k]].type;
                const auto* def = entry ? entry->findProperty(props[k]) : nullptr;
                cols[which[k]] = def && !(def->type == want) ? castColumn(gathered[k]->view(), def->type, want)
                                                             : std::move(gathered[k]);
            }
            for (size_t i = 0; i < spec.properties.size(); i++) {
                if (!cols[i]) {
                    cols[i] = processor::constantColumn(Value::null(spec.properties[i].type), n);
                }
                chunk.names.push_back(spec.properties[i].column);
                chunk.types.push_back(spec.properties[i].type);
            }
            cols.push_back(cudf::binary_operation(offsets, tag, cudf::binary_operator::BITWISE_OR,
                cudf::data_type{cudf::type_id::INT64}, gpu::stream()));
            chunk.names.push_back(spec.idColumn);
            chunk.types.push_back(TypeID::INTERNAL_ID);
            if (!spec.labels.empty()) {
                auto labels = processor::labelsOf(cols.back()->view(), spec.labels);
                cols.push_back(std::move(labels));
                chunk.names.push_back(spec.labelColumn);
                chunk.types.push_back(TypeID::STRING);
            }
            chunk.table = std::make_unique<cudf::table>(std::move(cols));
            auto pe = processor::physicalExpr(spec.predicate, processor::schemaOf(chunk));
            return pe->evaluate(chunk, ctx);
        }
    };
    // One BOOL per row of `tables` (in order, every offset), from the predicate.
    auto evaluateMask = [evaluateMaskAt](processor::ExecContext& ctx, const MaskSpec& spec,
                            const std::vector<table_id_t>& order) -> std::shared_ptr<cudf::column> {
        const auto& r = *ctx.reader;
        std::vector<std::unique_ptr<cudf::column>> parts;
        cudf::numeric_scalar<bool> no(false, true, gpu::stream());
        for (auto t : order) {
            auto offsets = processor::sequenceColumn(rowsInOneColumn(r.numOffsets(t), "a per-row mask of a graph"));
            cudf::numeric_scalar<int64_t> tag(static_cast<int64_t>(t) << 48, true, gpu::stream());
            auto mask = evaluateMaskAt(ctx, spec, t, offsets->view(), tag);
            parts.push_back(cudf::replace_nulls(mask->view(), no, gpu::stream()));
        }
        if (parts.size() == 1) {
            return std::shared_ptr<cudf::column>(std::move(parts[0]));
        }
        std::vector<cudf::column_view> views;
        for (auto& p : parts) {
            views.push_back(p->view());
        }
        return std::shared_ptr<cudf::column>(cudf::concatenate(views, gpu::stream()));
    };
    // CY-90: the edges a hop can take are the rels of a plan of the inner pattern. An undirected hop has one
    // plan per way of taking an edge: left end at the rel's FROM, or at its TO.
    std::vector<OperatorPtr> hopPlans;
    auto selfSlot = std::make_shared<processor::RecursiveExtend*>(nullptr);
    if (info.hop) {
        if (isBatched()) {
            bool params = false;
            for (const auto& p : info.hop->predicates) {
                visit(p, [&](const ExprPtr& x) { params |= x->kind == ExprKind::PARAMETER; });
            }
            if (params) {
                throw NotImplementedException("Parameters in the WHERE of a quantified path pattern are not supported in "
                                              "batched execution yet.");
            }
        }
        BodyScope scope(*this);
        unbatched_ = true;
        const auto hopId = info.hopRel->idColumn();
        auto hopRows = [&](const BoundMatch& match, std::set<std::string> live) {
            live.insert(hopId);
            auto plan = planMatch(std::nullopt, match, lazy_ ? &live : nullptr);
            plan = keepColumns(std::move(plan), {hopId});
            return std::move(plan.op);
        };
        if (rel.direction != Direction::BOTH) {
            hopPlans.push_back(hopRows(*info.hop, {}));
        } else {
            const auto leftId = expr::column(0, TypeID::INTERNAL_ID, info.hopLeft->idColumn());
            for (const char* end : {"._SRC", "._DST"}) {
                BoundMatch way = *info.hop;
                way.predicates.push_back(expr::comparison(CmpOp::EQ, leftId, expr::column(0, TypeID::INTERNAL_ID, info.hopRel->id + end)));
                hopPlans.push_back(hopRows(way, {info.hopRel->id + end, info.hopLeft->idColumn()}));
            }
            // Searching from the right end, the way an edge is taken is the other one.
            if (!fromLeft) {
                std::swap(hopPlans[0], hopPlans[1]);
            }
        }
    }
    // KERN-O17: a predicate mask evaluated on demand, for the nodes / rels the search reaches (see
    // graph::LazyMask): the properties of those rows only, not of whole tables.
    auto lazyMask = [evaluateMaskAt](processor::ExecContext& ctx, const MaskSpec& spec, const graph::IdSpace& space,
                        int64_t size, graph::LazyMask& lazy, graph::MaskView& view,
                        std::vector<std::shared_ptr<const void>>& owners) {
        auto values = graph::unknownMask(size);
        lazy.values = values->data();
        lazy.size = size;
        view = graph::MaskView{values->data(), nullptr, size};
        owners.push_back(values);
        uint8_t* bytes = values->data();
        // The tables' INTERNAL_ID tags, made once per run (each scalar waits once).
        auto tags = std::make_shared<std::vector<std::unique_ptr<cudf::numeric_scalar<int64_t>>>>();
        for (auto t : space.tables) {
            tags->push_back(std::make_unique<cudf::numeric_scalar<int64_t>>(static_cast<int64_t>(t) << 48, true, gpu::stream()));
        }
        lazy.fill = [&ctx, spec, space, bytes, evaluateMaskAt, tags](cudf::column_view ids) {
            for (size_t i = 0; i < space.tables.size(); i++) {
                const int64_t base = space.bases[i], end = space.bases[i + 1];
                if (end == base) {
                    continue;
                }
                // One table (base 0): the ids are its offsets.
                std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>> picked;
                cudf::column_view local = ids, offsets = ids;
                if (space.tables.size() > 1) {
                    picked = graph::idsInRange(ids, base, end);
                    local = picked.first->view();
                    offsets = picked.second->view();
                }
                if (local.size() == 0) {
                    continue;
                }
                auto passes = evaluateMaskAt(ctx, spec, space.tables[i], offsets, *(*tags)[i]);
                graph::writeMaskAt(bytes, local, passes->view()); // NULL: fails
            }
        };
    };
    auto resolver = [conns, nodeTables, weighted, nodeMask, relMask, evaluateMask, lazyMask, nodeMaskPlan, selfSlot](processor::ExecContext& ctx,
                        graph::RecursiveGraph& g, graph::RecursiveIds& ids,
                        std::vector<std::shared_ptr<const void>>& owners) {
        const auto& r = *ctx.reader;
        // KERN-O17: lazy masks pay a gather and a predicate per hop (about 30 waits each); a whole-table mask
        // pays them once. Below kLazyMaskMinRows ids a whole-table pass is cheap, so small tables keep it.
        // GG_RECURSIVE_LAZY_MASKS (tests): "0" never lazy, "1" always.
        const char* lazySetting = getenv("GG_RECURSIVE_LAZY_MASKS");
        const auto lazyFor = [lazySetting](int64_t size) {
            if (lazySetting && std::string(lazySetting) == "0") return false;
            if (lazySetting && std::string(lazySetting) == "1") return true;
            return size >= kLazyMaskMinRows;
        };
        std::map<table_id_t, int64_t> vertexBase;
        int64_t numVertices = 0;
        for (auto t : nodeTables) {
            ids.vertices.tables.push_back(t);
            ids.vertices.bases.push_back(numVertices);
            vertexBase[t] = numVertices;
            numVertices += static_cast<int64_t>(r.numOffsets(t));
        }
        ids.vertices.bases.push_back(numVertices);
        std::vector<std::shared_ptr<const graph::Topology>> topologies;
        std::vector<graph::TopologyPart> parts;
        int64_t numEdges = 0;
        for (const auto& c : conns) {
            auto topo = r.topology(c.id);
            ids.edges.tables.push_back(c.id);
            ids.edges.bases.push_back(numEdges);
            parts.push_back({topo.get(), vertexBase[c.src], vertexBase[c.dst], numEdges});
            numEdges += static_cast<int64_t>(r.numOffsets(c.id));
            topologies.push_back(std::move(topo));
        }
        ids.edges.bases.push_back(numEdges);
        std::shared_ptr<const graph::Topology> unified;
        if (conns.size() == 1 && nodeTables.size() == 1) {
            unified = topologies[0];
        } else if (!conns.empty()) {
            // KERN-O17: built once per set of table versions, kept with the first one's topology.
            unified = graph::unifiedTopology(topologies, parts, numVertices);
        }
        if (unified) {
            g.forward = unified->forward.view();
            g.backward = unified->backward.view();
            owners.push_back(unified);
        }
        for (auto& t : topologies) {
            owners.push_back(std::move(t));
        }
        if (weighted) {
            // Weights by unified edge id: the weight property of every rel, in edge-id order.
            std::vector<std::unique_ptr<cudf::column>> pieces;
            for (const auto& c : conns) {
                auto offsets = processor::sequenceColumn(rowsInOneColumn(r.numOffsets(c.id), "a per-row mask of a graph"));
                auto chunk = r.gather(c.id, offsets->view(), {c.weight});
                pieces.push_back(cudf::cast(chunk.table->view().column(0),
                    cudf::data_type{cudf::type_id::FLOAT64}, gpu::stream()));
            }
            std::vector<cudf::column_view> views;
            for (auto& p : pieces) {
                views.push_back(p->view());
            }
            std::shared_ptr<cudf::column> weights =
                views.size() == 1 ? std::shared_ptr<cudf::column>(std::move(pieces[0]))
                                  : std::shared_ptr<cudf::column>(cudf::concatenate(views, gpu::stream()));
            g.weights = weights->view().data<double>();
            g.numEdgeIds = numEdges;
            owners.push_back(std::move(weights));
        }
        if (nodeMask && lazyFor(numVertices)) {
            lazyMask(ctx, *nodeMask, ids.vertices, numVertices, g.lazyNodes, g.nodeMask, owners);
        } else if (nodeMask) {
            auto mask = evaluateMask(ctx, *nodeMask, nodeTables);
            g.nodeMask = graph::maskView(mask->view());
            owners.push_back(std::move(mask));
        }
        if (nodeMaskPlan) {
            cudf::numeric_scalar<bool> no(false, true, gpu::stream());
            std::unique_ptr<cudf::column> mask =
                cudf::make_column_from_scalar(no, static_cast<cudf::size_type>(numVertices), gpu::stream());
            nodeMaskPlan->open(ctx);
            while (auto chunk = nodeMaskPlan->next(ctx)) {
                auto view = chunk->table->view();
                auto holds = cudf::replace_nulls(view.column(1), no, gpu::stream());
                auto local = graph::toLocalIds(view.column(0), ids.vertices);
                auto scattered = cudf::scatter(cudf::table_view({holds->view()}), local->view(),
                    cudf::table_view({mask->view()}), gpu::stream());
                mask = std::move(scattered->release()[0]);
            }
            nodeMaskPlan->close();
            std::shared_ptr<cudf::column> shared(std::move(mask));
            g.nodeMask = graph::maskView(shared->view());
            owners.push_back(std::move(shared));
        }
        const auto& op = **selfSlot;
        std::shared_ptr<cudf::column> relColumn;
        if (relMask && lazyFor(numEdges) && op.numChildren() == 1) {
            // No hop plans (CY-90), whose masks would combine with this one: one mask both ways.
            lazyMask(ctx, *relMask, ids.edges, numEdges, g.lazyEdges, g.edgeMask, owners);
        } else if (relMask) {
            std::vector<table_id_t> order;
            for (const auto& c : conns) {
                order.push_back(c.id);
            }
            relColumn = evaluateMask(ctx, *relMask, order);
            g.edgeMask = graph::maskView(relColumn->view());
            owners.push_back(relColumn);
        }
        // CY-90: the edges of the hop's rows, of those the rel predicate (AT VALID TIME) lets through.
        for (size_t way = 1; way < op.numChildren(); way++) {
            cudf::numeric_scalar<bool> no(false, true, gpu::stream());
            std::unique_ptr<cudf::column> mask = cudf::make_column_from_scalar(no,
                rowsInOneColumn(static_cast<uint64_t>(numEdges), "a per-row mask of a graph"), gpu::stream());
            while (auto chunk = op.child(way).next(ctx)) {
                auto local = graph::toLocalIds(chunk->table->view().column(0), ids.edges);
                graph::setMaskAt(mask->mutable_view(), local->view());
            }
            if (relColumn) {
                mask = cudf::binary_operation(mask->view(), relColumn->view(), cudf::binary_operator::LOGICAL_AND,
                    cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
            }
            std::shared_ptr<cudf::column> column(std::move(mask));
            (way == 1 ? g.edgeMask : g.edgeMaskBackward) = graph::maskView(column->view());
            owners.push_back(std::move(column));
        }
    };
    double rows = sub.rows * degree(rel, fromLeft);
    auto op = std::make_unique<processor::RecursiveExtend>(std::move(sub.op), from.idColumn(),
        graph::RecursiveGraph{}, options, graph::RecursiveIds{}, dstColumn, rel.lengthColumn(),
        weighted ? rel.costColumn() : "", rel.id); // graph hook: COST(e)
    if (!targetColumn.empty()) {
        // One destination per row instead of every one of the end node's.
        op->setTargetColumn(targetColumn);
        rows /= std::max(1.0, nodeRows(to));
    }
    op->setResolver(resolver);
    if (nodeMaskPlan) {
        op->keepsHiddenPlan(); // OPS-05: a plan outside the tree, which the plan cache cannot check
    }
    *selfSlot = op.get();
    for (auto& plan : hopPlans) {
        op->addOpenPlan(std::move(plan));
    }
    if (rel.whole) {
        op->trackPaths(rel.nodesColumn(), rel.relsColumn());
        if (!fromLeft) {
            op->reversePaths();
        }
    }
    // Destinations must be in the destination node's tables.
    if (to.tables.size() < nodeTables.size()) {
        std::vector<int64_t> allowed;
        for (auto t : to.tables) {
            allowed.push_back(static_cast<int64_t>(t));
        }
        op->keepDestinationTables(std::move(allowed));
    }
    return make(std::move(op), rows);
}

// PL-11: paths of length lower..upper from one start, from the average degree of one hop; shortest
// paths reach each destination once.
double QueryPlanner::recursiveDegree(const RelVariable& rel, double base) const {
    const auto& info = *rel.recursive;
    double total = info.lower == 0 ? 1 : 0, term = 1;
    const uint64_t upper = std::min<uint64_t>(info.upper, 64);
    for (uint64_t i = 1; i <= upper && term < 1e15; i++) {
        term *= base;
        if (i >= info.lower) {
            total += term;
        }
    }
    if (info.kind != PathKind::VARIABLE_LENGTH) {
        double reachable = 0;
        for (auto t : recursionTables(rel)) {
            reachable += static_cast<double>(reader().numRows(t));
        }
        total = std::min(total, reachable);
    }
    return std::max(total, 1e-3);
}

double QueryPlanner::degree(const RelVariable& rel, bool fromLeft) const {
    if (rel.recursive) {
        if (rel.recursive->temporal) {
            return std::max(1.0, static_cast<double>(rel.recursive->upper)) * options_.recursiveFactor;
        }
        double edges = 0, vertices = 0;
        for (auto c : rel.connections) {
            edges += static_cast<double>(reader().numRows(c));
        }
        for (auto t : recursionTables(rel)) {
            vertices += static_cast<double>(reader().numRows(t));
        }
        double base = vertices > 0 ? edges / vertices : 0;
        return recursiveDegree(rel, rel.direction == Direction::BOTH ? 2 * base : base) * options_.recursiveFactor;
    }
    const auto& from = fromLeft ? *rel.left : *rel.right;
    const auto& to = fromLeft ? *rel.right : *rel.left;
    bool useForward = rel.direction == Direction::BOTH || (rel.direction == Direction::FORWARD) == fromLeft;
    bool useBackward = rel.direction == Direction::BOTH || (rel.direction == Direction::BACKWARD) == fromLeft;
    auto in = [](const std::vector<table_id_t>& v, table_id_t t) {
        return std::find(v.begin(), v.end(), t) != v.end();
    };
    double edges = 0;
    for (auto c : rel.connections) {
        const auto* conn = catalog().findRelTableOfConnection(c)->findConnection(c);
        if (useForward && in(from.tables, conn->src) && in(to.tables, conn->dst)) {
            edges += static_cast<double>(reader().numRows(c));
        }
        if (useBackward && in(from.tables, conn->dst) && in(to.tables, conn->src)) {
            edges += static_cast<double>(reader().numRows(c));
        }
    }
    double sources = std::max(1.0, nodeRows(from));
    return edges / sources;
}

// Selectivity of the pending predicates that read only one variable's columns.
double QueryPlanner::ownSelectivity(const std::string& varId, const std::vector<ExprPtr>& pending) const {
    std::vector<ExprPtr> own;
    auto considered = pending;
    considered.insert(considered.end(), movedTimeConjuncts_.begin(), movedTimeConjuncts_.end()); // temporal hook (TE-01)
    for (const auto& p : considered) {
        auto cols = columnsOf(p);
        bool reads = std::any_of(cols.begin(), cols.end(),
            [&](const std::string& c) { return startsWith(c, varId + "."); });
        // Parameter columns of a batch are constants per parameter set.
        if (reads && std::all_of(cols.begin(), cols.end(), [&](const std::string& c) {
                return startsWith(c, varId + ".") || startsWith(c, "$");
            })) {
            own.push_back(p);
        }
    }
    return own.empty() ? 1.0 : groupSelectivity(own);
}

bool QueryPlanner::hasConstantKey(const NodeVariable& n, const std::vector<ExprPtr>& pending) const {
    if (n.tables.empty() || !options_.optimize) {
        return false;
    }
    for (const auto& p : pending) {
        if (p->kind != ExprKind::COMPARISON || p->cmp != CmpOp::EQ) {
            continue;
        }
        for (int side = 0; side < 2; side++) {
            const auto& col = p->children[side];
            const auto& key = p->children[1 - side];
            if (col->kind != ExprKind::COLUMN || !columnsOf(key).empty() || key->type != col->type) {
                continue;
            }
            const auto* prop = n.findProperty(col->name);
            if (!prop) {
                continue;
            }
            bool keyed = !prop->mixedTypes;
            for (size_t t = 0; t < n.tables.size(); t++) {
                keyed = keyed && prop->perTable[t] == catalog().getTable(n.tables[t]).primaryKey;
            }
            if (keyed) {
                return true;
            }
        }
    }
    return false;
}

// The columns a variable's own predicates read.
std::set<std::string> QueryPlanner::ownColumnsOf(const std::string& var, const std::vector<ExprPtr>& pending) const {
    std::set<std::string> cols;
    for (const auto& p : pending) {
        auto read = columnsOf(p);
        bool own = !read.empty() && std::any_of(read.begin(), read.end(),
                                        [&](const std::string& c) { return startsWith(c, var + "."); }) &&
                   std::all_of(read.begin(), read.end(), [&](const std::string& c) {
                       return startsWith(c, var + ".") || startsWith(c, "$");
                   });
        if (own) {
            for (const auto& c : read) {
                if (startsWith(c, var + ".")) {
                    cols.insert(c);
                }
            }
        }
    }
    return cols;
}

// A node the input does not bind: rows, what its own predicates keep and read (bytes per row, and
// those not in GPU memory).
JoinNodeInfo QueryPlanner::joinNodeInfo(const NodeVariable& n, const std::vector<ExprPtr>& pending) const {
    JoinNodeInfo info;
    info.rows = nodeRows(n);
    info.selectivity = ownSelectivity(n.id, pending);
    info.indexLookup = hasConstantKey(n, pending);
    info.segments = 0;
    for (auto t : n.tables) {
        info.segments += reader().numSegments(t);
    }
    info.width = 0;
    for (const auto& c : ownColumnsOf(n.id, pending)) {
        const auto* prop = n.findProperty(c);
        if (!prop) {
            continue;
        }
        info.hasPredicate = true;
        info.width += typeWidth(prop->type);
        for (size_t t = 0; t < n.tables.size(); t++) {
            if (prop->perTable[t] != catalog::INVALID_PROPERTY_ID) {
                info.coldBytes += (1 - reader().residentFraction(n.tables[t], prop->perTable[t])) *
                                  static_cast<double>(reader().numRows(n.tables[t])) * typeWidth(prop->type);
            }
        }
    }
    return info;
}

QueryPlanner::PatternGraph QueryPlanner::patternGraph(const std::vector<const RelVariable*>& rels,
    const std::set<const NodeVariable*>& bound, double inputRows, const std::vector<ExprPtr>& pending) const {
    PatternGraph out;
    out.rels = rels;
    auto nodeIndex = [&](const NodeVariable* n) {
        auto it = std::find(out.nodes.begin(), out.nodes.end(), n);
        if (it != out.nodes.end()) {
            return static_cast<int>(it - out.nodes.begin());
        }
        out.nodes.push_back(n);
        return static_cast<int>(out.nodes.size()) - 1;
    };
    for (const auto* r : rels) {
        JoinRelInfo info;
        info.left = nodeIndex(r->left.get());
        info.right = nodeIndex(r->right.get());
        info.degreeFromLeft = degree(*r, true);
        info.degreeFromRight = degree(*r, false);
        info.selectivity = ownSelectivity(r->id, pending);
        // What exec's closeCycles rewrites: one FROM-TO pair, one direction.
        info.intersect = options_.intersect && !r->recursive && r->connections.size() == 1 &&
                         r->direction != Direction::BOTH;
        info.oneWay = r->recursive && r->recursive->temporal;
        for (const auto& c : ownColumnsOf(r->id, pending)) {
            if (const auto* prop = r->findProperty(c)) {
                info.width += typeWidth(prop->type);
            }
        }
        out.graph.rels.push_back(info);
    }
    bool touchesBound = false;
    for (const auto* n : out.nodes) {
        JoinNodeInfo info;
        if (bound.count(n)) {
            info.rows = nodeRows(*n);
            info.bound = true;
            touchesBound = true;
        } else {
            info = joinNodeInfo(*n, pending);
        }
        out.graph.nodes.push_back(info);
    }
    out.graph.inputRows = touchesBound ? inputRows : -1;
    return out;
}

double QueryPlanner::joinKeyDistinct(const std::string& keyA, double rowsA, const std::string& keyB, double rowsB) const {
    return std::max({1.0, distinctValues(keyA, rowsA), distinctValues(keyB, rowsB)});
}

// PL-11: |A| |B| / the distinct key tuples of the side with more of them. Columns of one key are
// rarely independent (TPC-H partsupp's (partkey, suppkey): 2e9 combinations, 800,000 rows), and a
// side cannot have more distinct tuples than rows. Treating them as independent gave Q9 231 rows out
// of 319,404. With unrelated columns this errs high, which costs less than erring low.
double QueryPlanner::joinOutputRows(const std::vector<std::string>& keysA, double rowsA,
    const std::vector<std::string>& keysB, double rowsB) const {
    double distinctA = 1, distinctB = 1;
    for (size_t k = 0; k < keysA.size(); k++) {
        distinctA *= distinctValues(keysA[k], rowsA);
        distinctB *= distinctValues(keysB[k], rowsB);
    }
    return rowsA * rowsB / std::max({1.0, std::min(distinctA, rowsA), std::min(distinctB, rowsB)});
}

// temporal hook (TQ-05): FOR SYSTEM TIME FROM / BETWEEN: every table is read as its versions in the
// range and the pattern joined by ids, as SQL:2011 does per table.
Sub QueryPlanner::planSystemRange(std::optional<Sub> current, const BoundMatch& match) {
    const auto [from, to] = *match.systemRange;
    auto scanVersions = [&, from = from, to = to](const std::vector<table_id_t>& tables, const std::string& id, std::vector<processor::ScanColumn> cols,
                            const std::string& label, double rows) {
        return make(std::make_unique<temporal::SystemVersionScan>(tables, id, std::move(cols), from, to, label), rows);
    };
    auto nodeVersions = [&](const NodeVariable& n) {
        std::vector<processor::ScanColumn> cols;
        for (const auto& p : n.properties) {
            cols.push_back({p.column, p.type, p.perTable});
        }
        return withNodeExtras(scanVersions(n.tables, n.idColumn(), std::move(cols), n.id, nodeRows(n)), n);
    };
    auto columnsExcept = [](const Sub& s, const std::string& key) {
        std::vector<std::string> out;
        for (const auto& n : s.schema().names) {
            if (n != key) {
                out.push_back(n);
            }
        }
        return out;
    };
    std::optional<Sub> sub = std::move(current);
    std::set<const NodeVariable*> bound;
    for (const auto& n : match.graph.nodes) {
        if (sub && sub->schema().contains(n->idColumn())) {
            bound.insert(n.get());
        }
    }
    auto joinNode = [&](Sub left, const NodeVariable& n, const std::string& key) {
        auto right = nodeVersions(n);
        auto rows = std::max(left.rows, right.rows);
        auto out = columnsExcept(right, n.idColumn());
        // n's id comes from the join key.
        auto joined = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(left.op), std::move(right.op),
                               std::vector<std::string>{key}, std::vector<std::string>{n.idColumn()}, out),
            rows);
        return addColumns(std::move(joined), {{processor::columnRef(key, TypeID::INTERNAL_ID), n.idColumn()}});
    };
    std::vector<const RelVariable*> rels;
    for (const auto& r : match.graph.rels) {
        if (r->recursive) {
            throw NotImplementedException("FOR SYSTEM TIME over variable-length relationships is not supported yet.");
        }
        if (r->direction == Direction::BOTH) {
            throw NotImplementedException("FOR SYSTEM TIME over undirected relationships is not supported yet.");
        }
        rels.push_back(r.get());
    }
    while (!rels.empty()) {
        // Next rel: one with a bound end, else start from its left node.
        auto it = std::find_if(rels.begin(), rels.end(), [&](const RelVariable* r) { return bound.count(r->left.get()) || bound.count(r->right.get()); });
        if (it == rels.end()) {
            it = rels.begin();
        }
        const auto* r = *it;
        rels.erase(it);
        const auto* src = r->direction == Direction::FORWARD ? r->left.get() : r->right.get();
        const auto* dst = r->direction == Direction::FORWARD ? r->right.get() : r->left.get();
        if (!bound.count(src) && !bound.count(dst)) {
            auto start = nodeVersions(*src);
            bound.insert(src);
            if (sub) {
                auto rows = sub->rows * start.rows;
                sub = make(std::make_unique<processor::CrossProduct>(std::move(sub->op), std::move(start.op)), rows);
            } else {
                sub = std::move(start);
            }
        }
        std::vector<processor::ScanColumn> cols;
        const std::string srcCol = r->id + "._SRC", dstCol = r->id + "._DST";
        std::vector<property_id_t> srcIds(r->connections.size(), processor::SRC_COLUMN), dstIds(r->connections.size(), processor::DST_COLUMN);
        cols.push_back({srcCol, TypeID::INTERNAL_ID, srcIds});
        cols.push_back({dstCol, TypeID::INTERNAL_ID, dstIds});
        for (const auto& p : r->properties) {
            cols.push_back({p.column, p.type, p.perTable});
        }
        auto versions = withRelExtras(scanVersions(r->connections, r->idColumn(), std::move(cols), r->id, sub->rows), *r);
        // Through the bound end(s); the other end's versions follow.
        const bool srcKnown = bound.count(src) > 0, dstKnown = bound.count(dst) > 0;
        std::vector<std::string> keysLeft, keysRight;
        if (srcKnown) {
            keysLeft.push_back(src->idColumn());
            keysRight.push_back(srcCol);
        }
        if (dstKnown) {
            keysLeft.push_back(dst->idColumn());
            keysRight.push_back(dstCol);
        }
        std::vector<std::string> out;
        for (const auto& n : versions.schema().names) {
            if (std::find(keysRight.begin(), keysRight.end(), n) == keysRight.end()) {
                out.push_back(n);
            }
        }
        auto rows = std::max(sub->rows, versions.rows);
        auto joined = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(sub->op), std::move(versions.op), keysLeft,
                               keysRight, out),
            rows);
        std::vector<std::pair<processor::ExprPtr, std::string>> copies;
        for (size_t k = 0; k < keysLeft.size(); ++k) {
            copies.emplace_back(processor::columnRef(keysLeft[k], TypeID::INTERNAL_ID), keysRight[k]);
        }
        sub = addColumns(std::move(joined), std::move(copies));
        if (!srcKnown) {
            sub = joinNode(std::move(*sub), *src, srcCol);
            bound.insert(src);
        }
        if (!dstKnown) {
            sub = joinNode(std::move(*sub), *dst, dstCol);
            bound.insert(dst);
        }
    }
    for (const auto& n : match.graph.nodes) {
        if (!bound.count(n.get())) {
            auto versions = nodeVersions(*n);
            bound.insert(n.get());
            if (sub) {
                auto rows = sub->rows * versions.rows;
                sub = make(std::make_unique<processor::CrossProduct>(std::move(sub->op), std::move(versions.op)), rows);
            } else {
                sub = std::move(versions);
            }
        }
    }
    std::vector<ExprPtr> pending;
    for (const auto& p : match.predicates) {
        pending.push_back(prepare(p));
    }
    return applyPredicates(std::move(*sub), pending, true);
}

// ---- PL-20: conjuncts common to every branch of an OR --------------------------------------------

// Same expression, whichever way round an equality or inequality is written.
static bool sameExpr(const Expr& a, const Expr& b) {
    if (a.kind != b.kind || a.type != b.type || a.children.size() != b.children.size() || a.cmp != b.cmp ||
        a.function != b.function || a.aggregate != b.aggregate || a.distinct != b.distinct ||
        a.name != b.name || a.lambdaVars != b.lambdaVars || (a.kind != ExprKind::COLUMN && a.index != b.index)) {
        return false;
    }
    if (a.kind == ExprKind::LITERAL &&
        (a.value.isNull() != b.value.isNull() || a.value.toString() != b.value.toString())) {
        return false;
    }
    bool same = true;
    for (size_t i = 0; same && i < a.children.size(); i++) {
        same = sameExpr(*a.children[i], *b.children[i]);
    }
    if (!same && a.kind == ExprKind::COMPARISON && (a.cmp == CmpOp::EQ || a.cmp == CmpOp::NE)) {
        return sameExpr(*a.children[0], *b.children[1]) && sameExpr(*a.children[1], *b.children[0]);
    }
    return same;
}

static void flattenLogical(const ExprPtr& e, ExprKind kind, std::vector<ExprPtr>& out) {
    if (e->kind == kind) {
        flattenLogical(e->children[0], kind, out);
        flattenLogical(e->children[1], kind, out);
    } else {
        out.push_back(e);
    }
}

// (a AND b) OR (a AND c) is a AND (b OR c), and a OR (a AND b) is a: AND and OR distribute and absorb
// in three-valued logic too. A join key repeated in every branch becomes a join key instead of a
// filter over a cross product. Two calls of a volatile function are not the same value.
static std::vector<ExprPtr> factorOr(const ExprPtr& p) {
    if (p->kind != ExprKind::OR) {
        return {p};
    }
    std::vector<ExprPtr> branches;
    flattenLogical(p, ExprKind::OR, branches);
    std::vector<std::vector<ExprPtr>> terms(branches.size());
    for (size_t i = 0; i < branches.size(); i++) {
        flattenLogical(branches[i], ExprKind::AND, terms[i]);
    }
    const auto contains = [](const std::vector<ExprPtr>& list, const ExprPtr& e) {
        return std::any_of(list.begin(), list.end(), [&](const ExprPtr& x) { return sameExpr(*x, *e); });
    };
    const auto repeatable = [](const ExprPtr& e) {
        bool ok = true;
        visit(e, [&](const ExprPtr& x) {
            ok = ok && x->kind != ExprKind::AGGREGATE && x->kind != ExprKind::SUBQUERY &&
                 !(x->kind == ExprKind::FUNCTION && (x->function->flags & FN_VOLATILE));
        });
        return ok;
    };
    std::vector<ExprPtr> common;
    for (const auto& term : terms[0]) {
        if (!repeatable(term) || contains(common, term)) {
            continue;
        }
        if (std::all_of(terms.begin() + 1, terms.end(), [&](const std::vector<ExprPtr>& t) { return contains(t, term); })) {
            common.push_back(term);
        }
    }
    if (common.empty()) {
        return {p};
    }
    ExprPtr rest;
    for (const auto& branch : terms) {
        ExprPtr kept;
        for (const auto& term : branch) {
            if (!contains(common, term)) {
                kept = kept ? expr::andOf(kept, term) : term;
            }
        }
        if (!kept) {
            return common; // this branch is the common part alone: the OR adds nothing
        }
        rest = rest ? expr::orOf(rest, kept) : kept;
    }
    common.push_back(rest);
    return common;
}

Sub QueryPlanner::planMatch(std::optional<Sub> current, const BoundMatch& match,
    const std::set<std::string>* live, std::optional<RowWindow> limitHint) {
    if (match.systemRange) { // temporal hook
        return planSystemRange(std::move(current), match);
    }
    if (auto joined = matchThenList(current, match, live, limitHint)) {
        return std::move(*joined);
    }
    std::vector<ExprPtr> pending;
    const auto addPending = [&](const ExprPtr& p) {
        auto prepared = prepare(p);
        for (auto& conjunct : options_.optimize ? factorOr(prepared) : std::vector<ExprPtr>{prepared}) {
            pending.push_back(std::move(conjunct));
        }
    };
    for (const auto& p : match.predicates) {
        if (!moved_.count(p.get())) {
            addPending(p);
        }
    }
    if (auto it = pushed_.find(&match); it != pushed_.end()) {
        for (const auto& p : it->second) {
            addPending(p);
        }
    }
    addBandBounds(pending); // temporal hook: abs(x - y) <= d as a band join
    inputFromIn(current, match, pending); // RL-02
    inputFromList(current, match, pending, live);
    // Lazy plans keep only what is still needed: columns of variables the query reads later, of
    // the rels still to traverse and of the predicates still to apply.
    const bool lazy = lazy_ && live;
    std::vector<const RelVariable*> rels;
    for (const auto& r : match.graph.rels) {
        rels.push_back(r.get());
    }
    // Id columns a hash join of subplans still needs while its sides are built.
    std::multiset<std::string> joinKeys;
    auto neededNow = [&]() {
        std::set<std::string> needed = *live;
        needed.insert(joinKeys.begin(), joinKeys.end());
        for (const auto* r : rels) {
            needed.insert(r->left->idColumn());
            needed.insert(r->right->idColumn());
            if (r->recursive && r->recursive->temporal) {
                for (const auto& param : r->recursive->temporal->params) {
                    addLiveExpr(param.expr, needed);
                }
            }
        }
        for (const auto& p : pending) {
            for (const auto& c : columnsOf(p)) {
                addLiveColumn(c, needed);
            }
        }
        return needed;
    };
    // The scan of a start node reads what its own predicates need; the rest comes later, unless
    // nothing is filtered or expanded on the way (then reading it right away is cheapest).
    auto scanColumns = [&](const NodeVariable& n) {
        std::set<std::string> cols;
        if (rels.empty() && pending.empty()) {
            cols = *live;
        }
        for (const auto& p : pending) {
            auto read = columnsOf(p);
            if (!read.empty() && std::all_of(read.begin(), read.end(),
                                     [&](const std::string& c) { return startsWith(c, n.id + "."); })) {
                cols.insert(read.begin(), read.end());
            }
        }
        return cols;
    };
    // OP-09: rels on a cycle become arms of an Intersect, which reports each arm's rel.
    const bool cyclic = [&] {
        std::map<const NodeVariable*, const NodeVariable*> parent;
        std::function<const NodeVariable*(const NodeVariable*)> find = [&](const NodeVariable* n) {
            auto it = parent.find(n);
            return it == parent.end() || it->second == n ? n : find(it->second);
        };
        for (const auto* r : rels) {
            const auto* a = find(r->left.get());
            const auto* b = find(r->right.get());
            if (a == b) {
                return true;
            }
            parent[a] = b;
        }
        return false;
    }();
    auto relIdNeeded = [&](const RelVariable& r) {
        if (!r.properties.empty() || r.whole || r.label || r.recursive || (cyclic && options_.intersect)) {
            return true;
        }
        auto used = [&](const std::string& c) { return c == r.id || startsWith(c, r.id + "."); };
        if (std::any_of(live->begin(), live->end(), used)) {
            return true;
        }
        // Through addLiveColumn: a predicate on a named path reads the path's rels.
        return std::any_of(pending.begin(), pending.end(), [&](const ExprPtr& p) {
            std::set<std::string> read;
            for (const auto& c : columnsOf(p)) {
                addLiveColumn(c, read);
            }
            return std::any_of(read.begin(), read.end(), used);
        });
    };
    std::vector<Component> comps;
    if (current) {
        Component c{std::move(*current), {}};
        for (const auto& n : match.graph.nodes) {
            if (c.sub.schema().contains(n->idColumn())) {
                c.nodes.insert(n.get());
                // MATCH (n) of a node bound by an earlier OPTIONAL MATCH: a NULL matches nothing. (A rel
                // from n would drop those rows by itself.)
                const bool isolated = std::none_of(match.graph.rels.begin(), match.graph.rels.end(), [&](const auto& r) {
                    return r->left == n || r->right == n;
                });
                if (isolated) {
                    c.sub = filter(std::move(c.sub), expr::isNotNull(expr::column(0, TypeID::INTERNAL_ID, n->idColumn())));
                }
            }
        }
        c.sub = applyPredicates(std::move(c.sub), pending, false);
        comps.push_back(std::move(c));
    }
    auto findComp = [&](const NodeVariable* n) -> int {
        for (size_t i = 0; i < comps.size(); i++) {
            if (comps[i].nodes.count(n)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };
    // Equality predicates between two components become hash-join keys.
    auto joinComponents = [&](size_t a, size_t b, bool allowCross) -> bool {
        std::vector<std::pair<ExprPtr, ExprPtr>> keys; // (side a, side b)
        std::vector<ExprPtr> rest;
        for (const auto& p : pending) {
            if (p->kind == ExprKind::COMPARISON && p->cmp == CmpOp::EQ) {
                auto l = columnsOf(p->children[0]), r = columnsOf(p->children[1]);
                auto in = [&](size_t c, const std::set<std::string>& cols) {
                    return lazy ? allAvailable(comps[c].sub.schema(), cols) : hasAll(comps[c].sub.schema(), cols);
                };
                bool la = !l.empty() && in(a, l);
                bool lb = !l.empty() && in(b, l);
                bool ra = !r.empty() && in(a, r);
                bool rb = !r.empty() && in(b, r);
                if (la && rb && !lb && !ra) {
                    keys.emplace_back(p->children[0], p->children[1]);
                    continue;
                }
                if (ra && lb && !rb && !la) {
                    keys.emplace_back(p->children[1], p->children[0]);
                    continue;
                }
            }
            rest.push_back(p);
        }
        if (keys.empty() && options_.optimize) {
            // temporal hook (TE-03): an overlap of periods between the sides.
            auto remaining = pending;
            // Lazy plans have not fetched the periods yet: what a side can fetch counts as there.
            auto sideSchema = [&](size_t c) {
                auto schema = comps[c].sub.schema();
                if (lazy) {
                    for (const auto& p : pending) {
                        for (const auto& name : columnsOf(p)) {
                            if (!schema.contains(name) && available(schema, name)) {
                                schema.add(name, propertyOf(name).property->type);
                            }
                        }
                    }
                }
                return schema;
            };
            if (auto plan = takeIntervalJoin(remaining, sideSchema(a), sideSchema(b))) {
                auto A = std::move(comps[a]), B = std::move(comps[b]);
                if (lazy) {
                    A.sub = ensureColumns(std::move(A.sub), {plan->left});
                    B.sub = ensureColumns(std::move(B.sub), {plan->right});
                }
                const double rows = std::max(1.0, A.sub.rows * B.sub.rows * 0.1);
                auto joined = make(intervalJoinOperator(std::move(A.sub.op), std::move(B.sub.op), *plan), rows);
                pending = std::move(remaining);
                Component merged{std::move(joined), A.nodes};
                merged.nodes.insert(B.nodes.begin(), B.nodes.end());
                merged.sub = applyPredicates(std::move(merged.sub), pending, false);
                comps.erase(comps.begin() + static_cast<long>(std::max(a, b)));
                comps.erase(comps.begin() + static_cast<long>(std::min(a, b)));
                comps.push_back(std::move(merged));
                return true;
            }
            // Range predicates between a plain column of one side and values of the other: a
            // range join that sorts the column's side once and binary-searches each row's bounds.
            struct Bound {
                size_t pred;
                ExprPtr value;
                bool lower, inclusive;
            };
            std::map<std::pair<size_t, std::string>, std::vector<Bound>> byColumn; // (side, column)
            for (size_t i = 0; i < pending.size(); i++) {
                const auto& p = pending[i];
                if (p->kind != ExprKind::COMPARISON || p->cmp == CmpOp::EQ || p->cmp == CmpOp::NE) {
                    continue;
                }
                for (int side = 0; side < 2; side++) {
                    const auto& col = p->children[side];
                    const auto& other = p->children[1 - side];
                    if (col->kind != ExprKind::COLUMN || !col->type.isNumeric() && col->type.id() != TypeID::DATE &&
                                                           col->type.id() != TypeID::TIMESTAMP) {
                        continue;
                    }
                    auto oc = columnsOf(other);
                    for (size_t x : {a, b}) {
                        size_t y = x == a ? b : a;
                        auto in = [&](size_t c, const std::string& name) {
                            return lazy ? available(comps[c].sub.schema(), name) : comps[c].sub.schema().contains(name);
                        };
                        auto allIn = [&](size_t c, const std::set<std::string>& cols) {
                            return std::all_of(cols.begin(), cols.end(), [&](const std::string& n) { return in(c, n); });
                        };
                        if (oc.empty() || !in(x, col->name) || !allIn(y, oc) || in(y, col->name)) {
                            continue;
                        }
                        // col OP other, with col on the left when side == 0.
                        bool greater = p->cmp == CmpOp::GT || p->cmp == CmpOp::GE;
                        bool lower = side == 0 ? greater : !greater;
                        bool inclusive = p->cmp == CmpOp::GE || p->cmp == CmpOp::LE;
                        byColumn[{x, col->name}].push_back({i, other, lower, inclusive});
                    }
                }
            }
            const std::pair<const std::pair<size_t, std::string>, std::vector<Bound>>* best = nullptr;
            for (const auto& entry : byColumn) {
                if (!best || entry.second.size() > best->second.size()) {
                    best = &entry;
                }
            }
            if (best) {
                const size_t x = best->first.first, y = x == a ? b : a;
                std::optional<processor::RangeBound> lo, hi;
                std::vector<size_t> used;
                std::vector<ExprPtr> usedPreds;
                if (lazy) {
                    comps[x].sub = gatherColumns(std::move(comps[x].sub), {best->first.second});
                    std::set<std::string> values;
                    for (const auto& bd : best->second) {
                        auto cols = columnsOf(bd.value);
                        values.insert(cols.begin(), cols.end());
                    }
                    comps[y].sub = gatherColumns(std::move(comps[y].sub), values);
                }
                for (const auto& bd : best->second) {
                    auto& slot = bd.lower ? lo : hi;
                    if (slot) {
                        continue; // one bound per side; the rest stay filters
                    }
                    slot = processor::RangeBound{processor::physicalExpr(bd.value, comps[y].sub.schema()), bd.inclusive};
                    used.push_back(bd.pred);
                    usedPreds.push_back(pending[bd.pred]);
                }
                auto X = std::move(comps[x]), Y = std::move(comps[y]);
                auto rows = std::max(1.0, X.sub.rows * Y.sub.rows * groupSelectivity(usedPreds));
                auto joined = make(std::make_unique<processor::RangeJoin>(std::move(Y.sub.op), std::move(X.sub.op),
                                       best->first.second, lo, hi),
                    rows);
                std::vector<ExprPtr> rest2;
                for (size_t i = 0; i < pending.size(); i++) {
                    if (std::find(used.begin(), used.end(), i) == used.end()) {
                        rest2.push_back(pending[i]);
                    }
                }
                pending = std::move(rest2);
                Component merged{std::move(joined), X.nodes};
                merged.nodes.insert(Y.nodes.begin(), Y.nodes.end());
                merged.sub = applyPredicates(std::move(merged.sub), pending, false);
                comps.erase(comps.begin() + static_cast<long>(std::max(a, b)));
                comps.erase(comps.begin() + static_cast<long>(std::min(a, b)));
                comps.push_back(std::move(merged));
                return true;
            }
        }
        if (keys.empty() && !allowCross) {
            return false;
        }
        auto A = std::move(comps[a]), B = std::move(comps[b]);
        Sub joined;
        if (keys.empty()) {
            // The smaller side is materialized.
            auto rows = A.sub.rows * B.sub.rows;
            if (A.sub.rows < B.sub.rows) {
                std::swap(A, B);
            }
            joined = make(std::make_unique<processor::CrossProduct>(std::move(A.sub.op), std::move(B.sub.op)), rows);
        } else {
            // Key columns: plain columns are used directly; other expressions are computed.
            if (lazy) {
                std::vector<ExprPtr> sideA, sideB;
                for (auto& [x, y] : keys) {
                    sideA.push_back(x);
                    sideB.push_back(y);
                }
                A.sub = ensureColumns(std::move(A.sub), sideA);
                B.sub = ensureColumns(std::move(B.sub), sideB);
            }
            std::vector<std::string> ka, kb;
            std::vector<std::pair<processor::ExprPtr, std::string>> ea, eb;
            for (auto& [x, y] : keys) {
                auto name = [&](const ExprPtr& e, Sub& s, std::vector<std::pair<processor::ExprPtr, std::string>>& extra) {
                    if (e->kind == ExprKind::COLUMN) {
                        return e->name;
                    }
                    auto n = "_jk" + std::to_string(nextTemp_++);
                    extra.emplace_back(processor::physicalExpr(e, s.schema()), n);
                    return n;
                };
                ka.push_back(name(x, A.sub, ea));
                kb.push_back(name(y, B.sub, eb));
            }
            if (!ea.empty()) {
                A.sub = addColumns(std::move(A.sub), std::move(ea));
            }
            if (!eb.empty()) {
                B.sub = addColumns(std::move(B.sub), std::move(eb));
            }
            // The smaller side builds.
            if (A.sub.rows < B.sub.rows) {
                std::swap(A, B);
                std::swap(ka, kb);
            }
            std::vector<std::string> buildOut;
            for (const auto& n : B.sub.schema().names) {
                if (!A.sub.schema().contains(n)) {
                    buildOut.push_back(n);
                }
            }
            const auto rows = joinOutputRows(ka, A.sub.rows, kb, B.sub.rows);
            joined = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER,
                              std::move(A.sub.op), std::move(B.sub.op), ka, kb, buildOut),
                rows);
        }
        Component merged{std::move(joined), A.nodes};
        merged.nodes.insert(B.nodes.begin(), B.nodes.end());
        pending = std::move(rest);
        merged.sub = applyPredicates(std::move(merged.sub), pending, false);
        comps.erase(comps.begin() + static_cast<long>(std::max(a, b)));
        comps.erase(comps.begin() + static_cast<long>(std::min(a, b)));
        comps.push_back(std::move(merged));
        return true;
    };

    // One extend of a component along a rel; both ends bound: to a temporary column, then matched.
    auto extendComponent = [&](Component& comp, const RelVariable& rel, bool fromLeft) {
        const auto* to = fromLeft ? rel.right.get() : rel.left.get();
        const bool withRelId = !lazy || relIdNeeded(rel);
        if (lazy) {
            comp.sub = prune(std::move(comp.sub), neededNow());
        }
        // graph hook: a recursive pattern whose other end is bound answers every row for that node
        // only: no row per destination to filter afterwards, one search per distinct start however
        // many rows (parameter sets of a batch) share it, and it stops when the bound ends are
        // answered. An end with a constant key is bound first for that, by its index.
        const bool targeted = rel.recursive && !rel.recursive->temporal;
        if (targeted && !comp.nodes.count(to) && hasConstantKey(*to, pending)) {
            std::vector<Component> one;
            one.push_back(std::move(comp));
            lookupByPrimaryKey(one, match, pending, to, lazy);
            comp = std::move(one[0]);
            if (lazy) {
                comp.sub = prune(std::move(comp.sub), neededNow());
            }
        }
        if (targeted && comp.nodes.count(to)) {
            auto tmp = "_x" + std::to_string(nextTemp_++);
            comp.sub = extend(std::move(comp.sub), rel, fromLeft, tmp, withRelId, to->idColumn());
        } else if (!comp.nodes.count(to)) {
            comp.sub = extend(std::move(comp.sub), rel, fromLeft, to->idColumn(), withRelId);
            if (!lazy) {
                comp.sub = withNodeExtras(std::move(comp.sub), *to);
            }
            comp.nodes.insert(to);
        } else {
            auto tmp = "_x" + std::to_string(nextTemp_++);
            comp.sub = extend(std::move(comp.sub), rel, fromLeft, tmp, withRelId);
            auto rows = comp.sub.rows / std::max(1.0, nodeRows(*to));
            auto pe = processor::physicalExpr(expr::comparison(CmpOp::EQ, expr::column(0, TypeID::INTERNAL_ID, tmp),
                                                  expr::column(0, TypeID::INTERNAL_ID, to->idColumn())),
                comp.sub.schema());
            comp.sub = make(std::make_unique<processor::Filter>(std::move(comp.sub.op), pe), rows);
        }
        if (!lazy) {
            comp.sub = withRelExtras(std::move(comp.sub), rel);
        }
        rels.erase(std::find(rels.begin(), rels.end(), &rel));
        comp.sub = applyPredicates(std::move(comp.sub), pending, false);
    };
    // A scan of a node (or its index lookup) as a new component.
    auto startComponent = [&](const NodeVariable& n) -> Component {
        if (hasConstantKey(n, pending)) {
            std::vector<Component> tmp;
            if (lookupByPrimaryKey(tmp, match, pending, &n, lazy)) {
                return std::move(tmp[0]);
            }
        }
        std::set<std::string> columns;
        if (lazy) {
            columns = scanColumns(n);
        }
        Component c{scanNode(n, &pending, lazy ? &columns : nullptr), {&n}};
        // temporal hook (TE-01): valid time, AS OF and visibility of the node in its scan's kernel.
        if (auto fused = fuseTemporalScan(*c.sub.op, n.properties, n.tables, pending, catalog(), options_.reader); !fused.empty()) {
            c.sub.rows *= groupSelectivity(fused);
            c.sub.op->setEstimatedRows(c.sub.rows);
        }
        c.sub = applyPredicates(std::move(c.sub), pending, false);
        return c;
    };
    // Two components that bind the same nodes, joined on them (b builds).
    auto joinOnShared = [&](Component a, Component b) -> Component {
        std::vector<std::string> keys;
        double rows = a.sub.rows * b.sub.rows;
        for (const auto* n : a.nodes) {
            if (b.nodes.count(n)) {
                keys.push_back(n->idColumn());
                rows /= joinKeyDistinct(n->idColumn(), a.sub.rows, n->idColumn(), b.sub.rows);
            }
        }
        std::vector<std::string> buildOut;
        for (const auto& n : b.sub.schema().names) {
            if (!a.sub.schema().contains(n)) {
                buildOut.push_back(n);
            }
        }
        auto joined = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(a.sub.op),
                               std::move(b.sub.op), keys, keys, buildOut),
            rows);
        Component merged{std::move(joined), a.nodes};
        merged.nodes.insert(b.nodes.begin(), b.nodes.end());
        merged.sub = applyPredicates(std::move(merged.sub), pending, false);
        return merged;
    };
    noteRelSnapshots(match, pending); // tstorage hook (TK-07)
    if (options_.optimize && !match.hint) {
        scanTemporalRel(match, pending, rels, comps); // tstorage hook (TK-02)
        scanRelByIndex(pending, rels, comps);         // IX-12
    }
    // temporal hook (TE-01): rels left to an extend test their valid time in its kernel.
    for (const auto* rel : rels) {
        if (auto check = takeRelTimeCheck(*rel, pending, movedTimeConjuncts_, catalog(), isBatched())) {
            if (check->snapshot) {
                relSnapshots_[rel] = *check->snapshot;
            }
            relTimeChecks_[rel] = std::move(*check);
        }
    }
    const bool hasInput = !comps.empty();
    const std::set<const NodeVariable*> inputNodes = hasInput ? comps[0].nodes : std::set<const NodeVariable*>{};
    // PL-30: the hint's join tree, leaf by leaf.
    std::optional<Component> input;
    if (hasInput) {
        input = std::move(comps[0]);
        comps.clear();
    }
    std::function<Component(const BoundJoinHint&)> buildHint = [&](const BoundJoinHint& h) -> Component {
        if (h.node) {
            if (input && input->nodes.count(h.node.get())) {
                auto c = std::move(*input);
                input.reset();
                return c;
            }
            return startComponent(*h.node);
        }
        if (h.rel) {
            throw BinderException("Cannot resolve join condition: " + h.rel->name + " joins nothing here.");
        }
        std::optional<Component> cur;
        std::vector<const RelVariable*> waiting;
        std::string curText;
        auto extendAlong = [&](const RelVariable& r) {
            const bool hasLeft = cur->nodes.count(r.left.get()) > 0;
            const bool hasRight = cur->nodes.count(r.right.get()) > 0;
            if (!hasLeft && !hasRight) {
                throw BinderException("Cannot resolve join condition between " + curText + " and " + r.name + ".");
            }
            if (!hasLeft && r.recursive && r.recursive->temporal) {
                throw BinderException("The temporal path " + r.name + " starts from its left node: the HINT must reach that node first.");
            }
            extendComponent(*cur, r, hasLeft);
        };
        for (const auto& child : h.children) {
            const auto text = hintText(*child);
            if (child->rel) {
                if (cur) {
                    extendAlong(*child->rel);
                    curText = "JOIN(" + curText + "," + text + ")";
                } else {
                    waiting.push_back(child->rel.get());
                }
                continue;
            }
            if (cur && child->node && cur->nodes.count(child->node.get())) {
                curText = "JOIN(" + curText + "," + text + ")";
                continue; // a rel already bound this node
            }
            auto other = buildHint(*child);
            if (!cur) {
                cur = std::move(other);
                curText = text;
                for (const auto* r : waiting) {
                    extendAlong(*r);
                }
                waiting.clear();
                continue;
            }
            bool shared = std::any_of(cur->nodes.begin(), cur->nodes.end(),
                [&](const NodeVariable* n) { return other.nodes.count(n) > 0; });
            if (!shared) {
                throw BinderException("Cannot resolve join condition between " + curText + " and " + text + ".");
            }
            cur = joinOnShared(std::move(*cur), std::move(other));
            curText = "JOIN(" + curText + "," + text + ")";
        }
        if (!cur || !waiting.empty()) {
            throw BinderException("Cannot resolve join condition in the hint.");
        }
        return std::move(*cur);
    };
    if (match.hint) {
        // Which leaves meet later is only known as the tree is built: every node keeps its id.
        for (const auto& n : match.graph.nodes) {
            joinKeys.insert(n->idColumn());
        }
        auto built = buildHint(*match.hint);
        joinKeys.clear();
        if (input) {
            // A hint over variables the input does not bind.
            comps.push_back(std::move(*input));
            input.reset();
        }
        comps.push_back(std::move(built));
    } else if (options_.optimize && options_.reader) {
        // PL-10: index lookups the input can answer first: they bind nodes one to one.
        if (input) {
            comps.push_back(std::move(*input));
            input.reset();
            while (lookupByPrimaryKey(comps, match, pending, nullptr, lazy) || lookupByIndex(comps, match, pending, lazy)) {
            }
            input = std::move(comps[0]);
            comps.clear();
        }
        // Groups of rels connected through unbound nodes; those that touch the input are one group.
        std::set<const NodeVariable*> bound;
        if (input) {
            bound = input->nodes;
        }
        std::vector<int> group(rels.size(), -1);
        int groups = 0;
        std::function<void(size_t, int)> mark = [&](size_t r, int g) {
            group[r] = g;
            for (size_t o = 0; o < rels.size(); o++) {
                if (group[o] >= 0) {
                    continue;
                }
                bool shared = false;
                for (const auto* x : {rels[r]->left.get(), rels[r]->right.get()}) {
                    if (!bound.count(x) && (x == rels[o]->left.get() || x == rels[o]->right.get())) {
                        shared = true;
                    }
                }
                if (shared) {
                    mark(o, g);
                }
            }
        };
        for (size_t r = 0; r < rels.size(); r++) {
            if (group[r] < 0) {
                mark(r, groups++);
            }
        }
        // Everything that touches the input is planned from it.
        int inputGroup = -1;
        for (size_t r = 0; r < rels.size(); r++) {
            if (bound.count(rels[r]->left.get()) || bound.count(rels[r]->right.get())) {
                if (inputGroup < 0) {
                    inputGroup = group[r];
                }
                const int old = group[r];
                for (auto& g : group) {
                    if (g == old) {
                        g = inputGroup;
                    }
                }
            }
        }
        std::vector<std::vector<const RelVariable*>> members(static_cast<size_t>(groups));
        for (size_t r = 0; r < rels.size(); r++) {
            members[static_cast<size_t>(group[r])].push_back(rels[r]);
        }
        for (int g = 0; g < groups; g++) {
            const auto& groupRels = members[static_cast<size_t>(g)];
            if (groupRels.empty()) {
                continue;
            }
            const bool fromInput = g == inputGroup;
            auto pattern = patternGraph(groupRels, fromInput ? bound : std::set<const NodeVariable*>{},
                input ? input->sub.rows : 1.0, pending);
            auto plans = enumerateJoinPlans(pattern.graph, 8);
            if (plans.empty()) {
                continue; // too many rels: the greedy loop below takes them
            }
            // PL-66: the logical cost proposes, the GPU cost decides.
            const auto& best = *std::min_element(plans.begin(), plans.end(),
                [](const JoinPlan& x, const JoinPlan& y) { return x.gpuMs < y.gpuMs; });
            std::function<Component(int)> build = [&](int i) -> Component {
                const auto& step = best.steps[static_cast<size_t>(i)];
                switch (step.kind) {
                case JoinStep::Kind::INPUT: {
                    auto c = std::move(*input);
                    input.reset();
                    return c;
                }
                case JoinStep::Kind::SCAN: return startComponent(*pattern.nodes[static_cast<size_t>(step.node)]);
                case JoinStep::Kind::EXTEND: {
                    auto c = build(step.left);
                    extendComponent(c, *pattern.rels[static_cast<size_t>(step.rel)], step.fromLeft);
                    return c;
                }
                case JoinStep::Kind::HASH_JOIN: {
                    // Both sides keep the nodes they will join on until they meet.
                    std::function<std::set<const NodeVariable*>(int)> nodesOf = [&](int s) {
                        const auto& x = best.steps[static_cast<size_t>(s)];
                        std::set<const NodeVariable*> out;
                        if (x.left >= 0) {
                            out = nodesOf(x.left);
                        }
                        if (x.right >= 0) {
                            auto right = nodesOf(x.right);
                            out.insert(right.begin(), right.end());
                        }
                        if (x.kind == JoinStep::Kind::SCAN) {
                            out.insert(pattern.nodes[static_cast<size_t>(x.node)]);
                        } else if (x.kind == JoinStep::Kind::EXTEND) {
                            const auto* r = pattern.rels[static_cast<size_t>(x.rel)];
                            out.insert(r->left.get());
                            out.insert(r->right.get());
                        } else if (x.kind == JoinStep::Kind::INPUT) {
                            out.insert(bound.begin(), bound.end());
                        }
                        return out;
                    };
                    auto leftNodes = nodesOf(step.left), rightNodes = nodesOf(step.right);
                    std::vector<std::string> keys;
                    for (const auto* n : leftNodes) {
                        if (rightNodes.count(n)) {
                            keys.push_back(n->idColumn());
                            joinKeys.insert(n->idColumn());
                        }
                    }
                    auto a = build(step.left);
                    auto b = build(step.right);
                    for (const auto& k : keys) {
                        joinKeys.erase(joinKeys.find(k));
                    }
                    return joinOnShared(std::move(a), std::move(b));
                }
                }
                throw InternalException("unknown join step");
            };
            comps.push_back(build(best.root));
        }
        if (input) {
            comps.push_back(std::move(*input));
            input.reset();
        }
    } else if (input) {
        comps.push_back(std::move(*input));
        input.reset();
    }
    // PL-66: joins on property equalities are enumerated like rel patterns. Each component and each
    // node still unbound is a node of the join graph; every group of three or more that equalities
    // connect gets its own plan. Equal keys on two sides that are not keys of either (a many-to-many
    // join) only multiply rows, so the costs put them after the joins that reduce rows.
    if (options_.optimize && options_.reader && !match.hint && !isBatched() && rels.empty()) {
        while (aliasByPrimaryKey(comps, match, pending, inputNodes, lazy)) {
        }
        struct Leaf {
            const NodeVariable* node = nullptr;
            int comp = -1;
            JoinNodeInfo info;
        };
        std::vector<Leaf> leaves;
        for (size_t c = 0; c < comps.size(); c++) {
            Leaf leaf;
            leaf.comp = static_cast<int>(c);
            leaf.info.rows = comps[c].sub.rows;
            leaf.info.bound = true;
            leaves.push_back(leaf);
        }
        for (const auto& n : match.graph.nodes) {
            if (findComp(n.get()) < 0) {
                leaves.push_back(Leaf{n.get(), -1, joinNodeInfo(*n, pending)});
            }
        }
        const auto leafRows = [&](size_t i) {
            const auto& info = leaves[i].info;
            return info.indexLookup ? 1.0 : std::max(1.0, info.rows * info.selectivity);
        };
        // The one leaf that can read all these columns.
        const auto leafOf = [&](const std::set<std::string>& cols) {
            int found = -1;
            for (size_t i = 0; i < leaves.size() && !cols.empty(); i++) {
                const auto* node = leaves[i].node;
                const bool reads = node ? std::all_of(cols.begin(), cols.end(),
                                              [&](const std::string& c) { return startsWith(c, node->id + "."); })
                                  : lazy ? allAvailable(comps[static_cast<size_t>(leaves[i].comp)].sub.schema(), cols)
                                         : hasAll(comps[static_cast<size_t>(leaves[i].comp)].sub.schema(), cols);
                if (reads) {
                    if (found >= 0) {
                        return -1;
                    }
                    found = static_cast<int>(i);
                }
            }
            return found;
        };
        // What lookupByPrimaryKey can use: this side is the primary key of an unbound node.
        const auto isPrimaryKey = [&](const Leaf& leaf, const ExprPtr& col, const ExprPtr& other) {
            if (!leaf.node || col->kind != ExprKind::COLUMN || other->type != col->type) {
                return false;
            }
            const auto* prop = leaf.node->findProperty(col->name);
            if (!prop || leaf.node->tables.empty()) {
                return false;
            }
            for (size_t t = 0; t < leaf.node->tables.size(); t++) {
                if (prop->perTable[t] != catalog().getTable(leaf.node->tables[t]).primaryKey) {
                    return false;
                }
            }
            return true;
        };
        struct Pair {
            std::vector<std::string> keysA, keysB;
            bool aIsKey = false, bIsKey = false;
        };
        std::map<std::pair<int, int>, Pair> pairs;
        for (const auto& p : pending) {
            if (p->kind != ExprKind::COMPARISON || p->cmp != CmpOp::EQ) {
                continue;
            }
            int a = leafOf(columnsOf(p->children[0])), b = leafOf(columnsOf(p->children[1]));
            if (a < 0 || b < 0 || a == b) {
                continue;
            }
            auto sideA = p->children[0], sideB = p->children[1];
            if (a > b) {
                std::swap(a, b);
                std::swap(sideA, sideB);
            }
            const auto keyName = [](const ExprPtr& e) {
                const auto* column = stripCasts(e.get());
                return column->kind == ExprKind::COLUMN ? column->name : std::string("_expression");
            };
            auto& pair = pairs[{a, b}];
            pair.keysA.push_back(keyName(sideA));
            pair.keysB.push_back(keyName(sideB));
            pair.aIsKey = pair.aIsKey || isPrimaryKey(leaves[static_cast<size_t>(a)], sideA, sideB);
            pair.bIsKey = pair.bIsKey || isPrimaryKey(leaves[static_cast<size_t>(b)], sideB, sideA);
        }
        // Groups connected by equalities.
        std::vector<int> group(leaves.size());
        std::iota(group.begin(), group.end(), 0);
        std::function<int(int)> root = [&](int x) {
            return group[static_cast<size_t>(x)] == x ? x : group[static_cast<size_t>(x)] = root(group[static_cast<size_t>(x)]);
        };
        for (const auto& [ends, pair] : pairs) {
            group[static_cast<size_t>(root(ends.first))] = root(ends.second);
        }
        std::map<int, std::vector<size_t>> members;
        for (size_t i = 0; i < leaves.size(); i++) {
            members[root(static_cast<int>(i))].push_back(i);
        }
        struct Planned {
            std::vector<size_t> leaves;
            JoinPlan plan;
        };
        std::vector<Planned> planned;
        for (auto& [id, list] : members) {
            if (list.size() < 3) {
                continue;
            }
            JoinGraph graph;
            std::map<size_t, int> indexOf;
            for (size_t i : list) {
                indexOf[i] = static_cast<int>(graph.nodes.size());
                graph.nodes.push_back(leaves[i].info);
            }
            for (const auto& [ends, pair] : pairs) {
                const auto a = static_cast<size_t>(ends.first), b = static_cast<size_t>(ends.second);
                if (!indexOf.count(a)) {
                    continue;
                }
                JoinEqualityInfo equality;
                equality.left = indexOf.at(a);
                equality.right = indexOf.at(b);
                const double rowsA = leafRows(a), rowsB = leafRows(b);
                equality.selectivity = joinOutputRows(pair.keysA, rowsA, pair.keysB, rowsB) / (rowsA * rowsB);
                equality.leftIsKey = pair.aIsKey;
                equality.rightIsKey = pair.bIsKey;
                graph.equalities.push_back(equality);
            }
            auto plans = enumerateJoinPlans(graph, 8);
            if (!plans.empty()) {
                // The logical cost proposes, the GPU cost decides.
                auto best = std::min_element(plans.begin(), plans.end(),
                    [](const JoinPlan& x, const JoinPlan& y) { return x.gpuMs < y.gpuMs; });
                planned.push_back(Planned{list, std::move(*best)});
            }
        }
        if (!planned.empty()) {
            // Components of the plans leave comps, which is scratch space for joinComponents below.
            std::vector<Component> held = std::move(comps);
            comps.clear();
            std::vector<bool> used(held.size(), false);
            std::vector<Component> built;
            for (const auto& [list, plan] : planned) {
                std::function<Component(int)> build = [&](int i) -> Component {
                    const auto& step = plan.steps[static_cast<size_t>(i)];
                    if (step.kind == JoinStep::Kind::SCAN) {
                        const auto& leaf = leaves[list[static_cast<size_t>(step.node)]];
                        if (leaf.comp >= 0) {
                            used[static_cast<size_t>(leaf.comp)] = true;
                            return std::move(held[static_cast<size_t>(leaf.comp)]);
                        }
                        return startComponent(*leaf.node);
                    }
                    if (step.kind == JoinStep::Kind::LOOKUP) {
                        const auto* node = leaves[list[static_cast<size_t>(step.node)]].node;
                        std::vector<Component> one;
                        one.push_back(build(step.left));
                        if (lookupByPrimaryKey(one, match, pending, node, lazy)) {
                            return std::move(one[0]);
                        }
                        comps.push_back(std::move(one[0]));
                        comps.push_back(startComponent(*node));
                    } else {
                        auto a = build(step.left);
                        auto b = build(step.right);
                        comps.push_back(std::move(a));
                        comps.push_back(std::move(b));
                    }
                    if (!joinComponents(comps.size() - 2, comps.size() - 1, false)) {
                        joinComponents(comps.size() - 2, comps.size() - 1, true);
                    }
                    auto merged = std::move(comps.back());
                    comps.pop_back();
                    return merged;
                };
                built.push_back(build(plan.root));
            }
            for (size_t c = 0; c < held.size(); c++) {
                if (!used[c]) {
                    comps.push_back(std::move(held[c]));
                }
            }
            for (auto& c : built) {
                comps.push_back(std::move(c));
            }
        }
    }
    while (true) {
        // What the join enumeration left: above its size limit, and with the optimizer off. Extend
        // from the smallest component (off: the first rel with a bound end, in pattern order).
        int best = -1;
        bool bestFromLeft = true;
        double bestRows = 0;
        for (size_t i = 0; i < rels.size(); i++) {
            for (int side = 0; side < 2; side++) {
                const auto* n = side == 0 ? rels[i]->left.get() : rels[i]->right.get();
                auto c = findComp(n);
                if (c < 0 || (side == 1 && rels[i]->recursive && rels[i]->recursive->temporal)) {
                    continue;
                }
                if (best < 0 || (options_.optimize && comps[c].sub.rows < bestRows)) {
                    best = static_cast<int>(i);
                    bestFromLeft = side == 0;
                    bestRows = comps[c].sub.rows;
                }
            }
        }
        if (best >= 0) {
            const auto* rel = rels[best];
            const auto* from = bestFromLeft ? rel->left.get() : rel->right.get();
            const auto* to = bestFromLeft ? rel->right.get() : rel->left.get();
            auto ci = findComp(from);
            auto ti = findComp(to);
            if (ti < 0 || ti == ci) {
                extendComponent(comps[static_cast<size_t>(ci)], *rel, bestFromLeft);
                continue;
            }
            // The two ends are in different components: extend one to a temporary column and
            // hash-join it to the other on the destination.
            const bool withRelId = !lazy || relIdNeeded(*rel);
            auto tmp = "_x" + std::to_string(nextTemp_++);
            auto& comp = comps[static_cast<size_t>(ci)];
            if (lazy) {
                comp.sub = prune(std::move(comp.sub), neededNow());
            }
            comp.sub = extend(std::move(comp.sub), *rel, bestFromLeft, tmp, withRelId);
            pending.push_back(expr::comparison(CmpOp::EQ, expr::column(0, TypeID::INTERNAL_ID, tmp),
                expr::column(0, TypeID::INTERNAL_ID, to->idColumn())));
            joinComponents(static_cast<size_t>(ci), static_cast<size_t>(ti), false);
            auto c = findComp(to);
            if (!lazy) {
                comps[c].sub = withRelExtras(std::move(comps[c].sub), *rel);
            }
            rels.erase(rels.begin() + best);
            comps[c].sub = applyPredicates(std::move(comps[c].sub), pending, false);
            continue;
        }
        // 2a. Primary-key lookup: `n.pk = e` where e is constant or computable in a component
        // (e.g. the parameter table of a batch) binds n through the GPU hash index.
        if (options_.optimize && aliasByPrimaryKey(comps, match, pending, inputNodes, lazy)) {
            continue;
        }
        if (options_.optimize && lookupByPrimaryKey(comps, match, pending, nullptr, lazy)) {
            continue;
        }
        if (options_.optimize && lookupByIndex(comps, match, pending, lazy)) {
            continue;
        }
        // 2. Start a new component: the most selective unbound node (rel endpoints first).
        const NodeVariable* pick = nullptr;
        double pickRows = 0;
        auto consider = [&](const NodeVariable* n) {
            if (findComp(n) >= 0) {
                return;
            }
            double rows = nodeRows(*n);
            std::vector<ExprPtr> own;
            for (const auto& p : pending) {
                auto cols = columnsOf(p);
                if (!cols.empty() && std::all_of(cols.begin(), cols.end(), [&](const std::string& c) {
                        return startsWith(c, n->id + ".");
                    })) {
                    own.push_back(p);
                }
            }
            if (!own.empty()) {
                rows *= groupSelectivity(own);
            }
            if (!pick || (options_.optimize && rows < pickRows)) {
                pick = n;
                pickRows = rows;
            }
        };
        for (const auto* r : rels) {
            consider(r->left.get());
            consider(r->right.get());
        }
        if (!pick) {
            for (const auto& n : match.graph.nodes) {
                consider(n.get());
            }
        }
        if (!pick) {
            break;
        }
        comps.push_back(startComponent(*pick));
        // Join it right away with a component it has an equality with (e.g. the parameter table
        // of a batch: n.id = $id).
        for (size_t i = 0; i + 1 < comps.size(); i++) {
            if (joinComponents(i, comps.size() - 1, false)) {
                break;
            }
        }
    }
    while (comps.size() > 1) {
        // Equality or range predicates first; cross products last, the smallest pair first.
        bool joined = false;
        for (size_t a = 0; a < comps.size() && !joined; a++) {
            for (size_t b = a + 1; b < comps.size() && !joined; b++) {
                joined = joinComponents(a, b, false);
            }
        }
        if (!joined) {
            std::vector<size_t> bySize(comps.size());
            for (size_t i = 0; i < bySize.size(); i++) {
                bySize[i] = i;
            }
            std::sort(bySize.begin(), bySize.end(),
                [&](size_t x, size_t y) { return comps[x].sub.rows < comps[y].sub.rows; });
            joinComponents(std::min(bySize[0], bySize[1]), std::max(bySize[0], bySize[1]), true);
        }
    }
    auto result = std::move(comps[0].sub);
    if (!lazy) {
        return applyPredicates(std::move(result), pending, true);
    }
    // What the remaining predicates read (subquery inputs included) comes first, then the filter;
    // the columns only later clauses read are fetched for the rows that are left.
    {
        std::set<std::string> forPending;
        for (const auto& p : pending) {
            for (const auto& c : columnsOf(p)) {
                addLiveColumn(c, forPending);
            }
        }
        result = gatherColumns(std::move(result), forPending);
    }
    result = applyPredicates(std::move(result), pending, true);
    if (limitHint) {
        // Everything above this point of the plan keeps rows one to one.
        result = firstRows(std::move(result), *limitHint);
    }
    result = gatherColumns(std::move(result), *live);
    return prune(std::move(result), *live);
}

bool QueryPlanner::lookupByPrimaryKey(std::vector<Component>& comps, const BoundMatch& match,
    std::vector<ExprPtr>& pending, const NodeVariable* only, bool lazy) {
    // tstorage hook (TK-04): per table: a WITHOUT OVERLAPS key has one row per version.
    const auto allVersionsOf = [&](const std::vector<table_id_t>& tables) {
        std::vector<bool> all;
        for (auto t : tables) {
            all.push_back(catalog().getTable(t).temporal.withoutOverlaps);
        }
        return all;
    };
    for (const auto& n : match.graph.nodes) {
        if (only && n.get() != only) {
            continue;
        }
        bool bound = std::any_of(comps.begin(), comps.end(),
            [&](const Component& c) { return c.nodes.count(n.get()); });
        if (bound || n->tables.empty()) {
            continue;
        }
        const auto& table = catalog().getTable(n->tables[0]);
        // Every table of the variable must be keyed by the same property.
        const auto keyedByAll = [&](const auto& prop) {
            for (size_t t = 0; t < n->tables.size(); t++) {
                if (prop.mixedTypes || prop.perTable[t] != catalog().getTable(n->tables[t]).primaryKey) {
                    return false;
                }
            }
            return true;
        };
        for (size_t i = 0; i < pending.size(); i++) {
            const auto& p = pending[i];
            if (p->kind != ExprKind::COMPARISON || p->cmp != CmpOp::EQ) {
                continue;
            }
            for (int side = 0; side < 2; side++) {
                const auto& col = p->children[side];
                const auto& key = p->children[1 - side];
                if (col->kind != ExprKind::COLUMN) {
                    continue;
                }
                const auto* prop = n->findProperty(col->name);
                if (!prop || !keyedByAll(*prop) || key->type != col->type) {
                    continue;
                }
                auto keyCols = columnsOf(key);
                int target = -1;
                for (size_t c = 0; c < comps.size() && target < 0; c++) {
                    if (lazy ? allAvailable(comps[c].sub.schema(), keyCols) : hasAll(comps[c].sub.schema(), keyCols)) {
                        target = static_cast<int>(c);
                    }
                }
                if (target < 0 && !keyCols.empty()) {
                    continue;
                }
                if (target < 0) {
                    comps.push_back(Component{start(), {}});
                    target = static_cast<int>(comps.size()) - 1;
                }
                auto& comp = comps[target];
                if (lazy) {
                    comp.sub = ensureColumns(std::move(comp.sub), {key});
                }
                // One row per input row whose key exists: a foreign key finds its row even when many
                // input rows share it, so the size of the table is no bound on the output.
                const auto* keyColumn = stripCasts(key.get());
                const double keyDistinct = keyColumn->kind == ExprKind::COLUMN ? distinctValues(keyColumn->name, comp.sub.rows) : 1.0;
                const auto rows = comp.sub.rows * std::min(1.0, nodeRows(*n) / std::max(1.0, keyDistinct));
                auto pe = processor::physicalExpr(key, comp.sub.schema());
                // tstorage hook (TK-04): a WITHOUT OVERLAPS key has one row per version, ordered by start.
                comp.sub = make(std::make_unique<processor::PrimaryKeyLookup>(std::move(comp.sub.op), pe,
                                    n->tables, n->idColumn(), n->id + "." + table.primaryKeyProperty().name,
                                    allVersionsOf(n->tables)),
                    rows);
                comp.nodes.insert(n.get());
                if (!lazy) {
                    comp.sub = withNodeExtras(std::move(comp.sub), *n);
                }
                pending.erase(pending.begin() + static_cast<long>(i));
                comp.sub = applyPredicates(std::move(comp.sub), pending, false);
                return true;
            }
        }
    }
    return false;
}

bool QueryPlanner::lookupByIndex(std::vector<Component>& comps, const BoundMatch& match,
    std::vector<ExprPtr>& pending, bool lazy) {
    if (!isBatched() || !options_.optimize || !options_.reader || pending.empty()) {
        return false;
    }
    for (const auto& n : match.graph.nodes) {
        if (n->tables.size() != 1 || std::any_of(comps.begin(), comps.end(),
                                         [&](const Component& c) { return c.nodes.count(n.get()) > 0; })) {
            continue;
        }
        const auto& table = catalog().getTable(n->tables[0]);
        for (auto& comp : comps) {
            // Keys: constants and the batch's parameter columns this component has (n.p = $k, $k + 1 ...).
            bool readsParameter = false;
            std::function<bool(const Expr&)> keyOk = [&](const Expr& e) -> bool {
                switch (e.kind) {
                case ExprKind::LITERAL: return true;
                case ExprKind::COLUMN:
                    return options_.parameterSchema.indexOf(e.name) >= 0 &&
                           (lazy ? allAvailable(comp.sub.schema(), {e.name}) : comp.sub.schema().contains(e.name));
                case ExprKind::CAST:
                case ExprKind::FUNCTION:
                    if (e.kind == ExprKind::FUNCTION && (!e.function || (e.function->flags & FN_VOLATILE))) {
                        return false;
                    }
                    for (const auto& c : e.children) {
                        if (!c || !keyOk(*c)) {
                            return false;
                        }
                    }
                    return true;
                default: return false;
                }
            };
            auto choice = chooseIndex(table, n->properties, 0, pending, &keyOk);
            if (!choice) {
                continue;
            }
            std::vector<ExprPtr> keys = choice->equal;
            if (choice->lower) {
                keys.push_back(choice->lower->first);
            }
            if (choice->upper) {
                keys.push_back(choice->upper->first);
            }
            for (const auto& k : keys) {
                readsParameter = readsParameter || !columnsOf(k).empty();
            }
            // Only constant keys: the scan's own index lookup answers them (indexScan). More probes than the
            // table has rows: a scan and a hash join read less.
            const double tableRows = nodeRows(*n);
            if (!readsParameter || comp.sub.rows > std::max(1.0, tableRows)) {
                continue;
            }
            if (lazy) {
                comp.sub = ensureColumns(std::move(comp.sub), keys);
            }
            const auto schema = comp.sub.schema();
            std::vector<processor::ExprPtr> equal;
            for (const auto& e : choice->equal) {
                equal.push_back(processor::physicalExpr(e, schema));
            }
            auto bound = [&](const std::optional<std::pair<ExprPtr, bool>>& b) -> std::optional<processor::IndexLookup::Bound> {
                if (!b) {
                    return std::nullopt;
                }
                return processor::IndexLookup::Bound{processor::physicalExpr(b->first, schema), b->second};
            };
            // Rows per probe as for one parameter set (selectivity of the conjuncts, at least one).
            const double perProbe = std::max(1.0, tableRows * groupSelectivity(choice->used));
            comp.sub = make(std::make_unique<processor::IndexLookup>(std::move(comp.sub.op), n->tables, choice->columns,
                                std::move(equal), bound(choice->lower), bound(choice->upper), n->idColumn(),
                                n->id + ":" + table.name),
                comp.sub.rows * perProbe);
            comp.nodes.insert(n.get());
            if (!lazy) {
                comp.sub = withNodeExtras(std::move(comp.sub), *n);
            }
            dropAnswered(table, *choice, pending);
            comp.sub = applyPredicates(std::move(comp.sub), pending, false);
            return true;
        }
    }
    return false;
}

std::optional<Sub> QueryPlanner::countFromStatistics(const BoundSingleQuery& single) {
    if (!options_.optimize || options_.placement == "GPU" || isBatched() || !options_.reader ||
        !query_.readOnly || single.parts.size() != 1) {
        return std::nullopt;
    }
    const auto& part = single.parts[0];
    const auto& proj = part.projection;
    if (part.reading.size() != 1 || !part.updates.empty() || !proj.aggregating || proj.distinct ||
        !proj.orderBy.empty() || proj.skip || proj.limit || proj.sequenced) {
        return std::nullopt;
    }
    const auto* match = std::get_if<BoundMatch>(&part.reading[0]);
    if (!match || match->optional || match->hint || !match->predicates.empty() ||
        (pushed_.count(match) && !pushed_.at(match).empty())) {
        return std::nullopt;
    }
    for (const auto& item : proj.items) {
        if (!item.expr || item.expr->kind != ExprKind::AGGREGATE || aggKind(*item.expr) != processor::AggKind::COUNT_STAR ||
            item.expr->distinct) {
            return std::nullopt;
        }
    }
    double rows = 0;
    const auto& graph = match->graph;
    if (graph.rels.empty() && graph.nodes.size() == 1) {
        rows = nodeRows(*graph.nodes[0]);
    } else if (graph.rels.size() == 1 && !graph.rels[0]->recursive && graph.rels[0]->left != graph.rels[0]->right) {
        const auto& r = *graph.rels[0];
        auto in = [](const std::vector<table_id_t>& v, table_id_t t) {
            return std::find(v.begin(), v.end(), t) != v.end();
        };
        for (auto c : r.connections) {
            const auto* conn = catalog().findRelTableOfConnection(c)->findConnection(c);
            const double edges = static_cast<double>(reader().numRows(c));
            if (r.direction != Direction::BACKWARD && in(r.left->tables, conn->src) && in(r.right->tables, conn->dst)) {
                rows += edges;
            }
            if (r.direction != Direction::FORWARD && in(r.left->tables, conn->dst) && in(r.right->tables, conn->src)) {
                rows += edges;
            }
        }
    } else {
        return std::nullopt;
    }
    Schema schema;
    std::vector<Value> row;
    for (const auto& item : proj.items) {
        schema.add(item.column, TypeID::INT64);
        row.emplace_back(static_cast<int64_t>(rows));
    }
    auto hostRows = std::make_shared<std::vector<std::vector<Value>>>();
    hostRows->push_back(std::move(row));
    auto sub = make(std::make_unique<processor::HostToDevice>(schema, std::move(hostRows), "count from statistics"), 1);
    plannedTransfer(*sub.op, rowWidth(schema));
    return sub;
}

bool QueryPlanner::aliasByPrimaryKey(std::vector<Component>& comps, const BoundMatch& match, std::vector<ExprPtr>& pending,
    const std::set<const NodeVariable*>& inputNodes, bool lazy) {
    auto primaryKeyOf = [&](const Expr& e) -> const NodeVariable* {
        if (e.kind != ExprKind::COLUMN) {
            return nullptr;
        }
        auto dot = e.name.find('.');
        auto it = dot == std::string::npos ? nodes_.end() : nodes_.find(e.name.substr(0, dot));
        if (it == nodes_.end() || it->second->tables.size() != 1) {
            return nullptr;
        }
        const auto& table = catalog().getTable(it->second->tables[0]);
        const auto* prop = it->second->findProperty(e.name);
        return prop && prop->perTable[0] == table.primaryKey && !table.temporal.withoutOverlaps ? it->second : nullptr;
    };
    for (size_t i = 0; i < pending.size(); i++) {
        const auto& p = pending[i];
        if (p->kind != ExprKind::COMPARISON || p->cmp != CmpOp::EQ) {
            continue;
        }
        const auto* a = primaryKeyOf(*p->children[0]);
        const auto* b = primaryKeyOf(*p->children[1]);
        if (!a || !b || a == b || a->tables[0] != b->tables[0]) {
            continue;
        }
        for (int side = 0; side < 2; side++) {
            const auto* bound = side == 0 ? a : b;
            const auto* fresh = side == 0 ? b : a;
            const bool freshInPattern = std::any_of(match.graph.nodes.begin(), match.graph.nodes.end(),
                [&](const std::shared_ptr<NodeVariable>& n) { return n.get() == fresh; });
            // A node from the input may be NULL (OPTIONAL MATCH), and equality would drop that row.
            if (!freshInPattern || inputNodes.count(bound) ||
                std::any_of(comps.begin(), comps.end(), [&](const Component& c) { return c.nodes.count(fresh) > 0; })) {
                continue;
            }
            for (auto& comp : comps) {
                if (!comp.nodes.count(bound) || !comp.sub.schema().contains(bound->idColumn())) {
                    continue;
                }
                comp.sub = addColumns(std::move(comp.sub),
                    {{processor::columnRef(bound->idColumn(), TypeID::INTERNAL_ID), fresh->idColumn()}});
                if (!lazy) {
                    comp.sub = withNodeExtras(std::move(comp.sub), *fresh);
                }
                comp.nodes.insert(fresh);
                pending.erase(pending.begin() + static_cast<long>(i));
                comp.sub = applyPredicates(std::move(comp.sub), pending, false);
                return true;
            }
        }
    }
    return false;
}

std::string QueryPlanner::hintText(const BoundJoinHint& h) const {
    if (h.node) {
        return "Scan(" + h.node->name + ")";
    }
    if (h.rel) {
        return "Scan(" + h.rel->name + ")";
    }
    std::string s = "JOIN(";
    for (size_t i = 0; i < h.children.size(); i++) {
        s += (i ? "," : "") + hintText(*h.children[i]);
    }
    return s + ")";
}

// ---- PL-20: predicate pushdown ------------------------------------------------------------------

// A conversion that always succeeds: to a floating type from a number, to a wider integer.
static bool castCannotFail(const LogicalType& from, const LogicalType& to) {
    const auto f = from.id(), t = to.id();
    if (from == to) {
        return true;
    }
    if ((t == TypeID::DOUBLE || t == TypeID::FLOAT) && from.isNumeric()) {
        return true;
    }
    return t == TypeID::INT64 && (f == TypeID::INT8 || f == TypeID::INT16 || f == TypeID::INT32 ||
                                     f == TypeID::UINT8 || f == TypeID::UINT16 || f == TypeID::UINT32);
}

// Whether the expression can run earlier or on other rows than where the query has it. Not
// aggregates and subqueries; not volatile functions; and not what may raise an error: a clause
// before it may be there to keep the failing rows away (WITH a WHERE a.x <> 0 WITH a WHERE 1 / a.x > 0).
static bool pushable(const ExprPtr& e) {
    bool ok = true;
    visit(e, [&](const ExprPtr& x) {
        ok = ok && x->kind != ExprKind::AGGREGATE && x->kind != ExprKind::SUBQUERY && x->kind != ExprKind::WINDOW;
        if (x->kind == ExprKind::FUNCTION) {
            ok = ok && !(x->function->flags & (FN_VOLATILE | FN_MAY_THROW));
        } else if (x->kind == ExprKind::CAST) {
            ok = ok && castCannotFail(x->children[0]->type, x->type);
        }
    });
    return ok;
}

// Moves one conjunct, valid after reading clause `reading` of part `part` (-1: at the start of the
// part), to the earliest plain MATCH where its columns exist. Filtering earlier is equivalent: it
// does not cross a LIMIT, SKIP or an update, and a key or carried variable of WITH names the same
// value below it.
bool QueryPlanner::pushConjunct(const BoundSingleQuery& single, ExprPtr conjunct, size_t part, int reading,
    const BoundMatch* origin) {
    if (!pushable(conjunct) || columnsOf(conjunct).empty()) {
        return false;
    }
    // The clause of the query that first binds each variable or plain column.
    auto definedBy = [&](size_t p, size_t r, const std::string& column) {
        auto dot = column.find('.');
        auto var = dot == std::string::npos ? column : column.substr(0, dot);
        const auto& clause = single.parts[p].reading[r];
        // A named path is defined where its pattern is: a predicate on it stays at or after that clause.
        if (auto path = paths_.find(var); path != paths_.end()) {
            const auto* m = std::get_if<BoundMatch>(&clause);
            if (!m) {
                return false;
            }
            const auto inGraph = [&](const std::string& id) {
                return std::any_of(m->graph.nodes.begin(), m->graph.nodes.end(), [&](const auto& n) { return n->id == id; }) ||
                       std::any_of(m->graph.rels.begin(), m->graph.rels.end(), [&](const auto& x) { return x->id == id; });
            };
            return std::any_of(path->second->rels.begin(), path->second->rels.end(), [&](const auto& x) { return inGraph(x->id); }) ||
                   std::any_of(path->second->nodes.begin(), path->second->nodes.end(), [&](const auto& n) { return inGraph(n->id); });
        }
        auto first = [&]() -> std::pair<size_t, size_t> {
            for (size_t i = 0; i < single.parts.size(); i++) {
                for (size_t j = 0; j < single.parts[i].reading.size(); j++) {
                    if (const auto* m = std::get_if<BoundMatch>(&single.parts[i].reading[j])) {
                        for (const auto& n : m->graph.nodes) {
                            if (n->id == var) {
                                return {i, j};
                            }
                        }
                        for (const auto& x : m->graph.rels) {
                            if (x->id == var) {
                                return {i, j};
                            }
                        }
                    }
                }
            }
            return {single.parts.size(), 0};
        };
        if (const auto* u = std::get_if<BoundUnwind>(&clause)) {
            return u->column == column;
        }
        if (const auto* l = std::get_if<BoundLoadFrom>(&clause)) {
            return std::find(l->columns.begin(), l->columns.end(), column) != l->columns.end();
        }
        if (const auto* t = std::get_if<BoundCteRead>(&clause)) {
            return std::find(t->columns.begin(), t->columns.end(), column) != t->columns.end();
        }
        if (const auto* c = std::get_if<BoundCall>(&clause)) {
            for (const auto& [out, col] : c->columns) {
                if (col == column) {
                    return true;
                }
            }
            for (const auto& n : c->nodes) {
                if (n->id == var) {
                    return true;
                }
            }
            return false;
        }
        if (const auto* c = std::get_if<BoundSubqueryCall>(&clause)) {
            return std::any_of(c->outputs.begin(), c->outputs.end(), [&](const BoundSubqueryCall::Output& o) {
                return o.column == column || (o.node && o.node->id == var);
            });
        }
        return first() == std::make_pair(p, r);
    };
    const BoundMatch* target = nullptr;
    size_t p = part;
    int r = reading;
    ExprPtr e = conjunct;
    while (true) {
        auto cols = columnsOf(e);
        if (!single.parts[p].updates.empty()) {
            break;
        }
        bool stop = false;
        for (; r >= 0 && !stop; r--) {
            const auto* m = std::get_if<BoundMatch>(&single.parts[p].reading[static_cast<size_t>(r)]);
            if (m && !m->optional) {
                target = m;
            }
            stop = std::any_of(cols.begin(), cols.end(),
                [&](const std::string& c) { return definedBy(p, static_cast<size_t>(r), c); });
        }
        if (stop || p == 0) {
            break;
        }
        // Through the WITH before this part: its output columns become their expressions.
        const auto& with = single.parts[p - 1].projection;
        // A filter below a window function changes the rows it sees.
        if (with.skip || with.limit || with.sequenced || with.windowed || !single.parts[p - 1].updates.empty()) {
            break;
        }
        bool mapped = true;
        auto next = rewrite(e, [&](const ExprPtr& x) -> ExprPtr {
            if (x->kind != ExprKind::COLUMN) {
                return x;
            }
            for (const auto& item : with.items) {
                if (item.node || item.rel) {
                    const auto id = item.node ? item.node->id : item.rel->id;
                    if (x->name == id || startsWith(x->name, id + ".")) {
                        return x;
                    }
                } else if (item.column == x->name) {
                    if (!pushable(item.expr)) {
                        mapped = false;
                    }
                    return item.expr;
                }
            }
            mapped = false;
            return x;
        });
        if (!mapped) {
            break;
        }
        e = std::move(next);
        p--;
        r = static_cast<int>(single.parts[p].reading.size()) - 1;
    }
    if (!target || target == origin) {
        return false;
    }
    // The target's plan sees the conjunct over its own columns.
    pushed_[target].push_back(e);
    moved_.insert(conjunct.get());
    return true;
}

void QueryPlanner::pushDownPredicates(const BoundSingleQuery& single) {
    for (size_t p = 0; p < single.parts.size(); p++) {
        const auto& part = single.parts[p];
        for (size_t r = 0; r < part.reading.size(); r++) {
            const auto* m = std::get_if<BoundMatch>(&part.reading[r]);
            if (m && !m->optional) {
                for (const auto& c : m->predicates) {
                    pushConjunct(single, c, p, static_cast<int>(r), m);
                }
            }
        }
        if (p + 1 < single.parts.size()) {
            for (const auto& w : part.projection.where) {
                // Over the outputs of this part: map through its own WITH first.
                const auto& with = part.projection;
                if (with.skip || with.limit || with.windowed || !part.updates.empty()) {
                    continue;
                }
                bool mapped = pushable(w);
                auto e = rewrite(w, [&](const ExprPtr& x) -> ExprPtr {
                    if (x->kind != ExprKind::COLUMN) {
                        return x;
                    }
                    for (const auto& item : with.items) {
                        if (item.node || item.rel) {
                            const auto id = item.node ? item.node->id : item.rel->id;
                            if (x->name == id || startsWith(x->name, id + ".")) {
                                return x;
                            }
                        } else if (item.column == x->name) {
                            mapped = mapped && pushable(item.expr);
                            return item.expr;
                        }
                    }
                    mapped = false;
                    return x;
                });
                if (mapped && pushConjunct(single, e, p, static_cast<int>(part.reading.size()) - 1, nullptr)) {
                    moved_.insert(w.get());
                }
            }
        }
    }
}

// ---- PL-21: late materialization, column pruning -------------------------------------------------

void QueryPlanner::addLiveNode(const NodeVariable& n, std::set<std::string>& live) const {
    live.insert(n.idColumn());
    for (const auto& p : n.properties) {
        live.insert(p.column);
    }
    if (n.label) {
        live.insert(n.labelColumn());
    }
}

void QueryPlanner::addLiveRel(const RelVariable& r, std::set<std::string>& live) const {
    live.insert(r.idColumn());
    for (const auto& p : r.properties) {
        live.insert(p.column);
    }
    if (r.label) {
        live.insert(r.labelColumn());
    }
    if (r.recursive) {
        for (const auto& c : {r.lengthColumn(), r.costColumn(), r.nodesColumn(), r.relsColumn()}) {
            live.insert(c);
        }
    }
}

void QueryPlanner::addLiveColumn(const std::string& c, std::set<std::string>& live) const {
    if (!live.insert(c).second) {
        return;
    }
    for (const auto& sq : query_.subqueries) {
        if (sq.column == c) {
            for (const auto& n : sq.correlated) {
                live.insert(n->idColumn());
            }
            for (const auto& p : subqueryReads(sq)) {
                addLiveExpr(p, live);
            }
            return;
        }
    }
    if (auto it = paths_.find(c); it != paths_.end()) {
        for (const auto& n : it->second->nodes) {
            addLiveNode(*n, live);
        }
        for (const auto& r : it->second->rels) {
            addLiveRel(*r, live);
        }
        return;
    }
    auto dot = c.find('.');
    auto var = dot == std::string::npos ? c : c.substr(0, dot);
    if (auto it = nodes_.find(var); it != nodes_.end()) {
        live.insert(it->second->idColumn());
        if (c == var) {
            addLiveNode(*it->second, live);
        }
    } else if (auto r = rels_.find(var); r != rels_.end()) {
        live.insert(r->second->idColumn());
        if (c == var || r->second->recursive) {
            addLiveRel(*r->second, live);
        }
    }
}

void QueryPlanner::addLiveExpr(const ExprPtr& e, std::set<std::string>& live) const {
    if (e) {
        for (const auto& c : columnsOf(prepare(e))) {
            addLiveColumn(c, live);
        }
    }
}

std::set<std::string> QueryPlanner::liveAfter(const BoundSingleQuery& single, size_t part, size_t reading) const {
    std::set<std::string> live;
    const auto& q = single.parts[part];
    for (size_t i = reading + 1; i < q.reading.size(); i++) {
        if (const auto* m = std::get_if<BoundMatch>(&q.reading[i])) {
            for (const auto& n : m->graph.nodes) {
                live.insert(n->idColumn());
            }
            for (const auto& r : m->graph.rels) {
                if (r->recursive && r->recursive->temporal) {
                    for (const auto& param : r->recursive->temporal->params) {
                        addLiveExpr(param.expr, live);
                    }
                }
            }
            for (const auto& p : m->predicates) {
                if (!moved_.count(p.get())) {
                    addLiveExpr(p, live);
                }
            }
            if (auto it = pushed_.find(m); it != pushed_.end()) {
                for (const auto& p : it->second) {
                    addLiveExpr(p, live);
                }
            }
        } else if (const auto* u = std::get_if<BoundUnwind>(&q.reading[i])) {
            addLiveExpr(u->list, live);
        } else if (const auto* c = std::get_if<BoundCall>(&q.reading[i])) {
            for (const auto& p : c->predicates) {
                addLiveExpr(p, live);
            }
        } else if (const auto* l = std::get_if<BoundLoadFrom>(&q.reading[i])) {
            for (const auto& p : l->predicates) {
                addLiveExpr(p, live);
            }
        } else if (const auto* t = std::get_if<BoundCteRead>(&q.reading[i])) {
            for (const auto& p : t->predicates) {
                addLiveExpr(p, live);
            }
        } else if (const auto* s = std::get_if<BoundSubqueryCall>(&q.reading[i])) {
            for (const auto& n : s->subquery->correlated) {
                live.insert(n->idColumn());
            }
            std::vector<ExprPtr> reads;
            bodyExprs(s->subquery->body, reads);
            for (const auto& e : reads) {
                addLiveExpr(e, live);
            }
        }
    }
    const auto& proj = q.projection;
    // PL-26: keys that depend on a grouped variable are fetched after the aggregation.
    const auto determined = proj.aggregating ? determinedVariables(proj) : std::set<std::string>{};
    for (const auto& var : determined) {
        if (auto it = nodes_.find(var); it != nodes_.end()) {
            live.insert(it->second->idColumn());
        } else {
            live.insert(rels_.at(var)->idColumn());
        }
    }
    for (const auto& item : proj.items) {
        if (item.node) {
            if (!determined.count(item.node->id)) {
                addLiveNode(*item.node, live);
            }
        } else if (item.rel) {
            if (!determined.count(item.rel->id)) {
                addLiveRel(*item.rel, live);
            }
        } else if (!dependsOnlyOn(item.expr, determined)) {
            addLiveExpr(item.expr, live);
        }
    }
    for (const auto& k : proj.orderBy) {
        addLiveExpr(k.expr, live);
    }
    for (const auto& w : proj.where) {
        if (!moved_.count(w.get())) {
            addLiveExpr(w, live);
        }
    }
    return live;
}

bool QueryPlanner::available(const Schema& s, const std::string& c) const {
    if (s.contains(c)) {
        return true;
    }
    auto dot = c.find('.');
    if (dot == std::string::npos) {
        // RL-01, RL-02: a body that needs nothing of the rows can run at any point, so its conjuncts apply
        // as early as other filters.
        for (const auto& sq : query_.subqueries) {
            if (sq.column == c) {
                return !sq.body.singles.empty() && !sq.correlatedBody && !(isBatched() && sq.body.readsParameters) &&
                       (!sq.lhs || allAvailable(s, columnsOf(prepare(sq.lhs))));
            }
        }
        return false;
    }
    auto var = c.substr(0, dot);
    if (auto it = nodes_.find(var); it != nodes_.end()) {
        return s.contains(it->second->idColumn()) && it->second->findProperty(c);
    }
    if (auto it = rels_.find(var); it != rels_.end()) {
        return !it->second->recursive && s.contains(it->second->idColumn()) && it->second->findProperty(c);
    }
    return false;
}

bool QueryPlanner::allAvailable(const Schema& s, const std::set<std::string>& cols) const {
    return std::all_of(cols.begin(), cols.end(), [&](const std::string& c) { return available(s, c); });
}

Sub QueryPlanner::gatherColumns(Sub sub, const std::set<std::string>& wanted) {
    // One GatherProperties per variable, with every column of it that is missing.
    std::map<std::string, std::vector<processor::ScanColumn>> perVar;
    for (const auto& c : wanted) {
        if (sub.schema().contains(c)) {
            continue;
        }
        auto dot = c.find('.');
        if (dot == std::string::npos) {
            continue;
        }
        auto var = c.substr(0, dot);
        const PropertyColumn* prop = nullptr;
        if (auto it = nodes_.find(var); it != nodes_.end() && sub.schema().contains(it->second->idColumn())) {
            prop = it->second->findProperty(c);
        } else if (auto r = rels_.find(var); r != rels_.end() && !r->second->recursive &&
                                             sub.schema().contains(r->second->idColumn())) {
            prop = r->second->findProperty(c);
        }
        if (prop) {
            perVar[var].push_back({prop->column, prop->type, prop->perTable});
        }
    }
    for (auto& [var, cols] : perVar) {
        auto rows = sub.rows;
        auto node = nodes_.find(var);
        const auto& tables = node != nodes_.end() ? node->second->tables : rels_.at(var)->connections;
        const auto& idColumn = node != nodes_.end() ? node->second->idColumn() : rels_.at(var)->idColumn();
        auto cold = coldBytes(tables, cols, rows, false);
        sub = make(std::make_unique<processor::GatherProperties>(std::move(sub.op), idColumn, tables, std::move(cols)),
            rows);
        plannedTransfer(*sub.op, cold);
    }
    return sub;
}

Sub QueryPlanner::prune(Sub sub, const std::set<std::string>& needed) {
    std::vector<std::string> keep;
    for (const auto& n : sub.schema().names) {
        if (needed.count(n) || n == BATCH_COLUMN || startsWith(n, "$") || isCarried(n)) {
            keep.push_back(n);
        }
    }
    if (keep.empty()) {
        keep.push_back(sub.schema().names[0]); // rows still count
    }
    if (keep.size() == sub.schema().size()) {
        return sub;
    }
    return keepColumns(std::move(sub), keep);
}

Sub QueryPlanner::firstRows(Sub sub, int64_t skip, int64_t count) {
    return firstRows(std::move(sub), RowWindow{skip, count, {}, {}});
}

Sub QueryPlanner::firstRows(Sub sub, const RowWindow& window) {
    if (window.limit == 0 && !window.parameterized()) { // a parameter is still checked when it runs
        return make(std::make_unique<processor::EmptySource>(sub.schema()), 0);
    }
    auto rows = std::min(std::max(0.0, sub.rows - static_cast<double>(window.skip)), static_cast<double>(window.limit));
    auto limit = std::make_unique<processor::Limit>(std::move(sub.op), window.skip, window.limit, false);
    limit->setParameterBounds(window.skipParameter, window.limitParameter);
    return make(std::move(limit), rows);
}

// OPTIONAL MATCH: the pattern is matched from the distinct values of the variables it shares with
// the rows so far, then left-joined to them.
void QueryPlanner::correlation(const Schema& outer, const std::vector<std::shared_ptr<NodeVariable>>& nodes,
    const std::vector<ExprPtr>& predicates, std::vector<std::string>& keys, std::vector<std::string>& inputCols) {
    auto addInput = [&](const std::string& c) {
        if (std::find(inputCols.begin(), inputCols.end(), c) == inputCols.end()) {
            inputCols.push_back(c);
        }
    };
    auto addNode = [&](const NodeVariable& n) {
        if (outer.contains(n.idColumn()) && std::find(keys.begin(), keys.end(), n.idColumn()) == keys.end()) {
            keys.push_back(n.idColumn());
            for (const auto& c : carriedColumns(outer, n.id)) {
                addInput(c);
            }
        }
    };
    for (const auto& n : nodes) {
        addNode(*n);
    }
    // Outer values the pattern's predicates read (b.ID in OPTIONAL MATCH (c) WHERE c.ID = b.ID):
    // part of the input, and keys unless they belong to a correlated node. A predicate that holds a
    // subquery reads what the subquery reads. Properties of an outer node or rel that are not gathered
    // yet are read through its ID.
    std::set<std::string> seenSubqueries;
    std::function<void(const ExprPtr&)> addPredicate = [&](const ExprPtr& p) {
        for (const auto& c : columnsOf(prepare(p))) {
            auto sq = std::find_if(query_.subqueries.begin(), query_.subqueries.end(),
                [&](const BoundSubquery& q) { return q.column == c; });
            if (sq != query_.subqueries.end()) {
                if (seenSubqueries.insert(c).second) {
                    for (const auto& n : sq->correlated) {
                        addNode(*n);
                    }
                    for (const auto& inner : subqueryReads(*sq)) {
                        addPredicate(inner);
                    }
                }
                continue;
            }
            const auto entity = c.substr(0, c.find('.'));
            const bool throughId = (nodes_.count(entity) || rels_.count(entity)) && outer.contains(entity + "._ID");
            if ((!outer.contains(c) && !throughId) || c == BATCH_COLUMN || startsWith(c, "$")) {
                continue;
            }
            bool ofKeyNode = std::any_of(keys.begin(), keys.end(), [&](const std::string& k) {
                // k = <id>._ID of a node; plain values are keys as well.
                return k.ends_with("._ID") && startsWith(c, k.substr(0, k.size() - 3));
            });
            if (!ofKeyNode && std::find(keys.begin(), keys.end(), c) == keys.end()) {
                // The column's node or rel (if any) is fully carried; plain values are keys themselves.
                if (throughId) {
                    keys.push_back(entity + "._ID");
                    for (const auto& x : carriedColumns(outer, entity)) {
                        addInput(x);
                    }
                } else {
                    keys.push_back(c);
                    addInput(c);
                }
            }
        }
    };
    for (const auto& p : predicates) {
        addPredicate(p);
    }
}

Sub QueryPlanner::planOptionalMatch(Sub current, const BoundMatch& match, const std::set<std::string>* live,
    int64_t limitHint) {
    // PL-24: nothing new to match and nothing to check: the rows stay as they are.
    if (options_.optimize && match.graph.rels.empty() && match.predicates.empty() &&
        std::all_of(match.graph.nodes.begin(), match.graph.nodes.end(),
            [&](const std::shared_ptr<NodeVariable>& n) { return current.schema().contains(n->idColumn()); })) {
        return current;
    }
    // PL-22: the left join keeps every row of its left side at least once.
    if (limitHint >= 0) {
        current = firstRows(std::move(current), 0, limitHint);
    }
    std::vector<std::string> keys;
    std::vector<std::string> inputCols;
    correlation(current.schema(), match.graph.nodes, withTemporalParams(match), keys, inputCols); // temporal hook
    if (keys.empty()) {
        auto right = planMatch(std::nullopt, match, live);
        auto rows = current.rows * std::max(1.0, right.rows);
        return make(std::make_unique<processor::CrossProduct>(std::move(current.op), std::move(right.op), true),
            rows);
    }
    for (const auto& c : parameterColumns(current.schema())) {
        inputCols.push_back(c);
        if (c == BATCH_COLUMN) {
            keys.push_back(c);
        }
    }
    auto rows = current.rows;
    auto shared = std::make_shared<processor::SharedTable>(std::move(current.op));
    shared->source().setEstimatedRows(rows);
    auto left = make(std::make_unique<processor::SharedScan>(shared), rows);
    auto input = make(std::make_unique<processor::SharedScan>(shared), rows);
    input = keepColumns(std::move(input), inputCols);
    input = make(std::make_unique<processor::Distinct>(std::move(input.op)), rows);
    std::set<std::string> rightLive;
    if (live) {
        rightLive = *live;
        rightLive.insert(keys.begin(), keys.end());
    }
    auto right = planMatch(std::move(input), match, live ? &rightLive : nullptr);
    std::vector<std::string> outCols = keys, newCols;
    for (const auto& n : right.schema().names) {
        if (!left.schema().contains(n)) {
            outCols.push_back(n);
            newCols.push_back(n);
        }
    }
    right = keepColumns(std::move(right), outCols);
    auto est = std::max(left.rows, right.rows);
    auto leftJoin = std::make_unique<processor::HashJoin>(processor::JoinType::LEFT, std::move(left.op),
        std::move(right.op), keys, keys, newCols);
    leftJoin->setNullKeysMatch();
    return make(std::move(leftJoin), est);
}

// EXISTS / COUNT subqueries: like OPTIONAL MATCH, from the distinct correlated values; EXISTS is a
// mark join, COUNT an aggregate left-joined back (0 when nothing matched).
Sub QueryPlanner::computeSubquery(Sub sub, const BoundSubquery& sq) {
    switch (sq.kind) {
    case SubqueryKind::VALUE: return computeValue(std::move(sub), sq);
    case SubqueryKind::COLLECT: return computeList(std::move(sub), sq);
    case SubqueryKind::IN: return computeIn(std::move(sub), sq);
    default: break;
    }
    // PL-24: a pattern of only correlated nodes matches once where they are not NULL.
    if (options_.optimize && sq.match.graph.rels.empty() && sq.match.predicates.empty() &&
        !sq.match.graph.nodes.empty() &&
        std::all_of(sq.match.graph.nodes.begin(), sq.match.graph.nodes.end(),
            [&](const std::shared_ptr<NodeVariable>& n) { return sub.schema().contains(n->idColumn()); })) {
        ExprPtr all;
        for (const auto& n : sq.match.graph.nodes) {
            auto one = expr::isNotNull(expr::column(0, TypeID::INTERNAL_ID, n->idColumn()));
            all = all ? expr::andOf(all, one) : one;
        }
        auto value = sq.kind == SubqueryKind::EXISTS
                         ? all
                         : expr::caseWhen({{all, expr::literal(Value(int64_t{1}))}}, expr::literal(Value(int64_t{0})));
        return addColumns(std::move(sub), {{processor::physicalExpr(value, sub.schema()), sq.column}});
    }
    std::vector<std::string> keys, inputCols;
    correlation(sub.schema(), sq.correlated, withTemporalParams(sq.match), keys, inputCols); // temporal hook
    for (const auto& c : parameterColumns(sub.schema())) {
        inputCols.push_back(c);
        if (c == BATCH_COLUMN) {
            keys.push_back(c);
        }
    }
    auto rows = sub.rows;
    // What the pattern's plan must leave: its keys and what COUNT { RETURN DISTINCT ... } counts.
    std::set<std::string> subqueryLive(keys.begin(), keys.end());
    for (const auto& e : sq.distinctItems) {
        addLiveExpr(e, subqueryLive);
    }
    // COUNT { ... RETURN DISTINCT items }: the distinct (keys, items) rows are what is counted.
    auto distinctRows = [&](Sub right) {
        if (sq.distinctItems.empty()) {
            return right;
        }
        std::vector<ExprPtr> prepared;
        for (const auto& e : sq.distinctItems) {
            prepared.push_back(prepare(e));
        }
        right = ensureColumns(std::move(right), prepared);
        std::vector<std::pair<ExprPtr, std::string>> items;
        for (const auto& k : keys) {
            items.emplace_back(expr::column(0, right.schema().types[right.schema().require(k)], k), k);
        }
        for (const auto& e : prepared) {
            items.emplace_back(e, "_dist" + std::to_string(nextTemp_++));
        }
        auto r = right.rows;
        right = project(std::move(right), items);
        return make(std::make_unique<processor::Distinct>(std::move(right.op)), r);
    };
    if (keys.empty()) {
        // Uncorrelated: one count for all rows.
        auto right = distinctRows(planMatch(std::nullopt, sq.match, lazy_ ? &subqueryLive : nullptr));
        auto cnt = "_cnt" + std::to_string(nextTemp_++);
        right = make(std::make_unique<processor::HashAggregate>(std::move(right.op),
                         std::vector<std::string>{},
                         std::vector<processor::AggregateSpec>{
                             {processor::AggKind::COUNT_STAR, "", false, cnt, TypeID::INT64}}),
            1);
        auto joined = make(std::make_unique<processor::CrossProduct>(std::move(sub.op), std::move(right.op)), rows);
        auto c = expr::column(0, TypeID::INT64, cnt);
        auto value = sq.kind == SubqueryKind::EXISTS
                         ? expr::comparison(CmpOp::GT, c, expr::literal(Value(int64_t{0})))
                         : c;
        auto names = joined.schema().names;
        std::vector<std::pair<ExprPtr, std::string>> items;
        for (const auto& n : names) {
            if (n != cnt) {
                items.emplace_back(expr::column(0, joined.schema().types[joined.schema().require(n)], n), n);
            }
        }
        items.emplace_back(value, sq.column);
        return project(std::move(joined), items);
    }
    auto shared = std::make_shared<processor::SharedTable>(std::move(sub.op));
    shared->source().setEstimatedRows(rows);
    auto left = make(std::make_unique<processor::SharedScan>(shared), rows);
    auto input = make(std::make_unique<processor::SharedScan>(shared), rows);
    input = keepColumns(std::move(input), inputCols);
    input = make(std::make_unique<processor::Distinct>(std::move(input.op)), rows);
    auto right = planMatch(std::move(input), sq.match, lazy_ ? &subqueryLive : nullptr);
    if (sq.kind == SubqueryKind::EXISTS) {
        right = keepColumns(std::move(right), keys);
        auto mark = std::make_unique<processor::HashJoin>(processor::JoinType::MARK, std::move(left.op),
            std::move(right.op), keys, keys, std::vector<std::string>{}, sq.column);
        mark->setNullKeysMatch();
        return make(std::move(mark), rows);
    }
    right = distinctRows(std::move(right));
    auto cnt = "_cnt" + std::to_string(nextTemp_++);
    auto agg = make(std::make_unique<processor::HashAggregate>(std::move(right.op), keys,
                        std::vector<processor::AggregateSpec>{
                            {processor::AggKind::COUNT_STAR, "", false, cnt, TypeID::INT64}}),
        rows);
    auto countJoin = std::make_unique<processor::HashJoin>(processor::JoinType::LEFT, std::move(left.op),
        std::move(agg.op), keys, keys, std::vector<std::string>{cnt});
    countJoin->setNullKeysMatch();
    auto joined = make(std::move(countJoin), rows);
    std::vector<std::pair<ExprPtr, std::string>> items;
    for (const auto& n : joined.schema().names) {
        if (n != cnt) {
            items.emplace_back(expr::column(0, joined.schema().types[joined.schema().require(n)], n), n);
        }
    }
    items.emplace_back(expr::function("COALESCE", {expr::column(0, TypeID::INT64, cnt),
                                                      expr::literal(Value(int64_t{0}))}),
        sq.column);
    return project(std::move(joined), items);
}

// ---- RL-01..RL-03: VALUE, COLLECT, IN COLLECT, CTEs --------------------------------------------

Sub QueryPlanner::planBodyQuery(const BoundBody& body) {
    std::vector<OperatorPtr> roots;
    std::vector<double> rows;
    double total = 0;
    for (const auto& single : body.singles) {
        std::optional<Sub> input;
        if (correlated_) {
            input = domainScan();
        }
        auto s = planSingle(single, std::move(input));
        total += s.rows;
        rows.push_back(s.rows);
        roots.push_back(std::move(s.op));
    }
    if (roots.size() == 1) {
        return make(std::move(roots[0]), total);
    }
    std::vector<Sub> subs;
    for (size_t i = 0; i < roots.size(); i++) {
        subs.push_back(Sub{std::move(roots[i]), rows[i]});
    }
    return combineSingles(std::move(subs), body.unionAll, body.setOps);
}

// The body over the outer rows it needs: uncorrelated, once; correlated, from their distinct values.
QueryPlanner::BodyPlan QueryPlanner::planBody(Sub sub, const BoundSubquery& sq) {
    BodyPlan plan;
    plan.value = sq.body.singles[0].parts.back().projection.items[0].column;
    std::vector<std::string> inputCols;
    if (sq.correlatedBody) {
        std::vector<ExprPtr> reads;
        bodyExprs(sq.body, reads);
        correlation(sub.schema(), sq.correlated, reads, plan.keys, inputCols);
    }
    const bool readsBatch = isBatched() && sq.body.readsParameters;
    if (readsBatch) {
        for (const auto& c : parameterColumns(sub.schema())) {
            if (std::find(inputCols.begin(), inputCols.end(), c) == inputCols.end()) {
                inputCols.push_back(c);
            }
            if (c == BATCH_COLUMN && std::find(plan.keys.begin(), plan.keys.end(), c) == plan.keys.end()) {
                plan.keys.push_back(c);
            }
        }
    }
    // A key that is a list or struct can be neither hashed nor sorted: every outer row is its own value.
    const bool nestedKey = std::any_of(plan.keys.begin(), plan.keys.end(), [&](const std::string& k) {
        return sub.schema().types[sub.schema().require(k)].isNested();
    });
    if (nestedKey) {
        auto rowColumn = "_row" + std::to_string(nextTemp_++);
        auto next = std::make_shared<int64_t>(0);
        sub = addColumns(std::move(sub),
            {{processor::functionExpr(rowColumn, TypeID::INT64,
                  [next](const Chunk& chunk, processor::ExecContext& ctx) {
                      (void)ctx;
                      auto column = gpu::int64Sequence(*next, chunk.numRows());
                      *next += chunk.numRows();
                      return column;
                  }),
                rowColumn}});
        plan.keys = {rowColumn};
        inputCols.push_back(rowColumn);
    }
    BodyScope scope(*this);
    if (plan.keys.empty()) {
        unbatched_ = true;
        plan.left = std::move(sub);
        plan.rows = planBodyQuery(sq.body);
        return plan;
    }
    const auto rows = sub.rows;
    auto shared = std::make_shared<processor::SharedTable>(std::move(sub.op));
    shared->source().setEstimatedRows(rows);
    plan.left = make(std::make_unique<processor::SharedScan>(shared), rows);
    auto input = make(std::make_unique<processor::SharedScan>(shared), rows);
    input = keepColumns(std::move(input), inputCols);
    input = make(std::make_unique<processor::Distinct>(std::move(input.op)), rows);
    correlated_ = Correlation{plan.keys, inputCols, std::make_shared<processor::SharedTable>(std::move(input.op)), rows};
    unbatched_ = unbatched_ || !readsBatch;
    plan.rows = planBodyQuery(sq.body);
    return plan;
}

Sub QueryPlanner::computeValue(Sub sub, const BoundSubquery& sq) {
    auto plan = planBody(std::move(sub), sq);
    auto rows = std::move(plan.rows);
    const auto estimate = plan.left.rows;
    // More than one row for an outer value is an error, unless the query cannot give that.
    if (!bodyGivesOneRow(sq.body)) {
        if (plan.keys.empty()) {
            rows = make(std::make_unique<processor::Limit>(std::move(rows.op), 0, 2, false), std::min(rows.rows, 2.0));
            rows = make(std::make_unique<processor::SingleRowCheck>(std::move(rows.op)), std::min(rows.rows, 1.0));
        } else {
            const auto cnt = "_cnt" + std::to_string(nextTemp_++);
            const auto n = rows.rows;
            auto shared = std::make_shared<processor::SharedTable>(std::move(rows.op));
            shared->source().setEstimatedRows(n);
            auto data = make(std::make_unique<processor::SharedScan>(shared), n);
            auto scan = make(std::make_unique<processor::SharedScan>(shared), n);
            auto counts = make(std::make_unique<processor::HashAggregate>(std::move(scan.op), plan.keys,
                                   std::vector<processor::AggregateSpec>{
                                       {processor::AggKind::COUNT_STAR, "", false, cnt, TypeID::INT64}}),
                n);
            rows = make(std::make_unique<processor::SingleRowCheck>(std::move(data.op), std::move(counts.op), cnt), n);
        }
    }
    std::vector<std::pair<ExprPtr, std::string>> items;
    for (const auto& k : plan.keys) {
        items.emplace_back(expr::column(0, rows.schema().types[rows.schema().require(k)], k), k);
    }
    items.emplace_back(expr::column(0, rows.schema().types[rows.schema().require(plan.value)], plan.value), sq.column);
    rows = project(std::move(rows), items);
    if (plan.keys.empty()) {
        return make(std::make_unique<processor::CrossProduct>(std::move(plan.left.op), std::move(rows.op), true), estimate);
    }
    auto join = std::make_unique<processor::HashJoin>(processor::JoinType::LEFT, std::move(plan.left.op),
        std::move(rows.op), plan.keys, plan.keys, std::vector<std::string>{sq.column});
    join->setNullKeysMatch();
    return make(std::move(join), estimate);
}

Sub QueryPlanner::computeList(Sub sub, const BoundSubquery& sq) {
    auto plan = planBody(std::move(sub), sq);
    const auto estimate = plan.left.rows;
    const auto& valueType = plan.rows.schema().types[plan.rows.schema().require(plan.value)];
    auto list = "_list" + std::to_string(nextTemp_++);
    processor::AggregateSpec spec;
    spec.kind = processor::AggKind::CUSTOM;
    spec.input = plan.value;
    spec.output = list;
    spec.aggregate = expr::aggregate("__COLLECT_ALL", {expr::column(0, valueType, plan.value)}, false);
    spec.type = spec.aggregate->type;
    const auto listType = spec.type;
    auto lists = make(std::make_unique<processor::HashAggregate>(std::move(plan.rows.op), plan.keys,
                          std::vector<processor::AggregateSpec>{spec}),
        plan.keys.empty() ? 1 : estimate);
    Sub joined;
    if (plan.keys.empty()) {
        joined = make(std::make_unique<processor::CrossProduct>(std::move(plan.left.op), std::move(lists.op)), estimate);
    } else {
        auto join = std::make_unique<processor::HashJoin>(processor::JoinType::LEFT, std::move(plan.left.op),
            std::move(lists.op), plan.keys, plan.keys, std::vector<std::string>{list});
        join->setNullKeysMatch();
        joined = make(std::move(join), estimate);
    }
    // No rows: an empty list.
    std::vector<std::pair<ExprPtr, std::string>> items;
    for (const auto& n : joined.schema().names) {
        if (n != list) {
            items.emplace_back(expr::column(0, joined.schema().types[joined.schema().require(n)], n), n);
        }
    }
    items.emplace_back(expr::function("COALESCE", {expr::column(0, listType, list),
                                                      expr::castIfNeeded(expr::list({}), listType)}),
        sq.column);
    return project(std::move(joined), items);
}

std::string QueryPlanner::inValueColumn(Sub& sub, const BoundSubquery& sq) {
    auto lhs = prepare(sq.lhs);
    sub = ensureColumns(std::move(sub), {lhs});
    if (lhs->kind == ExprKind::COLUMN) {
        return lhs->name;
    }
    auto name = "_inx" + std::to_string(nextTemp_++);
    sub = addColumns(std::move(sub), {{processor::physicalExpr(lhs, sub.schema()), name}});
    return name;
}

Sub QueryPlanner::withSetSizes(BodyPlan& plan, Sub rowsOfSet, const std::string& n, const std::string& nn) {
    const auto estimate = plan.left.rows;
    auto counts = make(std::make_unique<processor::HashAggregate>(std::move(rowsOfSet.op), plan.keys,
                           std::vector<processor::AggregateSpec>{
                               {processor::AggKind::COUNT_STAR, "", false, n, TypeID::INT64},
                               {processor::AggKind::COUNT, plan.value, false, nn, TypeID::INT64}}),
        plan.keys.empty() ? 1 : estimate);
    if (plan.keys.empty()) {
        return make(std::make_unique<processor::CrossProduct>(std::move(plan.left.op), std::move(counts.op)), estimate);
    }
    auto join = std::make_unique<processor::HashJoin>(processor::JoinType::LEFT, std::move(plan.left.op),
        std::move(counts.op), plan.keys, plan.keys, std::vector<std::string>{n, nn});
    join->setNullKeysMatch();
    return make(std::move(join), estimate);
}

const BoundSubquery* QueryPlanner::inConjunct(const ExprPtr& p, bool& negated, const Schema& schema) const {
    const Expr* e = p.get();
    negated = e->kind == ExprKind::NOT;
    if (negated) {
        e = e->children[0].get();
    }
    if (e->kind != ExprKind::COLUMN || schema.contains(e->name)) {
        return nullptr;
    }
    for (const auto& sq : query_.subqueries) {
        if (sq.kind == SubqueryKind::IN && sq.column == e->name) {
            return &sq;
        }
    }
    return nullptr;
}

Sub QueryPlanner::filterIn(Sub sub, const BoundSubquery& sq, bool negated) {
    const auto names = sub.schema().names;
    auto x = inValueColumn(sub, sq);
    auto plan = planBody(std::move(sub), sq);
    const auto estimate = plan.left.rows;
    const auto& valueType = plan.rows.schema().types[plan.rows.schema().require(plan.value)];
    auto probeKeys = plan.keys, buildKeys = plan.keys;
    probeKeys.push_back(x);
    buildKeys.push_back(plan.value);
    auto nonNull = [&](Sub rows) {
        auto pe = processor::physicalExpr(expr::isNotNull(expr::column(0, valueType, plan.value)), rows.schema());
        const auto r = rows.rows;
        return make(std::make_unique<processor::Filter>(std::move(rows.op), pe), r);
    };
    if (!negated) {
        // TRUE is the only answer that keeps a row: only a member can give it.
        auto members = plan.keys.empty() ? std::move(plan.rows) : nonNull(std::move(plan.rows));
        auto join = std::make_unique<processor::HashJoin>(processor::JoinType::SEMI, std::move(plan.left.op),
            std::move(members.op), probeKeys, buildKeys, std::vector<std::string>{});
        if (!plan.keys.empty()) {
            join->setNullKeysMatch(); // the keys'; the values have no NULL left to match x's
        }
        return keepColumns(make(std::move(join), estimate * 0.5), names);
    }
    // NOT IN keeps a row when the set is empty, or x is not NULL, not in the set, and the set has no NULL.
    const auto n = "_inn" + std::to_string(nextTemp_++), nn = "_inn" + std::to_string(nextTemp_++);
    const auto setRows = plan.rows.rows;
    auto shared = std::make_shared<processor::SharedTable>(std::move(plan.rows.op));
    shared->source().setEstimatedRows(setRows);
    auto forCounts = make(std::make_unique<processor::SharedScan>(shared), setRows);
    auto forMembers = make(std::make_unique<processor::SharedScan>(shared), setRows);
    auto left = withSetSizes(plan, std::move(forCounts), n, nn);
    auto nColumn = expr::column(0, TypeID::INT64, n);
    auto xColumn = expr::column(0, left.schema().types[left.schema().require(x)], x);
    auto possible = expr::orOf(expr::orOf(expr::isNull(nColumn),
                                   expr::comparison(CmpOp::EQ, nColumn, expr::literal(Value(int64_t{0})))),
        expr::andOf(expr::comparison(CmpOp::EQ, nColumn, expr::column(0, TypeID::INT64, nn)), expr::isNotNull(xColumn)));
    left = filter(std::move(left), possible);
    auto join = std::make_unique<processor::HashJoin>(processor::JoinType::ANTI, std::move(left.op),
        std::move(nonNull(std::move(forMembers)).op), probeKeys, buildKeys, std::vector<std::string>{});
    if (!plan.keys.empty()) {
        join->setNullKeysMatch();
    }
    return keepColumns(make(std::move(join), estimate * 0.5), names);
}

Sub QueryPlanner::computeIn(Sub sub, const BoundSubquery& sq) {
    auto x = inValueColumn(sub, sq);
    auto plan = planBody(std::move(sub), sq);
    const auto estimate = plan.left.rows;
    const auto& valueType = plan.rows.schema().types[plan.rows.schema().require(plan.value)];
    auto probeKeys = plan.keys, buildKeys = plan.keys;
    probeKeys.push_back(x);
    buildKeys.push_back(plan.value);
    const auto n = "_inn" + std::to_string(nextTemp_++), nn = "_inn" + std::to_string(nextTemp_++);
    const auto mark = "_inm" + std::to_string(nextTemp_++);
    const auto setRows = plan.rows.rows;
    auto shared = std::make_shared<processor::SharedTable>(std::move(plan.rows.op));
    shared->source().setEstimatedRows(setRows);
    auto forCounts = make(std::make_unique<processor::SharedScan>(shared), setRows);
    auto forMembers = make(std::make_unique<processor::SharedScan>(shared), setRows);
    auto left = withSetSizes(plan, std::move(forCounts), n, nn);
    auto members = filter(std::move(forMembers), expr::isNotNull(expr::column(0, valueType, plan.value)));
    auto markJoin = std::make_unique<processor::HashJoin>(processor::JoinType::MARK, std::move(left.op),
        std::move(members.op), probeKeys, buildKeys, std::vector<std::string>{}, mark);
    markJoin->setNullKeysMatch();
    auto marked = make(std::move(markJoin), estimate);
    // Three-valued: an empty set answers FALSE for any x; else a NULL x answers NULL; a member TRUE; a set
    // with a NULL answers NULL for what it does not hold.
    auto nColumn = expr::column(0, TypeID::INT64, n);
    auto nullBool = expr::castIfNeeded(expr::literal(Value::null(TypeID::BOOL)), TypeID::BOOL);
    auto answer = expr::caseWhen(
        {{expr::orOf(expr::isNull(nColumn), expr::comparison(CmpOp::EQ, nColumn, expr::literal(Value(int64_t{0})))),
             expr::literal(Value(false))},
            {expr::isNull(expr::column(0, marked.schema().types[marked.schema().require(x)], x)), nullBool},
            {expr::column(0, TypeID::BOOL, mark), expr::literal(Value(true))},
            {expr::comparison(CmpOp::GT, nColumn, expr::column(0, TypeID::INT64, nn)), nullBool}},
        expr::literal(Value(false)));
    std::vector<std::pair<ExprPtr, std::string>> items;
    for (const auto& name : marked.schema().names) {
        if (name != n && name != nn && name != mark) {
            items.emplace_back(expr::column(0, marked.schema().types[marked.schema().require(name)], name), name);
        }
    }
    items.emplace_back(answer, sq.column);
    return project(std::move(marked), items);
}

void QueryPlanner::inputFromIn(std::optional<Sub>& current, const BoundMatch& match, std::vector<ExprPtr>& pending) {
    if (current || isBatched() || correlated_ || match.optional || match.hint || !match.graph.rels.empty() ||
        match.systemRange || !options_.optimize || !lazy_) {
        return;
    }
    for (auto& p : pending) {
        bool negated = false;
        const auto* sq = inConjunct(p, negated, Schema{});
        if (!sq || negated || sq->correlatedBody) {
            continue;
        }
        // x reads a node of this MATCH and nothing else.
        auto lhs = prepare(sq->lhs);
        auto cols = columnsOf(lhs);
        const bool local = !cols.empty() && std::all_of(cols.begin(), cols.end(), [&](const std::string& c) {
            return std::any_of(match.graph.nodes.begin(), match.graph.nodes.end(),
                [&](const std::shared_ptr<NodeVariable>& n) { return startsWith(c, n->id + "."); });
        });
        if (!local) {
            continue;
        }
        BodyScope scope(*this);
        unbatched_ = true;
        auto rows = planBodyQuery(sq->body);
        const auto& value = sq->body.singles[0].parts.back().projection.items[0].column;
        rows = keepColumns(std::move(rows), {value});
        const auto estimate = rows.rows;
        current = make(std::make_unique<processor::Distinct>(std::move(rows.op)), estimate);
        p = expr::comparison(CmpOp::EQ, lhs, expr::column(0, current->schema().types[0], value));
        return;
    }
}

bool QueryPlanner::canReplaceList(const ExprPtr& p, const std::optional<Sub>& current, const BoundMatch& match,
    const std::vector<ExprPtr>& pending, const std::set<std::string>* live) const {
    if (p->kind != ExprKind::FUNCTION || (p->function->name != "LIST_CONTAINS" && p->function->name != "ARRAY_CONTAINS") ||
        p->children[0]->kind != ExprKind::COLUMN) {
        return false;
    }
    const auto& list = p->children[0]->name;
    if (!oneRowColumns_.count(list) || live->count(list) || !current->schema().contains(list)) {
        return false;
    }
    // y reads a node of this MATCH and nothing else, and nothing else reads the list.
    const auto cols = columnsOf(p->children[1]);
    const bool local = !cols.empty() && std::all_of(cols.begin(), cols.end(), [&](const std::string& c) {
        return std::any_of(match.graph.nodes.begin(), match.graph.nodes.end(),
            [&](const std::shared_ptr<NodeVariable>& n) { return startsWith(c, n->id + "."); });
    });
    return local && std::none_of(pending.begin(), pending.end(), [&](const ExprPtr& q) {
        return q != p && columnsOf(q).count(list);
    });
}

// One row, so the rows that pass the filter are those whose y joins one distinct element: a NULL element, a
// NULL y, an empty list or a NULL list give no row either way.
Sub QueryPlanner::distinctElements(Sub current, const ExprPtr& list, const std::string& element) {
    auto keep = current.schema().names;
    keep.erase(std::find(keep.begin(), keep.end(), list->name));
    keep.push_back(element);
    auto schema = current.schema();
    auto rows = make(std::make_unique<processor::Unwind>(std::move(current.op), processor::physicalExpr(list, schema), element), 1000);
    rows = keepColumns(std::move(rows), keep);
    const auto estimate = rows.rows;
    return make(std::make_unique<processor::Distinct>(std::move(rows.op)), estimate);
}

void QueryPlanner::inputFromList(std::optional<Sub>& current, const BoundMatch& match, std::vector<ExprPtr>& pending,
    const std::set<std::string>* live) {
    if (!current || oneRowColumns_.empty() || !live || !lazy_ || !options_.optimize || isBatched() || correlated_ ||
        match.optional || match.hint || match.systemRange || !match.graph.rels.empty()) {
        return;
    }
    for (auto& p : pending) {
        if (!canReplaceList(p, current, match, pending, live)) {
            continue;
        }
        const auto list = p->children[0];
        const auto value = p->children[1];
        const auto element = "_lv" + std::to_string(nextTemp_++);
        current = distinctElements(std::move(*current), list, element);
        p = expr::comparison(CmpOp::EQ, value, expr::column(0, list->type.childType(), element));
        return;
    }
}

std::optional<Sub> QueryPlanner::matchThenList(std::optional<Sub>& current, const BoundMatch& match,
    const std::set<std::string>* live, const std::optional<RowWindow>& limitHint) {
    if (!current || oneRowColumns_.empty() || !live || !lazy_ || !options_.optimize || isBatched() || correlated_ ||
        match.optional || match.hint || limitHint || match.graph.rels.empty() || pushed_.count(&match)) {
        return std::nullopt;
    }
    for (const auto& r : match.graph.rels) {
        if (r->recursive) {
            return std::nullopt; // its conditions and time clauses may read the rows so far
        }
    }
    std::vector<ExprPtr> predicates;
    for (const auto& q : match.predicates) {
        if (!moved_.count(q.get())) {
            predicates.push_back(q);
        }
    }
    const auto it = std::find_if(predicates.begin(), predicates.end(),
        [&](const ExprPtr& q) { return canReplaceList(q, current, match, predicates, live); });
    if (it == predicates.end()) {
        return std::nullopt;
    }
    // Planned alone, the pattern cannot read the rows so far.
    for (const auto& q : predicates) {
        for (const auto& c : columnsOf(q)) {
            if (q != *it && current->schema().contains(c)) {
                return std::nullopt;
            }
        }
    }
    const auto predicate = *it;
    const auto list = predicate->children[0];
    const auto value = prepare(predicate->children[1]);
    moved_.insert(predicate.get());
    oneRowColumns_.clear();
    auto needed = *live;
    for (const auto& c : columnsOf(value)) {
        needed.insert(c);
    }
    auto rows = planMatch(std::nullopt, match, &needed, std::nullopt);
    rows = ensureColumns(std::move(rows), {value});
    std::string key;
    if (value->kind == ExprKind::COLUMN) {
        key = value->name;
    } else {
        key = "_jk" + std::to_string(nextTemp_++);
        rows = addColumns(std::move(rows), {{processor::physicalExpr(value, rows.schema()), key}});
    }
    const auto element = "_lv" + std::to_string(nextTemp_++);
    auto elements = distinctElements(std::move(*current), list, element);
    current.reset();
    std::vector<std::string> carried;
    for (const auto& n : elements.schema().names) {
        if (n != element) {
            carried.push_back(n);
        }
    }
    const auto estimate = rows.rows * 0.5;
    auto joined = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(rows.op), std::move(elements.op),
                           std::vector<std::string>{key}, std::vector<std::string>{element}, std::move(carried)),
        estimate);
    return prune(std::move(joined), *live);
}

// LIMIT inside a correlated body counts per outer value: a sort by the keys and the query's order, the
// position in the group, a filter on it.
Sub QueryPlanner::limitPerKey(Sub sub, const std::vector<ExprPtr>& orderKeys, const BoundProjection& proj, int64_t skip,
    int64_t limit, const std::string& skipColumn, const std::string& limitColumn) {
    std::vector<processor::SortKey> keys;
    for (const auto& k : correlated_->keys) {
        keys.push_back({k, true});
    }
    std::vector<std::pair<processor::ExprPtr, std::string>> computed;
    for (size_t i = 0; i < orderKeys.size(); i++) {
        const auto& k = orderKeys[i];
        if (k->kind == ExprKind::COLUMN && sub.schema().contains(k->name)) {
            keys.push_back({k->name, proj.orderBy[i].ascending, proj.orderBy[i].nullsLargest});
        } else {
            auto n = "_ok" + std::to_string(nextTemp_++);
            computed.emplace_back(processor::physicalExpr(k, sub.schema()), n);
            keys.push_back({n, proj.orderBy[i].ascending, proj.orderBy[i].nullsLargest});
        }
    }
    if (!computed.empty()) {
        sub = addColumns(std::move(sub), std::move(computed));
    }
    const auto rows = sub.rows;
    sub = make(std::make_unique<processor::OrderBy>(std::move(sub.op), keys, 0, -1, false), rows);
    const auto rank = "_rank" + std::to_string(nextTemp_++);
    sub = make(std::make_unique<processor::GroupRank>(std::move(sub.op), correlated_->keys, rank), rows);
    auto bound = [&](const std::string& column, int64_t constant) -> ExprPtr {
        if (column.empty()) {
            return expr::literal(Value(constant));
        }
        return expr::castIfNeeded(expr::column(0, sub.schema().types[sub.schema().require(column)], column), TypeID::INT64);
    };
    auto rankColumn = expr::column(0, TypeID::INT64, rank);
    auto first = bound(skipColumn, std::max<int64_t>(skip, 0));
    ExprPtr keepRow = expr::comparison(CmpOp::GT, rankColumn, first);
    if (limit >= 0 || !limitColumn.empty()) {
        auto last = expr::function("+", {first, bound(limitColumn, limit)});
        keepRow = expr::andOf(keepRow, expr::comparison(CmpOp::LE, rankColumn, last));
    }
    return make(std::make_unique<processor::Filter>(std::move(sub.op), processor::physicalExpr(keepRow, sub.schema())), rows);
}

Sub QueryPlanner::planCteRead(std::optional<Sub> current, const BoundCteRead& read) {
    const auto& cte = query_.ctes.at(read.cte);
    auto planned = plannedCtes_.find(read.cte);
    if (planned == plannedCtes_.end()) {
        BodyScope scope(*this);
        unbatched_ = !cte.body.readsParameters;
        auto body = planBodyQuery(cte.body);
        PlannedCte p;
        p.rows = body.rows;
        p.table = std::make_shared<processor::SharedTable>(std::move(body.op));
        p.table->source().setEstimatedRows(body.rows);
        planned = plannedCtes_.emplace(read.cte, std::move(p)).first;
    }
    auto scan = make(std::make_unique<processor::SharedScan>(planned->second.table), planned->second.rows);
    // This read's own column names: a CTE may be read many times.
    std::vector<std::pair<ExprPtr, std::string>> columns;
    const auto& first = cte.body.singles[0].parts.back().projection.items;
    for (size_t i = 0; i < first.size(); i++) {
        const auto& name = first[i].column;
        columns.emplace_back(expr::column(0, scan.schema().types[scan.schema().require(name)], name), read.columns[i]);
    }
    const bool perQuery = scan.schema().contains(BATCH_COLUMN);
    if (perQuery) {
        columns.emplace_back(expr::column(0, TypeID::INT64, BATCH_COLUMN), BATCH_COLUMN);
    }
    scan = project(std::move(scan), columns);
    std::vector<ExprPtr> pending;
    for (const auto& p : read.predicates) {
        auto prepared = prepare(p);
        for (auto& conjunct : options_.optimize ? factorOr(prepared) : std::vector<ExprPtr>{prepared}) {
            pending.push_back(std::move(conjunct));
        }
    }
    if (!current) {
        return applyPredicates(std::move(scan), pending, true);
    }
    // Equalities between the rows so far and this read are join keys, as between components of a MATCH.
    std::vector<std::pair<ExprPtr, ExprPtr>> equal; // (rows so far, read)
    std::vector<ExprPtr> rest;
    auto onCurrent = [&](const std::set<std::string>& cols) {
        return !cols.empty() && (lazy_ ? allAvailable(current->schema(), cols) : hasAll(current->schema(), cols)) &&
               std::none_of(cols.begin(), cols.end(), [&](const std::string& c) { return isSubqueryColumn(c); });
    };
    auto onScan = [&](const std::set<std::string>& cols) { return !cols.empty() && hasAll(scan.schema(), cols); };
    for (const auto& p : pending) {
        if (p->kind == ExprKind::COMPARISON && p->cmp == CmpOp::EQ) {
            auto l = columnsOf(p->children[0]), r = columnsOf(p->children[1]);
            if (onCurrent(l) && onScan(r)) {
                equal.emplace_back(p->children[0], p->children[1]);
                continue;
            }
            if (onScan(l) && onCurrent(r)) {
                equal.emplace_back(p->children[1], p->children[0]);
                continue;
            }
        }
        rest.push_back(p);
    }
    pending = std::move(rest);
    std::vector<std::string> keysA, keysB;
    if (perQuery) {
        keysA.push_back(BATCH_COLUMN);
        keysB.push_back(BATCH_COLUMN);
    }
    Sub a = std::move(*current);
    {
        std::vector<ExprPtr> sideA;
        for (const auto& [x, y] : equal) {
            sideA.push_back(x);
        }
        a = ensureColumns(std::move(a), sideA);
    }
    std::vector<std::pair<processor::ExprPtr, std::string>> extraA, extraB;
    auto keyName = [&](const ExprPtr& e, const Sub& s, std::vector<std::pair<processor::ExprPtr, std::string>>& extra) {
        if (e->kind == ExprKind::COLUMN) {
            return e->name;
        }
        auto n = "_jk" + std::to_string(nextTemp_++);
        extra.emplace_back(processor::physicalExpr(e, s.schema()), n);
        return n;
    };
    for (const auto& [x, y] : equal) {
        keysA.push_back(keyName(x, a, extraA));
        keysB.push_back(keyName(y, scan, extraB));
    }
    if (!extraA.empty()) {
        a = addColumns(std::move(a), std::move(extraA));
    }
    if (!extraB.empty()) {
        scan = addColumns(std::move(scan), std::move(extraB));
    }
    Sub joined;
    if (keysA.empty()) {
        // The smaller side is materialized.
        const auto rows = a.rows * scan.rows;
        if (a.rows < scan.rows) {
            joined = make(std::make_unique<processor::CrossProduct>(std::move(scan.op), std::move(a.op)), rows);
        } else {
            joined = make(std::make_unique<processor::CrossProduct>(std::move(a.op), std::move(scan.op)), rows);
        }
    } else {
        // The smaller side builds.
        const auto rows = joinOutputRows(keysA, a.rows, keysB, scan.rows);
        Sub* probe = &a;
        Sub* build = &scan;
        auto* probeKeys = &keysA;
        auto* buildKeys = &keysB;
        if (a.rows < scan.rows) {
            std::swap(probe, build);
            std::swap(probeKeys, buildKeys);
        }
        std::vector<std::string> buildOut;
        for (const auto& n : build->schema().names) {
            if (!probe->schema().contains(n)) {
                buildOut.push_back(n);
            }
        }
        joined = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(probe->op),
                          std::move(build->op), *probeKeys, *buildKeys, buildOut),
            rows);
    }
    return applyPredicates(std::move(joined), pending, true);
}

// ---- UNWIND, CALL -----------------------------------------------------------------------------

Sub QueryPlanner::planUnwind(std::optional<Sub> current, const BoundUnwind& unwind) {
    auto sub = current ? std::move(*current) : start();
    auto list = prepare(unwind.list);
    sub = ensureColumns(std::move(sub), {list});
    auto pe = processor::physicalExpr(list, sub.schema());
    // PL-11: the list's length when it is known at plan time, else a typical one.
    double length = 4;
    auto folded = foldConstants(list);
    if (folded->kind == ExprKind::LITERAL) {
        length = folded->value.isNull() ? 0 : static_cast<double>(folded->value.children().size());
    } else if (folded->kind == ExprKind::LIST) {
        length = static_cast<double>(folded->children.size());
    } else if (auto elements = constantListLength(folded)) {
        length = static_cast<double>(*elements);
    }
    auto rows = sub.rows * length;
    auto out = make(std::make_unique<processor::Unwind>(std::move(sub.op), pe, unwind.column), rows);
    if (unwind.nodeVar) {
        auto id = expr::field(expr::column(0, unwind.elementType, unwind.column), "_ID");
        out = addColumns(std::move(out), {{processor::physicalExpr(id, out.schema()), unwind.nodeVar->idColumn()}});
        // Queries that write read properties right away, not when first needed.
        if (!lazy_ && !unwind.nodeVar->properties.empty()) {
            std::vector<processor::ScanColumn> cols;
            for (const auto& p : unwind.nodeVar->properties) {
                cols.push_back({p.column, p.type, p.perTable});
            }
            const auto r = out.rows;
            out = make(std::make_unique<processor::GatherProperties>(std::move(out.op), unwind.nodeVar->idColumn(),
                           unwind.nodeVar->tables, cols),
                r);
        }
    }
    if (unwind.relVar) {
        auto id = expr::field(expr::column(0, unwind.elementType, unwind.column), "_ID");
        out = addColumns(std::move(out), {{processor::physicalExpr(id, out.schema()), unwind.relVar->idColumn()}});
        out = withRelExtras(std::move(out), *unwind.relVar);
    }
    return out;
}

Sub QueryPlanner::planCall(std::optional<Sub> current, const BoundCall& call) {
    const auto& schema = call.function.schema;
    auto rows = call.function.estimatedRows >= 0 ? call.function.estimatedRows : 100.0;
    // PL-64: rows known on the host enter the pipeline at this boundary.
    if (call.function.perQuery) {
        // aiwork hook: the function answers every parameter set of the batch in one call; its rows carry
        // the set's index, which joins them to the parameter table (or to whatever the query has so far).
        if (!current || !current->schema().contains(BATCH_COLUMN)) {
            throw NotImplementedException("A batched table function needs the batch's parameter table.");
        }
        auto batched = call.function;
        batched.schema = processor::Schema{};
        batched.schema.add(BATCH_COLUMN, TypeID::INT64);
        for (size_t i = 0; i < schema.size(); i++) {
            batched.schema.add(schema.names[i], schema.types[i]);
        }
        const double sets = std::max(1.0, static_cast<double>(options_.batchSize));
        auto fn = make(std::make_unique<processor::TableFunctionCall>(batched), rows * sets);
        std::vector<std::pair<ExprPtr, std::string>> items;
        items.emplace_back(expr::column(0, TypeID::INT64, BATCH_COLUMN), BATCH_COLUMN);
        for (const auto& [out, col] : call.columns) {
            items.emplace_back(expr::column(0, schema.types[schema.require(out)], out), col);
        }
        fn = project(std::move(fn), items);
        for (const auto& n : call.nodes) {
            fn = withNodeExtras(std::move(fn), *n);
        }
        std::vector<std::string> buildOut;
        for (const auto& n : current->schema().names) {
            if (!fn.schema().contains(n)) {
                buildOut.push_back(n);
            }
        }
        const auto joinedRows = current->rows / sets * fn.rows;
        auto sub = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(fn.op),
                            std::move(current->op), std::vector<std::string>{BATCH_COLUMN},
                            std::vector<std::string>{BATCH_COLUMN}, buildOut),
            joinedRows);
        std::vector<ExprPtr> pending;
        for (const auto& p : call.predicates) {
            pending.push_back(prepare(p));
        }
        return applyPredicates(std::move(sub), pending, true);
    }
    auto fn = call.function.hostRows
                  ? make(std::make_unique<processor::HostToDevice>(schema, call.function.hostRows, call.function.name), rows)
                  : make(std::make_unique<processor::TableFunctionCall>(call.function), rows);
    if (call.function.hostRows) {
        plannedTransfer(*fn.op, rows * rowWidth(schema));
    }
    if (call.columns.empty()) {
        // A call for its effect (PROJECT_GRAPH ...): nothing to combine.
        return fn;
    }
    std::vector<std::pair<ExprPtr, std::string>> items;
    for (const auto& [out, col] : call.columns) {
        items.emplace_back(expr::column(0, schema.types[schema.require(out)], out), col);
    }
    fn = project(std::move(fn), items);
    for (const auto& n : call.nodes) {
        fn = withNodeExtras(std::move(fn), *n);
    }
    Sub sub;
    if (current) {
        auto r = current->rows * fn.rows;
        sub = make(std::make_unique<processor::CrossProduct>(std::move(current->op), std::move(fn.op)), r);
    } else {
        sub = std::move(fn);
    }
    std::vector<ExprPtr> pending;
    for (const auto& p : call.predicates) {
        pending.push_back(prepare(p));
    }
    return applyPredicates(std::move(sub), pending, true);
}

// ---- CREATE / SET / DELETE -------------------------------------------------------------------

// CY-31: rows that match the whole pattern keep their matches (joined back on a row number);
// the rest go through MergePattern, which creates what is new.
template <typename PlanSet>
Sub QueryPlanner::planMergePattern(Sub sub, const BoundMerge& merge, const PlanSet& planSet) {
    const auto& pattern = *merge.pattern;
    auto rowColumn = "_mergerow" + std::to_string(nextTemp_++);
    // A row number across chunks: this plan runs once, its input in order.
    auto next = std::make_shared<int64_t>(0);
    sub = addColumns(std::move(sub),
        {{processor::functionExpr(rowColumn, TypeID::INT64,
              [next](const Chunk& chunk, processor::ExecContext&) {
                  cudf::numeric_scalar<int64_t> start(*next, true, gpu::stream());
                  cudf::numeric_scalar<int64_t> one(1, true, gpu::stream());
                  *next += chunk.numRows();
                  return cudf::sequence(chunk.numRows(), start, one, gpu::stream());
              }),
            rowColumn}});
    auto rows = sub.rows;
    auto shared = std::make_shared<processor::SharedTable>(std::move(sub.op));
    shared->source().setEstimatedRows(rows);
    auto left = make(std::make_unique<processor::SharedScan>(shared), rows);
    auto right = planMatch(make(std::make_unique<processor::SharedScan>(shared), rows), pattern.match);
    // What the rows get: the ids of the new variables, NULL without a match.
    std::vector<std::string> newIds;
    for (const auto& n : pattern.nodes) {
        newIds.push_back(n.var->idColumn());
    }
    for (const auto& r : pattern.rels) {
        newIds.push_back(r.var->idColumn());
    }
    std::vector<std::string> kept{rowColumn};
    kept.insert(kept.end(), newIds.begin(), newIds.end());
    right = keepColumns(std::move(right), kept);
    auto joined = make(std::make_unique<processor::HashJoin>(processor::JoinType::LEFT, std::move(left.op),
                           std::move(right.op), std::vector<std::string>{rowColumn},
                           std::vector<std::string>{rowColumn}, newIds),
        rows);
    std::vector<ExprPtr> needed;
    std::vector<processor::MergeNewNode> nodes;
    for (const auto& n : pattern.nodes) {
        for (const auto& [p, v] : n.properties) {
            needed.push_back(prepare(v));
        }
    }
    for (const auto& r : pattern.rels) {
        for (const auto& [p, v] : r.properties) {
            needed.push_back(prepare(v));
        }
    }
    joined = ensureColumns(std::move(joined), needed);
    const auto& schema = joined.schema();
    std::string label;
    for (const auto& n : pattern.nodes) {
        processor::MergeNewNode node;
        node.table = n.table;
        node.idColumn = n.var->idColumn();
        for (const auto& [p, v] : n.properties) {
            node.properties.push_back(p);
            node.values.push_back(processor::physicalExpr(prepare(v), schema));
        }
        label += (label.empty() ? "" : ", ") + n.var->id + ":" + catalog().getTable(n.table).name;
        nodes.push_back(std::move(node));
    }
    std::vector<processor::MergeNewRel> rels;
    for (const auto& r : pattern.rels) {
        processor::MergeNewRel rel;
        rel.srcColumn = r.src->idColumn();
        rel.dstColumn = r.dst->idColumn();
        rel.idColumn = r.var->idColumn();
        for (auto c : r.connections) {
            const auto* conn = catalog().findRelTableOfConnection(c)->findConnection(c);
            rel.pairs.push_back({c, conn->src, conn->dst});
        }
        for (const auto& [p, v] : r.properties) {
            rel.properties.push_back(p);
            rel.values.push_back(processor::physicalExpr(prepare(v), schema));
        }
        label += (label.empty() ? "" : ", ") + r.var->id;
        rels.push_back(std::move(rel));
    }
    sub = make(std::make_unique<processor::MergePattern>(std::move(joined.op), std::move(nodes), std::move(rels),
                   rowColumn, merge.createdColumn, label),
        rows);
    for (const auto& n : pattern.nodes) {
        sub = withNodeExtras(std::move(sub), *n.var);
    }
    for (const auto& r : pattern.rels) {
        sub = withRelExtras(std::move(sub), *r.var);
    }
    auto matched = merge.createdColumn + "._MATCHED";
    sub = addColumns(std::move(sub),
        {{processor::physicalExpr(expr::notOf(expr::column(0, TypeID::BOOL, merge.createdColumn)), sub.schema()),
            matched}});
    sub = planSet(std::move(sub), merge.onCreate, merge.createdColumn);
    sub = rereadAfterCreate(std::move(sub), merge);
    return planSet(std::move(sub), merge.onMatch, matched);
}

Sub QueryPlanner::rereadAfterCreate(Sub sub, const BoundMerge& merge) {
    if (merge.onCreate.items.empty() || merge.onMatch.items.empty()) {
        return sub;
    }
    // A row whose node an earlier row of this statement created is a match (S18), and its copy of the node's
    // properties was read before ON CREATE SET wrote them: MERGE (n {id: x}) ON CREATE SET n.c = 1 ON MATCH SET
    // n.c = n.c + 1 over the same new key twice read NULL and wrote NULL. Read them again from the table.
    std::set<std::string> written;
    for (const auto& i : merge.onCreate.items) {
        written.insert(i.column);
    }
    std::vector<std::string> kept;
    for (const auto& n : sub.schema().names) {
        if (!written.count(n)) {
            kept.push_back(n);
        }
    }
    if (kept.size() == sub.schema().names.size()) {
        return sub; // nothing reads what ON CREATE wrote
    }
    sub = keepColumns(std::move(sub), kept);
    for (const auto& i : merge.onCreate.items) {
        sub = i.node ? withNodeExtras(std::move(sub), *i.node) : withRelExtras(std::move(sub), *i.rel);
    }
    return sub;
}

// CY-92: the elements as rows of a copy of the input, the updates on those; the input rows go on.
Sub QueryPlanner::planForeach(Sub sub, const BoundForeach& foreach) {
    const auto rows = sub.rows;
    auto shared = std::make_shared<processor::SharedTable>(std::move(sub.op));
    shared->source().setEstimatedRows(rows);
    auto effects = planUnwind(make(std::make_unique<processor::SharedScan>(shared), rows), foreach.unwind);
    for (const auto& u : foreach.updates) {
        effects = planUpdate(std::move(effects), u);
    }
    effects = make(std::make_unique<processor::Sink>(std::move(effects.op)), 0);
    auto kept = make(std::make_unique<processor::SharedScan>(shared), rows);
    auto out = make(std::make_unique<processor::SideEffect>(std::move(kept.op), std::move(effects.op)), rows);
    return afterUpdatesOnCopy(std::move(out), foreach.updates);
}

// CY-91: a body that only reads runs on the distinct values it reads, like VALUE and COLLECT, and its
// rows join the rows they belong to. No key: a cross product.
Sub QueryPlanner::planSubqueryCall(Sub sub, const BoundSubqueryCall& call) {
    if (call.writes) {
        return withCallOutputs(planWritingCall(std::move(sub), call), call);
    }
    const auto& sq = *call.subquery;
    auto plan = planBody(std::move(sub), sq);
    const auto rows = plan.rows.rows;
    std::vector<std::string> outputs;
    for (const auto& o : call.outputs) {
        outputs.push_back(o.column);
    }
    Sub joined;
    if (plan.keys.empty()) {
        const auto estimate = plan.left.rows * rows;
        joined = make(std::make_unique<processor::CrossProduct>(std::move(plan.left.op), std::move(plan.rows.op)), estimate);
    } else {
        const auto estimate = std::max(plan.left.rows, rows);
        auto join = std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(plan.left.op),
            std::move(plan.rows.op), plan.keys, plan.keys, outputs);
        join->setNullKeysMatch();
        joined = make(std::move(join), estimate);
    }
    return withCallOutputs(std::move(joined), call);
}

// A body that writes runs once per row, also for equal rows: every row is its own key, and the body can
// read all of the row. Its rows join on the row number; without a RETURN the rows go on as they were.
Sub QueryPlanner::planWritingCall(Sub sub, const BoundSubqueryCall& call) {
    const auto& sq = *call.subquery;
    const auto rowColumn = "_callrow" + std::to_string(nextTemp_++);
    auto next = std::make_shared<int64_t>(0);
    sub = addColumns(std::move(sub),
        {{processor::functionExpr(rowColumn, TypeID::INT64,
              [next](const Chunk& chunk, processor::ExecContext&) {
                  auto column = gpu::int64Sequence(*next, chunk.numRows());
                  *next += chunk.numRows();
                  return column;
              }),
            rowColumn}});
    const auto rows = sub.rows;
    auto shared = std::make_shared<processor::SharedTable>(std::move(sub.op));
    shared->source().setEstimatedRows(rows);
    const auto columns = shared->schema().names;
    auto left = make(std::make_unique<processor::SharedScan>(shared), rows);
    Sub body;
    {
        BodyScope scope(*this);
        correlated_ = Correlation{{rowColumn}, columns, shared, rows};
        unbatched_ = unbatched_ || !sq.body.readsParameters;
        body = planBodyQuery(sq.body);
    }
    Sub out;
    if (call.outputs.empty()) {
        out = make(std::make_unique<processor::SideEffect>(std::move(left.op), std::move(body.op)), rows);
    } else {
        std::vector<std::string> outputs;
        for (const auto& o : call.outputs) {
            outputs.push_back(o.column);
        }
        const auto estimate = std::max(rows, body.rows);
        out = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(left.op), std::move(body.op),
                       std::vector<std::string>{rowColumn}, std::vector<std::string>{rowColumn}, outputs),
            estimate);
    }
    std::vector<std::string> kept;
    for (const auto& n : out.schema().names) {
        if (n != rowColumn) {
            kept.push_back(n);
        }
    }
    out = keepColumns(std::move(out), kept);
    std::vector<BoundUpdate> updates;
    for (const auto& single : sq.body.singles) {
        for (const auto& part : single.parts) {
            updates.insert(updates.end(), part.updates.begin(), part.updates.end());
        }
    }
    return afterUpdatesOnCopy(std::move(out), updates);
}

Sub QueryPlanner::withCallOutputs(Sub sub, const BoundSubqueryCall& call) {
    for (const auto& o : call.outputs) {
        if (o.node) {
            auto id = expr::field(expr::column(0, o.type, o.column), "_ID");
            sub = addColumns(std::move(sub), {{processor::physicalExpr(id, sub.schema()), o.node->idColumn()}});
            if (!lazy_) {
                sub = withNodeExtras(std::move(sub), *o.node);
            }
        }
    }
    return sub;
}

Sub QueryPlanner::afterUpdatesOnCopy(Sub rows, const std::vector<BoundUpdate>& updates) {
    std::vector<const BoundSetProperty*> items;
    std::function<void(const std::vector<BoundUpdate>&)> collect = [&](const std::vector<BoundUpdate>& list) {
        for (const auto& u : list) {
            auto add = [&](const BoundSet& set) {
                for (const auto& i : set.items) {
                    items.push_back(&i);
                }
            };
            if (const auto* set = std::get_if<BoundSet>(&u)) {
                add(*set);
            } else if (const auto* merge = std::get_if<BoundMerge>(&u)) {
                add(merge->onCreate);
                add(merge->onMatch);
            } else if (const auto* f = std::get_if<std::shared_ptr<const BoundForeach>>(&u)) {
                collect((*f)->updates);
            }
        }
    };
    collect(updates);
    std::set<std::string> stale;
    std::vector<const NodeVariable*> nodes;
    std::vector<const RelVariable*> rels;
    for (const auto* i : items) {
        if (rows.schema().contains(i->column)) {
            stale.insert(i->column);
            if (i->node) {
                nodes.push_back(i->node.get());
            } else {
                rels.push_back(i->rel.get());
            }
        }
    }
    if (stale.empty()) {
        return rows;
    }
    std::vector<std::string> kept;
    for (const auto& n : rows.schema().names) {
        if (!stale.count(n)) {
            kept.push_back(n);
        }
    }
    rows = keepColumns(std::move(rows), kept);
    for (const auto* n : nodes) {
        rows = withNodeExtras(std::move(rows), *n);
    }
    for (const auto* r : rels) {
        rows = withRelExtras(std::move(rows), *r);
    }
    return rows;
}

Sub QueryPlanner::planUpdate(Sub sub, const BoundUpdate& update) {
    if (const auto* foreach = std::get_if<std::shared_ptr<const BoundForeach>>(&update)) {
        return planForeach(std::move(sub), **foreach);
    }
    if (const auto* create = std::get_if<BoundCreate>(&update)) {
        for (const auto& n : create->nodes) {
            std::vector<property_id_t> props;
            std::vector<ExprPtr> values;
            for (const auto& [p, v] : n.properties) {
                props.push_back(p);
                values.push_back(prepare(v));
            }
            sub = ensureColumns(std::move(sub), values);
            std::vector<processor::ExprPtr> pv;
            for (const auto& v : values) {
                pv.push_back(processor::physicalExpr(v, sub.schema()));
            }
            auto rows = sub.rows;
            sub = make(std::make_unique<processor::CreateNodes>(std::move(sub.op), n.table, props, pv,
                           n.var->idColumn(), n.var->id + ":" + catalog().getTable(n.table).name),
                rows);
            sub = withNodeExtras(std::move(sub), *n.var);
        }
        for (const auto& r : create->rels) {
            std::vector<property_id_t> props;
            std::vector<ExprPtr> values;
            for (const auto& [p, v] : r.properties) {
                props.push_back(p);
                values.push_back(prepare(v));
            }
            sub = ensureColumns(std::move(sub), values);
            std::vector<processor::ExprPtr> pv;
            for (const auto& v : values) {
                pv.push_back(processor::physicalExpr(v, sub.schema()));
            }
            auto rows = sub.rows;
            std::vector<processor::RelPair> pairs;
            for (auto c : r.connections) {
                const auto* conn = catalog().findRelTableOfConnection(c)->findConnection(c);
                pairs.push_back({c, conn->src, conn->dst});
            }
            sub = make(std::make_unique<processor::CreateRels>(std::move(sub.op), pairs,
                           r.src->idColumn(), r.dst->idColumn(), props, pv, r.var->idColumn(),
                           r.var->id + ":" + catalog().findRelTableOfConnection(r.connection)->name),
                rows);
            sub = withRelExtras(std::move(sub), *r.var);
        }
        return sub;
    }
    auto planSet = [&](Sub sub, const BoundSet& set, const std::string& condition) {
        if (set.items.empty()) {
            return sub;
        }
        std::vector<ExprPtr> values;
        for (const auto& i : set.items) {
            values.push_back(prepare(i.value));
        }
        sub = ensureColumns(std::move(sub), values);
        std::vector<processor::SetItem> items;
        for (size_t k = 0; k < set.items.size(); k++) {
            const auto& i = set.items[k];
            processor::SetItem item;
            item.idColumn = i.node ? i.node->idColumn() : i.rel->idColumn();
            item.tables = i.node ? i.node->tables : i.rel->connections;
            item.perTable = i.perTable;
            item.value = processor::physicalExpr(values[k], sub.schema());
            item.column = i.column;
            item.condition = condition;
            item.portion = set.portion; // temporal hook
            items.push_back(std::move(item));
        }
        auto rows = sub.rows;
        return make(std::make_unique<processor::SetProperties>(std::move(sub.op), std::move(items)), rows);
    };
    if (const auto* set = std::get_if<BoundSet>(&update)) {
        return planSet(std::move(sub), *set, "");
    }
    if (const auto* merge = std::get_if<BoundMerge>(&update); merge && merge->pattern) {
        return planMergePattern(std::move(sub), *merge, planSet);
    }
    if (const auto* merge = std::get_if<BoundMerge>(&update); merge && merge->rel) {
        const auto& r = *merge->rel;
        std::vector<property_id_t> props, defaultProps;
        std::vector<ExprPtr> values, defaults;
        for (const auto& [p, v] : r.properties) {
            props.push_back(p);
            values.push_back(prepare(v));
        }
        for (const auto& [p, v] : merge->createDefaults) {
            defaultProps.push_back(p);
            defaults.push_back(prepare(v));
        }
        sub = ensureColumns(std::move(sub), values);
        sub = ensureColumns(std::move(sub), defaults);
        std::vector<processor::ExprPtr> pv, dv;
        for (const auto& v : values) {
            pv.push_back(processor::physicalExpr(v, sub.schema()));
        }
        for (const auto& v : defaults) {
            dv.push_back(processor::physicalExpr(v, sub.schema()));
        }
        auto rows = sub.rows;
        sub = make(std::make_unique<processor::MergeRels>(std::move(sub.op), r.connection, r.src->idColumn(),
                       r.dst->idColumn(), props, pv, defaultProps, dv, r.var->idColumn(), merge->createdColumn,
                       r.var->id + ":" + catalog().findRelTableOfConnection(r.connection)->name),
            rows);
        sub = withRelExtras(std::move(sub), *r.var);
        auto matched = r.var->id + "._MATCHED";
        sub = addColumns(std::move(sub),
            {{processor::physicalExpr(expr::notOf(expr::column(0, TypeID::BOOL, merge->createdColumn)),
                  sub.schema()),
                matched}});
        sub = planSet(std::move(sub), merge->onCreate, merge->createdColumn);
        sub = rereadAfterCreate(std::move(sub), *merge);
        return planSet(std::move(sub), merge->onMatch, matched);
    }
    if (const auto* merge = std::get_if<BoundMerge>(&update)) {
        const auto& n = merge->node;
        std::vector<property_id_t> props, defaultProps;
        std::vector<ExprPtr> values, defaults;
        for (const auto& [p, v] : n.properties) {
            props.push_back(p);
            values.push_back(prepare(v));
        }
        for (const auto& [p, v] : merge->createDefaults) {
            defaultProps.push_back(p);
            defaults.push_back(prepare(v));
        }
        sub = ensureColumns(std::move(sub), values);
        sub = ensureColumns(std::move(sub), defaults);
        std::vector<processor::ExprPtr> pv, dv;
        for (const auto& v : values) {
            pv.push_back(processor::physicalExpr(v, sub.schema()));
        }
        for (const auto& v : defaults) {
            dv.push_back(processor::physicalExpr(v, sub.schema()));
        }
        const auto& table = catalog().getTable(n.table);
        // A WITHOUT OVERLAPS key has one row per version: all of them match, through the join path.
        bool pk = props.size() == 1 && props[0] == table.primaryKey && !table.temporal.withoutOverlaps;
        auto rows = sub.rows;
        sub = make(std::make_unique<processor::MergeNodes>(std::move(sub.op), n.table, props, pv, defaultProps, dv, pk,
                       n.var->idColumn(), merge->createdColumn, n.var->id + ":" + table.name),
            rows);
        sub = withNodeExtras(std::move(sub), *n.var);
        auto matched = n.var->id + "._MATCHED";
        sub = addColumns(std::move(sub),
            {{processor::physicalExpr(expr::notOf(expr::column(0, TypeID::BOOL, merge->createdColumn)),
                  sub.schema()),
                matched}});
        sub = planSet(std::move(sub), merge->onCreate, merge->createdColumn);
        sub = rereadAfterCreate(std::move(sub), *merge);
        return planSet(std::move(sub), merge->onMatch, matched);
    }
    const auto& del = std::get<BoundDelete>(update);
    std::vector<processor::DeleteItem> items;
    for (const auto& n : del.nodes) {
        items.push_back({n->idColumn(), n->tables, true, del.portion}); // portion: temporal hook
    }
    for (const auto& r : del.rels) {
        items.push_back({r->idColumn(), r->connections, false, del.portion});
    }
    auto rows = sub.rows;
    return make(std::make_unique<processor::DeleteRows>(std::move(sub.op), std::move(items), del.detach), rows);
}

Sub QueryPlanner::planLoadFrom(std::optional<Sub> current, const BoundLoadFrom& load) {
    storage::FileSchema schema{load.fileNames, load.types};
    auto scan = make(std::make_unique<processor::FileScan>(load.files, processor::readOptions(load.options),
                         schema, load.columns),
        1000);
    plannedTransfer(*scan.op, scan.rows * rowWidth(scan.schema())); // file to device
    Sub sub;
    if (current) {
        auto rows = current->rows * scan.rows;
        sub = make(std::make_unique<processor::CrossProduct>(std::move(current->op), std::move(scan.op)), rows);
    } else {
        sub = std::move(scan);
    }
    std::vector<ExprPtr> pending;
    for (const auto& p : load.predicates) {
        pending.push_back(prepare(p));
    }
    return applyPredicates(std::move(sub), pending, true);
}

// ---- WITH / RETURN ----------------------------------------------------------------------------

std::set<std::string> QueryPlanner::determinedVariables(const BoundProjection& proj) const {
    std::set<std::string> out;
    if (!lazy_ || !proj.aggregating) {
        return out;
    }
    for (const auto& item : proj.items) {
        if (item.node) {
            out.insert(item.node->id);
            continue;
        }
        if (item.rel) {
            if (!item.rel->recursive) {
                out.insert(item.rel->id);
            }
            continue;
        }
        if (item.expr->kind != ExprKind::COLUMN) {
            continue;
        }
        const auto& c = item.expr->name;
        auto dot = c.find('.');
        auto var = dot == std::string::npos ? c : c.substr(0, dot);
        if (auto it = nodes_.find(var); it != nodes_.end()) {
            const auto& n = *it->second;
            if (c == n.id || c == n.idColumn()) {
                out.insert(var);
            } else if (const auto* p = n.findProperty(c); p && n.tables.size() == 1) {
                const auto& table = catalog().getTable(n.tables[0]);
                if (p->perTable[0] == table.primaryKey && !table.temporal.withoutOverlaps) {
                    out.insert(var);
                }
            }
        } else if (auto r = rels_.find(var); r != rels_.end() && !r->second->recursive &&
                                             (c == r->second->id || c == r->second->idColumn())) {
            out.insert(var);
        }
    }
    return out;
}

bool QueryPlanner::dependsOnlyOn(const ExprPtr& key, const std::set<std::string>& variables) const {
    if (variables.empty() || !key) {
        return false;
    }
    // Computed per group instead of per row: an error it may raise stays possible for the same
    // groups, so only what is not a pure function of the variable has to stay a key.
    bool pure = true;
    visit(key, [&](const ExprPtr& x) {
        pure = pure && x->kind != ExprKind::AGGREGATE && x->kind != ExprKind::SUBQUERY && x->kind != ExprKind::WINDOW &&
               !(x->kind == ExprKind::FUNCTION && (x->function->flags & FN_VOLATILE));
    });
    if (!pure) {
        return false;
    }
    auto cols = columnsOf(key);
    return !cols.empty() && std::all_of(cols.begin(), cols.end(), [&](const std::string& c) {
        auto dot = c.find('.');
        return variables.count(dot == std::string::npos ? c : c.substr(0, dot)) > 0;
    });
}

Sub QueryPlanner::planAggregation(Sub sub, const BoundProjection& proj,
    std::vector<std::pair<ExprPtr, std::string>>& items, std::vector<ExprPtr>& orderKeys) {
    // Pre-projection: grouping keys and aggregate inputs.
    std::vector<std::pair<ExprPtr, std::string>> pre;
    std::vector<std::string> keys;
    std::set<std::string> preNames;
    auto addPre = [&](const ExprPtr& e, const std::string& name) {
        if (preNames.insert(name).second) {
            pre.emplace_back(e, name);
        }
    };
    // PL-26: group by the id column of a variable that determines other keys; those keys are
    // computed from the groups, so only the id column travels through the aggregation.
    const auto determined = determinedVariables(proj);
    std::vector<ExprPtr> needed;
    for (const auto& item : proj.items) {
        if (!dependsOnlyOn(item.expr, determined) && !(item.node && determined.count(item.node->id)) &&
            !(item.rel && determined.count(item.rel->id))) {
            // A subquery next to the aggregates (sum(x) / VALUE { ... }) runs after them.
            auto e = prepare(item.expr);
            std::set<std::string> inAggregates;
            bool agg = false;
            visit(e, [&](const ExprPtr& x) {
                if (x->kind == ExprKind::AGGREGATE) {
                    agg = true;
                    auto cols = columnsOf(x);
                    inAggregates.insert(cols.begin(), cols.end());
                }
            });
            if (!agg) {
                needed.push_back(e);
                continue;
            }
            for (const auto& c : columnsOf(e)) {
                if (inAggregates.count(c) || !isSubqueryColumn(c)) {
                    needed.push_back(expr::column(0, TypeID::ANY, c));
                }
            }
        }
    }
    sub = ensureColumns(std::move(sub), needed);
    std::map<std::string, std::pair<ExprPtr, std::string>> aggregates; // key -> (expr, output)
    std::vector<processor::AggregateSpec> specs;
    bool hasKeyItems = false;
    for (const auto& var : determined) {
        auto n = nodes_.find(var);
        const auto id = n != nodes_.end() ? n->second->idColumn() : rels_.at(var)->idColumn();
        addPre(expr::column(0, TypeID::INTERNAL_ID, id), id);
        keys.push_back(id);
        hasKeyItems = true;
    }
    for (const auto& item : proj.items) {
        if ((item.node && determined.count(item.node->id)) || (item.rel && determined.count(item.rel->id)) ||
            dependsOnlyOn(item.expr, determined)) {
            continue;
        }
        auto e = prepare(item.expr);
        bool agg = false;
        // A window function over the groups is no grouping key (RL-07).
        visit(e, [&](const ExprPtr& x) { agg |= x->kind == ExprKind::AGGREGATE || x->kind == ExprKind::WINDOW; });
        if (item.node || item.rel) {
            for (const auto& c : carriedColumns(sub.schema(), item.node ? item.node->id : item.rel->id)) {
                addPre(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
                keys.push_back(c);
            }
            hasKeyItems = true;
            continue;
        }
        if (!agg) {
            addPre(e, item.column);
            keys.push_back(item.column);
            hasKeyItems = true;
            // A node / rel value as a key: its columns depend on it, keep them for ORDER BY.
            if (e->kind == ExprKind::COLUMN && (nodes_.count(e->name) || rels_.count(e->name))) {
                for (const auto& c : carriedColumns(sub.schema(), e->name)) {
                    if (c != e->name) {
                        addPre(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
                        keys.push_back(c);
                    }
                }
            }
            continue;
        }
        visit(e, [&](const ExprPtr& x) {
            if (x->kind != ExprKind::AGGREGATE) {
                return;
            }
            auto k = aggregateKey(x);
            if (aggregates.count(k)) {
                return;
            }
            auto out = "_ag" + std::to_string(nextTemp_++);
            processor::AggregateSpec spec;
            spec.kind = aggKind(*x);
            spec.distinct = x->distinct;
            spec.output = out;
            spec.type = x->type;
            spec.aggregate = x;
            if (!x->children.empty()) {
                const auto& arg = x->children[0];
                if (arg->kind == ExprKind::COLUMN) {
                    spec.input = arg->name;
                    addPre(arg, arg->name);
                } else {
                    spec.input = "_ai" + std::to_string(nextTemp_++);
                    addPre(arg, spec.input);
                }
            }
            specs.push_back(spec);
            aggregates[k] = {x, out};
        });
    }
    // Aggregates that only ORDER BY uses.
    for (const auto& k : orderKeys) {
        visit(k, [&](const ExprPtr& x) {
            if (x->kind != ExprKind::AGGREGATE || aggregates.count(aggregateKey(x))) {
                return;
            }
            auto out = "_ag" + std::to_string(nextTemp_++);
            processor::AggregateSpec spec;
            spec.kind = aggKind(*x);
            spec.distinct = x->distinct;
            spec.output = out;
            spec.type = x->type;
            spec.aggregate = x;
            if (!x->children.empty()) {
                const auto& arg = x->children[0];
                if (arg->kind == ExprKind::COLUMN) {
                    spec.input = arg->name;
                    addPre(arg, arg->name);
                } else {
                    spec.input = "_ai" + std::to_string(nextTemp_++);
                    addPre(arg, spec.input);
                }
            }
            specs.push_back(spec);
            aggregates[aggregateKey(x)] = {x, out};
        });
    }
    for (const auto& c : batchColumns(sub.schema())) {
        addPre(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
    }
    if (pre.empty()) {
        // COUNT(*) only: keep one column to count rows of.
        const auto& s = sub.schema();
        addPre(expr::column(0, s.types[0], s.names[0]), s.names[0]);
    }
    sub = project(std::move(sub), pre);
    int64_t batchGroups = 0;
    std::vector<std::string> aggKeys = keys;
    // RL-01: a global aggregate of a correlated body: one row per outer value, also where it has no rows.
    const bool perOuterValue = correlated_ && !hasKeyItems;
    if (perOuterValue) {
        aggKeys = correlated_->keys;
    } else if (correlated_) {
        for (const auto& c : batchColumns(sub.schema())) {
            // They follow from the keys; a nested value can be no group key, and comes back by its id.
            if (std::find(aggKeys.begin(), aggKeys.end(), c) == aggKeys.end() &&
                (!sub.schema().types[sub.schema().require(c)].isNested() ||
                    std::find(correlated_->keys.begin(), correlated_->keys.end(), c) != correlated_->keys.end())) {
                aggKeys.push_back(c);
            }
        }
    } else if (isBatched()) {
        if (!hasKeyItems) {
            aggKeys = {BATCH_COLUMN};
            batchGroups = options_.batchSize;
        } else {
            for (const auto& c : batchColumns(sub.schema())) {
                aggKeys.push_back(c);
            }
        }
    }
    // Groups: the product of the keys' distinct counts (storage statistics; a node ID key has
    // one value per node), at most the input rows.
    double groups = 1;
    if (!aggKeys.empty() && batchGroups == 0) {
        for (const auto& k : aggKeys) {
            groups *= std::max(1.0, distinctValues(k, sub.rows));
        }
        groups = std::min(groups, std::max(1.0, sub.rows));
    }
    double rows = aggKeys.empty() ? 1 : batchGroups > 0 ? static_cast<double>(batchGroups) : groups;
    if (hopWindow_) { // temporal hook (TE-07)
        auto hop = hopWindowAggregate(std::move(sub.op), rows, aggKeys, specs, *hopWindow_);
        hopWindow_.reset();
        sub = make(std::move(hop.op), hop.rows);
    } else if (sweepCountApplies(proj) && !proj.windowed && specs.size() == 1 && batchGroups == 0 && !isBatched() && !correlated_) { // temporal hook (TE-08)
        auto sweep = sweepCount(std::move(sub.op), rows, aggKeys, specs[0].output, proj);
        sub = make(std::move(sweep.op), sweep.rows);
    } else {
        sub = make(std::make_unique<processor::HashAggregate>(std::move(sub.op), aggKeys, specs, batchGroups),
            rows);
    }
    if (batchGroups > 0 && options_.parameterSchema.size() > 1) {
        // Parameters are dropped by the per-query aggregate; join them back by query.
        auto params = make(processor::TableSource::parameters(options_.parameterTable, options_.parameterSchema),
            static_cast<double>(options_.batchSize));
        std::vector<std::string> paramCols;
        for (const auto& n : options_.parameterSchema.names) {
            if (n != BATCH_COLUMN) {
                paramCols.push_back(n);
            }
        }
        sub = make(std::make_unique<processor::HashJoin>(processor::JoinType::INNER, std::move(sub.op),
                       std::move(params.op), std::vector<std::string>{BATCH_COLUMN},
                       std::vector<std::string>{BATCH_COLUMN}, paramCols),
            rows);
    }
    if (perOuterValue) {
        // Outer values without a row get what an aggregate gives over no rows; what else the rows carried
        // comes back with them.
        std::vector<std::string> outputs;
        for (const auto& spec : specs) {
            outputs.push_back(spec.output);
        }
        auto domain = domainScan();
        auto join = std::make_unique<processor::HashJoin>(processor::JoinType::LEFT, std::move(domain.op),
            std::move(sub.op), correlated_->keys, correlated_->keys, outputs);
        join->setNullKeysMatch();
        sub = make(std::move(join), correlated_->rows);
        std::vector<std::pair<ExprPtr, std::string>> columns;
        for (const auto& name : sub.schema().names) {
            auto column = expr::column(0, sub.schema().types[sub.schema().require(name)], name);
            auto spec = std::find_if(specs.begin(), specs.end(),
                [&](const processor::AggregateSpec& a) { return a.output == name; });
            const bool isCount = spec != specs.end() && (spec->kind == processor::AggKind::COUNT ||
                                                            spec->kind == processor::AggKind::COUNT_STAR);
            columns.emplace_back(isCount ? expr::function("COALESCE", {column, expr::literal(Value(int64_t{0}))})
                                         : column,
                name);
        }
        sub = project(std::move(sub), columns);
    }
    // The keys that depend on the groups' variables, from their id columns.
    {
        std::set<std::string> cols;
        std::vector<ExprPtr> values;
        for (const auto& item : proj.items) {
            if (item.node && determined.count(item.node->id)) {
                addLiveNode(*item.node, cols);
            } else if (item.rel && determined.count(item.rel->id)) {
                addLiveRel(*item.rel, cols);
            } else if (dependsOnlyOn(item.expr, determined)) {
                values.push_back(prepare(item.expr));
                for (const auto& c : columnsOf(values.back())) {
                    addLiveColumn(c, cols);
                }
            }
        }
        sub = gatherColumns(std::move(sub), cols);
        sub = ensureColumns(std::move(sub), values);
        std::vector<std::pair<processor::ExprPtr, std::string>> computed;
        size_t next = 0;
        for (const auto& item : proj.items) {
            if (!item.node && !item.rel && dependsOnlyOn(item.expr, determined)) {
                computed.emplace_back(processor::physicalExpr(values[next++], sub.schema()), item.column);
            }
        }
        if (!computed.empty()) {
            sub = addColumns(std::move(sub), std::move(computed));
        }
    }
    // Post-projection items: aggregates replaced by their columns, keys by theirs.
    std::map<std::string, std::pair<std::string, LogicalType>> keyItems; // text of a key -> its column
    for (const auto& item : proj.items) {
        if (!item.node && !item.rel) {
            auto e = prepare(item.expr);
            bool agg = false;
            visit(e, [&](const ExprPtr& x) { agg |= x->kind == ExprKind::AGGREGATE || x->kind == ExprKind::WINDOW; });
            if (!agg) {
                keyItems[e->toString()] = {item.column, e->type};
            }
        }
    }
    for (const auto& item : proj.items) {
        if (item.node || item.rel) {
            for (const auto& c : carriedColumns(sub.schema(), item.node ? item.node->id : item.rel->id)) {
                items.emplace_back(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
            }
            continue;
        }
        auto e = prepare(item.expr);
        bool agg = false;
        visit(e, [&](const ExprPtr& x) { agg |= x->kind == ExprKind::AGGREGATE || x->kind == ExprKind::WINDOW; });
        if (!agg) {
            items.emplace_back(expr::column(0, e->type, item.column), item.column);
            continue;
        }
        auto replaced = rewrite(e, [&](const ExprPtr& x) -> ExprPtr {
            if (x->kind == ExprKind::AGGREGATE) {
                for (const auto& [k, v] : aggregates) {
                    if (k == aggregateKey(x)) {
                        return expr::column(0, x->type, v.second);
                    }
                }
                return x;
            }
            return x;
        });
        // A key inside: RETURN a.name, {foo: a.name = 'x', kids: collect(c)}. A second pass, or the
        // argument of count(a.name) would become the key's column and the aggregate no longer match.
        replaced = rewrite(replaced, [&](const ExprPtr& x) -> ExprPtr {
            if (x->kind == ExprKind::COLUMN || x->kind == ExprKind::FUNCTION || x->kind == ExprKind::COMPARISON) {
                if (auto it = keyItems.find(x->toString()); it != keyItems.end() && sub.schema().contains(it->second.first)) {
                    return expr::column(0, it->second.second, it->second.first);
                }
            }
            return x;
        });
        // A subquery next to the aggregates, on the aggregated rows.
        std::vector<ExprPtr> afterAggregates;
        for (const auto& c : columnsOf(replaced)) {
            if (isSubqueryColumn(c) && !sub.schema().contains(c)) {
                afterAggregates.push_back(expr::column(0, TypeID::ANY, c));
            }
        }
        if (!afterAggregates.empty()) {
            sub = ensureColumns(std::move(sub), afterAggregates);
        }
        for (const auto& c : columnsOf(replaced)) {
            if (!sub.schema().contains(c)) {
                throw BinderException("Expression " + item.alias +
                                      " mixes aggregates with values that are not grouping keys.");
            }
        }
        items.emplace_back(replaced, item.column);
    }
    for (auto& k : orderKeys) {
        k = rewrite(k, [&](const ExprPtr& x) -> ExprPtr {
            if (x->kind == ExprKind::AGGREGATE) {
                return expr::column(0, x->type, aggregates.at(aggregateKey(x)).second);
            }
            return x;
        });
    }
    return sub;
}

Sub QueryPlanner::planWindows(Sub sub, const BoundProjection& proj, std::vector<std::pair<ExprPtr, std::string>>& items,
    std::vector<ExprPtr>& orderKeys) {
    // ORDER BY may name a computed item inside a window: its expression is what the window reads.
    std::map<std::string, ExprPtr> computedItems;
    for (const auto& [e, n] : items) {
        if (!sub.schema().contains(n)) {
            computedItems[n] = e;
        }
    }
    struct Group {
        std::string key;
        std::vector<std::pair<ExprPtr, std::string>> functions;
    };
    std::vector<Group> groups;
    std::map<std::string, std::string> outputs;
    auto extract = [&](const ExprPtr& e) -> ExprPtr {
        return rewrite(e, [&](const ExprPtr& x) -> ExprPtr {
            if (x->kind != ExprKind::WINDOW) {
                return x;
            }
            auto w = rewrite(x, [&](const ExprPtr& y) -> ExprPtr {
                if (y->kind == ExprKind::COLUMN) {
                    if (auto it = computedItems.find(y->name); it != computedItems.end()) {
                        return it->second;
                    }
                }
                return y;
            });
            bool nested = false;
            for (const auto& c : w->children) {
                visit(c, [&](const ExprPtr& y) { nested |= y->kind == ExprKind::WINDOW; });
            }
            if (nested) {
                throw BinderException("Window function calls cannot be nested.");
            }
            auto text = w->toString();
            auto found = outputs.find(text);
            if (found == outputs.end()) {
                const auto output = "_w" + std::to_string(nextTemp_++);
                found = outputs.emplace(text, output).first;
                // Partition and order keys say which functions share a sort.
                const auto& def = *w->window;
                std::string key;
                for (uint32_t i = 0; i < def.numPartition; i++) {
                    key += w->children[def.numArgs + i]->toString() + ",";
                }
                key += "|";
                for (uint32_t i = 0; i < def.numOrder; i++) {
                    key += w->children[def.numArgs + def.numPartition + i]->toString() + (def.ascending[i] ? "" : " DESC") +
                           (def.nullsLargest[i] ? "," : " SMALL,");
                }
                auto g = std::find_if(groups.begin(), groups.end(), [&](const Group& x) { return x.key == key; });
                if (g == groups.end()) {
                    groups.push_back({key, {}});
                    g = groups.end() - 1;
                }
                g->functions.emplace_back(w, output);
            }
            return expr::column(0, w->type, found->second);
        });
    };
    for (auto& [e, n] : items) {
        e = extract(e);
    }
    for (auto& k : orderKeys) {
        k = extract(k);
    }
    // What the rest of the clause reads: the only columns worth sorting.
    std::set<std::string> kept;
    auto keep = [&](const ExprPtr& e) {
        for (const auto& c : columnsOf(e)) {
            if (sub.schema().contains(c)) {
                kept.insert(c);
            }
        }
    };
    for (const auto& [e, n] : items) {
        keep(e);
    }
    for (const auto& k : orderKeys) {
        keep(k);
    }
    for (const auto& g : groups) {
        for (const auto& [w, output] : g.functions) {
            keep(w);
        }
    }
    for (const auto& c : batchColumns(sub.schema())) {
        kept.insert(c);
    }
    std::string validColumn;
    if (proj.sequenced) { // temporal hook (RL-07): the rows valid at one instant are one partition
        validColumn = sub.schema().contains(proj.sequenced->inputColumn) ? proj.sequenced->inputColumn : proj.sequenced->outputColumn;
        kept.insert(validColumn);
    }
    std::vector<std::string> names;
    for (const auto& n : sub.schema().names) {
        if (kept.count(n)) {
            names.push_back(n);
        }
    }
    if (names.empty()) {
        names.push_back(sub.schema().names.at(0)); // the rows have to be somewhere
    }
    sub = keepColumns(std::move(sub), names);

    for (const auto& group : groups) {
        std::vector<std::pair<processor::ExprPtr, std::string>> computed;
        std::map<std::string, std::string> columnOfText;
        const auto schema = sub.schema();
        auto columnFor = [&](const ExprPtr& e) -> std::string {
            if (e->kind == ExprKind::COLUMN && schema.contains(e->name)) {
                return e->name;
            }
            auto text = e->toString();
            if (auto it = columnOfText.find(text); it != columnOfText.end()) {
                return it->second;
            }
            auto n = "_wc" + std::to_string(nextTemp_++);
            computed.emplace_back(processor::physicalExpr(e, schema), n);
            columnOfText[text] = n;
            return n;
        };
        auto countFor = [&](const ExprPtr& e) -> processor::WindowCount {
            processor::WindowCount c;
            auto folded = foldConstants(e);
            if (folded->kind == ExprKind::LITERAL && !folded->value.isNull()) {
                c.constant = folded->value.get<int64_t>();
            } else {
                c.column = columnFor(expr::castIfNeeded(e, TypeID::INT64));
            }
            return c;
        };
        const auto& head = *group.functions[0].first;
        const auto& headDef = *head.window;
        std::vector<std::string> partition;
        if (isBatched()) {
            partition.push_back(BATCH_COLUMN);
        }
        if (correlated_) { // RL-01: a body's rows of one outer value are its whole input
            partition.insert(partition.end(), correlated_->keys.begin(), correlated_->keys.end());
        }
        if (!validColumn.empty()) {
            partition.push_back(validColumn);
        }
        for (uint32_t i = 0; i < headDef.numPartition; i++) {
            partition.push_back(columnFor(head.children[headDef.numArgs + i]));
        }
        std::vector<processor::SortKey> order;
        for (uint32_t i = 0; i < headDef.numOrder; i++) {
            order.push_back({columnFor(head.children[headDef.numArgs + headDef.numPartition + i]), headDef.ascending[i], headDef.nullsLargest[i]});
        }
        std::vector<processor::WindowFunctionSpec> specs;
        for (const auto& [w, output] : group.functions) {
            const auto& def = *w->window;
            processor::WindowFunctionSpec spec;
            spec.func = def.func;
            spec.output = output;
            spec.type = w->type;
            spec.display = w->toString();
            const std::vector<ExprPtr> args(w->children.begin(), w->children.begin() + def.numArgs);
            switch (def.func) {
            case WindowFunc::NTILE: spec.count = countFor(args[0]); break;
            case WindowFunc::LAG:
            case WindowFunc::LEAD:
                spec.arg = columnFor(args[0]);
                spec.count.constant = 1;
                if (args.size() > 1) {
                    spec.count = countFor(args[1]);
                }
                if (args.size() > 2) {
                    spec.defaultColumn = columnFor(args[2]);
                }
                break;
            case WindowFunc::FIRST_VALUE:
            case WindowFunc::LAST_VALUE: spec.arg = columnFor(args[0]); break;
            case WindowFunc::NTH_VALUE:
                spec.arg = columnFor(args[0]);
                spec.count = countFor(args[1]);
                break;
            case WindowFunc::AGGREGATE:
                if (!args.empty()) {
                    spec.arg = columnFor(args[0]);
                    spec.aggregate = expr::aggregate(w->aggregate->name, {expr::column(0, args[0]->type, spec.arg)}, false);
                } else {
                    spec.aggregate = expr::aggregate("COUNT_STAR", {}, false);
                }
                break;
            default: break;
            }
            spec.rangeFrame = def.rangeFrame;
            spec.groupsFrame = def.groupsFrame;
            spec.boundsAreValues = def.boundsAreValues;
            spec.start.kind = def.start;
            spec.end.kind = def.end;
            size_t next = def.numArgs + def.numPartition + def.numOrder;
            if (def.hasRangeKey) {
                spec.rangeKey = columnFor(w->children[next++]);
            }
            auto bound = [&](processor::WindowFrameBound& b, bool present) {
                if (!present) {
                    return;
                }
                const auto& e = w->children[next++];
                if (def.rangeFrame && !def.groupsFrame) {
                    b.column = columnFor(e);
                } else {
                    b.count = countFor(e);
                }
            };
            bound(spec.start, def.hasStartOffset);
            bound(spec.end, def.hasEndOffset);
            specs.push_back(std::move(spec));
        }
        if (!computed.empty()) {
            sub = addColumns(std::move(sub), std::move(computed));
        }
        auto rows = sub.rows;
        sub = make(std::make_unique<processor::Window>(std::move(sub.op), std::move(partition), std::move(order), std::move(specs)),
            rows);
        // Columns made for this operator are done.
        std::vector<std::string> after;
        for (const auto& n : sub.schema().names) {
            if (!startsWith(n, "_wc")) {
                after.push_back(n);
            }
        }
        sub = keepColumns(std::move(sub), after);
    }
    // ORDER BY may read results that are no items.
    std::set<std::string> itemNames;
    for (const auto& [e, n] : items) {
        itemNames.insert(n);
    }
    for (const auto& k : orderKeys) {
        for (const auto& c : columnsOf(k)) {
            if (sub.schema().contains(c) && itemNames.insert(c).second) {
                items.emplace_back(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
            }
        }
    }
    return sub;
}

Sub QueryPlanner::planProjection(Sub sub, const BoundProjection& proj, bool last) {
    // Items, and the columns that pass through.
    std::vector<std::pair<ExprPtr, std::string>> items;
    std::vector<ExprPtr> orderKeys;
    for (const auto& k : proj.orderBy) {
        orderKeys.push_back(prepare(k.expr));
    }
    if (proj.sequenced && (proj.windowed || (proj.aggregating && (!sweepCountApplies(proj) || isBatched())))) { // temporal hook: SEQUENCED aggregation (TQ-08), windows (RL-07)
        auto s = sequencedSplit(std::move(sub.op), sub.rows, *proj.sequenced);
        sub = make(std::move(s.op), s.rows);
    }
    if (proj.aggregating) {
        sub = planAggregation(std::move(sub), proj, items, orderKeys);
        // ORDER BY may read aggregate outputs and key columns that are not items.
        std::set<std::string> names;
        for (const auto& [e, n] : items) {
            names.insert(n);
        }
        for (const auto& k : orderKeys) {
            for (const auto& c : columnsOf(k)) {
                if (!names.count(c) && sub.schema().contains(c)) {
                    names.insert(c);
                    items.emplace_back(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
                }
            }
        }
    } else {
        // PL-22: LIMIT without ORDER BY or DISTINCT goes below the projection.
        if (lazy_ && !limitApplied_ && !isBatched() && !correlated_ && orderKeys.empty() && !proj.distinct && proj.limit &&
            !proj.sequenced && !proj.windowed) {
            auto limit = countValue(proj.limit, "limit");
            auto skip = countValue(proj.skip, "skip");
            if (limit >= 0 && skip != -2) {
                sub = firstRows(std::move(sub), RowWindow{std::max<int64_t>(skip, 0), limit, countParameter(proj.skip),
                                                    countParameter(proj.limit)});
                limitApplied_ = true;
            }
        }
        std::vector<ExprPtr> needed;
        for (const auto& item : proj.items) {
            if (!item.node && !item.rel) {
                needed.push_back(prepare(item.expr));
            }
        }
        sub = ensureColumns(std::move(sub), needed);
        if (proj.sequenced && proj.sequenced->coalesce && !proj.distinct && orderKeys.empty() && !proj.windowed) {
            // temporal hook (TO-06): coalesce before computing the items when the RETURN drops columns.
            std::vector<std::string> kept;
            for (const auto& e : needed) {
                for (const auto& c : columnsOf(e)) {
                    if (std::find(kept.begin(), kept.end(), c) == kept.end()) {
                        kept.push_back(c);
                    }
                }
            }
            const auto& input = proj.sequenced->inputColumn;
            if (std::find(kept.begin(), kept.end(), input) == kept.end()) {
                kept.push_back(input);
            }
            bool nodeValues = std::any_of(proj.items.begin(), proj.items.end(), [](const auto& i) { return i.node || i.rel; });
            if (!nodeValues && kept.size() < sub.schema().size() && batchColumns(sub.schema()).empty()) {
                sub = keepColumns(std::move(sub), kept);
                auto early = earlyCoalesce(std::move(sub.op), sub.rows, *proj.sequenced);
                sub = make(std::move(early.op), early.rows);
            }
        }
        std::set<std::string> outNames;
        for (const auto& item : proj.items) {
            if (item.node || item.rel) {
                for (const auto& c : carriedColumns(sub.schema(), item.node ? item.node->id : item.rel->id)) {
                    if (outNames.insert(c).second) {
                        items.emplace_back(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
                    }
                }
                continue;
            }
            outNames.insert(item.column);
            items.emplace_back(prepare(item.expr), item.column);
        }
        // ORDER BY may read columns of the input that are not projected (no DISTINCT here).
        if (!proj.distinct) {
            std::vector<ExprPtr> extra;
            for (const auto& k : orderKeys) {
                for (const auto& c : columnsOf(k)) {
                    if (!outNames.count(c)) {
                        extra.push_back(expr::column(0, TypeID::ANY, c));
                    }
                }
            }
            sub = ensureColumns(std::move(sub), extra);
            for (const auto& k : orderKeys) {
                for (const auto& c : columnsOf(k)) {
                    if (outNames.insert(c).second) {
                        items.emplace_back(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
                    }
                }
            }
        } else {
            // RETURN DISTINCT a ORDER BY a.name: the property comes out of the node value.
            for (auto& k : orderKeys) {
                k = rewrite(k, [&](const ExprPtr& x) -> ExprPtr {
                    if (x->kind != ExprKind::COLUMN || outNames.count(x->name)) {
                        return x;
                    }
                    auto dot = x->name.find('.');
                    if (dot == std::string::npos) {
                        return x;
                    }
                    for (const auto& item : proj.items) {
                        if (item.expr && item.expr->kind == ExprKind::COLUMN &&
                            item.expr->name == x->name.substr(0, dot) &&
                            (item.expr->type.id() == TypeID::NODE || item.expr->type.id() == TypeID::REL)) {
                            return expr::field(expr::column(0, item.expr->type, item.column), x->name.substr(dot + 1));
                        }
                    }
                    return x;
                });
            }
        }
    }
    if (proj.windowed) {
        sub = planWindows(std::move(sub), proj, items, orderKeys);
    }
    std::vector<std::string> visible;
    for (const auto& [e, n] : items) {
        visible.push_back(n);
    }
    for (const auto& c : batchColumns(sub.schema())) {
        if (std::find(visible.begin(), visible.end(), c) == visible.end()) {
            items.emplace_back(expr::column(0, sub.schema().types[sub.schema().require(c)], c), c);
        }
    }
    sub = project(std::move(sub), items);
    if (proj.distinct) {
        // PL-11: the product of the columns' distinct values, at most the input rows.
        double groups = 1;
        for (const auto& n : sub.schema().names) {
            groups *= std::max(1.0, distinctValues(n, sub.rows));
            groups = std::min(groups, std::max(1.0, sub.rows));
        }
        sub = make(std::make_unique<processor::Distinct>(std::move(sub.op)), groups);
    }
    if (proj.sequenced) { // temporal hook: SEQUENCED gap filling and coalescing (TQ-07, TQ-08)
        auto s = sequencedFinish(std::move(sub.op), sub.rows, *proj.sequenced);
        sub = make(std::move(s.op), s.rows);
    }
    // ORDER BY [SKIP] [LIMIT] -> sort / top-k; SKIP / LIMIT alone -> limit.
    auto skip = limitApplied_ ? int64_t{-1} : countValue(proj.skip, "skip");
    auto limit = limitApplied_ ? int64_t{-1} : countValue(proj.limit, "limit");
    // KERN-O4: counts given as parameters, read by the operator at run time.
    const std::string skipParameter = limitApplied_ ? std::string() : countParameter(proj.skip);
    const std::string limitParameter = limitApplied_ ? std::string() : countParameter(proj.limit);
    const bool parameterBounds = !skipParameter.empty() || !limitParameter.empty();
    limitApplied_ = false;
    // Batched parameters as SKIP / LIMIT: each row reads its parameter set's value.
    auto boundColumn = [](const ExprPtr& e) -> std::string {
        const Expr* x = e.get();
        while (x->kind == ExprKind::CAST) {
            x = x->children[0].get();
        }
        return "$" + x->name;
    };
    std::string skipColumn = skip == -2 ? boundColumn(proj.skip) : "";
    std::string limitColumn = limit == -2 ? boundColumn(proj.limit) : "";
    if (skip == -2) {
        skip = 0;
    }
    if (limit == -2) {
        limit = -1;
    }
    const bool batched = isBatched() && !correlated_;
    if (limit == 0 && lazy_ && !parameterBounds) { // a SKIP parameter is still checked when it runs
        // PL-22: LIMIT 0: nothing to run.
        sub = make(std::make_unique<processor::EmptySource>(sub.schema()), 0);
    } else if (correlated_ && (skip > 0 || limit >= 0 || !skipColumn.empty() || !limitColumn.empty() || parameterBounds)) {
        if (parameterBounds) {
            readsParameterValues_ = true; // per key, from this execution's values: the plan holds them
        }
        sub = limitPerKey(std::move(sub), orderKeys, proj, skip, limit, skipColumn, limitColumn);
    } else if (!orderKeys.empty()) {
        std::vector<processor::SortKey> keys;
        std::vector<std::pair<processor::ExprPtr, std::string>> computed;
        if (correlated_) {
            for (const auto& k : correlated_->keys) {
                keys.push_back({k, true});
            }
        } else if (batched) {
            keys.push_back({BATCH_COLUMN, true});
        }
        for (size_t i = 0; i < orderKeys.size(); i++) {
            const auto& k = orderKeys[i];
            if (k->kind == ExprKind::COLUMN && sub.schema().contains(k->name)) {
                keys.push_back({k->name, proj.orderBy[i].ascending, proj.orderBy[i].nullsLargest});
            } else {
                auto n = "_ok" + std::to_string(nextTemp_++);
                computed.emplace_back(processor::physicalExpr(k, sub.schema()), n);
                keys.push_back({n, proj.orderBy[i].ascending, proj.orderBy[i].nullsLargest});
            }
        }
        if (!computed.empty()) {
            sub = addColumns(std::move(sub), std::move(computed));
        }
        double rows = sub.rows;
        if (limit >= 0) {
            rows = std::min(rows, static_cast<double>(limit) * (batched ? options_.batchSize : 1));
        }
        if (!options_.optimize && !batched && (skip > 0 || limit >= 0 || parameterBounds)) {
            // enable_plan_optimizer off (PL-31): a full sort, then the cut.
            auto all = sub.rows;
            sub = make(std::make_unique<processor::OrderBy>(std::move(sub.op), keys, 0, -1, false), all);
            auto cut = std::make_unique<processor::Limit>(std::move(sub.op), std::max<int64_t>(skip, 0), limit, false);
            cut->setParameterBounds(skipParameter, limitParameter);
            sub = make(std::move(cut), rows);
        } else {
            auto order = std::make_unique<processor::OrderBy>(std::move(sub.op), keys, std::max<int64_t>(skip, 0),
                limit, batched);
            order->setPerRowBounds(skipColumn, limitColumn);
            order->setParameterBounds(skipParameter, limitParameter);
            sub = make(std::move(order), rows);
        }
    } else if (skip > 0 || limit >= 0 || !skipColumn.empty() || !limitColumn.empty() || parameterBounds) {
        double rows = sub.rows;
        if (limit >= 0) {
            rows = std::min(rows, static_cast<double>(limit) * (batched ? options_.batchSize : 1));
        }
        auto lim = std::make_unique<processor::Limit>(std::move(sub.op), std::max<int64_t>(skip, 0), limit, batched);
        lim->setPerRowBounds(skipColumn, limitColumn);
        lim->setParameterBounds(skipParameter, limitParameter);
        sub = make(std::move(lim), rows);
    }
    // WITH ... WHERE
    if (!proj.where.empty()) {
        std::vector<ExprPtr> pending;
        for (const auto& w : proj.where) {
            if (!moved_.count(w.get())) {
                pending.push_back(prepare(w));
            }
        }
        sub = applyPredicates(std::move(sub), pending, true);
    }
    // Final columns: RETURN gives [q] + items; WITH keeps items and the batch columns.
    std::vector<std::string> keep;
    if (last && proj.isReturn) {
        if (batched) {
            keep.push_back(BATCH_COLUMN);
        }
        if (correlated_) {
            keep.insert(keep.end(), correlated_->keys.begin(), correlated_->keys.end());
        }
        for (const auto& item : proj.items) {
            keep.push_back(item.column);
        }
    } else {
        for (const auto& n : visible) {
            keep.push_back(n);
        }
        for (const auto& c : batchColumns(sub.schema())) {
            if (std::find(keep.begin(), keep.end(), c) == keep.end()) {
                keep.push_back(c);
            }
        }
        // Columns used only for ORDER BY are dropped.
        std::vector<std::string> filtered;
        std::set<std::string> itemCols;
        for (const auto& item : proj.items) {
            if (item.node || item.rel) {
                for (const auto& c : carriedColumns(sub.schema(), item.node ? item.node->id : item.rel->id)) {
                    itemCols.insert(c);
                }
            } else {
                itemCols.insert(item.column);
            }
        }
        for (const auto& k : keep) {
            if (itemCols.count(k) || k == BATCH_COLUMN || startsWith(k, "$") || isCarried(k)) {
                filtered.push_back(k);
            }
        }
        keep = std::move(filtered);
    }
    return keepColumns(std::move(sub), keep);
}

} // namespace

// KERN-O6
int estimateClass(std::optional<double> fraction) {
    if (!fraction) {
        return -1;
    }
    int c = 0;
    for (double step : {0.01, 0.1}) {
        c += *fraction > step;
    }
    return c;
}

bool ParameterEstimate::holds(std::optional<double> fraction) const {
    if (planned < 0 || !fraction) {
        return planned < 0 && !fraction;
    }
    // Classes (.., 1%], (1%, 10%], (10%, ..), each widened by 2x: (.., 2%], (0.5%, 20%], (5%, ..).
    switch (planned) {
    case 0: return *fraction <= 0.02;
    case 1: return *fraction > 0.005 && *fraction <= 0.2;
    default: return *fraction > 0.05;
    }
}

// The fraction of the estimate's interval with each parameter's number from `number`; none when one has none.
template<typename F>
static std::optional<double> boundsFraction(const ParameterEstimate& e, F number) {
    double lo = -INFINITY, hi = INFINITY;
    for (const auto& b : e.bounds) {
        double x = b.value;
        if (!b.parameter.empty()) {
            auto v = number(b.parameter);
            if (!v) {
                return std::nullopt;
            }
            x = *v;
        }
        if (b.upper) {
            hi = std::min(hi, x);
        } else {
            lo = std::max(lo, x);
        }
    }
    return lo > hi ? 0.0 : shapeFraction(e, lo, hi);
}

std::optional<double> ParameterEstimate::fractionOf(const std::unordered_map<std::string, Value>& parameters) const {
    return boundsFraction(*this, [&](const std::string& name) -> std::optional<double> {
        auto it = parameters.find(name);
        return it == parameters.end() ? std::nullopt : numericValue(it->second);
    });
}

std::optional<double> ParameterEstimate::fractionOf(const std::vector<std::unordered_map<std::string, Value>>& sets) const {
    const size_t step = std::max<size_t>(1, sets.size() / 256);
    double sum = 0;
    size_t n = 0;
    for (size_t i = 0; i < sets.size(); i += step) {
        auto f = boundsFraction(*this, [&](const std::string& name) -> std::optional<double> {
            auto it = sets[i].find(name);
            return it == sets[i].end() ? std::nullopt : numericValue(it->second);
        });
        if (f) {
            sum += *f;
            n++;
        }
    }
    return n ? std::optional<double>(sum / static_cast<double>(n)) : std::nullopt;
}

Chunk runQuery(const BoundQuery& query, processor::ExecContext& ctx) {
    PlanOptions options;
    options.reader = ctx.reader;
    auto plan = planQuery(query, options);
    processor::ExecContext sub;
    sub.reader = ctx.reader;
    sub.transaction = ctx.transaction;
    sub.tableNames = ctx.tableNames;
    sub.sequences = ctx.sequences;
    sub.queryTimestamp = ctx.queryTimestamp;
    sub.memoryBudget = ctx.memoryBudget;
    sub.deterministic = ctx.deterministic;
    sub.setInterruptState(ctx.sharedInterruptState());
    sub.plan = plan.root.get();
    auto chunk = processor::collectResult(*plan.root, sub);
    chunk.names = plan.names;
    chunk.types = plan.types;
    return chunk;
}

Plan planQuery(const BoundQuery& query, const PlanOptions& options) {
    QueryPlanner planner(query, options);
    auto plan = planner.run();
    runPlanPasses(plan.root, options);
    plan.root->numberOperators();
    return plan;
}

} // namespace creekdb::planner
