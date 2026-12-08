#include "planner/plan_passes.h"
#include "common/limits.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "expression/expr.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "planner/cost_model.h"
#include "processor/expr_adapter.h"
#include "processor/operator/extend.h"
#include "processor/operator/filter.h"
#include "processor/operator/hash_join.h"
#include "processor/operator/order_by.h"
#include "processor/operator/projection.h"
#include "processor/operator/scan.h"
#include "processor/operator/semi_mask.h"
#include "processor/operator/shared.h"
#include "processor/operator/window.h"
#include "processor/plan_rewrite.h"
#include "processor/spill.h"

namespace creekdb::planner {

namespace {

using processor::PhysicalOperator;

// Whether the operator's output takes no kernel: host sources and what only passes them on.
bool needsNoKernel(PhysicalOperator& op) {
    bool children = op.printedSubplan() == nullptr;
    for (size_t i = 0; i < op.numChildren(); i++) {
        children = needsNoKernel(op.child(i)) && children;
    }
    const auto name = op.name();
    if (name == "HostToDevice" || name == "SingleRow" || name == "EmptyResult") {
        return true;
    }
    if (const auto* projection = dynamic_cast<const processor::Projection*>(&op)) {
        return children && projection->passThrough();
    }
    return children && name == "Limit";
}

void markHost(PhysicalOperator& op) {
    if (!needsNoKernel(op)) {
        for (size_t i = 0; i < op.numChildren(); i++) {
            markHost(op.child(i));
        }
        if (auto* sub = op.printedSubplan()) {
            markHost(*sub);
        }
        return;
    }
    op.setPlacement("HOST");
    for (size_t i = 0; i < op.numChildren(); i++) {
        markHost(op.child(i));
    }
}

// ---- PL-63: fusion boundaries -------------------------------------------------------------------
//
// A kernel (EE-12) covers one expression tree. Adjacent projections and filters that could be one
// tree become one, so their expressions fuse and intermediate columns never reach device memory.
// Boundaries stay where an intermediate column is read more than once (computing it twice costs
// more than keeping it), where an expression is not a tree (computed by a function), and where a
// predicate may raise an error for rows the one below it removes.

// `upper`, over the output of `lower`, as one projection over lower's input; empty if a boundary
// has to stay.
std::optional<std::vector<processor::ExprPtr>> composeProjections(const processor::Projection& upper,
    const processor::Projection& lower) {
    const auto& inputs = lower.schema();
    const auto& lowerExprs = lower.expressions();
    // Reads of each computed column of `lower` by `upper`.
    std::map<std::string, int> reads;
    auto countRead = [&](const std::string& column) { reads[column]++; };
    for (const auto& e : upper.expressions()) {
        if (const auto* name = e->columnName()) {
            countRead(*name);
        } else if (const auto* bound = e->bound()) {
            visit(*bound, [&](const creekdb::ExprPtr& x) {
                if (x->kind == ExprKind::COLUMN) {
                    countRead(x->name);
                }
            });
        } else if (!e->constant()) {
            return std::nullopt; // reads columns we cannot see
        }
    }
    for (const auto& [column, count] : reads) {
        const auto index = inputs.indexOf(column);
        if (index < 0) {
            return std::nullopt;
        }
        const auto& source = lowerExprs[static_cast<size_t>(index)];
        const bool computed = !source->columnName() && !source->constant();
        if (computed && count > 1) {
            return std::nullopt;
        }
    }
    std::vector<processor::ExprPtr> out;
    for (const auto& e : upper.expressions()) {
        if (const auto* name = e->columnName()) {
            out.push_back(lowerExprs[static_cast<size_t>(inputs.require(*name))]);
            continue;
        }
        if (e->constant()) {
            out.push_back(e);
            continue;
        }
        bool composable = true;
        auto tree = rewrite(*e->bound(), [&](const creekdb::ExprPtr& x) -> creekdb::ExprPtr {
            if (x->kind != ExprKind::COLUMN) {
                return x;
            }
            const auto& source = lowerExprs[static_cast<size_t>(inputs.require(x->name))];
            if (const auto* from = source->columnName()) {
                return expr::column(0, x->type, *from);
            }
            if (const auto* bound = source->bound()) {
                return *bound;
            }
            composable = false;
            return x;
        });
        if (!composable) {
            return std::nullopt;
        }
        out.push_back(processor::physicalExpr(tree, lower.child().schema()));
    }
    return out;
}

void fuse(processor::OperatorPtr& slot) {
    limits::checkStack("The query plan");
    for (size_t i = 0; i < slot->numChildren(); i++) {
        fuse(slot->childSlot(i));
    }
    while (auto* upper = dynamic_cast<processor::Projection*>(slot.get())) {
        auto* lower = dynamic_cast<processor::Projection*>(&upper->child());
        if (!lower) {
            break;
        }
        auto exprs = composeProjections(*upper, *lower);
        if (!exprs) {
            break;
        }
        const auto rows = upper->estimatedRows();
        slot = std::make_unique<processor::Projection>(std::move(lower->childSlot(0)), std::move(*exprs),
            upper->schema().names);
        slot->setEstimatedRows(rows);
    }
    while (auto* upper = dynamic_cast<processor::Filter*>(slot.get())) {
        auto* lower = dynamic_cast<processor::Filter*>(&upper->child());
        if (!lower || !upper->predicate()->bound() || !lower->predicate()->bound() ||
            (*upper->predicate()->bound())->mayThrow()) {
            break;
        }
        const auto rows = upper->estimatedRows();
        auto both = expr::andOf(*lower->predicate()->bound(), *upper->predicate()->bound());
        auto predicate = processor::physicalExpr(both, lower->child().schema());
        slot = std::make_unique<processor::Filter>(std::move(lower->childSlot(0)), std::move(predicate));
        slot->setEstimatedRows(rows);
    }
}

// ---- PL-25: accumulated hash joins ------------------------------------------------------------------
//
// A join whose probe side is much smaller than its build side (a hint can force this; estimates
// can change) materializes the probe side first and masks the build side's scan or extend with its
// keys, so that the hash table holds only rows that can match.

void accumulateProbeSides(processor::OperatorPtr& slot) {
    for (size_t i = 0; i < slot->numChildren(); i++) {
        accumulateProbeSides(slot->childSlot(i));
    }
    auto* join = dynamic_cast<processor::HashJoin*>(slot.get());
    if (!join || join->joinType() != processor::JoinType::INNER) {
        return;
    }
    const double probeRows = join->child(0).estimatedRows(), buildRows = join->child(1).estimatedRows();
    if (probeRows < 0 || buildRows < 0 || probeRows * 4 > buildRows) {
        return;
    }
    for (size_t k = 0; k < join->probeKeys().size(); k++) {
        const auto& schema = join->child(0).schema();
        const auto& probeKey = join->probeKeys()[k];
        if (schema.types[schema.require(probeKey)].id() != TypeID::INTERNAL_ID) {
            continue;
        }
        auto mask = std::make_shared<processor::SemiMask>();
        if (!join->child(1).acceptSemiMask(join->buildKeys()[k], mask)) {
            continue;
        }
        auto masker = std::make_unique<processor::SemiMasker>(std::move(join->childSlot(0)), probeKey, std::move(mask));
        masker->keepMaskAfterClose();
        masker->setEstimatedRows(probeRows);
        auto scan = std::make_unique<processor::SharedScan>(std::make_shared<processor::SharedTable>(std::move(masker)));
        scan->setEstimatedRows(probeRows);
        join->childSlot(0) = std::move(scan);
        return;
    }
}

// ---- PL-27: estimates and schemas after the rewrites ---------------------------------------------
//
// The planner estimates each operator as it builds it. Rewrites change what the operators below
// output: a predicate inside a scan, a semi-mask on a scan or an extend. This pass goes through the
// finished tree and makes the estimates true of it again: new operators get theirs, masked ones
// shrink, and everything above follows.

class CardinalityUpdater {
public:
    void update(PhysicalOperator& op) {
        if (auto* sub = op.printedSubplan()) {
            update(*sub);
        }
        const auto before = childRows(op);
        if (auto* join = dynamic_cast<processor::HashJoin*>(&op)) {
            // The build side runs first; what it holds limits the probe side's masked operator.
            update(op.child(1));
            if (auto* masker = dynamic_cast<processor::SemiMasker*>(&op.child(1))) {
                maskRows_[masker->mask().get()] = std::max(masker->child().estimatedRows(), 0.0);
            }
            update(op.child(0));
            (void)join;
        } else {
            for (size_t i = 0; i < op.numChildren(); i++) {
                update(op.child(i));
            }
        }
        auto rows = op.estimatedRows();
        if (rows < 0) {
            // Inserted by a rewrite: passes its input through.
            op.setEstimatedRows(op.numChildren() > 0 ? std::max(op.child(0).estimatedRows(), 0.0) : 0);
            return;
        }
        if (auto* scan = dynamic_cast<processor::ScanTable*>(&op)) {
            if (auto m = maskRows_.find(scan->semiMask().get()); m != maskRows_.end()) {
                op.setEstimatedRows(std::min(rows, m->second));
            }
            return;
        }
        if (op.numChildren() == 0) {
            return;
        }
        const auto name = op.name();
        if (name == "HashJoin") {
            return; // a mask removes only rows that would not have matched
        }
        // Blocking reductions keep at most their input; others scale with theirs.
        double scale = 1;
        for (size_t i = 0; i < op.numChildren(); i++) {
            if (before[i] > 0) {
                scale *= std::max(op.child(i).estimatedRows(), 0.0) / before[i];
            }
        }
        if (name == "HashAggregate" || name == "Distinct" || name == "Limit" || name == "TopK") {
            rows = std::min(rows, std::max(op.child(0).estimatedRows(), 0.0));
        } else {
            rows *= scale;
        }
        if (auto* extend = dynamic_cast<processor::Extend*>(&op)) {
            if (auto m = maskRows_.find(extend->neighborMask().get());
                m != maskRows_.end() && extend->neighborRows() > 0) {
                rows *= std::min(1.0, m->second / extend->neighborRows());
            }
        }
        op.setEstimatedRows(rows);
    }

private:
    static std::vector<double> childRows(const PhysicalOperator& op) {
        std::vector<double> rows;
        for (size_t i = 0; i < op.numChildren(); i++) {
            rows.push_back(op.child(i).estimatedRows());
        }
        return rows;
    }
    std::map<const processor::SemiMask*, double> maskRows_;
};

// A predicate inside a scan: the scan outputs what the filters resting on it keep.
void movePushedEstimates(PhysicalOperator& op) {
    if (auto* filter = dynamic_cast<processor::Filter*>(&op); filter && filter->pushedDown()) {
        auto* below = &op.child();
        while (true) {
            below->setEstimatedRows(op.estimatedRows());
            if (dynamic_cast<processor::ScanTable*>(below)) {
                break;
            }
            below = &below->child();
        }
    }
    if (auto* sub = op.printedSubplan()) {
        movePushedEstimates(*sub);
    }
    for (size_t i = 0; i < op.numChildren(); i++) {
        movePushedEstimates(op.child(i));
    }
}

// Every expression reads columns of its input, after all rewrites.
void checkSchemas(const PhysicalOperator& op) {
    auto check = [&](const processor::PhysicalExpr& e) {
        std::set<std::string> columns;
        if (!e.referencedColumns(columns)) {
            return;
        }
        for (const auto& c : columns) {
            if (!op.child().schema().contains(c)) {
                throw InternalException(op.name() + " reads column " + c + ", which is not in " +
                                        op.child().schema().toString());
            }
        }
    };
    if (const auto* p = dynamic_cast<const processor::Projection*>(&op)) {
        for (const auto& e : p->expressions()) {
            check(*e);
        }
    } else if (const auto* f = dynamic_cast<const processor::Filter*>(&op)) {
        check(*f->predicate());
    }
    if (const auto* sub = op.printedSubplan()) {
        checkSchemas(*sub);
    }
    for (size_t i = 0; i < op.numChildren(); i++) {
        checkSchemas(op.child(i));
    }
}

// ---- PL-65: memory budget ------------------------------------------------------------------------
//
// A blocking operator that is estimated not to fit partitions from the start, into enough ranges
// for each to fit, instead of discovering it past the budget with a count from what it saw so far.
// Operators still spill at run time when the estimate was too low.

int partitionsFor(double bytes, size_t budget) {
    const double each = std::max<double>(static_cast<double>(budget) / 2, 1);
    return static_cast<int>(std::clamp(std::ceil(bytes / each), 8.0, 256.0));
}

void planMemory(PhysicalOperator& op, size_t budget) {
    if (auto* sub = op.printedSubplan()) {
        planMemory(*sub, budget);
    }
    for (size_t i = 0; i < op.numChildren(); i++) {
        planMemory(op.child(i), budget);
    }
    auto inputBytes = [&](size_t child) {
        const auto& input = op.child(child);
        return std::max(input.estimatedRows(), 0.0) * rowWidth(input.schema());
    };
    auto planned = [&](double bytes, auto* target) {
        if (bytes > static_cast<double>(budget)) {
            target->planSpill(partitionsFor(bytes, budget));
            // Everything goes out and comes back.
            auto e = op.estimate();
            e.transferBytes = std::max(e.transferBytes, 0.0) + 2 * bytes;
            op.setEstimate(e);
        }
    };
    if (auto* join = dynamic_cast<processor::HashJoin*>(&op)) {
        planned(inputBytes(1), join);
    } else if (auto* sort = dynamic_cast<processor::OrderBy*>(&op); sort && sort->isFullSort()) {
        planned(inputBytes(0), sort);
    } else if (auto* distinct = dynamic_cast<processor::Distinct*>(&op)) {
        planned(inputBytes(0), distinct);
    } else if (auto* window = dynamic_cast<processor::Window*>(&op)) {
        planned(inputBytes(0), window);
    }
}

} // namespace

void runPlanPasses(processor::OperatorPtr& root, const PlanOptions& options) {
    if (options.optimize) {
        fuse(root);
    }
    if (options.optimize && options.semiMasks) {
        accumulateProbeSides(root);
    }
    processor::RewriteOptions rewrite;
    rewrite.intersect = options.optimize && options.intersect;
    rewrite.streams = options.streams;
    rewrite.devices = options.devices;
    rewrite.semiMasks = options.optimize && options.semiMasks;
    root = processor::rewritePlan(std::move(root), rewrite);
    movePushedEstimates(*root);
    CardinalityUpdater{}.update(*root);
    checkSchemas(*root);
    if (options.placement != "GPU") {
        markHost(*root);
    }
    if (options.optimize) {
        processor::ExecContext ctx;
        ctx.memoryBudget = options.memoryBudget;
        planMemory(*root, processor::operatorBudget(ctx));
    }
    annotateCosts(*root);
}

} // namespace creekdb::planner
