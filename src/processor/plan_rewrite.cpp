#include "processor/plan_rewrite.h"
#include "common/limits.h"

#include <algorithm>
#include <map>
#include <set>

#include "processor/operator/extend.h"
#include "processor/operator/filter.h"
#include "processor/operator/hash_join.h"
#include "processor/operator/intersect.h"
#include "processor/operator/morsel_driver.h"
#include "processor/operator/projection.h"
#include "processor/operator/scan.h"
#include "processor/operator/semi_mask.h"
#include "processor/physical_expr.h"

namespace creekdb::processor {

namespace {

// OP-09. The planner closes a cycle with an extend to a temporary and an equality with the node
// the cycle started from:
//   Filter(x = a) <- Extend(v -> x via r2) <- [Gather, Filter]* <- Extend(u -> v via r1) <- input
// which walks every path u -> v -> x. Instead the new node v must be adjacent to both u and a:
//   [Gather, Filter]* <- Intersect(v from u via r1, a via r2) <- input
// Column positions above stay as they were through a projection on top. A further closing edge on
// the same v (cliques) sees that Intersect below and becomes one more arm.
void closeCycles(OperatorPtr& slot) {
    limits::checkStack("The query plan");
    for (size_t i = 0; i < slot->numChildren(); i++) {
        closeCycles(slot->childSlot(i));
    }
    auto* filter = dynamic_cast<Filter*>(slot.get());
    if (!filter) {
        return;
    }
    std::string left, right;
    if (!filter->predicate()->equalityColumns(left, right)) {
        return;
    }
    auto* closing = dynamic_cast<Extend*>(&filter->child());
    if (!closing || closing->adjacency().size() != 1 || !closing->hasRel()) {
        return;
    }
    const auto& temporary = closing->dstName();
    if (left != temporary && right != temporary) {
        return;
    }
    const std::string other = left == temporary ? right : left;
    const std::string node = closing->sourceColumn();
    // Down to the extend that produces the node, or an Intersect that already does.
    std::vector<PhysicalOperator*> between;
    std::vector<PhysicalOperator*> chain; // `between` and the projections, top down
    PhysicalOperator* below = &closing->child();
    while (true) {
        if (dynamic_cast<GatherProperties*>(below)) {
            between.push_back(below);
        } else if (auto* f = dynamic_cast<Filter*>(below)) {
            std::set<std::string> columns;
            if (!f->predicate()->referencedColumns(columns) || !f->predicate()->rebind(f->schema())) {
                return;
            }
            between.push_back(below);
        } else if (auto* p = dynamic_cast<Projection*>(below)) {
            // Only the projection a rewrite left: it moves columns, and it is rebuilt on top.
            for (const auto& e : p->expressions()) {
                if (!e->columnName()) {
                    return;
                }
            }
        } else {
            break;
        }
        chain.push_back(below);
        below = &below->child();
    }
    // What a name means under the projections from position `from` of the chain on.
    const auto resolveFrom = [&](size_t from, std::string name) {
        for (size_t i = from; i < chain.size(); i++) {
            if (auto* p = dynamic_cast<Projection*>(chain[i])) {
                const auto at = p->schema().indexOf(name);
                if (at < 0) {
                    return name;
                }
                name = *p->expressions()[static_cast<size_t>(at)]->columnName();
            } else if (auto* g = dynamic_cast<GatherProperties*>(chain[i])) {
                for (const auto& c : g->columns()) {
                    if (c.name == name) {
                        return name; // produced here, not renamed from below
                    }
                }
            }
        }
        return name;
    };
    const auto resolve = [&](const std::string& name) { return resolveFrom(0, name); };
    // The operators between are rebuilt without the projections: they keep reading the same names
    // only if no projection below them renames those.
    for (size_t i = 0; i < chain.size(); i++) {
        std::set<std::string> reads;
        if (auto* g = dynamic_cast<GatherProperties*>(chain[i])) {
            reads.insert(g->idColumn());
        } else if (auto* f = dynamic_cast<Filter*>(chain[i])) {
            f->predicate()->referencedColumns(reads);
        }
        for (const auto& name : reads) {
            if (resolveFrom(i + 1, name) != name) {
                return;
            }
        }
    }
    const auto& spec = closing->adjacency()[0];
    auto* existing = dynamic_cast<Intersect*>(below);
    auto* firstExtend = dynamic_cast<Extend*>(below);
    if (!existing && !firstExtend) {
        return;
    }
    const auto& lowerDst = existing ? existing->dstName() : firstExtend->dstName();
    const auto& lowerInput = below->child().schema();
    // The new node is the one the lower operator produces. The closing edge either starts from it
    // (seen from its far end, the other node reaches it) or ends in it (its start reaches it).
    IntersectArm arm;
    uint16_t dstTable = 0;
    if (lowerDst == resolve(node) && lowerInput.contains(resolve(other))) {
        arm = {resolve(other), AdjacencySpec{spec.connection, spec.dstTable, spec.srcTable, !spec.backward, spec.snapshot},
            closing->relName()};
        dstTable = spec.srcTable;
    } else if (lowerDst == resolve(other) && lowerInput.contains(resolve(node))) {
        arm = {resolve(node), spec, closing->relName()};
        dstTable = spec.dstTable;
    } else {
        return;
    }
    if (existing) {
        if (existing->numArms() >= Intersect::MAX_ARMS || existing->armDstTable() != dstTable) {
            return;
        }
    } else if (firstExtend->adjacency().size() != 1 || !firstExtend->hasRel() ||
               firstExtend->adjacency()[0].dstTable != dstTable) {
        return;
    }
    const auto resolved = resolve(other);
    // Find the operator owning `below`, to take it out of the tree.
    PhysicalOperator* owner = closing;
    while (&owner->child() != below) {
        owner = &owner->child();
    }
    OperatorPtr bottom;
    if (existing) {
        bottom = std::move(owner->childSlot(0));
        existing->addArm(std::move(arm));
    } else {
        std::vector<IntersectArm> arms;
        arms.push_back({firstExtend->sourceColumn(), firstExtend->adjacency()[0], firstExtend->relName()});
        arms.push_back(std::move(arm));
        bottom = std::make_unique<Intersect>(std::move(firstExtend->childSlot(0)), std::move(arms), lowerDst);
    }
    bottom->setEstimatedRows(filter->estimatedRows());
    // The operators between, innermost first, bound to the new positions.
    OperatorPtr current = std::move(bottom);
    for (auto it = between.rbegin(); it != between.rend(); ++it) {
        if (auto* g = dynamic_cast<GatherProperties*>(*it)) {
            auto rebuilt = std::make_unique<GatherProperties>(std::move(current), g->idColumn(), g->tables(), g->columns());
            rebuilt->setEstimatedRows(filter->estimatedRows());
            current = std::move(rebuilt);
        } else {
            auto* f = static_cast<Filter*>(*it);
            auto predicate = f->predicate()->rebind(current->schema());
            auto rebuilt = std::make_unique<Filter>(std::move(current), std::move(predicate));
            rebuilt->setEstimatedRows(filter->estimatedRows());
            current = std::move(rebuilt);
        }
    }
    // The columns above expect the filter's schema; the temporary is the node it was compared with.
    std::vector<ExprPtr> exprs;
    std::vector<std::string> names;
    for (size_t i = 0; i < filter->schema().size(); i++) {
        const auto& name = filter->schema().names[i];
        exprs.push_back(columnRef(name == temporary ? resolved : resolve(name), filter->schema().types[i]));
        names.push_back(name);
    }
    auto top = std::make_unique<Projection>(std::move(current), std::move(exprs), std::move(names));
    top->setEstimatedRows(filter->estimatedRows());
    slot = std::move(top);
}

// Filters resting on a scan, however many: each runs inside the scan, in plan order (innermost
// first), so that a later predicate never sees a row an earlier one dropped.
void pushFilters(PhysicalOperator& op) {
    for (size_t i = 0; i < op.numChildren(); i++) {
        pushFilters(op.child(i));
    }
    auto* filter = dynamic_cast<Filter*>(&op);
    if (!filter || filter->predicate()->constant()) {
        return;
    }
    PhysicalOperator* below = &filter->child();
    while (auto* f = dynamic_cast<Filter*>(below)) {
        below = &f->child();
    }
    if (auto* scan = dynamic_cast<ScanTable*>(below)) {
        if (scan->schema().names == filter->schema().names && scan->pushPredicate(filter->predicate())) {
            filter->markPushedDown();
        }
    }
}

// A hash join whose probe rows must match: its build side's INTERNAL_ID key passes a mask to the
// scan or extend that produces the same key on the probe side.
void addSemiMasks(PhysicalOperator& op) {
    for (size_t i = 0; i < op.numChildren(); i++) {
        addSemiMasks(op.child(i));
    }
    auto* join = dynamic_cast<HashJoin*>(&op);
    if (!join || (join->joinType() != JoinType::INNER && join->joinType() != JoinType::SEMI)) {
        return;
    }
    // PL-25: a bitmap of every node table and a test per probe chunk pay off when the build side
    // can rule out much of the probe side; a build side as large as the probe side rarely does.
    const double buildRows = join->child(1).estimatedRows(), probeRows = join->child(0).estimatedRows();
    if (buildRows >= 0 && probeRows >= 0 && buildRows * 2 > probeRows) {
        return;
    }
    const auto& buildSchema = join->child(1).schema();
    for (size_t k = 0; k < join->probeKeys().size(); k++) {
        const auto& buildKey = join->buildKeys()[k];
        if (buildSchema.types[buildSchema.require(buildKey)].id() != TypeID::INTERNAL_ID) {
            continue;
        }
        auto mask = std::make_shared<SemiMask>();
        if (join->child(0).acceptSemiMask(join->probeKeys()[k], mask)) {
            auto& slot = join->childSlot(1);
            slot = std::make_unique<SemiMasker>(std::move(slot), buildKey, std::move(mask));
        }
        return; // one mask per join
    }
}

// The largest pipelines a morsel driver can run.
void driveMorsels(OperatorPtr& slot, int streams, const std::vector<int>& devices) {
    if (MorselDriver::canDrive(*slot, devices.size() > 1)) {
        slot = std::make_unique<MorselDriver>(std::move(slot), streams, devices);
        return;
    }
    for (size_t i = 0; i < slot->numChildren(); i++) {
        driveMorsels(slot->childSlot(i), streams, devices);
    }
}

} // namespace

OperatorPtr rewritePlan(OperatorPtr root, const RewriteOptions& options) {
    if (options.intersect) {
        closeCycles(root);
    }
    pushFilters(*root);
    if (options.semiMasks) {
        addSemiMasks(*root);
    }
    if (options.streams > 1 || options.devices.size() > 1) {
        driveMorsels(root, std::max(options.streams, static_cast<int>(options.devices.size())), options.devices);
    }
    return PhysicalOperator::insertFlattens(std::move(root));
}

} // namespace creekdb::processor
