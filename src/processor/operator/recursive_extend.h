#pragma once

#include <functional>
#include <optional>

#include "graph/recursive.h"
#include "processor/graph_reader.h"
#include "processor/operator/semi_mask.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// Variable-length and shortest-path patterns (OP-20 through graph::recursiveExtend): for every
// input row, one output row per path from its source node (the INTERNAL_ID in srcColumn): the
// input row, the destination's INTERNAL_ID, and optionally the path length and its cost (weighted
// modes). Rows that stand for several equal paths (WALK counting) are repeated.
// EE-30: an input chunk whose paths do not fit in device memory is computed a slice of source rows
// at a time, halving on failure; one source's paths are split further by their first hop.
class RecursiveExtend final : public PhysicalOperator {
public:
    RecursiveExtend(OperatorPtr child, std::string srcColumn, graph::RecursiveGraph graph,
        graph::RecursiveOptions options, graph::RecursiveIds ids, std::string dstName,
        std::string lengthName, std::string costName, std::string label);

    std::string name() const override { return "RecursiveExtend"; }
    std::string details() const override;
    // Builds the graph and ids when the operator opens (after its input ran).
    using Resolver = std::function<void(ExecContext&, graph::RecursiveGraph&, graph::RecursiveIds&,
        std::vector<std::shared_ptr<const void>>& owners)>;
    void setResolver(Resolver resolver) { resolver_ = std::move(resolver); }
    // The resolver runs a plan that is not one of the children (a node predicate with a subquery).
    void keepsHiddenPlan() { hiddenPlan_ = true; }
    // OPS-05 / KERN-O4: whether a cached plan may run this operator again. open() resets every member a
    // run changes (input, slices, first-hop classes) and the resolver builds the graph, ids, masks and
    // owners again from the execution's reader and parameters; without a resolver the graph was fixed
    // when planned, and a hidden plan is not checked.
    bool reusable() const { return resolver_ && !hiddenPlan_; }
    // Also output each path's intermediate nodes and its rels (LIST of INTERNAL_ID); every row is
    // then one path.
    void trackPaths(std::string nodesName, std::string relsName);
    // The search runs from the pattern's right end: nodes and rels are then listed from right to
    // left, and this puts them in the pattern's order.
    void reversePaths() { reversePaths_ = true; }
    // Keep only paths ending in these node tables. Done here, not by a Filter above: a filter over
    // factorized rows only selects, and operators above would still see the other tables' ids.
    void keepDestinationTables(std::vector<int64_t> tables) { destinationTables_ = std::move(tables); }
    // The pattern's other end is bound already (the INTERNAL_ID in `column` of the input): a row
    // keeps only its paths ending there, so dstName repeats that node. The search runs once per
    // distinct source of a chunk whatever the targets are (a batch of point-to-point queries from one
    // node is one traversal), and stops when the targets asked of a source are answered.
    void setTargetColumn(std::string column);
    // Owners of the arrays the graph views point to.
    void keepAlive(std::shared_ptr<const void> owner) { owners_.push_back(std::move(owner)); }
    // OP-18: a row standing for several equal paths keeps its multiplicity until a reader expands it.
    bool factorizes() const override { return true; }
    bool readsFactorized(size_t i) const override { return i == 0; }
    // CY-90: a plan whose rows the resolver reads when this operator opens. It is a child, so that the
    // plan passes and EXPLAIN see it. Returns its index among them.
    size_t addOpenPlan(OperatorPtr plan) {
        children_.push_back(std::move(plan));
        return children_.size() - 1;
    }
    bool drainsChild(size_t i) const override { return i > 0; }
    // KERN-E10: ALL_PATHS stops searching once this many rows are produced (RecursiveOptions::pathLimit).
    void needRows(int64_t rows) override { rowLimit_ = rows; }
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) override {
        return child().schema().contains(column) && child().acceptSemiMask(column, mask);
    }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    // The next piece of the current input's paths; SOURCE column relative to the input. Null when
    // that input is done.
    std::unique_ptr<cudf::table> nextPaths(ExecContext& ctx);
    void startInput(std::shared_ptr<cudf::column> sources, std::shared_ptr<cudf::column> targets);
    bool counted() const;
    // counted(), and the last result of nextPaths has rows standing for more than one path.
    bool repeatsRows() const { return counted() && !unitPaths_; }
    bool unitPaths_ = false;
    int64_t rowLimit_ = -1; // needRows of this run
    int64_t rowsOut_ = 0;   // rows produced so far in this run (at least)
    std::shared_ptr<cudf::column> sources_;
    std::shared_ptr<cudf::column> targets_; // with targetColumn_: one per source
    cudf::size_type position_ = 0;
    cudf::size_type sliceRows_ = 0;
    // First-hop classes {n, k} (neighbor mod n == k) left for the current slice; empty = all at once.
    std::vector<std::pair<int64_t, int64_t>> classes_;
    bool firstClassDone_ = false;
    // KERN-E10: the current class (or slice) passed graph::pathBudget(): it runs again without the cap.
    bool overBudget_ = false;
    static constexpr int64_t kBudgetClasses = 8; // first-hop classes after the first budget failure
    std::optional<Chunk> flatInput_;
    std::optional<FactorizedChunk> factorizedInput_;

    std::string srcColumn_;
    std::string targetColumn_;
    bool reversePaths_ = false;
    std::vector<int64_t> destinationTables_;
    graph::RecursiveGraph graph_;
    graph::RecursiveOptions options_;
    std::optional<bool> ranDense_; // what the last run used (shown by PROFILE)
    graph::RecursiveIds ids_;
    bool withLength_, withCost_;
    std::string label_;
    std::vector<std::shared_ptr<const void>> owners_;
    Resolver resolver_;
    bool hiddenPlan_ = false;
};

} // namespace creekdb::processor
