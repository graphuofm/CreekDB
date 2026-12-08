#pragma once

#include <memory>
#include <optional>
#include <source_location>
#include <string>
#include <vector>

#include "common/cudf_types.h"
#include "processor/chunk_util.h"
#include "processor/exec_context.h"
#include "processor/factorized.h"

namespace creekdb::processor {

// Counters for PROFILE (PL-41).
struct OperatorStats {
    // Tuples: a factorized chunk counts the rows it stands for.
    uint64_t rowsOut = 0;
    uint64_t chunksOut = 0;
    // Wall time spent in this operator and its children (open + next), milliseconds. Exact only
    // under PROFILE, where the stream is synchronized after each call.
    double inclusiveMs = 0;
    // Device memory in use when the operator last returned, bytes.
    uint64_t memoryAfter = 0;
    // Most device memory seen in use while this operator or its children ran, bytes.
    uint64_t memoryPeak = 0;
    // PROFILE only: device time between CUDA events around the calls, and bytes copied between host
    // and device meanwhile; both include the children.
    double deviceMs = 0;
    uint64_t bytesMoved = 0;
};

// The planner's cost estimate of an operator (PL-40, PL-61); negative when not estimated.
struct OperatorEstimate {
    double bytes = -1;         // bytes its kernels move on the device
    double kernels = -1;       // kernel launches
    double transferBytes = -1; // bytes that cross into the device
    double ms = -1;            // predicted time
};

// A pull-based physical operator (EE-20): open(), next() until it returns nullopt, close().
// Chunks flow as cuDF tables on the device. next() never returns an empty chunk.
// Blocking operators (hash-join build, aggregate, sort) drain their input in open() or on the
// first next().
//
// Every operator carries the planner's estimate of its output rows; when the issue ledger is on,
// an operator that finishes with an actual row count more than 10x off records a
// CARDINALITY_ERROR (src/common/issue_ledger.h).
class PhysicalOperator {
public:
    // loc: where the concrete operator is implemented (reported in ledger entries).
    PhysicalOperator(Schema schema, std::vector<std::unique_ptr<PhysicalOperator>> children,
        std::source_location loc = std::source_location::current());
    // For operators whose schema depends on their children: set schema_ in the constructor body
    // (function arguments are evaluated in unspecified order, so a child cannot be both moved
    // into the children list and asked for its schema in the same call).
    explicit PhysicalOperator(std::vector<std::unique_ptr<PhysicalOperator>> children,
        std::source_location loc = std::source_location::current())
        : PhysicalOperator(Schema{}, std::move(children), loc) {}
    virtual ~PhysicalOperator();
    PhysicalOperator(const PhysicalOperator&) = delete;
    PhysicalOperator& operator=(const PhysicalOperator&) = delete;

    void open(ExecContext& ctx);
    std::optional<Chunk> next(ExecContext& ctx);
    // EE-03: the next rows without expanding them. Works on every operator: those that do not
    // factorize hand out their flat chunks as one level. Use one of next / nextFactorized per
    // execution; ExecContext::factorize off makes this the flat path as well.
    std::optional<FactorizedChunk> nextFactorized(ExecContext& ctx);
    void close();
    // OPS-05: the plan runs again (plan cache). open() resets what an execution changes, except whether
    // an operator reported that it finished (CFG-07): a pipeline copy opens once per morsel. Also resets
    // printed subplans, and what resetShared() says.
    void resetForReuse();

    // Output may hold factors (selection vectors, unexpanded levels) worth keeping.
    virtual bool factorizes() const { return false; }
    // Child i may be read with nextFactorized; otherwise a Flatten goes in between when it factorizes.
    virtual bool readsFactorized(size_t i) const {
        (void)i;
        return false;
    }
    // OP-07: puts a Flatten between every factorizing child and a parent that reads flat chunks
    // (once per plan, after the tree is built; the root counts as such a parent).
    static std::unique_ptr<PhysicalOperator> insertFlattens(std::unique_ptr<PhysicalOperator> root);
    // OP-10: rows of this operator's output whose INTERNAL_ID column `column` is not in the mask
    // can never be used: drop them as early as possible. Returns whether this operator or one below
    // takes the mask. Operators whose output must not lose rows keep the default.
    virtual bool acceptSemiMask(const std::string& column, const std::shared_ptr<class SemiMask>& mask) {
        (void)column;
        (void)mask;
        return false;
    }
    // KERN-E10: the parent reads at most the first `rows` rows of this operator's output (-1: all), and
    // says so again whenever it opens. Operators that keep rows one to one and in order pass it on; a
    // producer may then stop early (RecursiveExtend). Called after open.
    virtual void needRows(int64_t rows) { (void)rows; }
    // For plan rewrites.
    std::unique_ptr<PhysicalOperator>& childSlot(size_t i) { return children_[i]; }
    // EE-21: this operator can run in several copies at once: it streams, keeps no state between
    // chunks that copies would have to share, and its expressions give the same value wherever and
    // whenever they run.
    virtual bool cloneable() const { return false; }
    // A copy of this operator and its children (operators with cloneable()).
    virtual std::unique_ptr<PhysicalOperator> clonePipeline() const { return nullptr; }
    // Adds another copy's counters to this operator's and, pairwise, to its children's.
    void addStatsFrom(const PhysicalOperator& other);

    // Output columns.
    const Schema& schema() const { return schema_; }
    virtual std::string name() const = 0;
    // Operator parameters for EXPLAIN, e.g. the predicate of a filter.
    virtual std::string details() const { return {}; }
    // Where the operator runs (PL-40, PL-60). Everything is on the GPU except host-only operators
    // and what the placement pass marks.
    virtual const char* device() const { return placement_ ? placement_ : "GPU"; }
    void setPlacement(const char* device) { placement_ = device; }

    // Planner's estimate of the rows this operator outputs; negative when unknown.
    void setEstimatedRows(double rows) { estimatedRows_ = rows; }
    double estimatedRows() const { return estimatedRows_; }
    void setEstimate(const OperatorEstimate& estimate) { estimate_ = estimate; }
    const OperatorEstimate& estimate() const { return estimate_; }
    // Position in the plan (pre-order), assigned by numberOperators(); shown as Name#id.
    int id() const { return id_; }
    // EE-20: whether child i is drained before this operator produces anything (hash-join build,
    // aggregate, sort): the child's pipeline ends in a sink here.
    virtual bool drainsChild(size_t i) const {
        (void)i;
        return false;
    }
    // Pipeline number, assigned by numberOperators(): operators that stream into each other share
    // one; the plan's root is pipeline 0.
    int pipeline() const { return pipeline_; }
    // Numbers this operator and its descendants in pre-order from first; returns the next id.
    int numberOperators(int first = 0);

    // A subplan this operator reads that is not one of its children (a shared materialized
    // input); shown under the operator in EXPLAIN.
    virtual PhysicalOperator* printedSubplan() const { return nullptr; }

    size_t numChildren() const { return children_.size(); }
    PhysicalOperator& child(size_t i = 0) const { return *children_[i]; }
    // Reads a tuple count still being summed on the device first (GPU-B1).
    const OperatorStats& stats() const;
    // Some operator below writes: such subtrees open first, because writes run when they open and
    // readers fetch adjacency when they open (CY-34).
    virtual bool containsWrites() const;

    // The plan tree, one operator per line, indented (EXPLAIN); with withStats the PROFILE
    // counters (rows, inclusive and exclusive time, memory) are added.
    std::string printTree(bool withStats = false) const;
    // EXPLAIN LOGICAL: the plan as logical operators (SCAN, INDEX_SCAN, EXTEND, FILTER, HASH_JOIN,
    // AGGREGATE, ...) with estimated rows; operators that only fetch properties or feed a dummy
    // row are folded into their neighbours.
    std::string printLogical() const;

protected:
    // OPS-05: state shared beyond this operator that the last execution may have left (SharedTable).
    virtual void resetShared() {}
    // Default: open / close every child.
    virtual void openImpl(ExecContext& ctx);
    virtual std::optional<Chunk> nextImpl(ExecContext& ctx) = 0;
    // Default: the flat chunk of nextImpl as one level.
    virtual std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx);
    virtual void closeImpl();

    // A chunk with this operator's schema.
    Chunk output(std::unique_ptr<cudf::table> table) const { return makeChunk(std::move(table), schema_); }
    // Pulls every chunk from a child and concatenates them (empty chunk of its schema if none).
    Chunk drainChild(size_t i, ExecContext& ctx);
    // The child's next rows: factorized when the query allows it, one flat level otherwise.
    std::optional<FactorizedChunk> pullFactorized(size_t i, ExecContext& ctx);

    Schema schema_;
    std::vector<std::unique_ptr<PhysicalOperator>> children_;

private:
    void printTree(std::string& out, int depth, bool withStats) const;
    void printLogical(std::string& out, int depth) const;
    int assignPipelines(int current, int next);
    void checkCardinality(ExecContext& ctx);
    void checkCardinalityNow(const PhysicalOperator* plan);
    // GPU-B1: tuple counts of factorized chunks are summed on the device and read once, when the operators
    // close (or open again, or their stats are read): one wait for the whole plan instead of one per chunk.
    // Cardinality checks that need them run then.
    bool anyPending() const;
    void settleCounts() const;
    void runDeferredChecks();
    void releaseCounters();
    void settlePending() noexcept;

    mutable OperatorStats stats_;
    mutable std::unique_ptr<gpu::DeferredTotal> pendingTuples_;
    bool cardinalityDeferred_ = false;
    const PhysicalOperator* deferredPlan_ = nullptr;
    bool finishedReported_ = false; // CFG-07
    double estimatedRows_ = -1;
    OperatorEstimate estimate_;
    const char* placement_ = nullptr;
    int id_ = -1;
    int pipeline_ = 0;
    bool finished_ = false;
    std::source_location location_;
};

using OperatorPtr = std::unique_ptr<PhysicalOperator>;

// OP-07 FLATTEN: expands factorized input into flat chunks (segmented expansion through the chain
// of levels; repeated rows for multiplicities).
class Flatten final : public PhysicalOperator {
public:
    explicit Flatten(OperatorPtr child);
    std::string name() const override { return "Flatten"; }
    void needRows(int64_t rows) override { child().needRows(rows); }
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<class SemiMask>& mask) override {
        return child().acceptSemiMask(column, mask);
    }

protected:
    // A Limit above may have stopped pulling: what is left of the last chunk is not this run's.
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    FlattenCursor cursor_;
};

template<typename... Ops>
std::vector<OperatorPtr> children(Ops&&... ops) {
    std::vector<OperatorPtr> v;
    (v.push_back(std::forward<Ops>(ops)), ...);
    return v;
}

} // namespace creekdb::processor
