#pragma once

#include <memory>

#include "processor/physical_operator.h"
#include "processor/spill.h"

namespace creekdb {
struct Expr; // expression/expr.h
}

namespace creekdb::processor {

// CUSTOM: an aggregate registered by another module (expression/aggregate.h AggregateImpl).
enum class AggKind : uint8_t { COUNT_STAR, COUNT, SUM, AVG, MIN, MAX, COLLECT, CUSTOM };

const char* aggKindName(AggKind kind);

struct AggregateSpec {
    AggKind kind;
    std::string input; // input column; empty for COUNT_STAR
    bool distinct = false;
    std::string output;
    LogicalType type; // result type; the cuDF result is cast to it
    // The bound AGGREGATE expression; built from kind / input type when null (required for CUSTOM).
    std::shared_ptr<const creekdb::Expr> aggregate = nullptr;
};

// OP-12: hash aggregate on the expression module's GPU aggregates (expression/aggregate.h: exact
// integer SUM, DISTINCT for every aggregate, canonical floating-point sums, custom aggregates of
// other modules). Output: the key columns, then one column per aggregate.
// Factorized input is aggregated at the deepest level the keys and arguments live on: COUNT uses
// segment lengths and multiplicities instead of expanding (guide OP-12).
// EE-30: states past the memory budget are hash-partitioned by key to host memory and merged and
// finalized partition by partition.
// NULL keys form their own group. COUNT ignores NULL inputs, COUNT_STAR counts rows, COLLECT
// skips NULLs. With no keys the result has exactly one row, also for empty input (COUNT = 0,
// everything else NULL).
// batchGroups > 0 marks a global aggregate of a batched query: the only key is BATCH_COLUMN and
// the result has exactly one row per parameter set 0..batchGroups-1, in that order.
class HashAggregate final : public PhysicalOperator {
public:
    HashAggregate(OperatorPtr child, std::vector<std::string> keys,
        std::vector<AggregateSpec> aggregates, int64_t batchGroups = 0);

    std::string name() const override { return "HashAggregate"; }
    std::string details() const override;
    bool readsFactorized(size_t) const override { return streamable(); }
    bool drainsChild(size_t) const override { return true; }
    int spilledPartitions() const { return spilledCount_; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    struct Streaming;
    std::unique_ptr<cudf::table> aggregate(const cudf::table_view& input);
    // The output from the group keys and one result column per aggregate (casts, defaults for
    // empty global aggregates, one row per query when batched).
    std::unique_ptr<cudf::table> finish(std::unique_ptr<cudf::table> groupKeys,
        std::vector<std::unique_ptr<cudf::column>> aggColumns);
    bool streamable() const;
    bool weightable() const;
    std::optional<Chunk> runStreaming(ExecContext& ctx);
    std::optional<Chunk> runBlocking(ExecContext& ctx);
    void addFactorized(FactorizedChunk chunk, Streaming& st, ExecContext& ctx);
    std::vector<std::string> neededColumns() const;

    std::vector<std::string> keys_;
    std::vector<AggregateSpec> aggregates_;
    int64_t batchGroups_;
    bool done_ = false;
    bool deterministic_ = false;

    // EE-30: spilled states or rows, one partition at a time.
    std::unique_ptr<SpillPartitions> spilled_;
    int partition_ = -1;
    int spilledCount_ = 0;
    std::vector<size_t> stateCounts_; // state columns per aggregate
    bool spilledRows_ = false;        // the partitions hold input rows rather than states
    std::unique_ptr<cudf::table> spillLike_;
};

} // namespace creekdb::processor
