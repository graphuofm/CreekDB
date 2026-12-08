#pragma once

#include <optional>

#include <cudf/types.hpp>

#include "processor/physical_operator.h"
#include "processor/spill.h"

namespace creekdb::processor {

struct SortKey {
    std::string column;
    bool ascending = true;
    // NULL sorts as the largest value: last ascending, first descending. false (CY-95): as the smallest.
    bool nullsLargest = true;
    cudf::null_order nullOrder() const { return nullsLargest ? cudf::null_order::AFTER : cudf::null_order::BEFORE; }
};

// OP-13 ORDER BY, and OP-14 TOP-K when skip / limit are given. NULL sorts as SortKey says. The sort
// is stable. When batched, the input carries
// BATCH_COLUMN, which is the first sort key, and skip / limit apply per parameter set.
class OrderBy final : public PhysicalOperator {
public:
    OrderBy(OperatorPtr child, std::vector<SortKey> keys, int64_t skip = 0, int64_t limit = -1,
        bool batched = false);

    std::string name() const override {
        return limit_ >= 0 || skip_ > 0 || !skipColumn_.empty() || !limitColumn_.empty() || !skipParameter_.empty() ||
                       !limitParameter_.empty()
                   ? "TopK"
                   : "OrderBy";
    }
    std::string details() const override;
    bool drainsChild(size_t) const override { return true; }
    // Batched: SKIP / LIMIT per parameter set, read from a column of each row (the parameter
    // table's column, carried with the rows). Empty: the constant applies.
    void setPerRowBounds(std::string skipColumn, std::string limitColumn) {
        skipColumn_ = std::move(skipColumn);
        limitColumn_ = std::move(limitColumn);
    }
    // KERN-O4: SKIP / LIMIT given as parameters of a single execution: read from ExecContext::parameters
    // when the operator opens (a cached plan runs with other values). Empty: the constant applies.
    void setParameterBounds(std::string skipParameter, std::string limitParameter) {
        skipParameter_ = std::move(skipParameter);
        limitParameter_ = std::move(limitParameter);
    }
    // PL-65: a full sort the planner expects not to fit spills into this many ranges (the splitters
    // still come from the first budget's worth of rows).
    void planSpill(int partitions) { plannedPartitions_ = partitions; }
    bool isFullSort() const {
        return limit_ < 0 && skip_ <= 0 && skipColumn_.empty() && limitColumn_.empty() && skipParameter_.empty() &&
               limitParameter_.empty();
    }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    int plannedPartitions_ = 0;
    // Sorts chunk and keeps rows [skip, skip + limit) (per parameter set when batched).
    Chunk sortAndCut(const Chunk& chunk, int64_t skip, int64_t limit) const;
    // EE-30: a full sort whose input exceeds the memory budget is range-partitioned into host
    // memory by splitters sampled from the first budget's worth of rows; partitions are sorted and
    // returned in order.
    std::unique_ptr<SpillPartitions> spilled_;
    int partition_ = -1;
    int spilledCount_ = 0;
public:
    int spilledPartitions() const { return spilledCount_; }
private:

    std::vector<SortKey> keys_;
    int64_t skip_, limit_;
    bool batched_;
    bool done_ = false;
    std::string skipColumn_, limitColumn_;
    std::string skipParameter_, limitParameter_;
};

// The value of a SKIP / LIMIT parameter of this execution (`what`: "skip" or "limit"), checked as the planner
// checks a constant (KERN-O4).
int64_t rowCountParameter(const ExecContext& ctx, const std::string& name, const char* what);
// A SKIP / LIMIT count of any integer type; negative, NULL or not an integer: the "non-negative integer" error.
// Counts past INT64_MAX are INT64_MAX (no table has that many rows).
int64_t rowCountValue(const Value& v, const char* what);

// OP-15: SKIP / LIMIT without ORDER BY. Rows are counted in arrival order (per parameter set when
// batched); once the limit is reached (not batched) the operator stops pulling its input.
class Limit final : public PhysicalOperator {
public:
    Limit(OperatorPtr child, int64_t skip, int64_t limit, bool batched = false);

    std::string name() const override { return "Limit"; }
    std::string details() const override;
    // Batched: SKIP / LIMIT per parameter set from columns of the rows (see OrderBy).
    void setPerRowBounds(std::string skipColumn, std::string limitColumn) {
        skipColumn_ = std::move(skipColumn);
        limitColumn_ = std::move(limitColumn);
    }
    // KERN-O4: see OrderBy::setParameterBounds.
    void setParameterBounds(std::string skipParameter, std::string limitParameter) {
        skipParameter_ = std::move(skipParameter);
        limitParameter_ = std::move(limitParameter);
    }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    std::string skipParameter_, limitParameter_;
    int64_t skip_, limit_;
    bool batched_;
    int64_t seen_ = 0;
    std::string skipColumn_, limitColumn_;
    // Rows of each parameter set seen so far (INT64, batchSize rows, on the device).
    std::unique_ptr<cudf::column> seenPerQuery_;
};

// DISTINCT over all columns (used for RETURN DISTINCT, WITH DISTINCT and UNION). NULLs are equal.
class Distinct final : public PhysicalOperator {
public:
    explicit Distinct(OperatorPtr child);
    std::string name() const override { return "Distinct"; }
    std::string details() const override;
    bool drainsChild(size_t) const override { return true; }
    int spilledPartitions() const { return spilledCount_; }
    // PL-65: the planner expects its input not to fit: hash-partition from the start.
    void planSpill(int partitions) { plannedPartitions_ = partitions; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    bool done_ = false;
    int plannedPartitions_ = 0;
    // EE-30: past the memory budget rows are hash-partitioned into host memory on all columns
    // (equal rows meet in one partition) and each partition is deduplicated on its own.
    std::unique_ptr<SpillPartitions> spilled_;
    int partition_ = -1;
    int spilledCount_ = 0;
};

// OP-16 UNION ALL: the rows of every child in turn. Children have the same column types; the
// output takes the names given.
class UnionAll final : public PhysicalOperator {
public:
    UnionAll(std::vector<OperatorPtr> inputs, std::vector<std::string> names);
    std::string name() const override { return "UnionAll"; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    size_t current_ = 0;
};

} // namespace creekdb::processor
