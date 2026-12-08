#pragma once

#include <memory>
#include <optional>

#include <cudf/column/column.hpp>

#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// A bound of a range join: build.key > value (or >=), build.key < value (or <=).
struct RangeBound {
    ExprPtr value; // over the probe side
    bool inclusive = false;
};

// Range join: probe rows (child 0, streamed) paired with the build rows (child 1, drained and
// sorted by `buildKey` once) whose key lies between the probe row's bounds. Each probe row finds
// its range by binary search and the pairs are expanded with repeat / gather, so the work is
// O(probe log build + output) instead of a cross product. Rows with a NULL key or bound pair with
// nothing. Output: probe columns, then build columns, in pieces of at most a bounded number of rows
// (a long sequence of snapshots pairs far more rows than fit at once; what follows reduces them).
class RangeJoin final : public PhysicalOperator {
public:
    RangeJoin(OperatorPtr probe, OperatorPtr build, std::string buildKey, std::optional<RangeBound> lower,
        std::optional<RangeBound> upper);
    std::string name() const override { return "RangeJoin"; }
    std::string details() const override;

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    std::string buildKey_;
    std::optional<RangeBound> lower_, upper_;
    Chunk sorted_; // build rows with a non-NULL key, ascending by key
    // The probe chunk being expanded and its ranges; rows before nextRow_ have been emitted.
    std::optional<Chunk> probe_;
    std::unique_ptr<cudf::column> start_, counts_, prefix_;
    cudf::size_type nextRow_ = 0;
};

} // namespace creekdb::processor
