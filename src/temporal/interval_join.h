#pragma once

// TE-03 / TO-07: interval join on the GPU: pairs of rows whose PERIODs overlap (a non-empty
// intersection), the join under `VALID_PERIOD(a) OVERLAPS VALID_PERIOD(b)` and under SEQUENCED queries
// over elements no relationship connects. Two algorithms, chosen per input by counting the row pairs
// each would compare (both counts cost one sort and one sweep):
//   SORT_SCAN  the build side sorted by start, with the running maximum of its ends: each probe row
//              binary-searches its candidates and tests them;
//   BUCKET     time cut into buckets; every period copied into the buckets it touches, and each pair
//              tested in the buckets both touch, reported only in their first common bucket.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::temporal {

enum class IntervalJoinAlgorithm : uint8_t { SORT_SCAN, BUCKET };

struct IntervalJoinResult {
    std::unique_ptr<cudf::column> left, right; // INT32 row numbers
    IntervalJoinAlgorithm used = IntervalJoinAlgorithm::SORT_SCAN;
    int64_t comparisons = 0;            // of the algorithm that ran
    int64_t sortScanComparisons = 0;    // what each would do
    int64_t bucketComparisons = 0;
    int64_t buckets = 0;
};

// NULL and empty periods match nothing. force: run this one instead of choosing.
IntervalJoinResult intervalJoin(cudf::column_view left, cudf::column_view right,
    std::optional<IntervalJoinAlgorithm> force = std::nullopt);

// Both children drained; output: left columns, then right columns.
class IntervalJoin final : public processor::PhysicalOperator {
public:
    IntervalJoin(processor::OperatorPtr left, processor::OperatorPtr right, processor::ExprPtr leftPeriod,
        processor::ExprPtr rightPeriod);
    std::string name() const override { return "IntervalJoin"; }
    std::string details() const override;

protected:
    void openImpl(processor::ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(processor::ExecContext& ctx) override;

private:
    processor::ExprPtr leftPeriod_, rightPeriod_;
    std::string algorithm_;
    bool done_ = false;
};

} // namespace creekdb::temporal
