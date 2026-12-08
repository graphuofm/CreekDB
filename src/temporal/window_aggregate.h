#pragma once

// TE-07 / TA-02: UNWIND HOP_WINDOWS(ts, size, slide) AS w ... RETURN w, count(*), sum(x) without
// expanding the rows: the rows of each group are sorted by time once, and each window [k * slide,
// k * slide + size) finds its range by binary search and reads prefix sums. Runs at the cost of
// (windows x log rows) instead of (rows x size / slide); when the windows are sparse (a long time
// span with few rows) it expands the rows instead and uses the hash aggregate, chosen per input.
// The planner uses it for COUNT and integer SUM only, whose differences of prefix sums are exact.

#include <cstdint>
#include <string>
#include <vector>

#include "processor/operator/aggregate.h"
#include "processor/physical_operator.h"

namespace creekdb::temporal {

class HopWindowAggregate final : public processor::PhysicalOperator {
public:
    // keys: the grouping columns of the child, one of them windowColumn: a PERIOD whose start is the
    // row's time (the planner puts it there instead of expanding the row). Output as HashAggregate:
    // the keys, then one column per aggregate.
    HopWindowAggregate(processor::OperatorPtr child, std::vector<std::string> keys, std::string windowColumn,
        std::vector<processor::AggregateSpec> aggregates, int64_t size, int64_t slide);
    std::string name() const override { return "HopWindowAggregate"; }
    std::string details() const override;

protected:
    void openImpl(processor::ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(processor::ExecContext& ctx) override;

private:
    std::vector<std::string> keys_;
    std::string windowColumn_;
    std::vector<processor::AggregateSpec> aggregates_;
    int64_t size_, slide_;
    bool done_ = false;
};

} // namespace creekdb::temporal
