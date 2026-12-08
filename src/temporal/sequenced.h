#pragma once

// Physical operators of SEQUENCED queries (binder/temporal_sequenced.h; guide/10 TQ-07, TQ-08,
// TE-04, TE-08). Both work on the GPU over the whole input (they are pipeline breakers).

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "creekdb/value.h"
#include "processor/physical_operator.h"

namespace creekdb::temporal {

// Cuts the PERIOD in `column` of every input row at all period endpoints of the input: a row valid
// on [s, e) becomes one row per elementary interval [p_k, p_k+1) inside [s, e), the other columns
// copied. Grouping by the column afterwards aggregates exactly the rows valid at each instant.
// Rows with a NULL period are dropped. In batched execution the endpoints are those of the row's own
// parameter set (L7).
class SequencedSplit final : public processor::PhysicalOperator {
public:
    SequencedSplit(processor::OperatorPtr child, std::string column);
    std::string name() const override { return "SequencedSplit"; }
    std::string details() const override { return column_; }

protected:
    void openImpl(processor::ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(processor::ExecContext& ctx) override;

private:
    std::string column_;
    bool done_ = false;
};

// TE-08: SEQUENCED ... RETURN keys, count(*) with coalescing: no row is cut; the endpoint events of
// each group of keys are sorted and summed (sweep line, valid_time.h sequencedCount). Instants of a
// group without rows give no row. Output as HashAggregate: the keys (one of them validColumn), then
// the count.
class SequencedSweepCount final : public processor::PhysicalOperator {
public:
    SequencedSweepCount(processor::OperatorPtr child, std::vector<std::string> keys, std::string validColumn, std::string output,
        std::optional<std::pair<int64_t, int64_t>> domain);
    std::string name() const override { return "SequencedSweepCount"; }
    std::string details() const override { return validColumn_; }

protected:
    void openImpl(processor::ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(processor::ExecContext& ctx) override;

private:
    std::vector<std::string> keys_;
    std::string validColumn_;
    std::optional<std::pair<int64_t, int64_t>> domain_;
    bool done_ = false;
};

struct SequencedFinishSpec {
    std::string validColumn;
    bool coalesce = true;
    bool fillGaps = false;
    std::optional<std::pair<int64_t, int64_t>> domain; // [start, end); end INT64_MAX = unbounded
    std::vector<std::pair<std::string, Value>> gapValues; // column -> value; absent = NULL
};

// After the projection of a SEQUENCED query:
//  1. fillGaps (ungrouped aggregation, whose rows have disjoint periods): every maximal part of the
//     domain covered by no row gets one row with the gap values; the domain is spec.domain, else
//     the span of the rows. In batched execution per parameter set, as if each ran alone (L7);
//  2. coalesce: rows equal in every other column whose periods overlap or meet become one row with
//     the union of the periods (TE-04);
//  3. rows ordered by period (start, then end).
class SequencedFinish final : public processor::PhysicalOperator {
public:
    SequencedFinish(processor::OperatorPtr child, SequencedFinishSpec spec);
    std::string name() const override { return "SequencedFinish"; }
    std::string details() const override;

protected:
    void openImpl(processor::ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(processor::ExecContext& ctx) override;

private:
    SequencedFinishSpec spec_;
    bool done_ = false;
};

} // namespace creekdb::temporal
