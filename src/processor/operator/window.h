#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "expression/expr.h"
#include "processor/operator/order_by.h"
#include "processor/physical_operator.h"
#include "processor/spill.h"

namespace creekdb::processor {

// A number of rows the operator reads: known for the whole query, or a column (per parameter set).
struct WindowCount {
    int64_t constant = 0;
    std::string column; // empty: the constant
};

struct WindowFrameBound {
    FrameBoundKind kind = FrameBoundKind::CURRENT_ROW;
    // PRECEDING, FOLLOWING: ROWS, GROUPS: `count`; RANGE: `column` holds the distance in the key's type, or
    // the value the key is compared with when the frame has boundsAreValues (time keys).
    WindowCount count;
    std::string column;
};

struct WindowFunctionSpec {
    WindowFunc func = WindowFunc::ROW_NUMBER;
    std::string arg;           // value column; empty for the ranking functions and COUNT(*)
    WindowCount count;         // LAG / LEAD offset, NTILE buckets, NTH_VALUE position
    std::string defaultColumn; // LAG / LEAD default; empty: NULL
    // Frame, for FIRST_VALUE, LAST_VALUE, NTH_VALUE and aggregates.
    bool rangeFrame = true;   // RANGE or GROUPS: CURRENT ROW means the peers
    bool groupsFrame = false; // GROUPS: offsets count groups of peers
    WindowFrameBound start{FrameBoundKind::UNBOUNDED_PRECEDING};
    WindowFrameBound end{FrameBoundKind::UNBOUNDED_FOLLOWING};
    std::string rangeKey; // RANGE with an offset: the ORDER BY key in the offset's type
    bool boundsAreValues = false;
    // AGGREGATE: the aggregate expression over `arg`: its type rules and, for whole partitions, the
    // engine's own group-by (expression/aggregate.h).
    std::shared_ptr<const creekdb::Expr> aggregate;
    std::string output;
    LogicalType type;
    std::string display; // for EXPLAIN
};

// RL-04..RL-07: window functions. Gathers its input (a partition can span chunks), sorts it by
// partition and order keys, computes every function over the sorted rows and returns them with the
// result columns appended. One operator per (PARTITION BY, ORDER BY) of a clause: functions that
// share them share the sort.
//
// Rows of a partition are ordered by the ORDER BY keys, NULL as SortKey says, like OrderBy.
// With ORDER BY, the remaining ties are broken by the other orderable input columns whenever a
// function can see the difference, so that results do not depend on arrival order, chunking or
// batching. Without ORDER BY, rows keep their arrival order.
//
// Past the memory budget (EE-30) rows go to host memory. Keyed input is range-partitioned on the
// partition keys, so that each range holds whole window partitions and computes exactly as in
// memory. A range that still does not fit (no PARTITION BY, or one huge partition) is cut into sorted
// runs in the total order; each run is computed with the runs its frames reach, and what lies beyond
// that (UNBOUNDED sides, peers past the run) comes in as one seed value. There a floating-point SUM or
// AVG may differ in the last bits from the unspilled result (SPEC_DECISIONS W5).
class Window final : public PhysicalOperator {
public:
    Window(OperatorPtr child, std::vector<std::string> partitionKeys, std::vector<SortKey> orderKeys,
        std::vector<WindowFunctionSpec> functions);
    ~Window() override;

    std::string name() const override { return "Window"; }
    std::string details() const override;
    bool drainsChild(size_t) const override { return true; }
    // PL-65: the planner expects the input not to fit: this many ranges at least, when it spills.
    void planSpill(int partitions) { plannedPartitions_ = partitions; }
    int spilledPartitions() const { return spilledCount_; }
    int spilledRuns() const { return spilledRuns_; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    struct Spill;
    friend struct Spill;
    bool orderSensitive() const;
    // Device bytes per row a computation holds besides the rows: positions, frames, prefix sums, folds, results.
    size_t workPerRow() const;
    // The input sorted, results appended: the operator's output for rows that fit.
    Chunk computeWhole(std::unique_ptr<cudf::table> input);
    std::unique_ptr<cudf::column> sortOrder(const cudf::table_view& rows) const;
    // Column indices of the input in sort order, with their directions and where their NULLs go.
    void sortColumns(bool partitionOnly, std::vector<cudf::size_type>& columns, std::vector<cudf::order>& order,
        std::vector<cudf::null_order>& nulls) const;
    void collect(ExecContext& ctx);

    std::vector<std::string> partitionKeys_;
    std::vector<SortKey> orderKeys_;
    std::vector<WindowFunctionSpec> functions_;
    Schema input_;                     // the child's columns
    std::vector<std::string> compute_; // the columns the functions read, sort keys first
    bool tieBreak_ = false;

    int plannedPartitions_ = 0;
    int spilledCount_ = 0;
    int spilledRuns_ = 0;
    bool collected_ = false;
    std::unique_ptr<cudf::table> whole_; // the input, when it fits
    std::unique_ptr<Spill> spill_;
};

} // namespace creekdb::processor
