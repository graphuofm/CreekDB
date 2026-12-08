#pragma once

// Planning of TEMPORAL variable-length relationship patterns (owner: temporal): turns a rel
// variable whose RecursiveInfo carries a TemporalPathInfo into a temporal::TemporalExtend with a
// row estimate. The query planner computes the pattern's parameter expressions into their columns
// first (planner.cpp, extend()).

#include "temporal/valid_extend.h"
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_statement.h"
#include "catalog/catalog.h"
#include "processor/graph_reader.h"
#include "processor/operator/aggregate.h"
#include "processor/physical_operator.h"

namespace creekdb::planner {

struct TemporalExtendPlan {
    processor::OperatorPtr op;
    double rows;
};

// Throws PlannerException when the mode is not exact for the time rule (TO-04, guide/04 §6.3).
TemporalExtendPlan temporalExtend(processor::OperatorPtr child, double inputRows,
    const binder::RelVariable& rel, bool fromLeft, const std::string& dstColumn,
    const catalog::Catalog& catalog, const processor::GraphReader* reader);

// SEQUENCED (binder/temporal_sequenced.h): the cut into elementary intervals before an
// aggregation (TQ-08), and the gap filling / coalescing after the projection (TQ-07).
TemporalExtendPlan sequencedSplit(processor::OperatorPtr child, double inputRows,
    const binder::SequencedInfo& info);
TemporalExtendPlan sequencedFinish(processor::OperatorPtr child, double inputRows,
    const binder::SequencedInfo& info);

// TE-07 / TA-02: UNWIND HOP_WINDOWS(ts, size, slide) AS w as the last reading clause, with a RETURN
// grouping by w and computing only COUNT and integer SUM: the unwind is not run; `column` holds
// PERIOD(ts, ts) and temporal::HopWindowAggregate replaces the hash aggregate.
struct HopWindowPlan {
    std::string column;    // of the unwind
    std::string keyColumn; // of the grouping item w
    ExprPtr marker;        // PERIOD(ts, ts)
    int64_t size = 0, slide = 0;
};
std::optional<HopWindowPlan> hopWindowPlan(const binder::BoundUnwind& unwind, const binder::BoundProjection& projection);
TemporalExtendPlan hopWindowAggregate(processor::OperatorPtr child, double rows, std::vector<std::string> keys,
    std::vector<processor::AggregateSpec> aggregates, const HopWindowPlan& plan);

// TE-01 / TO-01: the scan of a node or rel variable (`properties`, perTable over `tables`) tests time and
// visibility itself: the conjuncts of `predicates` that read only the variable's valid-time columns
// move into it, with the MVCC visibility of the row and, in a state rebuilt for AS OF SYSTEM TIME, the
// test of TX_FROM and TX_TO: one expression over every offset of the segment, one kernel under EE-12.
// The other columns are gathered for the rows that pass. Returns the conjuncts that moved.
std::vector<ExprPtr> fuseTemporalScan(processor::PhysicalOperator& scan, const std::vector<binder::PropertyColumn>& properties,
    const std::vector<catalog::table_id_t>& tables, std::vector<ExprPtr>& predicates, const catalog::Catalog& catalog,
    const processor::GraphReader* reader);

// TE-01: the valid-time conjuncts of a rel reached through an adjacency list, when the time is a
// constant or a parameter and the rel's time columns are 64-bit in every table: they leave
// `predicates` (into `moved`) and the extend tests them in its own kernel. A literal AT (type of the
// column) is answered by the snapshot CSR (`snapshot` set, TK-07), everything else by ValidTimeExtend.
struct RelTimeCheck {
    temporal::ValidTimeCheck check = temporal::ValidTimeCheck::AT;
    ExprPtr arg;
    std::optional<Value> snapshot;
};
std::optional<RelTimeCheck> takeRelTimeCheck(const binder::RelVariable& rel, std::vector<ExprPtr>& predicates,
    std::vector<ExprPtr>& moved, const catalog::Catalog& catalog, bool batched);

// TO-05: selectivity of (from <= t) and (to IS NULL OR t < to) over a variable's tables: exactly the
// versions started by t minus those ended by t, from histograms of both columns. The pairs it answers
// leave `predicates`; returns their combined selectivity (1 when none). tables are the variable's
// tables or rel pairs, properties lookup is by PropertyColumn.
double validTimeSelectivity(std::vector<ExprPtr>& predicates, const std::map<std::string, binder::NodeVariable*>& nodes,
    const std::map<std::string, binder::RelVariable*>& rels, const processor::GraphReader& reader);

// TE-03: a conjunct between two sides that is an overlap of periods: OVERLAPS(p, q), or the non-NULL
// intersection SEQUENCED writes, whose periods split between the sides. Returns the two period
// expressions and removes the conjunct; nullopt when there is none.
struct IntervalJoinPlan {
    ExprPtr left, right;
};
std::optional<IntervalJoinPlan> takeIntervalJoin(std::vector<ExprPtr>& predicates, const processor::Schema& left,
    const processor::Schema& right);
processor::OperatorPtr intervalJoinOperator(processor::OperatorPtr left, processor::OperatorPtr right, const IntervalJoinPlan& plan);

// TE-08: SEQUENCED with coalescing whose aggregates are all count(*): the sweep line replaces the cut
// and the hash aggregate.
bool sweepCountApplies(const binder::BoundProjection& projection);
TemporalExtendPlan sweepCount(processor::OperatorPtr child, double rows, std::vector<std::string> keys, std::string output,
    const binder::BoundProjection& projection);

// TO-06: SEQUENCED without aggregation: coalescing right after dropping the columns the RETURN does not
// need (fewer rows for its expressions), besides the final one, when something is dropped.
TemporalExtendPlan earlyCoalesce(processor::OperatorPtr child, double rows, const binder::SequencedInfo& info);

// TQ-13 / TE-06: `abs(x - y) <= d` over two columns also gets the bounds y >= x - d and y <= x + d,
// which the planner's range join uses when x and y come from different sides (a band join: one side
// sorted once, each row of the other binary-searching its range). The original stays as a filter.
void addBandBounds(std::vector<ExprPtr>& predicates);

} // namespace creekdb::planner
