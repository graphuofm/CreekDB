#pragma once

// SEQUENCED queries (guide/10 TQ-07, TQ-08; owner: temporal). The binder turns
//   SEQUENCED [UNCOALESCED] [DURING p] MATCH ... RETURN items
// into: the MATCH clauses as written, a condition that the valid periods of all pattern elements
// with VALID TIME (and p) intersect, an UNWIND [intersection] AS _valid, and the RETURN with a
// `_valid` column in front (unless the query returns `_valid` itself). The planner then
//   - before an aggregation, cuts every row's _valid into the elementary intervals between all
//     period endpoints (temporal::SequencedSplit), so that grouping by _valid aggregates exactly
//     the rows valid at each instant;
//   - after the projection, fills the instants without rows of an ungrouped aggregation with the
//     empty-set values (count 0, others NULL) and coalesces rows with equal values whose periods
//     overlap or meet (temporal::SequencedFinish), unless UNCOALESCED.
// The result equals evaluating the query at every instant and merging (TS-V02).

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_statement.h"
#include "creekdb/value.h"

namespace creekdb::binder {

struct SequencedInfo {
    bool coalesce = true;     // not UNCOALESCED
    bool aggregating = false; // the RETURN aggregates: split before it
    std::string inputColumn;  // _valid of each input row (the UNWIND column)
    std::string outputColumn; // _valid in the projection's output
    LogicalType validType = TypeID::PERIOD;
    // An ungrouped aggregation: instants of the domain without rows get gapValues.
    bool fillGaps = false;
    // DURING [start, end) (end INT64_MAX = unbounded); without DURING the domain is the span of the
    // result's periods.
    std::optional<std::pair<int64_t, int64_t>> domain;
    std::vector<std::pair<std::string, Value>> gapValues; // output column -> empty-set value
};

// Whether a RETURN item is _valid itself, under whatever alias.
inline bool isSequencedValid(const SequencedInfo& info, const ProjectionItem& item) {
    return item.expr->kind == ExprKind::COLUMN && item.expr->name == info.inputColumn;
}

} // namespace creekdb::binder
