#pragma once

// Valid-time operators on the GPU (guide/10 §3 TQ, §11 TE, TT-06): building blocks the query engine
// composes into AT VALID TIME, snapshot sequences, SEQUENCED queries, TEMPORAL_DIFF and the period
// aggregates. Periods are PERIOD columns (STRUCT(start, end), end = INT64_MAX unbounded, see
// temporal/period_functions.h); "rows" are positions in the caller's table. Everything runs on
// gpu::stream().
//
// Snapshot semantics (TQ-01): a version is visible at t iff start <= t < end; a relationship is
// visible iff it and both endpoints are (TD-05), i.e. iff t lies in the intersection of the three
// periods (effectiveRelPeriods).

#include <cstdint>
#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include "temporal/period.h"

namespace creekdb::temporal {

// TD-05: INTERSECT(rel, src, dst) per row; NULL where empty or any input is NULL. srcValid and
// dstValid are the endpoint periods already gathered to the relationship rows.
std::unique_ptr<cudf::column> effectiveRelPeriods(cudf::column_view relValid,
    cudf::column_view srcValid, cudf::column_view dstValid);

// TE-01 / TQ-01: BOOL8, row valid at the single time t.
std::unique_ptr<cudf::column> validAt(cudf::column_view periods, int64_t t);

// TE-05 / TQ-10 / TL-04, "time is the batch axis": for times t_0..t_{Q-1} (an INT64 or TIMESTAMP
// column) every (q, row) with row valid at t_q, as a table (q INT32, row INT64), sorted by (row, q).
// One pass: the times are sorted once, each row finds its range of times with two binary searches
// and the pairs are written with one thread per output (the expand of guide/03 TM-03).
std::unique_ptr<cudf::table> snapshotJoin(cudf::column_view periods, cudf::column_view times);

// TE-08 / TQ-08 / TA-03: SEQUENCED DURING window ... RETURN count(*), per group: the step function
// of the number of periods containing t, for t in window, as rows (group INT32, valid PERIOD,
// count INT64) sorted by (group, start), adjacent rows with equal counts merged (TQ-07 default).
// group may be an empty view (one group 0). Groups without any period in the window produce one row
// with count 0 only when listed in allGroups (0..numGroups-1; numGroups = 0: only groups seen).
// Sweep line: endpoint events sorted, +1 / -1 prefix sums.
std::unique_ptr<cudf::table> sequencedCount(cudf::column_view periods, cudf::column_view group,
    period_t window, int32_t numGroups = 0);

// TE-04 / TQ-07: coalesces rows with equal keys whose periods intersect or meet into maximal
// periods. Returns (key columns..., valid PERIOD), sorted by (keys, start). Empty periods are
// dropped. keys may have no columns (all rows one group).
std::unique_ptr<cudf::table> coalesce(cudf::table_view keys, cudf::column_view periods);

// TT-06: per group of keys: COALESCE_PERIODS (LIST of PERIOD), TOTAL_DURATION (INT64, length of the
// union, NULL if unbounded), MIN_START, MAX_END (TIMESTAMP; MAX_END NULL if unbounded),
// AVG_DURATION (DOUBLE over the finite periods). Returns (keys..., coalesced, total, min_start,
// max_end, avg_duration), sorted by keys.
std::unique_ptr<cudf::table> periodAggregates(cudf::table_view keys, cudf::column_view periods);

// TQ-11 TEMPORAL_DIFF over versioned entities: rows are versions (id INT64, period), at most one
// version per id valid at any time (WITHOUT OVERLAPS). Returns (id INT64, before INT64, after INT64,
// diff INT32) for every id visible at t1 or t2: before / after are the version rows (NULL when not
// visible), diff = 1 added, -1 removed, 0 persisted (the caller compares the property values of
// before and after to report changes). Sorted by id.
std::unique_ptr<cudf::table> temporalDiff(cudf::column_view ids, cudf::column_view periods,
    int64_t t1, int64_t t2);

// TE-06 / TQ-13 event correlation: every pair (l, r) with |leftTimes[l] - rightTimes[r]| <= delta
// (INT64 / TIMESTAMP columns, NULL times never match), as (left INT64, right INT64) sorted by left,
// then right time. The right side is sorted once; each left row finds its range by two binary
// searches and pairs are written with one thread per output.
std::unique_ptr<cudf::table> bandJoin(cudf::column_view leftTimes, cudf::column_view rightTimes,
    int64_t delta);

// TA-04: session windows. Rows of one key ordered by ts belong to the same session while
// consecutive events are at most gap apart. Returns the session number per input row (INT64,
// dense, numbered in (keys, ts) order).
std::unique_ptr<cudf::column> sessionize(cudf::table_view keys, cudf::column_view ts, int64_t gap);

} // namespace creekdb::temporal
