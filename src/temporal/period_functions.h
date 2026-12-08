#pragma once

// PERIOD functions on cuDF columns (guide/10 TT-01..TT-05, TT-08), one GPU kernel per call, and
// their registration in the expression function registry (expression/function_registry.h, done at
// library load from period_functions.cu).
//
// A PERIOD column is a cuDF STRUCT(start, end) of TIMESTAMP_MICROSECONDS children (temporal/period.h,
// common/cudf_types.h); end = INT64_MAX is +infinity. Integer periods use the same layout with the
// raw integers. Null handling: a NULL period (struct row) gives NULL; a NULL end child is +infinity.
// The registry wrappers rely on the evaluator ANDing argument null masks into the result.
//
// Registered names (case-insensitive):
//   PERIOD(start, end)                  TIMESTAMP / DATE / INT64 bounds; end NULL = unbounded;
//                                       start > end is a runtime error                   TT-01
//   START(p) / PERIOD_START, END(p) / PERIOD_END (NULL when unbounded), DURATION(p) /
//   PERIOD_DURATION (INTERVAL, days + micros; NULL when unbounded). DURATION is also the alias of
//   the INTERVAL cast, whose ANY overload currently wins the tie: the PERIOD overload is added to
//   that family but DURATION(p) only reaches it once exact overloads beat ANY. IS_EMPTY(p),
//   CONTAINS_POINT(p, t)                                                                  TT-02
//   ALLEN(p, q) -> STRING relation name (NULL when a side is empty); ALLEN_<R>(p, q) -> BOOL for
//   all 13 relations; BEFORE, MEETS, STARTS, DURING, FINISHES, AFTER, MET_BY, OVERLAPPED_BY,
//   STARTED_BY, FINISHED_BY also without the prefix                                      TT-03
//   OVERLAPS, CONTAINS (period or point), PRECEDES, SUCCEEDS, IMMEDIATELY_PRECEDES,
//   IMMEDIATELY_SUCCEEDS, EQUALS (SQL:2011 semantics: OVERLAPS = non-empty intersection);
//   LENGTH_AT_LEAST, SHORTER_THAN, LONGER_THAN (p, INTERVAL or INT64 length)             TT-04
//   INTERSECT / PERIOD_INTERSECT (NULL if empty), SPAN / PERIOD_SPAN, PERIOD_MERGE / MERGE and
//   PERIOD_MINUS / MINUS (LIST of PERIOD, no empty periods, sorted)                        TT-05
//   TIME_BUCKET(interval, ts[, origin]), TUMBLE_WINDOW(ts, size) -> PERIOD,
//   HOP_WINDOWS(ts, size, slide) -> LIST of PERIOD                                         TT-08
// Interval lengths: days count 86400 s; months only in TIME_BUCKET / TUMBLE_WINDOW (calendar
// months, UTC); elsewhere a month is a runtime error.

#include <cstdint>
#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

namespace creekdb::temporal {

enum class PeriodPredicate : uint8_t {
    // Allen (same numbering as AllenRelation)
    ALLEN_BEFORE,
    ALLEN_MEETS,
    ALLEN_OVERLAPS,
    ALLEN_STARTS,
    ALLEN_DURING,
    ALLEN_FINISHES,
    ALLEN_EQUALS,
    ALLEN_AFTER,
    ALLEN_MET_BY,
    ALLEN_OVERLAPPED_BY,
    ALLEN_STARTED_BY,
    ALLEN_CONTAINS,
    ALLEN_FINISHED_BY,
    // SQL:2011
    OVERLAPS,
    CONTAINS,
    PRECEDES,
    SUCCEEDS,
    IMMEDIATELY_PRECEDES,
    IMMEDIATELY_SUCCEEDS,
    EQUALS,
};

// p, q: PERIOD columns of equal length. BOOL8; NULL where either side is NULL.
std::unique_ptr<cudf::column> periodPredicate(PeriodPredicate op, cudf::column_view p,
    cudf::column_view q);
// STRING name of the Allen relation; NULL where either side is NULL or empty.
std::unique_ptr<cudf::column> allenRelationName(cudf::column_view p, cudf::column_view q);
// t: TIMESTAMP (or INT64) column.
std::unique_ptr<cudf::column> periodContainsPoint(cudf::column_view p, cudf::column_view t);

std::unique_ptr<cudf::column> makePeriods(cudf::column_view start, cudf::column_view end);
std::unique_ptr<cudf::column> periodStart(cudf::column_view p);
std::unique_ptr<cudf::column> periodEnd(cudf::column_view p);
std::unique_ptr<cudf::column> periodDuration(cudf::column_view p); // INTERVAL
std::unique_ptr<cudf::column> periodIsEmpty(cudf::column_view p);

enum class LengthPredicate : uint8_t { AT_LEAST, SHORTER_THAN, LONGER_THAN };
// length: INT64 (time units) or INTERVAL column.
std::unique_ptr<cudf::column> periodLength(LengthPredicate op, cudf::column_view p,
    cudf::column_view length);

std::unique_ptr<cudf::column> periodIntersect(cudf::column_view p, cudf::column_view q);
std::unique_ptr<cudf::column> periodSpan(cudf::column_view p, cudf::column_view q);
std::unique_ptr<cudf::column> periodMergeList(cudf::column_view p, cudf::column_view q);
std::unique_ptr<cudf::column> periodMinusList(cudf::column_view p, cudf::column_view q);

// TT-08. interval / size / slide: INTERVAL columns; ts: TIMESTAMP; origin: TIMESTAMP or empty view
// (epoch).
std::unique_ptr<cudf::column> timeBucket(cudf::column_view interval, cudf::column_view ts,
    cudf::column_view origin);
std::unique_ptr<cudf::column> integerBucket(cudf::column_view width, cudf::column_view ts);
std::unique_ptr<cudf::column> tumbleWindow(cudf::column_view ts, cudf::column_view size);
std::unique_ptr<cudf::column> hopWindows(cudf::column_view ts, cudf::column_view size,
    cudf::column_view slide);

// Registers the functions above (idempotent; also run at library load).
void registerPeriodFunctions();

} // namespace creekdb::temporal
