#pragma once

#include <cstdint>

#include "common/gpu.h"

namespace creekdb::temporal {

// PERIOD values (TT-01, guide/10 principle 1). Every period is half-open [start, end); an end of
// NULL means +infinity. Time is UTC microseconds (or the raw integer / day number for integer and
// DATE periods). The infinities are stored as sentinels, so INT64_MAX and INT64_MIN are not
// ordinary time points.
//
// period_t is one row of a PERIOD column. PERIOD is laid out as a cuDF STRUCT(start, end) of
// TIMESTAMP_MICROSECONDS children (src/common/cudf_types.h, include/creekdb/types.h); the
// representation of each child is int64 microseconds, and end = INT64_MAX means unbounded. Kernels
// read child 0 into start and child 1 into end.
static constexpr int64_t PERIOD_POS_INF = INT64_MAX;
static constexpr int64_t PERIOD_NEG_INF = INT64_MIN;

struct period_t {
    int64_t start;
    int64_t end;
};
static_assert(sizeof(period_t) == 2 * sizeof(int64_t));

GG_HD period_t makePeriod(int64_t start, int64_t end) {
    return period_t{start, end};
}

GG_HD bool isValidPeriod(period_t p) {
    return p.start <= p.end;
}

GG_HD bool isEmptyPeriod(period_t p) {
    return p.start == p.end;
}

GG_HD bool periodContainsPoint(period_t p, int64_t t) {
    return p.start <= t && t < p.end;
}

// DURATION(p) as a number of time units. Unbounded periods have duration PERIOD_POS_INF; the
// subtraction is done in uint64 so finite periods wider than INT64_MAX saturate instead of
// overflowing.
GG_HD int64_t periodDuration(period_t p) {
    if (p.end == PERIOD_POS_INF || p.start == PERIOD_NEG_INF) {
        return PERIOD_POS_INF;
    }
    const uint64_t diff = static_cast<uint64_t>(p.end) - static_cast<uint64_t>(p.start);
    return diff > static_cast<uint64_t>(INT64_MAX) ? PERIOD_POS_INF : static_cast<int64_t>(diff);
}

// Allen's 13 interval relations (TT-03). The numbering puts every relation r < EQUALS seven
// places before its inverse, so inversion is arithmetic. Relations are defined on non-empty
// periods only; UNDEFINED (NULL in Cypher) is returned when either side is empty or invalid.
enum class AllenRelation : uint8_t {
    BEFORE = 0,
    MEETS = 1,
    OVERLAPS = 2,
    STARTS = 3,
    DURING = 4,
    FINISHES = 5,
    EQUALS = 6,
    AFTER = 7,
    MET_BY = 8,
    OVERLAPPED_BY = 9,
    STARTED_BY = 10,
    CONTAINS = 11,
    FINISHED_BY = 12,
    UNDEFINED = 13,
};

GG_HD AllenRelation inverseAllenRelation(AllenRelation r) {
    const auto v = static_cast<uint8_t>(r);
    return static_cast<AllenRelation>(
        v < 6 ? v + 7 : (v > 6 && v < 13 ? v - 7 : v));
}

namespace detail {

GG_HD int compare3(int64_t a, int64_t b) {
    return (a > b) - (a < b);
}

constexpr uint64_t packAllenOverlapCodes() {
    // Indexed by 3 * (cmp(p.start, q.start) + 1) + (cmp(p.end, q.end) + 1) when the two periods
    // share at least one point.
    constexpr AllenRelation codes[9] = {
        AllenRelation::OVERLAPS,      // starts earlier, ends earlier
        AllenRelation::FINISHED_BY,   // starts earlier, same end
        AllenRelation::CONTAINS,      // starts earlier, ends later
        AllenRelation::STARTS,        // same start, ends earlier
        AllenRelation::EQUALS,        // same start, same end
        AllenRelation::STARTED_BY,    // same start, ends later
        AllenRelation::DURING,        // starts later, ends earlier
        AllenRelation::FINISHES,      // starts later, same end
        AllenRelation::OVERLAPPED_BY, // starts later, ends later
    };
    uint64_t packed = 0;
    for (int i = 0; i < 9; ++i) {
        packed |= static_cast<uint64_t>(codes[i]) << (4 * i);
    }
    return packed;
}

static constexpr uint64_t ALLEN_OVERLAP_CODES = packAllenOverlapCodes();

} // namespace detail

// Branch-free classification: the four endpoint comparisons are encoded into a lookup index, so a
// warp evaluating mixed relations does not diverge.
GG_HD AllenRelation allenRelation(period_t p, period_t q) {
    const int endVsStart = detail::compare3(p.end, q.start);
    const int startVsEnd = detail::compare3(p.start, q.end);
    const uint32_t idx = 3 * (detail::compare3(p.start, q.start) + 1) +
                         (detail::compare3(p.end, q.end) + 1);
    const auto overlapping =
        static_cast<uint8_t>((detail::ALLEN_OVERLAP_CODES >> (4 * idx)) & 0xF);
    const uint8_t r = endVsStart < 0  ? static_cast<uint8_t>(AllenRelation::BEFORE) :
                      endVsStart == 0 ? static_cast<uint8_t>(AllenRelation::MEETS) :
                      startVsEnd > 0  ? static_cast<uint8_t>(AllenRelation::AFTER) :
                      startVsEnd == 0 ? static_cast<uint8_t>(AllenRelation::MET_BY) :
                                        overlapping;
    const bool defined = p.start < p.end && q.start < q.end;
    return static_cast<AllenRelation>(defined ? r : static_cast<uint8_t>(AllenRelation::UNDEFINED));
}

// SQL:2011-style period predicates (TT-04), defined on endpoints as in the standard.

// p OVERLAPS q: the intersection is non-empty. Meeting periods do not overlap.
GG_HD bool periodOverlaps(period_t p, period_t q) {
    return (p.start > q.start ? p.start : q.start) < (p.end < q.end ? p.end : q.end);
}

GG_HD bool periodContains(period_t p, period_t q) {
    return p.start <= q.start && q.end <= p.end;
}

GG_HD bool periodPrecedes(period_t p, period_t q) {
    return p.end <= q.start;
}

GG_HD bool periodSucceeds(period_t p, period_t q) {
    return p.start >= q.end;
}

GG_HD bool periodImmediatelyPrecedes(period_t p, period_t q) {
    return p.end == q.start;
}

GG_HD bool periodImmediatelySucceeds(period_t p, period_t q) {
    return p.start == q.end;
}

GG_HD bool periodEquals(period_t p, period_t q) {
    return p.start == q.start && p.end == q.end;
}

// TPGM-style length predicates.
GG_HD bool periodLengthAtLeast(period_t p, int64_t length) {
    return periodDuration(p) >= length;
}

GG_HD bool periodShorterThan(period_t p, int64_t length) {
    return periodDuration(p) < length;
}

GG_HD bool periodLongerThan(period_t p, int64_t length) {
    return periodDuration(p) > length;
}

// Period operations (TT-05). Operations that return a list follow point-set semantics: empty
// periods never appear in the output, and the output is sorted by start.

// INTERSECT(p, q). Returns false (NULL in Cypher) when the intersection is empty.
GG_HD bool periodIntersect(period_t p, period_t q, period_t& out) {
    out.start = p.start > q.start ? p.start : q.start;
    out.end = p.end < q.end ? p.end : q.end;
    return out.start < out.end;
}

// SPAN(p, q): the smallest period covering both endpoints pairs.
GG_HD period_t periodSpan(period_t p, period_t q) {
    return period_t{p.start < q.start ? p.start : q.start, p.end > q.end ? p.end : q.end};
}

// MERGE(p, q): one period when p and q intersect or meet, otherwise both. Returns the number of
// periods written to out (0 to 2).
GG_HD int periodMerge(period_t p, period_t q, period_t out[2]) {
    const bool pEmpty = p.start >= p.end;
    const bool qEmpty = q.start >= q.end;
    if (pEmpty || qEmpty) {
        if (!pEmpty) {
            out[0] = p;
            return 1;
        }
        if (!qEmpty) {
            out[0] = q;
            return 1;
        }
        return 0;
    }
    const period_t& first = p.start <= q.start ? p : q;
    const period_t& second = p.start <= q.start ? q : p;
    if (second.start <= first.end) {
        out[0] = period_t{first.start, first.end > second.end ? first.end : second.end};
        return 1;
    }
    out[0] = first;
    out[1] = second;
    return 2;
}

// MINUS(p, q): the points of p that are not in q. Returns the number of periods written to out.
GG_HD int periodMinus(period_t p, period_t q, period_t out[2]) {
    if (p.start >= p.end) {
        return 0;
    }
    period_t common{};
    if (!periodIntersect(p, q, common)) {
        out[0] = p;
        return 1;
    }
    int n = 0;
    if (p.start < common.start) {
        out[n++] = period_t{p.start, common.start};
    }
    if (common.end < p.end) {
        out[n++] = period_t{common.end, p.end};
    }
    return n;
}

} // namespace creekdb::temporal
