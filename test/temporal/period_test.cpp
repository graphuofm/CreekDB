#include <algorithm>
#include <set>
#include <vector>

#include <gtest/gtest.h>
#include "temporal/period.h"

using namespace creekdb::temporal;

namespace {

// Independent oracle: a finite period [a, b) on integer time is the point set {a, ..., b - 1}.
// Every relation and predicate below is written on point sets, not on endpoints.
std::set<int64_t> points(period_t p) {
    std::set<int64_t> s;
    for (int64_t t = p.start; t < p.end; ++t) {
        s.insert(t);
    }
    return s;
}

AllenRelation allenFromPoints(period_t p, period_t q) {
    const auto ps = points(p);
    const auto qs = points(q);
    if (ps.empty() || qs.empty()) {
        return AllenRelation::UNDEFINED;
    }
    const int64_t p0 = *ps.begin(), p1 = *ps.rbegin(), q0 = *qs.begin(), q1 = *qs.rbegin();
    if (p1 + 1 < q0) {
        return AllenRelation::BEFORE;
    }
    if (p1 + 1 == q0) {
        return AllenRelation::MEETS;
    }
    if (q1 + 1 < p0) {
        return AllenRelation::AFTER;
    }
    if (q1 + 1 == p0) {
        return AllenRelation::MET_BY;
    }
    if (ps == qs) {
        return AllenRelation::EQUALS;
    }
    if (p0 == q0) {
        return p1 < q1 ? AllenRelation::STARTS : AllenRelation::STARTED_BY;
    }
    if (p1 == q1) {
        return p0 > q0 ? AllenRelation::FINISHES : AllenRelation::FINISHED_BY;
    }
    if (p0 > q0 && p1 < q1) {
        return AllenRelation::DURING;
    }
    if (p0 < q0 && p1 > q1) {
        return AllenRelation::CONTAINS;
    }
    return p0 < q0 ? AllenRelation::OVERLAPS : AllenRelation::OVERLAPPED_BY;
}

// The 28 non-empty periods on time points 0..7 (TS-V05).
std::vector<period_t> allPeriods() {
    std::vector<period_t> result;
    for (int64_t a = 0; a <= 7; ++a) {
        for (int64_t b = a + 1; b <= 7; ++b) {
            result.push_back(period_t{a, b});
        }
    }
    return result;
}

std::vector<std::pair<int64_t, int64_t>> asPairs(const period_t* ps, int n) {
    std::vector<std::pair<int64_t, int64_t>> result;
    for (int i = 0; i < n; ++i) {
        result.emplace_back(ps[i].start, ps[i].end);
    }
    return result;
}

} // namespace

// TS-V05: 28 periods on points 0..7, 784 ordered pairs.
TEST(TemporalPeriodTest, AllenExhaustive784Pairs) {
    const auto periods = allPeriods();
    ASSERT_EQ(periods.size(), 28u);
    int numPairs = 0;
    std::set<AllenRelation> seen;
    for (auto p : periods) {
        for (auto q : periods) {
            numPairs++;
            const auto r = allenRelation(p, q);
            ASSERT_NE(r, AllenRelation::UNDEFINED);
            // Exactly one relation, and it matches the point-set definition.
            ASSERT_EQ(r, allenFromPoints(p, q))
                << "[" << p.start << "," << p.end << ") vs [" << q.start << "," << q.end << ")";
            // Both directions agree.
            ASSERT_EQ(allenRelation(q, p), inverseAllenRelation(r));
            seen.insert(r);
        }
    }
    EXPECT_EQ(numPairs, 784);
    EXPECT_EQ(seen.size(), 13u);
}

// TS-V05: SQL:2011 predicates agree with their definitions on all 784 pairs.
TEST(TemporalPeriodTest, SqlPredicatesExhaustive) {
    for (auto p : allPeriods()) {
        for (auto q : allPeriods()) {
            const auto ps = points(p);
            const auto qs = points(q);
            std::vector<int64_t> common;
            std::set_intersection(ps.begin(), ps.end(), qs.begin(), qs.end(),
                std::back_inserter(common));
            const bool subset = std::includes(ps.begin(), ps.end(), qs.begin(), qs.end());
            EXPECT_EQ(periodOverlaps(p, q), !common.empty());
            EXPECT_EQ(periodContains(p, q), subset);
            EXPECT_EQ(periodPrecedes(p, q), *ps.rbegin() < *qs.begin());
            EXPECT_EQ(periodSucceeds(p, q), *ps.begin() > *qs.rbegin());
            EXPECT_EQ(periodImmediatelyPrecedes(p, q), *ps.rbegin() + 1 == *qs.begin());
            EXPECT_EQ(periodImmediatelySucceeds(p, q), *qs.rbegin() + 1 == *ps.begin());
            EXPECT_EQ(periodEquals(p, q), ps == qs);
            // Consistency with Allen.
            const auto r = allenRelation(p, q);
            const bool disjoint = r == AllenRelation::BEFORE || r == AllenRelation::MEETS ||
                                  r == AllenRelation::AFTER || r == AllenRelation::MET_BY;
            EXPECT_EQ(periodOverlaps(p, q), !disjoint);
            EXPECT_EQ(periodImmediatelyPrecedes(p, q), r == AllenRelation::MEETS);
            for (int64_t t = -1; t <= 8; ++t) {
                EXPECT_EQ(periodContainsPoint(p, t), ps.contains(t));
            }
        }
    }
}

// The example table of spec 10 §2.
TEST(TemporalPeriodTest, AllenSpecExamples) {
    EXPECT_EQ(allenRelation({1, 3}, {4, 6}), AllenRelation::BEFORE);
    EXPECT_EQ(allenRelation({1, 3}, {3, 6}), AllenRelation::MEETS);
    EXPECT_FALSE(periodOverlaps({1, 3}, {3, 6}));
    EXPECT_EQ(allenRelation({1, 4}, {3, 6}), AllenRelation::OVERLAPS);
    EXPECT_TRUE(periodOverlaps({1, 4}, {3, 6}));
    EXPECT_EQ(allenRelation({1, 3}, {1, 6}), AllenRelation::STARTS);
    EXPECT_EQ(allenRelation({2, 4}, {1, 6}), AllenRelation::DURING);
    EXPECT_EQ(allenRelation({3, 6}, {1, 6}), AllenRelation::FINISHES);
    EXPECT_EQ(allenRelation({1, 6}, {1, 6}), AllenRelation::EQUALS);
}

TEST(TemporalPeriodTest, UnboundedAndEmpty) {
    const period_t forever{0, PERIOD_POS_INF};
    EXPECT_EQ(allenRelation({1, 3}, forever), AllenRelation::DURING);
    EXPECT_EQ(allenRelation({5, PERIOD_POS_INF}, forever), AllenRelation::FINISHES);
    EXPECT_EQ(allenRelation({PERIOD_NEG_INF, PERIOD_POS_INF}, forever), AllenRelation::FINISHED_BY);
    EXPECT_EQ(periodDuration(forever), PERIOD_POS_INF);
    EXPECT_EQ(periodDuration({PERIOD_NEG_INF, 0}), PERIOD_POS_INF);
    EXPECT_EQ(periodDuration({-(int64_t{1} << 62) * 2 + 1, (int64_t{1} << 62)}), PERIOD_POS_INF);
    EXPECT_EQ(periodDuration({3, 10}), 7);
    EXPECT_TRUE(periodContainsPoint(forever, int64_t{1} << 60));
    EXPECT_TRUE(isEmptyPeriod({4, 4}));
    EXPECT_FALSE(isValidPeriod({5, 4}));
    EXPECT_EQ(allenRelation({4, 4}, {1, 6}), AllenRelation::UNDEFINED);
    EXPECT_EQ(allenRelation({1, 6}, {4, 4}), AllenRelation::UNDEFINED);
    EXPECT_FALSE(periodOverlaps({4, 4}, {1, 6}));
    EXPECT_TRUE(periodLengthAtLeast({1, 6}, 5));
    EXPECT_FALSE(periodLengthAtLeast({1, 6}, 6));
    EXPECT_TRUE(periodShorterThan({1, 6}, 6));
    EXPECT_TRUE(periodLongerThan(forever, INT64_MAX - 1));
}

// TT-05 operations, checked against point-set union / intersection / difference.
TEST(TemporalPeriodTest, OperationsExhaustive) {
    std::vector<period_t> withEmpty = allPeriods();
    withEmpty.push_back({3, 3});
    for (auto p : withEmpty) {
        for (auto q : withEmpty) {
            const auto ps = points(p);
            const auto qs = points(q);

            period_t inter{};
            std::set<int64_t> expectInter;
            std::set_intersection(ps.begin(), ps.end(), qs.begin(), qs.end(),
                std::inserter(expectInter, expectInter.end()));
            ASSERT_EQ(periodIntersect(p, q, inter), !expectInter.empty());
            if (!expectInter.empty()) {
                EXPECT_EQ(points(inter), expectInter);
            }

            period_t out[2];
            std::set<int64_t> merged = ps;
            merged.insert(qs.begin(), qs.end());
            const int nMerge = periodMerge(p, q, out);
            std::set<int64_t> mergedOut;
            for (int i = 0; i < nMerge; ++i) {
                ASSERT_FALSE(isEmptyPeriod(out[i]));
                auto s = points(out[i]);
                mergedOut.insert(s.begin(), s.end());
            }
            EXPECT_EQ(mergedOut, merged);
            const bool contiguous =
                merged.empty() || *merged.rbegin() - *merged.begin() + 1 ==
                                      static_cast<int64_t>(merged.size());
            EXPECT_EQ(nMerge, merged.empty() ? 0 : (contiguous ? 1 : 2));
            if (nMerge == 2) {
                EXPECT_LT(out[0].end, out[1].start);
            }

            std::set<int64_t> diff;
            std::set_difference(ps.begin(), ps.end(), qs.begin(), qs.end(),
                std::inserter(diff, diff.end()));
            const int nMinus = periodMinus(p, q, out);
            std::set<int64_t> diffOut;
            for (int i = 0; i < nMinus; ++i) {
                ASSERT_FALSE(isEmptyPeriod(out[i]));
                auto s = points(out[i]);
                diffOut.insert(s.begin(), s.end());
            }
            EXPECT_EQ(diffOut, diff);
            if (nMinus == 2) {
                EXPECT_LT(out[0].end, out[1].start);
            }
        }
    }
}

TEST(TemporalPeriodTest, OperationExamples) {
    period_t out[2];
    EXPECT_EQ(periodMerge({1, 3}, {3, 6}, out), 1);
    EXPECT_EQ(asPairs(out, 1), (std::vector<std::pair<int64_t, int64_t>>{{1, 6}}));
    EXPECT_EQ(periodMerge({4, 6}, {1, 3}, out), 2);
    EXPECT_EQ(asPairs(out, 2), (std::vector<std::pair<int64_t, int64_t>>{{1, 3}, {4, 6}}));
    EXPECT_EQ(periodMinus({0, PERIOD_POS_INF}, {10, 20}, out), 2);
    EXPECT_EQ(asPairs(out, 2),
        (std::vector<std::pair<int64_t, int64_t>>{{0, 10}, {20, PERIOD_POS_INF}}));
    const auto span = periodSpan({1, 3}, {5, 9});
    EXPECT_EQ(span.start, 1);
    EXPECT_EQ(span.end, 9);
}
