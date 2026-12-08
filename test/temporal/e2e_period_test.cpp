// PERIOD functions end to end through creekdb::Connection (guide/10 TT-01, TT-03, TT-04, TT-05, TT-08;
// TS-V05 through Cypher).
#include <algorithm>
#include <map>
#include <random>

#include "e2e_util.h"

using namespace creekdb;
using namespace creekdb::temporal::testing;

namespace {

class TemporalE2EPeriodTest : public TemporalE2E {};

using Rows = std::vector<std::string>;

const char* ALL_PAIRS = "UNWIND range(0, 7) AS a UNWIND range(a + 1, 7) AS b UNWIND range(0, 7) AS c "
                        "UNWIND range(c + 1, 7) AS d WITH a, b, c, d, PERIOD(a, b) AS p, PERIOD(c, d) AS q ";

// TT-01: integer and DATE periods keep their bounds' type, in functions, aggregates and columns.
TEST_F(TemporalE2EPeriodTest, PointTypes) {
    EXPECT_EQ(rows("RETURN PERIOD(1, 3), PERIOD(1, NULL), START(PERIOD(1, 3)), END(PERIOD(1, 3)), DURATION(PERIOD(1, 3)), "
                   "END(PERIOD(1, NULL)) IS NULL, INTERSECT(PERIOD(1, 5), PERIOD(3, 9)), MINUS(PERIOD(1, 5), PERIOD(2, 3))"),
        Rows{"[1, 3)|[1, inf)|1|3|2|true|[3, 5)|[[1, 2), [3, 5)]"});
    EXPECT_EQ(rows("RETURN START(PERIOD(date('2024-01-01'), date('2024-02-01'))), END(PERIOD(date('2024-01-01'), date('2024-02-01'))), "
                   "DURATION(PERIOD(date('2024-01-01'), date('2024-01-03'))), "
                   "CONTAINS_POINT(PERIOD(date('2024-01-01'), date('2024-01-03')), date('2024-01-02'))"),
        Rows{"2024-01-01|2024-02-01|2 days|true"});
    EXPECT_EQ(rows("RETURN CAST(PERIOD(1, 3) AS STRING), CAST(PERIOD(date('2024-01-01'), NULL) AS STRING)"),
        Rows{"[1, 3)|[2024-01-01, inf)"});
    // As a column type, also across a commit.
    run("CREATE NODE TABLE Booking(id INT64, p PERIOD, d PERIOD(DATE), n PERIOD(INT64), PRIMARY KEY(id))");
    run("CREATE (:Booking {id: 1, p: PERIOD(timestamp('2024-01-01'), NULL), d: PERIOD(date('2024-01-01'), date('2024-01-05')), n: PERIOD(4, 9)})");
    EXPECT_EQ(rows("MATCH (b:Booking) RETURN b.p, b.d, b.n, START(b.n), END(b.d), PERIOD(1, 5) OVERLAPS b.n"),
        Rows{"[2024-01-01 00:00:00, inf)|[2024-01-01, 2024-01-05)|[4, 9)|4|2024-01-05|true"});
    EXPECT_NE(error("CREATE NODE TABLE Bad(id INT64, p PERIOD(STRING), PRIMARY KEY(id))").find("PERIOD bounds"), std::string::npos);
}

// Review W7 / W10 / M10 / M15 (P12): a start of -infinity (what ALTER ADD VALID TIME writes) gives
// NULL from START, MIN_START and DURATION instead of INT64_MIN or a wrapped difference; a saturated
// TOTAL_DURATION is NULL; the boolean Allen relations are NULL on an empty side (P1).
TEST_F(TemporalE2EPeriodTest, InfiniteStartsAndEmptySides) {
    const std::string negInf = "(-9223372036854775807 - 1)";
    EXPECT_EQ(rows("WITH PERIOD(" + negInf + ", 5) AS p RETURN START(p) IS NULL, END(p), DURATION(p) IS NULL, "
                   "START(PERIOD(1, 5)), DURATION(PERIOD(1, 5)), DURATION(PERIOD(1, NULL)) IS NULL"),
        Rows{"true|5|true|1|4|true"});
    EXPECT_EQ(rows("UNWIND [PERIOD(" + negInf + ", 5), PERIOD(2, 9)] AS p RETURN MIN_START(p) IS NULL, MAX_END(p), TOTAL_DURATION(p) IS NULL"),
        Rows{"true|9|true"});
    EXPECT_EQ(rows("UNWIND [PERIOD(1, 5), PERIOD(2, 9)] AS p RETURN MIN_START(p), MAX_END(p), TOTAL_DURATION(p)"), Rows{"1|9|8"});
    EXPECT_EQ(rows("UNWIND [PERIOD(-4611686018427387904, 0), PERIOD(0, 4611686018427387904)] AS p RETURN TOTAL_DURATION(p) IS NULL"),
        Rows{"true"});
    // After ALTER ADD VALID TIME existing rows start at -infinity (TD-08).
    run("CREATE NODE TABLE A(id INT64, vf INT64, vt INT64, PRIMARY KEY(id))");
    run("CREATE (:A {id: 1})");
    run("ALTER TABLE A ADD VALID TIME (vf, vt)");
    EXPECT_EQ(rows("MATCH (a:A) RETURN START(VALID_PERIOD(a)) IS NULL, END(VALID_PERIOD(a)) IS NULL, DURATION(VALID_PERIOD(a)) IS NULL"),
        Rows{"true|true|true"});
    EXPECT_EQ(rows("MATCH (a:A) RETURN MIN_START(VALID_PERIOD(a)) IS NULL, TOTAL_DURATION(VALID_PERIOD(a)) IS NULL"), Rows{"true|true"});
    // Allen relations with an empty side.
    EXPECT_EQ(rows("RETURN ALLEN_EQUALS(PERIOD(4, 4), PERIOD(4, 4)) IS NULL, ALLEN_BEFORE(PERIOD(1, 1), PERIOD(2, 3)) IS NULL, "
                   "ALLEN(PERIOD(4, 4), PERIOD(4, 4)) IS NULL, ALLEN_EQUALS(PERIOD(1, 3), PERIOD(1, 3)), ALLEN_BEFORE(PERIOD(1, 2), PERIOD(2, 3))"),
        Rows{"true|true|true|true|false"});
    // The SQL:2011 predicates stay defined on empty periods.
    EXPECT_EQ(rows("RETURN PERIOD(4, 4) OVERLAPS PERIOD(1, 9), CONTAINS(PERIOD(1, 9), PERIOD(4, 4)), EQUALS(PERIOD(4, 4), PERIOD(4, 4))"),
        Rows{"false|true|true"});
}

// TT-06: the period aggregates as Cypher aggregates over groups, on integer periods.
TEST_F(TemporalE2EPeriodTest, Aggregates) {
    EXPECT_EQ(rows("UNWIND [[1, 1, 3], [1, 3, 5], [1, 8, 9], [2, 0, 4]] AS x "
                   "WITH x[1] AS k, PERIOD(x[2], x[3]) AS p "
                   "RETURN k, COALESCE_PERIODS(p), TOTAL_DURATION(p), MIN_START(p), MAX_END(p), AVG_DURATION(p) ORDER BY k"),
        (Rows{"1|[[1, 5), [8, 9)]|5|1|9|1.6666666666666667", "2|[[0, 4)]|4|0|4|4.0"}));
}


// TA-02 / TE-07: hop-window aggregation without expanding the rows, equal to the expanded answer, in
// its dense form (prefix sums) and its sparse form (expansion), with and without group keys.
TEST_F(TemporalE2EPeriodTest, HopWindowAggregation) {
    run("CREATE NODE TABLE Ev(id INT64, k INT64, x INT64, at TIMESTAMP, PRIMARY KEY(id))");
    std::mt19937_64 rng(11);
    struct Event {
        int64_t k, x, secs;
    };
    constexpr int64_t SIZE = 600, SLIDE = 60;
    auto load = [&](int count, int64_t span, int firstId, std::vector<Event>& events) {
        for (int i = 0; i < count; ++i) {
            Event e{static_cast<int64_t>(rng() % 3), static_cast<int64_t>(rng() % 100) - 50, static_cast<int64_t>(rng() % span)};
            events.push_back(e);
            run("CREATE (:Ev {id: " + std::to_string(firstId + i) + ", k: " + std::to_string(e.k) + ", x: " + std::to_string(e.x) +
                ", at: to_timestamp(1000000000.0 + " + std::to_string(e.secs) + ")})");
        }
    };
    auto model = [&](const std::vector<Event>& events) {
        // (window start seconds relative to the epoch, k) -> count, sum
        std::map<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>> out;
        for (const auto& e : events) {
            const int64_t t = 1000000000 + e.secs;
            for (int64_t w = (t / SLIDE) * SLIDE; w > t - SIZE; w -= SLIDE) {
                auto& c = out[{w, e.k}];
                c.first += 1;
                c.second += e.x;
            }
        }
        return out;
    };
    const std::string q = "MATCH (e:Ev) UNWIND HOP_WINDOWS(e.at, INTERVAL('10 minutes'), INTERVAL('1 minute')) AS w ";
    auto check = [&](const std::vector<Event>& events) {
        Rows expected;
        for (const auto& [key, v] : model(events)) {
            expected.push_back(std::to_string(key.first) + "|" + std::to_string(key.second) + "|" + std::to_string(v.first) + "|" +
                               std::to_string(v.second));
        }
        std::sort(expected.begin(), expected.end());
        // WITH in between: the expanded, hash-aggregated form, checked against the model...
        Rows byKey = rows(q + "WITH w, e.k AS k, e.x AS x RETURN to_epoch_ms(START(w)) / 1000 AS s, k, count(*) AS c, sum(x) AS t");
        std::sort(byKey.begin(), byKey.end());
        EXPECT_EQ(byKey, expected);
        // ... and the direct form, without the expansion, against it.
        auto fast = rows(q + "RETURN w, e.k, count(*), sum(e.x), count(e.x)");
        auto general = rows(q + "WITH w, e.k AS k, e.x AS x RETURN w, k, count(*), sum(x), count(x)");
        std::sort(fast.begin(), fast.end());
        std::sort(general.begin(), general.end());
        EXPECT_EQ(fast, general);
    };
    auto plan = conn->query("EXPLAIN " + q + "RETURN w, e.k, count(*), sum(e.x)");
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    EXPECT_NE(plan->toString().find("HopWindowAggregate"), std::string::npos) << plan->toString();
    // Dense: 300 events in an hour (prefix sums); then sparse: over 300 days (expansion).
    std::vector<Event> events;
    load(300, 3600, 0, events);
    check(events);
    load(40, 300 * 86400, 1000, events);
    check(events);
    // No group key; ORDER BY the window; a float SUM takes the general path and stays right.
    auto ordered = rows("MATCH (e:Ev) UNWIND HOP_WINDOWS(e.at, INTERVAL('10 minutes'), INTERVAL('1 minute')) AS w "
                        "RETURN w, count(*) ORDER BY w LIMIT 2");
    EXPECT_EQ(ordered.size(), 2u);
    auto floats = conn->query("EXPLAIN " + q + "RETURN w, sum(e.x * 1.5)");
    ASSERT_TRUE(floats->isSuccess());
    EXPECT_EQ(floats->toString().find("HopWindowAggregate"), std::string::npos);
}

// TA-04 / TT-08: sessions per entity, cut where the gap between neighbouring events exceeds g.
TEST_F(TemporalE2EPeriodTest, Sessions) {
    EXPECT_EQ(rows("UNWIND [[1, 10], [1, 12], [1, 15], [1, 30], [1, 31], [2, 5], [2, 100]] AS x "
                   "RETURN x[1] AS k, SESSIONS(x[2], 5) ORDER BY k"),
        (Rows{"1|[[10, 20), [30, 36)]", "2|[[5, 10), [100, 105)]"}));
    EXPECT_EQ(rows("UNWIND [timestamp('2024-01-01 10:00:00'), timestamp('2024-01-01 10:20:00'), timestamp('2024-01-01 12:00:00')] AS t "
                   "WITH SESSIONS(t, INTERVAL('30 minutes')) AS s UNWIND s AS w RETURN w ORDER BY w"),
        (Rows{"[2024-01-01 10:00:00, 2024-01-01 10:50:00)", "[2024-01-01 12:00:00, 2024-01-01 12:30:00)"}));
    // Events exactly gap apart stay together.
    EXPECT_EQ(rows("UNWIND [1, 6, 12] AS t RETURN SESSION_WINDOWS(t, 5)"), Rows{"[[1, 11), [12, 17)]"});
}

} // namespace

// TS-V05: every one of the 784 pairs satisfies exactly one Allen relation; the counts per relation.
TEST_F(TemporalE2EPeriodTest, Allen784Pairs) {
    std::string sum;
    for (auto r : {"BEFORE", "MEETS", "OVERLAPS", "STARTS", "DURING", "FINISHES", "EQUALS", "AFTER",
             "MET_BY", "OVERLAPPED_BY", "STARTED_BY", "CONTAINS", "FINISHED_BY"}) {
        sum += std::string(sum.empty() ? "" : " + ") + "CASE WHEN ALLEN_" + r + "(p, q) THEN 1 ELSE 0 END";
    }
    EXPECT_EQ(rows(std::string(ALL_PAIRS) + "WITH " + sum + " AS n RETURN count(*), sum(CASE WHEN n = 1 THEN 1 ELSE 0 END)"),
        Rows{"784|784"});
    EXPECT_EQ(rows(std::string(ALL_PAIRS) + "RETURN ALLEN(p, q) AS r, count(*) ORDER BY r"),
        (Rows{"AFTER|70", "BEFORE|70", "CONTAINS|70", "DURING|70", "EQUALS|28", "FINISHED_BY|56",
            "FINISHES|56", "MEETS|56", "MET_BY|56", "OVERLAPPED_BY|70", "OVERLAPS|70", "STARTED_BY|56",
            "STARTS|56"}));
    // Unprefixed names and inverses on the swapped pair.
    EXPECT_EQ(rows(std::string(ALL_PAIRS) +
                   "RETURN sum(CASE WHEN BEFORE(p, q) <> AFTER(q, p) OR MEETS(p, q) <> MET_BY(q, p) "
                   "OR ALLEN_STARTS(p, q) <> STARTED_BY(q, p) OR DURING(p, q) <> ALLEN_CONTAINS(q, p) "
                   "OR FINISHES(p, q) <> FINISHED_BY(q, p) OR ALLEN_OVERLAPS(p, q) <> OVERLAPPED_BY(q, p) "
                   "THEN 1 ELSE 0 END)"),
        Rows{"0"});
    // The guide/10 §2 example table.
    EXPECT_EQ(rows("RETURN ALLEN(PERIOD(1, 3), PERIOD(4, 6)), ALLEN(PERIOD(1, 3), PERIOD(3, 6)), "
                   "ALLEN(PERIOD(1, 4), PERIOD(3, 6)), ALLEN(PERIOD(1, 3), PERIOD(1, 6)), "
                   "ALLEN(PERIOD(2, 4), PERIOD(1, 6)), ALLEN(PERIOD(3, 6), PERIOD(1, 6)), "
                   "ALLEN(PERIOD(1, 6), PERIOD(1, 6))"),
        Rows{"BEFORE|MEETS|OVERLAPS|STARTS|DURING|FINISHES|EQUALS"});
}

// TT-04: SQL:2011 predicates (infix where the parser has them) against their definitions.
TEST_F(TemporalE2EPeriodTest, SqlPredicates) {
    EXPECT_EQ(rows(std::string(ALL_PAIRS) +
                   "RETURN sum(CASE WHEN (p OVERLAPS q) <> (a < d AND c < b) THEN 1 ELSE 0 END), "
                   "sum(CASE WHEN (p CONTAINS q) <> (a <= c AND d <= b) THEN 1 ELSE 0 END), "
                   "sum(CASE WHEN (p PRECEDES q) <> (b <= c) THEN 1 ELSE 0 END), "
                   "sum(CASE WHEN (p SUCCEEDS q) <> (a >= d) THEN 1 ELSE 0 END), "
                   "sum(CASE WHEN (p IMMEDIATELY PRECEDES q) <> (b = c) THEN 1 ELSE 0 END), "
                   "sum(CASE WHEN (p IMMEDIATELY SUCCEEDS q) <> (a = d) THEN 1 ELSE 0 END), "
                   "sum(CASE WHEN (p EQUALS q) <> (a = c AND b = d) THEN 1 ELSE 0 END)"),
        Rows{"0|0|0|0|0|0|0"});
    // MEETS is not SQL OVERLAPS; points; lengths.
    EXPECT_EQ(rows("RETURN PERIOD(1, 3) OVERLAPS PERIOD(3, 6), PERIOD(1, 5) CONTAINS 4, CONTAINS_POINT(PERIOD(1, 5), 5), "
                   "LENGTH_AT_LEAST(PERIOD(1, 6), 5), SHORTER_THAN(PERIOD(1, 6), 5), LONGER_THAN(PERIOD(1, NULL), 1000)"),
        Rows{"false|true|false|true|false|true"});
}

// TT-01 / TT-05 / TT-08: construction, set operations, buckets and windows.
TEST_F(TemporalE2EPeriodTest, OperationsAndWindows) {
    EXPECT_EQ(rows("RETURN PERIOD(timestamp('2024-01-01'), NULL), PERIOD(date('2024-01-01'), date('2024-02-01'))"),
        Rows{"[2024-01-01 00:00:00, inf)|[2024-01-01, 2024-02-01)"});
    EXPECT_NE(error("RETURN PERIOD(5, 3)").find("start lies after the end"), std::string::npos);
    EXPECT_EQ(rows("RETURN START(PERIOD(timestamp('2024-01-01'), timestamp('2024-01-03'))), "
                   "PERIOD_END(PERIOD(timestamp('2024-01-01'), NULL)), "
                   "PERIOD_DURATION(PERIOD(timestamp('2024-01-01'), timestamp('2024-01-03'))), IS_EMPTY(PERIOD(3, 3))"),
        Rows{"2024-01-01 00:00:00||2 days|true"});
    EXPECT_EQ(rows("WITH PERIOD(timestamp('2024-01-01'), timestamp('2024-01-10')) AS p, "
                   "PERIOD(timestamp('2024-01-05'), timestamp('2024-01-20')) AS q "
                   "RETURN INTERSECT(p, q), SPAN(p, q), size(MERGE(p, q)), MINUS(p, q)"),
        Rows{"[2024-01-05 00:00:00, 2024-01-10 00:00:00)|[2024-01-01 00:00:00, 2024-01-20 00:00:00)|1|"
             "[[2024-01-01 00:00:00, 2024-01-05 00:00:00)]"});
    EXPECT_EQ(rows("RETURN size(MERGE(PERIOD(1, 3), PERIOD(5, 6))), size(MINUS(PERIOD(0, 10), PERIOD(3, 4))), "
                   "INTERSECT(PERIOD(1, 2), PERIOD(5, 6)) IS NULL"),
        Rows{"2|2|true"});
    EXPECT_EQ(rows("RETURN TIME_BUCKET(INTERVAL('1 hour'), timestamp('2024-03-15 10:30:00')), "
                   "TIME_BUCKET(INTERVAL('1 month'), timestamp('2024-03-15 10:30:00')), "
                   "TUMBLE_WINDOW(timestamp('2024-03-15 10:30:00'), INTERVAL('1 day')), "
                   "HOP_WINDOWS(timestamp('2024-03-15 10:30:00'), INTERVAL('1 hour'), INTERVAL('30 minutes'))"),
        Rows{"2024-03-15 10:00:00|2024-03-01 00:00:00|[2024-03-15 00:00:00, 2024-03-16 00:00:00)|"
             "[[2024-03-15 10:00:00, 2024-03-15 11:00:00), [2024-03-15 10:30:00, 2024-03-15 11:30:00)]"});
    // TA-01: grouping by bucket.
    EXPECT_EQ(rows("UNWIND [timestamp('2024-03-15 10:05:00'), timestamp('2024-03-15 10:55:00'), "
                   "timestamp('2024-03-15 11:01:00')] AS t RETURN TIME_BUCKET(INTERVAL('1 hour'), t) AS h, count(*) ORDER BY h"),
        (Rows{"2024-03-15 10:00:00|2", "2024-03-15 11:00:00|1"}));
}

// TT-02: DURATION(p) resolves to the PERIOD overload (typed overloads beat ANY).
TEST_F(TemporalE2EPeriodTest, Duration) {
    EXPECT_EQ(rows("RETURN DURATION(PERIOD(timestamp('2024-01-01'), timestamp('2024-01-03'))), "
                   "DURATION(PERIOD(timestamp('2024-01-01'), NULL)) IS NULL"),
        Rows{"2 days|true"});
}
