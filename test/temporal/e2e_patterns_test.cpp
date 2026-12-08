// TEMPORAL path patterns in MATCH end to end through creekdb::Connection (guide/07 CY-T3, guide/10
// TP-01..TP-07, TT-09): the guide/10 §4 examples and random graphs against R1.
#include <random>
#include <array>

#include "e2e_util.h"
#include "reference/r1.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalE2EPatternTest : public TemporalE2E {};

using Rows = std::vector<std::string>;

const char* FROM0 = "MATCH (a:Account {id: 0})-[e:Transfer* TEMPORAL ";

// TT-09: time functions of any path; TEMPORAL FROM enumerates paths, so its path value is available.
TEST_F(TemporalE2EPatternTest, PathTimeFunctions) {
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE T(FROM A TO A, ts INT64, EVENT TIME (ts))");
    run("CREATE (:A {id: 0}), (:A {id: 1}), (:A {id: 2}), (:A {id: 3})");
    for (auto [a, b, t] : std::vector<std::array<int, 3>>{{0, 1, 1}, {1, 2, 3}, {2, 3, 2}}) {
        run("MATCH (a:A {id: " + std::to_string(a) + "}), (b:A {id: " + std::to_string(b) + "}) CREATE (a)-[:T {ts: " +
            std::to_string(t) + "}]->(b)");
    }
    EXPECT_EQ(rows("MATCH p = (a:A {id: 0})-[:T*1..3]->(b) RETURN b.id, ARRIVAL(p), DEPARTURE(p), TRAVEL_TIME(p), "
                   "WAITS(p), IS_TIME_RESPECTING(p) ORDER BY b.id"),
        (Rows{"1|1|1|0|[]|true", "2|3|1|2|[2]|true", "3|2|1|1|[2, -1]|false"}));
    // The variable of the rel, a pattern against the arrows, naming the property.
    EXPECT_EQ(rows("MATCH (a:A {id: 0})-[e:T*2..2]->(b) RETURN ARRIVAL(e), WAITS(e)"), Rows{"3|[2]"});
    EXPECT_EQ(rows("MATCH p = (b:A {id: 2})<-[:T*2..2]-(a) RETURN a.id, IS_TIME_RESPECTING(p), ARRIVAL(p), DEPARTURE(p)"),
        Rows{"0|true|3|1"});
    EXPECT_EQ(rows("MATCH p = (a:A {id: 0})-[:T*3..3]->(b) RETURN WAITS(p, 'ts'), IS_TIME_RESPECTING(p, 'ts')"),
        Rows{"[2, -1]|false"});
    // Fixed-length paths too, and an empty (zero length) path.
    EXPECT_EQ(rows("MATCH p = (a:A {id: 0})-[:T]->(b)-[:T]->(c) RETURN TRAVEL_TIME(p), IS_TIME_RESPECTING(p)"), Rows{"2|true"});
    EXPECT_EQ(rows("MATCH p = (a:A {id: 0})-[:T*0..0]->(b) RETURN ARRIVAL(p) IS NULL, WAITS(p), IS_TIME_RESPECTING(p)"),
        Rows{"true|[]|true"});
    // Non-strict.
    run("MATCH (a:A {id: 1}), (b:A {id: 3}) CREATE (a)-[:T {ts: 1}]->(b)");
    EXPECT_EQ(rows("MATCH p = (a:A {id: 0})-[:T*2..2]->(b:A {id: 3}) RETURN IS_TIME_RESPECTING(p), IS_TIME_RESPECTING(p, false)"),
        Rows{"false|true"});
    // TP-01 path values.
    EXPECT_EQ(rows("MATCH p = (a:A {id: 0})-[e:T* TEMPORAL FROM 0 1..3]->(b) "
                   "RETURN b.id, length(p), [n IN nodes(p) | n.id], properties(rels(p), 'ts'), ARRIVAL(p), DEPARTURE(p), "
                   "TRAVEL_TIME(p), IS_TIME_RESPECTING(p) ORDER BY length(p), b.id"),
        (Rows{"1|1|[0, 1]|[1]|1|1|0|true", "2|2|[0, 1, 2]|[1, 3]|3|1|2|true"}));
    EXPECT_NE(error("MATCH p = (a:A {id: 0})-[e:T* TEMPORAL EARLIEST FROM 0 1..3]->(b) RETURN p").find("not available"),
        std::string::npos);
    EXPECT_EQ(rows("MATCH p = (a:A {id: 0})-[e:T* TEMPORAL EARLIEST FROM 0 1..3]->(b) RETURN b.id, ARRIVAL(p) ORDER BY b.id"),
        (Rows{"1|1", "2|3"}));
}

// TP-08: TEMPORAL_REACHABLE in WHERE is a semi-join; it answers what earliest arrival + a destination
// filter answers (all pairs against T_REACH, which is checked against R1).
TEST_F(TemporalE2EPatternTest, ReachablePredicate) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    for (int64_t deadline : {3, 7, 100}) {
        Rows pairs = rows("MATCH (a:Account), (b:Account) WHERE TEMPORAL_REACHABLE(a, b, 0, " + std::to_string(deadline) +
                          ") RETURN a.id, b.id ORDER BY a.id, b.id");
        Rows reference;
        for (int v = 0; v < ref::fixtureG0().numVertices; ++v) {
            for (auto& r : rows("CALL T_REACH('Transfer', seeds := [{v: " + std::to_string(v) + ", t0: 0, deadline: " +
                                std::to_string(deadline) + "}], mode := 'DEADLINE') RETURN node.id ORDER BY node.id")) {
                reference.push_back(std::to_string(v) + "|" + r);
            }
        }
        EXPECT_EQ(pairs, reference) << "deadline " << deadline;
    }
    // A time per row; negated; naming the rel table.
    EXPECT_EQ(rows("UNWIND [0, 5] AS t0 MATCH (a:Account {id: 0}), (b:Account {id: 3}) WHERE TEMPORAL_REACHABLE(a, b, t0, 100, 'Transfer') RETURN t0"),
        Rows{"0"});
    EXPECT_EQ(rows("MATCH (a:Account {id: 0}), (b:Account {id: 3}) WHERE NOT TEMPORAL_REACHABLE(a, b, 3, 100) RETURN count(*)"),
        Rows{"1"});
    auto plan = conn->query("EXPLAIN MATCH (a:Account), (b:Account) WHERE TEMPORAL_REACHABLE(a, b, 0, 7) RETURN a.id");
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    EXPECT_NE(plan->toString().find("TemporalExtend"), std::string::npos) << plan->toString();
}

// PL-T15: the row estimate of a TEMPORAL step: median q-error below 2 over start times, on a random
// graph with skewed times.
TEST_F(TemporalE2EPatternTest, CostModelQError) {
    std::mt19937_64 rng(77);
    ref::TemporalGraph g;
    g.numVertices = 200;
    for (int e = 0; e < 8000; ++e) {
        const auto t = static_cast<int64_t>(rng() % 1000) * (rng() % 3 == 0 ? 5 : 1); // skewed
        g.edges.push_back({static_cast<int32_t>(rng() % 200), static_cast<int32_t>(rng() % 200), t, e});
    }
    loadGraph(g, "INT64", true);
    std::vector<double> errors;
    for (int64_t t0 : {0, 100, 300, 500, 700, 900, 1500, 2500, 4000}) {
        const std::string q = "MATCH (a:Account)-[e:Transfer* TEMPORAL FROM " + std::to_string(t0) + " 1..2]->(b) RETURN a.id, b.id";
        auto plan = conn->query("EXPLAIN " + q);
        ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
        const auto text = plan->toString();
        const auto at = text.find("TemporalExtend");
        ASSERT_NE(at, std::string::npos) << text;
        const double estimate = std::max(1.0, std::stod(text.substr(text.find("est=", at) + 4)));
        const double actual = std::max<double>(1, rows(q).size());
        errors.push_back(std::max(estimate / actual, actual / estimate));
    }
    std::sort(errors.begin(), errors.end());
    EXPECT_LT(errors[errors.size() / 2], 2.0) << "median q-error";
}

} // namespace

TEST_F(TemporalE2EPatternTest, EarliestAndReach) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    // TP-02: earliest arrival (the seed itself only through a cycle).
    EXPECT_EQ(rows(std::string(FROM0) + "EARLIEST FROM 0]->(b) RETURN b.id, ARRIVAL(e), length(e) ORDER BY b.id"),
        (Rows{"0|8|3", "1|1|1", "2|2|2", "3|3|3", "4|6|2"}));
    EXPECT_EQ(rows(std::string(FROM0) + "EARLIEST FROM 0 DEADLINE 5]->(b) RETURN b.id, ARRIVAL(e) ORDER BY b.id"),
        (Rows{"1|1", "2|2", "3|3"}));
    EXPECT_EQ(rows(std::string(FROM0) + "EARLIEST FROM 0 1..2]->(b) RETURN b.id, ARRIVAL(e) ORDER BY b.id"),
        (Rows{"1|1", "2|2", "3|5", "4|6"})); // QY-01: v3 at 5 within 2 hops
    // TP-01: every time-respecting path of 1..3 hops (the eight + one paths of QY-08).
    EXPECT_EQ(rows(std::string(FROM0) + "FROM 0 1..3]->(b) RETURN count(*)"), Rows{"9"});
    EXPECT_EQ(rows(std::string(FROM0) + "FROM 0 1..3]->(b) RETURN b.id, count(*) ORDER BY b.id"),
        (Rows{"0|1", "1|1", "2|2", "3|2", "4|3"}));
    EXPECT_EQ(rows("MATCH (a:Account {id: 0})-[e:Transfer* ACYCLIC TEMPORAL FROM 0 1..3]->(b) RETURN count(*)"),
        Rows{"8"});
    // WAIT (QY-03 style, final-only merge inside).
    EXPECT_EQ(rows(std::string(FROM0) + "EARLIEST FROM 0 WAIT 3]->(b) RETURN b.id, ARRIVAL(e) ORDER BY b.id"),
        rows("CALL T_REACH_WAIT('Transfer', seeds := [{v: 0, t0: 0}], delta := 3) WHERE node.id <> 0 "
             "RETURN node.id, arrival ORDER BY node.id"));
    // WITHIN: backwards in time (BWD_WINDOW), here against the edge direction like QY-10's IN.
    EXPECT_EQ(rows("MATCH (a:Account {id: 3})<-[e:Transfer* TEMPORAL EARLIEST FROM 9 WITHIN 5]-(b) "
                   "RETURN b.id, ARRIVAL(e) ORDER BY b.id"),
        rows("CALL T_REACH('Transfer', seeds := [{v: 3, t0: 9}], mode := 'BWD_WINDOW', window := 5, dir := 'IN') "
             "WHERE node.id <> 3 RETURN node.id, arrival ORDER BY node.id"));
    // NONSTRICT: t >= tau.
    EXPECT_EQ(rows(std::string(FROM0) + "EARLIEST FROM 1 NONSTRICT]->(b) WHERE b.id <> 0 RETURN b.id, ARRIVAL(e) ORDER BY b.id"),
        rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 1}], strict := false) WHERE node.id <> 0 "
             "RETURN node.id, arrival ORDER BY node.id"));
    EXPECT_NE(rows(std::string(FROM0) + "EARLIEST FROM 1 NONSTRICT]->(b) RETURN count(*)"),
        rows(std::string(FROM0) + "EARLIEST FROM 1]->(b) RETURN count(*)"));
    // A named path and filters on the destination.
    EXPECT_EQ(rows("MATCH p = (a:Account {id: 0})-[e:Transfer* TEMPORAL EARLIEST FROM 0]->(b:Account) "
                   "WHERE b.id > 2 RETURN b.name, ARRIVAL(p), length(p) ORDER BY b.name"),
        (Rows{"n3|3|3", "n4|6|2"}));
}

// guide/10 §4: the four kinds of path differ; latest departure.
TEST_F(TemporalE2EPatternTest, PathKinds) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    EXPECT_EQ(rows(std::string(FROM0) + "FASTEST FROM 0]->(b) RETURN b.id, TRAVEL_TIME(e), DEPARTURE(e), ARRIVAL(e) ORDER BY b.id"),
        (Rows{"0|7|1|8", "1|0|1|1", "2|0|4|4", "3|2|1|3", "4|2|4|6"}));
    EXPECT_EQ(rows(std::string(FROM0) + "SHORTEST FROM 0]->(b) RETURN b.id, length(e), ARRIVAL(e) ORDER BY b.id"),
        (Rows{"1|1|1", "2|1|4", "3|2|5", "4|2|6"}));
    EXPECT_EQ(rows("MATCH (a:Account {id: 0})-[e:Transfer* TEMPORAL LATEST BY 7]->(b:Account {id: 4}) RETURN DEPARTURE(e)"),
        Rows{"4"});
    EXPECT_EQ(rows("MATCH (a:Account {id: 0})-[e:Transfer* TEMPORAL LATEST BY 8]->(b:Account {id: 3}) RETURN DEPARTURE(e)"),
        Rows{"1"});
    // WSHORTEST(amount): amount = the rel's position in G0, cost = R1's cheapest.
    auto g = ref::fixtureG0();
    for (auto& e : g.edges) {
        e.w = static_cast<double>(e.eid);
    }
    Rows expect;
    for (auto& r : ref::cheapestPaths(g, ref::PathRule{}, ref::Seed{0, 0})) {
        if (r.v != 0) {
            expect.push_back(std::to_string(r.v) + "|" + Value(r.cost).toString() + "|" + std::to_string(r.arrival));
        }
    }
    EXPECT_EQ(rows(std::string(FROM0) + "WSHORTEST(amount) FROM 0]->(b) RETURN b.id, COST(e), ARRIVAL(e) ORDER BY b.id"),
        expect);
    // TO-04: Pareto pruning is refused for WAIT.
    EXPECT_NE(error(std::string(FROM0) + "FASTEST FROM 0 WAIT 3]->(b) RETURN b.id").find("monotone"), std::string::npos);
    EXPECT_NE(error("MATCH (a:Account)-[e:Transfer* TEMPORAL EARLIEST FROM 0]-(b) RETURN b").find("direction"),
        std::string::npos);
}

// TP-07: the interval availability example G4 of guide/10 §4.
TEST_F(TemporalE2EPatternTest, IntervalAvailability) {
    run("CREATE NODE TABLE Stop(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE Link(FROM Stop TO Stop, vf INT64, vt INT64, d INT64, VALID TIME (vf, vt))");
    const LogicalType i(TypeID::INT64);
    auto I = [](int64_t x) { return Value(x); };
    loadRows(*db, "Stop", {i}, {{I(0)}, {I(1)}, {I(2)}});
    loadRows(*db, "Link", {i, i, i, i, i},
        {{I(0), I(1), I(1), I(3), I(1)}, {I(1), I(2), I(0), I(2), I(1)}, {I(1), I(2), I(5), I(8), I(1)},
            {I(0), I(2), I(6), I(9), I(1)}});
    auto q = [&](const std::string& part) {
        return rows("MATCH (a:Stop {id: 0})-[e:Link* TEMPORAL INTERVAL " + part +
                    "]->(b) RETURN b.id, ARRIVAL(e) ORDER BY b.id");
    };
    EXPECT_EQ(q("FROM 0"), (Rows{"1|1", "2|1"}));
    EXPECT_EQ(q("FROM 2"), (Rows{"1|2", "2|5"}));
    EXPECT_EQ(q("FROM 4"), (Rows{"2|6"}));
    EXPECT_EQ(q("DURATION 1 FROM 0"), (Rows{"1|2", "2|6"}));
    EXPECT_EQ(q("DURATION d FROM 0"), (Rows{"1|2", "2|6"})); // the property d (all 1)
}

// Per-row parameters: every UNWIND row is one query of the batch; random graphs against R1.
TEST_F(TemporalE2EPatternTest, RandomGraphsVsR1) {
    std::mt19937_64 rng(777);
    for (int iter = 0; iter < 10; ++iter) {
        SetUp();
        auto g = randomGraph(rng, 12, 35, 14);
        loadGraph(g, "INT64", true);
        std::string seeds = "[";
        std::vector<std::pair<int32_t, int64_t>> s;
        for (int q = 0; q < 5; ++q) {
            s.emplace_back(static_cast<int32_t>(rng() % g.numVertices), static_cast<int64_t>(rng() % 15) - 1);
            seeds += std::string(q ? ", " : "") + "{q: " + std::to_string(q) + ", v: " + std::to_string(s[q].first) +
                     ", t: " + std::to_string(s[q].second) + "}";
        }
        seeds += "]";
        for (auto [kind, rule] : {std::pair{"EARLIEST FROM s.t", TimeRule::FWD},
                 std::pair{"EARLIEST FROM s.t DEADLINE s.t + 6", TimeRule::DEADLINE},
                 std::pair{"SHORTEST FROM s.t", TimeRule::FWD}, std::pair{"FASTEST FROM s.t", TimeRule::FWD}}) {
            Rows expect;
            const bool shortest = std::string(kind).rfind("SHORTEST", 0) == 0;
            const bool fastest = std::string(kind).rfind("FASTEST", 0) == 0;
            for (int q = 0; q < 5; ++q) {
                const ref::PathRule r{rule, true, s[q].second + 6, PathDirection::OUT};
                const ref::Seed seed{s[q].first, s[q].second};
                if (shortest) {
                    for (auto& a : ref::fewestHopPaths(g, r, seed)) {
                        if (a.hops > 0) {
                            expect.push_back(std::to_string(q) + "|" + std::to_string(a.v) + "|" +
                                             std::to_string(a.arrival) + "|" + std::to_string(a.hops));
                        }
                    }
                } else if (fastest) {
                    for (auto& a : ref::fastestPaths(g, r, seed)) {
                        expect.push_back(std::to_string(q) + "|" + std::to_string(a.v) + "|" +
                                         std::to_string(a.arrival) + "|" + std::to_string(a.hops));
                    }
                } else {
                    for (auto& a : ref::bestArrival(g, r, seed, -1)) {
                        if (a.v != seed.v) {
                            expect.push_back(std::to_string(q) + "|" + std::to_string(a.v) + "|" +
                                             std::to_string(a.time) + "|" + std::to_string(a.hops));
                        }
                    }
                    if (auto c = ref::temporalCycle(g, r, seed, 30)) {
                        expect.push_back(std::to_string(q) + "|" + std::to_string(seed.v) + "|" +
                                         std::to_string(c->returnTime) + "|" + std::to_string(c->hops));
                    }
                }
            }
            std::sort(expect.begin(), expect.end());
            auto got = rows("UNWIND " + seeds + " AS s MATCH (a:Account {id: s.v})-[e:Transfer* TEMPORAL " + kind +
                            "]->(b) RETURN s.q, b.id, ARRIVAL(e), length(e)");
            std::sort(got.begin(), got.end());
            ASSERT_EQ(got, expect) << "graph " << iter << " " << kind;
        }
    }
}

// PL-T10 / PL-T11 / PL-T12 on the Cypher path: EXPLAIN shows the rewritten frontier plan.
TEST_F(TemporalE2EPatternTest, PlannerRewritesVisible) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    auto plan = [&](const std::string& q) {
        auto r = conn->query("EXPLAIN " + q);
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : std::string();
    };
    const auto fwd = plan(std::string(FROM0) + "EARLIEST FROM 0]->(b) RETURN b.id");
    std::cout << fwd << "\n";
    EXPECT_NE(fwd.find("merge(q,v)MIN_T)"), std::string::npos) << fwd; // PL-T10: early merge
    const auto wait = plan(std::string(FROM0) + "EARLIEST FROM 0 WAIT 3 DEADLINE 7]->(b) RETURN b.id");
    EXPECT_NE(wait.find("merge(q,v,tau)ANY"), std::string::npos) << wait;   // PL-T12 kept for WAIT
    EXPECT_NE(wait.find("t<=$deadline"), std::string::npos) << wait;        // PL-T11 pushed down
    // ... and the answers agree with the rewritten plans' meaning.
    EXPECT_EQ(rows(std::string(FROM0) + "EARLIEST FROM 0 WAIT 3 DEADLINE 7]->(b) RETURN b.id, ARRIVAL(e) ORDER BY b.id"),
        rows("CALL T_REACH_WAIT('Transfer', seeds := [{v: 0, t0: 0}], delta := 3) WHERE node.id <> 0 AND arrival <= 7 "
             "RETURN node.id, arrival ORDER BY node.id"));
}
