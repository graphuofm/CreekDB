// The temporal table functions end to end through creekdb::Connection: CALL PROJECT_TEMPORAL_GRAPH and
// T_* (guide/01 §11, guide/07 CY-T1 / CY-T2, guide/09 XT-90), every example of guide/01 and random
// graphs against R1 through the whole engine.
#include <map>
#include <random>
#include <set>

#include <array>
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "e2e_util.h"
#include "main/query_result_impl.h"
#include "reference/r1.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalE2ECallTest : public TemporalE2E {
protected:
    void project(const std::string& name = "TG") {
        run("CALL PROJECT_TEMPORAL_GRAPH('" + name + "', ['Account'], ['Transfer'], 'ts')");
    }
};

using Rows = std::vector<std::string>;

// G-12 (review of 2026-11-17): a temporal projection belongs to the database that defined it and can be dropped.
// The definitions used to be one list for the process: another database read them, ran them against its own
// tables and replaced them.
TEST_F(TemporalE2ECallTest, ProjectionsBelongToTheirDatabase) {
    const auto schema = [](Connection& c) {
        for (const char* q : {"CREATE NODE TABLE Account(id INT64, PRIMARY KEY(id))",
                 "CREATE REL TABLE Transfer(FROM Account TO Account, ts INT64)",
                 "CREATE REL TABLE Other(FROM Account TO Account, ts INT64)", "CREATE (:Account {id: 0}), (:Account {id: 1})",
                 "MATCH (a:Account {id: 0}), (b:Account {id: 1}) CREATE (a)-[:Transfer {ts: 5}]->(b)"}) {
            auto r = c.query(q);
            ASSERT_TRUE(r->isSuccess()) << q << ": " << r->getErrorMessage();
        }
    };
    schema(*conn);
    Database second(":memory:", e2eConfig());
    Connection other(&second);
    schema(other);
    project("TenantOne");
    const std::string reach = "CALL T_REACH('TenantOne', seeds := [{v: 0, t0: 0}]) RETURN count(*)";
    EXPECT_EQ(rows(reach), (Rows{"2"}));
    // The other database has no such projection, though it has tables of the same names...
    auto r = other.query(reach);
    EXPECT_FALSE(r->isSuccess());
    // ... and one it defines under the name is its own: the first database's is not replaced.
    ASSERT_TRUE(other.query("CALL PROJECT_TEMPORAL_GRAPH('TenantOne', ['Account'], ['Other'], 'ts')")->isSuccess());
    EXPECT_EQ(other.query(reach)->toString(), "1");
    EXPECT_EQ(rows(reach), (Rows{"2"}));
    // Every connection of a database sees its projections; DROP_TEMPORAL_GRAPH removes one.
    Connection sameDatabase(db.get());
    EXPECT_EQ(sameDatabase.query(reach)->toString(), "2");
    EXPECT_EQ(rows("CALL DROP_TEMPORAL_GRAPH('tenantone') RETURN *"), (Rows{"tenantone"}));
    EXPECT_FALSE(sameDatabase.query(reach)->isSuccess());
    EXPECT_NE(error("CALL DROP_TEMPORAL_GRAPH('TenantOne')").find("does not exist"), std::string::npos);
    EXPECT_EQ(other.query(reach)->toString(), "1");
}

// ST-T2 / ST-T8: the checks and statistics of the T-CSR as table functions.
TEST_F(TemporalE2ECallTest, ValidateAndStats) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    EXPECT_EQ(rows("CALL T_VALIDATE('Transfer') RETURN direction, edges, valid, problem ORDER BY direction"),
        (Rows{"IN|9|true|", "OUT|9|true|"}));
    auto stats = rows("CALL T_GRAPH_STATS('Transfer', quantiles := 3) WHERE direction = 'OUT' "
                      "RETURN vertices, edges, min_time, max_time, size(quantiles), quantiles[1], quantiles[3]");
    auto host = rows("MATCH ()-[t:Transfer]->() RETURN min(t.ts), max(t.ts)");
    ASSERT_EQ(host.size(), 1u);
    const auto bar = host[0].find('|');
    const auto lo = host[0].substr(0, bar), hi = host[0].substr(bar + 1);
    EXPECT_EQ(stats, Rows{"5|9|" + lo + "|" + hi + "|3|" + lo + "|" + hi});
    // The degree histogram adds up to the vertices.
    EXPECT_EQ(rows("CALL T_GRAPH_STATS('Transfer') WHERE direction = 'OUT' RETURN list_sum(degree_histogram)"), Rows{"5"});
}

// Review C6 / V21: a rel without an event time is not an event: the T_* calls on the table still
// run and give what they gave without it, and T_VALIDATE counts the timed rels only. (End to end
// the T-CSR never saw such a row even before the review; the build now drops them explicitly.)
TEST_F(TemporalE2ECallTest, NullEventTimeRelsAreNotEvents) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    const std::string reach = "CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}, {v: 2, t0: 1}]) RETURN q, node.id, arrival ORDER BY q, node.id, arrival";
    const LogicalType i(TypeID::INT64), d(TypeID::DOUBLE);
    loadRows(*db, "Transfer", {i, i, i, d}, {{Value(int64_t{0}), Value(int64_t{4}), Value::null(TypeID::INT64), Value(99.0)}});
    EXPECT_EQ(rows("MATCH ()-[t:Transfer]->() WHERE t.ts IS NULL RETURN count(*)"), Rows{"1"});
    // The T-CSR is built now, from a table that holds the untimed rel.
    const auto withNull = rows(reach);
    ASSERT_FALSE(withNull.empty());
    SetUp();
    loadGraph(ref::fixtureG0(), "INT64", true);
    EXPECT_EQ(rows(reach), withNull);
    loadRows(*db, "Transfer", {i, i, i, d}, {{Value(int64_t{0}), Value(int64_t{4}), Value::null(TypeID::INT64), Value(99.0)}});
    EXPECT_EQ(rows(reach), withNull); // appended after the first build: merged in, still not an event
    EXPECT_EQ(rows("CALL T_VALIDATE('Transfer') RETURN direction, edges, valid ORDER BY direction"), (Rows{"IN|9|true", "OUT|9|true"}));
    EXPECT_EQ(rows("CALL T_KHOP('Transfer', k := 1, seeds := [{v: 0, t0: 0}]) WHERE node.id = 4 RETURN count(*)"), Rows{"0"});
}

// TM-11 / TM-12: vertex-grouped reads and chunked expansion leave every answer unchanged.
TEST_F(TemporalE2ECallTest, GroupingAndBudgetKeepResults) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    const std::string seeds = "seeds := [{v: 0, t0: 0}, {v: 1, t0: 0}, {v: 2, t0: 1}]";
    const std::string tail = ") RETURN q, node.id, arrival, hops ORDER BY q, node.id, arrival, hops";
    for (const std::string fn : {"T_REACH('Transfer', ", "T_KHOP('Transfer', k := 3, "}) {
        const auto plain = rows("CALL " + fn + seeds + tail);
        ASSERT_FALSE(plain.empty());
        EXPECT_EQ(rows("CALL " + fn + seeds + ", group_by_vertex := true" + tail), plain);
        EXPECT_EQ(rows("CALL " + fn + seeds + ", max_expand_rows := 1" + tail), plain);
        EXPECT_EQ(rows("CALL " + fn + seeds + ", max_expand_rows := 2, group_by_vertex := true" + tail), plain);
    }
}

// CY-T2: seeds from a file: one call is one batch, as with a parameter list.
TEST_F(TemporalE2ECallTest, SeedsFromFile) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    const auto path = std::filesystem::path(::testing::TempDir()) / ("creekdb_seeds_" + std::to_string(::getpid()) + ".csv");
    {
        std::ofstream out(path);
        out << "v,t0,deadline\n0,0,100\n1,0,3\n";
    }
    const auto fromFile = rows("CALL T_REACH('Transfer', seeds := '" + path.string() + "', mode := 'DEADLINE') "
                               "RETURN q, node.id, arrival ORDER BY q, node.id");
    EXPECT_EQ(fromFile, rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0, deadline: 100}, {v: 1, t0: 0, deadline: 3}], "
                             "mode := 'DEADLINE') RETURN q, node.id, arrival ORDER BY q, node.id"));
    std::filesystem::remove(path);
}

// TL-03: negatives never name the true destination; historical ones are past destinations, inductive
// ones appear only after the split; the same seeds give the same draw whatever the batch.
TEST_F(TemporalE2ECallTest, NegativeSamples) {
    reference::TemporalGraph g;
    g.numVertices = 6;
    // 0 -> 1, 2 before the split at 10; 0 -> 3, 2 after it.
    int64_t eid = 0;
    for (auto [a, b, t] : std::vector<std::array<int, 3>>{{0, 1, 2}, {0, 2, 4}, {0, 3, 12}, {0, 2, 13}, {1, 4, 3}}) {
        g.edges.push_back({a, b, static_cast<int64_t>(t), eid++});
    }
    loadGraph(g, "INT64", true);
    const auto call = [&](const std::string& kind, const std::string& seed) {
        return "CALL T_NEGATIVE_SAMPLES('Transfer', seeds := [" + seed + "], kind := '" + kind + "', k := 40) ";
    };
    const std::string early = "{v: 0, t0: 11, dst: 5, split: 10}";
    EXPECT_EQ(rows(call("RANDOM", "{v: 0, t0: 11, dst: 5, rng_seed: 7}") + "WHERE neg.id = 5 RETURN count(*)"), Rows{"0"});
    // The destinations of the data are 1..4. With k = 40 that is each of them once, and first what the kind prefers.
    EXPECT_EQ(rows(call("HISTORICAL", early) + "RETURN count(*), count(DISTINCT neg.id)"), Rows{"4|4"});
    EXPECT_EQ(rows(call("HISTORICAL", early) + "WHERE j = 2 OR j = 3 RETURN neg.id ORDER BY neg.id"), (Rows{"3", "4"}));
    EXPECT_EQ(rows(call("INDUCTIVE", early) + "RETURN count(*), count(DISTINCT neg.id)"), Rows{"4|4"});
    EXPECT_EQ(rows(call("INDUCTIVE", early) + "WHERE j = 0 RETURN neg.id"), Rows{"3"});
    // Nothing to draw from falls back to uniform over everything but dst.
    EXPECT_EQ(rows(call("INDUCTIVE", "{v: 4, t0: 11, dst: 0, split: 10}") + "WHERE neg.id = 0 RETURN count(*)"), Rows{"0"});
    // Counter-based: q = 1 of a batch draws what q = 0 alone draws from the same key... (the key
    // contains q, so two seeds of one batch are independent, and a re-run repeats).
    EXPECT_EQ(rows(call("RANDOM", "{v: 0, t0: 11, dst: 5, rng_seed: 7}") + "RETURN j, neg.id ORDER BY j"),
        rows(call("RANDOM", "{v: 0, t0: 11, dst: 5, rng_seed: 7}") + "RETURN j, neg.id ORDER BY j"));
}

// TL-04 / TL-05: features at each (entity, time) from the past only; time-aware common neighbours.
TEST_F(TemporalE2ECallTest, PointInTimeFeatures) {
    loadGraph(ref::fixtureG0(), "INT64", true);
    // Against the plain query over the same past, per seed.
    for (int v = 0; v < 5; ++v) {
        for (int64_t t : {0, 2, 4, 9}) {
            const auto feature = rows("CALL T_DEGREE('Transfer', seeds := [{v: " + std::to_string(v) + ", t0: " + std::to_string(t) +
                                      "}]) RETURN degree, last");
            const auto past = rows("MATCH (a:Account {id: " + std::to_string(v) + "})-[e:Transfer]->() WHERE e.ts < " +
                                   std::to_string(t) + " RETURN count(*), max(e.ts)");
            EXPECT_EQ(feature, past) << v << " " << t;
        }
    }
    // A batch: per row its own time and window; the decayed sum.
    auto batch = rows("CALL T_DEGREE('Transfer', seeds := [{v: 0, t0: 9, window: NULL}, {v: 0, t0: 9, window: 6}, {v: 0, t0: 1, window: NULL}], lambda := 0.0) "
                      "RETURN q, degree, decayed ORDER BY q");
    EXPECT_EQ(batch, (Rows{"0|2|2.0", "1|1|1.0", "2|0|0.0"})); // 0->1 @1, 0->2 @4
    // UNWIND / AT VALID TIME form of feature extraction is in TemporalE2EValidTimeTest.PointInTimeRows.
    auto cn = rows("CALL T_COMMON_NEIGHBORS('Transfer', seeds := [{v: 0, other: 1, t0: 100}, {v: 0, other: 1, t0: 2}]) RETURN q, count ORDER BY q");
    ASSERT_FALSE(cn.empty());
    EXPECT_EQ(cn[0], "0|1"); // 0 -> {1, 2}, 1 -> {2, 3} in G0: they share 2 ...
    ASSERT_EQ(cn.size(), 2u);
    EXPECT_EQ(cn[1], "1|0"); // ... but not before time 2
}

} // namespace

// guide/01 §1: one call, a batch of three queries; the same vertex at two times is two queries.
TEST_F(TemporalE2ECallTest, SpecSection1Batch) {
    loadGraph(ref::fixtureG0());
    EXPECT_EQ(rows("CALL PROJECT_TEMPORAL_GRAPH('TG', ['Account'], ['Transfer'], 'ts') RETURN *"), Rows{"TG"});
    auto r = rows("CALL T_REACH('TG', seeds := [{v: 0, t0: 0, deadline: 5}, {v: 0, t0: 3, deadline: 8}, "
                  "{v: 4, t0: 1, deadline: 7}], mode := 'DEADLINE') "
                  "RETURN q, node.id AS v, arrival, hops ORDER BY q, v");
    Rows expect;
    const int64_t seeds[3][3] = {{0, 0, 5}, {0, 3, 8}, {4, 1, 7}};
    for (int q = 0; q < 3; ++q) {
        for (auto& a : ref::bestArrival(ref::fixtureG0(),
                 ref::PathRule{TimeRule::DEADLINE, true, seeds[q][2], PathDirection::OUT},
                 ref::Seed{static_cast<int32_t>(seeds[q][0]), seeds[q][1]}, -1)) {
            expect.push_back(std::to_string(q) + "|" + std::to_string(a.v) + "|" + std::to_string(a.time) +
                             "|" + std::to_string(a.hops));
        }
    }
    EXPECT_EQ(r, expect);
    // The DEADLINE 5 column of QY-02.
    EXPECT_EQ(std::vector<std::string>(r.begin(), r.begin() + 4),
        (Rows{"0|0|0|0", "0|1|1|1", "0|2|2|2", "0|3|3|3"}));
}

TEST_F(TemporalE2ECallTest, QY01ToQY10Examples) {
    loadGraph(ref::fixtureG0());
    project();
    EXPECT_EQ(rows("CALL T_KHOP('TG', seeds := [{v: 0, t0: 0}], k := 2, mode := 'FWD', dir := 'OUT') "
                   "RETURN q, node.id AS v, arrival, hops ORDER BY v"),
        (Rows{"0|0|0|0", "0|1|1|1", "0|2|2|2", "0|3|5|2", "0|4|6|2"}));
    EXPECT_EQ(rows("CALL T_REACH('TG', seeds := [{v: 0, t0: 0}]) RETURN node.id AS v, arrival, hops ORDER BY v"),
        (Rows{"0|0|0", "1|1|1", "2|2|2", "3|3|3", "4|6|2"}));
    EXPECT_EQ(rows("CALL T_CYCLE('TG', seeds := [{v: 0, t0: 0, deadline: 10}], k := 4) RETURN q, return_time, hops"),
        Rows{"0|8|3"});
    EXPECT_EQ(rows("CALL T_CYCLE('TG', seeds := [{v: 0, t0: 0, deadline: 10}], k := 2) RETURN q, return_time, hops"),
        Rows{});
    EXPECT_EQ(rows("CALL T_SAMPLE_RECENT('TG', seeds := [{v: 3, t0: 9}], fanouts := [2, 2], dir := 'IN') "
                   "RETURN q, layer, node.id AS v, tau, nbr.id AS u, t, rel.amount AS eid ORDER BY layer, v, u"),
        (Rows{"0|1|3|9|1|5|3.0", "0|1|3|9|2|3|4.0", "0|2|1|5|0|1|0.0",
            "0|2|2|3|1|2|2.0"}));
    EXPECT_EQ(rows("CALL T_WALK('TG', seeds := [{v: 0, t0: 0}, {v: 0, t0: 0}, {v: 0, t0: 0}, {v: 0, t0: 0}], "
                   "length := 3, rng_seed := 42) RETURN q, step, node.id, t, rel.amount ORDER BY q, step"),
        (Rows{"0|1|1|1|0.0", "0|2|2|2|2.0", "0|3|4|6|5.0", "1|1|2|4|1.0",
            "1|2|4|6|5.0", "2|1|2|4|1.0", "2|2|4|6|5.0", "3|1|1|1|0.0",
            "3|2|2|2|2.0", "3|3|4|6|5.0"}));
    EXPECT_EQ(rows("CALL T_REACH_SERIES('TG', v := 0, times := [0, 3], window := 5) RETURN q, count ORDER BY q"),
        (Rows{"0|3", "1|2"}));
    EXPECT_EQ(rows("CALL T_COUNT_PATHS('TG', seeds := [{v: 0, t0: 0}], k := 3, mode := 'FWD') "
                   "RETURN node.id AS v, count ORDER BY v"),
        (Rows{"0|1", "1|1", "2|2", "3|2", "4|3"}));
    EXPECT_EQ(rows("CALL T_TRIANGLES('TG', seeds := [{v: 0, t0: -1}, {v: 4, t0: -1}, {v: 1, t0: -1}], delta := 10) "
                   "RETURN q, b.id, c.id, t1, t2, t3 ORDER BY q"),
        (Rows{"0|1|3|1|5|8", "1|0|2|2|4|6"}));
    EXPECT_EQ(rows("CALL T_ASOF('TG', seeds := [{v: 3, t0: 9}], window := 5, dir := 'IN') RETURN q, nbr.id, t, rel.amount"),
        Rows{"0|1|5|3.0"});
    EXPECT_EQ(rows("CALL T_ASOF('TG', seeds := [{v: 3, t0: 9}], window := 5, dir := 'OUT') "
                   "RETURN nbr.id AS u, t ORDER BY u"),
        (Rows{"0|8", "4|7"}));
    // QY-03 on G1 in another graph of the same database.
    run("CREATE NODE TABLE Stop(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE Ride(FROM Stop TO Stop, ts INT64)");
    loadRows(*db, "Stop", {LogicalType(TypeID::INT64)}, {{Value(int64_t{0})}, {Value(int64_t{1})},
        {Value(int64_t{2})}, {Value(int64_t{3})}});
    const LogicalType i64(TypeID::INT64);
    loadRows(*db, "Ride", {i64, i64, i64},
        {{Value(int64_t{0}), Value(int64_t{1}), Value(int64_t{1})}, {Value(int64_t{0}), Value(int64_t{2}), Value(int64_t{2})},
            {Value(int64_t{2}), Value(int64_t{1}), Value(int64_t{3})}, {Value(int64_t{1}), Value(int64_t{3}), Value(int64_t{6})}});
    run("CALL PROJECT_TEMPORAL_GRAPH('G1', ['Stop'], ['Ride'], 'ts')");
    EXPECT_EQ(rows("CALL T_REACH_WAIT('G1', seeds := [{v: 0, t0: 0}], delta := 3, dir := 'OUT') "
                   "RETURN node.id AS v, arrival, hops ORDER BY v"),
        (Rows{"0|0|0", "1|1|1", "2|2|1", "3|6|3"}));
}

// guide/10 §4 through the path-kind calls, and TP-03 latest departure.
TEST_F(TemporalE2ECallTest, PathKinds) {
    loadGraph(ref::fixtureG0());
    project();
    EXPECT_EQ(rows("CALL T_FASTEST('TG', seeds := [{v: 0, t0: 0}]) RETURN node.id AS v, duration ORDER BY v"),
        (Rows{"0|7", "1|0", "2|0", "3|2", "4|2"}));
    EXPECT_EQ(rows("CALL T_SHORTEST('TG', seeds := [{v: 0, t0: 0}]) RETURN node.id AS v, hops, arrival ORDER BY v"),
        (Rows{"0|0|0", "1|1|1", "2|1|4", "3|2|5", "4|2|6"}));
    EXPECT_EQ(rows("CALL T_WSHORTEST('TG', seeds := [{v: 0, t0: 0}]) RETURN node.id AS v, cost, hops ORDER BY v"),
        (Rows{"0|0.0|0", "1|1.0|1", "2|1.0|1", "3|2.0|2", "4|2.0|2"}));
    // TP-03: latest departure from v0 to reach v4 by 7 is 4.
    EXPECT_EQ(rows("CALL T_REACH('TG', seeds := [{v: 4, t0: 7}], mode := 'BWD', dir := 'IN') "
                   "WHERE node.id = 0 RETURN arrival"),
        Rows{"4"});
    EXPECT_NE(error("CALL T_FASTEST('TG', seeds := [{v: 0, t0: 0, delta: 3}], mode := 'WAIT') RETURN *")
                  .find("monotone"),
        std::string::npos);
    // TP-01 as a call: every 1..3-hop time-respecting path.
    EXPECT_EQ(rows("CALL T_PATHS('TG', seeds := [{v: 0, t0: 0}], max_hops := 3) RETURN count(*)"), Rows{"9"});
    EXPECT_EQ(rows("CALL T_PATHS('TG', seeds := [{v: 0, t0: 0}], max_hops := 3, semantics := 'ACYCLIC') RETURN count(*)"),
        Rows{"8"});
}

// NODE / REL values, YIELD, WHERE, the TEMPORAL namespace, parameters, implicit projection,
// TIMESTAMP times, errors.
TEST_F(TemporalE2ECallTest, ValuesAndForms) {
    loadGraph(ref::fixtureG0());
    project();
    EXPECT_EQ(rows("CALL TEMPORAL.T_ASOF('TG', seeds := [{v: 3, t0: 9}], window := 5) "
                   "RETURN nbr.name, rel.ts, label(rel), label(nbr)"),
        Rows{"n1|5|Transfer|Account"});
    EXPECT_EQ(rows("CALL T_REACH('TG', seeds := [{v: 0, t0: 0}]) YIELD node AS n, arrival AS a "
                   "WHERE a > 2 RETURN n.name, a ORDER BY a"),
        (Rows{"n3|3", "n4|6"}));
    // Parameters.
    auto stmt = conn->prepare("CALL T_REACH('TG', seeds := $seeds, mode := 'DEADLINE') RETURN q, count(*)");
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    const auto seedType = LogicalType::structOf({StructField("v", LogicalType(TypeID::INT64)),
        StructField("t0", LogicalType(TypeID::INT64)), StructField("deadline", LogicalType(TypeID::INT64))});
    auto seed = [&](int64_t v, int64_t t0, int64_t d) {
        return Value::nested(seedType, {Value(v), Value(t0), Value(d)});
    };
    auto res = conn->execute(stmt.get(),
        {{"seeds", Value::nested(LogicalType::list(seedType), {seed(0, 0, 5), seed(0, 3, 8)})}});
    ASSERT_TRUE(res->isSuccess()) << res->getErrorMessage();
    EXPECT_EQ(res->toString(), "0|4\n1|3");
    // EC-02: a key that does not exist names the seed.
    auto e = error("CALL T_REACH('TG', seeds := [{v: 0, t0: 0}, {v: 99, t0: 0}]) RETURN *");
    EXPECT_NE(e.find("seed 1"), std::string::npos) << e;
    EXPECT_NE(e.find("99"), std::string::npos) << e;
    EXPECT_NE(error("CALL T_REACH('NoSuchGraph', seeds := [{v: 0, t0: 0}]) RETURN *").find("does not exist"),
        std::string::npos);
    EXPECT_NE(error("CALL T_REACH('TG', seeds := [{v: 0, t0: 0}], mode := 'DEADLINE') RETURN *").find("deadline"),
        std::string::npos);
    // L4: non-strict counting without k is refused by the legality check.
    EXPECT_NE(error("CALL T_COUNT_PATHS('TG', seeds := [{v: 0, t0: 0}], strict := false) RETURN *").find("L4"),
        std::string::npos);
}

TEST_F(TemporalE2ECallTest, EventTimeTableAndTimestamps) {
    // A rel table with EVENT TIME is a temporal graph by itself (guide/01 §1), here with TIMESTAMPs.
    auto g = ref::fixtureG0();
    for (auto& e : g.edges) {
        e.t = 1'700'000'000'000'000 + e.t * 60'000'000; // minutes after a fixed instant
    }
    loadGraph(g, "TIMESTAMP", true);
    auto r = rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: timestamp('2023-11-14 22:13:20')}]) "
                  "RETURN node.id AS v, arrival, hops ORDER BY v");
    ASSERT_EQ(r.size(), 5u);
    EXPECT_EQ(r[4], "4|2023-11-14 22:19:20|2");
    // Windows as INTERVALs.
    EXPECT_EQ(rows("CALL T_ASOF('Transfer', seeds := [{v: 3, t0: timestamp('2023-11-14 22:22:20')}], "
                   "window := INTERVAL('5 minutes'), dir := 'IN') RETURN nbr.id"),
        Rows{"1"});
}

// Random graphs and batches of seeds: the whole engine against R1 (TS-T02 through Cypher).
TEST_F(TemporalE2ECallTest, RandomGraphsVsR1) {
    std::mt19937_64 rng(4242);
    for (int iter = 0; iter < 12; ++iter) {
        SetUp(); // a fresh database per graph
        auto g = randomGraph(rng, 15, 40, 15);
        loadGraph(g);
        project();
        std::string seeds = "[";
        std::vector<std::pair<int32_t, int64_t>> s;
        std::vector<int64_t> deadline;
        for (int q = 0; q < 6; ++q) {
            s.emplace_back(static_cast<int32_t>(rng() % g.numVertices), static_cast<int64_t>(rng() % 17) - 1);
            deadline.push_back(s.back().second + static_cast<int64_t>(rng() % 10));
            seeds += std::string(q ? ", " : "") + "{v: " + std::to_string(s[q].first) + ", t0: " +
                     std::to_string(s[q].second) + ", deadline: " + std::to_string(deadline[q]) +
                     ", delta: 3, window: 4}";
        }
        seeds += "]";
        for (auto [mode, rule] : {std::pair{"DEADLINE", TimeRule::DEADLINE}, std::pair{"WAIT", TimeRule::WAIT},
                 std::pair{"BWD_WINDOW", TimeRule::BWD_WINDOW}, std::pair{"FWD", TimeRule::FWD}}) {
            for (auto dir : {PathDirection::OUT, PathDirection::IN}) {
                Rows expect;
                for (int q = 0; q < 6; ++q) {
                    const int64_t param = rule == TimeRule::DEADLINE ? deadline[q] : rule == TimeRule::WAIT ? 3 : 4;
                    for (auto& a : ref::bestArrival(g, ref::PathRule{rule, true, param, dir},
                             ref::Seed{s[q].first, s[q].second}, -1)) {
                        expect.push_back(std::to_string(q) + "|" + std::to_string(a.v) + "|" +
                                         std::to_string(a.time) + "|" + std::to_string(a.hops));
                    }
                }
                std::sort(expect.begin(), expect.end());
                auto got = rows(std::string("CALL T_REACH('TG', seeds := ") + seeds + ", mode := '" + mode +
                                "', dir := '" + (dir == PathDirection::OUT ? "OUT" : "IN") +
                                "') RETURN q, node.id, arrival, hops");
                std::sort(got.begin(), got.end());
                ASSERT_EQ(got, expect) << "graph " << iter << " mode " << mode;
            }
        }
        // Path counts.
        Rows expect;
        for (int q = 0; q < 6; ++q) {
            for (auto& c : ref::countPaths(g, ref::PathRule{}, ref::Seed{s[q].first, s[q].second}, 3).rows) {
                expect.push_back(std::to_string(q) + "|" + std::to_string(c.v) + "|" + std::to_string(c.count));
            }
        }
        std::sort(expect.begin(), expect.end());
        auto got = rows("CALL T_COUNT_PATHS('TG', seeds := " + seeds + ", k := 3) RETURN q, node.id, count");
        std::sort(got.begin(), got.end());
        ASSERT_EQ(got, expect) << "graph " << iter;
    }
}

// TL-01: neighbour sampling policies strictly before tau (no future leak), through CALL.
// TL-03: TGB's NegativeEdgeGenerator: distinct destinations of a range, not the positives of the instant; hist_rnd takes up to half
// from what the source saw before the split, the rest from what it did not.
TEST_F(TemporalE2ECallTest, NegativeSamplesTgbProtocol) {
    run("CREATE NODE TABLE N(id INT64 PRIMARY KEY)");
    run("CREATE REL TABLE R(FROM N TO N, ts INT64, EVENT TIME (ts))");
    for (int i = 0; i < 30; i++) {
        run("CREATE (:N {id: " + std::to_string(i) + "})");
    }
    // Sources 0..9, destinations 10..29. Source 0 saw 10, 11, 12 before 100 and goes to 13, 14 at 200.
    for (const auto& [a, b, t] : std::vector<std::tuple<int, int, int>>{{0, 10, 1}, {0, 11, 2}, {0, 12, 3}, {0, 12, 4}, {0, 13, 200}, {0, 14, 200}, {1, 10, 5}}) {
        run("MATCH (a:N {id: " + std::to_string(a) + "}), (b:N {id: " + std::to_string(b) + "}) CREATE (a)-[:R {ts: " + std::to_string(t) + "}]->(b)");
    }
    const std::string seed = "seeds := [{v: 0, t0: 200, dst: 13, split: 100, rng_seed: 7}], first_dst := 10, last_dst := 29";
    const auto call = [&](const std::string& kind, int k) {
        return "CALL T_NEGATIVE_SAMPLES('R', " + seed + ", kind := '" + kind + "', k := " + std::to_string(k) + ") ";
    };
    // rnd: distinct, inside the range, without the positives 13 and 14; all 18 others when asked for more.
    EXPECT_EQ(rows(call("TGB_RND", 5) + "RETURN count(*), count(DISTINCT neg.id), min(neg.id) >= 10, max(neg.id) <= 29"), Rows{"5|5|true|true"});
    EXPECT_EQ(rows(call("TGB_RND", 100) + "RETURN count(*), count(DISTINCT neg.id)"), Rows{"18|18"});
    EXPECT_EQ(rows(call("TGB_RND", 100) + "WHERE neg.id = 13 OR neg.id = 14 RETURN count(*)"), Rows{"0"});
    // hist_rnd, k = 10: the 3 seen ones (up to 5 allowed) and 7 others, none of them seen.
    EXPECT_EQ(rows(call("TGB_HIST_RND", 10) + "WHERE neg.id IN [10, 11, 12] RETURN count(*)"), Rows{"3"});
    EXPECT_EQ(rows(call("TGB_HIST_RND", 10) + "RETURN count(*), count(DISTINCT neg.id)"), Rows{"10|10"});
    // k = 2: floor(2 * 0.5) = 1 historical, 1 not.
    EXPECT_EQ(rows(call("TGB_HIST_RND", 2) + "WHERE neg.id IN [10, 11, 12] RETURN count(*)"), Rows{"1"});
    EXPECT_EQ(rows(call("TGB_HIST_RND", 2) + "RETURN count(*)"), Rows{"2"});
    // RANDOM and HISTORICAL are these two, and the range defaults to that of the data: here 10..14.
    EXPECT_EQ(rows(call("RANDOM", 5) + "RETURN j, neg.id ORDER BY j"), rows(call("TGB_RND", 5) + "RETURN j, neg.id ORDER BY j"));
    EXPECT_EQ(rows(call("HISTORICAL", 10) + "RETURN j, neg.id ORDER BY j"), rows(call("TGB_HIST_RND", 10) + "RETURN j, neg.id ORDER BY j"));
    const std::string plain = "seeds := [{v: 0, t0: 200, dst: 13, rng_seed: 7}], k := 100";
    EXPECT_EQ(rows("CALL T_NEGATIVE_SAMPLES('R', " + plain + ") RETURN neg.id ORDER BY neg.id"), (Rows{"10", "11", "12"}));
    // Without a split the past of t is the history, never its future: at 3 source 0 has seen 10 and 11.
    const std::string early = "seeds := [{v: 0, t0: 3, dst: 14, rng_seed: 7}], kind := 'HISTORICAL', k := 4, hist_ratio := 1.0";
    EXPECT_EQ(rows("CALL T_NEGATIVE_SAMPLES('R', " + early + ") WHERE j < 2 RETURN neg.id ORDER BY neg.id"), (Rows{"10", "11"}));
    // The same query twice draws the same; each seen destination appears over many keys, no gap in j.
    EXPECT_EQ(rows(call("TGB_RND", 5) + "RETURN j, neg.id ORDER BY j"), rows(call("TGB_RND", 5) + "RETURN j, neg.id ORDER BY j"));
    EXPECT_EQ(rows(call("TGB_RND", 100) + "RETURN max(j)"), Rows{"17"});
    // Roughly uniform: over many seeds each destination's share stays near its expectation.
    std::string many = "[";
    for (int q = 0; q < 2000; q++) {
        many += std::string(q ? "," : "") + "{v: 5, t0: 300, dst: 10, rng_seed: " + std::to_string(q) + "}";
    }
    many += "]";
    const auto counts = rows("CALL T_NEGATIVE_SAMPLES('R', seeds := " + many + ", first_dst := 10, last_dst := 29, kind := 'TGB_RND', k := 4) RETURN neg.id, count(*)");
    ASSERT_EQ(counts.size(), 19u); // all but dst
    for (const auto& r : counts) {
        const auto c = std::stoi(r.substr(r.find('|') + 1));
        EXPECT_GT(c, 300) << r; // expectation 8000 / 19 = 421, standard deviation about 20
        EXPECT_LT(c, 550) << r;
    }
}

// BM-22: mode was accepted and ignored, so a forward sample ran backward. TL-01 forward in time, as cuGraph's.
TEST_F(TemporalE2ECallTest, SampleRecentHonoursMode) {
    run("CREATE NODE TABLE N(id INT64 PRIMARY KEY)");
    run("CREATE REL TABLE R(FROM N TO N, ts INT64, EVENT TIME (ts))");
    for (int i = 0; i < 4; i++) {
        run("CREATE (:N {id: " + std::to_string(i) + "})");
    }
    for (const auto& [a, b, t] : std::vector<std::tuple<int, int, int>>{{0, 1, 1}, {0, 2, 2}, {0, 3, 3}, {1, 2, 4}}) {
        run("MATCH (a:N {id: " + std::to_string(a) + "}), (b:N {id: " + std::to_string(b) + "}) CREATE (a)-[:R {ts: " + std::to_string(t) + "}]->(b)");
    }
    const std::string seeds = "seeds := [{v: 0, t0: 2}], fanouts := [10], dir := 'OUT'";
    EXPECT_EQ(rows("CALL T_SAMPLE_RECENT('R', " + seeds + ", mode := 'FWD') RETURN nbr.id, t ORDER BY t"), (Rows{"3|3"}));
    EXPECT_EQ(rows("CALL T_SAMPLE_RECENT('R', " + seeds + ") RETURN nbr.id, t ORDER BY t"), (Rows{"1|1"}));
    EXPECT_EQ(rows("CALL T_SAMPLE_RECENT('R', " + seeds + ", mode := 'BWD') RETURN nbr.id, t ORDER BY t"), (Rows{"1|1"}));
    EXPECT_EQ(rows("CALL T_SAMPLE_RECENT('R', seeds := [{v: 0, t0: 0, deadline: 2}], fanouts := [10], dir := 'OUT', mode := 'DEADLINE') RETURN nbr.id, t ORDER BY t"),
        (Rows{"1|1", "2|2"}));
}

// Review W5: on TIMESTAMP data a per-second lambda makes every absolute weight underflow; the EXP
// draw still favours the nearest event (here: the only one it should ever pick).
TEST_F(TemporalE2ECallTest, ExpSamplingOnTimestamps) {
    constexpr int64_t SECOND = 1'000'000;
    std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
    for (int t = 1; t <= 6; ++t) {
        edges.emplace_back(0, t, t * SECOND);
    }
    loadGraph(ref::makeTemporalGraph(7, edges), "TIMESTAMP", true);
    for (int seed = 1; seed <= 5; ++seed) {
        EXPECT_EQ(rows("CALL T_SAMPLE_RECENT('Transfer', seeds := [{v: 0, t0: 0}], fanouts := [1], policy := 'EXP', "
                       "mode := 'FWD', dir := 'OUT', lambda := 0.5, rng_seed := " + std::to_string(seed) + ") RETURN nbr.id"),
            Rows{"1"}) << seed;
        EXPECT_EQ(rows("CALL T_SAMPLE_RECENT('Transfer', seeds := [{v: 0, t0: " + std::to_string(7 * SECOND) +
                       "}], fanouts := [1], policy := 'EXP', mode := 'BWD', dir := 'OUT', lambda := 0.5, rng_seed := " +
                       std::to_string(seed) + ") RETURN nbr.id"),
            Rows{"6"}) << seed;
    }
}

TEST_F(TemporalE2ECallTest, SamplingPolicies) {
    loadGraph(ref::fixtureG0());
    project();
    for (auto policy : {"LAST", "FIRST", "UNIFORM", "UNIFORM_NR", "EXP"}) {
        auto r = rows(std::string("CALL T_SAMPLE_RECENT('TG', seeds := [{v: 3, t0: 9}, {v: 2, t0: 4}], fanouts := [2], "
                                  "policy := '") + policy + "', rng_seed := 7, lambda := 0.5) "
                                  "WHERE t >= tau RETURN count(*)");
        EXPECT_EQ(r, Rows{"0"}) << policy;
        auto n = rows(std::string("CALL T_SAMPLE_RECENT('TG', seeds := [{v: 3, t0: 9}], fanouts := [2], policy := '") +
                      policy + "', rng_seed := 7, lambda := 0.5) RETURN count(*)");
        EXPECT_EQ(n, Rows{"2"}) << policy;
    }
    // Review M8: a negative rate is refused.
    EXPECT_NE(error("CALL T_SAMPLE_RECENT('TG', seeds := [{v: 3, t0: 9}], fanouts := [2], policy := 'EXP', "
                    "rng_seed := 7, lambda := -1) RETURN count(*)").find("lambda"), std::string::npos);
    // Uniform without replacement of 2 of the 2 candidates of v3 at 9: both, once each.
    EXPECT_EQ(rows("CALL T_SAMPLE_RECENT('TG', seeds := [{v: 3, t0: 9}], fanouts := [2], policy := 'UNIFORM_NR', "
                   "rng_seed := 1) RETURN nbr.id AS u ORDER BY u"),
        (Rows{"1", "2"}));
}

// ARCH-R4: T_* seed functions (and PAGE_RANK, a graph function) in executeBatch. Each set's rows equal its own
// run, in order; the batch binds and plans once (no set-by-set rerun). The seed lists of the sets go into one
// call (SEEDS functions) or each set runs inside the one operator (EACH functions).
namespace {

Value seedList(const std::vector<std::array<int64_t, 2>>& seeds, const std::string& extra = "",
    const std::vector<int64_t>& extraValues = {}) {
    std::vector<StructField> fields{{"v", LogicalType(TypeID::INT64)}, {"t0", LogicalType(TypeID::INT64)}};
    if (!extra.empty()) {
        fields.emplace_back(extra, LogicalType(TypeID::INT64));
    }
    const auto type = LogicalType::structOf(fields);
    std::vector<Value> items;
    for (size_t i = 0; i < seeds.size(); i++) {
        std::vector<Value> f{Value(seeds[i][0]), Value(seeds[i][1])};
        if (!extra.empty()) {
            f.push_back(extraValues.at(i) < 0 ? Value::null(LogicalType(TypeID::INT64)) : Value(extraValues[i]));
        }
        items.push_back(Value::nested(type, std::move(f)));
    }
    return Value::nested(LogicalType::list(type), std::move(items));
}

struct BatchOutcome {
    size_t rerun = 0;
    std::map<int64_t, std::string> errors;
};

// Solo runs, then one batch; each set's rows (in order) must equal its solo rows; a set whose solo run fails
// must be a batch error.
BatchOutcome checkBatchEqualsSolo(Connection& conn, const std::string& query, const std::vector<Parameters>& sets) {
    BatchOutcome out;
    auto stmt = conn.prepare(query);
    EXPECT_TRUE(stmt->isSuccess()) << query << "\n" << stmt->getErrorMessage();
    if (!stmt->isSuccess()) {
        return out;
    }
    auto rowsOf = [](QueryResult& r, uint64_t from) {
        std::map<int64_t, std::vector<std::string>> m;
        for (uint64_t i = 0; i < r.getNumRows(); i++) {
            std::string s;
            for (uint64_t c = from; c < r.getNumColumns(); c++) {
                s += (c > from ? "|" : "") + r.getValue(i, c).toString();
            }
            m[from ? r.getValue(i, 0).get<int64_t>() : 0].push_back(s);
        }
        return m;
    };
    std::map<int64_t, std::vector<std::string>> expected;
    std::set<int64_t> failing;
    for (size_t i = 0; i < sets.size(); i++) {
        auto r = conn.execute(stmt.get(), sets[i]);
        if (!r->isSuccess()) {
            failing.insert(static_cast<int64_t>(i));
            std::printf("  solo set %zu fails: %s\n", i, r->getErrorMessage().c_str());
            continue;
        }
        expected[static_cast<int64_t>(i)] = rowsOf(*r, 0)[0];
    }
    auto batch = conn.executeBatch(stmt.get(), sets);
    EXPECT_TRUE(batch->isSuccess()) << query << "\n" << batch->getErrorMessage();
    if (!batch->isSuccess()) {
        return out;
    }
    out.rerun = batch->impl().batchSetsRerun;
    out.errors = batch->impl().batchErrors;
    auto actual = rowsOf(*batch, 1);
    for (size_t i = 0; i < sets.size(); i++) {
        const auto q = static_cast<int64_t>(i);
        EXPECT_EQ(actual[q], expected[q]) << query << "\nparameter set " << i;
        EXPECT_EQ(out.errors.count(q), failing.count(q)) << query << "\nparameter set " << i;
    }
    return out;
}

} // namespace

TEST_F(TemporalE2ECallTest, BatchedSeedFunctionsEqualSoloRuns) {
    loadGraph(ref::fixtureG0());
    project();
    // Several seeds, none, the same list again, a vertex twice, a later start.
    const std::vector<Value> lists{seedList({{0, 0}, {1, 0}}), seedList({}), seedList({{2, 1}}),
        seedList({{0, 0}, {1, 0}}), seedList({{0, 0}, {0, 0}, {3, 2}})};
    std::vector<Parameters> sets;
    for (const auto& l : lists) {
        sets.push_back({{"s", l}});
    }
    for (const std::string call : {
             "T_KHOP('TG', seeds := $s, k := 2) RETURN q, node.id, arrival, hops",
             "T_REACH('TG', seeds := $s) RETURN q, node.id, arrival, hops",
             "T_REACH_WAIT('TG', seeds := $s, delta := 3) RETURN q, node.id, arrival, hops",
             "T_SHORTEST('TG', seeds := $s) RETURN q, node.id, hops, arrival",
             "T_FASTEST('TG', seeds := $s) RETURN q, node.id, duration, departure, arrival",
             "T_WSHORTEST('TG', seeds := $s) RETURN q, node.id, cost, hops",
             "T_PATHS('TG', $s, max_hops := 3) RETURN q, node.id, arrival, hops",
             "T_COUNT_PATHS('TG', seeds := $s, k := 3) RETURN q, node.id, count",
             "T_TRIANGLES('TG', seeds := $s, delta := 10) RETURN q, b.id, c.id, t1, t2, t3",
             "T_ASOF('TG', seeds := $s, window := 5, dir := 'IN') RETURN q, nbr.id, t",
             "T_CYCLE('TG', seeds := $s, k := 4) RETURN q, return_time, hops",
             "T_DEGREE('TG', seeds := $s) RETURN q, degree, decayed, last",
             // EACH: per-position random draws, per-call counters.
             "T_WALK('TG', seeds := $s, length := 3, rng_seed := 42) RETURN q, step, node.id, t",
             "T_SAMPLE_RECENT('TG', seeds := $s, fanouts := [2, 2], dir := 'IN') RETURN q, layer, node.id, nbr.id, t",
             "T_EARLIEST('TG', seeds := $s) RETURN q, node.id, arrival, rounds, relaxations",
             // Further clauses after the call.
             "T_REACH('TG', seeds := $s) WHERE node.id <> 4 RETURN q, node.id, arrival ORDER BY node.id DESC",
         }) {
        const auto o = checkBatchEqualsSolo(*conn, "CALL " + call, sets);
        EXPECT_EQ(o.rerun, 0u) << call << ": the batch ran set by set";
        EXPECT_TRUE(o.errors.empty()) << call;
    }
    // Per-seed fields, a NULL one taking the default (T_DEGREE window, T_COMMON_NEIGHBORS other).
    std::vector<Parameters> withWindow{{{"s", seedList({{0, 9}, {3, 9}}, "window", {5, -1})}},
        {{"s", seedList({{1, 9}}, "window", {3})}}, {{"s", seedList({}, "window", {})}}};
    auto o = checkBatchEqualsSolo(*conn, "CALL T_DEGREE('TG', seeds := $s) RETURN q, degree, last", withWindow);
    EXPECT_EQ(o.rerun, 0u);
    std::vector<Parameters> others{{{"s", seedList({{0, 9}, {1, 9}}, "other", {2, 3})}},
        {{"s", seedList({{3, 9}}, "other", {4})}}};
    others.push_back({{"s", seedList({}, "other", {})}}); // no seeds: no rows alone and in the batch
    o = checkBatchEqualsSolo(*conn, "CALL T_COMMON_NEIGHBORS('TG', seeds := $s) RETURN q, count", others);
    EXPECT_EQ(o.rerun, 0u);
    // T_REACH_SERIES: a parameter other than seeds, including NULL... and a repeated value.
    std::vector<Parameters> vs{{{"v", Value(int64_t{0})}}, {{"v", Value(int64_t{2})}}, {{"v", Value(int64_t{0})}}};
    o = checkBatchEqualsSolo(*conn, "CALL T_REACH_SERIES('TG', v := $v, times := [0, 3], window := 5) RETURN q, count", vs);
    EXPECT_EQ(o.rerun, 0u);

    // Sets the batch form cannot take: NULL seeds, a set without the parameter, a key that is not in the
    // graph, different k per set. The batch then runs set by set: same rows, each failing set its own error.
    std::vector<Parameters> bad{{{"s", lists[0]}}, {{"s", Value::null(LogicalType::list(lists[0].type().childType()))}},
        {{"s", seedList({{99, 0}})}}, {{"s", lists[2]}}};
    o = checkBatchEqualsSolo(*conn, "CALL T_KHOP('TG', seeds := $s, k := 2) RETURN q, node.id, arrival, hops", bad);
    EXPECT_EQ(o.errors.size(), 2u);
    EXPECT_EQ(o.rerun, bad.size());
    std::vector<Parameters> missing{{{"s", lists[0]}}, {}};
    o = checkBatchEqualsSolo(*conn, "CALL T_KHOP('TG', seeds := $s, k := 2) RETURN q, node.id", missing);
    EXPECT_EQ(o.errors.size(), 1u);
    std::vector<Parameters> ks{{{"s", lists[0]}, {"k", Value(int64_t{1})}}, {{"s", lists[0]}, {"k", Value(int64_t{2})}}};
    o = checkBatchEqualsSolo(*conn, "CALL T_KHOP('TG', seeds := $s, k := $k) RETURN q, node.id, hops", ks);
    EXPECT_EQ(o.rerun, ks.size());

    // A graph function: PAGE_RANK with its options from parameters (NULL: the default; repeated values).
    run("CALL PROJECT_GRAPH('PG', ['Account'], ['Transfer'])");
    std::vector<Parameters> damping{{{"d", Value(0.85)}}, {{"d", Value(0.5)}}, {{"d", Value::null(LogicalType(TypeID::DOUBLE))}},
        {{"d", Value(0.85)}}};
    o = checkBatchEqualsSolo(*conn, "CALL PAGE_RANK('PG', dampingFactor := $d) RETURN node.id, rank ORDER BY node.id",
        damping);
    EXPECT_EQ(o.rerun, 0u);
    EXPECT_TRUE(o.errors.empty());

    // A function without a batch form fails the batch before planning: remembered, so the second batch of the
    // statement does not try again (one batch attempt in the query history).
    const std::string noForm = "CALL T_EVOLUTION('TG', times := $t, window := 5) RETURN *";
    std::vector<Parameters> times{{{"t", Value::nested(LogicalType::list(LogicalType(TypeID::INT64)), {Value(int64_t{3})})}},
        {{"t", Value::nested(LogicalType::list(LogicalType(TypeID::INT64)), {Value(int64_t{6})})}}};
    ASSERT_TRUE(conn->query("CALL CLEAR_QUERY_HISTORY()")->isSuccess());
    for (int round = 0; round < 2; round++) {
        o = checkBatchEqualsSolo(*conn, noForm, times);
        EXPECT_EQ(o.rerun, times.size());
    }
    auto h = conn->query("CALL QUERY_HISTORY() RETURN query, parameters");
    ASSERT_TRUE(h->isSuccess()) << h->getErrorMessage();
    int64_t attempts = 0;
    for (uint64_t i = 0; i < h->getNumRows(); i++) {
        attempts += h->getValue(i, 0).toString() == noForm && h->getValue(i, 1).toString() == "2 parameter sets";
    }
    EXPECT_EQ(attempts, 1) << "the second batch tried to bind as a batch again";
}
