// Valid-time queries end to end through creekdb::Connection (guide/10 TQ-01, TQ-04, TQ-06, TQ-09,
// TQ-10, TT-07) on the social graph of guide/10 §3, checked against the valid-time reference model.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <set>

#include "e2e_util.h"
#include "processor/storage_reader.h"
#include "reference/valid_time_model.h"
#include "storage/storage_manager.h"
#include "temporal/snapshots.h"

using namespace creekdb;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalE2EValidTimeTest : public TemporalE2E {
protected:
    // Person(name, vf, vt) and Knows(vf, vt) with VALID TIME; NULL vt = +infinity.
    void loadValidTimeGraph(const ref::ValidTimeGraph& g) {
        run("CREATE NODE TABLE Person(name STRING, vf INT64, vt INT64, PRIMARY KEY(name), VALID TIME (vf, vt))");
        run("CREATE REL TABLE Knows(FROM Person TO Person, vf INT64, vt INT64, VALID TIME (vf, vt))");
        const LogicalType s(TypeID::STRING), i(TypeID::INT64);
        auto end = [](int64_t e) { return e == INT64_MAX ? Value::null(TypeID::INT64) : Value(e); };
        std::vector<std::vector<Value>> nodes, rels;
        for (const auto& n : g.nodes) {
            nodes.push_back({Value(n.name), Value(n.valid.start), end(n.valid.end)});
        }
        for (const auto& r : g.rels) {
            rels.push_back({Value(g.nodes[r.src].name), Value(g.nodes[r.dst].name), Value(r.valid.start),
                end(r.valid.end)});
        }
        loadRows(*db, "Person", {s, i, i}, nodes);
        if (!rels.empty()) {
            loadRows(*db, "Knows", {s, s, i, i}, rels);
        }
    }
};

ref::ValidTimeGraph socialGraph() {
    constexpr int64_t INF = INT64_MAX;
    ref::ValidTimeGraph g;
    g.nodes = {{"Alice", {0, INF}}, {"Bob", {0, 8}}, {"Carol", {3, INF}}, {"Dan", {5, INF}}};
    g.rels = {{0, 1, {1, 6}}, {0, 2, {4, INF}}, {0, 3, {5, 9}}, {1, 2, {3, 8}}};
    return g;
}

using Rows = std::vector<std::string>;

} // namespace

// TQ-01: the snapshot table of guide/10 §3, MATCH-level and query-level.
TEST_F(TemporalE2EValidTimeTest, SnapshotExample) {
    loadValidTimeGraph(socialGraph());
    const std::map<int64_t, Rows> expected{{2, {"Bob"}}, {5, {"Bob", "Carol", "Dan"}}, {7, {"Carol", "Dan"}},
        {10, {"Carol"}}};
    for (const auto& [t, names] : expected) {
        EXPECT_EQ(rows("MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) AT VALID TIME " + std::to_string(t) +
                       " RETURN b.name ORDER BY b.name"),
            names) << "t=" << t;
        EXPECT_EQ(rows("AT VALID TIME " + std::to_string(t) +
                       " MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN b.name ORDER BY b.name"),
            names) << "t=" << t;
    }
    // The step function of guide/10 §3 at its points: rels visible at t (with both ends).
    const std::map<int64_t, int64_t> counts{{0, 0}, {1, 1}, {3, 2}, {4, 3}, {5, 4}, {6, 3}, {8, 2}, {9, 1}, {11, 1}};
    for (const auto& [t, c] : counts) {
        EXPECT_EQ(rows("MATCH ()-[k:Knows]->() AT VALID TIME " + std::to_string(t) + " RETURN count(*)"),
            Rows{std::to_string(c)}) << "t=" << t;
    }
    // FOR ALL VERSIONS: no filter.
    EXPECT_EQ(rows("MATCH ()-[k:Knows]->() FOR ALL VERSIONS RETURN count(*)"), Rows{"4"});
}

// TQ-10: a snapshot sequence in one query (each row its own time).
TEST_F(TemporalE2EValidTimeTest, SnapshotSequence) {
    loadValidTimeGraph(socialGraph());
    EXPECT_EQ(rows("UNWIND [2, 5, 7, 10] AS t MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) AT VALID TIME t "
                   "RETURN t, b.name ORDER BY t, b.name"),
        (Rows{"2|Bob", "5|Bob", "5|Carol", "5|Dan", "7|Carol", "7|Dan", "10|Carol"}));
    EXPECT_EQ(rows("UNWIND range(0, 11) AS t MATCH ()-[k:Knows]->() AT VALID TIME t RETURN t, count(*) ORDER BY t"),
        (Rows{"1|1", "2|1", "3|2", "4|3", "5|4", "6|3", "7|3", "8|2", "9|1", "10|1", "11|1"}));
}

// TQ-10 / TO-03 / TE-05: the sequence plans as one range join on the time column, and the batch
// gives what each time gives alone (batch invariance, TS-V07).
TEST_F(TemporalE2EValidTimeTest, SnapshotSequenceIsOneRangeJoin) {
    loadValidTimeGraph(socialGraph());
    auto plan = conn->query("EXPLAIN UNWIND range(0, 11) AS t MATCH (a:Person)-[k:Knows]->(b) AT VALID TIME t "
                            "RETURN t, a.name, b.name");
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    const auto text = plan->toString();
    EXPECT_NE(text.find("RangeJoin"), std::string::npos) << text;
    EXPECT_EQ(text.find("CrossProduct"), std::string::npos) << text;
    Rows batch = rows("UNWIND range(-1, 11) AS t MATCH (a:Person)-[k:Knows]->(b) AT VALID TIME t "
                      "RETURN t, a.name, b.name ORDER BY t, a.name, b.name");
    Rows one;
    for (int t = -1; t <= 11; ++t) {
        for (auto& r : rows("MATCH (a:Person)-[k:Knows]->(b) AT VALID TIME " + std::to_string(t) +
                            " RETURN a.name, b.name ORDER BY a.name, b.name")) {
            one.push_back(std::to_string(t) + "|" + r);
        }
    }
    EXPECT_EQ(batch, one);
    // Nodes alone, a parameter list and a duplicate time.
    auto prepared = conn->prepare("UNWIND $ts AS t MATCH (p:Person) AT VALID TIME t RETURN t, count(*) ORDER BY t");
    ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
    std::vector<Value> ts{Value(int64_t{2}), Value(int64_t{2}), Value(int64_t{9})};
    Parameters params{{"ts", Value::nested(LogicalType::list(LogicalType(TypeID::INT64)), ts)}};
    auto r = conn->execute(prepared.get(), params);
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    ASSERT_EQ(r->getNumRows(), 2u);
    EXPECT_EQ(r->getValue(0, 1).toString(), "4"); // Alice, Bob at 2, once per copy of t
    EXPECT_EQ(r->getValue(1, 1).toString(), "3"); // Alice, Carol, Dan at 9
}

// BM-T08: a long sequence pairs far more rows than one chunk holds (33M here): the range join emits
// them in pieces and the aggregate on top still sees them all. It used to expand in one go and run
// out of device memory.
TEST_F(TemporalE2EValidTimeTest, SnapshotSequenceLargerThanAChunk) {
    run("CREATE NODE TABLE V(id INT64 PRIMARY KEY)");
    run("CREATE REL TABLE K(FROM V TO V, vf INT64, vt INT64, VALID TIME (vf, vt))");
    const LogicalType i(TypeID::INT64);
    std::vector<std::vector<Value>> nodes, rels;
    for (int64_t v = 0; v < 16; ++v) {
        nodes.push_back({Value(v)});
    }
    for (int64_t e = 0; e < 4096; ++e) {
        // Half open from 0; half valid on [100, 200), one less each at the ends of the sequence.
        rels.push_back({Value(e % 16), Value((e + 1) % 16), Value(e % 2 == 0 ? int64_t{0} : int64_t{100}),
            e % 2 == 0 ? Value::null(TypeID::INT64) : Value(int64_t{200})});
    }
    loadRows(*db, "V", {i}, nodes);
    loadRows(*db, "K", {i, i, i, i}, rels);
    const Rows batch = rows("UNWIND range(0, 16383) AS t MATCH (a:V)-[k:K]->(b:V) AT VALID TIME t RETURN t, count(*) ORDER BY t");
    ASSERT_EQ(batch.size(), 16384u);
    for (int64_t t = 0; t < 16384; ++t) {
        const int64_t want = 2048 + (t >= 100 && t < 200 ? 2048 : 0);
        ASSERT_EQ(batch[static_cast<size_t>(t)], std::to_string(t) + "|" + std::to_string(want));
    }
}

// TQ-04: DURING (overlap) and THROUGHOUT (contained).
TEST_F(TemporalE2EValidTimeTest, DuringThroughout) {
    loadValidTimeGraph(socialGraph());
    EXPECT_EQ(rows("MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) DURING VALID TIME PERIOD(6, 9) "
                   "RETURN b.name ORDER BY b.name"),
        (Rows{"Carol", "Dan"}));
    EXPECT_EQ(rows("MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) THROUGHOUT VALID TIME PERIOD(5, 8) "
                   "RETURN b.name ORDER BY b.name"),
        (Rows{"Carol", "Dan"}));
    EXPECT_EQ(rows("MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) THROUGHOUT VALID TIME PERIOD(1, 3) "
                   "RETURN b.name ORDER BY b.name"),
        Rows{"Bob"}); // Alice -> Bob [1, 6) and Bob [0, 8) contain [1, 3)
    EXPECT_EQ(rows("MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) THROUGHOUT VALID TIME PERIOD(1, 7) "
                   "RETURN b.name ORDER BY b.name"),
        Rows{});
    // TS-V07: AT t equals DURING [t, t + 1) on integer times.
    for (int64_t t = 0; t < 12; ++t) {
        EXPECT_EQ(rows("MATCH (a)-[k:Knows]->(b) AT VALID TIME " + std::to_string(t) + " RETURN a.name, b.name ORDER BY a.name, b.name"),
            rows("MATCH (a)-[k:Knows]->(b) DURING VALID TIME PERIOD(" + std::to_string(t) + ", " + std::to_string(t + 1) +
                 ") RETURN a.name, b.name ORDER BY a.name, b.name")) << t;
    }
}

// TT-07 / TQ-06: time pseudo-properties in RETURN and WHERE.
TEST_F(TemporalE2EValidTimeTest, PseudoPropertiesAndPredicates) {
    loadValidTimeGraph(socialGraph());
    EXPECT_EQ(rows("MATCH (a)-[k:Knows]->(b) RETURN a.name, b.name, VALID_FROM(k), VALID_TO(k) ORDER BY a.name, b.name"),
        (Rows{"Alice|Bob|1|6", "Alice|Carol|4|", "Alice|Dan|5|9", "Bob|Carol|3|8"}));
    EXPECT_EQ(rows("MATCH (a)-[k1:Knows]->(), ()-[k2:Knows]->() "
                   "WHERE ALLEN(VALID_PERIOD(k1), VALID_PERIOD(k2)) = 'OVERLAPS' RETURN count(*)"),
        Rows{"5"});
    EXPECT_EQ(rows("MATCH (p:Person) WHERE VALID_PERIOD(p) CONTAINS 6 RETURN p.name ORDER BY p.name"),
        (Rows{"Alice", "Bob", "Carol", "Dan"}));
    EXPECT_NE(error("MATCH (p:Person) RETURN EVENT_TIME(p)").find("EVENT TIME"), std::string::npos);
}

// Random valid-time graphs: counts and neighbour sets at every time equal the reference model.
TEST_F(TemporalE2EValidTimeTest, RandomGraphsVsModel) {
    std::mt19937_64 rng(13);
    for (int iter = 0; iter < 6; ++iter) {
        SetUp();
        constexpr int64_t INF = INT64_MAX;
        auto randomPeriod = [&]() {
            const int64_t a = static_cast<int64_t>(rng() % 12);
            return temporal::period_t{a, rng() % 4 == 0 ? INF : a + 1 + static_cast<int64_t>(rng() % 8)};
        };
        ref::ValidTimeGraph g;
        const int n = 2 + static_cast<int>(rng() % 5);
        for (int i = 0; i < n; ++i) {
            g.nodes.push_back({"n" + std::to_string(i), randomPeriod()});
        }
        for (int i = 0; i < 10; ++i) {
            g.rels.push_back({static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n), randomPeriod()});
        }
        loadValidTimeGraph(g);
        for (int64_t t = -1; t < 22; ++t) {
            int64_t c = 0;
            for (int32_t r = 0; r < static_cast<int32_t>(g.rels.size()); ++r) {
                c += g.relVisibleAt(r, t);
            }
            ASSERT_EQ(rows("MATCH ()-[k:Knows]->() AT VALID TIME " + std::to_string(t) + " RETURN count(*)"),
                Rows{std::to_string(c)}) << "graph " << iter << " t=" << t;
            auto names = g.neighborsAt(0, t);
            Rows got = rows("MATCH (a:Person {name: 'n0'})-[:Knows]->(b) AT VALID TIME " + std::to_string(t) +
                            " RETURN b.name ORDER BY b.name");
            ASSERT_EQ(got, names) << "graph " << iter << " t=" << t;
        }
    }
}

// TD-04: a WITHOUT OVERLAPS key has one row per valid-time version, so an equality on the key must
// not plan as a primary-key index lookup (which returns one row per key).
TEST_F(TemporalE2EValidTimeTest, KeyedVersionsNotCollapsedByIndexLookup) {
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
        "VALID TIME (vf, vt))");
    const LogicalType i(TypeID::INT64);
    loadRows(*db, "Account", {i, i, i, i},
        {{Value(int64_t{1}), Value(int64_t{100}), Value(int64_t{0}), Value(int64_t{10})},
            {Value(int64_t{1}), Value(int64_t{50}), Value(int64_t{10}), Value(int64_t{20})},
            {Value(int64_t{1}), Value(int64_t{70}), Value(int64_t{20}), Value::null(TypeID::INT64)},
            {Value(int64_t{2}), Value(int64_t{9}), Value(int64_t{0}), Value::null(TypeID::INT64)}});
    EXPECT_EQ(rows("MATCH (a:Account) FOR ALL VERSIONS WHERE a.id = 1 RETURN a.balance ORDER BY a.vf"),
        (Rows{"100", "50", "70"}));
    EXPECT_EQ(rows("MATCH (a:Account) AT VALID TIME 12 WHERE a.id = 1 RETURN a.balance"), Rows{"50"});
    EXPECT_EQ(rows("MATCH (a:Account) AT VALID TIME 3 WHERE a.id = 1 RETURN a.balance"), Rows{"100"});
}

namespace {
constexpr int64_t INF = INT64_MAX;
// TQ-09 / TA-07: an entity's versions: HISTORY, VALUE_AT, PROPERTY_HISTORY, PROPERTY_SERIES.
TEST_F(TemporalE2EValidTimeTest, EntityHistory) {
    run("CREATE NODE TABLE Account(id INT64, bal INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    run("CREATE (:Account {id: 1, bal: 100, vf: 0, vt: 10})");
    run("CREATE (:Account {id: 1, bal: 50, vf: 10, vt: 20})");
    run("CREATE (:Account {id: 1, bal: 70, vf: 25, vt: NULL})");
    run("CREATE (:Account {id: 2, bal: 9, vf: 5, vt: 6})");
    // One current row per id (AT VALID TIME), the rest found through the key.
    EXPECT_EQ(rows("MATCH (n:Account) AT VALID TIME 12 RETURN n.id, VALUE_AT(n.bal, 3), VALUE_AT(n.bal, 10), VALUE_AT(n.bal, 22), "
                   "VALUE_AT(n.bal, 100)"),
        Rows{"1|100|50||70"});
    EXPECT_EQ(rows("MATCH (n:Account) AT VALID TIME 12 RETURN size(HISTORY(n)), [v IN HISTORY(n) | v.bal], PROPERTY_HISTORY(n.bal)"),
        Rows{"3|[100, 50, 70]|[{valid: [0, 10), value: 100}, {valid: [10, 20), value: 50}, {valid: [25, inf), value: 70}]"});
    // Every version row sees the same history; a time per row.
    EXPECT_EQ(rows("MATCH (n:Account) FOR ALL VERSIONS RETURN n.id, n.vf, size(HISTORY(n)), VALUE_AT(n.bal, n.vf + 1) ORDER BY n.id, n.vf"),
        (Rows{"1|0|3|100", "1|10|3|50", "1|25|3|70", "2|5|1|"})); // 6 is past the only version of 2
    // TA-07: sampled at fixed steps, gaps NULL.
    EXPECT_EQ(rows("MATCH (n:Account) AT VALID TIME 5 WHERE n.id = 1 RETURN PROPERTY_SERIES(n.bal, 5, 30, 10)"),
        Rows{"[{t: 5, value: 100}, {t: 15, value: 50}, {t: 25, value: 70}]"});
    EXPECT_EQ(rows("MATCH (n:Account) AT VALID TIME 5 WHERE n.id = 1 RETURN [x IN PROPERTY_SERIES(n.bal, 18, 27, 4) | x.value]"),
        Rows{"[50, , 70]"});
    EXPECT_NE(error("MATCH (n:Account) RETURN VALUE_AT(1, 2)").find("first argument"), std::string::npos);
    // Review M9: a step in months has no fixed length; days do.
    run("CREATE NODE TABLE T(id INT64, v INT64, vf TIMESTAMP, vt TIMESTAMP, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    run("CREATE (:T {id: 1, v: 1, vf: timestamp('2024-01-01'), vt: NULL})");
    EXPECT_NE(error("MATCH (t:T) FOR ALL VERSIONS RETURN PROPERTY_SERIES(t.v, timestamp('2024-01-01'), timestamp('2024-06-01'), INTERVAL('1 month'))")
                  .find("months"),
        std::string::npos);
    EXPECT_EQ(rows("MATCH (t:T) FOR ALL VERSIONS RETURN size(PROPERTY_SERIES(t.v, timestamp('2024-01-01'), timestamp('2024-06-01'), INTERVAL('30 days')))"),
        Rows{"6"});
    // Rel versions of the same (src, dst) pair.
    loadValidTimeGraph(socialGraph());
    run("MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'}) CREATE (a)-[:Knows {vf: 7, vt: 8}]->(b)");
    EXPECT_EQ(rows("MATCH (a:Person {name: 'Alice'})-[k:Knows]->(b:Person {name: 'Bob'}) AT VALID TIME 7 RETURN PROPERTY_HISTORY(k.vf)"),
        Rows{"[{valid: [1, 6), value: 1}, {valid: [7, 8), value: 7}]"});
}

// TQ-13 / TE-06: event correlation by |t1 - t2| <= d plans as a band join and equals the pair-by-pair
// answer (the cross product with the same filter), for integers and timestamps.
TEST_F(TemporalE2EValidTimeTest, BandJoin) {
    run("CREATE NODE TABLE E(id INT64, ts INT64, at TIMESTAMP, PRIMARY KEY(id))");
    std::mt19937_64 rng(5);
    std::vector<std::pair<int64_t, int64_t>> events;
    for (int i = 0; i < 60; ++i) {
        const auto t = static_cast<int64_t>(rng() % 500);
        events.emplace_back(i, t);
        run("CREATE (:E {id: " + std::to_string(i) + ", ts: " + std::to_string(t) +
            ", at: timestamp('2024-01-01') + INTERVAL('" + std::to_string(t) + " seconds')})");
    }
    run("CREATE (:E {id: 100})"); // NULL times never match
    auto plan = conn->query("EXPLAIN MATCH (a:E), (b:E) WHERE abs(a.ts - b.ts) <= 3 RETURN a.id, b.id");
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    EXPECT_NE(plan->toString().find("RangeJoin"), std::string::npos) << plan->toString();
    EXPECT_EQ(plan->toString().find("CrossProduct"), std::string::npos) << plan->toString();
    Rows expected;
    for (const auto& [i, s] : events) {
        for (const auto& [j, t] : events) {
            if (std::abs(s - t) <= 3) {
                expected.push_back(std::to_string(i) + "|" + std::to_string(j));
            }
        }
    }
    std::sort(expected.begin(), expected.end());
    auto sorted = [](Rows r) {
        std::sort(r.begin(), r.end());
        return r;
    };
    EXPECT_EQ(sorted(rows("MATCH (a:E), (b:E) WHERE abs(a.ts - b.ts) <= 3 RETURN a.id, b.id")), expected);
    auto stamped = conn->query("EXPLAIN MATCH (a:E), (b:E) WHERE abs(a.at - b.at) <= INTERVAL('3 seconds') RETURN a.id");
    ASSERT_TRUE(stamped->isSuccess()) << stamped->getErrorMessage();
    EXPECT_NE(stamped->toString().find("RangeJoin"), std::string::npos) << stamped->toString();
    EXPECT_EQ(sorted(rows("MATCH (a:E), (b:E) WHERE abs(a.at - b.at) <= INTERVAL('3 seconds') RETURN a.id, b.id")), expected);
}

// TL-04: features of a batch of (entity, time) rows, each on its own snapshot, in one join.
TEST_F(TemporalE2EValidTimeTest, PointInTimeRows) {
    loadValidTimeGraph(socialGraph());
    EXPECT_EQ(rows("UNWIND [{n: 'Alice', t: 2}, {n: 'Alice', t: 5}, {n: 'Bob', t: 4}, {n: 'Bob', t: 9}] AS x "
                   "WITH x.n AS name, x.t AS t MATCH (a:Person {name: name})-[:Knows]->(b) AT VALID TIME t "
                   "RETURN name, t, count(*), collect(b.name) ORDER BY name, t"),
        (Rows{"Alice|2|1|[Bob]", "Alice|5|3|[Bob, Carol, Dan]", "Bob|4|1|[Carol]"}));
}

// TA-06: evolution metrics of a snapshot sequence, against the social graph by hand.
TEST_F(TemporalE2EValidTimeTest, EvolutionMetrics) {
    loadValidTimeGraph(socialGraph());
    // t = 5: Alice, Bob, Carol, Dan; A->B, A->C, A->D, B->C: 4 nodes, 4 edges, one component, max degree 3.
    // t = 2: Alice, Bob; A->B. t = 10: Alice, Carol, Dan; A->C only.
    EXPECT_EQ(rows("CALL T_EVOLUTION('Knows', times := [2, 5, 10]) RETURN t, nodes, edges, density, avg_degree, max_degree, components ORDER BY t"),
        (Rows{"2|2|1|0.5|0.5|1|1", "5|4|4|0.3333333333333333|1.0|3|1", "10|3|1|0.16666666666666666|0.3333333333333333|1|2"}));
    // The counts agree with the plain snapshot sequence.
    for (const auto& r : rows("CALL T_EVOLUTION('Knows', times := range(0, 12)) RETURN t, edges ORDER BY t")) {
        const auto bar = r.find('|');
        const auto t = r.substr(0, bar);
        auto plain = rows("MATCH ()-[k:Knows]->() AT VALID TIME " + t + " RETURN count(*)");
        EXPECT_EQ(r.substr(bar + 1), plain[0]) << t;
    }
}

// TN-01: each time's answer equals the algorithm on that snapshot, materialised as plain tables.
TEST_F(TemporalE2EValidTimeTest, SnapshotAlgorithmsEqualPlainRuns) {
    std::mt19937_64 rng(3);
    constexpr int64_t INF = INT64_MAX;
    ref::ValidTimeGraph g;
    const int n = 12;
    for (int i = 0; i < n; ++i) {
        g.nodes.push_back({"n" + std::to_string(i), temporal::period_t{0, INF}});
    }
    for (int i = 0; i < 30; ++i) {
        const int64_t a = static_cast<int64_t>(rng() % 10);
        g.rels.push_back({static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n), temporal::period_t{a, a + 1 + static_cast<int64_t>(rng() % 6)}});
    }
    loadValidTimeGraph(g);
    const std::vector<int64_t> times{3, 4, 7};
    run("CREATE NODE TABLE N(name STRING, PRIMARY KEY(name))");
    for (int i = 0; i < n; ++i) {
        run("CREATE (:N {name: 'n" + std::to_string(i) + "'})");
    }
    for (auto t : times) {
        const std::string ts = std::to_string(t);
        run("CREATE REL TABLE E" + ts + "(FROM N TO N)");
        for (const auto& r : rows("MATCH (a:Person)-[k:Knows]->(b:Person) AT VALID TIME " + ts + " RETURN a.name, b.name")) {
            const auto bar = r.find('|');
            run("MATCH (a:N {name: '" + r.substr(0, bar) + "'}), (b:N {name: '" + r.substr(bar + 1) + "'}) CREATE (a)-[:E" + ts + "]->(b)");
        }
        run("CALL PROJECT_GRAPH('G" + ts + "', ['N'], ['E" + ts + "'])");
        auto byName = [&](const std::string& q) {
            auto out = rows(q);
            std::sort(out.begin(), out.end());
            return out;
        };
        EXPECT_EQ(byName("CALL T_SNAPSHOT_PAGERANK('Knows', times := [" + ts + "]) RETURN node.name, rank"),
            byName("CALL page_rank('G" + ts + "') RETURN node.name, rank")) << ts;
        EXPECT_EQ(byName("CALL T_SNAPSHOT_KCORE('Knows', times := [" + ts + "]) RETURN node.name, k_degree"),
            byName("CALL k_core_decomposition('G" + ts + "') RETURN node.name, k_degree")) << ts;
        // Partitions: the groups as sets of names.
        auto partition = [&](const std::string& q) {
            std::map<std::string, std::set<std::string>> groups;
            for (const auto& r : rows(q)) {
                const auto bar = r.find('|');
                groups[r.substr(bar + 1)].insert(r.substr(0, bar));
            }
            std::set<std::set<std::string>> out;
            for (auto& [k, v] : groups) {
                out.insert(v);
            }
            return out;
        };
        EXPECT_EQ(partition("CALL T_SNAPSHOT_WCC('Knows', times := [" + ts + "]) RETURN node.name, group_id"),
            partition("CALL weakly_connected_components('G" + ts + "') RETURN node.name, group_id")) << ts;
        EXPECT_EQ(partition("CALL T_SNAPSHOT_SCC('Knows', times := [" + ts + "]) RETURN node.name, group_id"),
            partition("CALL strongly_connected_components('G" + ts + "') RETURN node.name, group_id")) << ts;
        EXPECT_EQ(partition("CALL T_SNAPSHOT_LOUVAIN('Knows', times := [" + ts + "]) RETURN node.name, louvain_id"),
            partition("CALL louvain('G" + ts + "') RETURN node.name, louvain_id")) << ts;
    }
    // All times in one call: the same as one by one; a repeated time reuses its snapshot.
    auto sorted = [](Rows r) {
        std::sort(r.begin(), r.end());
        return r;
    };
    auto together = sorted(rows("CALL T_SNAPSHOT_KCORE('Knows', times := [3, 4, 7]) RETURN t, node.name, k_degree"));
    Rows apart;
    for (auto t : times) {
        for (auto& r : rows("CALL T_SNAPSHOT_KCORE('Knows', times := [" + std::to_string(t) + "]) RETURN t, node.name, k_degree")) {
            apart.push_back(r);
        }
    }
    EXPECT_EQ(together, sorted(apart));
    auto pr = rows("CALL T_SNAPSHOT_PAGERANK('Knows', times := [3, 3]) RETURN t, count(*)");
    EXPECT_EQ(pr, Rows{"3|" + std::to_string(2 * n)});
}

// TN-01: from one snapshot to the next: the rows of the disjoint-union run, exactly (WCC, SCC, k-core), over
// nodes and rels with valid time, self-loops, parallel rels, repeated and unsorted times; rel and node
// windows that open and close at the same times.
TEST_F(TemporalE2EValidTimeTest, SnapshotSeriesFromPreviousSnapshot) {
    std::mt19937_64 rng(12);
    constexpr int64_t INF = INT64_MAX;
    auto sorted = [](Rows r) {
        std::sort(r.begin(), r.end());
        return r;
    };
    for (int round = 0; round < 4; ++round) {
        run("DROP TABLE IF EXISTS Knows");
        run("DROP TABLE IF EXISTS Person");
        ref::ValidTimeGraph g;
        const int n = 10 + static_cast<int>(rng() % 12);
        for (int i = 0; i < n; ++i) {
            const int64_t from = rng() % 3 == 0 ? static_cast<int64_t>(rng() % 15) : 0;
            g.nodes.push_back({"n" + std::to_string(i), temporal::period_t{from, rng() % 4 == 0 ? from + 8 + static_cast<int64_t>(rng() % 10) : INF}});
        }
        const int m = 20 + static_cast<int>(rng() % 60);
        for (int i = 0; i < m; ++i) {
            const int64_t a = static_cast<int64_t>(rng() % 25);
            g.rels.push_back({static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n),
                temporal::period_t{a, rng() % 5 == 0 ? INF : a + 1 + static_cast<int64_t>(rng() % 15)}});
        }
        loadValidTimeGraph(g);
        std::string times;
        for (int i = 0; i < 9; ++i) {
            times += std::string(i ? ", " : "") + std::to_string(static_cast<int64_t>(rng() % 30));
        }
        times += ", 12, 12";
        // Consecutive times: few rels change per step, the k-core fixed point rather than a new peel.
        std::string consecutive;
        for (int i = 0; i < 32; ++i) {
            consecutive += std::string(i ? ", " : "") + std::to_string(i);
        }
        for (const std::string& list : {times, consecutive}) {
            for (const std::string algorithm : {"WCC", "SCC", "KCORE"}) {
                const std::string value = algorithm == "KCORE" ? "k_degree" : "group_id";
                const std::string head = "CALL T_SNAPSHOT_" + algorithm + "('Knows', times := [" + list + "], incremental := ";
                const std::string tail = ") RETURN t, node.name, " + value;
                const auto step = sorted(rows(head + "true" + tail));
                ASSERT_EQ(step, sorted(rows(head + "false" + tail))) << algorithm << " round " << round;
                EXPECT_EQ(step, sorted(rows("CALL T_SNAPSHOT_" + algorithm + "('Knows', times := [" + list + "]" + tail))) << algorithm;
            }
        }
    }
    // Event time, with and without a window: rels only arrive, or also leave.
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE T(FROM A TO A, ts INT64, EVENT TIME (ts))");
    run("UNWIND range(0, 29) AS i CREATE (:A {id: i})");
    for (int i = 0; i < 120; ++i) {
        run("MATCH (a:A {id: " + std::to_string(rng() % 30) + "}), (b:A {id: " + std::to_string(rng() % 30) + "}) CREATE (a)-[:T {ts: " + std::to_string(rng() % 100) + "}]->(b)");
    }
    for (const std::string extra : {"", ", window := 25"}) {
        for (const std::string algorithm : {"WCC", "SCC", "KCORE"}) {
            const std::string value = algorithm == "KCORE" ? "k_degree" : "group_id";
            const std::string head = "CALL T_SNAPSHOT_" + algorithm + "('T', times := [10, 30, 45, 60, 75, 99]" + extra + ", incremental := ";
            const std::string tail = ") RETURN t, node.id, " + value;
            EXPECT_EQ(sorted(rows(head + "true" + tail)), sorted(rows(head + "false" + tail))) << algorithm << extra;
        }
    }
    EXPECT_NE(error("CALL T_SNAPSHOT_WCC('T', times := [1], warm_start := true) RETURN t").find("incremental"), std::string::npos);
    EXPECT_NE(error("CALL T_SNAPSHOT_PAGERANK('T', times := [1], incremental := true) RETURN t").find("warm_start"), std::string::npos);
}

// TN-01, TK-07: repeated analysis over the same times reads the cached snapshot CSRs; few rels change, so a
// step touches few vertices, and a warm PageRank needs fewer updates and lands within the tolerances of a cold
// one; a warm Louvain keeps the communities.
TEST_F(TemporalE2EValidTimeTest, SnapshotSeriesWarmStartAndCache) {
    run("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run("UNWIND range(0, 1999) AS i CREATE (:P {id: i})");
    run("CREATE REL TABLE K(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    // Ten communities of 200, mostly long-lived rels; each time unit a few come and go.
    {
        std::mt19937_64 rng(5);
        const LogicalType i(TypeID::INT64);
        std::vector<std::vector<Value>> rels;
        for (int64_t e = 0; e < 20000; ++e) {
            const int64_t a = static_cast<int64_t>(rng() % 2000);
            const int64_t b = rng() % 20 == 0 ? static_cast<int64_t>(rng() % 2000) : (a / 200) * 200 + static_cast<int64_t>(rng() % 200);
            const int64_t from = rng() % 50 == 0 ? static_cast<int64_t>(rng() % 40) : 0;
            rels.push_back({Value(a), Value(b), Value(e), Value(from), rng() % 77 == 0 ? Value(from + 1 + static_cast<int64_t>(rng() % 40)) : Value::null(TypeID::INT64)});
        }
        loadRows(*db, "K", {i, i, i, i, i}, rels);
    }
    const std::string times = "[5, 10, 15, 20, 25, 30, 35, 40]";
    auto& storage = db->impl().storage();
    // The CSRs of TK-07: built once per time.
    const auto first = storage.snapshotTopologyBuilds();
    const auto cold = rows("CALL T_SNAPSHOT_PAGERANK('K', times := " + times + ", max_iterations := 300, tolerance := 0.000000001) RETURN t, node.id, rank ORDER BY t, node.id");
    EXPECT_EQ(storage.snapshotTopologyBuilds(), first + 8);
    EXPECT_EQ(rows("CALL T_SNAPSHOT_PAGERANK('K', times := " + times + ", max_iterations := 300, tolerance := 0.000000001) RETURN t, node.id, rank ORDER BY t, node.id"), cold);
    EXPECT_EQ(storage.snapshotTopologyBuilds(), first + 8);
    const auto stepWcc = rows("CALL T_SNAPSHOT_WCC('K', times := " + times + ", incremental := true) RETURN t, node.id, group_id ORDER BY t, node.id");
    EXPECT_EQ(storage.snapshotTopologyBuilds(), first + 8); // the same CSRs for a step
    EXPECT_EQ(stepWcc, rows("CALL T_SNAPSHOT_WCC('K', times := " + times + ", incremental := false) RETURN t, node.id, group_id ORDER BY t, node.id"));
    // Warm PageRank: both converged, so within 2 tolerance d / (1 - d) in L1.
    const auto warm = rows("CALL T_SNAPSHOT_PAGERANK('K', times := " + times + ", warm_start := true, max_iterations := 300, tolerance := 0.000000001) RETURN t, node.id, rank ORDER BY t, node.id");
    ASSERT_EQ(warm.size(), cold.size());
    std::map<std::string, double> distance;
    auto split = [](const std::string& r) {
        const auto a = r.find('|'), b = r.rfind('|');
        return std::make_pair(r.substr(0, b), std::stod(r.substr(b + 1)));
    };
    for (size_t i = 0; i < cold.size(); ++i) {
        const auto [ck, cv] = split(cold[i]);
        const auto [wk, wv] = split(warm[i]);
        ASSERT_EQ(ck, wk);
        distance[ck.substr(0, ck.find('|'))] += std::abs(cv - wv);
    }
    for (const auto& [t, d] : distance) {
        EXPECT_LE(d, 2 * 1e-9 * 0.85 / 0.15 * 1.01) << "t = " << t;
    }
    // The same through the engine's entry point, with what it did.
    auto txn = storage.beginReadOnly();
    processor::StorageReader reader(*txn);
    auto source = temporal::loadSnapshotSource(temporal::resolveSnapshotGraph("K", txn->catalog(), "test"), reader, std::nullopt);
    const std::vector<int64_t> series{5, 10, 15, 20, 25, 30, 35, 40};
    temporal::SnapshotAlgorithmOptions options;
    options.reader = &reader;
    options.maxIterations = 300;
    options.tolerance = 1e-9;
    temporal::SnapshotRunStats coldStats, warmStats, stepStats, unionStats;
    temporal::snapshotAlgorithm(source, series, temporal::SnapshotAlgorithm::PAGERANK, options, &coldStats);
    options.warmStart = true;
    temporal::snapshotAlgorithm(source, series, temporal::SnapshotAlgorithm::PAGERANK, options, &warmStats);
    options.warmStart = false;
    EXPECT_EQ(coldStats.fullRuns, 8);
    EXPECT_EQ(warmStats.warmRuns, 7);
    std::cout << "TN-01: PageRank updates over 8 snapshots: cold " << coldStats.iterations << ", warm " << warmStats.iterations << "\n";
    EXPECT_LT(warmStats.iterations, coldStats.iterations);
    auto elapsed = [&](temporal::SnapshotAlgorithm a, std::optional<bool> incremental, temporal::SnapshotRunStats* st) {
        options.incremental = incremental;
        const auto start = std::chrono::steady_clock::now();
        auto t = temporal::snapshotAlgorithm(source, series, a, options, st);
        gpu::stream().sync();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    const auto wccStep = elapsed(temporal::SnapshotAlgorithm::WCC, true, &stepStats);
    EXPECT_EQ(stepStats.incrementalRuns, 7);
    const auto wccUnion = elapsed(temporal::SnapshotAlgorithm::WCC, false, &unionStats);
    EXPECT_EQ(unionStats.fullRuns, 1);
    std::cout << "TN-01: WCC over 8 snapshots of 2000 vertices, 20000 rels: " << wccUnion << " ms union, " << wccStep << " ms from the previous, "
              << stepStats.touchedVertices << " quotient vertices\n";
    // k-core: rels only going away: a step evaluates few vertices. Times between which rels only end: past 40.
    temporal::SnapshotRunStats coreStats;
    const std::vector<int64_t> endingOnly{40, 42, 44, 46, 48};
    elapsed(temporal::SnapshotAlgorithm::KCORE, true, nullptr);
    options.incremental = true;
    temporal::snapshotAlgorithm(source, endingOnly, temporal::SnapshotAlgorithm::KCORE, options, &coreStats);
    EXPECT_EQ(coreStats.incrementalRuns, 4);
    EXPECT_LT(coreStats.touchedVertices, 2000 * 4);
    std::cout << "TN-01: k-core, 4 steps where rels only end: " << coreStats.touchedVertices << " vertices evaluated of " << 2000 * 4 << "\n";
    // Left to itself: one call on the union for a graph this small.
    temporal::SnapshotRunStats chosen;
    options.incremental.reset();
    temporal::snapshotAlgorithm(source, series, temporal::SnapshotAlgorithm::WCC, options, &chosen);
    EXPECT_EQ(chosen.fullRuns, 1);
    EXPECT_EQ(chosen.incrementalRuns, 0);
    // Louvain: ten communities of 200, kept from snapshot to snapshot; the same number as a cold run.
    auto communities = [&](const std::string& extra) {
        std::map<std::string, std::set<std::string>> perTime;
        for (const auto& r : rows("CALL T_SNAPSHOT_LOUVAIN('K', times := " + times + extra + ") RETURN t, louvain_id")) {
            perTime[r.substr(0, r.find('|'))].insert(r.substr(r.find('|') + 1));
        }
        std::map<std::string, size_t> counts;
        for (const auto& [t, ids] : perTime) {
            counts[t] = ids.size();
        }
        return counts;
    };
    const auto warmCommunities = communities(", warm_start := true");
    EXPECT_EQ(warmCommunities, communities(""));
    for (const auto& [t, c] : warmCommunities) {
        EXPECT_GE(c, 8u) << t;
        EXPECT_LE(c, 13u) << t;
    }
}

// Not run by default: how the two ways of a series compare as the graph grows (SPEC_DECISIONS A18).
TEST_F(TemporalE2EValidTimeTest, DISABLED_SnapshotSeriesScaling) {
    run("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE K(FROM P TO P, vf INT64, vt INT64, VALID TIME (vf, vt))");
    constexpr int64_t V = 100000;
    run("COPY P FROM (UNWIND range(0, " + std::to_string(V - 1) + ") AS i RETURN i)");
    for (const int64_t E : {int64_t{100000}, int64_t{300000}, int64_t{1000000}, int64_t{2000000}}) {
        run("MATCH ()-[k:K]->() DELETE k");
        const auto list = "COPY K FROM (UNWIND range(1, " + std::to_string(E) + ") AS i RETURN (i * 48271) % " + std::to_string(V) + " AS a, (i * 69621 + i / 5) % " + std::to_string(V) +
                          " AS b, CASE WHEN i % 40 = 0 THEN i % 90 ELSE 0 END AS f, CASE WHEN i % 41 = 0 THEN i % 90 + 100 ELSE NULL END AS t)";
        run(list);
        auto txn = db->impl().storage().beginReadOnly();
        processor::StorageReader reader(*txn);
        auto source = temporal::loadSnapshotSource(temporal::resolveSnapshotGraph("K", txn->catalog(), "test"), reader, std::nullopt);
        const std::vector<int64_t> series{0, 10, 20, 30, 40, 50, 60, 70, 110, 120, 130, 140, 150, 160};
        for (const auto algorithm : {temporal::SnapshotAlgorithm::WCC, temporal::SnapshotAlgorithm::SCC, temporal::SnapshotAlgorithm::KCORE}) {
            for (const bool step : {true, false}) {
                temporal::SnapshotAlgorithmOptions options;
                options.reader = &reader;
                options.incremental = step;
                temporal::SnapshotRunStats st;
                double best = 1e30;
                for (int r = 0; r < 3; ++r) {
                    const auto start = std::chrono::steady_clock::now();
                    try {
                        auto t = temporal::snapshotAlgorithm(source, series, algorithm, options, &st);
                        gpu::stream().sync();
                    } catch (const std::bad_alloc&) {
                        std::cout << "out of memory; ";
                        best = -1;
                        break;
                    }
                    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                }
                std::cout << "E " << E << " algorithm " << static_cast<int>(algorithm) << (step ? " steps " : " union ") << best << " ms, touched " << st.touchedVertices << "\n";
            }
        }
    }
}

// TL-05 / TN-01: k-core inside a time window, event-time edges.
TEST_F(TemporalE2EValidTimeTest, WindowedKCore) {
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE T(FROM A TO A, ts INT64, EVENT TIME (ts))");
    run("CREATE (:A {id: 0}), (:A {id: 1}), (:A {id: 2}), (:A {id: 3})");
    for (auto [a, b, t] : std::vector<std::array<int, 3>>{{0, 1, 1}, {1, 2, 2}, {2, 0, 3}, {2, 3, 50}}) {
        run("MATCH (a:A {id: " + std::to_string(a) + "}), (b:A {id: " + std::to_string(b) + "}) CREATE (a)-[:T {ts: " + std::to_string(t) + "}]->(b)");
    }
    // Up to t = 3: the triangle has core number 2 (in + out degree); with a window of 2 only 2 edges remain.
    EXPECT_EQ(rows("CALL T_SNAPSHOT_KCORE('T', times := [3]) RETURN node.id, k_degree ORDER BY node.id"),
        (Rows{"0|2", "1|2", "2|2", "3|0"}));
    EXPECT_EQ(rows("CALL T_SNAPSHOT_KCORE('T', times := [3], window := 2) RETURN node.id, k_degree ORDER BY node.id"),
        (Rows{"0|1", "1|1", "2|1", "3|0"}));
    // Event time in T_EVOLUTION: edges up to t, components.
    EXPECT_EQ(rows("CALL T_EVOLUTION('T', times := [0, 3, 60]) RETURN t, edges, components ORDER BY t"),
        (Rows{"0|0|4", "3|3|2", "60|4|1"}));
    EXPECT_EQ(rows("CALL TEMPORAL.T_EVOLUTION('T', times := [60], window := 20) RETURN edges, components"), Rows{"1|3"});
}

// TN-07: community events on two cliques that merge, by hand.
TEST_F(TemporalE2EValidTimeTest, CommunityEvolution) {
    run("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE K(FROM P TO P, vf INT64, vt INT64, VALID TIME (vf, vt))");
    for (int i = 0; i < 12; ++i) {
        run("CREATE (:P {id: " + std::to_string(i) + "})");
    }
    auto edge = [&](int a, int b, int vf, const std::string& vt) {
        run("MATCH (a:P {id: " + std::to_string(a) + "}), (b:P {id: " + std::to_string(b) + "}) CREATE (a)-[:K {vf: " + std::to_string(vf) + ", vt: " + vt + "}]->(b)");
    };
    auto clique = [&](int first, int vf, const std::string& vt) {
        for (int a = first; a < first + 4; ++a) {
            for (int b = a + 1; b < first + 4; ++b) {
                edge(a, b, vf, vt);
            }
        }
    };
    // Cliques {0..3} and {4..7} in [0, 40); bridges between them in [10, 20) make one community;
    // {4..7} again from 42, and a new clique {8..11} from 50.
    clique(0, 0, "40");
    clique(4, 0, "40");
    for (int a = 0; a < 4; ++a) {
        for (int b = 4; b < 8; ++b) {
            edge(a, b, 10, "20");
        }
    }
    clique(4, 42, "NULL");
    clique(8, 50, "NULL");
    auto events = rows("CALL T_COMMUNITY_EVOLUTION('K', times := [5, 15, 25, 45, 55]) RETURN t, event, size ORDER BY t, event");
    EXPECT_EQ(events, (Rows{"15|MERGE|8", "25|SPLIT|8", "45|CONTINUE|4", "45|DEATH|4", "55|BIRTH|4", "55|CONTINUE|4"}));
}

// est= of the first line of the plan naming `op`.
double estimateOf(const std::string& plan, const std::string& op) {
    const auto at = plan.find(op);
    EXPECT_NE(at, std::string::npos) << plan;
    const auto est = plan.find("est=", at);
    return est == std::string::npos ? -1 : std::stod(plan.substr(est + 4));
}

// TE-01 / TO-01: time conditions run inside the scan and prune segments by zone maps; results equal
// the same conditions written so that nothing can be pushed down.
TEST_F(TemporalE2EValidTimeTest, ScanFusionAndZonePruning) {
    run("CREATE NODE TABLE V(id INT64, vf INT64, vt INT64, x INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    constexpr int64_t N = 3200000; // a little over 3 segments of 2^20 rows
    run("UNWIND range(1, " + std::to_string(N) + ") AS i CREATE (:V {id: i, vf: i, vt: i + 10, x: i * 2})");
    auto profile = [&](const std::string& q) {
        auto r = conn->query("PROFILE " + q);
        EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : std::string();
    };
    // AT: the scan keeps the first segment only and reads x for just the visible rows.
    const std::string at = "MATCH (n:V) AT VALID TIME 5 RETURN sum(n.x), count(*)";
    auto plan = conn->query("EXPLAIN " + at);
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    EXPECT_NE(plan->toString().find("WHERE"), std::string::npos) << plan->toString();
    EXPECT_EQ(plan->toString().find("Filter"), std::string::npos) << plan->toString();
    auto text = profile(at);
    EXPECT_NE(text.find("segments 1/4"), std::string::npos) << text;
    EXPECT_EQ(rows(at), rows("MATCH (n:V) WHERE n.vf + 0 <= 5 AND (n.vt IS NULL OR 5 < n.vt + 0) RETURN sum(n.x), count(*)"));
    EXPECT_EQ(rows(at), Rows{"30|5"});
    // The end column prunes too: far in the past of a long table.
    const std::string late = "MATCH (n:V) AT VALID TIME 3100000 RETURN count(*)";
    text = profile(late);
    EXPECT_NE(text.find("segments 1/4"), std::string::npos) << text;
    EXPECT_EQ(rows(late), Rows{"10"});
    // DURING / THROUGHOUT with constant periods.
    const std::string during = "MATCH (n:V) DURING VALID TIME PERIOD(100, 104) RETURN count(*)";
    EXPECT_NE(profile(during).find("segments 1/4"), std::string::npos);
    EXPECT_EQ(rows(during), Rows{"13"}); // vf in 91 .. 103
    const std::string throughout = "MATCH (n:V) THROUGHOUT VALID TIME PERIOD(100, 104) RETURN count(*)";
    EXPECT_NE(profile(throughout).find("segments 1/4"), std::string::npos);
    EXPECT_EQ(rows(throughout), Rows{"7"}); // vf in 94 .. 100
}

// TO-05: AT VALID TIME row estimates track the data, also when validity is skewed in time.
TEST_F(TemporalE2EValidTimeTest, ValidTimeCardinality) {
    std::mt19937_64 rng(31);
    run("CREATE NODE TABLE W(id INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    std::vector<std::vector<Value>> nodes;
    constexpr int M = 6000;
    for (int i = 0; i < M; ++i) {
        // Most versions start early and are short; a tail is long or open ended.
        const int64_t s = static_cast<int64_t>(rng() % 1000) * (rng() % 4 == 0 ? 10 : 1);
        const bool open = rng() % 8 == 0;
        const int64_t len = 1 + static_cast<int64_t>(rng() % 400);
        nodes.push_back({Value(int64_t{i}), Value(s), open ? Value::null(TypeID::INT64) : Value(s + len)});
    }
    loadRows(*db, "W", {TypeID::INT64, TypeID::INT64, TypeID::INT64}, nodes);
    std::vector<double> errors;
    for (int64_t t = 50; t < 10000; t += 450) {
        const auto q = "MATCH (n:W) AT VALID TIME " + std::to_string(t) + " RETURN n.id";
        auto plan = conn->query("EXPLAIN " + q);
        ASSERT_TRUE(plan->isSuccess());
        const double estimate = std::max(1.0, estimateOf(plan->toString(), "ScanTable"));
        const double actual = std::max<double>(1, rows(q).size());
        errors.push_back(std::max(estimate / actual, actual / estimate));
    }
    std::sort(errors.begin(), errors.end());
    EXPECT_LT(errors[errors.size() / 2], 2.0) << "median q-error";
}

// TQ-11: guide/10 §3 example, property changes, and against the two snapshots of a random graph.
TEST_F(TemporalE2EValidTimeTest, TemporalDiffExample) {
    loadValidTimeGraph(socialGraph());
    EXPECT_EQ(rows("CALL TEMPORAL_DIFF(['Person'], ['Knows'], 2, 7) RETURN kind, key, _diff ORDER BY kind, key"),
        (Rows{"NODE|Alice|0", "NODE|Bob|0", "NODE|Carol|1", "NODE|Dan|1",
            "REL|Alice->Bob|-1", "REL|Alice->Carol|1", "REL|Alice->Dan|1", "REL|Bob->Carol|1"}));
    EXPECT_EQ(rows("CALL TEMPORAL_DIFF([], ['Knows'], 7, 2) WHERE _diff = 1 RETURN key"), Rows{"Alice->Bob"});
    // Versions of a key: the persisted element reports what changed.
    run("CREATE NODE TABLE Acc(id INT64, bal INT64, tier STRING, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    run("CREATE (:Acc {id: 1, bal: 100, tier: 'a', vf: 0, vt: 10})");
    run("CREATE (:Acc {id: 1, bal: 50, tier: 'a', vf: 10, vt: NULL})");
    run("CREATE (:Acc {id: 2, bal: 9, tier: 'b', vf: 0, vt: 5})");
    run("CREATE (:Acc {id: 3, bal: 1, tier: NULL, vf: 3, vt: NULL})");
    EXPECT_EQ(rows("CALL TEMPORAL_DIFF(['Acc'], [], 4, 12) RETURN key, _diff, changes ORDER BY key"),
        (Rows{"1|0|[{property: bal, old: 100, new: 50}]", "2|-1|[]", "3|0|[]"}));
    EXPECT_EQ(rows("CALL TEMPORAL_DIFF(['Acc'], [], 4, 12) WHERE key = '1' RETURN before IS NULL, after IS NULL"), Rows{"false|false"});
    EXPECT_NE(error("CALL TEMPORAL_DIFF(['Nope'], [], 4, 12) RETURN key").find("not a node table"), std::string::npos);
}

TEST_F(TemporalE2EValidTimeTest, TemporalDiffVsSnapshots) {
    std::mt19937_64 rng(41);
    constexpr int64_t INF = INT64_MAX;
    auto randomPeriod = [&]() {
        const int64_t a = static_cast<int64_t>(rng() % 12);
        return temporal::period_t{a, rng() % 4 == 0 ? INF : a + 1 + static_cast<int64_t>(rng() % 8)};
    };
    ref::ValidTimeGraph g;
    for (int i = 0; i < 8; ++i) {
        g.nodes.push_back({"n" + std::to_string(i), randomPeriod()});
    }
    std::set<std::pair<int, int>> pairs;
    while (pairs.size() < 25) {
        pairs.insert({static_cast<int>(rng() % 8), static_cast<int>(rng() % 8)});
    }
    for (const auto& [a, b] : pairs) {
        g.rels.push_back({a, b, randomPeriod()});
    }
    loadValidTimeGraph(g);
    for (auto [t1, t2] : std::vector<std::pair<int, int>>{{2, 6}, {0, 15}, {9, 3}}) {
        auto snapshot = [&](int t) {
            std::set<std::string> out;
            for (const auto& r : rows("MATCH (a:Person)-[:Knows]->(b:Person) AT VALID TIME " + std::to_string(t) + " RETURN a.name, b.name")) {
                const auto bar = r.find('|');
                out.insert(r.substr(0, bar) + "->" + r.substr(bar + 1));
            }
            return out;
        };
        const auto a = snapshot(t1), b = snapshot(t2);
        Rows expected;
        for (const auto& k : a) {
            expected.push_back(k + "|" + (b.count(k) ? "0" : "-1"));
        }
        for (const auto& k : b) {
            if (!a.count(k)) {
                expected.push_back(k + "|1");
            }
        }
        std::sort(expected.begin(), expected.end());
        auto got = rows("CALL TEMPORAL_DIFF([], ['Knows'], " + std::to_string(t1) + ", " + std::to_string(t2) + ") RETURN key, _diff");
        std::sort(got.begin(), got.end());
        EXPECT_EQ(got, expected) << t1 << " " << t2;
    }
}

// Review W9 / L7: a batched SEQUENCED aggregation fills the gaps of every parameter set as the single
// execution does, including a set with no rows under DURING.
TEST_F(TemporalE2EValidTimeTest, SequencedAggregationBatched) {
    loadValidTimeGraph(socialGraph());
    const std::vector<Parameters> sets{{{"name", Value("Alice")}}, {{"name", Value("Bob")}}, {{"name", Value("Zed")}}};
    for (const std::string q : {
             "SEQUENCED DURING PERIOD(0, 12) MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN count(*), max(k.vf)",
             "SEQUENCED MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN count(*)",
             "SEQUENCED DURING PERIOD(2, 7) MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN count(k)"}) {
        auto stmt = conn->prepare(q);
        ASSERT_TRUE(stmt->isSuccess()) << q << "\n" << stmt->getErrorMessage();
        std::vector<Rows> expected;
        for (const auto& set : sets) {
            auto r = conn->execute(stmt.get(), set);
            ASSERT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
            Rows out;
            for (uint64_t i = 0; i < r->getNumRows(); i++) {
                std::string line;
                for (uint64_t c = 0; c < r->getNumColumns(); c++) {
                    line += (c ? "|" : "") + r->getValue(i, c).toString();
                }
                out.push_back(line);
            }
            expected.push_back(out);
        }
        EXPECT_FALSE(expected[2].empty() && q.find("DURING") != std::string::npos) << "a set without rows still fills its domain";
        auto batch = conn->executeBatch(stmt.get(), sets);
        ASSERT_TRUE(batch->isSuccess()) << q << "\n" << batch->getErrorMessage();
        ASSERT_EQ(batch->getColumnNames().at(0), "q");
        std::vector<Rows> actual(sets.size());
        for (uint64_t i = 0; i < batch->getNumRows(); i++) {
            std::string line;
            for (uint64_t c = 1; c < batch->getNumColumns(); c++) {
                line += (c > 1 ? "|" : "") + batch->getValue(i, c).toString();
            }
            actual[static_cast<size_t>(batch->getValue(i, 0).get<int64_t>())].push_back(line);
        }
        for (size_t i = 0; i < sets.size(); i++) {
            EXPECT_EQ(actual[i], expected[i]) << q << "\nparameter set " << i;
        }
    }
}

// L7: a batched SEQUENCED UNCOALESCED aggregation cuts the rows of a parameter set at that set's
// endpoints only. Cuts at the endpoints of the other sets were hidden by coalescing and showed here:
// Bob's one rel [3, 8) came back in four pieces, cut at Alice's 4, 5 and 6.
TEST_F(TemporalE2EValidTimeTest, SequencedUncoalescedBatched) {
    loadValidTimeGraph(socialGraph());
    auto text = [](QueryResult& r, uint64_t firstColumn) {
        std::vector<std::pair<int64_t, std::string>> out;
        for (uint64_t i = 0; i < r.getNumRows(); i++) {
            std::string line;
            for (uint64_t c = firstColumn; c < r.getNumColumns(); c++) {
                line += (c > firstColumn ? "|" : "") + r.getValue(i, c).toString();
            }
            out.emplace_back(firstColumn ? r.getValue(i, 0).get<int64_t>() : 0, line);
        }
        return out;
    };
    auto check = [&](const std::string& q, const std::vector<Parameters>& sets) {
        auto stmt = conn->prepare(q);
        ASSERT_TRUE(stmt->isSuccess()) << q << "\n" << stmt->getErrorMessage();
        std::vector<Rows> expected, actual(sets.size());
        for (const auto& set : sets) {
            auto r = conn->execute(stmt.get(), set);
            ASSERT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
            Rows out;
            for (auto& [set_, line] : text(*r, 0)) {
                out.push_back(line);
            }
            std::sort(out.begin(), out.end());
            expected.push_back(out);
        }
        auto batch = conn->executeBatch(stmt.get(), sets);
        ASSERT_TRUE(batch->isSuccess()) << q << "\n" << batch->getErrorMessage();
        ASSERT_EQ(batch->getColumnNames().at(0), "q");
        for (auto& [set, line] : text(*batch, 1)) {
            actual[static_cast<size_t>(set)].push_back(line);
        }
        for (size_t i = 0; i < sets.size(); i++) {
            std::sort(actual[i].begin(), actual[i].end());
            EXPECT_EQ(actual[i], expected[i]) << q << "\nparameter set " << i;
        }
    };
    // Sets whose rows have different periods: Alice's rels [1, 6), [4, inf), [5, 9), Bob's [3, 8), none for Zed.
    const std::vector<Parameters> names{{{"name", Value("Alice")}}, {{"name", Value("Bob")}}, {{"name", Value("Zed")}},
        {{"name", Value("Bob")}}};
    for (const std::string q : {
             "SEQUENCED UNCOALESCED MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN count(*)",
             "SEQUENCED UNCOALESCED MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN count(k), min(k.vf)",
             "SEQUENCED UNCOALESCED DURING PERIOD(0, 12) MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN count(*), max(k.vf)",
             "SEQUENCED UNCOALESCED MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN b.name, count(*)",
             "SEQUENCED UNCOALESCED MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN a.name, b.name"}) {
        check(q, names);
    }
    // The parameter selects by time: every set sees another subset of the rels.
    const std::vector<Parameters> times{{{"t", Value(int64_t{0})}}, {{"t", Value(int64_t{4})}}, {{"t", Value(int64_t{5})}},
        {{"t", Value(int64_t{2})}}, {{"t", Value(int64_t{9})}}};
    for (const std::string q : {
             "SEQUENCED UNCOALESCED MATCH (a:Person)-[k:Knows]->(b) WHERE k.vf >= $t RETURN count(*)",
             "SEQUENCED UNCOALESCED MATCH (a:Person)-[k:Knows]->(b) WHERE k.vf < $t RETURN a.name, count(*), max(k.vf)"}) {
        check(q, times);
    }
    // The cut itself, not only the agreement: one row for Bob's one rel.
    auto stmt = conn->prepare("SEQUENCED UNCOALESCED MATCH (a:Person)-[k:Knows]->(b) WHERE a.name = $name RETURN count(*)");
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    auto batch = conn->executeBatch(stmt.get(), names);
    ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
    int64_t bobRows = 0;
    for (uint64_t i = 0; i < batch->getNumRows(); i++) {
        bobRows += batch->getValue(i, 0).get<int64_t>() == 1;
    }
    EXPECT_EQ(bobRows, 1);
}

// TE-08: SEQUENCED count(*) with coalescing runs the sweep line, and agrees with the general path.
TEST_F(TemporalE2EValidTimeTest, SequencedSweepLine) {
    loadValidTimeGraph(socialGraph());
    const std::string q = "SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*)";
    auto plan = conn->query("EXPLAIN " + q);
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    EXPECT_NE(plan->toString().find("SequencedSweepCount"), std::string::npos) << plan->toString();
    EXPECT_EQ(plan->toString().find("SequencedSplit"), std::string::npos) << plan->toString();
    // count(k) still cuts: the same step function.
    auto sweep = rows(q);
    auto cut = rows("SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN sum(1)");
    ASSERT_EQ(sweep.size(), cut.size());
    // Groups, no DURING; compared with sum(1) over the same rows, which takes the general path.
    auto grouped = rows("SEQUENCED MATCH (a:Person)-[k:Knows]->(b) RETURN _valid, a.name, count(*) ORDER BY a.name, _valid");
    auto general = rows("SEQUENCED MATCH (a:Person)-[k:Knows]->(b) RETURN _valid, a.name, sum(1) ORDER BY a.name, _valid");
    EXPECT_EQ(grouped, general);
    auto ungrouped = rows("SEQUENCED MATCH (a:Person)-[k:Knows]->(b) RETURN count(*)");
    auto ungroupedSum = rows("SEQUENCED MATCH (a:Person)-[k:Knows]->(b) RETURN count(k)");
    EXPECT_EQ(ungrouped, ungroupedSum);
    EXPECT_EQ(rows("SEQUENCED UNCOALESCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN _valid, count(*) ORDER BY _valid"),
        rows("SEQUENCED UNCOALESCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN _valid, count(k) ORDER BY _valid"));
}

// TE-03 / TO-07: overlap of periods between unconnected patterns is one interval join.
TEST_F(TemporalE2EValidTimeTest, IntervalJoinOnQueryPath) {
    run("CREATE NODE TABLE L(id INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("CREATE NODE TABLE R(id INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    std::mt19937_64 rng(101);
    struct Row {
        int64_t id, vf, vt;
    };
    std::vector<Row> left, right;
    std::vector<std::vector<Value>> leftRows, rightRows;
    auto load = [&](std::vector<Row>& out, std::vector<std::vector<Value>>& host, int n) {
        for (int i = 0; i < n; ++i) {
            const int64_t a = static_cast<int64_t>(rng() % 2000);
            const int64_t b = a + 1 + static_cast<int64_t>(rng() % 20);
            const bool open = rng() % 20 == 0;
            out.push_back({i, a, open ? INT64_MAX : b});
            host.push_back({Value(int64_t{i}), Value(a), open ? Value::null(TypeID::INT64) : Value(b)});
        }
    };
    load(left, leftRows, 400);
    load(right, rightRows, 400);
    loadRows(*db, "L", {TypeID::INT64, TypeID::INT64, TypeID::INT64}, leftRows);
    loadRows(*db, "R", {TypeID::INT64, TypeID::INT64, TypeID::INT64}, rightRows);
    Rows expected;
    for (const auto& a : left) {
        for (const auto& b : right) {
            if (a.vf < b.vt && b.vf < a.vt) {
                expected.push_back(std::to_string(a.id) + "|" + std::to_string(b.id));
            }
        }
    }
    std::sort(expected.begin(), expected.end());
    auto sorted = [](Rows r) {
        std::sort(r.begin(), r.end());
        return r;
    };
    const std::string q = "MATCH (a:L), (b:R) WHERE VALID_PERIOD(a) OVERLAPS VALID_PERIOD(b) RETURN a.id, b.id";
    auto plan = conn->query("EXPLAIN " + q);
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    EXPECT_NE(plan->toString().find("IntervalJoin"), std::string::npos) << plan->toString();
    EXPECT_EQ(plan->toString().find("CrossProduct"), std::string::npos) << plan->toString();
    EXPECT_EQ(sorted(rows(q)), expected);
    // SEQUENCED over the same two tables: the _valid of each pair is their intersection.
    const std::string seq = "SEQUENCED UNCOALESCED MATCH (a:L), (b:R) RETURN a.id, b.id";
    auto seqPlan = conn->query("EXPLAIN " + seq);
    ASSERT_TRUE(seqPlan->isSuccess()) << seqPlan->getErrorMessage();
    EXPECT_NE(seqPlan->toString().find("IntervalJoin"), std::string::npos) << seqPlan->toString();
    Rows seqRows;
    for (const auto& r : rows("SEQUENCED UNCOALESCED MATCH (a:L), (b:R) RETURN a.id, b.id")) {
        seqRows.push_back(r.substr(r.find(')') + 2)); // drop _valid
    }
    EXPECT_EQ(sorted(seqRows), expected);
}

// TA-05: temporal grouping: labels and time buckets as the keys of a summary graph.
TEST_F(TemporalE2EValidTimeTest, TemporalGrouping) {
    loadValidTimeGraph(socialGraph());
    // Rels by source label, destination label and a bucket of 5 over their start.
    EXPECT_EQ(rows("MATCH (a:Person)-[k:Knows]->(b:Person) FOR ALL VERSIONS "
                   "RETURN LABEL(a), LABEL(k), LABEL(b), TIME_BUCKET(5, VALID_FROM(k)) AS bucket, count(*), AVG_DURATION(VALID_PERIOD(k)) "
                   "ORDER BY bucket"),
        (Rows{"Person|Knows|Person|0|3|5.0", "Person|Knows|Person|5|1|4.0"})); // Alice->Carol is open ended
    // Nodes by bucket with an ordinary aggregate.
    EXPECT_EQ(rows("MATCH (n:Person) RETURN LABEL(n), TIME_BUCKET(4, VALID_FROM(n)) AS bucket, count(*), min(n.name) ORDER BY bucket"),
        (Rows{"Person|0|3|Alice", "Person|4|1|Dan"}));
    EXPECT_NE(error("RETURN TIME_BUCKET(0, 5)").find("width"), std::string::npos);
}

// TO-06: without aggregation the RETURN may coalesce early; the rows are the same.
TEST_F(TemporalE2EValidTimeTest, EarlyCoalesce) {
    run("CREATE NODE TABLE V2(id INT64, grp INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("CREATE (:V2 {id: 1, grp: 7, vf: 0, vt: 5}), (:V2 {id: 2, grp: 7, vf: 5, vt: 9}), (:V2 {id: 3, grp: 8, vf: 1, vt: 2})");
    const std::string q = "SEQUENCED MATCH (n:V2) RETURN n.grp + 1";
    auto plan = conn->query("EXPLAIN " + q);
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    const auto text = plan->toString();
    const auto first = text.find("SequencedFinish");
    ASSERT_NE(first, std::string::npos) << text;
    EXPECT_NE(text.find("SequencedFinish", first + 1), std::string::npos) << text;
    EXPECT_EQ(rows(q), (Rows{periodText(0, 9) + "|8", periodText(1, 2) + "|9"}));
    EXPECT_EQ(rows(q + " ORDER BY _valid"), rows(q));
}

// TQ-01: CALL valid_time = t: the session default of every MATCH without a valid-time qualifier.
TEST_F(TemporalE2EValidTimeTest, SessionValidTime) {
    loadValidTimeGraph(socialGraph());
    EXPECT_EQ(rows("MATCH (p:Person) RETURN count(*)"), Rows{"4"});
    run("CALL valid_time = 2");
    EXPECT_EQ(rows("MATCH (p:Person) RETURN p.name ORDER BY p.name"), (Rows{"Alice", "Bob"}));
    EXPECT_EQ(rows("MATCH (:Person)-[k:Knows]->() RETURN count(*)"), Rows{"1"});
    // A qualifier wins.
    EXPECT_EQ(rows("MATCH (p:Person) AT VALID TIME 10 RETURN p.name ORDER BY p.name"), (Rows{"Alice", "Carol", "Dan"}));
    EXPECT_EQ(rows("MATCH (p:Person) FOR ALL VERSIONS RETURN count(*)"), Rows{"4"});
    EXPECT_EQ(rows("SEQUENCED MATCH (p:Person) RETURN count(*)").empty(), false);
    run("CALL valid_time = ''");
    EXPECT_EQ(rows("MATCH (p:Person) RETURN count(*)"), Rows{"4"});
}

} // namespace

// TQ-08: the step function of guide/10 §3 (one row per elementary period, zeros included).
TEST_F(TemporalE2EValidTimeTest, SequencedCountExample) {
    loadValidTimeGraph(socialGraph());
    Rows expected;
    for (auto [a, b, c] : std::vector<std::array<int64_t, 3>>{
             {0, 1, 0}, {1, 3, 1}, {3, 4, 2}, {4, 5, 3}, {5, 6, 4}, {6, 8, 3}, {8, 9, 2}, {9, 12, 1}}) {
        expected.push_back(periodText(a, b) + "|" + std::to_string(c));
    }
    EXPECT_EQ(rows("SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*)"), expected);
    auto res = conn->query("SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*) AS n");
    ASSERT_TRUE(res->isSuccess()) << res->getErrorMessage();
    EXPECT_EQ(res->getColumnNames(), (std::vector<std::string>{"_valid", "n"}));
    // Reference model (TS-V02 pointwise definition and TE-08 sweep line agree with it).
    Rows model;
    for (const auto& r : ref::sequencedRelCountPointwise(socialGraph(), {0, 12})) {
        model.push_back(periodText(r.valid.start, r.valid.end) + "|" + std::to_string(r.value));
    }
    EXPECT_EQ(model, expected);
    // Grouped: no rows for instants without matches; equal neighbours coalesce.
    EXPECT_EQ(rows("SEQUENCED MATCH (a)-[:Knows]->(b) RETURN a.name, count(*)"),
        (Rows{periodText(1, 4) + "|Alice|1", periodText(3, 8) + "|Bob|1",
            periodText(4, 5) + "|Alice|2", periodText(5, 6) + "|Alice|3",
            periodText(6, 9) + "|Alice|2", periodText(9, INF) + "|Alice|1"}));
    EXPECT_EQ(rows("SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN _valid, count(*) * 10 AS c, "
                   "sum(1) AS s"),
        (Rows{periodText(0, 1) + "|0|", periodText(1, 3) + "|10|1", periodText(3, 4) + "|20|2",
            periodText(4, 5) + "|30|3", periodText(5, 6) + "|40|4", periodText(6, 8) + "|30|3",
            periodText(8, 9) + "|20|2", periodText(9, 12) + "|10|1"}));
}

// TQ-07, Q5: ORDER BY reads _valid wherever the RETURN puts it, and what the RETURN returns; a hidden
// column would keep rows from coalescing, so only UNCOALESCED sorts on other columns.
TEST_F(TemporalE2EValidTimeTest, SequencedOrderBy) {
    loadValidTimeGraph(socialGraph());
    EXPECT_EQ(rows("SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*) ORDER BY _valid DESC LIMIT 2"),
        (Rows{periodText(9, 12) + "|1", periodText(8, 9) + "|2"}));
    EXPECT_EQ(rows("SEQUENCED MATCH (a)-[:Knows]->(b) RETURN a.name, count(*) ORDER BY _valid DESC LIMIT 1"),
        Rows{periodText(9, INF) + "|Alice|1"});
    EXPECT_EQ(rows("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN a.name ORDER BY _valid"),
        Rows{periodText(1, INF) + "|Alice"});
    auto res = conn->query("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN a.name, _valid AS v");
    ASSERT_TRUE(res->isSuccess()) << res->getErrorMessage();
    EXPECT_EQ(res->getColumnNames(), (std::vector<std::string>{"a.name", "v"}));
    EXPECT_EQ(rows("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN a.name, _valid AS v ORDER BY v"),
        Rows{"Alice|" + periodText(1, INF)});
    auto err = [&](const std::string& query) {
        auto r = conn->query(query);
        EXPECT_FALSE(r->isSuccess()) << query;
        return r->getErrorMessage();
    };
    EXPECT_NE(err("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN a.name ORDER BY b.name")
                  .find("SEQUENCED UNCOALESCED"),
        std::string::npos);
    EXPECT_NE(err("SEQUENCED MATCH (a:Person) RETURN a.name AS _valid").find("same name"), std::string::npos);
    EXPECT_EQ(rows("SEQUENCED UNCOALESCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN a.name "
                   "ORDER BY b.name DESC"),
        (Rows{periodText(5, 9) + "|Alice", periodText(4, INF) + "|Alice", periodText(1, 6) + "|Alice"}));
}

// TQ-07: rows with _valid = intersection of the elements' periods; coalesced unless UNCOALESCED.
TEST_F(TemporalE2EValidTimeTest, SequencedRows) {
    loadValidTimeGraph(socialGraph());
    EXPECT_EQ(rows("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN b.name"),
        (Rows{periodText(1, 6) + "|Bob", periodText(4, INF) + "|Carol",
            periodText(5, 9) + "|Dan"}));
    EXPECT_EQ(rows("SEQUENCED DURING PERIOD(2, 7) MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN b.name"),
        (Rows{periodText(2, 6) + "|Bob", periodText(4, 7) + "|Carol",
            periodText(5, 7) + "|Dan"}));
    EXPECT_EQ(rows("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN a.name"),
        Rows{periodText(1, INF) + "|Alice"});
    EXPECT_EQ(rows("SEQUENCED UNCOALESCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN a.name"),
        (Rows{periodText(1, 6) + "|Alice", periodText(4, INF) + "|Alice",
            periodText(5, 9) + "|Alice"}));
    // ORDER BY and LIMIT apply to the coalesced rows; _valid can be returned and sorted on.
    EXPECT_EQ(rows("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN b.name, _valid "
                   "ORDER BY b.name DESC LIMIT 2"),
        (Rows{"Dan|" + periodText(5, 9), "Carol|" + periodText(4, INF)}));
    // Two MATCH clauses: the periods of all elements intersect.
    EXPECT_EQ(rows("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) MATCH (b)-[:Knows]->(c) "
                   "RETURN b.name, c.name"),
        Rows{periodText(3, 6) + "|Bob|Carol"});
    // Node values and list aggregates coalesce too.
    EXPECT_EQ(rows("SEQUENCED MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) RETURN a").size(), 1u);
    EXPECT_EQ(rows("SEQUENCED DURING PERIOD(0, 7) MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) "
                   "RETURN size(collect(b.name)) AS k, min(b.name) AS m"),
        (Rows{periodText(0, 1) + "||", periodText(1, 4) + "|1|Bob", periodText(4, 5) + "|2|Bob",
            periodText(5, 6) + "|3|Bob", periodText(6, 7) + "|2|Carol"}));
    EXPECT_EQ(rows("SEQUENCED DURING PERIOD(0, 7) MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) "
                   "RETURN count(*) > 0 AS nonEmpty").size(), 2u);
    // The empty instants get what the snapshot query gives (collect of nothing is NULL here).
    EXPECT_EQ(rows("MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) AT VALID TIME 0 "
                   "RETURN size(collect(b.name)) AS k, min(b.name) AS m"),
        Rows{"|"});
    EXPECT_NE(error("SEQUENCED MATCH (a:Person) WITH a RETURN a.name").find("SEQUENCED"), std::string::npos);
    EXPECT_NE(error("SEQUENCED MATCH (a:Person) SET a.name = 'x'").find("SEQUENCED"), std::string::npos);
}

// TS-V02: random graphs; SEQUENCED results equal the per-instant snapshots, coalesced.
TEST_F(TemporalE2EValidTimeTest, SequencedRandomVsPointwise) {
    std::mt19937_64 rng(29);
    for (int iter = 0; iter < 6; ++iter) {
        SetUp();
        auto randomPeriod = [&]() {
            const int64_t a = static_cast<int64_t>(rng() % 12);
            return temporal::period_t{a, rng() % 4 == 0 ? INF : a + 1 + static_cast<int64_t>(rng() % 8)};
        };
        ref::ValidTimeGraph g;
        const int n = 2 + static_cast<int>(rng() % 4);
        for (int i = 0; i < n; ++i) {
            g.nodes.push_back({"n" + std::to_string(i), randomPeriod()});
        }
        for (int i = 0; i < 10; ++i) {
            g.rels.push_back({static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n), randomPeriod()});
        }
        loadValidTimeGraph(g);
        Rows expected;
        for (const auto& r : ref::sequencedRelCountPointwise(g, {0, 25})) {
            expected.push_back(periodText(r.valid.start, r.valid.end) + "|" + std::to_string(r.value));
        }
        ASSERT_EQ(rows("SEQUENCED DURING PERIOD(0, 25) MATCH ()-[k:Knows]->() RETURN count(*)"), expected)
            << "graph " << iter;
        // Pairs (a, b) connected at an instant: runs of instants, coalesced; endpoints are < 20, so a
        // run reaching 30 is unbounded.
        std::vector<std::pair<std::pair<int64_t, int64_t>, std::string>> runs;
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
                int64_t from = -1;
                for (int64_t t = -1; t <= 30; ++t) {
                    bool on = false;
                    for (int32_t r = 0; r < static_cast<int32_t>(g.rels.size()); ++r) {
                        on |= g.rels[r].src == a && g.rels[r].dst == b && g.relVisibleAt(r, t);
                    }
                    if (on && from < 0) {
                        from = t;
                    }
                    if ((!on || t == 30) && from >= 0) {
                        runs.push_back({{from, on ? INF : t}, "n" + std::to_string(a) + "|n" + std::to_string(b)});
                        from = -1;
                    }
                }
            }
        }
        std::stable_sort(runs.begin(), runs.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        Rows want;
        for (const auto& [p, names] : runs) {
            want.push_back(periodText(p.first, p.second) + "|" + names);
        }
        Rows got = rows("SEQUENCED MATCH (a)-[:Knows]->(b) RETURN a.name, b.name");
        // Rows with the same period come in no particular order.
        auto sorted = [](Rows r) {
            std::sort(r.begin(), r.end());
            return r;
        };
        ASSERT_EQ(sorted(got), sorted(want)) << "graph " << iter;
        ASSERT_EQ(got.size(), want.size());
    }
}

// CT-1 / V20: a row whose valid-time start is NULL is never valid, whether the pattern variable
// ranges over that table alone or also over tables without VALID TIME (whose rows hold always).
TEST_F(TemporalE2EValidTimeTest, NullStartNeverValidInMixedPatterns) {
    run("CREATE NODE TABLE Person(name STRING, vf INT64, vt INT64, PRIMARY KEY(name), VALID TIME (vf, vt))");
    run("CREATE NODE TABLE City(name STRING, PRIMARY KEY(name))");
    run("CREATE REL TABLE Knows(FROM Person TO Person, vf INT64, vt INT64, VALID TIME (vf, vt))");
    run("CREATE REL TABLE Likes(FROM Person TO Person)");
    run("CREATE (:Person {name: 'Ann', vf: 0}), (:Person {name: 'Ghost'}), (:Person {name: 'Bo', vf: 0, vt: 9})");
    run("CREATE (:City {name: 'Oslo'})");
    run("MATCH (a:Person {name: 'Ann'}), (b:Person {name: 'Bo'}) CREATE (a)-[:Knows {vf: 1}]->(b), "
        "(a)-[:Knows]->(b), (a)-[:Likes]->(b)");
    // One table: Ghost is never valid.
    EXPECT_EQ(rows("MATCH (p:Person) AT VALID TIME 5 RETURN p.name ORDER BY p.name"), (Rows{"Ann", "Bo"}));
    // Mixed: City holds always, Ghost still never.
    EXPECT_EQ(rows("MATCH (p) AT VALID TIME 5 RETURN p.name ORDER BY p.name"), (Rows{"Ann", "Bo", "Oslo"}));
    EXPECT_EQ(rows("MATCH (p) DURING VALID TIME PERIOD(4, 6) RETURN p.name ORDER BY p.name"),
        (Rows{"Ann", "Bo", "Oslo"}));
    EXPECT_EQ(rows("MATCH (p) THROUGHOUT VALID TIME PERIOD(4, 6) RETURN p.name ORDER BY p.name"),
        (Rows{"Ann", "Bo", "Oslo"}));
    // Rels: the Knows with a NULL start never; Likes always.
    EXPECT_EQ(rows("MATCH ()-[k:Knows]->() AT VALID TIME 5 RETURN count(*)"), Rows{"1"});
    EXPECT_EQ(rows("MATCH ()-[r]->() AT VALID TIME 5 RETURN label(r) ORDER BY label(r)"),
        (Rows{"Knows", "Likes"}));
    // Variable length: the mask of every hop.
    EXPECT_EQ(rows("MATCH (a {name: 'Ann'})-[r*1..1]->(b) AT VALID TIME 5 RETURN count(*)"), Rows{"2"});
    // The session default.
    run("CALL valid_time = 5");
    EXPECT_EQ(rows("MATCH (p) RETURN p.name ORDER BY p.name"), (Rows{"Ann", "Bo", "Oslo"}));
    EXPECT_EQ(rows("MATCH ()-[r]->() RETURN count(*)"), Rows{"2"});
    run("CALL valid_time = ''");
}

// CT-2: UNWIND of a parameter prepared without a type: the elements take the type of the value
// given at execution (a list of strings here), not INT64, so timestamp(x) prepares and runs.
TEST_F(TemporalE2EValidTimeTest, UnwindParameterOfStringsPrepares) {
    auto statement = conn->prepare("UNWIND $list AS x RETURN timestamp(x) ORDER BY x");
    ASSERT_TRUE(statement->isSuccess()) << statement->getErrorMessage();
    const LogicalType strings = LogicalType::list(TypeID::STRING);
    auto list = Value::nested(strings, {Value("2024-05-02 00:00:00"), Value("2024-01-01 12:00:00")});
    auto r = conn->execute(statement.get(), {{"list", list}});
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    ASSERT_EQ(r->getNumRows(), 2u);
    EXPECT_EQ(r->getValue(0, 0).toString(), "2024-01-01 12:00:00");
    EXPECT_EQ(r->getValue(1, 0).toString(), "2024-05-02 00:00:00");
    // Integers through the same statement still work as before.
    auto ints = conn->prepare("UNWIND $list AS x RETURN x + 1 ORDER BY x");
    ASSERT_TRUE(ints->isSuccess()) << ints->getErrorMessage();
    auto ri = conn->execute(ints.get(), {{"list", Value::nested(LogicalType::list(TypeID::INT64), {Value(int64_t{2}), Value(int64_t{1})})}});
    ASSERT_TRUE(ri->isSuccess()) << ri->getErrorMessage();
    ASSERT_EQ(ri->getNumRows(), 2u);
    EXPECT_EQ(ri->getValue(0, 0).toString(), "2");
}
