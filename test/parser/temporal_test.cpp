// Temporal syntax: guide/10 (TD, TT, TQ, TP, TU, TA) and guide/01 (temporal table functions).
#include "parser_test_util.h"

namespace creekdb::parser::test {
namespace {

const MatchClause& firstMatch(const QueryStatement& q) {
    return q.parts.at(0).clauses.at(0)->as<MatchClause>();
}

const RecursiveSpec& firstRecursive(const QueryStatement& q) {
    return *firstMatch(q).patterns.at(0).rels.at(0).recursive;
}

// guide/10 section 1 (TD-01..TD-09), guide/07 CY-T4.
TEST(TemporalTest, TemporalDdl) {
    EXPECT_EQ(canon("CREATE REL TABLE Transfer(FROM Account TO Account, amount DOUBLE, ts TIMESTAMP, EVENT TIME (ts))"),
              "CREATE REL TABLE Transfer (FROM Account TO Account, amount DOUBLE, ts TIMESTAMP, EVENT TIME (ts))");
    EXPECT_EQ(canon("CREATE NODE TABLE Login(id INT64, at DATE, PRIMARY KEY (id), EVENT TIME (at))"),
              "CREATE NODE TABLE Login (id INT64, at DATE, PRIMARY KEY (id), EVENT TIME (at))");
    EXPECT_EQ(canon("CREATE NODE TABLE Person(name STRING, vf TIMESTAMP, vt TIMESTAMP, "
                    "PRIMARY KEY (name) WITHOUT OVERLAPS, VALID TIME (vf, vt))"),
              "CREATE NODE TABLE Person (name STRING, vf TIMESTAMP, vt TIMESTAMP, "
              "PRIMARY KEY (name) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    EXPECT_EQ(canon("CREATE NODE TABLE Account(id INT64 PRIMARY KEY, balance DOUBLE) WITH SYSTEM VERSIONING"),
              "CREATE NODE TABLE Account (id INT64, balance DOUBLE, PRIMARY KEY (id)) WITH SYSTEM VERSIONING");
    EXPECT_EQ(canon("CREATE NODE TABLE A(id INT64, vf DATE, vt DATE, p PERIOD(DATE), PRIMARY KEY (id), VALID TIME (vf, vt)) "
                    "WITH SYSTEM VERSIONING HISTORY RETENTION INTERVAL('90 days')"),
              "CREATE NODE TABLE A (id INT64, vf DATE, vt DATE, p PERIOD(DATE), PRIMARY KEY (id), VALID TIME (vf, vt)) "
              "WITH SYSTEM VERSIONING HISTORY RETENTION INTERVAL('90 days')");
    EXPECT_EQ(canon("CREATE REL TABLE Knows(FROM Person TO Person, vf TIMESTAMP, vt TIMESTAMP, VALID TIME (vf, vt)) "
                    "WITH SYSTEM VERSIONING"),
              "CREATE REL TABLE Knows (FROM Person TO Person, vf TIMESTAMP, vt TIMESTAMP, VALID TIME (vf, vt)) "
              "WITH SYSTEM VERSIONING");
    auto s = first<CreateNodeTableStatement>("CREATE NODE TABLE P(n STRING, f INT64, t INT64, "
                                             "PRIMARY KEY (n) WITHOUT OVERLAPS, VALID TIME (f, t)) WITH SYSTEM VERSIONING");
    EXPECT_EQ(s->primaryKey, "n");
    EXPECT_TRUE(s->temporal.withoutOverlaps);
    EXPECT_EQ(s->temporal.validFromColumn, "f");
    EXPECT_EQ(s->temporal.validToColumn, "t");
    EXPECT_TRUE(s->temporal.systemVersioning);
    EXPECT_EQ(s->temporal.historyRetention, nullptr);
    EXPECT_TRUE(s->temporal.eventTimeColumn.empty());
    auto r = first<CreateRelTableStatement>("CREATE REL TABLE T(FROM A TO A, ts INT64, EVENT TIME (ts))");
    EXPECT_EQ(r->temporal.eventTimeColumn, "ts");
    // A column may still be called `event` or `valid`.
    EXPECT_EQ(canon("CREATE NODE TABLE E(event STRING, valid BOOL, id INT64 PRIMARY KEY)"),
              "CREATE NODE TABLE E (event STRING, valid BOOL, id INT64, PRIMARY KEY (id))");
    EXPECT_NE(parseError("CREATE REL TABLE T(FROM A TO A, EVENT TIME (a), EVENT TIME (b))").find("given twice"),
              std::string::npos);
}

TEST(TemporalTest, AlterTemporal) {
    EXPECT_EQ(canon("ALTER TABLE Transfer ADD EVENT TIME (ts)"), "ALTER TABLE Transfer ADD EVENT TIME (ts)");
    EXPECT_EQ(canon("ALTER TABLE Person ADD VALID TIME (vf, vt)"), "ALTER TABLE Person ADD VALID TIME (vf, vt)");
    EXPECT_EQ(canon("ALTER TABLE Account ADD SYSTEM VERSIONING"), "ALTER TABLE Account ADD SYSTEM VERSIONING");
    EXPECT_EQ(canon("ALTER TABLE Transfer DROP EVENT TIME"), "ALTER TABLE Transfer DROP EVENT TIME");
    EXPECT_EQ(canon("ALTER TABLE Person DROP VALID TIME"), "ALTER TABLE Person DROP VALID TIME");
    EXPECT_EQ(canon("ALTER TABLE Account DROP SYSTEM VERSIONING"), "ALTER TABLE Account DROP SYSTEM VERSIONING");
    EXPECT_EQ(canon("ALTER TABLE Account SET HISTORY RETENTION INTERVAL('90 days')"),
              "ALTER TABLE Account SET HISTORY RETENTION INTERVAL('90 days')");
    auto s = first<AlterTableStatement>("ALTER TABLE P ADD VALID TIME (a, b)");
    EXPECT_EQ(s->action, AlterAction::ADD_VALID_TIME);
    EXPECT_EQ(s->columns, (std::vector<std::string>{"a", "b"}));
    // Ordinary columns called `event` still work.
    EXPECT_EQ(first<AlterTableStatement>("ALTER TABLE P DROP event")->action, AlterAction::DROP_COLUMN);
    EXPECT_EQ(first<AlterTableStatement>("ALTER TABLE P ADD event STRING")->action, AlterAction::ADD_COLUMN);
}

// guide/10 section 3 (TQ-01..TQ-10), guide/07 CY-T5.
TEST(TemporalTest, TimeQualifiers) {
    EXPECT_EQ(canon("MATCH (a:Person {name:'Alice'})-[:Knows]->(b) AT VALID TIME t RETURN b.name"),
              "MATCH (a:Person {name: 'Alice'})-[:Knows]->(b) AT VALID TIME t RETURN b.name");
    EXPECT_EQ(canon("MATCH (a)-[k:Knows]->(b) WHERE a.x = 1 AT VALID TIME $t RETURN b"),
              "MATCH (a)-[k:Knows]->(b) AT VALID TIME $t WHERE (a.x = 1) RETURN b");
    EXPECT_EQ(canon("MATCH (a) AS OF SYSTEM TIME TIMESTAMP '2026-05-02' RETURN a"),
              "MATCH (a) AS OF SYSTEM TIME TIMESTAMP '2026-05-02' RETURN a");
    EXPECT_EQ(canon("MATCH (a) FOR TT AS OF 5 RETURN a"), "MATCH (a) FOR TT AS OF 5 RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[k]->(b) AT VALID TIME t1 AS OF SYSTEM TIME t2 RETURN b"),
              "MATCH (a)-[k]->(b) AT VALID TIME t1 AS OF SYSTEM TIME t2 RETURN b");
    EXPECT_EQ(canon("MATCH (a) DURING VALID TIME PERIOD(1, 5) RETURN a, VALID_PERIOD(a)"),
              "MATCH (a) DURING VALID TIME PERIOD(1, 5) RETURN a, VALID_PERIOD(a)");
    EXPECT_EQ(canon("MATCH (a) THROUGHOUT VALID TIME PERIOD(1, 5) RETURN a"),
              "MATCH (a) THROUGHOUT VALID TIME PERIOD(1, 5) RETURN a");
    EXPECT_EQ(canon("MATCH (a) FOR SYSTEM TIME FROM 1 TO 5 RETURN a"), "MATCH (a) FOR SYSTEM TIME FROM 1 TO 5 RETURN a");
    EXPECT_EQ(canon("MATCH (a) FOR SYSTEM_TIME BETWEEN 1 AND 5 RETURN a"),
              "MATCH (a) FOR SYSTEM TIME BETWEEN 1 AND 5 RETURN a");
    EXPECT_EQ(canon("MATCH (a) FOR TT FROM $a TO $b RETURN a"), "MATCH (a) FOR TT FROM $a TO $b RETURN a");
    EXPECT_EQ(canon("MATCH (a) FOR SYSTEM TIME AS OF 3 RETURN a"), "MATCH (a) AS OF SYSTEM TIME 3 RETURN a");
    EXPECT_EQ(canon("MATCH (n:Account) FOR ALL VERSIONS RETURN n.balance, VALID_PERIOD(n)"),
              "MATCH (n:Account) FOR ALL VERSIONS RETURN n.balance, VALID_PERIOD(n)");
    EXPECT_EQ(canon("MATCH (a)-[e]->(b) HINT a JOIN (e JOIN b) AT VALID TIME 3 RETURN a"),
              "MATCH (a)-[e]->(b) AT VALID TIME 3 HINT (a JOIN (e JOIN b)) RETURN a");
    EXPECT_EQ(canon("OPTIONAL MATCH (a) AT VALID TIME 3 RETURN a"), "OPTIONAL MATCH (a) AT VALID TIME 3 RETURN a");

    // The bounds of BETWEEN stop before AND.
    EXPECT_NE(parseError("MATCH (a) FOR SYSTEM TIME BETWEEN 1 AND 5 AND x RETURN a").find("expected RETURN"),
              std::string::npos);
    auto between = first<QueryStatement>("MATCH (a) FOR SYSTEM TIME BETWEEN 1 AND 5 WHERE a.y RETURN a");
    const auto& qual = firstMatch(*between).temporal.at(0);
    EXPECT_EQ(qual.kind, TemporalQualifierKind::SYSTEM_TIME_BETWEEN);
    EXPECT_EQ(toString(*qual.first), "1");
    EXPECT_EQ(toString(*qual.second), "5");
    EXPECT_FALSE(qual.aeongSyntax);
    auto tt = first<QueryStatement>("MATCH (a) FOR TT AS OF 7 RETURN a");
    EXPECT_TRUE(firstMatch(*tt).temporal.at(0).aeongSyntax);
    EXPECT_EQ(firstMatch(*tt).temporal.at(0).kind, TemporalQualifierKind::AS_OF_SYSTEM_TIME);
}

TEST(TemporalTest, QueryLevelQualifiersAndSnapshotSequences) {
    EXPECT_EQ(canon("AT VALID TIME 5 MATCH (a)-[:Knows]->(b) RETURN b.name"),
              "AT VALID TIME 5 MATCH (a)-[:Knows]->(b) RETURN b.name");
    EXPECT_EQ(canon("AT VALID TIME $t1 AS OF SYSTEM TIME $t2 MATCH (a) RETURN a"),
              "AT VALID TIME $t1 AS OF SYSTEM TIME $t2 MATCH (a) RETURN a");
    auto q = first<QueryStatement>("AT VALID TIME 5 MATCH (a) RETURN a UNION AS OF SYSTEM TIME 3 MATCH (a) RETURN a");
    ASSERT_EQ(q->parts.size(), 2u);
    EXPECT_EQ(q->parts[0].temporal.at(0).kind, TemporalQualifierKind::AT_VALID_TIME);
    EXPECT_EQ(q->parts[1].temporal.at(0).kind, TemporalQualifierKind::AS_OF_SYSTEM_TIME);
    // TQ-10: a snapshot sequence is ordinary syntax.
    EXPECT_EQ(canon("UNWIND $times AS t MATCH (a)-[:Knows]->(b) AT VALID TIME t RETURN t, count(*)"),
              "UNWIND $times AS t MATCH (a)-[:Knows]->(b) AT VALID TIME t RETURN t, count(*)");
    EXPECT_EQ(canon("CALL valid_time = 5"), "CALL valid_time = 5");
}

TEST(TemporalTest, Sequenced) {
    EXPECT_EQ(canon("SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*)"),
              "SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*)");
    EXPECT_EQ(canon("SEQUENCED MATCH (a)-[k]->(b) RETURN a.name, b.name"),
              "SEQUENCED MATCH (a)-[k]->(b) RETURN a.name, b.name");
    EXPECT_EQ(canon("SEQUENCED UNCOALESCED DURING PERIOD($a, $b) MATCH (a) RETURN a"),
              "SEQUENCED UNCOALESCED DURING PERIOD($a, $b) MATCH (a) RETURN a");
    auto q = first<QueryStatement>("SEQUENCED UNCOALESCED MATCH (a) RETURN a");
    ASSERT_NE(q->parts[0].sequenced, nullptr);
    EXPECT_TRUE(q->parts[0].sequenced->uncoalesced);
    EXPECT_EQ(q->parts[0].sequenced->during, nullptr);
    // DURING VALID TIME after SEQUENCED is a time qualifier, not the SEQUENCED period.
    auto d = first<QueryStatement>("SEQUENCED DURING VALID TIME PERIOD(0, 5) MATCH (a) RETURN a");
    EXPECT_EQ(d->parts[0].sequenced->during, nullptr);
    EXPECT_EQ(d->parts[0].temporal.at(0).kind, TemporalQualifierKind::DURING_VALID_TIME);
}

// guide/10 section 2 (TT) and TQ-06, TQ-13, TA-01, TA-02, TA-07.
TEST(TemporalTest, PeriodExpressionsAndFunctions) {
    EXPECT_EQ(canon("RETURN PERIOD(TIMESTAMP '2026-01-01', TIMESTAMP '2026-02-01')"),
              "RETURN PERIOD(TIMESTAMP '2026-01-01', TIMESTAMP '2026-02-01')");
    EXPECT_EQ(canon("MATCH (a)-[r1]->(b)-[r2]->(c) WHERE VALID_PERIOD(r1) PRECEDES VALID_PERIOD(r2) RETURN c"),
              "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE (VALID_PERIOD(r1) PRECEDES VALID_PERIOD(r2)) RETURN c");
    EXPECT_EQ(canon("MATCH (e1:E), (e2:E) WHERE abs(e1.ts - e2.ts) <= INTERVAL('5 minutes') RETURN e1"),
              "MATCH (e1:E), (e2:E) WHERE (abs((e1.ts - e2.ts)) <= INTERVAL('5 minutes')) RETURN e1");
    EXPECT_EQ(canon("MATCH ()-[e:T]->() RETURN TIME_BUCKET(INTERVAL('1 hour'), e.ts) AS h, count(*)"),
              "MATCH ()-[e:T]->() RETURN TIME_BUCKET(INTERVAL('1 hour'), e.ts) AS h, count(*)");
    EXPECT_EQ(canon("MATCH ()-[e:T]->() UNWIND HOP_WINDOWS(e.ts, INTERVAL('1 hour'), INTERVAL('10 minutes')) AS w "
                    "RETURN w, sum(e.amount)"),
              "MATCH ()-[e:T]->() UNWIND HOP_WINDOWS(e.ts, INTERVAL('1 hour'), INTERVAL('10 minutes')) AS w "
              "RETURN w, sum(e.amount)");
    EXPECT_EQ(canon("MATCH (n:A) RETURN PROPERTY_SERIES(n.balance, from, to, step), VALUE_AT(n.balance, 5), "
                    "HISTORY(n), COALESCE_PERIODS(VALID_PERIOD(n))"),
              "MATCH (n:A) RETURN PROPERTY_SERIES(n.balance, from, to, step), VALUE_AT(n.balance, 5), "
              "HISTORY(n), COALESCE_PERIODS(VALID_PERIOD(n))");
    EXPECT_EQ(canon("MATCH (a), (b) WHERE TEMPORAL_REACHABLE(a, b, 0, 10) RETURN b"),
              "MATCH (a), (b) WHERE TEMPORAL_REACHABLE(a, b, 0, 10) RETURN b");
    EXPECT_EQ(canon("RETURN p OVERLAPS q, p CONTAINS 3, p IMMEDIATELY PRECEDES q, MEETS(p, q)"),
              "RETURN (p OVERLAPS q), (p CONTAINS 3), (p IMMEDIATELY PRECEDES q), MEETS(p, q)");
    // A temporal qualifier after an expression is not the Allen DURING.
    EXPECT_EQ(canon("MATCH (a)-[r]->(b) AT VALID TIME t DURING VALID TIME p RETURN r"),
              "MATCH (a)-[r]->(b) AT VALID TIME t DURING VALID TIME p RETURN r");
    EXPECT_EQ(canon("MATCH (a)-[r1]->(b)-[r2]->(c) WHERE VALID_PERIOD(r1) BEFORE VALID_PERIOD(r2) RETURN c"),
              "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE ALLEN_BEFORE(VALID_PERIOD(r1), VALID_PERIOD(r2)) RETURN c");
    EXPECT_EQ(canon("CALL TEMPORAL_DIFF(['Person'], ['Knows'], 2, 7) RETURN *"),
              "CALL TEMPORAL_DIFF(['Person'], ['Knows'], 2, 7) RETURN *");
    EXPECT_EQ(canon("CALL CHANGES('Account', $t1, $t2) RETURN *"), "CALL CHANGES('Account', $t1, $t2) RETURN *");
    EXPECT_EQ(canon("CALL SHOW_TEMPORAL_TABLES() RETURN *"), "CALL SHOW_TEMPORAL_TABLES() RETURN *");
}

// guide/10 section 4 (TP-01..TP-07), guide/07 CY-T3.
TEST(TemporalTest, TemporalPaths) {
    EXPECT_EQ(canon("MATCH (a)-[e:Transfer* TEMPORAL FROM $t0 1..4]->(b) RETURN b"),
              "MATCH (a)-[e:Transfer* TEMPORAL FROM $t0 1..4]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e:Transfer* TEMPORAL EARLIEST FROM $t0 1..4]->(b) RETURN b"),
              "MATCH (a)-[e:Transfer* TEMPORAL EARLIEST FROM $t0 1..4]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TEMPORAL FROM $t0 DEADLINE $d WAIT $δ NONSTRICT 1..3]->(b) RETURN b"),
              "MATCH (a)-[e* TEMPORAL FROM $t0 DEADLINE $d WAIT $δ NONSTRICT 1..3]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)<-[e* TEMPORAL FROM 9 WITHIN 5 1..2]-(b) RETURN b"),
              "MATCH (a)<-[e* TEMPORAL FROM 9 WITHIN 5 1..2]-(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TEMPORAL LATEST BY $d]->(b) RETURN b"),
              "MATCH (a)-[e* TEMPORAL LATEST BY $d]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TEMPORAL FASTEST FROM 0]->(b) RETURN b"),
              "MATCH (a)-[e* TEMPORAL FASTEST FROM 0]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TEMPORAL SHORTEST FROM 0]->(b) RETURN b"),
              "MATCH (a)-[e* TEMPORAL SHORTEST FROM 0]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TEMPORAL WSHORTEST(cost) FROM 0]->(b) RETURN b"),
              "MATCH (a)-[e* TEMPORAL WSHORTEST(cost) FROM 0]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TEMPORAL INTERVAL FROM 0]->(b) RETURN b"),
              "MATCH (a)-[e* TEMPORAL INTERVAL FROM 0]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TEMPORAL INTERVAL DURATION travel FROM 0]->(b) RETURN b"),
              "MATCH (a)-[e* TEMPORAL INTERVAL DURATION travel FROM 0]->(b) RETURN b");
    // Combined with TRAIL / ACYCLIC, a recursive filter and a property map, in any order.
    EXPECT_EQ(canon("MATCH (a)-[e:T* 1..4 TRAIL TEMPORAL EARLIEST FROM $t0 (r, n | WHERE r.amount > 10) "
                    "{currency: 'EUR'}]->(b) RETURN b"),
              "MATCH (a)-[e:T* TRAIL TEMPORAL EARLIEST FROM $t0 1..4 (r, n | WHERE (r.amount > 10)) "
              "{currency: 'EUR'}]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TEMPORAL FROM TIMESTAMP '2026-01-01' ACYCLIC]->(b) RETURN b"),
              "MATCH (a)-[e* ACYCLIC TEMPORAL FROM TIMESTAMP '2026-01-01']->(b) RETURN b");

    auto q = first<QueryStatement>("MATCH (a)-[e:T* ACYCLIC TEMPORAL WSHORTEST(w) FROM $t0 DEADLINE $t0 + 10 2..3]->(b) "
                                   "RETURN b");
    const RecursiveSpec& r = firstRecursive(*q);
    EXPECT_EQ(r.kind, RecursiveKind::VARIABLE_LENGTH);
    EXPECT_EQ(r.semantic, PathSemantic::ACYCLIC);
    EXPECT_EQ(r.lowerBound, 2u);
    EXPECT_EQ(r.upperBound, 3u);
    ASSERT_NE(r.temporal, nullptr);
    EXPECT_EQ(r.temporal->mode, TemporalPathMode::WSHORTEST);
    EXPECT_EQ(r.temporal->weightProperty, "w");
    EXPECT_EQ(toString(*r.temporal->from), "$t0");
    EXPECT_EQ(toString(*r.temporal->deadline), "($t0 + 10)");
    EXPECT_EQ(r.temporal->wait, nullptr);
    EXPECT_FALSE(r.temporal->nonStrict);

    auto latest = first<QueryStatement>("MATCH (a)-[e* TEMPORAL LATEST BY 7]->(b) RETURN b");
    EXPECT_EQ(firstRecursive(*latest).temporal->mode, TemporalPathMode::LATEST);
    EXPECT_EQ(toString(*firstRecursive(*latest).temporal->by), "7");
    // Without TEMPORAL, FROM is not part of a relationship pattern.
    EXPECT_NE(parseError("MATCH (a)-[e* FROM 1]->(b) RETURN b").find("expected ']'"), std::string::npos);
    EXPECT_NE(parseError("MATCH (a)-[e* TEMPORAL FROM 1 FROM 2]->(b) RETURN b").find("FROM is given twice"),
              std::string::npos);
}

// guide/10 section 5 (TU-01..TU-03), guide/07 CY-T6.
TEST(TemporalTest, TemporalUpdates) {
    EXPECT_EQ(canon("CREATE (:Account {id: 1, balance: 100}) VALID FROM 0"),
              "CREATE (:Account {id: 1, balance: 100}) VALID FROM 0");
    EXPECT_EQ(canon("CREATE (:Account {id: 2}) VALID FROM 0 TO 10"), "CREATE (:Account {id: 2}) VALID FROM 0 TO 10");
    EXPECT_EQ(canon("MATCH (a:Account {id: 1}) SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20"),
              "MATCH (a:Account {id: 1}) SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    EXPECT_EQ(canon("MATCH (a:Account {id: 1}) DELETE a FOR PORTION OF VALID TIME FROM 5 TO 12"),
              "MATCH (a:Account {id: 1}) DELETE a FOR PORTION OF VALID TIME FROM 5 TO 12");
    auto q = first<QueryStatement>("MATCH (a) SET a.x = 1, a.y = 2 FOR PORTION OF VALID TIME FROM $f TO $t RETURN a");
    const auto& set = q->parts[0].clauses[1]->as<SetClause>();
    EXPECT_EQ(set.items.size(), 2u);
    ASSERT_NE(set.portion, nullptr);
    EXPECT_EQ(toString(*set.portion->from), "$f");
    EXPECT_EQ(toString(*set.portion->to), "$t");
    auto c = first<QueryStatement>("CREATE (a:A) VALID FROM 3");
    EXPECT_EQ(toString(*c->parts[0].clauses[0]->as<CreateClause>().validFrom), "3");
}

// guide/01: every Cypher example of the query catalogue.
TEST(TemporalTest, Guide01Examples) {
    const char* examples[] = {
        "CALL PROJECT_TEMPORAL_GRAPH('TG', ['Account'], ['Transfer'], 'ts');",
        "CALL T_REACH('TG',\n"
        "     seeds := [{v: 17, t0: 1000, deadline: 1500},\n"
        "               {v: 17, t0: 2000, deadline: 2500},    // same vertex, another time\n"
        "               {v: 42, t0: 1000, deadline: 1500}],\n"
        "     mode := 'DEADLINE')\n"
        "RETURN q, node.id, arrival, hops;",
        "CALL T_KHOP('TG', seeds := $seeds, k := 2, mode := 'FWD', dir := 'OUT') RETURN q, node, arrival, hops;",
        "CALL T_REACH('TG', seeds := $seeds, mode := 'DEADLINE', dir := 'OUT') RETURN q, node, arrival, hops;",
        "CALL T_REACH_WAIT('TG', seeds := $seeds, delta := 3, dir := 'OUT') RETURN q, node, arrival, hops;",
        "CALL T_CYCLE('TG', seeds := $seeds, k := 4) RETURN q, return_time, hops;",
        "CALL T_SAMPLE_RECENT('TG', seeds := $seeds, fanouts := [2, 2], dir := 'IN') "
        "RETURN q, layer, node, tau, nbr, t, rel;",
        "CALL T_WALK('TG', seeds := $seeds, length := 3, rng_seed := 42) RETURN q, step, node, t, rel;",
        "CALL T_REACH_SERIES('TG', v := 0, times := [0, 3], window := 5) RETURN q, count;",
        "CALL T_COUNT_PATHS('TG', seeds := $seeds, k := 3, mode := 'FWD') RETURN q, node, count;",
        "CALL T_TRIANGLES('TG', seeds := $seeds, delta := 10) RETURN q, b, c, t1, t2, t3;",
        "CALL T_ASOF('TG', seeds := $seeds, window := 5, dir := 'IN') RETURN q, nbr, t, rel;",
        "CALL T_REACH('TG', seeds := 'seeds.parquet', mode := 'FWD') RETURN q, node, arrival;",
    };
    for (const char* text : examples) {
        SCOPED_TRACE(text);
        auto statements = parse(text);
        ASSERT_EQ(statements.size(), 1u);
        EXPECT_EQ(statements[0]->kind, StatementKind::QUERY);
        canon(text);
    }
    auto q = first<QueryStatement>(examples[1]);
    const auto& call = q->parts[0].clauses[0]->as<CallClause>();
    EXPECT_EQ(call.function->name, "T_REACH");
    EXPECT_EQ(call.function->argNames, (std::vector<std::string>{"", "seeds", "mode"}));
    EXPECT_EQ(call.function->args[1]->as<ListExpr>().elements.size(), 3u);
}

} // namespace
} // namespace creekdb::parser::test
