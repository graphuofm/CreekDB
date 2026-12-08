#include "parser_test_util.h"

namespace creekdb::parser::test {
namespace {

TEST(QueryTest, MatchReturn) {
    EXPECT_EQ(canon("match (a:person) where a.age > 30 return a.name"),
              "MATCH (a:person) WHERE (a.age > 30) RETURN a.name");
    EXPECT_EQ(canon("MATCH (a) RETURN *"), "MATCH (a) RETURN *");
    EXPECT_EQ(canon("MATCH (a), (b) RETURN DISTINCT a, b.x AS y"),
              "MATCH (a), (b) RETURN DISTINCT a, b.x AS y");
    EXPECT_EQ(canon("OPTIONAL MATCH (a)-[e]->(b) RETURN *, e"), "OPTIONAL MATCH (a)-[e]->(b) RETURN *, e");
    EXPECT_EQ(canon("RETURN 1 + 1"), "RETURN (1 + 1)");
    auto q = first<QueryStatement>("MATCH (a:person {ID: 0}) RETURN a.fName AS name");
    ASSERT_EQ(q->parts.size(), 1u);
    const auto& clauses = q->parts[0].clauses;
    ASSERT_EQ(clauses.size(), 2u);
    const auto& m = clauses[0]->as<MatchClause>();
    EXPECT_FALSE(m.optional);
    ASSERT_EQ(m.patterns.size(), 1u);
    EXPECT_EQ(m.patterns[0].nodes[0].variable, "a");
    EXPECT_EQ(m.patterns[0].nodes[0].labels, (std::vector<std::string>{"person"}));
    ASSERT_EQ(m.patterns[0].nodes[0].properties.size(), 1u);
    EXPECT_EQ(m.patterns[0].nodes[0].properties[0].key, "ID");
    const auto& ret = clauses[1]->as<ReturnClause>();
    EXPECT_EQ(ret.body.items[0].alias, "name");
    EXPECT_EQ(ret.body.items[0].text, "a.fName");
    EXPECT_EQ(ret.pos.column, 26u);
    EXPECT_EQ(q->text, "MATCH (a:person {ID: 0}) RETURN a.fName AS name");
}

TEST(QueryTest, WithOrderSkipLimit) {
    EXPECT_EQ(canon("MATCH (a) WITH a, count(*) AS c WHERE c > 1 RETURN a ORDER BY c DESC, a.x SKIP 1 LIMIT $n"),
              "MATCH (a) WITH a, count(*) AS c WHERE (c > 1) RETURN a ORDER BY c DESC, a.x SKIP 1 LIMIT $n");
    EXPECT_EQ(canon("MATCH (a) WITH * ORDER BY a.x ASCENDING LIMIT 10 RETURN a"),
              "MATCH (a) WITH * ORDER BY a.x LIMIT 10 RETURN a");
    EXPECT_EQ(canon("UNWIND [1, 2] AS x RETURN x ORDER BY x DESCENDING"),
              "UNWIND [1, 2] AS x RETURN x ORDER BY x DESC");
    EXPECT_NE(parseError("UNWIND [1,2] AS x RETURN x LIMIT 1 SKIP 1").find("expected ';'"), std::string::npos);
}

TEST(QueryTest, QuantifiedPathPatterns) {
    EXPECT_EQ(canon("MATCH ((a:P)-[r:R]->(b:P) WHERE r.w > 0){1,3} RETURN a"), "MATCH ()((a:P)-[r:R]->(b:P) WHERE (r.w > 0)){1,3}() RETURN a");
    EXPECT_EQ(canon("MATCH (x)((a)-[r]->(b)){2}(y) RETURN x"), "MATCH (x)((a)-[r]->(b)){2}(y) RETURN x");
    EXPECT_EQ(canon("MATCH (x)((a)-->(b))+ RETURN x"), "MATCH (x)((a)-->(b)){1,}() RETURN x");
    EXPECT_EQ(canon("MATCH p = ((a)<--(b))* RETURN p"), "MATCH p = ()((a)<--(b)){0,}() RETURN p");
    EXPECT_EQ(canon("MATCH ((a)--(b)){,3} RETURN a"), "MATCH ()((a)--(b)){0,3}() RETURN a");
    EXPECT_EQ(canon("MATCH ((a)-->(b)){2,} RETURN a"), "MATCH ()((a)-->(b)){2,}() RETURN a");
    EXPECT_EQ(canon("MATCH (x)-[s]->()((a)-->(b)){1,2}-[t]->(y) RETURN x"), "MATCH (x)-[s]->()((a)-->(b)){1,2}()-[t]->(y) RETURN x");
    EXPECT_NE(parseError("MATCH ((a)-->(b)) RETURN a").find("a quantifier"), std::string::npos);
    EXPECT_NE(parseError("MATCH ((a)-->(b)-->(c)){2} RETURN a").find("one single-hop relationship"), std::string::npos);
    EXPECT_NE(parseError("MATCH ((a)-[*1..2]->(b)){2} RETURN a").find("one single-hop relationship"), std::string::npos);
    EXPECT_NE(parseError("MATCH ((a)){2} RETURN a").find("one single-hop relationship"), std::string::npos);
    // A bracket around a pattern in an expression is what it was.
    EXPECT_EQ(canon("MATCH (a), (b) WHERE ((a)-->(b)) RETURN a"), "MATCH (a), (b) WHERE (a)-->(b) RETURN a");
}

TEST(QueryTest, CallSubquery) {
    EXPECT_EQ(canon("MATCH (a) CALL (a) { MATCH (a)-->(b) RETURN b } RETURN a, b"), "MATCH (a) CALL (a) { MATCH (a)-->(b) RETURN b } RETURN a, b");
    EXPECT_EQ(canon("CALL { CREATE (a) } IN TRANSACTIONS OF 10 ROWS"), "CALL { CREATE (a) } IN TRANSACTIONS OF 10 ROWS");
    EXPECT_EQ(canon("CALL (*) { RETURN 1 AS x } IN TRANSACTIONS"), "CALL (*) { RETURN 1 AS x } IN TRANSACTIONS");
    EXPECT_EQ(canon("CALL () { RETURN 1 AS x }"), "CALL { RETURN 1 AS x }");
    EXPECT_EQ(canon("CALL show_tables()"), "CALL show_tables()");
    EXPECT_NE(parseError("CALL { RETURN 1 AS x } IN TRANSACTIONS OF 10").find("expected ROW"), std::string::npos);
    EXPECT_NE(parseError("CALL (a, ) { RETURN 1 AS x }").find("a variable to import"), std::string::npos);
    EXPECT_NE(parseError("CALL { WITH q AS { RETURN 1 AS x } LOAD FROM q RETURN x }").find("CTE"), std::string::npos);
}

TEST(QueryTest, SetOperators) {
    EXPECT_EQ(canon("RETURN 1 AS a INTERSECT RETURN 2 AS a EXCEPT ALL RETURN 3 AS a UNION RETURN 4 AS a"),
              "RETURN 1 AS a INTERSECT RETURN 2 AS a EXCEPT ALL RETURN 3 AS a UNION RETURN 4 AS a");
    EXPECT_EQ(canon("RETURN 1 AS except"), "RETURN 1 AS except");
}

TEST(QueryTest, NamedWindows) {
    EXPECT_EQ(canon("RETURN rank() OVER w AS r WINDOW w AS (ORDER BY a), v AS (w ROWS 1 PRECEDING) ORDER BY r"),
              "RETURN rank() OVER w AS r WINDOW w AS (ORDER BY a), v AS (w ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) ORDER BY r");
    EXPECT_EQ(canon("RETURN rank() OVER (w ORDER BY a) AS r WINDOW w AS (PARTITION BY b)"),
              "RETURN rank() OVER (w ORDER BY a) AS r WINDOW w AS (PARTITION BY b)");
    EXPECT_EQ(canon("RETURN sum(a) OVER (ORDER BY a GROUPS 2 PRECEDING) AS r"),
              "RETURN sum(a) OVER (ORDER BY a GROUPS BETWEEN 2 PRECEDING AND CURRENT ROW) AS r");
    // The words stay names.
    EXPECT_EQ(canon("RETURN 1 AS window, 2 AS over, 3 AS groups"), "RETURN 1 AS window, 2 AS over, 3 AS groups");
    EXPECT_EQ(canon("RETURN sum(a) OVER (rows) AS r WINDOW rows AS ()"), "RETURN sum(a) OVER (rows) AS r WINDOW rows AS ()");
    EXPECT_EQ(canon("RETURN sum(a) OVER (rows 1 PRECEDING) AS r"), "RETURN sum(a) OVER (ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS r");
}

TEST(QueryTest, NullsFirstLast) {
    EXPECT_EQ(canon("RETURN 1 AS a ORDER BY a NULLS FIRST, a DESC NULLS LAST"), "RETURN 1 AS a ORDER BY a NULLS FIRST, a DESC NULLS LAST");
    EXPECT_EQ(canon("RETURN rank() OVER (ORDER BY a ASC NULLS FIRST) AS r"), "RETURN rank() OVER (ORDER BY a NULLS FIRST) AS r");
    EXPECT_EQ(canon("RETURN 1 AS nulls ORDER BY nulls"), "RETURN 1 AS nulls ORDER BY nulls");
    EXPECT_NE(parseError("RETURN 1 AS a ORDER BY a NULLS").find("expected"), std::string::npos);
}

TEST(QueryTest, LabelExpressions) {
    EXPECT_EQ(canon("MATCH (a:A&B) RETURN a"), "MATCH (a:(A&B)) RETURN a");
    EXPECT_EQ(canon("MATCH (a:!A) RETURN a"), "MATCH (a:!A) RETURN a");
    EXPECT_EQ(canon("MATCH (a:%) RETURN a"), "MATCH (a:%) RETURN a");
    EXPECT_EQ(canon("MATCH (a:(A|B)&!C {k: 1}) RETURN a"), "MATCH (a:((A|B)&!C) {k: 1}) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[r:!R*1..2]->(b) RETURN r"), "MATCH (a)-[r:!R* 1..2]->(b) RETURN r");
    auto list = first<QueryStatement>("MATCH (a:A|B:C) RETURN a");
    const auto& node = list->parts[0].clauses[0]->as<MatchClause>().patterns[0].nodes[0];
    EXPECT_EQ(node.labels, (std::vector<std::string>{"A", "B", "C"}));
    EXPECT_EQ(node.labelExpr, nullptr);
    EXPECT_NE(parseError("MATCH (a:A&) RETURN a").find("expected a label"), std::string::npos);
}

TEST(QueryTest, UnwindAndUnion) {
    EXPECT_EQ(canon("UNWIND [1, 2, 3] AS x WITH x WHERE x > 1 RETURN x"),
              "UNWIND [1, 2, 3] AS x WITH x WHERE (x > 1) RETURN x");
    EXPECT_EQ(canon("RETURN 1 AS a UNION RETURN 2 AS a UNION ALL RETURN 3 AS a"),
              "RETURN 1 AS a UNION RETURN 2 AS a UNION ALL RETURN 3 AS a");
    auto q = first<QueryStatement>("RETURN 1 UNION ALL RETURN 2 UNION RETURN 3");
    ASSERT_EQ(q->parts.size(), 3u);
    EXPECT_EQ(q->unionAll, (std::vector<bool>{true, false}));
}

TEST(QueryTest, Call) {
    EXPECT_EQ(canon("CALL show_tables() RETURN *"), "CALL show_tables() RETURN *");
    EXPECT_EQ(canon("CALL table_info('person')"), "CALL table_info('person')");
    EXPECT_EQ(canon("CALL show_connection('knows') yield `destination table name`, `source table name` as src return *"),
              "CALL show_connection('knows') YIELD `destination table name`, `source table name` AS src RETURN *");
    EXPECT_EQ(canon("call storage_info('person') where data_type = 'UINT64' with max(x) as m return m"),
              "CALL storage_info('person') WHERE (data_type = 'UINT64') WITH max(x) AS m RETURN m");
    EXPECT_EQ(canon("UNWIND [1] AS x CALL show_tables() RETURN *"), "UNWIND [1] AS x CALL show_tables() RETURN *");
    EXPECT_EQ(canon("CALL PROJECT_GRAPH('G', {'person': 'n.age > 35'}, ['knows'])"),
              "CALL PROJECT_GRAPH('G', {person: 'n.age > 35'}, ['knows'])");
    // guide/01: table functions with named arguments, one call = a batch of seeds.
    EXPECT_EQ(canon("CALL T_REACH('TG', seeds := [{v: 17, t0: 1000, deadline: 1500}], mode := 'DEADLINE') "
                    "RETURN q, node.id, arrival, hops"),
              "CALL T_REACH('TG', seeds := [{v: 17, t0: 1000, deadline: 1500}], mode := 'DEADLINE') "
              "RETURN q, node.id, arrival, hops");
}

TEST(QueryTest, ClauseOrder) {
    EXPECT_NE(parseError("RETURN a MATCH (a) RETURN a").find("RETURN can only be used at the end"),
              std::string::npos);
    EXPECT_NE(parseError("MATCH (a) WITH a;").find("a query ends with RETURN"), std::string::npos);
    EXPECT_NE(parseError("MATCH (a)").find("a query ends with RETURN"), std::string::npos);
    EXPECT_NE(parseError("CREATE (a:P) MATCH (b) RETURN b").find("put a WITH in between"),
              std::string::npos);
    EXPECT_EQ(canon("CREATE (a:P) WITH a MATCH (b) RETURN b"), "CREATE (a:P) WITH a MATCH (b) RETURN b");
    EXPECT_EQ(canon("FOREACH (x IN [1] | CREATE (a) FOREACH (y IN [x | 1] | SET a.b = y | 2))"),
              "FOREACH (x IN [1] | CREATE (a) FOREACH (y IN [(x | 1)] | SET a.b = (y | 2)))");
    EXPECT_NE(parseError("FOREACH (x IN [1] | MATCH (a))").find("cannot be used in FOREACH"), std::string::npos);
    EXPECT_NE(parseError("FOREACH (x IN [1] | )").find("an updating clause"), std::string::npos);
    EXPECT_EQ(canon("RETURN 1 AS foreach"), "RETURN 1 AS foreach");
}

TEST(QueryTest, NodeAndRelPatterns) {
    EXPECT_EQ(canon("MATCH (a:A:B {x: 1, y: 'z'}) RETURN a"), "MATCH (a:A:B {x: 1, y: 'z'}) RETURN a");
    EXPECT_EQ(canon("MATCH (a:A|B) RETURN a"), "MATCH (a:A:B) RETURN a");
    EXPECT_EQ(canon("MATCH ()-[]-() RETURN 1"), "MATCH ()--() RETURN 1");
    EXPECT_EQ(canon("MATCH (a)<--(b)-->(c)--(d) RETURN a"), "MATCH (a)<--(b)-->(c)--(d) RETURN a");
    EXPECT_EQ(canon("MATCH (a) - [e] -> (b) RETURN a"), "MATCH (a)-[e]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a) - - > (b) RETURN a"), "MATCH (a)-->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)<-[e:R1|:R2 {since: 2020}]-(b) RETURN e"),
              "MATCH (a)<-[e:R1|R2 {since: 2020}]-(b) RETURN e");
    EXPECT_EQ(canon("MATCH p = (a)-[:knows]->(b), q = (c) RETURN p"),
              "MATCH p = (a)-[:knows]->(b), q = (c) RETURN p");
    auto q = first<QueryStatement>("MATCH p = (a)<-[e:R]-(b)-[f]-(c) RETURN p");
    const auto& pe = q->parts[0].clauses[0]->as<MatchClause>().patterns[0];
    EXPECT_EQ(pe.pathVariable, "p");
    ASSERT_EQ(pe.rels.size(), 2u);
    ASSERT_EQ(pe.nodes.size(), 3u);
    EXPECT_EQ(pe.rels[0].direction, RelDirection::LEFT);
    EXPECT_EQ(pe.rels[0].types, (std::vector<std::string>{"R"}));
    EXPECT_EQ(pe.rels[1].direction, RelDirection::BOTH);
    EXPECT_EQ(pe.rels[1].recursive, nullptr);
    EXPECT_NE(parseError("MATCH (a)<-[e]->(b) RETURN a").find("both directions"), std::string::npos);
    EXPECT_NE(parseError("MATCH (n $param) RETURN n").find("expected ')'"), std::string::npos);
    EXPECT_NE(parseError("MATCH ()-[r:FOO $param]->() RETURN r").find("expected ']'"), std::string::npos);
}

TEST(QueryTest, VariableLengthPatterns) {
    EXPECT_EQ(canon("MATCH (a)-[e*]->(b) RETURN a"), "MATCH (a)-[e*]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e*2]->(b) RETURN a"), "MATCH (a)-[e* 2..2]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e:knows*1..3]->(b) RETURN a"), "MATCH (a)-[e:knows* 1..3]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e*..3]->(b) RETURN a"), "MATCH (a)-[e* ..3]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e*2..]->(b) RETURN a"), "MATCH (a)-[e* 2..]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e:meets*..]->(b) RETURN a"), "MATCH (a)-[e:meets*]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a:Artist)-[:WORKED_WITH*1..1 {year: 1988}]->(b) RETURN *"),
              "MATCH (a:Artist)-[:WORKED_WITH* 1..1 {year: 1988}]->(b) RETURN *");
    auto q = first<QueryStatement>("MATCH (a)-[e:R*..5]->(b) RETURN a");
    const auto& r = *q->parts[0].clauses[0]->as<MatchClause>().patterns[0].rels[0].recursive;
    EXPECT_EQ(r.kind, RecursiveKind::VARIABLE_LENGTH);
    EXPECT_FALSE(r.lowerBound.has_value());
    EXPECT_EQ(r.upperBound, 5u);
    EXPECT_NE(parseError("MATCH (a)-[:LIKES..]->(c) RETURN c").find("expected ']'"), std::string::npos);
    EXPECT_NE(parseError("MATCH (a)-[:LIKES*-2]->(c) RETURN c").find("expected ']'"), std::string::npos);
}

TEST(QueryTest, ShortestAndSemantics) {
    EXPECT_EQ(canon("MATCH (a)-[e* SHORTEST 1..30]->(b) RETURN a"), "MATCH (a)-[e* SHORTEST 1..30]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e* SHORTEST]-(b) RETURN a"), "MATCH (a)-[e* SHORTEST]-(b) RETURN a");
    EXPECT_EQ(canon("MATCH p = (a)-[* ALL SHORTEST 1..3 ]-(b) RETURN p"),
              "MATCH p = (a)-[* ALL SHORTEST 1..3]-(b) RETURN p");
    EXPECT_EQ(canon("MATCH (a)-[e* WSHORTEST(cost) ]->(b) RETURN cost(e)"),
              "MATCH (a)-[e* WSHORTEST(cost)]->(b) RETURN cost(e)");
    EXPECT_EQ(canon("MATCH (a)-[e* ALL WSHORTEST(cost)]->(b) RETURN b"),
              "MATCH (a)-[e* ALL WSHORTEST(cost)]->(b) RETURN b");
    EXPECT_EQ(canon("MATCH (a)-[e* TRAIL 1..3]->(b) RETURN a"), "MATCH (a)-[e* TRAIL 1..3]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e:knows* ACYCLIC 4..4]->(b) RETURN a"),
              "MATCH (a)-[e:knows* ACYCLIC 4..4]->(b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e* WALK 1..2]->(b) RETURN a"), "MATCH (a)-[e* WALK 1..2]->(b) RETURN a");
    auto q = first<QueryStatement>("MATCH (a)-[e:R* ALL WSHORTEST(w) TRAIL 2..4]->(b) RETURN a");
    const auto& r = *q->parts[0].clauses[0]->as<MatchClause>().patterns[0].rels[0].recursive;
    EXPECT_EQ(r.kind, RecursiveKind::ALL_WEIGHTED_SHORTEST);
    EXPECT_EQ(r.weightProperty, "w");
    EXPECT_EQ(r.semantic, PathSemantic::TRAIL);
    EXPECT_EQ(r.lowerBound, 2u);
    EXPECT_EQ(r.upperBound, 4u);
    EXPECT_NE(parseError("MATCH (a)-[e* 1..2 1..3]->(b) RETURN a").find("given twice"), std::string::npos);
}

TEST(QueryTest, RecursiveComprehension) {
    EXPECT_EQ(canon("MATCH (a)-[e:knows*1..2 (r, n | WHERE r.since < 2022 AND n.age > 45)]->(b) RETURN e"),
              "MATCH (a)-[e:knows* 1..2 (r, n | WHERE ((r.since < 2022) AND (n.age > 45)))]->(b) RETURN e");
    EXPECT_EQ(canon("MATCH (a)-[e*1..2 (r, n | WHERE r.d > 1 | {r.since}, {n.name, n.age})]->(b) RETURN e"),
              "MATCH (a)-[e* 1..2 (r, n | WHERE (r.d > 1) | {r.since}, {n.name, n.age})]->(b) RETURN e");
    EXPECT_EQ(canon("MATCH (a)-[e*2..2 (r, n | {r.date}, {})]-(b) RETURN e"),
              "MATCH (a)-[e* 2..2 (r, n | {r.date}, {})]-(b) RETURN e");
    EXPECT_EQ(canon("MATCH (a)-[e*1..2 (r, _ | WHERE r.x | {}, {})]->(b) RETURN e"),
              "MATCH (a)-[e* 1..2 (r, _ | WHERE r.x | {}, {})]->(b) RETURN e");
    auto q = first<QueryStatement>("MATCH (a)-[e*1..2 (r, n | WHERE n.x = 1 | {}, {n.y})]->(b) RETURN e");
    const auto& r = *q->parts[0].clauses[0]->as<MatchClause>().patterns[0].rels[0].recursive;
    EXPECT_EQ(r.relVariable, "r");
    EXPECT_EQ(r.nodeVariable, "n");
    ASSERT_NE(r.where, nullptr);
    EXPECT_TRUE(r.hasProjection);
    EXPECT_TRUE(r.relProjection.empty());
    EXPECT_EQ(r.nodeProjection.size(), 1u);
}

TEST(QueryTest, JoinHints) {
    EXPECT_EQ(canon("MATCH (a)-[e]->(b) WHERE a.x > 1 HINT (a JOIN e) JOIN b RETURN a"),
              "MATCH (a)-[e]->(b) WHERE (a.x > 1) HINT ((a JOIN e) JOIN b) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e]->(b) HINT a JOIN (e JOIN b) RETURN a"),
              "MATCH (a)-[e]->(b) HINT (a JOIN (e JOIN b)) RETURN a");
    EXPECT_EQ(canon("MATCH (a)-[e]->(b)-[e2]->(c), (a)-[e3]->(c) "
                    "HINT (((a JOIN e) JOIN b) MULTI_JOIN e2 MULTI_JOIN e3) JOIN c RETURN a"),
              "MATCH (a)-[e]->(b)-[e2]->(c), (a)-[e3]->(c) "
              "HINT ((((a JOIN e) JOIN b) MULTI_JOIN e2 MULTI_JOIN e3) JOIN c) RETURN a");
    auto q = first<QueryStatement>("MATCH (a)-[e]->(b) HINT (a JOIN e) MULTI_JOIN b MULTI_JOIN c RETURN a");
    const JoinHint& h = *q->parts[0].clauses[0]->as<MatchClause>().hint;
    EXPECT_TRUE(h.multiJoin);
    ASSERT_EQ(h.children.size(), 3u);
    EXPECT_FALSE(h.children[0]->multiJoin);
    EXPECT_EQ(h.children[2]->variable, "c");
}

TEST(QueryTest, LoadFrom) {
    EXPECT_EQ(canon("LOAD FROM 'a.csv' (header = true, delim = '|') WHERE id > 1 RETURN *"),
              "LOAD FROM 'a.csv' (header = true, delim = '|') WHERE (id > 1) RETURN *");
    EXPECT_EQ(canon("LOAD WITH HEADERS (a INT64[4], m MAP(STRING, MAP(STRING, INT16))) FROM \"x.csv\" RETURN *"),
              "LOAD WITH HEADERS (a INT64[4], m MAP(STRING, MAP(STRING, INT16))) FROM 'x.csv' RETURN *");
    EXPECT_EQ(canon("LOAD WITH HEADERS (aid INT64) FROM 'x.csv' MATCH (a:Forum) WHERE a.id = aid "
                    "CREATE (a)-[:R {}]->(a)"),
              "LOAD WITH HEADERS (aid INT64) FROM 'x.csv' MATCH (a:Forum) WHERE (a.id = aid) "
              "CREATE (a)-[:R]->(a)");
    EXPECT_EQ(canon("LOAD FROM $df RETURN *"), "LOAD FROM $df RETURN *");
    EXPECT_EQ(canon("LOAD FROM df RETURN *"), "LOAD FROM df RETURN *");
    EXPECT_EQ(canon("LOAD FROM uw.person RETURN *"), "LOAD FROM uw.person RETURN *");
    EXPECT_EQ(canon("LOAD FROM read_json('x.json') RETURN *"), "LOAD FROM read_json('x.json') RETURN *");
    EXPECT_EQ(canon("LOAD FROM ['a.csv', 'b.csv'] RETURN count(*)"), "LOAD FROM ['a.csv', 'b.csv'] RETURN count(*)");
}

TEST(QueryTest, CreateNodeTable) {
    EXPECT_EQ(canon("CREATE NODE TABLE Person(id INT64, name STRING, PRIMARY KEY (id))"),
              "CREATE NODE TABLE Person (id INT64, name STRING, PRIMARY KEY (id))");
    EXPECT_EQ(canon("create node table test(id serial primary key)"),
              "CREATE NODE TABLE test (id SERIAL, PRIMARY KEY (id))");
    EXPECT_EQ(canon("CREATE NODE TABLE IF NOT EXISTS t(id INT64 DEFAULT nextval('seq'), "
                    "s STRUCT(a INT64, b INT64[]) DEFAULT {a: 1, b: [2]}, d DECIMAL(10, 2), PRIMARY KEY(id))"),
              "CREATE NODE TABLE IF NOT EXISTS t (id INT64 DEFAULT nextval('seq'), "
              "s STRUCT(a INT64, b INT64[]) DEFAULT {a: 1, b: [2]}, d DECIMAL(10, 2), PRIMARY KEY (id))");
    EXPECT_EQ(canon("CREATE NODE TABLE t(id INT64 PRIMARY KEY, PRIMARY KEY(id))"),
              "CREATE NODE TABLE t (id INT64, PRIMARY KEY (id))");
    EXPECT_EQ(canon("CREATE NODE TABLE p1(col1 INT64,col2 INT64, PRIMARY KEY(col1))"),
              "CREATE NODE TABLE p1 (col1 INT64, col2 INT64, PRIMARY KEY (col1))");
    auto s = first<CreateNodeTableStatement>("CREATE NODE TABLE T(a STRING DEFAULT 'x' PRIMARY KEY, b UNION(x INT64, y STRING))");
    EXPECT_EQ(s->tableName, "T");
    EXPECT_EQ(s->primaryKey, "a");
    ASSERT_EQ(s->columns.size(), 2u);
    EXPECT_TRUE(s->columns[0].primaryKey);
    ASSERT_NE(s->columns[0].defaultValue, nullptr);
    EXPECT_EQ(s->columns[1].type.kind, TypeName::Kind::UNION);
    EXPECT_EQ(s->columns[1].type.fieldNames, (std::vector<std::string>{"x", "y"}));
    EXPECT_NE(parseError("CREATE NODE TABLE p(id INT64, prop STRING DEFAULT 'Alice')").find("primary key"),
              std::string::npos);
    EXPECT_NE(parseError("CREATE NODE TABLE p(id INT64 PRIMARY KEY, prop STRING PRIMARY KEY)")
                  .find("multiple primary keys"),
              std::string::npos);
    EXPECT_NE(parseError("CREATE NODE TABLE order(id INT64 PRIMARY KEY)").find("reserved word"), std::string::npos);
}

TEST(QueryTest, CreateRelTable) {
    EXPECT_EQ(canon("CREATE REL TABLE knows(FROM person TO person, since DATE, MANY_ONE)"),
              "CREATE REL TABLE knows (FROM person TO person, since DATE, MANY_ONE)");
    EXPECT_EQ(canon("create rel table test (FROM personA TO personA, FROM personA To personB, date DATE)"),
              "CREATE REL TABLE test (FROM personA TO personA, FROM personA TO personB, date DATE)");
    EXPECT_EQ(canon("CREATE REL TABLE GROUP IF NOT EXISTS likes (FROM a TO b, FROM b TO a, w DOUBLE DEFAULT 1.0)"),
              "CREATE REL TABLE GROUP IF NOT EXISTS likes (FROM a TO b, FROM b TO a, w DOUBLE DEFAULT 1.0)");
    auto s = first<CreateRelTableStatement>("CREATE REL TABLE r(FROM A TO B, ONE_ONE, x INT64)");
    ASSERT_EQ(s->connections.size(), 1u);
    EXPECT_EQ(s->connections[0].from, "A");
    EXPECT_EQ(s->connections[0].to, "B");
    EXPECT_EQ(s->multiplicity, "ONE_ONE");
    EXPECT_EQ(s->columns.size(), 1u);
    EXPECT_FALSE(s->group);
    EXPECT_NE(parseError("CREATE REL TABLE r(x INT64)").find("FROM <node table> TO"), std::string::npos);
    // Any single word is taken as the multiplicity; the binder rejects unknown ones.
    EXPECT_EQ(first<CreateRelTableStatement>("CREATE REL TABLE r(FROM A TO B, many_lot)")->multiplicity,
              "MANY_LOT");
    EXPECT_EQ(canon("create rel table s (FROM p TO o, MANY_ONE) WITH (storage_direction = 'fwd')"),
              "CREATE REL TABLE s (FROM p TO o, MANY_ONE) WITH (storage_direction = 'fwd')");
}

TEST(QueryTest, CreateTableAs) {
    EXPECT_EQ(canon("CREATE NODE TABLE Young AS MATCH (p:Person) WHERE p.age < 25 RETURN p.*"),
              "CREATE NODE TABLE Young AS MATCH (p:Person) WHERE (p.age < 25) RETURN p.*");
    EXPECT_EQ(canon("CREATE NODE TABLE IF NOT EXISTS P2 AS LOAD FROM 'v.csv' RETURN *"),
              "CREATE NODE TABLE IF NOT EXISTS P2 AS LOAD FROM 'v.csv' RETURN *");
    EXPECT_EQ(canon("CREATE REL TABLE K (FROM P TO P) AS MATCH (a:P)-[e:K2]->(b:P) RETURN a.id, b.id"),
              "CREATE REL TABLE K (FROM P TO P) AS MATCH (a:P)-[e:K2]->(b:P) RETURN a.id, b.id");
    auto s = first<CreateNodeTableStatement>("CREATE NODE TABLE T AS MATCH (a) RETURN a");
    ASSERT_NE(s->asQuery, nullptr);
    EXPECT_EQ(s->asQuery->text, "MATCH (a) RETURN a");
    EXPECT_EQ(s->asQuery->textOffset, 23u);
    EXPECT_TRUE(s->primaryKey.empty());
}

TEST(QueryTest, CopyFromAndTo) {
    EXPECT_EQ(canon("COPY person FROM 'p.csv' (HEADER=true, DELIM='|', null_strings=['', 'NA'])"),
              "COPY person FROM 'p.csv' (HEADER = true, DELIM = '|', null_strings = ['', 'NA'])");
    EXPECT_EQ(canon("copy person from [\"a.csv\", \"b.csv\"](ignore_errors=true)"),
              "COPY person FROM ['a.csv', 'b.csv'] (ignore_errors = true)");
    EXPECT_EQ(canon("COPY npy FROM (\"a.npy\", \"b.npy\") BY COLUMN"), "COPY npy FROM ['a.npy', 'b.npy'] BY COLUMN");
    EXPECT_EQ(canon("COPY test FROM 'edge.csv' (from = 'personA', to = 'personB')"),
              "COPY test FROM 'edge.csv' (from = 'personA', to = 'personB')");
    EXPECT_EQ(canon("COPY knows5 (date, meetTime) FROM 'e.csv'"), "COPY knows5 (date, meetTime) FROM 'e.csv'");
    EXPECT_EQ(canon("COPY test FROM (UNWIND range(1, 200000) AS id RETURN id)"),
              "COPY test FROM (UNWIND range(1, 200000) AS id RETURN id)");
    EXPECT_EQ(canon("COPY T FROM $df"), "COPY T FROM $df");
    EXPECT_EQ(canon("COPY person_info from TABLE_INFO('person')"), "COPY person_info FROM TABLE_INFO('person')");
    EXPECT_EQ(canon("COPY sees() FROM (LOAD FROM 'e.csv' RETURN column0, column1)"),
              "COPY sees () FROM (LOAD FROM 'e.csv' RETURN column0, column1)");
    EXPECT_EQ(canon("copy p from 'x.csv' (header)"), "COPY p FROM 'x.csv' (header = true)");
    EXPECT_EQ(canon("COPY (MATCH (a:person) RETURN a) TO 'person.csv' (header=true)"),
              "COPY (MATCH (a:person) RETURN a) TO 'person.csv' (header = true)");
    EXPECT_EQ(canon("COPY person TO 'p.parquet'"), "COPY person TO 'p.parquet'");
    auto s = first<CopyFromStatement>("COPY t FROM (MATCH (a) RETURN a.x)");
    EXPECT_EQ(s->source.kind, DataSourceKind::QUERY);
    EXPECT_EQ(s->source.query->text, "MATCH (a) RETURN a.x");
}

TEST(QueryTest, MultipleStatementsAndComments) {
    auto statements = parse("BEGIN TRANSACTION; create node table test(id serial primary key);; "
                            "match (a) return a; // trailing comment\n COMMIT;");
    ASSERT_EQ(statements.size(), 4u);
    EXPECT_EQ(statements[0]->kind, StatementKind::TRANSACTION);
    EXPECT_EQ(statements[1]->kind, StatementKind::CREATE_NODE_TABLE);
    EXPECT_EQ(statements[2]->text, "match (a) return a");
    EXPECT_EQ(statements[2]->textOffset, 67u);
    EXPECT_EQ(statements[3]->kind, StatementKind::TRANSACTION);
    EXPECT_TRUE(parse("  ; ; /* nothing */ ").empty());
    EXPECT_NE(parseError("RETURN 1 RETURN 2").find("RETURN can only be used at the end"), std::string::npos);
    EXPECT_NE(parseError("RETURN 1 2").find("expected ';'"), std::string::npos);
}

} // namespace
} // namespace creekdb::parser::test
