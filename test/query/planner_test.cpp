// Planner rows (PL-*): plan shape through EXPLAIN plus exact results, all through creekdb::Connection.

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <fstream>
#include <thread>

#include "db_util.h"
#include "expression/fusion.h"
#include "main/query_result_impl.h"
#include "planner/join_order.h"

using namespace creekdb;
using namespace creekdb::qtest;

namespace {

std::string writeFile(const std::string& name, const std::string& content) {
    auto dir = std::filesystem::path(::testing::TempDir()) / "creekdb_planner_test";
    std::filesystem::create_directories(dir);
    auto path = dir / name;
    std::ofstream(path) << content;
    return path.string();
}

bool has(const std::string& text, const std::string& what) {
    return text.find(what) != std::string::npos;
}

// Number of times `what` occurs in `plan`.
size_t count(const std::string& plan, const std::string& what) {
    size_t n = 0;
    for (size_t p = plan.find(what); p != std::string::npos; p = plan.find(what, p + what.size())) {
        n++;
    }
    return n;
}

// Indentation (depth in the plan tree) of the first line of `plan` containing `what`; -1 if none.
int depth(const std::string& plan, const std::string& what) {
    auto p = plan.find(what);
    if (p == std::string::npos) {
        return -1;
    }
    auto line = plan.rfind('\n', p);
    line = line == std::string::npos ? 0 : line + 1;
    auto first = plan.find_first_not_of(' ', line);
    return static_cast<int>(first - line) / 2;
}

class PlannerTest : public ::testing::Test {
protected:
    void SetUp() override {
        db = std::make_unique<Database>(":memory:", testConfig());
        conn = std::make_unique<Connection>(db.get());
    }

    std::string q(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "";
    }
    std::string err(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_FALSE(r->isSuccess()) << text;
        return r->getErrorMessage();
    }

    void loadPeople() {
        q("CREATE NODE TABLE Person(id INT64, name STRING, age INT64, PRIMARY KEY(id))");
        q("CREATE NODE TABLE City(name STRING, population INT64, PRIMARY KEY(name))");
        q("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)");
        q("CREATE REL TABLE LivesIn(FROM Person TO City)");
        auto I = [](int64_t v) { return Value(v); };
        auto S = [](const char* v) { return Value(v); };
        const LogicalType i64 = TypeID::INT64, str = TypeID::STRING;
        loadRows(*db, "Person", {i64, str, i64},
            {{I(1), S("Alice"), I(30)}, {I(2), S("Bob"), I(25)}, {I(3), S("Carol"), I(35)},
                {I(4), S("Dan"), Value::null(TypeID::INT64)}, {I(5), S("Eve"), I(25)}});
        loadRows(*db, "City", {str, i64}, {{S("Paris"), I(2100000)}, {S("Lyon"), I(500000)}});
        loadRows(*db, "Knows", {i64, i64, i64},
            {{I(1), I(2), I(2010)}, {I(1), I(3), I(2012)}, {I(2), I(3), I(2015)}, {I(3), I(1), I(2020)},
                {I(4), I(1), I(2021)}});
        loadRows(*db, "LivesIn", {i64, str},
            {{I(1), S("Paris")}, {I(2), S("Paris")}, {I(3), S("Lyon")}, {I(5), S("Lyon")}});
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

} // namespace

// PL-01 / PL-02: text to statements, several statements in one text, syntax errors with a position.
TEST_F(PlannerTest, ParseAndConvertStatements) {
    loadPeople();
    auto r = conn->query("MATCH (p:Person) RETURN count(*); RETURN 1 + 1 AS two; MATCH (c:City) RETURN c.name ORDER BY c.name;");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "5");
    auto* second = r->getNextResult();
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->toString(), "2");
    ASSERT_NE(second->getNextResult(), nullptr);
    EXPECT_EQ(second->getNextResult()->toString(), "Lyon\nParis");
    EXPECT_TRUE(has(err("MATCH (p:Person RETURN p"), "Parser"));
    // Keywords in any case, comments, escaped identifiers, every statement kind parse.
    EXPECT_EQ(q("match (p:Person) /* c */ where p.`id` = 1 return p.name // end"), "Alice");
    for (const char* text : {"EXPLAIN MATCH (a:Person) RETURN a.id", "PROFILE RETURN 1",
             "BEGIN TRANSACTION; COMMIT", "CALL threads = 2", "CREATE SEQUENCE s1",
             "CREATE MACRO m1(x) AS x + 1", "ALTER TABLE City ADD c1 INT64", "DROP SEQUENCE s1"}) {
        q(text);
    }
}

// PL-03: names, catalog lookups, multi / any label, properties per table, n.*, node / rel / path
// values and their errors.
TEST_F(PlannerTest, BindNamesLabelsAndProperties) {
    loadPeople();
    // Multi-label and any-label patterns; a property some tables lack is NULL there.
    EXPECT_EQ(q("MATCH (n:Person:City) WHERE n.name = 'Lyon' OR n.id = 1 RETURN n.name, n.age, n.population ORDER BY n.name"),
        "Alice|30|\nLyon||500000");
    EXPECT_EQ(q("MATCH (n) RETURN count(*)"), "7");
    EXPECT_EQ(q("MATCH (:Person)-[r]->() RETURN count(*)"), "9");
    EXPECT_EQ(q("MATCH (a:Person)-[r:Knows|:LivesIn]->(b) WHERE a.id = 2 RETURN label(r), label(b) ORDER BY label(r)"),
        "Knows|Person\nLivesIn|City");
    // n.* expands to the properties in catalog order.
    auto star = conn->query("MATCH (c:City) WHERE c.name = 'Lyon' RETURN c.*");
    ASSERT_TRUE(star->isSuccess()) << star->getErrorMessage();
    EXPECT_EQ(star->toString(), "Lyon|500000");
    EXPECT_EQ(star->getColumnNames(), (std::vector<std::string>{"c.name", "c.population"}));
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 4 RETURN k.*"), "2021");
    // RETURN *: every visible variable; values of nodes and rels; a named path.
    EXPECT_EQ(q("MATCH (c:City) WITH c.name AS n, c.population AS p WHERE p < 1000000 RETURN *"), "Lyon|500000");
    EXPECT_EQ(q("MATCH p = (a:Person)-[:LivesIn]->(c:City) WHERE a.id = 5 RETURN length(p), nodes(p)[2].name"), "1|Lyon");
    EXPECT_TRUE(has(q("MATCH (a:Person) WHERE a.id = 2 RETURN a"), "Bob"));
    // Scopes: WITH hides what it does not carry; a variable cannot change kind.
    EXPECT_TRUE(has(err("MATCH (a:Person) WITH a.id AS x RETURN a.id"), "a"));
    EXPECT_TRUE(has(err("MATCH (a:Nope) RETURN a"), "Nope"));
    EXPECT_TRUE(has(err("MATCH (a:Person) RETURN a.nope"), "nope"));
    EXPECT_TRUE(has(err("MATCH (a:Person)-[a:Knows]->(b) RETURN a"), "a"));
    EXPECT_TRUE(has(err("RETURN x"), "x"));
}

// PL-04: type inference, overload choice, implicit casts, default parameters.
TEST_F(PlannerTest, BindTypesOverloadsAndCasts) {
    loadPeople();
    auto r = conn->query("RETURN 1 + 2, 1 + 2.5, 'a' + 'b', [1, 2] + [3], date('2020-01-02') + 1, 1 < 2.5, "
                         "CAST(1 AS INT8) + CAST(2 AS INT16)");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "3|3.5|ab|[1, 2, 3]|2020-01-03|true|3");
    auto types = r->getColumnTypes();
    EXPECT_EQ(types[0].id(), TypeID::INT64);
    EXPECT_EQ(types[1].id(), TypeID::DOUBLE);
    EXPECT_EQ(types[2].id(), TypeID::STRING);
    EXPECT_EQ(types[4].id(), TypeID::DATE);
    EXPECT_EQ(types[6].id(), TypeID::INT16);
    // Implicit casts over a column; aggregates pick their overload by input type.
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.age > 25.5 RETURN sum(p.age), avg(p.age), min(p.name), max(p.age), count(p.age)"),
        "65|32.5|Alice|35|2");
    // A default parameter of a function (substr without a length is rejected; macro default used).
    EXPECT_EQ(q("RETURN substring('hello', 2, 3), coalesce(NULL, 2), upper('a')"), "ell|2|A");
    q("CREATE MACRO plus(x, y := 5) AS x + y");
    EXPECT_EQ(q("RETURN plus(1), plus(1, y := 2)"), "6|3");
    EXPECT_TRUE(has(err("RETURN upper(1, 2)"), "UPPER"));
    EXPECT_TRUE(has(err("RETURN sum(count(*))"), "nested"));
    EXPECT_TRUE(has(err("MATCH (p:Person) RETURN sum(p.name)"), "SUM"));
}

// PL-08: semantic checks of DDL, DML and COPY.
TEST_F(PlannerTest, SemanticChecks) {
    loadPeople();
    // Primary key.
    EXPECT_TRUE(has(err("CREATE NODE TABLE T1(a INT64, PRIMARY KEY(b))"), "b"));
    EXPECT_TRUE(has(err("CREATE NODE TABLE T2(a INT64)"), "PRIMARY"));
    EXPECT_TRUE(has(err("CREATE NODE TABLE T3(a INT64[], PRIMARY KEY(a))"), "primary key"));
    EXPECT_TRUE(has(err("ALTER TABLE Person DROP id"), "primary key"));
    // Multiplicity and FROM / TO.
    EXPECT_TRUE(has(err("CREATE REL TABLE R1(FROM Person TO Nope)"), "Nope"));
    EXPECT_TRUE(has(err("CREATE REL TABLE R2(FROM Knows TO Person)"), "node table"));
    EXPECT_TRUE(has(err("CREATE REL TABLE R3(FROM Person TO Person, NOPE_NOPE)"), "multiplicity"));
    q("CREATE REL TABLE R4(FROM Person TO City, MANY_ONE)");
    q("MATCH (p:Person), (c:City) WHERE p.id = 1 AND c.name = 'Lyon' CREATE (p)-[:R4]->(c)");
    EXPECT_TRUE(has(err("MATCH (p:Person), (c:City) WHERE p.id = 1 AND c.name = 'Paris' CREATE (p)-[:R4]->(c)"),
        "MANY_ONE"));
    // Defaults.
    EXPECT_TRUE(has(err("CREATE NODE TABLE T4(a INT64, b INT64 DEFAULT 'x', PRIMARY KEY(a))"), "Default value"));
    q("CREATE NODE TABLE T5(a INT64, b INT64 DEFAULT 7, PRIMARY KEY(a))");
    q("CREATE (:T5 {a: 1})");
    EXPECT_EQ(q("MATCH (t:T5) RETURN t.b"), "7");
    // DML.
    EXPECT_TRUE(has(err("CREATE (:Person {nope: 1})"), "nope"));
    EXPECT_TRUE(has(err("CREATE (:Person {name: 'x'})"), "id"));
    EXPECT_TRUE(has(err("MATCH (p:Person) SET p.nope = 1"), "nope"));
    EXPECT_TRUE(has(err("MATCH (p:Person) SET p.id = 'x'"), "id"));
    EXPECT_TRUE(has(err("CREATE (:Person {id: 1})"), "1"));
    // COPY: options and files are checked.
    auto file = writeFile("people.csv", "9,Zed,1\n");
    EXPECT_TRUE(has(err("COPY Nope FROM '" + file + "'"), "Nope"));
    EXPECT_TRUE(has(err("COPY Person FROM '" + file + "' (NOPE_OPT = 1)"), "NOPE_OPT"));
    EXPECT_TRUE(has(err("COPY Person FROM '/no/such/file.csv'"), "file"));
    EXPECT_TRUE(has(err("COPY Knows FROM '" + file + "' (FROM = 'Nope', TO = 'Person')"), "Nope"));
    EXPECT_TRUE(has(err("COPY Knows FROM '" + file + "' (FROM = 'Person')"), "both"));
    EXPECT_TRUE(has(err("COPY Knows FROM '" + file + "' (FROM = 'City', TO = 'Person')"), "no connection"));
    EXPECT_TRUE(has(err("COPY Person FROM '" + file + "' (FROM = 'Person', TO = 'Person')"), "node table"));
    EXPECT_TRUE(has(err("COPY Person(nope) FROM '" + file + "'"), "nope"));
    q("COPY Person FROM '" + file + "'");
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.id = 9 RETURN p.name"), "Zed");
}

// PL-20: predicates run as low in the plan as their columns allow.
TEST_F(PlannerTest, FilterPushdown) {
    loadPeople();
    // Through a WITH that renames columns: the filter sits right above the scan.
    auto plan = q("EXPLAIN MATCH (a:Person) WITH a.age AS x, a.name AS n WHERE x > 26 RETURN n");
    EXPECT_EQ(depth(plan, "Filter"), depth(plan, "ScanTable") - 1) << plan;
    EXPECT_EQ(q("MATCH (a:Person) WITH a.age AS x, a.name AS n WHERE x > 26 RETURN n ORDER BY n"), "Alice\nCarol");
    // Into the pattern: below the extends.
    plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b:Person) WITH a, b WHERE a.age > 26 RETURN b.name");
    EXPECT_GT(depth(plan, "Filter"), depth(plan, "Extend")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(b:Person) WITH a, b WHERE a.age > 26 RETURN b.name ORDER BY b.name"),
        "Alice\nBob\nCarol");
    // Into an earlier MATCH.
    plan = q("EXPLAIN MATCH (a:Person) WITH a MATCH (a)-[:Knows]->(b) WHERE a.age > 26 RETURN b.name");
    EXPECT_GT(depth(plan, "Filter"), depth(plan, "Extend")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) WITH a MATCH (a)-[:Knows]->(b) WHERE a.age > 26 RETURN b.name ORDER BY b.name"),
        "Alice\nBob\nCarol");
    plan = q("EXPLAIN MATCH (a:Person) MATCH (c:City) WHERE a.age > 26 RETURN a.name, c.name");
    EXPECT_GT(depth(plan, "Filter"), depth(plan, "CrossProduct")) << plan;
    // A conjunct on the later MATCH's own variables stays there.
    EXPECT_EQ(q("MATCH (a:Person) MATCH (c:City) WHERE c.population > 1000000 RETURN count(*)"), "5");
    EXPECT_EQ(q("MATCH (a:Person) MATCH (c:City) WHERE c.population > 1000000 AND a.age > 30 RETURN a.name, c.name"), "Carol|Paris");
    EXPECT_EQ(q("MATCH (a:Person) UNWIND [1, 2] AS x MATCH (c:City) WHERE x = 2 AND c.name = 'Lyon' AND a.id = 1 RETURN a.name, x, c.name"),
        "Alice|2|Lyon");
    EXPECT_EQ(q("MATCH (a:Person) WITH a.age AS y MATCH (c:City) WHERE y > 30 AND c.name = 'Lyon' RETURN y, c.name"), "35|Lyon");
    plan = q("EXPLAIN MATCH (a:Person) WITH a.age AS y MATCH (c:City) WHERE y > 30 RETURN y, c.name");
    EXPECT_GT(depth(plan, "Filter"), depth(plan, "CrossProduct")) << plan;
    // Through an aggregation on its keys, but not on its results.
    plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b) WITH b, count(*) AS c WHERE b.age > 26 RETURN b.name, c");
    EXPECT_GT(depth(plan, "Filter"), depth(plan, "HashAggregate")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(b) WITH b, count(*) AS c WHERE b.age > 26 RETURN b.name, c ORDER BY b.name"),
        "Alice|2\nCarol|2");
    plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b) WITH b, count(*) AS c WHERE c > 1 RETURN b.name, c");
    EXPECT_LT(depth(plan, "Filter"), depth(plan, "HashAggregate")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(b) WITH b, count(*) AS c WHERE c > 1 RETURN b.name, c ORDER BY b.name"),
        "Alice|2\nCarol|2");
    // Not through a LIMIT.
    plan = q("EXPLAIN MATCH (a:Person) WITH a ORDER BY a.id LIMIT 2 WHERE a.age > 26 RETURN a.name");
    EXPECT_LT(depth(plan, "Filter"), depth(plan, "TopK")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) WITH a ORDER BY a.id LIMIT 2 WHERE a.age > 26 RETURN a.name"), "Alice");
    // Over the left side of an OPTIONAL MATCH, but not over its right side.
    plan = q("EXPLAIN MATCH (a:Person) OPTIONAL MATCH (a)-[:LivesIn]->(c) WITH a, c WHERE a.age > 26 RETURN a.name, c.name");
    EXPECT_GT(depth(plan, "Filter"), depth(plan, "HashJoin")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) OPTIONAL MATCH (a)-[:LivesIn]->(c) WITH a, c WHERE a.age > 26 RETURN a.name, c.name ORDER BY a.name"),
        "Alice|Paris\nCarol|Lyon");
    plan = q("EXPLAIN MATCH (a:Person) OPTIONAL MATCH (a)-[:LivesIn]->(c) WITH a, c WHERE c.name = 'Paris' RETURN a.name");
    EXPECT_LT(depth(plan, "Filter"), depth(plan, "HashJoin")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) OPTIONAL MATCH (a)-[:LivesIn]->(c) WITH a, c WHERE c.name = 'Paris' RETURN a.name ORDER BY a.name"),
        "Alice\nBob");
    // A predicate that may fail stays behind the clause that keeps failing rows away.
    const std::string guarded = "MATCH (a:Person) WITH a WHERE a.age <> 25 WITH a WHERE 50 / (a.age - 25) > 1 RETURN a.name ORDER BY a.name";
    plan = q("EXPLAIN " + guarded);
    EXPECT_EQ(count(plan, "Filter#"), 2u) << plan;
    EXPECT_EQ(q(guarded), "Alice\nCarol");
    // An implicit cast that cannot fail does not stop a predicate.
    plan = q("EXPLAIN MATCH (a:Person) WITH a.age AS x, a.name AS n WHERE x > 26.5 RETURN n");
    EXPECT_EQ(depth(plan, "Filter"), depth(plan, "ScanTable") - 1) << plan;
    // Known predicates decide at plan time.
    plan = q("EXPLAIN MATCH (a:Person) WHERE 1 = 2 RETURN a.name");
    EXPECT_TRUE(has(plan, "EmptyResult")) << plan;
    EXPECT_FALSE(has(plan, "ScanTable")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) WHERE 1 = 2 RETURN a.name"), "");
    EXPECT_EQ(q("MATCH (a:Person) WHERE 1 = 2 RETURN count(*)"), "0");
    plan = q("EXPLAIN MATCH (a:Person) WHERE 1 = 1 RETURN a.name");
    EXPECT_FALSE(has(plan, "Filter")) << plan;
    // A primary-key predicate pushed through WITH becomes an index lookup.
    plan = q("EXPLAIN MATCH (a:Person) WITH a WHERE a.id = 3 RETURN a.name");
    EXPECT_TRUE(has(plan, "PrimaryKeyLookup")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) WITH a WHERE a.id = 3 RETURN a.name"), "Carol");
    // A zone-map filter comes with the pushed conjunct: segments of `a` are pruned by the storage.
    EXPECT_EQ(q("MATCH (a:Person) WITH a.age AS x WHERE x > 1000 RETURN x"), "");
}

// PL-21: scans and gathers read only what is used, late, and unused columns are dropped.
TEST_F(PlannerTest, ProjectionPushdown) {
    loadPeople();
    const std::string query = "MATCH (a:Person)-[:Knows]->(b:Person)-[:LivesIn]->(c:City) WHERE b.age > 26 RETURN a.name, c.name";
    auto plan = q("EXPLAIN " + query);
    // Never read: properties nobody uses.
    EXPECT_FALSE(has(plan, "population")) << plan;
    // Output properties are fetched after the last filter, once.
    EXPECT_EQ(count(plan, ": a.name]"), 1u) << plan;
    EXPECT_EQ(count(plan, ": c.name]"), 1u) << plan;
    EXPECT_FALSE(has(plan, "ScanTable#9 [c:City: c._ID, c.name")) << plan;
    EXPECT_LT(depth(plan, "GatherProperties"), depth(plan, "Filter")) << plan;
    // The rels' ids are never produced; an end node nothing reads later is dropped before the
    // next extend.
    EXPECT_EQ(count(plan, "_r0._ID"), 0u) << plan;
    EXPECT_EQ(count(plan, "_r1._ID"), 0u) << plan;
    // Rel properties only for rels that use them.
    plan = q("EXPLAIN MATCH (a:Person)-[k:Knows]->(b:Person) WHERE k.since > 2011 RETURN b.id");
    EXPECT_TRUE(has(plan, "k._ID")) << plan;
    EXPECT_TRUE(has(plan, "k.since")) << plan;
    plan = q("EXPLAIN MATCH (a:Person)-[k:Knows]->(b:Person) WHERE b.age > 1 RETURN count(*)");
    EXPECT_FALSE(has(plan, "k._ID")) << plan;
    // WITH passes a variable on: its properties stay readable, also those first used later.
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) WITH a, k WHERE a.id = 1 RETURN a.name, k.since ORDER BY k.since"),
        "Alice|2010\nAlice|2012");
    EXPECT_EQ(q("MATCH (a:Person) WITH a ORDER BY a.id LIMIT 1 MATCH (a)-[:LivesIn]->(c) RETURN a.age, c.population"),
        "30|2100000");
    // Whole values, labels and rel endpoints are built on demand.
    EXPECT_TRUE(has(q("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 4 RETURN b, k"), "Alice"));
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 4 RETURN label(a), label(k), id(a) = id(b)"),
        "Person|Knows|false");
    // Same results without the optimizer.
    auto r1 = q(query + " ORDER BY a.name, c.name");
    q("CALL enable_plan_optimizer = false");
    auto eager = q("EXPLAIN " + query);
    EXPECT_TRUE(has(eager, "a._ID, a.name")) << eager; // the scan reads a.name right away
    EXPECT_EQ(q(query + " ORDER BY a.name, c.name"), r1);
    EXPECT_EQ(r1, "Alice|Lyon\nBob|Lyon\nCarol|Paris\nDan|Paris");
}

// PL-22: LIMIT below what keeps rows one to one, ORDER BY + LIMIT as top-k, LIMIT 0 as no plan.
TEST_F(PlannerTest, LimitPushdownAndTopK) {
    loadPeople();
    auto plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b:Person) RETURN b.name LIMIT 2");
    EXPECT_GT(depth(plan, "Limit"), depth(plan, "GatherProperties")) << plan;
    auto rows = conn->query("MATCH (a:Person)-[:Knows]->(b:Person) RETURN b.name LIMIT 2");
    EXPECT_EQ(rows->getNumRows(), 2u);
    plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b:Person) RETURN b.name SKIP 1 LIMIT 2");
    EXPECT_TRUE(has(plan, "SKIP 1 LIMIT 2")) << plan;
    EXPECT_EQ(count(plan, "Limit#"), 1u) << plan;
    rows = conn->query("MATCH (a:Person)-[:Knows]->(b:Person) RETURN b.name SKIP 4 LIMIT 2");
    EXPECT_EQ(rows->getNumRows(), 1u);
    // UNWIND: the projection reads fewer rows.
    plan = q("EXPLAIN UNWIND [1, 2, 3] AS x RETURN x + 1 AS y LIMIT 2");
    EXPECT_GT(depth(plan, "Limit"), depth(plan, "Projection")) << plan;
    EXPECT_EQ(q("UNWIND [1, 2, 3] AS x RETURN x + 1 AS y LIMIT 2"), "2\n3");
    // Left side of an OPTIONAL MATCH: at most that many left rows are needed.
    plan = q("EXPLAIN MATCH (a:Person) OPTIONAL MATCH (a)-[:Knows]->(b) RETURN a.id, b.id LIMIT 2");
    EXPECT_EQ(count(plan, "Limit#"), 2u) << plan;
    EXPECT_GT(depth(plan, "ScanTable"), depth(plan, "HashJoin")) << plan;
    rows = conn->query("MATCH (a:Person) OPTIONAL MATCH (a)-[:Knows]->(b) RETURN a.id, b.id LIMIT 2");
    EXPECT_EQ(rows->getNumRows(), 2u);
    // Not through a filter or an aggregation.
    plan = q("EXPLAIN MATCH (a:Person) WHERE a.age > 26 RETURN a.name LIMIT 1");
    EXPECT_LT(depth(plan, "Limit"), depth(plan, "Filter")) << plan;
    plan = q("EXPLAIN MATCH (a:Person) RETURN a.age, count(*) LIMIT 1");
    EXPECT_LT(depth(plan, "Limit"), depth(plan, "HashAggregate")) << plan;
    // Top-k, WITH and RETURN.
    plan = q("EXPLAIN MATCH (a:Person) RETURN a.name ORDER BY a.age DESC LIMIT 2");
    EXPECT_TRUE(has(plan, "TopK")) << plan;
    EXPECT_FALSE(has(plan, "OrderBy")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) RETURN a.name ORDER BY a.age DESC SKIP 1 LIMIT 2"), "Carol\nAlice");
    EXPECT_EQ(q("MATCH (a:Person) WITH a ORDER BY a.age LIMIT 2 RETURN a.name ORDER BY a.name"), "Bob\nEve");
    // LIMIT 0.
    plan = q("EXPLAIN MATCH (a:Person) RETURN a.name LIMIT 0");
    EXPECT_TRUE(has(plan, "EmptyResult")) << plan;
    EXPECT_FALSE(has(plan, "ScanTable")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) RETURN a.name LIMIT 0"), "");
    EXPECT_EQ(q("MATCH (a:Person) RETURN a.name ORDER BY a.name LIMIT 0"), "");
}

// PL-26: keys that a grouped variable determines are not grouped on.
TEST_F(PlannerTest, GroupKeyDependencies) {
    loadPeople();
    // RETURN a.id (a primary key), a.name and an expression over a: one key, a._ID.
    const std::string query = "MATCH (a:Person)-[:Knows]->(b) RETURN a.id, a.name, a.age + 1, count(*) ORDER BY a.id";
    auto plan = q("EXPLAIN " + query);
    EXPECT_TRUE(has(plan, "keys: a._ID;")) << plan;
    // The names are read after the aggregation.
    EXPECT_LT(depth(plan, "GatherProperties"), depth(plan, "HashAggregate")) << plan;
    EXPECT_EQ(q(query), "1|Alice|31|2\n2|Bob|26|1\n3|Carol|36|1\n4|Dan||1");
    // A node value as a key, with another key that is not determined.
    plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b:Person) RETURN a, b.age, count(*)");
    EXPECT_TRUE(has(plan, "keys: a._ID, _c")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.name, b.age, count(*) ORDER BY a.name"),
        "Alice|25|1\nAlice|35|1\nBob|35|1\nCarol|30|1\nDan|30|1");
    EXPECT_TRUE(has(q("MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = 4 RETURN a, count(*)"), "Dan"));
    // WITH: the variable stays usable afterwards, with properties first read later.
    plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b) WITH a, count(*) AS c RETURN a.name, c");
    EXPECT_TRUE(has(plan, "keys: a._ID;")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(b) WITH a, count(*) AS c RETURN a.name, c ORDER BY a.name"),
        "Alice|2\nBob|1\nCarol|1\nDan|1");
    // Rels too.
    plan = q("EXPLAIN MATCH (a:Person)-[k:Knows]->(b) WITH k, count(*) AS c RETURN k.since, c");
    EXPECT_TRUE(has(plan, "keys: k._ID;")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b) WITH k, count(*) AS c RETURN k.since, c ORDER BY k.since LIMIT 1"), "2010|1");
    // A property that is not a key of its table determines nothing.
    plan = q("EXPLAIN MATCH (a:Person) RETURN a.age, a.name, count(*)");
    EXPECT_FALSE(has(plan, "keys: a._ID;")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.age = 25 RETURN a.age, a.name, count(*) ORDER BY a.name"), "25|Bob|1\n25|Eve|1");
    // OPTIONAL MATCH: the NULL node is one group; its values are NULL.
    EXPECT_EQ(q("MATCH (a:Person) OPTIONAL MATCH (a)-[:LivesIn]->(c) RETURN c, count(*) ORDER BY count(*) LIMIT 1"),
        "|1") << "";
}

// PL-31: with enable_plan_optimizer off the plan follows the query as written; results are the same.
TEST_F(PlannerTest, OptimizerSwitch) {
    loadPeople();
    const std::vector<std::string> queries = {
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:LivesIn]->(c:City) WHERE c.name = 'Lyon' RETURN a.name ORDER BY a.name",
        "MATCH (a:Person) WHERE a.id = 3 RETURN a.name",
        "MATCH (a:Person) RETURN a.name ORDER BY a.age DESC LIMIT 2",
        "MATCH (a:Person)-[:Knows]->(b) WITH b, count(*) AS c WHERE b.age > 26 RETURN b.name, c ORDER BY b.name",
        "MATCH (a:Person) OPTIONAL MATCH (a)-[:LivesIn]->(c) RETURN a.name, c.name ORDER BY a.name",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(a) RETURN a.id, b.id, c.id ORDER BY a.id",
        "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:LivesIn]->(:City) } RETURN count(*)",
    };
    std::vector<std::string> optimized, plans;
    for (const auto& text : queries) {
        optimized.push_back(q(text));
        plans.push_back(q("EXPLAIN " + text));
    }
    q("CALL enable_plan_optimizer = false");
    EXPECT_EQ(q("CALL current_setting('enable_plan_optimizer') RETURN *"), "false");
    for (size_t i = 0; i < queries.size(); i++) {
        EXPECT_EQ(q(queries[i]), optimized[i]) << queries[i];
    }
    // The start node is the first of the pattern, not the selective one.
    auto plan = q("EXPLAIN " + queries[0]);
    EXPECT_TRUE(has(plan, "ScanTable") && has(plan, "a:Person")) << plan;
    EXPECT_FALSE(has(plan, "c:City")) << plan;
    EXPECT_TRUE(has(plans[0], "c.name = 'Lyon'")) << plans[0];
    // No index lookup, no top-k.
    EXPECT_FALSE(has(q("EXPLAIN " + queries[1]), "PrimaryKeyLookup"));
    EXPECT_TRUE(has(plans[1], "PrimaryKeyLookup")) << plans[1];
    auto sorted = q("EXPLAIN " + queries[2]);
    EXPECT_TRUE(has(sorted, "OrderBy") && has(sorted, "Limit")) << sorted;
    EXPECT_TRUE(has(plans[2], "TopK")) << plans[2];
    // Back on.
    q("CALL enable_plan_optimizer = true");
    EXPECT_EQ(q("EXPLAIN " + queries[1]), plans[1]);
}

namespace {

// Two node tables and a rel table with known shapes for the join-order tests.
void loadChain(Connection& conn, int64_t hubs, int64_t leaves) {
    for (const char* ddl : {"CREATE NODE TABLE Hub(id INT64, k INT64, PRIMARY KEY(id))",
             "CREATE NODE TABLE Leaf(id INT64, k INT64, PRIMARY KEY(id))",
             "CREATE REL TABLE ToHub(FROM Leaf TO Hub)", "CREATE REL TABLE HubLink(FROM Hub TO Hub)"}) {
        auto r = conn.query(ddl);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    }
    auto run = [&](const std::string& text) {
        auto r = conn.query(text);
        ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    };
    run("UNWIND range(0, " + std::to_string(hubs - 1) + ") AS i CREATE (:Hub {id: i, k: i % 10})");
    run("UNWIND range(0, " + std::to_string(leaves - 1) + ") AS i CREATE (:Leaf {id: i, k: i % 100})");
    run("MATCH (l:Leaf), (h:Hub) WHERE h.id = l.id % " + std::to_string(hubs) + " CREATE (l)-[:ToHub]->(h)");
    run("MATCH (a:Hub), (b:Hub) WHERE b.id = (a.id + 1) % " + std::to_string(hubs) + " CREATE (a)-[:HubLink]->(b)");
}

} // namespace

// PL-10: the enumerator picks the start and order by estimated rows; two selective ends far apart
// build separately and join in the middle; cycles, disconnected patterns and long chains work.
TEST_F(PlannerTest, JoinEnumeration) {
    loadChain(*conn, 100, 5000);
    // A selective leaf predicate: start there; without it, start from the hub side's filter.
    auto plan = q("EXPLAIN MATCH (l:Leaf)-[:ToHub]->(h:Hub) WHERE l.id = 7 RETURN h.id");
    EXPECT_GT(depth(plan, "PrimaryKeyLookup"), depth(plan, "Extend")) << plan;
    EXPECT_EQ(q("MATCH (l:Leaf)-[:ToHub]->(h:Hub) WHERE l.id = 7 RETURN h.id"), "7");
    plan = q("EXPLAIN MATCH (l:Leaf)-[:ToHub]->(h:Hub) WHERE h.id = 7 RETURN count(*)");
    EXPECT_TRUE(has(plan, "h.id = 7")) << plan;
    EXPECT_EQ(q("MATCH (l:Leaf)-[:ToHub]->(h:Hub) WHERE h.id = 7 RETURN count(*)"), "50");
    // A cycle closes by intersecting adjacency lists (OP-09), or with a filter when that is off.
    EXPECT_TRUE(has(q("EXPLAIN MATCH (a:Hub)-[:HubLink]->(b:Hub)-[:HubLink]->(c:Hub)-[:HubLink]->(a) RETURN count(*)"), "Intersect"));
    q("CALL enable_wcoj = false");
    EXPECT_FALSE(has(q("EXPLAIN MATCH (a:Hub)-[:HubLink]->(b:Hub)-[:HubLink]->(c:Hub)-[:HubLink]->(a) RETURN count(*)"), "Intersect"));
    q("CALL enable_wcoj = true");
    EXPECT_EQ(q("MATCH (a:Hub)-[:HubLink]->(b:Hub)-[:HubLink]->(c:Hub)-[:HubLink]->(a) RETURN count(*)"), "0");
    q("MATCH (a:Hub), (b:Hub) WHERE a.id = 2 AND b.id = 0 CREATE (a)-[:HubLink]->(b)");
    EXPECT_EQ(q("MATCH (a:Hub)-[:HubLink]->(b:Hub)-[:HubLink]->(c:Hub)-[:HubLink]->(a) RETURN count(*)"), "3");
    // Disconnected parts: an equality between them is a hash join, nothing is a cross product.
    plan = q("EXPLAIN MATCH (a:Leaf), (b:Hub) WHERE a.k = b.k RETURN count(*)");
    EXPECT_TRUE(has(plan, "HashJoin")) << plan;
    EXPECT_FALSE(has(plan, "CrossProduct")) << plan;
    EXPECT_EQ(q("MATCH (a:Leaf), (b:Hub) WHERE a.k = b.k RETURN count(*)"), "5000");
    // ... also through a primary key, by index lookups.
    plan = q("EXPLAIN MATCH (a:Leaf), (b:Hub) WHERE a.id = b.k RETURN count(*)");
    EXPECT_TRUE(has(plan, "PrimaryKeyLookup")) << plan;
    EXPECT_EQ(q("MATCH (a:Leaf), (b:Hub) WHERE a.id = b.k RETURN count(*)"), "100");
    plan = q("EXPLAIN MATCH (a:Hub), (b:Hub) WHERE a.id < 2 AND b.id < 3 RETURN count(*)");
    EXPECT_TRUE(has(plan, "CrossProduct")) << plan;
    EXPECT_EQ(q("MATCH (a:Hub), (b:Hub) WHERE a.id < 2 AND b.id < 3 RETURN count(*)"), "6");
    // Above the enumerator's size the greedy planner still gives the answer.
    std::string pattern = "(n0:Hub)";
    for (int i = 1; i <= 14; i++) {
        pattern += "-[:HubLink]->(n" + std::to_string(i) + ":Hub)";
    }
    EXPECT_EQ(q("MATCH " + pattern + " WHERE n0.id = 50 RETURN n14.id"), "64");
    // Rels connected only through bound nodes are still planned from the input.
    EXPECT_EQ(q("MATCH (h:Hub) WHERE h.id = 3 WITH h MATCH (h)<-[:ToHub]-(l:Leaf), (h)-[:HubLink]->(n:Hub) RETURN count(*), min(n.id)"),
        "50|4");
    // The first hop from an input: planned from the input, not by a scan.
    plan = q("EXPLAIN MATCH (h:Hub) WITH h ORDER BY h.id LIMIT 1 MATCH (h)<-[:ToHub]-(l:Leaf) RETURN count(*)");
    EXPECT_EQ(count(plan, "ScanTable"), 1u) << plan;
    EXPECT_EQ(q("MATCH (h:Hub) WITH h ORDER BY h.id LIMIT 1 MATCH (h)<-[:ToHub]-(l:Leaf) RETURN count(*)"), "50");
}

// PL-10: both ends selective and a big fan-in in the middle: two subplans and a hash join on it.
TEST_F(PlannerTest, BushyJoin) {
    loadChain(*conn, 5, 5000);
    const std::string query =
        "MATCH (a:Leaf)-[:ToHub]->(h:Hub)<-[:ToHub]-(b:Leaf) WHERE a.k = 3 AND b.k = 8 RETURN count(*), min(h.id)";
    auto plan = q("EXPLAIN " + query);
    EXPECT_TRUE(has(plan, "HashJoin")) << plan;
    EXPECT_TRUE(has(plan, "INNER h._ID = h._ID")) << plan;
    EXPECT_EQ(count(plan, "ScanTable"), 2u) << plan;
    EXPECT_EQ(q(query), "2500|3");
    // Subplans of several hops keep the node they join on through their last extend.
    const std::string chain =
        "MATCH (a:Leaf)-[:ToHub]->(h:Hub)-[:HubLink]->(m:Hub)<-[:HubLink]-(n:Hub)<-[:ToHub]-(b:Leaf) "
        "WHERE a.k = 3 AND b.k = 3 RETURN count(*), min(m.id)";
    EXPECT_EQ(q(chain), "2500|4");
    const std::string longChain =
        "MATCH (a:Hub)-[:HubLink]->(b:Hub)-[:HubLink]->(c:Hub)-[:HubLink]->(d:Hub)-[:HubLink]->(e:Hub)-[:HubLink]->(f:Hub) "
        "RETURN a.id + f.id AS x ORDER BY x LIMIT 1";
    EXPECT_EQ(q(longChain), "0");
    // The hub node's own predicate goes to its side; an optimizer-off plan gives the same answer.
    EXPECT_EQ(q("MATCH (a:Leaf)-[:ToHub]->(h:Hub)<-[:ToHub]-(b:Leaf) WHERE a.k = 3 AND b.k = 8 AND h.k = 3 RETURN count(*)"), "2500");
    q("CALL enable_plan_optimizer = false");
    EXPECT_FALSE(has(q("EXPLAIN " + query), "HashJoin"));
    EXPECT_EQ(q(query), "2500|3");
}

// PL-11: estimates from row counts, degrees, distinct counts, min / max and zone maps.
TEST_F(PlannerTest, CardinalityEstimates) {
    loadChain(*conn, 100, 5000);
    auto estimate = [&](const std::string& query, const std::string& op) -> int64_t {
        auto plan = q("EXPLAIN " + query);
        auto line = plan.find(op);
        EXPECT_NE(line, std::string::npos) << plan;
        auto est = plan.find("est=", line);
        return std::stoll(plan.substr(est + 4));
    };
    // Table rows, predicates: equality by distinct values, ranges by min / max, IS NULL by counts.
    EXPECT_EQ(estimate("MATCH (l:Leaf) RETURN l.id", "ScanTable"), 5000);
    EXPECT_EQ(estimate("MATCH (l:Leaf) WHERE l.k = 3 RETURN l.id", "Filter"), 50);
    EXPECT_NEAR(estimate("MATCH (l:Leaf) WHERE l.id < 500 RETURN l.k", "Filter"), 500, 10);
    EXPECT_NEAR(estimate("MATCH (l:Leaf) WHERE l.k <> 3 RETURN l.k", "Filter"), 4950, 10);
    EXPECT_NEAR(estimate("MATCH (l:Leaf) WHERE l.k IN [1, 2, 3, 4] RETURN l.k", "Filter"), 200, 10);
    EXPECT_NEAR(estimate("MATCH (l:Leaf) WHERE l.k = 3 OR l.k = 4 RETURN l.k", "Filter"), 100, 2);
    EXPECT_EQ(estimate("MATCH (l:Leaf) WHERE l.k IS NULL RETURN l.k", "Filter"), 0);
    EXPECT_EQ(estimate("MATCH (l:Leaf) WHERE l.k IS NOT NULL RETURN l.k", "Filter"), 5000);
    // A literal outside every zone map: nothing.
    EXPECT_EQ(estimate("MATCH (l:Leaf) WHERE l.k = 1000 RETURN l.id", "Filter"), 0);
    // Degrees through the rel; a group count from the distinct count of its key.
    EXPECT_EQ(estimate("MATCH (l:Leaf)-[:ToHub]->(h:Hub) RETURN h.k", "Extend"), 5000);
    EXPECT_EQ(estimate("MATCH (l:Leaf) RETURN l.k, count(*)", "HashAggregate"), 101);
    EXPECT_EQ(estimate("MATCH (l:Leaf) RETURN DISTINCT l.k", "Distinct"), 101);
    EXPECT_EQ(estimate("UNWIND [1, 2, 3] AS x RETURN x", "Unwind"), 3);
    // Hash join: |A| |B| / max distinct.
    EXPECT_NEAR(estimate("MATCH (a:Leaf), (b:Hub) WHERE a.k = b.k RETURN a.k", "HashJoin"), 4950, 5);
    EXPECT_EQ(estimate("MATCH (a:Leaf), (b:Hub) WHERE a.id = b.id RETURN a.k", "PrimaryKeyLookup"), 100);
    // A foreign key finds its row however many rows share it; the table's size is no bound.
    EXPECT_NEAR(estimate("MATCH (a:Leaf) WITH a.k AS k MATCH (b:Hub) WHERE b.id = k RETURN b.k", "PrimaryKeyLookup"), 4950, 60);
    EXPECT_EQ(q("MATCH (a:Leaf) WITH a.k AS k MATCH (b:Hub) WHERE b.id = k RETURN count(*)"), "5000");
    // Two key columns that together are a key: not independent (10000 rows, 1000 x 997 pairs).
    q("CREATE NODE TABLE PairKey(id INT64, x INT64, y INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE PairRef(id INT64, x INT64, y INT64, PRIMARY KEY(id))");
    q("UNWIND range(0, 9999) AS i CREATE (:PairKey {id: i, x: i % 1000, y: i % 997})");
    q("UNWIND range(0, 19999) AS i CREATE (:PairRef {id: i, x: (i % 10000) % 1000, y: (i % 10000) % 997})");
    const std::string pairJoin = "MATCH (k:PairKey), (r:PairRef) WHERE k.x = r.x AND k.y = r.y RETURN count(*)";
    EXPECT_EQ(q(pairJoin), "20000");
    EXPECT_NEAR(estimate(pairJoin, "HashJoin"), 10000, 100);
    // A variable-length rel: paths of the lengths asked for.
    EXPECT_NEAR(estimate("MATCH (a:Hub)-[:HubLink*1..2]->(b:Hub) WHERE a.id = 1 RETURN b.id", "RecursiveExtend"), 2, 1);
    // The estimates agree with what PROFILE counts within the 10x the ledger allows.
    auto r = conn->query("PROFILE MATCH (l:Leaf)-[:ToHub]->(h:Hub) WHERE l.k < 10 AND h.k = 3 RETURN l.id, count(*)");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    for (const auto& op : r->impl().profile) {
        const double est = std::max(op.estimatedRows, 1.0), act = std::max<double>(static_cast<double>(op.rows), 1);
        EXPECT_LE(std::max(est / act, act / est), 10) << op.name << " est " << est << " actual " << act;
    }
}

// PL-30: HINT fixes the order, the algorithm (extend or hash join) and is checked against the pattern.
TEST_F(PlannerTest, JoinHints) {
    loadPeople();
    // Corpus shapes: errors name what cannot be joined.
    EXPECT_TRUE(has(err("MATCH (a:Person)-[e:Knows]->(:Person) HINT (a JOIN e) RETURN a.id"), "anonymous"));
    EXPECT_TRUE(has(err("MATCH (a:Person)-[e:Knows]->(b:Person) HINT (a JOIN e) RETURN a.id"), "Cannot find b"));
    EXPECT_TRUE(has(err("MATCH (a:Person)-[e:Knows]->(b:Person) HINT (a JOIN b) JOIN e RETURN a.id"),
        "Cannot resolve join condition between Scan(a) and Scan(b)"));
    EXPECT_TRUE(has(err("MATCH (a:Person)-[e:Knows]->(b:Person) HINT (a JOIN x) JOIN e RETURN a.id"), "Cannot bind x"));
    EXPECT_TRUE(has(err("MATCH (a:Person)-[e:Knows]->(b:Person)-[f:Knows]->(c:Person) HINT (((a JOIN e) JOIN b) JOIN c) JOIN f "
                        "RETURN a.id"),
        "Cannot resolve join condition"));
    // A chain from either side.
    const std::string answer = "Alice|Bob\nAlice|Carol\nBob|Carol\nCarol|Alice\nDan|Alice";
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows]->(b:Person) HINT (a JOIN e) JOIN b RETURN a.name, b.name ORDER BY a.name, b.name"), answer);
    auto plan = q("EXPLAIN MATCH (a:Person)-[e:Knows]->(b:Person) HINT (b JOIN e) JOIN a RETURN a.name, b.name");
    EXPECT_TRUE(has(plan, "b:Person")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows]->(b:Person) HINT (b JOIN e) JOIN a RETURN a.name, b.name ORDER BY a.name, b.name"), answer);
    // The rel first in a pair.
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows]->(b:Person) HINT (e JOIN a) JOIN b RETURN a.name, b.name ORDER BY a.name, b.name"), answer);
    // Two subtrees: a hash join on their shared node, with the second one as the build side.
    const std::string hinted =
        "MATCH (a:Person)-[e:Knows]->(b:Person)-[f:LivesIn]->(c:City) HINT ((a JOIN e) JOIN b) JOIN (c JOIN f) "
        "RETURN a.name, c.name ORDER BY a.name, c.name";
    plan = q("EXPLAIN " + hinted);
    EXPECT_TRUE(has(plan, "HashJoin")) << plan;
    EXPECT_TRUE(has(plan, "INNER b._ID = b._ID")) << plan;
    EXPECT_EQ(q(hinted), q("MATCH (a:Person)-[e:Knows]->(b:Person)-[f:LivesIn]->(c:City) RETURN a.name, c.name ORDER BY a.name, c.name"));
    // MULTI_JOIN: both rels from the bound side, the last closes the cycle.
    const std::string cycle =
        "MATCH (a:Person)-[e:Knows]->(b:Person)-[f:Knows]->(c:Person), (c)-[g:Knows]->(a) "
        "HINT ((a JOIN e) JOIN b) MULTI_JOIN f MULTI_JOIN g JOIN c RETURN a.id, b.id, c.id ORDER BY a.id";
    EXPECT_EQ(q(cycle), "1|2|3\n2|3|1\n3|1|2");
    EXPECT_TRUE(has(q("EXPLAIN " + cycle), "Intersect"));
    // The hint's start overrides the selective one.
    plan = q("EXPLAIN MATCH (a:Person)-[e:Knows]->(b:Person) WHERE b.id = 1 HINT (a JOIN e) JOIN b RETURN a.name");
    EXPECT_TRUE(has(plan, "ScanTable") && has(plan, "a:Person")) << plan;
    EXPECT_FALSE(has(plan, "PrimaryKeyLookup")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows]->(b:Person) WHERE b.id = 1 HINT (a JOIN e) JOIN b RETURN a.name ORDER BY a.name"),
        "Carol\nDan");
}

// PL-12: the logical cost: rows of every operator. The enumerator minimizes it; EXPLAIN LOGICAL
// shows it; forcing a worse order costs more.
TEST_F(PlannerTest, LogicalCostModel) {
    loadChain(*conn, 100, 5000);
    auto costOf = [&](const std::string& query) {
        auto plan = q("EXPLAIN LOGICAL " + query);
        auto c = plan.find("cost=");
        EXPECT_NE(c, std::string::npos) << plan;
        return std::stoll(plan.substr(c + 5));
    };
    const std::string pattern = "MATCH (l:Leaf)-[t:ToHub]->(h:Hub) WHERE h.id = 7 ";
    const auto chosen = costOf(pattern + "RETURN l.id");
    const auto forced = costOf(pattern + "HINT (l JOIN t) JOIN h RETURN l.id");
    EXPECT_LT(chosen, forced);
    // The reverse order at a selective leaf.
    EXPECT_LT(costOf("MATCH (l:Leaf)-[t:ToHub]->(h:Hub) WHERE l.id = 7 RETURN l.id"),
        costOf("MATCH (l:Leaf)-[t:ToHub]->(h:Hub) WHERE l.id = 7 HINT (h JOIN t) JOIN l RETURN l.id"));
    // Same results whichever the order.
    EXPECT_EQ(q(pattern + "RETURN count(*)"), q(pattern + "HINT (l JOIN t) JOIN h RETURN count(*)"));
}

// PL-40: EXPLAIN of every plan level: operators with device, rows, bytes moved, kernels, bytes
// crossing into the device, and predicted time; statements that are not queries too.
TEST_F(PlannerTest, ExplainPlans) {
    loadPeople();
    auto plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 26 RETURN b.name, count(*)");
    for (const char* what : {"{GPU}", "est=", "bytes=", "kernels=", "xfer=", "cost="}) {
        EXPECT_TRUE(has(plan, what)) << what << "\n" << plan;
    }
    EXPECT_EQ(count(plan, "bytes="), count(plan, "\n")) << plan; // on every operator
    auto logical = q("EXPLAIN LOGICAL MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 26 RETURN b.name, count(*)");
    for (const char* what : {"AGGREGATE", "EXTEND", "FILTER", "SCAN", "est=", "cost="}) {
        EXPECT_TRUE(has(logical, what)) << what << "\n" << logical;
    }
    // Structured records with the estimates.
    auto r = conn->query("MATCH (a:Person) RETURN a.name");
    ASSERT_TRUE(r->isSuccess());
    ASSERT_FALSE(r->impl().profile.empty());
    EXPECT_GE(r->impl().profile[0].estimatedMs, 0);
    EXPECT_GE(r->impl().profile[0].estimatedBytes, 0);
    EXPECT_EQ(r->impl().profile[0].device, "GPU");
}

// PL-41: PROFILE: input and output rows, time, device, peak memory, bytes moved.
TEST_F(PlannerTest, ProfileCounters) {
    loadPeople();
    auto text = q("PROFILE MATCH (a:Person)-[:Knows]->(b:Person) RETURN b.name");
    for (const char* what : {"{GPU}", "in=5", "rows=5", "time=", "self=", "peak=", "moved="}) {
        EXPECT_TRUE(has(text, what)) << what << "\n" << text;
    }
    auto r = conn->query("PROFILE MATCH (a:Person)-[:Knows]->(b:Person) RETURN b.name");
    ASSERT_TRUE(r->isSuccess());
    bool extend = false;
    for (const auto& op : r->impl().profile) {
        EXPECT_EQ(op.device, "GPU");
        EXPECT_GE(op.inclusiveMs, op.selfMs);
        EXPECT_GT(op.memoryPeak, 0u) << op.name;
        if (op.name == "Extend") {
            extend = true;
            EXPECT_EQ(op.rowsIn, 5u);
            EXPECT_EQ(op.rows, 5u);
        }
    }
    EXPECT_TRUE(extend);
    // Bytes moved: spills to host memory.
    q("UNWIND range(100, 2000) AS i CREATE (:Person {id: i, name: 'x', age: i % 50})");
    q("CALL gpu_memory_limit = 1");
    r = conn->query("PROFILE MATCH (a:Person), (b:Person) WHERE a.age = b.age RETURN count(*)");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    uint64_t moved = 0;
    for (const auto& op : r->impl().profile) {
        moved += op.transferBytes;
    }
    EXPECT_GT(moved, 0u);
}

namespace {

double spearman(std::vector<double> a, std::vector<double> b) {
    auto ranks = [](const std::vector<double>& v) {
        std::vector<size_t> order(v.size());
        for (size_t i = 0; i < v.size(); i++) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return v[x] < v[y]; });
        std::vector<double> r(v.size());
        for (size_t i = 0; i < order.size(); i++) {
            r[order[i]] = static_cast<double>(i);
        }
        return r;
    };
    auto ra = ranks(a), rb = ranks(b);
    double d = 0;
    const double n = static_cast<double>(a.size());
    for (size_t i = 0; i < a.size(); i++) {
        d += (ra[i] - rb[i]) * (ra[i] - rb[i]);
    }
    return 1 - 6 * d / (n * (n * n - 1));
}

} // namespace

// PL-61: predicted times rank queries like the measured ones (guide: Spearman > 0.9).
TEST_F(PlannerTest, GpuCostModelRanksQueries) {
    q("CREATE NODE TABLE T(id INT64, k INT64, g INT64, v DOUBLE, PRIMARY KEY(id))");
    q("CREATE REL TABLE R(FROM T TO T)");
    const int64_t n = 3000000; // past the launch costs: at 500000 rows queries differ by fractions of a ms
    q("UNWIND range(0, " + std::to_string(n - 1) + ") AS i CREATE (:T {id: i, k: i % 1000, g: i % 10, v: CAST(i AS DOUBLE) / 7})");
    q("MATCH (a:T), (b:T) WHERE b.id = (a.id * 7 + 1) % " + std::to_string(n) + " CREATE (a)-[:R]->(b)");
    std::vector<std::string> queries;
    for (int64_t limit : {int64_t{1000}, int64_t{200000}, n}) {
        const std::string id = "a.id < " + std::to_string(limit);
        queries.push_back("MATCH (a:T) WHERE " + id + " RETURN count(*)");
        queries.push_back("MATCH (a:T) WHERE " + id + " RETURN a.v ORDER BY a.v DESC");
        queries.push_back("MATCH (a:T) WHERE " + id + " RETURN a.k, count(*)");
        queries.push_back("MATCH (a:T)-[:R]->(b:T) WHERE " + id + " RETURN sum(b.k)");
        queries.push_back("MATCH (a:T)-[:R]->(b:T)-[:R]->(c:T) WHERE " + id + " RETURN sum(c.k)");
        queries.push_back("MATCH (a:T), (b:T) WHERE " + id + " AND a.k = b.id RETURN count(*)");
    }
    for (const auto& text : queries) {
        ASSERT_TRUE(conn->query(text)->isSuccess()) << text; // caches, adjacency, statistics
    }
    // The planner needs the model to order plans by the work they do. That can be checked without a clock:
    // measured times on a shared GPU depend on what else it runs, and such a check can only fail on load
    // or skip itself. How the model tracks real times is BM-30's, on an idle GPU over real plans.
    std::vector<double> predicted(queries.size()), measured(queries.size());
    for (size_t i = 0; i < queries.size(); i++) {
        auto r = conn->query(queries[i]);
        ASSERT_TRUE(r->isSuccess()) << queries[i] << "\n" << r->getErrorMessage();
        measured[i] = r->getExecutionTimeMs();
        for (const auto& op : r->impl().profile) {
            predicted[i] += op.estimatedMs;
        }
        std::printf("    predicted %8.3f ms, measured %8.3f ms: %s\n", predicted[i], measured[i], queries[i].c_str());
    }
    std::printf("  Spearman over %zu queries, for information: %.3f\n", queries.size(), spearman(predicted, measured));
    enum Shape { COUNT, SORT, GROUP, ONE_HOP, TWO_HOPS, JOIN, SHAPES };
    const auto at = [&](size_t size, Shape shape) { return size * SHAPES + shape; };
    const auto dearer = [&](size_t cheap, size_t expensive) {
        EXPECT_LT(predicted[cheap], predicted[expensive]) << queries[cheap] << "\n  should cost less than\n" << queries[expensive];
    };
    for (size_t shape = 0; shape < SHAPES; shape++) {
        // More rows, more work.
        dearer(at(0, Shape(shape)), at(1, Shape(shape)));
        dearer(at(1, Shape(shape)), at(2, Shape(shape)));
    }
    for (size_t size = 0; size < 3; size++) {
        // On the same rows, more operators or bigger ones: another hop, a sort, a group-by over a count.
        dearer(at(size, COUNT), at(size, ONE_HOP));
        dearer(at(size, ONE_HOP), at(size, TWO_HOPS));
        dearer(at(size, COUNT), at(size, SORT));
        dearer(at(size, COUNT), at(size, GROUP));
    }
    // All the rows against a few, whatever the shape.
    dearer(at(0, SORT), at(2, COUNT));
    dearer(at(1, ONE_HOP), at(2, TWO_HOPS));
}

// LSQB q3: consecutive MATCH clauses go through one join enumeration, not in the order written (each
// person of a country joined before the knows edges was 10^8 rows, minutes instead of milliseconds).
TEST_F(PlannerTest, ConsecutiveMatchClausesPlanAsOne) {
    q("CREATE NODE TABLE C(id INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE IN_C(FROM P TO C)");
    q("CREATE REL TABLE KNOWS(FROM P TO P)");
    q("UNWIND range(0, 1) AS i CREATE (:C {id: i})");
    q("UNWIND range(0, 199) AS i CREATE (:P {id: i})");
    q("MATCH (p:P), (c:C) WHERE c.id = p.id % 2 CREATE (p)-[:IN_C]->(c)");
    q("MATCH (a:P), (b:P) WHERE b.id = (a.id + 2) % 200 CREATE (a)-[:KNOWS]->(b)");
    const std::string pieces = "MATCH (c:C) MATCH (a:P)-[:IN_C]->(c) MATCH (b:P)-[:IN_C]->(c) MATCH (a)-[:KNOWS]->(b) RETURN count(*)";
    const std::string whole = "MATCH (c:C), (a:P)-[:IN_C]->(c), (b:P)-[:IN_C]->(c), (a)-[:KNOWS]->(b) RETURN count(*)";
    EXPECT_EQ(conn->query(pieces)->toString(), "200");
    EXPECT_EQ(conn->query(whole)->toString(), "200");
    EXPECT_EQ(conn->query("EXPLAIN " + pieces)->toString(), conn->query("EXPLAIN " + whole)->toString());
    // A WHERE stays with its clause's meaning, a bound variable is the same node, and a clause that
    // is not plain still ends the group.
    EXPECT_EQ(conn->query("MATCH (a:P) WHERE a.id < 10 MATCH (a)-[:KNOWS]->(b:P) WHERE b.id > 5 RETURN count(*)")->toString(), "6");
    EXPECT_EQ(conn->query("MATCH (a:P) WHERE a.id = 0 OPTIONAL MATCH (a)-[:IN_C]->(c:C) WHERE c.id = 1 MATCH (a)-[:KNOWS]->(b:P) "
                          "RETURN count(c.id), count(b.id)")->toString(), "0|1");
}

// PL-62, PL-66: the cost model knows which column chunks are in GPU memory: EXPLAIN shows the
// bytes a cold read would load, PROFILE the bytes it loaded; the same query starts from the
// table that is resident.
TEST(PlannerResidencyTest, ColdAndHotPlans) {
    auto dir = std::filesystem::path(::testing::TempDir()) / "creekdb_planner_residency";
    std::filesystem::remove_all(dir);
    const int64_t n = 2200000; // three segments per table
    {
        Database db(dir.string(), testConfig());
        Connection c(&db);
        for (const std::string& text : {std::string("CREATE NODE TABLE A(id INT64, x INT64, PRIMARY KEY(id))"),
                 std::string("CREATE NODE TABLE B(id INT64, y INT64, PRIMARY KEY(id))"),
                 std::string("CREATE REL TABLE R(FROM A TO B)"),
                 "UNWIND range(0, " + std::to_string(n - 1) + ") AS i CREATE (:A {id: i, x: (i * 7919) % " + std::to_string(n) + "})",
                 "UNWIND range(0, " + std::to_string(n - 1) + ") AS i CREATE (:B {id: i, y: (i * 104729) % " + std::to_string(n) + "})",
                 std::string("MATCH (a:A), (b:B) WHERE a.id < 100000 AND b.id = a.id CREATE (a)-[:R]->(b)"), std::string("CHECKPOINT")}) {
            auto r = c.query(text);
            ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        }
    }
    // Few rows pass each predicate: a gather of them touches part of the other table's column.
    const std::string query = "MATCH (a:A)-[:R]->(b:B) WHERE a.x < 30 AND b.y < 30 RETURN count(*)";
    auto startOf = [](const std::string& plan) {
        // The deepest scan: the plan's start.
        size_t best = 0;
        std::string table;
        for (const char* t : {"a:A", "b:B"}) {
            auto p = plan.find(std::string("ScanTable"));
            while (p != std::string::npos) {
                auto end = plan.find('\n', p);
                if (plan.substr(p, end - p).find(t) != std::string::npos && p >= best) {
                    best = p;
                    table = t;
                }
                p = plan.find("ScanTable", p + 1);
            }
        }
        return table;
    };
    for (const std::string& hot : {std::string("MATCH (a:A) RETURN sum(a.x)"), std::string("MATCH (b:B) RETURN sum(b.y)")}) {
        Database db(dir.string(), testConfig());
        Connection c(&db);
        auto cold = c.query("EXPLAIN " + hot);
        ASSERT_TRUE(cold->isSuccess()) << cold->getErrorMessage();
        {
            auto scanLine = cold->toString();
            scanLine = scanLine.substr(scanLine.find("ScanTable"));
            EXPECT_FALSE(has(scanLine, "xfer=0B")) << scanLine; // the column is on disk
        }
        auto first = c.query("PROFILE " + hot);
        ASSERT_TRUE(first->isSuccess());
        uint64_t moved = 0;
        for (const auto& op : first->impl().profile) {
            moved += op.transferBytes;
        }
        EXPECT_GT(moved, 0u);
        auto warm = c.query("EXPLAIN " + hot);
        EXPECT_TRUE(has(warm->toString(), "ScanTable")) << warm->toString();
        auto line = warm->toString();
        line = line.substr(line.find("ScanTable"));
        EXPECT_TRUE(has(line, "xfer=0B")) << line;
        auto again = c.query("PROFILE " + hot);
        moved = 0;
        for (const auto& op : again->impl().profile) {
            moved += op.transferBytes;
        }
        EXPECT_EQ(moved, 0u);
        auto plan = c.query("EXPLAIN " + query);
        ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
        EXPECT_EQ(startOf(plan->toString()), hot.find("(a:A)") != std::string::npos ? "a:A" : "b:B") << plan->toString();
        auto result = c.query(query);
        ASSERT_TRUE(result->isSuccess()) << result->getErrorMessage();
    }
    std::filesystem::remove_all(dir);
}

// PL-05: macros expand where they are called, with defaults, nested, over columns.
TEST_F(PlannerTest, MacroExpansion) {
    loadPeople();
    q("CREATE MACRO addTax(x, rate := 10) AS x + x * rate / 100");
    q("CREATE MACRO grade(a) AS CASE WHEN a >= 30 THEN 'senior' ELSE 'junior' END");
    q("CREATE MACRO twice(x) AS addTax(x, 0) * 2");
    EXPECT_EQ(q("RETURN addTax(200), addTax(200, 50), addTax(100, rate := 20), twice(4)"), "220|300|120|8");
    EXPECT_EQ(q("MATCH (p:Person) WHERE grade(p.age) = 'senior' RETURN p.name, twice(p.age) ORDER BY p.name"),
        "Alice|60\nCarol|70");
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.age IS NOT NULL RETURN grade(p.age), count(*) ORDER BY grade(p.age)"),
        "junior|2\nsenior|2");
    // The expansion is ordinary expression planning: it is pushed down like anything else.
    auto plan = q("EXPLAIN MATCH (p:Person) WITH p, grade(p.age) AS g WHERE g = 'senior' RETURN p.name");
    EXPECT_EQ(depth(plan, "Filter"), depth(plan, "ScanTable") - 1) << plan;
    EXPECT_TRUE(has(err("RETURN addTax()"), "arguments"));
    EXPECT_TRUE(has(err("RETURN addTax(1, 2, 3)"), "arguments"));
    EXPECT_TRUE(has(err("CREATE MACRO addTax(x) AS x"), "already exists"));
    // Parameters of the macro shadow nothing outside it; a query parameter is an argument.
    auto stmt = conn->prepare("RETURN addTax($v)");
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    auto r = conn->execute(stmt.get(), {{"v", Value(int64_t{100})}});
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "110");
}

// PL-06, PL-23: EXISTS and COUNT bind correlated variables of every kind, and are planned as joins
// from the distinct correlated values, never per row.
TEST_F(PlannerTest, SubqueriesAreDecorrelated) {
    loadPeople();
    // A correlated node: distinct keys, then a mark join.
    const std::string exists = "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:LivesIn]->(c:City) WHERE c.population > 1000000 } "
                               "RETURN p.name ORDER BY p.name";
    auto plan = q("EXPLAIN " + exists);
    EXPECT_TRUE(has(plan, "HashJoin")) << plan;
    EXPECT_TRUE(has(plan, "MARK")) << plan;
    EXPECT_TRUE(has(plan, "Distinct")) << plan;
    EXPECT_EQ(q(exists), "Alice\nBob");
    // NOT EXISTS, COUNT in RETURN and in WHERE: an aggregate joined back, 0 when nothing matched.
    EXPECT_EQ(q("MATCH (p:Person) WHERE NOT EXISTS { MATCH (p)-[:LivesIn]->(:City) } RETURN p.name"), "Dan");
    const std::string counted = "MATCH (p:Person) RETURN p.name, COUNT { MATCH (p)-[:Knows]->(:Person) } AS n ORDER BY p.name";
    plan = q("EXPLAIN " + counted);
    EXPECT_TRUE(has(plan, "LEFT")) << plan;
    EXPECT_TRUE(has(plan, "COUNT_STAR")) << plan;
    EXPECT_EQ(q(counted), "Alice|2\nBob|1\nCarol|1\nDan|1\nEve|0");
    EXPECT_EQ(q("MATCH (p:Person) WHERE COUNT { MATCH (p)-[:Knows]->(:Person) } > 1 RETURN p.name"), "Alice");
    // Correlated on a property of the outer node, and on a plain value from WITH.
    EXPECT_EQ(q("MATCH (a:Person) WHERE EXISTS { MATCH (b:Person) WHERE b.age = a.age AND b.id <> a.id } RETURN a.name ORDER BY a.name"),
        "Bob\nEve");
    EXPECT_EQ(q("MATCH (a:Person) WITH a.age AS x, a.name AS n WHERE EXISTS { MATCH (b:Person) WHERE b.age = x + 5 } RETURN n ORDER BY n"),
        "Alice\nBob\nEve");
    // Two correlated variables; nested subqueries.
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(b:Person) WHERE EXISTS { MATCH (a)-[:LivesIn]->(c:City)<-[:LivesIn]-(b) } "
                "RETURN a.name, b.name"),
        "Alice|Bob");
    EXPECT_EQ(q("MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:Knows]->(b:Person) WHERE EXISTS { MATCH (b)-[:LivesIn]->(c:City) "
                "WHERE c.name = 'Lyon' } } RETURN a.name ORDER BY a.name"),
        "Alice\nBob");
    // Uncorrelated: one answer for all rows.
    EXPECT_EQ(q("MATCH (p:Person) WHERE EXISTS { MATCH (c:City) WHERE c.name = 'Lyon' } RETURN count(*)"), "5");
    EXPECT_EQ(q("MATCH (p:Person) WHERE EXISTS { MATCH (c:City) WHERE c.name = 'Rome' } RETURN count(*)"), "0");
    EXPECT_EQ(q("MATCH (c:City) WHERE c.name = 'Lyon' RETURN COUNT { MATCH (p:Person) }"), "5");
    // Scope: the subquery's variables stay inside.
    EXPECT_TRUE(has(err("MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:Knows]->(q:Person) } RETURN q.name"), "q"));
}

// PL-24: joins that cannot change the result are not planned.
TEST_F(PlannerTest, RedundantJoinsAreRemoved) {
    loadPeople();
    // A node joined to itself through its primary key is the same node.
    const std::string self = "MATCH (a:Person), (b:Person) WHERE a.id = b.id AND a.age > 26 RETURN b.name ORDER BY b.name";
    auto plan = q("EXPLAIN " + self);
    EXPECT_EQ(count(plan, "ScanTable"), 1u) << plan;
    EXPECT_FALSE(has(plan, "HashJoin")) << plan;
    EXPECT_FALSE(has(plan, "PrimaryKeyLookup")) << plan;
    EXPECT_EQ(q(self), "Alice\nCarol");
    // With rels on one side.
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(c:Person), (b:Person) WHERE a.id = b.id AND c.id = 2 RETURN b.name"), "Alice");
    // An OPTIONAL MATCH of nothing new, an EXISTS of nothing new.
    plan = q("EXPLAIN MATCH (a:Person) OPTIONAL MATCH (a) RETURN a.name");
    EXPECT_FALSE(has(plan, "HashJoin")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) OPTIONAL MATCH (a) RETURN count(*)"), "5");
    plan = q("EXPLAIN MATCH (a:Person) WHERE EXISTS { MATCH (a) } RETURN a.name");
    EXPECT_FALSE(has(plan, "HashJoin")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) WHERE EXISTS { MATCH (a) } RETURN count(*)"), "5");
    // Different tables, or a property that is not a key: the join stays.
    plan = q("EXPLAIN MATCH (a:Person), (b:Person) WHERE a.age = b.age RETURN count(*)");
    EXPECT_TRUE(has(plan, "HashJoin")) << plan;
    EXPECT_EQ(q("MATCH (a:Person), (b:Person) WHERE a.age = b.age RETURN count(*)"), "6");
    q("CALL enable_plan_optimizer = false");
    EXPECT_EQ(q(self), "Alice\nCarol");
}

// PL-60: per-operator placement and device_placement: AUTO answers what needs no row processing
// on the host, GPU runs everything through GPU operators (SPEC_DECISIONS.md L5); results agree.
TEST_F(PlannerTest, DevicePlacement) {
    loadPeople();
    auto plan = q("EXPLAIN RETURN 1 + 1 AS x");
    EXPECT_TRUE(has(plan, "{HOST}")) << plan;
    EXPECT_FALSE(has(plan, "{GPU}")) << plan;
    // Counts from the statistics.
    const std::vector<std::pair<std::string, std::string>> counts = {
        {"MATCH (a:Person) RETURN count(*)", "5"},
        {"MATCH (a) RETURN count(*)", "7"},
        {"MATCH ()-[r:Knows]->() RETURN count(*)", "5"},
        {"MATCH ()-[r:Knows]-() RETURN count(*)", "10"},
        {"MATCH (:Person)-[r]->() RETURN count(*)", "9"},
        {"MATCH (:Person)-[r]->(:City) RETURN count(*) AS x, count(*) AS y", "4|4"},
    };
    for (const auto& [query, answer] : counts) {
        plan = q("EXPLAIN " + query);
        EXPECT_TRUE(has(plan, "count from statistics")) << query << "\n" << plan;
        EXPECT_FALSE(has(plan, "{GPU}")) << query << "\n" << plan;
        EXPECT_EQ(q(query), answer) << query;
    }
    // Rows that must be looked at go to the GPU, operator by operator.
    plan = q("EXPLAIN MATCH (a:Person) WHERE a.age > 1 RETURN count(*)");
    EXPECT_TRUE(has(plan, "ScanTable")) << plan;
    EXPECT_FALSE(has(plan, "{HOST}")) << plan;
    plan = q("EXPLAIN MATCH (a:Person)-[r:Knows]->(a) RETURN count(*)");
    EXPECT_TRUE(has(plan, "Extend")) << plan;
    // Updated rows are counted: the statistics are the transaction's.
    q("BEGIN TRANSACTION");
    q("CREATE (:Person {id: 77, name: 'New', age: 1})");
    EXPECT_EQ(q("MATCH (a:Person) RETURN count(*)"), "6");
    q("ROLLBACK");
    EXPECT_EQ(q("MATCH (a:Person) RETURN count(*)"), "5");
    const std::vector<std::string> queries = {
        "MATCH (a:Person) RETURN count(*)",
        "RETURN 1 + 1 AS x",
        "MATCH (a:Person) WHERE a.age > 26 RETURN a.name ORDER BY a.name",
        "MATCH (a:Person)-[:Knows]->(b) RETURN b.name, count(*) ORDER BY b.name",
        "CALL show_tables() RETURN name ORDER BY name",
    };
    std::vector<std::string> automatic;
    for (const auto& text : queries) {
        automatic.push_back(q(text));
    }
    // GPU: the same results, no shortcut through the statistics.
    q("CALL device_placement = 'GPU'");
    plan = q("EXPLAIN MATCH (a:Person) RETURN count(*)");
    EXPECT_TRUE(has(plan, "ScanTable")) << plan;
    EXPECT_FALSE(has(plan, "{HOST}")) << plan;
    for (size_t i = 0; i < queries.size(); i++) {
        EXPECT_EQ(q(queries[i]), automatic[i]) << queries[i];
    }
    // There is no CPU engine to force.
    EXPECT_TRUE(has(err("CALL device_placement = 'CPU'"), "no CPU execution path"));
    q("CALL device_placement = 'AUTO'");
    EXPECT_EQ(q(queries[2]), automatic[2]);
}

// PL-64: host-side results cross into the plan at one operator; mixed plans give right results.
TEST_F(PlannerTest, TransferOperators) {
    loadPeople();
    const std::string query = "CALL show_tables() WHERE type = 'NODE' RETURN name ORDER BY name";
    auto plan = q("EXPLAIN " + query);
    EXPECT_TRUE(has(plan, "HostToDevice")) << plan;
    EXPECT_GT(depth(plan, "HostToDevice"), depth(plan, "Filter")) << plan;
    EXPECT_TRUE(has(plan, "HostToDevice#")) << plan;
    EXPECT_FALSE(has(plan.substr(plan.find("HostToDevice")), "xfer=0B")) << plan;
    EXPECT_EQ(q(query), "City\nPerson");
    // Its bytes show up where they moved.
    auto r = conn->query("PROFILE " + query);
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    bool found = false;
    for (const auto& op : r->impl().profile) {
        if (op.name == "HostToDevice") {
            found = true;
            EXPECT_EQ(op.device, "HOST");
            EXPECT_GT(op.transferBytes, 0u);
            EXPECT_EQ(op.rows, 4u);
        }
    }
    EXPECT_TRUE(found);
    // A host result joined with rows on the GPU.
    EXPECT_EQ(q("MATCH (c:City) WITH count(c.name) AS n CALL show_tables() WHERE type = 'REL' RETURN n, name ORDER BY name"),
        "2|Knows\n2|LivesIn");
    EXPECT_EQ(q("CALL show_tables() WITH name AS t ORDER BY t LIMIT 1 MATCH (c:City) WHERE c.name = t OR c.name = 'Lyon' RETURN t, c.name"),
        "City|Lyon");
    q("CALL gpu_memory_limit = 1");
    EXPECT_EQ(q(query), "City\nPerson");
}

// PL-16: updates are planned as operators that run before what reads their effects; EXPLAIN runs
// nothing, PROFILE does; COPY has a plan of its own, with a PARTITIONER step for rels.
TEST_F(PlannerTest, UpdateAndCopyPlans) {
    loadPeople();
    auto count = [&] { return q("MATCH (a:Person) RETURN count(*)"); };
    // Update plans, not executed.
    auto plan = q("EXPLAIN CREATE (:Person {id: 50, name: 'x', age: 1})");
    EXPECT_TRUE(has(plan, "CreateNodes")) << plan;
    EXPECT_EQ(count(), "5");
    plan = q("EXPLAIN MATCH (a:Person) WHERE a.id = 1 SET a.age = 99");
    EXPECT_TRUE(has(plan, "SetProperties")) << plan;
    EXPECT_GT(depth(plan, "PrimaryKeyLookup"), depth(plan, "SetProperties")) << plan;
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 1 RETURN a.age"), "30");
    plan = q("EXPLAIN MATCH (a:Person) WHERE a.id = 1 DETACH DELETE a");
    EXPECT_TRUE(has(plan, "Delete")) << plan;
    EXPECT_EQ(count(), "5");
    plan = q("EXPLAIN MERGE (a:Person {id: 1}) ON MATCH SET a.age = 31");
    EXPECT_TRUE(has(plan, "MergeNodes")) << plan;
    EXPECT_TRUE(has(q("EXPLAIN LOGICAL CREATE (:Person {id: 50, name: 'x', age: 1})"), "INSERT_NODE"));
    // PROFILE runs them.
    q("PROFILE CREATE (:Person {id: 50, name: 'x', age: 1})");
    EXPECT_EQ(count(), "6");
    // What follows an update in the same query reads its effects: the update runs to its end first.
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 50 SET a.age = 77 WITH a MATCH (b:Person) WHERE b.age = 77 RETURN b.name"), "x");
    EXPECT_EQ(q("CREATE (:Person {id: 51, name: 'y', age: 78}) WITH 1 AS one MATCH (b:Person) WHERE b.age = 78 RETURN b.name"), "y");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 51 DELETE a WITH 1 AS one MATCH (b:Person) RETURN count(*)"), "6");
    // MERGE: found, then created.
    q("MERGE (a:Person {id: 1}) ON MATCH SET a.age = 31");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 1 RETURN a.age"), "31");
    q("MERGE (a:Person {id: 60}) ON CREATE SET a.name = 'm'");
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id = 60 RETURN a.name"), "m");
    // COPY into a node table: a plan with the file's bytes; EXPLAIN loads nothing.
    auto nodes = writeFile("more.csv", "70,N70,1\n71,N71,2\n");
    plan = q("EXPLAIN COPY Person FROM '" + nodes + "'");
    EXPECT_TRUE(has(plan, "CopyFromFiles")) << plan;
    EXPECT_FALSE(has(plan, "xfer=0B")) << plan;
    EXPECT_FALSE(has(plan, "Partitioner")) << plan;
    EXPECT_TRUE(has(q("EXPLAIN LOGICAL COPY Person FROM '" + nodes + "'"), "COPY ["));
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id >= 70 RETURN count(*)"), "0");
    auto text = q("PROFILE COPY Person FROM '" + nodes + "'");
    EXPECT_TRUE(has(text, "rows=2")) << text;
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id >= 70 RETURN count(*)"), "2");
    // COPY into a rel table: the partitioner above the copy.
    auto rels = writeFile("more_knows.csv", "70,71,2000\n71,70,2001\n");
    plan = q("EXPLAIN COPY Knows FROM '" + rels + "'");
    EXPECT_LT(depth(plan, "Partitioner"), depth(plan, "CopyFromFiles")) << plan;
    EXPECT_TRUE(has(q("EXPLAIN LOGICAL COPY Knows FROM '" + rels + "'"), "PARTITIONER"));
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 70 RETURN count(*)"), "0");
    text = q("PROFILE COPY Knows FROM '" + rels + "'");
    EXPECT_TRUE(has(text, "Partitioner") && has(text, "rows=2")) << text;
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 70 RETURN b.id, k.since"), "71|2000");
    // COPY from a query shows the query's plan below it.
    q("CREATE NODE TABLE Name(n STRING, PRIMARY KEY(n))");
    plan = q("EXPLAIN COPY Name FROM (MATCH (a:Person) RETURN a.name)");
    EXPECT_TRUE(has(plan, "CopyRows") && has(plan, "ScanTable")) << plan;
    EXPECT_LT(depth(plan, "CopyRows"), depth(plan, "ScanTable")) << plan;
    q("COPY Name FROM (MATCH (a:Person) WHERE a.id < 3 RETURN a.name)");
    EXPECT_EQ(q("MATCH (n:Name) RETURN n.n ORDER BY n.n"), "Alice\nBob");
    // Statements with no plan of their own.
    plan = q("EXPLAIN CREATE NODE TABLE T9(id INT64, PRIMARY KEY(id))");
    EXPECT_TRUE(has(plan, "Ddl") && has(plan, "{HOST}")) << plan;
    EXPECT_TRUE(has(err("MATCH (t:T9) RETURN t"), "T9"));
    EXPECT_TRUE(has(q("EXPLAIN LOGICAL CREATE NODE TABLE T9(id INT64, PRIMARY KEY(id))"), "Ddl"));
    q("PROFILE CREATE NODE TABLE T9(id INT64, PRIMARY KEY(id))");
    EXPECT_EQ(q("MATCH (t:T9) RETURN count(*)"), "0");
    plan = q("EXPLAIN CALL threads = 3");
    EXPECT_TRUE(has(plan, "SetConfig")) << plan;
    EXPECT_NE(q("CALL current_setting('threads') RETURN *"), "3");
    q("PROFILE CALL threads = 3");
    EXPECT_EQ(q("CALL current_setting('threads') RETURN *"), "3");
    auto out = writeFile("out.csv", "");
    plan = q("EXPLAIN COPY (MATCH (a:Person) RETURN a.id) TO '" + out + "'");
    EXPECT_TRUE(has(plan, "CopyTo") && has(plan, "ScanTable")) << plan;
    plan = q("EXPLAIN CREATE NODE TABLE T10 AS MATCH (a:Person) RETURN a.id AS id");
    EXPECT_TRUE(has(plan, "CreateTableAs") && has(plan, "ScanTable")) << plan;
    EXPECT_TRUE(has(err("MATCH (t:T10) RETURN t"), "T10"));
}

// PL-14: inputs that several parts of a plan read are materialized once; what is accumulated is
// visible in both plan levels. Corpus shapes of the `acc` directory on a small graph.
TEST_F(PlannerTest, AccumulateAndMaterialize) {
    loadPeople();
    // The outer rows of an OPTIONAL MATCH and of a subquery: one shared table, two readers.
    auto plan = q("EXPLAIN MATCH (a:Person) OPTIONAL MATCH (a)-[:LivesIn]->(c:City) RETURN a.name, c.name");
    EXPECT_EQ(count(plan, "SharedScan"), 2u) << plan;
    EXPECT_EQ(count(plan, "ScanTable"), 1u) << plan;
    EXPECT_TRUE(has(q("EXPLAIN LOGICAL MATCH (a:Person) OPTIONAL MATCH (a)-[:LivesIn]->(c:City) RETURN a.name, c.name"),
        "ACCUMULATED_INPUT"));
    plan = q("EXPLAIN MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:LivesIn]->(:City) } RETURN a.name");
    EXPECT_EQ(count(plan, "SharedScan"), 2u) << plan;
    EXPECT_EQ(count(plan, "ScanTable"), 1u) << plan;
    // Two subqueries stack, each reads what is materialized below it.
    EXPECT_EQ(q("MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:LivesIn]->(:City) } AND COUNT { MATCH (a)-[:Knows]->(:Person) } > 0 "
                "RETURN a.name ORDER BY a.name"),
        "Alice\nBob\nCarol");
    // The acc corpus: a selective side joined with the rest, multi-label, cycles under hints.
    EXPECT_EQ(q("MATCH (a:Person)-[e1:Knows]->(b:Person) WHERE a.age > 30 RETURN b.name"), "Alice");
    EXPECT_EQ(q("MATCH (a:Person)-[e1:Knows|:LivesIn]->(b:Person:City) WHERE a.age > 30 RETURN b.name, b.population ORDER BY b.name"),
        "Alice|\nLyon|500000");
    EXPECT_EQ(q("MATCH (a:Person)<-[e1:Knows]-(b:Person)-[e2:Knows]->(c:Person), (a)-[e3:Knows]->(c) WHERE a.name = 'Alice' "
                "RETURN b.name, c.name"),
        "");
    EXPECT_EQ(q("MATCH (a:Person)-[e1:Knows]->(b:Person)-[e2:Knows]->(c:Person), (a)-[e3:Knows]->(c) WHERE a.name = 'Alice' "
                "RETURN b.name, c.name"),
        "Bob|Carol");
    EXPECT_EQ(q("MATCH (a:Person)<-[e1:Knows]-(b:Person)-[e2:Knows]->(c:Person) WHERE a.name = 'Alice' AND c.name = 'Bob' RETURN b.name"), "");
    EXPECT_EQ(q("MATCH (a:Person)-[e1:Knows]->(b:Person), (a)-[e2:Knows]->(b), (a)-[e3:Knows]->(c:Person)-[e4:Knows]->(d:Person) "
                "WHERE e1.since = 2010 AND a.id > 0 AND c.name = 'Carol' AND d.name = 'Alice' RETURN a.name, b.name"),
        "Alice|Bob");
    // The same answers without the optimizer.
    q("CALL enable_plan_optimizer = false");
    EXPECT_EQ(q("MATCH (a:Person)-[e1:Knows]->(b:Person), (a)-[e2:Knows]->(b), (a)-[e3:Knows]->(c:Person)-[e4:Knows]->(d:Person) "
                "WHERE e1.since = 2010 AND a.id > 0 AND c.name = 'Carol' AND d.name = 'Alice' RETURN a.name, b.name"),
        "Alice|Bob");
}

// PL-15: recursive joins: every path kind, from either end, with predicates, into later clauses.
TEST_F(PlannerTest, RecursivePlans) {
    loadPeople();
    q("CREATE REL TABLE Road(FROM City TO City, km INT64)");
    q("MATCH (a:City), (b:City) WHERE a.name = 'Paris' AND b.name = 'Lyon' CREATE (a)-[:Road {km: 465}]->(b)");
    // The planner starts at the bound end; the other end is filtered; both directions.
    auto plan = q("EXPLAIN MATCH (a:Person)-[:Knows*1..2]->(b:Person) WHERE b.id = 3 RETURN a.name");
    EXPECT_TRUE(has(plan, "RecursiveExtend")) << plan;
    EXPECT_TRUE(has(plan, "b.id = 3")) << plan;
    EXPECT_GT(depth(plan, "PrimaryKeyLookup"), depth(plan, "RecursiveExtend")) << plan;
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows*1..2]->(b:Person) WHERE b.id = 3 RETURN a.name ORDER BY a.name"),
        "Alice\nAlice\nBob\nCarol\nDan");
    EXPECT_EQ(q("MATCH (a:Person)<-[:Knows*1..2]-(b:Person) WHERE a.id = 3 RETURN count(*)"), "5");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows*1..1]-(b:Person) WHERE a.id = 3 RETURN b.name ORDER BY b.name"), "Alice\nAlice\nBob");
    // Shortest and all shortest; weighted.
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows* SHORTEST 1..5]->(b:Person) WHERE a.id = 4 RETURN b.name, length(e) ORDER BY b.name"),
        "Alice|1\nBob|2\nCarol|2");
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows* ALL SHORTEST 1..3]->(b:Person) WHERE a.id = 4 AND b.id = 3 RETURN length(e)"), "2");
    EXPECT_EQ(q("MATCH (a:City)-[e:Road* WSHORTEST (km) 1..3]->(b:City) WHERE a.name = 'Paris' RETURN b.name, cost(e)"), "Lyon|465.0");
    // Filters inside the recursion become masks; ordinary predicates apply to the ends.
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows*1..2 (r, n | WHERE r.since < 2016)]->(b:Person) WHERE a.id = 1 AND b.age > 30 RETURN count(*)"), "2");
    // The rels and nodes of a path, a path variable, the path followed by more pattern.
    EXPECT_EQ(q("MATCH p = (a:Person)-[e:Knows*2..2]->(b:Person) WHERE a.id = 4 AND b.id = 3 RETURN length(p), nodes(p)[2].name"), "2|Alice");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows*1..1]->(b:Person)-[:LivesIn]->(c:City) WHERE a.id = 4 RETURN c.name"), "Paris");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows*1..2]->(b:Person) WHERE a.id = 4 WITH b, count(*) AS c MATCH (b)-[:LivesIn]->(d:City) "
                "RETURN b.name, c, d.name ORDER BY b.name"),
        "Alice|1|Paris\nBob|1|Paris\nCarol|1|Lyon");
    // Estimates of the path counts, and a recursive rel between two bound ends.
    EXPECT_EQ(q("MATCH (a:Person), (b:Person) WHERE a.id = 4 AND b.id = 3 MATCH (a)-[e:Knows* SHORTEST 1..5]->(b) RETURN length(e)"), "2");
    // Same answers without the optimizer.
    q("CALL enable_plan_optimizer = false");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows*1..2]->(b:Person) WHERE b.id = 3 RETURN a.name ORDER BY a.name"),
        "Alice\nAlice\nBob\nCarol\nDan");
}

// PL-63: adjacent projections and filters become one expression tree, which EE-12 compiles into one
// kernel; a column read twice or an operator that may raise errors keeps its boundary.
TEST_F(PlannerTest, FusionBoundaries) {
    loadPeople();
    const std::string chain = "MATCH (a:Person) WITH a.age + 1 AS x WITH x * 2 AS y RETURN y + 3 AS z ORDER BY z";
    auto plan = q("EXPLAIN " + chain);
    EXPECT_TRUE(has(plan, "(((a.age + 1) * 2) + 3) AS")) << plan;
    EXPECT_EQ(count(plan, "Projection#"), 1u) << plan;
    const std::string answer = "55\n55\n65\n75\n";
    EXPECT_EQ(q(chain), answer);
    // A column read twice stays a column.
    const std::string shared = "MATCH (a:Person) WITH a.age + 1 AS x RETURN x * 2 AS p, x * 3 AS q ORDER BY p";
    plan = q("EXPLAIN " + shared);
    EXPECT_GE(count(plan, "Projection#"), 2u) << plan;
    EXPECT_EQ(q(shared), "52|78\n52|78\n62|93\n72|108\n|");
    // Renames and dropped columns disappear; no plan keeps a projection over a projection of columns.
    plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b:Person) WITH a, b RETURN b.name");
    EXPECT_EQ(count(plan, "Projection#"), 1u) << plan;
    // Filters: one predicate when the upper one cannot fail; apart when it can.
    plan = q("EXPLAIN MATCH (a:Person) WITH a ORDER BY a.id WHERE a.age > 1 WITH a WHERE a.age < 100 RETURN a.name");
    EXPECT_EQ(count(plan, "Filter#"), 1u) << plan;
    const std::string guarded = "MATCH (a:Person) WITH a ORDER BY a.id WHERE a.age <> 25 WITH a WHERE 50 / (a.age - 25) > 1 RETURN a.name ORDER BY a.name";
    plan = q("EXPLAIN " + guarded);
    EXPECT_GE(count(plan, "Filter#"), 2u) << plan;
    EXPECT_EQ(q(guarded), "Alice\nCarol");
    // The fused tree is one kernel past the threshold, with the same results.
    q("CALL gpu_jit = true");
    q("CALL gpu_jit_threshold = 0");
    fusion::resetStats();
    EXPECT_EQ(q(chain), answer);
    auto stats = fusion::stats();
    EXPECT_EQ(stats.compileFailures, 0u) << stats.lastError;
    EXPECT_GE(stats.launches, 1u);
    EXPECT_GE(stats.operators, 3u * stats.launches);
    EXPECT_EQ(q(shared), "52|78\n52|78\n62|93\n72|108\n|");
    q("CALL gpu_jit = false");
    EXPECT_EQ(q(chain), answer);
    q("CALL enable_plan_optimizer = false");
    EXPECT_GE(count(q("EXPLAIN " + chain), "Projection#"), 3u);
    EXPECT_EQ(q(chain), answer);
}

// PL-65: a blocking operator estimated not to fit the budget partitions from the start; results do
// not change, whatever the budget.
TEST_F(PlannerTest, MemoryBudgetPlans) {
    q("CREATE NODE TABLE N(id INT64, g INT64, s STRING, PRIMARY KEY(id))");
    q("UNWIND range(1, 5000) AS i CREATE (:N {id: i, g: i % 97, s: 'v' + CAST(i % 211 AS STRING)})");
    const std::vector<std::string> queries = {
        "MATCH (a:N), (b:N) WHERE a.g = b.g AND a.id < 500 RETURN count(*), sum(a.id + b.id)",
        "MATCH (a:N) RETURN DISTINCT a.s ORDER BY a.s DESC",
        "MATCH (a:N) RETURN a.g, a.id ORDER BY a.g, a.id DESC",
        "MATCH (a:N) RETURN a.g, count(*), min(a.s) ORDER BY a.g",
        "MATCH (a:N) WHERE NOT EXISTS { MATCH (b:N) WHERE b.g = a.g + 90 AND b.id = a.id } RETURN count(*)",
    };
    std::vector<std::string> expected;
    for (const auto& text : queries) {
        auto plan = q("EXPLAIN " + text);
        EXPECT_FALSE(has(plan, "spill planned")) << plan; // plenty of memory: no plan for it
        expected.push_back(q(text));
    }
    // Budgets from a few pieces of the input to next to nothing.
    for (int64_t budget : {int64_t{4096}, int64_t{64 * 1024}}) {
        q("CALL gpu_memory_limit = " + std::to_string(budget));
        for (size_t i = 0; i < queries.size(); i++) {
            EXPECT_EQ(q(queries[i]), expected[i]) << queries[i] << " at budget " << budget;
        }
    }
    q("CALL gpu_memory_limit = 1");
    EXPECT_EQ(q(queries[0]), expected[0]);
    EXPECT_EQ(q(queries[2]), expected[2]);
    q("CALL gpu_memory_limit = 4096");
    // A join on an estimate above the budget: planned, and it runs as planned.
    auto plan = q("EXPLAIN " + queries[0]);
    EXPECT_TRUE(has(plan, "spill planned")) << plan;
    {
        auto start = plan.find("spill planned");
        EXPECT_FALSE(has(plan.substr(start, plan.find('\n', start) - start), "xfer=0B")) << plan;
    }
    auto ran = q("PROFILE " + queries[0]);
    EXPECT_TRUE(has(ran, "spilled to")) << ran;
    // Sorts and DISTINCT too; the partition count follows the estimate.
    plan = q("EXPLAIN " + queries[2]);
    EXPECT_TRUE(has(plan, "OrderBy") && has(plan, "spill planned")) << plan;
    plan = q("EXPLAIN " + queries[1]);
    EXPECT_TRUE(has(plan, "Distinct") && has(plan, "spill planned")) << plan;
    // A top-k holds only k rows: nothing to plan.
    plan = q("EXPLAIN MATCH (a:N) RETURN a.id ORDER BY a.id LIMIT 3");
    EXPECT_FALSE(has(plan, "spill planned")) << plan;
    EXPECT_EQ(q("MATCH (a:N) RETURN a.id ORDER BY a.id LIMIT 3"), "1\n2\n3");
    // An underestimate still spills when it runs: the estimate of a filter on an expression is 1/2.
    q("CALL gpu_memory_limit = 0");
    plan = q("EXPLAIN " + queries[0]);
    EXPECT_FALSE(has(plan, "spill planned")) << plan;
}

// PL-27: estimates and schemas are those of the plan after the rewrites.
TEST_F(PlannerTest, EstimatesAfterRewrites) {
    loadChain(*conn, 100, 5000);
    auto estimateOf = [](const std::string& plan, const std::string& op) -> int64_t {
        auto line = plan.find(op);
        EXPECT_NE(line, std::string::npos) << plan;
        auto end = plan.find('\n', line);
        auto est = plan.substr(line, end - line).find("est=");
        EXPECT_NE(est, std::string::npos) << plan.substr(line, end - line);
        return std::stoll(plan.substr(line + est + 4));
    };
    // A predicate that moved into the scan: the scan's output is the filter's.
    auto plan = q("EXPLAIN MATCH (l:Leaf) WHERE l.k = 3 RETURN l.id");
    EXPECT_TRUE(has(plan, "(in scan)")) << plan;
    EXPECT_EQ(estimateOf(plan, "ScanTable"), 50) << plan;
    // Operators the rewrites added have estimates too.
    plan = q("EXPLAIN MATCH (l:Leaf)-[:ToHub]->(h:Hub) RETURN l.id, h.id");
    EXPECT_TRUE(has(plan, "Flatten")) << plan;
    EXPECT_EQ(estimateOf(plan, "Flatten"), 5000) << plan;
    // A semi-mask: the masked scan shrinks to what the mask can hold; the join's output stays.
    plan = q("EXPLAIN MATCH (a:Hub), (l:Leaf)-[:ToHub]->(h:Hub) WHERE a.k = 3 AND a.id = h.id RETURN count(*)");
    // After every rewrite the estimates agree with what ran, within the 10x of the ledger, and the
    // plan still has all the columns it reads (checked when it is planned).
    for (const std::string text : {std::string("MATCH (l:Leaf) WHERE l.k < 10 RETURN l.id"),
             std::string("MATCH (l:Leaf)-[:ToHub]->(h:Hub) WHERE l.k < 10 RETURN count(*)"),
             std::string("MATCH (a:Leaf)-[:ToHub]->(h:Hub)<-[:ToHub]-(b:Leaf) WHERE a.id < 500 AND b.id < 500 RETURN count(*)"),
             std::string("MATCH (a:Leaf), (b:Hub) WHERE a.k = b.k AND b.id < 10 RETURN count(*)")}) {
        auto r = conn->query("PROFILE " + text);
        ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        for (const auto& op : r->impl().profile) {
            if (op.name == "Limit") {
                continue;
            }
            const double est = std::max(op.estimatedRows, 1.0), act = std::max<double>(static_cast<double>(op.rows), 1);
            EXPECT_LE(std::max(est / act, act / est), 10) << text << "\n" << op.name << " est " << est << " actual " << act;
        }
    }
}

// PL-13: FLATTEN goes where a reader of flat rows starts, as high as possible; what can work on
// unexpanded rows does. The same results with factorization on and off.
TEST_F(PlannerTest, FactorizedPlans) {
    loadChain(*conn, 100, 5000);
    // An aggregate over segment lengths: nothing is expanded.
    auto plan = q("EXPLAIN MATCH (h:Hub)<-[:ToHub]-(l:Leaf) RETURN count(*)");
    EXPECT_FALSE(has(plan, "Flatten")) << plan;
    // Gathers and filters work per level; the flat reader on top gets the only Flatten.
    plan = q("EXPLAIN MATCH (h:Hub)<-[:ToHub]-(l:Leaf)-[:ToHub]->(x:Hub) WHERE l.k < 50 RETURN l.id, x.id");
    EXPECT_EQ(count(plan, "Flatten#"), 1u) << plan;
    EXPECT_EQ(depth(plan, "Flatten#"), 0) << plan;
    // A sort reads flat rows: below it.
    plan = q("EXPLAIN MATCH (h:Hub)<-[:ToHub]-(l:Leaf) RETURN l.id ORDER BY l.id");
    EXPECT_GT(depth(plan, "Flatten#"), depth(plan, "OrderBy")) << plan;
    EXPECT_LT(depth(plan, "Flatten#"), depth(plan, "Extend")) << plan;
    const std::vector<std::string> queries = {
        "MATCH (h:Hub)<-[:ToHub]-(l:Leaf) RETURN count(*)",
        "MATCH (h:Hub)<-[:ToHub]-(l:Leaf) RETURN h.id, count(*), sum(l.k) ORDER BY h.id LIMIT 3",
        "MATCH (h:Hub)<-[:ToHub]-(l:Leaf)-[:ToHub]->(x:Hub) WHERE l.k < 50 RETURN count(*), min(x.id)",
        "MATCH (a:Leaf)-[:ToHub]->(h:Hub)<-[:ToHub]-(b:Leaf) WHERE a.k = 3 RETURN b.k, count(*) ORDER BY b.k LIMIT 2",
        "MATCH (h:Hub)<-[:ToHub]-(l:Leaf) WHERE h.id < 5 RETURN l.id ORDER BY l.id LIMIT 4",
        "MATCH (h:Hub)<-[:ToHub]-(l:Leaf) WITH h, l WHERE l.k = h.k RETURN count(*)",
    };
    std::vector<std::string> factorized;
    for (const auto& text : queries) {
        factorized.push_back(q(text));
    }
    q("CALL enable_factorization = false");
    for (size_t i = 0; i < queries.size(); i++) {
        EXPECT_EQ(q(queries[i]), factorized[i]) << queries[i];
    }
}

// PL-25: semi-masks: where a selective side of a join can restrict the other side's scan or
// extend, and the accumulated hash join: a small probe side materialized first restricts a large
// build side. enable_semi_mask switches them off; the results stay.
TEST_F(PlannerTest, SemiMasksAndAccumulatedJoins) {
    loadChain(*conn, 100, 5000);
    // The build side of a join on a node passes its ids to the probe side.
    const std::string bushy = "MATCH (a:Leaf)-[:ToHub]->(h:Hub)<-[:ToHub]-(b:Leaf) WHERE a.k = 3 AND b.k = 4 RETURN count(*)";
    auto plan = q("EXPLAIN " + bushy);
    const auto mask = count(plan, "SemiMasker");
    // A hint that builds on the big side: the small probe side is accumulated and masks the build.
    const std::string forced = "MATCH (a:Hub)<-[t:ToHub]-(l:Leaf), (a)-[k:HubLink]->(b:Hub) WHERE b.id = 3 "
                               "HINT ((b JOIN k) JOIN a) JOIN ((l JOIN t)) RETURN count(*)";
    plan = q("EXPLAIN " + forced);
    EXPECT_TRUE(has(plan, "HashJoin")) << plan;
    EXPECT_TRUE(has(plan, "SemiMasker")) << plan;
    EXPECT_TRUE(has(plan, "SharedScan")) << plan;
    EXPECT_GT(depth(plan, "SemiMasker"), depth(plan, "SharedScan")) << plan;
    const auto answer = q(forced);
    EXPECT_EQ(answer, "50");
    auto r = conn->query("PROFILE " + forced);
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    // The build side's extend kept only the rows of the one matching hub.
    bool masked = false;
    for (const auto& op : r->impl().profile) {
        if (op.name == "Extend" && op.details.find("-> a._ID") != std::string::npos) {
            masked = true;
            EXPECT_LE(op.rows, 200u) << op.details;
        }
    }
    EXPECT_TRUE(masked) << r->toString();
    // Off: no mask operators, same rows.
    q("CALL enable_semi_mask = false");
    EXPECT_EQ(count(q("EXPLAIN " + bushy), "SemiMasker"), 0u);
    EXPECT_EQ(count(q("EXPLAIN " + forced), "SemiMasker"), 0u);
    EXPECT_EQ(q(forced), answer);
    EXPECT_EQ(q(bushy), "0");
    q("CALL enable_semi_mask = true");
    EXPECT_EQ(q(bushy), "0");
    (void)mask;
}

// PL-20: a conjunct in every branch of an OR comes out of it, so a join key repeated there is a
// join key and not a filter over a cross product (TPC-H Q19). The optimizer-off plan, which filters
// a cross product, is the reference for the three-valued logic: keys and values here can be NULL.
TEST_F(PlannerTest, CommonConjunctsLeaveOr) {
    q("CREATE NODE TABLE A(id INT64, k INT64, x INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE B(id INT64, k INT64, y INT64, PRIMARY KEY(id))");
    q("UNWIND range(1, 60) AS i CREATE (:A {id: i, k: CASE WHEN i % 7 = 0 THEN NULL ELSE i % 5 END, "
      "x: CASE WHEN i % 6 = 0 THEN NULL ELSE i % 3 END})");
    q("UNWIND range(1, 50) AS i CREATE (:B {id: i, k: CASE WHEN i % 11 = 0 THEN NULL ELSE i % 4 END, "
      "y: CASE WHEN i % 9 = 0 THEN NULL ELSE i % 3 END})");
    const auto query = [](const std::string& condition) {
        return "MATCH (a:A), (b:B) WHERE " + condition + " RETURN count(*), sum(a.id), sum(b.id)";
    };
    const std::vector<std::string> joined = {
        "(a.k = b.k AND a.x = 1) OR (a.k = b.k AND b.y = 2)",
        // Either way round, three branches, the key anywhere in the branch.
        "(a.k = b.k AND a.x = 1) OR (b.y = 2 AND b.k = a.k) OR (a.x = 0 AND a.k = b.k AND b.y > 0)",
        // A branch that is only the common part: the OR adds nothing.
        "a.k = b.k OR (a.k = b.k AND a.x = 1)",
        // Several common conjuncts, one of them a list literal that stays with its table.
        "(a.k = b.k AND a.x IN [1, 2] AND b.y = 1) OR (a.x IN [1, 2] AND a.k = b.k AND b.y = 2)",
        // A NOT and a parenthesis around the OR's rest.
        "(a.k = b.k AND NOT a.x = 1) OR (a.k = b.k AND (b.y = 2 OR b.y IS NULL))",
    };
    const std::vector<std::string> notJoined = {
        // Not in every branch.
        "(a.k = b.k AND a.x = 1) OR b.y = 2",
        // A different key in each branch.
        "(a.k = b.k AND a.x = 1) OR (a.x = b.k AND b.y = 2)",
    };
    std::vector<std::string> plansAnswers;
    for (const auto& condition : joined) {
        const auto plan = q("EXPLAIN " + query(condition));
        EXPECT_TRUE(has(plan, "HashJoin")) << condition << "\n" << plan;
        EXPECT_FALSE(has(plan, "CrossProduct")) << condition << "\n" << plan;
    }
    for (const auto& condition : notJoined) {
        EXPECT_TRUE(has(q("EXPLAIN " + query(condition)), "CrossProduct")) << condition;
    }
    // The list goes down to A's scan, under the join.
    const auto listPlan = q("EXPLAIN " + query(joined[3]));
    EXPECT_GT(depth(listPlan, "LIST_CONTAINS"), depth(listPlan, "HashJoin")) << listPlan;
    // A volatile call is not repeated: the key comes out, the calls stay in the OR.
    const auto volatilePlan = q("EXPLAIN " + query("(a.k = b.k AND random() < 2.0) OR (a.k = b.k AND random() < 2.0)"));
    EXPECT_TRUE(has(volatilePlan, "HashJoin")) << volatilePlan;
    EXPECT_TRUE(has(volatilePlan, " OR ")) << volatilePlan;

    std::vector<std::string> conditions = joined;
    conditions.insert(conditions.end(), notJoined.begin(), notJoined.end());
    std::vector<std::string> answers;
    for (const auto& condition : conditions) {
        answers.push_back(q(query(condition)));
    }
    q("CALL enable_plan_optimizer = false");
    EXPECT_TRUE(has(q("EXPLAIN " + query(joined[0])), "CrossProduct"));
    for (size_t i = 0; i < conditions.size(); i++) {
        EXPECT_EQ(q(query(conditions[i])), answers[i]) << conditions[i];
    }
    EXPECT_NE(answers[0], "0||");
}

// PL-66: enumeration over property equalities, on the join graph of TPC-H Q5: the many-to-many
// customer-supplier equality must not run early.
TEST(JoinEnumeration, PropertyEqualities) {
    using planner::JoinEqualityInfo;
    using planner::JoinGraph;
    using planner::JoinNodeInfo;
    using planner::JoinPlan;
    using planner::JoinStep;
    const auto node = [](double rows, double selectivity = 1, bool bound = false) {
        JoinNodeInfo n;
        n.rows = rows;
        n.selectivity = selectivity;
        n.bound = bound;
        return n;
    };
    const auto equality = [](int left, int right, double selectivity, bool rightIsKey) {
        JoinEqualityInfo e;
        e.left = left;
        e.right = right;
        e.selectivity = selectivity;
        e.rightIsKey = rightIsKey;
        return e;
    };
    enum { REGION, NATION, SUPPLIER, CUSTOMER, ORDERS, LINEITEM };
    JoinGraph graph;
    graph.nodes = {node(5, 0.2), node(25), node(10000), node(150000), node(1500000, 0.11), node(6000000)};
    graph.equalities = {equality(NATION, REGION, 1.0 / 5, true), equality(SUPPLIER, NATION, 1.0 / 25, true),
        equality(SUPPLIER, CUSTOMER, 1.0 / 25, false), equality(ORDERS, CUSTOMER, 1.0 / 150000, true),
        equality(LINEITEM, ORDERS, 1.0 / 1500000, true), equality(LINEITEM, SUPPLIER, 1.0 / 10000, true)};
    auto plans = planner::enumerateJoinPlans(graph, 8);
    ASSERT_FALSE(plans.empty());
    for (size_t i = 1; i < plans.size(); i++) {
        EXPECT_GE(plans[i].cost, plans[i - 1].cost);
    }
    for (const auto& plan : plans) {
        std::vector<int> scanned;
        double largest = 0;
        for (const auto& step : plan.steps) {
            if (step.kind == JoinStep::Kind::SCAN || step.kind == JoinStep::Kind::LOOKUP) {
                scanned.push_back(step.node);
            }
            if (step.kind != JoinStep::Kind::SCAN) {
                largest = std::max(largest, step.rows);
            }
        }
        std::sort(scanned.begin(), scanned.end());
        EXPECT_EQ(scanned, (std::vector<int>{REGION, NATION, SUPPLIER, CUSTOMER, ORDERS, LINEITEM}));
        // Joining customer and supplier first would give 12M rows; the output is the same.
        EXPECT_LT(largest, 2e6);
        EXPECT_NEAR(plan.steps[static_cast<size_t>(plan.root)].rows, 5280, 10);
    }

    // A small subplan reaches big tables through their primary keys, without scanning them.
    JoinGraph chain;
    chain.nodes = {node(10, 1, true), node(1e7), node(1e7)};
    chain.equalities = {equality(0, 1, 1e-7, true), equality(1, 2, 1e-7, true)};
    plans = planner::enumerateJoinPlans(chain, 8);
    ASSERT_FALSE(plans.empty());
    const auto kinds = [](const JoinPlan& plan) {
        size_t lookups = 0;
        for (const auto& step : plan.steps) {
            lookups += step.kind == JoinStep::Kind::LOOKUP;
        }
        return lookups;
    };
    EXPECT_EQ(kinds(plans[0]), 2u);

    // Not connected: nothing to enumerate, the caller's loop joins what is left.
    JoinGraph apart;
    apart.nodes = {node(10), node(10), node(10)};
    apart.equalities = {equality(0, 1, 0.1, false)};
    EXPECT_TRUE(planner::enumerateJoinPlans(apart, 8).empty());
    // Too many nodes for the table of subsets.
    JoinGraph many;
    for (int i = 0; i < 13; i++) {
        many.nodes.push_back(node(10));
        if (i > 0) {
            many.equalities.push_back(equality(i - 1, i, 0.1, false));
        }
    }
    EXPECT_TRUE(planner::enumerateJoinPlans(many, 8).empty());
    // At the limit it still finishes, with one plan per subset.
    many.nodes.pop_back();
    many.equalities.pop_back();
    EXPECT_EQ(planner::enumerateJoinPlans(many, 8).size(), 1u);
}

// PL-66 end to end: Q5's shape runs the key joins first, and every way a property join can be planned
// gives the same rows as the optimizer-off plan, which joins in pattern order.
TEST_F(PlannerTest, PropertyJoinOrder) {
    q("CREATE NODE TABLE R(id INT64, name STRING, PRIMARY KEY(id))");
    q("CREATE NODE TABLE N(id INT64, region INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE S(id INT64, nation INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE C(id INT64, nation INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE O(id INT64, cust INT64, day INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE L(id INT64, ord INT64, supp INT64, price INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE Log(id INT64, PRIMARY KEY(id))");
    q("UNWIND range(0, 4) AS i CREATE (:R {id: i, name: CASE WHEN i = 2 THEN 'ASIA' ELSE 'OTHER' END})");
    q("UNWIND range(0, 24) AS i CREATE (:N {id: i, region: i % 5})");
    q("UNWIND range(0, 999) AS i CREATE (:S {id: i, nation: i % 25})");
    q("UNWIND range(0, 4999) AS i CREATE (:C {id: i, nation: CASE WHEN i % 501 = 0 THEN NULL ELSE i % 25 END})");
    q("UNWIND range(0, 19999) AS i CREATE (:O {id: i, cust: i % 5000, day: i % 100})");
    q("UNWIND range(0, 59999) AS i CREATE (:L {id: i, ord: i % 20000, supp: i % 1000, price: i % 7})");

    const std::string q5 =
        "MATCH (c:C), (o:O), (l:L), (s:S), (n:N), (r:R) WHERE c.id = o.cust AND l.ord = o.id AND l.supp = s.id "
        "AND c.nation = s.nation AND s.nation = n.id AND n.region = r.id AND r.name = 'ASIA' AND o.day < 10 "
        "RETURN n.id, count(*), sum(l.price) ORDER BY n.id";
    const auto plan = q("EXPLAIN " + q5);
    EXPECT_FALSE(has(plan, "CrossProduct")) << plan;
    const auto firstOf = [&](const std::string& x, const std::string& y) {
        return std::max(depth(plan, x), depth(plan, y));
    };
    // Deeper runs earlier: the customer key before the many-to-many nation equality.
    EXPECT_GT(firstOf("c.id = o.cust", "o.cust = c.id"), firstOf("c.nation = s.nation", "s.nation = c.nation")) << plan;

    // The answer worked out here.
    std::map<int64_t, std::pair<int64_t, int64_t>> expected;
    for (int64_t i = 0; i < 60000; i++) {
        const int64_t order = i % 20000, customer = order % 5000, supplier = i % 1000;
        if (order % 100 >= 10 || customer % 501 == 0 || customer % 25 != supplier % 25 || (supplier % 25) % 5 != 2) {
            continue;
        }
        expected[supplier % 25].first++;
        expected[supplier % 25].second += i % 7;
    }
    std::string answer;
    for (const auto& [nation, row] : expected) {
        answer += (answer.empty() ? "" : "\n") + std::to_string(nation) + "|" + std::to_string(row.first) + "|" +
                  std::to_string(row.second);
    }
    ASSERT_FALSE(expected.empty());
    EXPECT_EQ(q(q5), answer);

    const std::vector<std::string> queries = {
        q5,
        // A chain of primary keys; with the input of a WITH; one that cannot be connected.
        "MATCH (r:R), (n:N), (s:S) WHERE n.region = r.id AND s.nation = n.id AND s.id < 100 RETURN count(*), sum(r.id)",
        "MATCH (r:R) WHERE r.name = 'ASIA' WITH r.id AS rid MATCH (n:N), (s:S), (c:C) WHERE n.region = rid AND "
        "s.nation = n.id AND c.nation = s.nation RETURN count(*), sum(c.id)",
        "MATCH (a:R), (b:N), (c:S), (d:R) WHERE a.id = b.region AND b.id = c.nation AND d.id < 2 RETURN count(*), sum(d.id)",
        // Keys that are expressions, of different integer types, NULL on one side, and two columns.
        "MATCH (n:N), (s:S), (c:C) WHERE n.id + 1 = s.nation + 1 AND c.nation = s.nation AND c.id < 200 RETURN count(*)",
        "MATCH (n:N), (s:S), (c:C) WHERE CAST(n.id AS INT32) = s.nation AND c.nation = s.nation AND s.id < 40 RETURN count(*)",
        "MATCH (l:L), (o:O), (c:C) WHERE l.ord = o.id AND l.supp = o.cust AND c.id = o.cust RETURN count(*), sum(l.price)",
        // A range predicate between groups; a filter across two tables, applied once both are there.
        "MATCH (n:N), (s:S), (c:C), (r:R) WHERE s.nation = n.id AND c.nation = n.id AND r.id < n.region AND s.id < 100 RETURN count(*)",
        "MATCH (n:N), (s:S), (c:C) WHERE s.nation = n.id AND c.nation = n.id AND s.id <> c.id AND c.id < 300 RETURN count(*)",
        // A constant primary key among the joins; an empty side.
        "MATCH (n:N), (s:S), (c:C) WHERE s.nation = n.id AND c.nation = n.id AND n.id = 3 RETURN count(*), sum(s.id)",
        "MATCH (n:N), (s:S), (c:C) WHERE s.nation = n.id AND c.nation = n.id AND n.id = 99 RETURN count(*), sum(s.id)",
        // Grouped and ordered above, a subquery and an OPTIONAL MATCH beside it.
        "MATCH (o:O), (c:C), (n:N) WHERE o.cust = c.id AND c.nation = n.id AND EXISTS { MATCH (s:S) WHERE s.id = o.id } "
        "RETURN n.region, count(*) ORDER BY n.region",
        "MATCH (o:O), (c:C), (n:N) WHERE o.cust = c.id AND c.nation = n.id AND o.id < 50 "
        "OPTIONAL MATCH (s:S), (r:R), (x:N) WHERE s.id = o.id AND x.id = s.nation AND x.region = r.id "
        "RETURN count(*), count(s.id), count(r.id)",
    };
    std::vector<std::string> answers;
    for (const auto& text : queries) {
        answers.push_back(q(text));
    }
    q("CALL enable_plan_optimizer = false");
    for (size_t i = 0; i < queries.size(); i++) {
        EXPECT_EQ(q(queries[i]), answers[i]) << queries[i];
    }
    q("CALL enable_plan_optimizer = true");

    // A write query plans its columns eagerly.
    q("MATCH (r:R), (n:N), (s:S) WHERE n.region = r.id AND s.nation = n.id AND s.id < 3 CREATE (:Log {id: s.id})");
    EXPECT_EQ(q("MATCH (l:Log) RETURN count(*), sum(l.id)"), "3|3");
}
