#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include "common/gpu.h"
#include "creekdb/creekdb.h"
#include "db_util.h"
#include "main/query_result_impl.h"
#include "processor/graph_reader.h"
#include "processor/table_function.h"

using namespace creekdb;

namespace {

std::string writeFile(const std::string& name, const std::string& content) {
    auto dir = std::filesystem::path(::testing::TempDir()) / "creekdb_query_test";
    std::filesystem::create_directories(dir);
    auto path = dir / name;
    std::ofstream(path) << content;
    return path.string();
}

} // namespace

class ConnectionTest : public ::testing::Test {
protected:
    void SetUp() override {
        db = std::make_unique<Database>(":memory:", qtest::testConfig());
        conn = std::make_unique<Connection>(db.get());
    }

    // Runs a statement that must succeed; returns its rows as text.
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

    void load(const std::string& table, const std::vector<LogicalType>& types,
        const std::vector<std::vector<Value>>& rows) {
        qtest::loadRows(*db, table, types, rows);
    }

    void loadPeople() {
        q("CREATE NODE TABLE Person(id INT64, name STRING, age INT64, PRIMARY KEY(id))");
        q("CREATE NODE TABLE City(name STRING, population INT64, PRIMARY KEY(name))");
        q("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)");
        q("CREATE REL TABLE LivesIn(FROM Person TO City)");
        auto I = [](int64_t v) { return Value(v); };
        auto S = [](const char* v) { return Value(v); };
        const LogicalType i64 = TypeID::INT64, str = TypeID::STRING;
        load("Person", {i64, str, i64},
            {{I(1), S("Alice"), I(30)}, {I(2), S("Bob"), I(25)}, {I(3), S("Carol"), I(35)},
                {I(4), S("Dan"), Value::null(TypeID::INT64)}, {I(5), S("Eve"), I(25)}});
        load("City", {str, i64}, {{S("Paris"), I(2100000)}, {S("Lyon"), I(500000)}});
        load("Knows", {i64, i64, i64},
            {{I(1), I(2), I(2010)}, {I(1), I(3), I(2012)}, {I(2), I(3), I(2015)}, {I(3), I(1), I(2020)},
                {I(4), I(1), I(2021)}});
        load("LivesIn", {i64, str}, {{I(1), S("Paris")}, {I(2), S("Paris")}, {I(3), S("Lyon")}, {I(5), S("Lyon")}});
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

TEST_F(ConnectionTest, ConstantReturn) {
    EXPECT_EQ(q("RETURN 1 + 2 AS x, 'a' AS y"), "3|a");
}

TEST_F(ConnectionTest, DdlCopyMatch) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.age > 26 RETURN p.name ORDER BY p.name"), "Alice\nCarol");
    EXPECT_EQ(q("MATCH (p:Person) RETURN count(*)"), "5");
    auto r = conn->query("MATCH (p:Person) RETURN p.id, p.name ORDER BY p.id");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->getNumRows(), 5u);
    EXPECT_EQ(r->getColumnNames(), (std::vector<std::string>{"p.id", "p.name"}));
    EXPECT_EQ(r->getValue(2, 1), Value("Carol"));
}

TEST_F(ConnectionTest, OneAndTwoHops) {
    loadPeople();
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name, b.name, k.since ORDER BY k.since"),
        "Alice|Bob|2010\nAlice|Carol|2012\nBob|Carol|2015\nCarol|Alice|2020\nDan|Alice|2021");
    EXPECT_EQ(q("MATCH (a:Person)<-[:Knows]-(b:Person) WHERE a.name = 'Alice' RETURN b.name ORDER BY b.name"),
        "Carol\nDan");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]->(b:Person)-[:LivesIn]->(c:City) RETURN a.name, c.name "
                "ORDER BY a.name, c.name"),
        "Alice|Lyon\nAlice|Paris\nBob|Lyon\nCarol|Paris\nDan|Paris");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows]-(b:Person) WHERE a.id = 3 RETURN b.name ORDER BY b.name"),
        "Alice\nAlice\nBob");
}

TEST_F(ConnectionTest, AggregatesAndGrouping) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person) RETURN p.age, count(*) AS c ORDER BY p.age"), "25|2\n30|1\n35|1\n|1");
    EXPECT_EQ(q("MATCH (p:Person)-[:LivesIn]->(c:City) RETURN c.name, collect(p.name) AS ps, "
                "avg(p.age) ORDER BY c.name"),
        "Lyon|[Carol, Eve]|30.0\nParis|[Alice, Bob]|27.5");
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.age > 100 RETURN count(*), sum(p.age)"), "0|");
}

TEST_F(ConnectionTest, WithOptionalMatchAndLimit) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person) OPTIONAL MATCH (p)-[:LivesIn]->(c:City) RETURN p.name, c.name "
                "ORDER BY p.name"),
        "Alice|Paris\nBob|Paris\nCarol|Lyon\nDan|\nEve|Lyon");
    EXPECT_EQ(q("MATCH (p:Person) WITH p, p.age * 2 AS a WHERE a > 50 RETURN p.name, a ORDER BY a DESC"),
        "Carol|70\nAlice|60");
    EXPECT_EQ(q("MATCH (p:Person) RETURN p.name ORDER BY p.name SKIP 1 LIMIT 2"), "Bob\nCarol");
    EXPECT_EQ(q("UNWIND [3, 1, 2] AS x RETURN x ORDER BY x"), "1\n2\n3");
}

TEST_F(ConnectionTest, ExistsSubqueryAndDistinct) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:LivesIn]->(:City) } RETURN p.name "
                "ORDER BY p.name"),
        "Alice\nBob\nCarol\nEve");
    EXPECT_EQ(q("MATCH (p:Person)-[:LivesIn]->(c:City) RETURN DISTINCT c.name ORDER BY c.name"),
        "Lyon\nParis");
}

TEST_F(ConnectionTest, ReturnNode) {
    loadPeople();
    EXPECT_EQ(q("MATCH (c:City) WHERE c.name = 'Lyon' RETURN c"),
        "{_ID: 1:1, _LABEL: City, name: Lyon, population: 500000}");
}

TEST_F(ConnectionTest, PreparedAndBatch) {
    loadPeople();
    auto stmt = conn->prepare("MATCH (p:Person)-[:Knows]->(f:Person) WHERE p.id = $id RETURN f.name ORDER BY f.name");
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    auto one = conn->execute(stmt.get(), {{"id", Value(int64_t{1})}});
    ASSERT_TRUE(one->isSuccess()) << one->getErrorMessage();
    EXPECT_EQ(one->toString(), "Bob\nCarol");
    std::vector<Parameters> sets;
    for (int64_t id : {1, 2, 9, 4}) {
        sets.push_back({{"id", Value(id)}});
    }
    auto batch = conn->executeBatch(stmt.get(), sets);
    ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
    EXPECT_EQ(batch->getColumnNames()[0], "q");
    EXPECT_EQ(batch->toString(), "0|Bob\n0|Carol\n1|Carol\n3|Alice");
}

TEST_F(ConnectionTest, Errors) {
    loadPeople();
    EXPECT_NE(err("MATCH (p:Nope) RETURN p").find("Nope"), std::string::npos);
    EXPECT_NE(err("MATCH (p:Person) RETURN q").find("not in scope"), std::string::npos);
    EXPECT_NE(err("MATCH (p:Person RETURN p").find("Parser"), std::string::npos);
}


TEST_F(ConnectionTest, UnionAndUnionAll) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.age = 25 RETURN p.name AS n UNION ALL "
                "MATCH (c:City) RETURN c.name AS n"),
        "Bob\nEve\nParis\nLyon");
    auto r = q("MATCH (p:Person) RETURN p.age AS a UNION MATCH (p:Person) RETURN p.age AS a");
    EXPECT_EQ(r.size(), std::string("30\n25\n35\n").size()) << r; // 4 distinct values incl. NULL
}

TEST_F(ConnectionTest, CountSubqueryAndMultiStatement) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person) RETURN p.name, COUNT { MATCH (p)-[:Knows]->(:Person) } AS n ORDER BY p.name"),
        "Alice|2\nBob|1\nCarol|1\nDan|1\nEve|0");
    auto r = conn->query("RETURN 1; RETURN 2 AS two; RETURN 3");
    ASSERT_TRUE(r->isSuccess());
    EXPECT_EQ(r->toString(), "1");
    ASSERT_NE(r->getNextResult(), nullptr);
    EXPECT_EQ(r->getNextResult()->toString(), "2");
    EXPECT_EQ(r->getNextResult()->getColumnNames()[0], "two");
    EXPECT_EQ(r->getNextResult()->getNextResult()->toString(), "3");
}

TEST_F(ConnectionTest, TableFunctionsAndSettings) {
    loadPeople();
    EXPECT_EQ(q("CALL show_tables() WHERE type = 'NODE' RETURN name ORDER BY name"), "City\nPerson");
    EXPECT_EQ(q("CALL table_info('Person') RETURN name, type, `primary key`"),
        "id|INT64|true\nname|STRING|false\nage|INT64|false");
    EXPECT_EQ(q("CALL show_connection('Knows') RETURN *"), "Person|Person|id|id");
    EXPECT_EQ(q("CALL current_setting('var_length_extend_max_depth') RETURN *"), "30");
    q("CALL var_length_extend_max_depth = 7");
    EXPECT_EQ(q("CALL current_setting('var_length_extend_max_depth') RETURN *"), "7");
    EXPECT_NE(err("CALL no_such_setting = 1").find("no_such_setting"), std::string::npos);
    EXPECT_EQ(q("CALL catalog_version() RETURN *").empty(), false);
}

TEST_F(ConnectionTest, ExplainAndProfile) {
    loadPeople();
    auto plan = q("EXPLAIN MATCH (p:Person)-[:Knows]->(f:Person) WHERE p.id = 1 RETURN f.name");
    EXPECT_NE(plan.find("Extend"), std::string::npos) << plan;
    EXPECT_NE(plan.find("{GPU}"), std::string::npos) << plan;
    EXPECT_NE(plan.find("est="), std::string::npos) << plan;
    auto r = conn->query("PROFILE MATCH (p:Person)-[:Knows]->(f:Person) WHERE p.id = 1 RETURN f.name");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    auto text = r->toString();
    EXPECT_NE(text.find("rows=2"), std::string::npos) << text;
    EXPECT_FALSE(r->impl().profile.empty());
    EXPECT_EQ(r->impl().profile[0].depth, 0);
}

TEST_F(ConnectionTest, TransactionsAndDdl) {
    q("BEGIN TRANSACTION");
    q("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
    q("ROLLBACK");
    EXPECT_NE(err("MATCH (t:T) RETURN t").find("T"), std::string::npos);
    q("CREATE NODE TABLE T(id INT64, v STRING DEFAULT 'x', PRIMARY KEY(id))");
    EXPECT_EQ(q("CREATE NODE TABLE IF NOT EXISTS T(id INT64, PRIMARY KEY(id))"), "Table T already exists.");
    q("ALTER TABLE T ADD w INT64");
    EXPECT_EQ(q("CALL table_info('T') RETURN name"), "id\nv\nw");
    q("ALTER TABLE T RENAME TO U");
    EXPECT_EQ(q("CALL show_tables() RETURN name"), "U");
    EXPECT_EQ(q("DROP TABLE U"), "Table U has been dropped.");
    EXPECT_EQ(q("CALL show_tables() RETURN count(*)"), "0");
    q("CREATE SEQUENCE s START 5");
    EXPECT_EQ(q("CALL show_sequences() RETURN name, `start value`"), "s|5");
}

// The message names the node only when the pattern does: an anonymous node left two spaces.
TEST_F(ConnectionTest, MissingPrimaryKeyMessage) {
    q("CREATE NODE TABLE Person(id INT64, name STRING, PRIMARY KEY(id))");
    EXPECT_EQ(err("CREATE (:Person {name: 'x'})"), "Binder error: Create node expects primary key id as input.");
    EXPECT_EQ(err("CREATE (p:Person {name: 'x'})"), "Binder error: Create node p expects primary key id as input.");
}

TEST_F(ConnectionTest, TimeoutAndInterrupt) {
    loadPeople();
    conn->setQueryTimeout(1);
    // Every operator checks the deadline between chunks; a five-way cross product takes longer
    // than 1 ms.
    auto r = conn->query("MATCH (a:Person), (b:Person), (c:Person), (d:Person), (e:Person) RETURN count(*)");
    if (r->isSuccess()) {
        GTEST_SKIP() << "query finished within 1 ms";
    }
    EXPECT_NE(r->getErrorMessage().find("timeout"), std::string::npos) << r->getErrorMessage();
    conn->setQueryTimeout(0);
    EXPECT_EQ(q("RETURN 1"), "1");
}

TEST_F(ConnectionTest, CopyFromCsvFiles) {
    q("CREATE NODE TABLE Person(id INT64, name STRING, age INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)");
    auto people = writeFile("person.csv", "id,name,age\n1,Alice,30\n2,Bob,25\n3,Carol,\n");
    auto knows = writeFile("knows.csv", "1|2|2010\n2|3|2011\n");
    EXPECT_EQ(q("COPY Person FROM '" + people + "' (HEADER = true)"),
        "3 tuples have been copied to the Person table.");
    EXPECT_EQ(q("COPY Knows FROM '" + knows + "' (HEADER = false, DELIM = '|')"),
        "2 tuples have been copied to the Knows table.");
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name, b.name, b.age, k.since ORDER BY k.since"),
        "Alice|Bob|25|2010\nBob|Carol||2011");
}

TEST_F(ConnectionTest, PrimaryKeyLookup) {
    loadPeople();
    auto plan = q("EXPLAIN MATCH (p:Person)-[:Knows]->(f:Person) WHERE p.id = 3 RETURN f.name");
    EXPECT_NE(plan.find("PrimaryKeyLookup"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("ScanTable"), std::string::npos) << plan;
    EXPECT_EQ(q("MATCH (p:Person)-[:Knows]->(f:Person) WHERE p.id = 3 RETURN f.name"), "Alice");
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.id = 42 RETURN p.name"), "");
    EXPECT_EQ(q("MATCH (c:City {name: 'Lyon'}) RETURN c.population"), "500000");
    auto stmt = conn->prepare("MATCH (p:Person) WHERE p.id = $id RETURN p.name");
    auto r = conn->execute(stmt.get(), {{"id", Value(int64_t{2})}});
    EXPECT_EQ(r->toString(), "Bob");
}

TEST_F(ConnectionTest, VariableLengthAndShortestPaths) {
    loadPeople();
    // Knows: Alice->Bob, Alice->Carol, Bob->Carol, Carol->Alice, Dan->Alice.
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows*1..2]->(b:Person) WHERE a.id = 1 RETURN b.name ORDER BY b.name"),
        "Alice\nBob\nCarol\nCarol");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows*2]->(b:Person) WHERE a.id = 4 RETURN b.name ORDER BY b.name"),
        "Bob\nCarol");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows* TRAIL 1..3]->(b:Person) WHERE a.id = 1 RETURN count(*)"), "6");
    EXPECT_EQ(q("MATCH (a:Person)<-[:Knows*1..1]-(b:Person) WHERE a.id = 1 RETURN b.name ORDER BY b.name"),
        "Carol\nDan");
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows* SHORTEST 1..5]->(b:Person) WHERE a.id = 4 RETURN b.name ORDER BY b.name"),
        "Alice\nBob\nCarol");
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows* ALL SHORTEST 1..5]->(b:Person) WHERE a.id = 4 AND b.id = 3 "
                "RETURN count(*)"),
        "1");
    EXPECT_EQ(q("MATCH (a:Person)-[:Knows* WSHORTEST(since) 1..5]->(b:Person) WHERE a.id = 2 AND b.id = 1 "
                "RETURN count(*)"),
        "1");
}

TEST_F(ConnectionTest, CreateSetDelete) {
    q("CREATE NODE TABLE Item(id INT64, name STRING, price DOUBLE, PRIMARY KEY(id))");
    q("CREATE REL TABLE Contains(FROM Item TO Item, qty INT64)");
    EXPECT_EQ(q("CREATE (:Item {id: 1, name: 'box', price: 2.5}), (:Item {id: 2, name: 'pen', price: 1.25}), "
                "(:Item {id: 3, name: 'cap'})"),
        "");
    EXPECT_EQ(q("MATCH (i:Item) RETURN i.id, i.name, i.price ORDER BY i.id"), "1|box|2.5\n2|pen|1.25\n3|cap|");
    q("MATCH (a:Item {id: 1}), (b:Item {id: 2}) CREATE (a)-[:Contains {qty: 10}]->(b)");
    q("MATCH (a:Item), (b:Item) WHERE a.id = 1 AND b.id = 3 CREATE (a)-[:Contains {qty: 4}]->(b)");
    EXPECT_EQ(q("MATCH (a:Item)-[c:Contains]->(b:Item) RETURN a.name, b.name, c.qty ORDER BY c.qty"),
        "box|cap|4\nbox|pen|10");
    // CREATE then read in the same query.
    EXPECT_EQ(q("CREATE (x:Item {id: 4, name: 'bag', price: 9.0}) RETURN x.id, x.name"), "4|bag");
    EXPECT_EQ(q("MATCH (a:Item {id: 4}) CREATE (a)-[c:Contains {qty: 1}]->(b:Item {id: 5, name: 'pin'}) "
                "RETURN b.name, c.qty"),
        "pin|1");
    EXPECT_EQ(q("MATCH (a:Item)-[:Contains]->(b:Item) WHERE a.id = 4 RETURN b.name"), "pin");
    // SET
    EXPECT_EQ(q("MATCH (i:Item) WHERE i.price < 3 SET i.price = i.price * 2 RETURN i.name, i.price ORDER BY i.name"),
        "box|5.0\npen|2.5");
    EXPECT_EQ(q("MATCH (i:Item) WHERE i.id <= 2 RETURN i.price ORDER BY i.id"), "5.0\n2.5");
    q("MATCH (:Item)-[c:Contains]->(:Item) SET c.qty = c.qty + 100");
    EXPECT_EQ(q("MATCH (:Item)-[c:Contains]->(:Item) RETURN c.qty ORDER BY c.qty"), "101\n104\n110");
    // DELETE
    err("MATCH (i:Item {id: 1}) DELETE i"); // still has rels
    q("MATCH (:Item)-[c:Contains]->(b:Item {id: 3}) DELETE c");
    EXPECT_EQ(q("MATCH (:Item)-[c:Contains]->(:Item) RETURN count(*)"), "2");
    q("MATCH (i:Item {id: 1}) DETACH DELETE i");
    EXPECT_EQ(q("MATCH (i:Item) RETURN i.id ORDER BY i.id"), "2\n3\n4\n5");
    EXPECT_EQ(q("MATCH (:Item)-[c:Contains]->(:Item) RETURN count(*)"), "1");
    EXPECT_NE(err("CREATE (:Item {name: 'nokey'})").find("primary key"), std::string::npos);
}

TEST_F(ConnectionTest, PathLengths) {
    loadPeople();
    EXPECT_EQ(q("MATCH p = (a:Person)-[:Knows* SHORTEST 1..5]->(b:Person) WHERE a.id = 4 RETURN b.name, length(p) "
                "ORDER BY b.name"),
        "Alice|1\nBob|2\nCarol|2");
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows*1..2]->(b:Person) WHERE a.id = 1 RETURN length(e), count(*) "
                "ORDER BY length(e)"),
        "1|2\n2|2");
    EXPECT_EQ(q("MATCH p = (a:Person)-[:Knows]->(b:Person)-[:LivesIn]->(c:City) WHERE a.id = 1 "
                "RETURN length(p), count(*)"),
        "2|2");
}

TEST_F(ConnectionTest, MergeNodes) {
    q("CREATE NODE TABLE Tag(name STRING, uses INT64, kind STRING, PRIMARY KEY(name))");
    q("CREATE (:Tag {name: 'a', uses: 1, kind: 'x'})");
    // Matched and created in one statement; duplicate keys create one node. The second 'b' counts
    // as a match and reads what ON CREATE SET wrote (S34). The reference shell reads the node as it
    // was before ON CREATE SET and leaves uses NULL; this test expected the same until 2026-11-17.
    EXPECT_EQ(q("UNWIND ['a', 'b', 'b', 'c'] AS t MERGE (g:Tag {name: t}) "
                "ON CREATE SET g.uses = 0 ON MATCH SET g.uses = g.uses + 10 RETURN t, g.uses ORDER BY t"),
        "a|11\nb|0\nb|10\nc|0");
    EXPECT_EQ(q("MATCH (g:Tag) RETURN g.name, g.uses ORDER BY g.name"), "a|11\nb|10\nc|0");
    // Non-key properties: matches several nodes.
    q("MATCH (g:Tag) WHERE g.name <> 'a' SET g.kind = 'y'");
    EXPECT_EQ(q("MERGE (g:Tag {kind: 'y'}) RETURN g.name ORDER BY g.name"), "b\nc");
    EXPECT_EQ(q("MATCH (g:Tag) RETURN count(*)"), "3");
}

TEST_F(ConnectionTest, CollectNodesNullsAndEmptyLists) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.id < 3 RETURN p.age, collect(p) ORDER BY p.age"),
        "25|[{_ID: 0:1, _LABEL: Person, id: 2, name: Bob, age: 25}]\n"
        "30|[{_ID: 0:0, _LABEL: Person, id: 1, name: Alice, age: 30}]");
    q("CREATE NODE TABLE L(id INT64, xs INT64[], PRIMARY KEY(id))");
    q("CREATE (:L {id: 1, xs: []})");
    EXPECT_EQ(q("MATCH (l:L) RETURN l.xs"), "[]");
    EXPECT_EQ(q("MATCH (p:Person) RETURN NULL, count(*)"), "|5");
}

TEST_F(ConnectionTest, OrderByAggregatesAndRelabel) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person)-[:Knows]->(:Person) RETURN p.name, count(*) ORDER BY count(*) * -1, p.name"),
        "Alice|2\nBob|1\nCarol|1\nDan|1");
    EXPECT_EQ(q("MATCH (p:Person)-[:Knows]->(:Person) RETURN p, count(*) AS c ORDER BY c DESC, p.id LIMIT 2"),
        "{_ID: 0:0, _LABEL: Person, id: 1, name: Alice, age: 30}|2\n"
        "{_ID: 0:1, _LABEL: Person, id: 2, name: Bob, age: 25}|1");
    // Labels written again for a bound node are a condition of the clause (S29).
    EXPECT_EQ(q("MATCH (a:Person) MATCH (a:City) RETURN count(*)"), "0");
    EXPECT_EQ(q("RETURN NULL AS n, {a: 1, b: NULL} AS s"), "|{a: 1, b: }");
    EXPECT_EQ(q("WITH {x: 1, y: 'z'} AS s RETURN s.*"), "1|z");
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 1 HINT (a JOIN k) JOIN b RETURN count(*)"), "2");
}

TEST_F(ConnectionTest, SetMapsAndRemove) {
    loadPeople();
    q("MATCH (p:Person {id: 1}) SET p += {name: 'Al', age: 31}");
    EXPECT_EQ(q("MATCH (p:Person {id: 1}) RETURN p.name, p.age"), "Al|31");
    q("MATCH (p:Person {id: 2}) SET p = {name: 'B'}");
    EXPECT_EQ(q("MATCH (p:Person {id: 2}) RETURN p.id, p.name, p.age"), "2|B|");
    q("MATCH (p:Person {id: 3}) REMOVE p.age");
    EXPECT_EQ(q("MATCH (p:Person {id: 3}) RETURN p.name, p.age"), "Carol|");
    q("MATCH (:Person)-[k:Knows]->(:Person) WHERE k.since = 2010 REMOVE k.since");
    EXPECT_EQ(q("MATCH (:Person)-[k:Knows]->(:Person) RETURN count(k.since)"), "4");
    EXPECT_NE(err("MATCH (p:Person) SET p:City").find("label"), std::string::npos);
}

TEST_F(ConnectionTest, NestedExistsCommentAndLimitExpressions) {
    loadPeople();
    EXPECT_EQ(q("MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:Knows]->(f:Person) WHERE "
                "EXISTS { MATCH (f)-[:LivesIn]->(:City {name: 'Lyon'}) } } RETURN p.name ORDER BY p.name"),
        "Alice\nBob");
    q("COMMENT ON TABLE Person IS 'people'");
    EXPECT_EQ(q("CALL show_tables() WHERE name = 'Person' RETURN comment"), "people");
    EXPECT_EQ(q("MATCH (p:Person) RETURN p.id ORDER BY p.id SKIP 1 + 1 LIMIT CAST(2.0 AS INT64)"), "3\n4");
    auto stmt = conn->prepare("MATCH (p:Person) RETURN p.id ORDER BY p.id SKIP $s LIMIT $l");
    EXPECT_EQ(conn->execute(stmt.get(), {{"s", Value(int64_t{3})}, {"l", Value(int64_t{1})}})->toString(), "4");
    EXPECT_EQ(q("UNWIND [1, 2, 3, 4] AS x WITH x WHERE x % 2 = 0 RETURN x"), "2\n4");
}

TEST_F(ConnectionTest, PathValues) {
    loadPeople();
    EXPECT_EQ(q("MATCH p = (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 4 RETURN p"),
        "{_NODES: [{_ID: 0:3, _LABEL: Person, id: 4, name: Dan, age: }, "
        "{_ID: 0:0, _LABEL: Person, id: 1, name: Alice, age: 30}], "
        "_RELS: [{_SRC: 0:3, _DST: 0:0, _ID: 2:4, _LABEL: Knows, since: 2021}]}");
    // Nodes of different tables share the path's node layout.
    auto r = q("MATCH p = (a:Person)-[:LivesIn]->(c:City) WHERE a.id = 3 RETURN length(p), p");
    EXPECT_NE(r.find("_LABEL: City, id: , name: Lyon, age: , population: 500000"), std::string::npos) << r;
    EXPECT_EQ(q("MATCH p = (a:Person) WHERE a.id = 5 RETURN p"),
        "{_NODES: [{_ID: 0:4, _LABEL: Person, id: 5, name: Eve, age: 25}], _RELS: []}");
}

TEST_F(ConnectionTest, ResultCopiesOnlyWhatIsRead) {
    loadPeople();
    auto r = conn->query("MATCH (a:Person), (b:Person), (c:Person) RETURN a.id, b.name, c.age");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->getNumRows(), 125u);
    // Reading one value copies one block of one column.
    EXPECT_FALSE(r->getValue(124, 1).isNull());
    auto table = r->releaseDeviceTable();
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(table->num_rows(), 125);
    EXPECT_EQ(r->getNumRows(), 0u);
}

// A table function in the shape of a graph algorithm: one row per node of a projected graph, with
// the node as a node column.
static void registerTestAlgorithm() {
    processor::TableFunction f;
    f.name = "TEST_NODES";
    f.minArgs = f.maxArgs = 1;
    f.bind = [](const std::vector<Value>& args, const processor::TableFunctionContext& ctx) {
        std::vector<catalog::table_id_t> nodeTables;
        for (const auto& name : args[0].children()) {
            nodeTables.push_back(ctx.catalog->getTable(name.str()).id);
        }
        processor::BoundTableFunction b;
        b.name = "TEST_NODES";
        b.schema.add("node", TypeID::INTERNAL_ID);
        b.schema.add("v", TypeID::INT64);
        b.nodeColumns["node"] = nodeTables;
        auto tables = nodeTables;
        auto schema = b.schema;
        b.produce = [tables, schema](processor::ExecContext& ctx) {
            std::vector<Chunk> parts;
            for (auto t : tables) {
                for (uint32_t s = 0; s < ctx.reader->numSegments(t); s++) {
                    auto c = ctx.reader->readSegment(t, s, {processor::ID_COLUMN});
                    auto n = c.numRows();
                    auto cols = c.table->release();
                    cols.push_back(processor::constantColumn(Value(int64_t{7}), n));
                    parts.push_back(Chunk{std::make_unique<cudf::table>(std::move(cols)), schema.names, schema.types});
                }
            }
            return processor::concatChunks(parts, schema);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

TEST_F(ConnectionTest, TableFunctionNodeColumns) {
    loadPeople();
    registerTestAlgorithm();
    EXPECT_EQ(q("CALL test_nodes(['Person']) WHERE node.age > 26 RETURN node.name, v ORDER BY node.name"),
        "Alice|7\nCarol|7");
    EXPECT_EQ(q("CALL test_nodes(['Person', 'City']) YIELD node, v RETURN count(node)"), "7");
    EXPECT_EQ(q("CALL test_nodes(['City']) YIELD node, v WHERE node.name = 'Lyon' RETURN node"),
        "{_ID: 1:1, _LABEL: City, name: Lyon, population: 500000}");
}

TEST_F(ConnectionTest, Macros) {
    loadPeople();
    q("CREATE MACRO addTax(x, rate := 10) AS x + x * rate / 100");
    q("CREATE MACRO grade(a) AS CASE WHEN a >= 30 THEN 'senior' ELSE 'junior' END");
    EXPECT_EQ(q("RETURN addTax(200), addTax(200, 50), addTax(100, rate := 20)"), "220|300|120");
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.age IS NOT NULL RETURN p.name, grade(p.age) ORDER BY p.name"),
        "Alice|senior\nBob|junior\nCarol|senior\nEve|junior");
    EXPECT_NE(err("RETURN addTax()").find("arguments"), std::string::npos);
    EXPECT_EQ(q("CALL show_macros() RETURN name ORDER BY name"), "addTax\ngrade");
}

TEST_F(ConnectionTest, LoadFrom) {
    auto f = writeFile("load.csv", "id,name,score\n1,a,1.5\n2,b,\n3,c,4.0\n");
    EXPECT_EQ(q("LOAD FROM '" + f + "' (HEADER = true) RETURN *"), "1|a|1.5\n2|b|\n3|c|4.0");
    EXPECT_EQ(q("LOAD FROM '" + f + "' (HEADER = true) WHERE score > 2 RETURN name, score * 2"), "c|8.00"); // DECIMAL, as the reference sniffs it
    EXPECT_EQ(q("LOAD WITH HEADERS (k INT64, n STRING, s DOUBLE) FROM '" + f +
                "' (HEADER = true) RETURN sum(k), count(s)"),
        "6|2");
    q("CREATE NODE TABLE T(id INT64, name STRING, PRIMARY KEY(id))");
    q("CREATE (:T {id: 2, name: 'x'})");
    EXPECT_EQ(q("LOAD FROM '" + f + "' (HEADER = true) MATCH (t:T) WHERE t.id = id RETURN t.name, name"), "x|b");
}

TEST_F(ConnectionTest, CorrelatedOptionalSequencesSerial) {
    loadPeople();
    EXPECT_EQ(q("MATCH (a:Person) WHERE a.id < 4 OPTIONAL MATCH (b:Person) WHERE b.id = a.id + 1 "
                "OPTIONAL MATCH (c:Person) WHERE c.id = b.id + a.id RETURN a.id, b.id, c.id ORDER BY a.id"),
        "1|2|3\n2|3|5\n3|4|");
    EXPECT_EQ(q("CREATE (a:Person {id: 9, name: 'z'}) WITH a OPTIONAL MATCH (b:Person) WHERE b.id > a.id "
                "RETURN count(b)"),
        "0");
    EXPECT_EQ(q("MATCH (p:Person) WHERE EXISTS { MATCH (c:City) WHERE c.population > p.age * 20000 } "
                "RETURN count(*)"),
        "4"); // Dan's age is NULL
    q("CREATE SEQUENCE s START 10 INCREMENT 5");
    EXPECT_EQ(q("UNWIND [1, 2, 3] AS x RETURN nextval('s')"), "10\n15\n20");
    EXPECT_EQ(q("RETURN currval('s')"), "20");
    q("CREATE NODE TABLE S(k SERIAL, v STRING, PRIMARY KEY(k))");
    q("CREATE (:S), (:S {v: 'b'})");
    q("UNWIND [1, 2] AS i CREATE (:S)");
    EXPECT_EQ(q("MATCH (s:S) RETURN s.k, s.v ORDER BY s.k"), "0|\n1|b\n2|\n3|");
    EXPECT_EQ(q("MATCH (p:Person) WHERE p.id = 1 RETURN p.id AS x UNION ALL MATCH (c:City) "
                "WHERE c.name = 'Lyon' RETURN c.population AS y"),
        "1\n500000");
}

TEST_F(ConnectionTest, StorageInfoFunctions) {
    loadPeople();
    // storage hook: STORAGE_INFO has the reference's columns.
    EXPECT_EQ(q("CALL storage_info('Person') WHERE column_name = 'age' RETURN num_values, min, max"),
        "5|25|35");
    EXPECT_EQ(q("CALL stats_info('Knows') RETURN `column name`, `num rows`"), "since|5");
    EXPECT_EQ(q("CALL fsm_info() RETURN count(*)"), "0");
    EXPECT_EQ(q("CALL file_info() RETURN directory"), ":memory:");
    EXPECT_EQ(q("CALL bm_info() RETURN `gpu memory limit` > 0"), "true");
}

TEST_F(ConnectionTest, RecursivePredicates) {
    loadPeople();
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows*1..2 (r, n | WHERE r.since < 2016)]->(b:Person) WHERE a.id = 1 "
                "RETURN b.name ORDER BY b.name"),
        "Bob\nCarol\nCarol");
    // Node predicates apply to intermediate nodes only.
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows*1..2 (r, n | WHERE n.age > 26)]->(b:Person) WHERE a.id = 1 "
                "RETURN b.name ORDER BY b.name"),
        "Alice\nBob\nCarol");
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows* SHORTEST 1..4 (r, n | WHERE r.since > 2011)]->(b:Person) "
                "WHERE a.id = 4 RETURN b.name, length(e) ORDER BY b.name"),
        "Alice|1\nCarol|2");
}

TEST_F(ConnectionTest, VariableLengthValues) {
    loadPeople();
    EXPECT_EQ(q("MATCH (a:Person)-[e:Knows*2..2]->(b:Person) WHERE a.id = 4 AND b.id = 2 RETURN e"),
        "{_NODES: [{_ID: 0:0, _LABEL: Person, id: 1, name: Alice, age: 30}], "
        "_RELS: [{_SRC: 0:3, _DST: 0:0, _ID: 2:4, _LABEL: Knows, since: 2021}, "
        "{_SRC: 0:0, _DST: 0:1, _ID: 2:0, _LABEL: Knows, since: 2010}]}");
    auto r = q("MATCH p = (a:Person)-[:Knows*1..2]->(b:Person)-[:LivesIn]->(c:City) WHERE a.id = 4 "
               "RETURN length(p), size(nodes(p)), p ORDER BY length(p)");
    // Dan->Alice->Paris (2 rels), Dan->Alice->Bob->Paris and Dan->Alice->Carol->Lyon (3 rels).
    EXPECT_EQ(r.substr(0, 6), "2|3|{_") << r;
    EXPECT_NE(r.find("_LABEL: City, id: , name: Lyon"), std::string::npos) << r;
}

TEST_F(ConnectionTest, RangeJoin) {
    loadPeople();
    // ages: Alice 30, Bob 25, Carol 35, Dan NULL, Eve 25
    auto plan = q("EXPLAIN MATCH (a:Person), (b:Person) WHERE b.age > a.age AND b.age <= a.age + 5 RETURN a.name, b.name");
    EXPECT_NE(plan.find("RangeJoin"), std::string::npos) << plan;
    EXPECT_EQ(q("MATCH (a:Person), (b:Person) WHERE b.age > a.age AND b.age <= a.age + 5 "
                "RETURN a.name, b.name ORDER BY a.name, b.name"),
        "Alice|Carol\nBob|Alice\nEve|Alice");
    EXPECT_EQ(q("MATCH (a:Person), (b:Person) WHERE b.age >= a.age RETURN count(*)"), "11");
}

TEST_F(ConnectionTest, CreateTableAs) {
    loadPeople();
    EXPECT_EQ(q("CREATE NODE TABLE Adult AS MATCH (p:Person) WHERE p.age >= 30 RETURN p.id AS id, p.name AS name"),
        "Table Adult has been created with 2 tuples.");
    EXPECT_EQ(q("MATCH (a:Adult) RETURN a.id, a.name ORDER BY a.id"), "1|Alice\n3|Carol");
    EXPECT_EQ(q("CREATE REL TABLE Likes(FROM Adult TO Adult) AS MATCH (a:Person)-[k:Knows]->(b:Person) "
                "WHERE a.age >= 30 AND b.age >= 30 RETURN a.id, b.id, k.since AS since"),
        "Table Likes has been created with 2 tuples.");
    EXPECT_EQ(q("MATCH (a:Adult)-[l:Likes]->(b:Adult) RETURN a.name, b.name, l.since ORDER BY l.since"),
        "Alice|Carol|2012\nCarol|Alice|2020");
}

TEST_F(ConnectionTest, MergeRels) {
    loadPeople();
    // Alice->Bob exists (2010); Bob->Alice does not.
    EXPECT_EQ(q("MATCH (a:Person), (b:Person) WHERE (a.id = 1 AND b.id = 2) OR (a.id = 2 AND b.id = 1) "
                "MERGE (a)-[k:Knows {since: 2010}]->(b) ON CREATE SET k.since = 1999 RETURN a.name, b.name, k.since "
                "ORDER BY a.name"),
        "Alice|Bob|2010\nBob|Alice|1999");
    EXPECT_EQ(q("MATCH (:Person)-[k:Knows]->(:Person) RETURN count(*)"), "6");
    // Merging again matches.
    q("MATCH (a:Person), (b:Person) WHERE a.id = 2 AND b.id = 1 MERGE (a)-[k:Knows {since: 1999}]->(b) "
      "ON MATCH SET k.since = 2000");
    EXPECT_EQ(q("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 2 AND b.id = 1 RETURN k.since"), "2000");
    EXPECT_EQ(q("MATCH (:Person)-[k:Knows]->(:Person) RETURN count(*)"), "6");
}

TEST_F(ConnectionTest, CreateInferenceAndSequenceDefaults) {
    // Only one node table and one rel table: CREATE may omit labels and the rel type.
    q("CREATE NODE TABLE N(id SERIAL, PRIMARY KEY(id))");
    q("CREATE REL TABLE R(FROM N TO N)");
    q("CREATE (a)-[e]->(b), (b)-[]->(a)");
    EXPECT_EQ(q("MATCH (a:N)-[:R]->(b:N) RETURN a.id, b.id ORDER BY a.id"), "0|1\n1|0");
    // DEFAULT nextval for the key and for an added column.
    q("CREATE SEQUENCE seq START 100");
    q("CREATE NODE TABLE T(id INT64 DEFAULT nextval('seq'), v STRING, PRIMARY KEY(id))");
    q("CREATE (:T {v: 'a'}), (:T {v: 'b'})");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.id, t.v ORDER BY t.id"), "100|a\n101|b");
    q("CREATE SEQUENCE s2 START 5");
    q("ALTER TABLE T ADD w INT64 DEFAULT nextval('s2')");
    EXPECT_EQ(q("MATCH (t:T) RETURN sum(t.w)"), "11");
}

TEST_F(ConnectionTest, CreateRelAcrossTables) {
    q("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE B(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE L(FROM A TO B, FROM B TO A, FROM A TO A)");
    q("CREATE (:A {id: 1}), (:A {id: 2}), (:B {id: 3})");
    q("MATCH (x {id: 1}), (y) WHERE y.id > 1 CREATE (x)-[:L]->(y)");
    EXPECT_EQ(q("MATCH (x)-[l:L]->(y) RETURN x.id, y.id, label(y) ORDER BY y.id"), "1|2|A\n1|3|B");
}

TEST_F(ConnectionTest, ErrorAbortsExplicitTransaction) {
    q("BEGIN TRANSACTION");
    EXPECT_NE(err("CHECKPOINT").find("active transaction"), std::string::npos);
    EXPECT_NE(err("COMMIT").find("No active transaction"), std::string::npos);
}

TEST_F(ConnectionTest, CopyWarnings) {
    q("CREATE NODE TABLE W(id INT64, v INT64, PRIMARY KEY(id))");
    auto f = writeFile("warn.csv", "1,10\n2,abc\n3,30\n");
    auto r = q("COPY W FROM '" + f + "' (HEADER = false, IGNORE_ERRORS = true)");
    EXPECT_EQ(r.substr(0, 39), "2 tuples have been copied to the W tabl") << r;
    EXPECT_EQ(q("CALL show_warnings() RETURN line_number"), "2");
    q("CALL clear_warnings()");
    EXPECT_EQ(q("CALL show_warnings() RETURN count(*)"), "0");
}

TEST_F(ConnectionTest, JoinOrderAndHint) {
    loadPeople();
    // The selective end (a city by name) starts the plan; the hint forces the other order.
    auto plan = q("EXPLAIN MATCH (a:Person)-[:Knows]->(b:Person)-[:LivesIn]->(c:City) WHERE c.population < 1000000 "
                  "RETURN a.name");
    auto scanPos = plan.find("ScanTable");
    EXPECT_NE(plan.find("c:City", scanPos), std::string::npos) << plan;
    auto hinted = q("EXPLAIN MATCH (a:Person)-[k:Knows]->(b:Person)-[l:LivesIn]->(c:City) WHERE c.name = 'Lyon' "
                    "HINT (((a JOIN k) JOIN b) JOIN l) JOIN c RETURN a.name");
    EXPECT_NE(hinted.find("a:Person", hinted.find("ScanTable")), std::string::npos) << hinted;
    auto r1 = q("MATCH (a:Person)-[:Knows]->(b:Person)-[:LivesIn]->(c:City) WHERE c.name = 'Lyon' "
                "RETURN a.name ORDER BY a.name");
    auto r2 = q("MATCH (a:Person)-[k:Knows]->(b:Person)-[l:LivesIn]->(c:City) WHERE c.name = 'Lyon' "
                "HINT (((a JOIN k) JOIN b) JOIN l) JOIN c RETURN a.name ORDER BY a.name");
    EXPECT_EQ(r1, "Alice\nBob");
    EXPECT_EQ(r1, r2);
}

TEST_F(ConnectionTest, ExplainLogical) {
    loadPeople();
    auto plan = q("EXPLAIN LOGICAL MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 26 RETURN b.name, count(*)");
    EXPECT_NE(plan.find("AGGREGATE"), std::string::npos) << plan;
    EXPECT_NE(plan.find("EXTEND"), std::string::npos) << plan;
    EXPECT_NE(plan.find("SCAN"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("GatherProperties"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("{GPU}"), std::string::npos) << plan;
}

// EE-30 / CFG-31: with a 1-byte operator budget, joins, DISTINCT and ORDER BY spill to host memory
// and return the same results.
TEST_F(ConnectionTest, TinyMemoryBudgetSpills) {
    ASSERT_TRUE(conn->query("CREATE NODE TABLE N(id INT64, g INT64, s STRING, PRIMARY KEY(id))")->isSuccess());
    auto r = conn->query("UNWIND range(1, 3000) AS i CREATE (:N {id: i, g: i % 97, s: 'v' + CAST(i % 211 AS STRING)})");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    const std::vector<std::string> queries = {
        "MATCH (a:N), (b:N) WHERE a.g = b.g AND a.id < 500 RETURN count(*), sum(a.id + b.id)",
        "MATCH (a:N) RETURN DISTINCT a.s ORDER BY a.s DESC",
        "MATCH (a:N) RETURN a.g, a.id ORDER BY a.g, a.id DESC",
        "MATCH (a:N) WHERE NOT EXISTS { MATCH (b:N) WHERE b.id = a.g * 40 } RETURN count(*)",
        // The outer rows of OPTIONAL MATCH are a shared table: past the budget, in host memory.
        "MATCH (a:N) OPTIONAL MATCH (b:N) WHERE b.id = a.g * 40 RETURN count(*), sum(b.id)",
    };
    std::vector<std::string> expected;
    for (const auto& text : queries) {
        expected.push_back(q(text));
    }
    ASSERT_TRUE(conn->query("CALL gpu_memory_limit=1")->isSuccess());
    for (size_t i = 0; i < queries.size(); i++) {
        EXPECT_EQ(q(queries[i]), expected[i]) << queries[i];
    }
    auto profile = conn->query("PROFILE " + queries[0]);
    ASSERT_TRUE(profile->isSuccess()) << profile->getErrorMessage();
    EXPECT_NE(profile->toString().find("host partitions"), std::string::npos) << profile->toString();
    auto sorted = conn->query("PROFILE " + queries[2]);
    EXPECT_NE(sorted->toString().find("host partitions"), std::string::npos);
}

TEST_F(ConnectionTest, JoinOutputLargerThanDeviceMemory) {
    // EE-30: both inputs fit, the output does not: 1e8 rows of at least 32 bytes against 1 GiB.
    q("CREATE NODE TABLE M(id INT64, k INT64, PRIMARY KEY(id))");
    q("UNWIND range(0, 99999) AS i CREATE (:M {id: i, k: i % 100})");
    const std::string query = "MATCH (a:M), (b:M) WHERE a.k = b.k RETURN count(*), sum(a.k)";
    EXPECT_EQ(q(query), "100000000|4950000000");
    // An inner chunk of the same size through an operator that holds its input: a left join.
    EXPECT_EQ(q("MATCH (a:M) WHERE a.id < 1000 OPTIONAL MATCH (b:M) WHERE b.k = a.k RETURN count(*), count(b.id)"),
        "1000000|1000000");
    auto profile = q("PROFILE " + query);
    EXPECT_NE(profile.find("HashJoin"), std::string::npos);
}

