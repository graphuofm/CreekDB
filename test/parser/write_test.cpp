#include "parser_test_util.h"

namespace creekdb::parser::test {
namespace {

const Clause& clause(const QueryStatement& q, size_t i) {
    return *q.parts.at(0).clauses.at(i);
}

TEST(WriteTest, Create) {
    EXPECT_EQ(canon("CREATE (:Person {name: 'Alice', age: 30})"), "CREATE (:Person {name: 'Alice', age: 30})");
    EXPECT_EQ(canon("CREATE (a:Endd {num: 42, id: 0}), (:Endd {num: 3}), (:Begin {num: a.id})"),
              "CREATE (a:Endd {num: 42, id: 0}), (:Endd {num: 3}), (:Begin {num: a.id})");
    EXPECT_EQ(canon("MATCH (a:P), (b:P) WHERE a.id = 1 AND b.id = 2 CREATE (a)-[e:K {since: 2020}]->(b) RETURN e"),
              "MATCH (a:P), (b:P) WHERE ((a.id = 1) AND (b.id = 2)) CREATE (a)-[e:K {since: 2020}]->(b) RETURN e");
    EXPECT_EQ(canon("CREATE (a:A)-[:R]->(b:B)<-[:S]-(c:C)"), "CREATE (a:A)-[:R]->(b:B)<-[:S]-(c:C)");
    auto q = first<QueryStatement>("CREATE (a:A {x: 1}), (b:B)");
    const auto& c = clause(*q, 0).as<CreateClause>();
    ASSERT_EQ(c.patterns.size(), 2u);
    EXPECT_EQ(c.patterns[0].nodes[0].labels, (std::vector<std::string>{"A"}));
    EXPECT_EQ(c.validFrom, nullptr);
    EXPECT_TRUE(clause(*q, 0).isUpdating());
}

TEST(WriteTest, Merge) {
    EXPECT_EQ(canon("MERGE (n:test {prop: 'x'}) SET n.y = 1 RETURN n.prop"),
              "MERGE (n:test {prop: 'x'}) SET n.y = 1 RETURN n.prop");
    EXPECT_EQ(canon("MATCH (a:person) WITH a.ID % 7 AS result, a.fName AS name "
                    "MERGE (u:user1 {ID: result}) ON MATCH SET u.name = 'match: ' + name "
                    "ON CREATE SET u.name = 'create: ' + name RETURN u.ID"),
              "MATCH (a:person) WITH (a.ID % 7) AS result, a.fName AS name "
              "MERGE (u:user1 {ID: result}) ON MATCH SET u.name = ('match: ' + name) "
              "ON CREATE SET u.name = ('create: ' + name) RETURN u.ID");
    EXPECT_EQ(canon("UNWIND [1] AS x MATCH (p:P), (q:P) MERGE (p)-[e:likes {id: x}]->(q), (p)-[f:study]->(q) "
                    "ON MATCH SET f.l = cast(x as string), e.id = x + 100"),
              "UNWIND [1] AS x MATCH (p:P), (q:P) MERGE (p)-[e:likes {id: x}]->(q), (p)-[f:study]->(q) "
              "ON MATCH SET f.l = CAST(x AS STRING), e.id = (x + 100)");
    auto q = first<QueryStatement>("MERGE (a:T {id: 1}) ON CREATE SET a.n = 'c' ON MATCH SET a.n = 'm', a.k = 2");
    const auto& m = clause(*q, 0).as<MergeClause>();
    ASSERT_EQ(m.actions.size(), 2u);
    EXPECT_TRUE(m.actions[0].onCreate);
    EXPECT_FALSE(m.actions[1].onCreate);
    EXPECT_EQ(m.actions[1].items.size(), 2u);
}

TEST(WriteTest, Set) {
    EXPECT_EQ(canon("MATCH (a:person) WHERE a.ID = 0 SET a.age = 20, a.name = NULL"),
              "MATCH (a:person) WHERE (a.ID = 0) SET a.age = 20, a.name = NULL");
    EXPECT_EQ(canon("MATCH (a) SET a += {x: 1}"), "MATCH (a) SET a += {x: 1}");
    EXPECT_EQ(canon("MATCH (a) SET a = {x: 1}"), "MATCH (a) SET a = {x: 1}");
    EXPECT_EQ(canon("MATCH (a) SET a:Label1:Label2"), "MATCH (a) SET a:Label1:Label2");
    EXPECT_EQ(canon("MATCH (a)-[e]->() SET e.s.f = 1 RETURN e"), "MATCH (a)-[e]->() SET e.s.f = 1 RETURN e");
    auto q = first<QueryStatement>("MATCH (a) SET a.x = 1, a += $m, a:L");
    const auto& s = clause(*q, 1).as<SetClause>();
    ASSERT_EQ(s.items.size(), 3u);
    EXPECT_EQ(s.items[0].kind, SetItemKind::PROPERTY);
    EXPECT_EQ(s.items[0].target->as<PropertyExpr>().name, "x");
    EXPECT_EQ(s.items[1].kind, SetItemKind::MERGE_MAP);
    EXPECT_EQ(s.items[1].variable, "a");
    EXPECT_EQ(s.items[2].kind, SetItemKind::LABELS);
    EXPECT_EQ(s.items[2].labels, (std::vector<std::string>{"L"}));
    EXPECT_EQ(s.portion, nullptr);
    EXPECT_NE(parseError("MATCH (a) SET a.name, a.fName").find("expected '='"), std::string::npos);
    EXPECT_NE(parseError("MATCH (a) SET f(a) = 1").find("expected a property"), std::string::npos);
}

TEST(WriteTest, DeleteAndRemove) {
    EXPECT_EQ(canon("MATCH (a:person) WHERE a.ID = 0 DELETE a"), "MATCH (a:person) WHERE (a.ID = 0) DELETE a");
    EXPECT_EQ(canon("MATCH (a)-[e]->(b) DETACH DELETE a, b"), "MATCH (a)-[e]->(b) DETACH DELETE a, b");
    EXPECT_EQ(canon("MATCH (p:Post) delete p with count(*) as n return n"),
              "MATCH (p:Post) DELETE p WITH count(*) AS n RETURN n");
    EXPECT_EQ(canon("MATCH (a) REMOVE a.x, a:L"), "MATCH (a) REMOVE a.x, a:L");
    auto q = first<QueryStatement>("MATCH (a) DETACH DELETE a");
    EXPECT_TRUE(clause(*q, 1).as<DeleteClause>().detach);
    auto r = first<QueryStatement>("MATCH (a) REMOVE a.x, a:L1:L2");
    const auto& rm = clause(*r, 1).as<RemoveClause>();
    ASSERT_EQ(rm.items.size(), 2u);
    EXPECT_EQ(rm.items[0].kind, RemoveItemKind::PROPERTY);
    EXPECT_EQ(rm.items[1].kind, RemoveItemKind::LABELS);
    EXPECT_EQ(rm.items[1].labels.size(), 2u);
}

TEST(WriteTest, ClauseOrderAfterUpdates) {
    EXPECT_EQ(canon("MATCH (a) SET a.x = 1 RETURN a"), "MATCH (a) SET a.x = 1 RETURN a");
    EXPECT_EQ(canon("MATCH (a) SET a.x = 1 DELETE a"), "MATCH (a) SET a.x = 1 DELETE a");
    EXPECT_EQ(canon("CREATE (a:A) CREATE (b:B)"), "CREATE (a:A) CREATE (b:B)");
    EXPECT_NE(parseError("MATCH (a) SET a.id = 1 MATCH (b) RETURN b").find("MATCH cannot follow an updating clause"),
              std::string::npos);
    EXPECT_NE(parseError("CREATE (a) UNWIND [1] AS x RETURN x").find("UNWIND cannot follow"), std::string::npos);
    EXPECT_NE(parseError("DELETE a CALL f() RETURN 1").find("CALL cannot follow"), std::string::npos);
}

} // namespace
} // namespace creekdb::parser::test
