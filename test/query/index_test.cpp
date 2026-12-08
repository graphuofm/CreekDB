// IX-10..IX-12 (sorted property indexes) and CN-01..CN-03 (constraints), end to end through Connection. Results with an
// index are compared with the same query planned without it (a predicate the planner cannot look up:
// `coalesce(p.age, p.age)`).
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>

#include <unistd.h>

#include "db_util.h"
#include "storage/storage_manager.h"

using namespace creekdb;
using namespace creekdb::qtest;
namespace fs = std::filesystem;

namespace {

class IndexTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() / ("creekdb_index_" + std::to_string(getpid()) + "_" +
                                               ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }
    std::string file(const std::string& name, const std::string& text) {
        const auto path = (dir_ / name).string();
        std::ofstream(path) << text;
        return path;
    }
    static void run(Connection& c, const std::string& text) {
        auto r = c.query(text);
        ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    }
    static std::string error(Connection& c, const std::string& text) {
        auto r = c.query(text);
        return r->isSuccess() ? "" : r->getErrorMessage();
    }
    // Rows sorted, one per line.
    static std::string rows(Connection& c, const std::string& text) {
        auto r = c.query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        if (!r->isSuccess()) {
            return "<error>";
        }
        auto all = resultRows(*r);
        std::sort(all.begin(), all.end());
        std::string out;
        for (const auto& row : all) {
            out += (out.empty() ? "" : "\n") + row;
        }
        return out;
    }
    static std::string plan(Connection& c, const std::string& text) {
        auto r = c.query("EXPLAIN " + text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->getValue(0, 0).toString() : "";
    }
    // The query as written uses an index; with `coalesce(p.age, p.age)` for `p.age` it cannot; both give the same rows.
    static void sameAsScan(Connection& c, const std::string& query, const std::string& property, int minRows = 1) {
        const auto unindexed = [&] {
            auto q = query;
            const auto replacement = "coalesce(" + property + ", " + property + ")";
            for (size_t at = q.find(property); at != std::string::npos; at = q.find(property, at + replacement.size())) {
                q.replace(at, property.size(), replacement);
            }
            return q;
        }();
        EXPECT_NE(plan(c, query).find("IndexLookup"), std::string::npos) << query << "\n" << plan(c, query);
        EXPECT_EQ(plan(c, unindexed).find("IndexLookup"), std::string::npos) << unindexed;
        const auto expected = rows(c, unindexed);
        EXPECT_EQ(rows(c, query), expected) << query;
        EXPECT_GE(static_cast<int>(std::count(expected.begin(), expected.end(), '\n')) + (expected.empty() ? 0 : 1), minRows)
            << query;
    }
    // P(id, age, name, score), K(w, tag) between consecutive ids below 2000.
    static void load(Connection& c, int n = 10000) {
        run(c, "CREATE NODE TABLE P(id INT64 PRIMARY KEY, age INT64, name STRING, score DOUBLE, born DATE)");
        run(c, "CREATE REL TABLE K(FROM P TO P, w INT64, tag STRING)");
        run(c, "UNWIND range(0, " + std::to_string(n - 1) +
                   ") AS i CREATE (:P {id: i, age: CASE WHEN i % 97 = 0 THEN NULL ELSE i % 100 END, name: 'n' + CAST(i % 37 AS "
                   "STRING), score: i * 0.5, born: date('2000-01-01') + to_days(i % 400)})");
        run(c, "MATCH (a:P), (b:P) WHERE b.id = a.id + 1 AND a.id < 2000 CREATE (a)-[:K {w: a.id % 50, tag: 't' + CAST(a.id % 7 "
               "AS STRING)}]->(b)");
    }
    fs::path dir_;
};

// IX-10: equality and ranges on one column, of several types, give what a scan gives; NULL keys are not found.
TEST_F(IndexTest, EqualityAndRangeLookupsMatchScan) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    load(c);
    run(c, "CREATE INDEX FOR (p:P) ON (p.age)");
    run(c, "CREATE INDEX FOR (p:P) ON (p.name)");
    run(c, "CREATE INDEX by_born FOR (p:P) ON (p.born)");
    sameAsScan(c, "MATCH (p:P) WHERE p.age = 42 RETURN p.id", "p.age", 50);
    sameAsScan(c, "MATCH (p:P) WHERE p.age > 97 RETURN p.id, p.age", "p.age", 100);
    sameAsScan(c, "MATCH (p:P) WHERE p.age >= 3 AND p.age < 5 RETURN p.id", "p.age", 100);
    sameAsScan(c, "MATCH (p:P) WHERE 2 >= p.age RETURN p.id", "p.age", 100);
    sameAsScan(c, "MATCH (p:P) WHERE p.age = 7 RETURN count(*), sum(p.id)", "p.age");
    EXPECT_NE(plan(c, "MATCH (p:P {age: 7}) RETURN count(*)").find("IndexLookup"), std::string::npos);
    sameAsScan(c, "MATCH (p:P) WHERE p.name = 'n5' RETURN p.id", "p.name", 100);
    sameAsScan(c, "MATCH (p:P) WHERE p.born = date('2000-02-01') RETURN p.id", "p.born", 10);
    // A scan with zone maps serves a range that keeps most rows.
    EXPECT_EQ(plan(c, "MATCH (p:P) WHERE p.age > 5 RETURN count(*)").find("IndexLookup"), std::string::npos);
    // Nothing matches a NULL; the index joins later clauses like a scan does.
    EXPECT_EQ(rows(c, "MATCH (p:P) WHERE p.age = NULL RETURN count(*)"), "0");
    sameAsScan(c, "MATCH (p:P)-[k:K]->(q:P) WHERE p.age = 11 RETURN p.id, q.id, k.w", "p.age", 10);
    // Parameters of one execution are constants too.
    auto prepared = c.prepare("MATCH (p:P) WHERE p.age = $a RETURN count(*)");
    auto r = c.execute(prepared.get(), {{"a", Value(int64_t{42})}});
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->getValue(0, 0).toString(), rows(c, "MATCH (p:P) WHERE p.age + 0 = 42 RETURN count(*)"));
    // Without the index the planner scans again.
    run(c, "DROP INDEX P_age_index");
    EXPECT_EQ(plan(c, "MATCH (p:P) WHERE p.age = 42 RETURN p.id").find("IndexLookup"), std::string::npos);
    EXPECT_NE(error(c, "DROP INDEX P_age_index"), "");
    run(c, "DROP INDEX IF EXISTS P_age_index");
    EXPECT_NE(error(c, "CREATE INDEX FOR (p:P) ON (p.nope)"), "");
    EXPECT_NE(error(c, "CREATE INDEX FOR (p:K) ON (p.w)").find("rel table"), std::string::npos);
}

// IX-10: CREATE, MERGE, SET, DELETE and COPY keep the index up to date, inside and across transactions.
TEST_F(IndexTest, WritesMaintainTheIndex) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    load(c, 3000);
    run(c, "CREATE INDEX FOR (p:P) ON (p.age)");
    const std::string q = "MATCH (p:P) WHERE p.age = 5 RETURN p.id, p.name";
    sameAsScan(c, q, "p.age", 30);
    run(c, "CREATE (:P {id: 100000, age: 5, name: 'new'})");
    sameAsScan(c, q, "p.age", 31);
    run(c, "MERGE (p:P {id: 100001}) ON CREATE SET p.age = 5 ON MATCH SET p.age = 6");
    run(c, "MERGE (p:P {id: 100000}) ON CREATE SET p.age = 7 ON MATCH SET p.age = 6");
    sameAsScan(c, q, "p.age", 31);
    run(c, "MATCH (p:P) WHERE p.age = 6 SET p.age = 5");
    sameAsScan(c, q, "p.age", 60);
    run(c, "MATCH (p:P) WHERE p.id < 1000 AND p.age = 5 DETACH DELETE p");
    sameAsScan(c, q, "p.age", 30);
    run(c, "COPY P (id, age, name) FROM '" + file("more.csv", "200000,5,c1\n200001,5,c2\n200002,9,c3\n") + "'");
    sameAsScan(c, q, "p.age", 32);
    // Inside a transaction its own writes are found; a rollback takes them back.
    run(c, "BEGIN TRANSACTION");
    run(c, "CREATE (:P {id: 300000, age: 5})");
    run(c, "MATCH (p:P {id: 200000}) SET p.age = 8");
    sameAsScan(c, q, "p.age", 32);
    run(c, "ROLLBACK");
    sameAsScan(c, q, "p.age", 32);
    EXPECT_EQ(rows(c, "MATCH (p:P) WHERE p.age = 5 AND p.id >= 200000 RETURN p.id"), "200000\n200001");
}

// IX-10, IX-12: the index is on pages after a checkpoint and found again on open; writes only in the log come back
// through replay and are in it too.
TEST_F(IndexTest, IndexSurvivesRestart) {
    const auto path = (dir_ / "db").string();
    const std::string nodes = "MATCH (p:P) WHERE p.age = 21 RETURN p.id";
    const std::string rels = "MATCH (a:P)-[k:K]->(b:P) WHERE k.w = 21 RETURN a.id, b.id";
    std::string expectedNodes, expectedRels;
    {
        Database db(path, testConfig());
        Connection c(&db);
        load(c, 3000);
        run(c, "CREATE INDEX ages FOR (p:P) ON (p.age)");
        run(c, "CREATE INDEX FOR ()-[k:K]->() ON (k.w)");
        run(c, "CHECKPOINT");
        EXPECT_EQ(db.impl().storage().secondaryIndexesOnPages(), 2u);
        expectedNodes = rows(c, nodes);
        expectedRels = rows(c, rels);
    }
    {
        Database db(path, testConfig());
        Connection c(&db);
        EXPECT_EQ(db.impl().storage().secondaryIndexesOnPages(), 2u);
        EXPECT_NE(plan(c, nodes).find("IndexLookup"), std::string::npos);
        EXPECT_NE(plan(c, rels).find("IndexLookup"), std::string::npos);
        EXPECT_EQ(rows(c, nodes), expectedNodes);
        EXPECT_EQ(rows(c, rels), expectedRels);
        // Only in the log from here on.
        run(c, "CALL force_checkpoint_on_close = false");
        run(c, "CALL auto_checkpoint = false");
        run(c, "CREATE (:P {id: 50000, age: 21})");
        run(c, "MATCH (a:P {id: 2500}), (b:P {id: 50000}) CREATE (a)-[:K {w: 21}]->(b)");
        run(c, "MATCH (p:P {id: 21}) SET p.age = 1");
    }
    Database db(path, testConfig());
    Connection c(&db);
    EXPECT_NE(rows(c, "CALL SHOW_INDEXES() RETURN index_name").find("ages"), std::string::npos);
    sameAsScan(c, nodes, "p.age", 30);
    EXPECT_NE(rows(c, nodes).find("50000"), std::string::npos);
    EXPECT_EQ(rows(c, nodes).find("\n21\n"), std::string::npos);
    sameAsScan(c, rels, "k.w", 41);
}

// IX-10: a point lookup through the index beats a scan of the column, and reads a few rows instead of all.
TEST_F(IndexTest, LookupIsFasterThanScan) {
    // The scan's filter on an expression is estimated at a tenth of the table on purpose: its cardinality error
    // goes to a ledger of this test, which the test directory takes away.
    const char* old = std::getenv("CREEKDB_ISSUE_LEDGER");
    const std::string saved = old ? old : "";
    setenv("CREEKDB_ISSUE_LEDGER", (dir_ / "ledger.jsonl").c_str(), 1);
    struct Restore {
        bool had;
        std::string value;
        ~Restore() {
            if (had) {
                setenv("CREEKDB_ISSUE_LEDGER", value.c_str(), 1);
            } else {
                unsetenv("CREEKDB_ISSUE_LEDGER");
            }
        }
    } restore{old != nullptr, saved};
    Database db(":memory:", testConfig());
    Connection c(&db);
    constexpr int64_t n = 4000000;
    run(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY, k INT64)");
    // k: a permutation of the ids, so that zone maps cannot skip segments.
    run(c, "UNWIND range(0, " + std::to_string(n - 1) + ") AS i CREATE (:T {id: i, k: (i * 7919) % " + std::to_string(n) + "})");
    const std::string indexed = "MATCH (t:T) WHERE t.k = $k RETURN t.id";
    const std::string scanned = "MATCH (t:T) WHERE t.k + 0 = $k RETURN t.id";
    ASSERT_EQ(rows(c, "MATCH (t:T) RETURN count(*)"), std::to_string(n));
    run(c, "CREATE INDEX FOR (t:T) ON (t.k)");
    auto timeOf = [&](const std::string& q) {
        auto prepared = c.prepare(q);
        double best = 1e9;
        for (int i = 0; i < 7; i++) {
            const auto start = std::chrono::steady_clock::now();
            auto r = c.execute(prepared.get(), {{"k", Value(int64_t{(i * 7919 * 13) % n})}});
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
            EXPECT_EQ(r->getNumRows(), 1u);
            best = std::min(best, ms);
        }
        return best;
    };
    // The GPU is shared: a busy round says little, so up to three rounds.
    double index = 0, scan = 0;
    for (int round = 0; round < 3; round++) {
        index = timeOf(indexed);
        scan = timeOf(scanned);
        if (index < scan) {
            break;
        }
    }
    std::printf("point lookup over %lld rows: index %.3f ms, scan %.3f ms\n", static_cast<long long>(n), index, scan);
    EXPECT_LT(index, scan);
}

// IX-11: an index of several columns: equal values on all, or on all but the last and a range on that.
TEST_F(IndexTest, CompositeIndexMatchesScan) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    load(c);
    run(c, "CREATE INDEX name_age FOR (p:P) ON (p.name, p.age)");
    sameAsScan(c, "MATCH (p:P) WHERE p.name = 'n5' AND p.age = 5 RETURN p.id", "p.age", 3);
    sameAsScan(c, "MATCH (p:P) WHERE p.age = 5 AND 'n5' = p.name RETURN p.id", "p.age", 3);
    sameAsScan(c, "MATCH (p:P) WHERE p.name = 'n5' AND p.age < 20 RETURN p.id, p.age", "p.age", 40);
    sameAsScan(c, "MATCH (p:P) WHERE p.name = 'n5' AND p.age > 90 AND p.age <= 95 RETURN p.id", "p.age", 5);
    // A prefix alone does not use it: rows with a NULL in a later column are not in it.
    EXPECT_EQ(plan(c, "MATCH (p:P) WHERE p.name = 'n5' RETURN p.id").find("IndexLookup"), std::string::npos);
    run(c, "MATCH (p:P) WHERE p.name = 'n5' AND p.age = 5 SET p.age = 6");
    sameAsScan(c, "MATCH (p:P) WHERE p.name = 'n5' AND p.age = 6 RETURN p.id", "p.age", 3);
    EXPECT_EQ(rows(c, "MATCH (p:P) WHERE p.name = 'n5' AND p.age = 5 RETURN count(*)"), "0");
}

// IX-12: rel properties: the rels come from the index, their end nodes from the rels.
TEST_F(IndexTest, RelPropertyIndexMatchesScan) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    load(c);
    run(c, "CREATE INDEX FOR ()-[k:K]-() ON (k.w)");
    run(c, "CREATE INDEX FOR ()-[k:K]-() ON (k.tag, k.w)");
    sameAsScan(c, "MATCH (a:P)-[k:K]->(b:P) WHERE k.w = 7 RETURN a.id, b.id, k.tag", "k.w", 40);
    sameAsScan(c, "MATCH (b:P)<-[k:K]-(a:P) WHERE k.w = 7 RETURN a.id, b.age", "k.w", 40);
    sameAsScan(c, "MATCH (a:P)-[k:K]->(b:P) WHERE k.w < 2 RETURN a.id, b.id", "k.w", 80);
    sameAsScan(c, "MATCH (a:P)-[k:K]->(b:P) WHERE k.tag = 't3' AND k.w = 10 RETURN a.id", "k.w", 5);
    sameAsScan(c, "MATCH (a:P)-[k:K]->(b:P)-[:K]->(x:P) WHERE k.w = 9 RETURN a.id, x.id", "k.w", 39);
    // An end node found by its key starts the pattern instead.
    EXPECT_EQ(plan(c, "MATCH (a:P {id: 7})-[k:K]->(b:P) WHERE k.w = 7 RETURN b.id").find("IndexLookup"), std::string::npos);
    EXPECT_EQ(rows(c, "MATCH (a:P {id: 7})-[k:K]->(b:P) WHERE k.w = 7 RETURN b.id"), "8");
    // Written rels are found, deleted ones are not.
    run(c, "MATCH (a:P {id: 5000}), (b:P {id: 5001}) CREATE (a)-[:K {w: 7, tag: 'x'}]->(b)");
    run(c, "MATCH (a:P)-[k:K]->(b:P) WHERE a.id = 7 DELETE k");
    run(c, "MATCH (a:P)-[k:K]->(b:P) WHERE a.id = 57 SET k.w = 8");
    sameAsScan(c, "MATCH (a:P)-[k:K]->(b:P) WHERE k.w = 7 RETURN a.id, b.id, k.tag", "k.w", 39);
    EXPECT_NE(rows(c, "MATCH (a:P)-[k:K]->(b:P) WHERE k.w = 7 RETURN a.id").find("5000"), std::string::npos);
}

// CN-01: unique columns, one or several, checked on every write including within a statement and a transaction; a
// violation fails the statement and rolls the transaction back. NULLs do not collide.
TEST_F(IndexTest, UniqueConstraints) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE U(id INT64 PRIMARY KEY, email STRING UNIQUE, a INT64, b STRING, UNIQUE (a, b))");
    run(c, "CREATE (:U {id: 1, email: 'x', a: 1, b: 'p'}), (:U {id: 2, email: 'y', a: 1, b: 'q'}), (:U {id: 3}), (:U {id: 4})");
    EXPECT_NE(error(c, "CREATE (:U {id: 5, email: 'x'})").find("duplicated value x of U(email)"), std::string::npos);
    EXPECT_NE(error(c, "UNWIND [6, 7] AS i CREATE (:U {id: i, email: 'z'})").find("U_email_unique"), std::string::npos);
    EXPECT_NE(error(c, "CREATE (:U {id: 8, a: 1, b: 'q'})").find("(1, q) of U(a, b)"), std::string::npos);
    run(c, "CREATE (:U {id: 9, a: 1, b: NULL}), (:U {id: 10, a: 1, b: NULL})"); // NULLs never equal
    EXPECT_NE(error(c, "MATCH (u:U {id: 2}) SET u.email = 'x'"), "");
    EXPECT_NE(error(c, "COPY U (id, email) FROM '" + file("dup.csv", "11,w\n12,w\n") + "'"), "");
    EXPECT_NE(error(c, "MERGE (u:U {id: 13}) ON CREATE SET u.email = 'y'"), "");
    EXPECT_EQ(rows(c, "MATCH (u:U) RETURN count(*)"), "6");
    // Two statements of one transaction collide: the second fails and the transaction is gone.
    run(c, "BEGIN TRANSACTION");
    run(c, "CREATE (:U {id: 20, email: 'm'})");
    EXPECT_NE(error(c, "CREATE (:U {id: 21, email: 'm'})"), "");
    EXPECT_NE(error(c, "COMMIT").find("No active transaction"), std::string::npos);
    EXPECT_EQ(rows(c, "MATCH (u:U) WHERE u.id >= 20 RETURN count(*)"), "0");
    // Moving a value away and another onto it in one statement is fine.
    run(c, "MATCH (u:U) WHERE u.id IN [1, 2] SET u.email = CASE u.id WHEN 1 THEN 'y' ELSE 'x' END");
    EXPECT_EQ(rows(c, "MATCH (u:U) WHERE u.id IN [1, 2] RETURN u.id, u.email"), "1|y\n2|x");
    // A new constraint checks the rows already there.
    run(c, "CREATE NODE TABLE V(id INT64 PRIMARY KEY, c INT64)");
    run(c, "CREATE (:V {id: 1, c: 5}), (:V {id: 2, c: 5})");
    EXPECT_NE(error(c, "CREATE CONSTRAINT vc FOR (v:V) REQUIRE v.c IS UNIQUE").find("duplicated value 5"), std::string::npos);
    EXPECT_EQ(rows(c, "CALL SHOW_CONSTRAINTS() RETURN constraint_name"), "U_a_b_unique\nU_email_unique");
    run(c, "MATCH (v:V {id: 2}) SET v.c = 6");
    run(c, "CREATE CONSTRAINT vc FOR (v:V) REQUIRE v.c IS UNIQUE");
    EXPECT_NE(error(c, "CREATE (:V {id: 3, c: 6})"), "");
    // The constraint's index serves lookups.
    EXPECT_NE(plan(c, "MATCH (u:U) WHERE u.email = 'x' RETURN u.id").find("IndexLookup"), std::string::npos);
    EXPECT_EQ(rows(c, "MATCH (u:U) WHERE u.email = 'x' RETURN u.id"), "2");
    run(c, "DROP CONSTRAINT vc");
    run(c, "CREATE (:V {id: 3, c: 6})");
    EXPECT_NE(error(c, "CREATE CONSTRAINT FOR ()-[r:R]-() REQUIRE r.x IS UNIQUE"), "");
}

// CN-02: NOT NULL (the property must exist) on nodes and rels, by CREATE, SET, COPY and on the rows already there.
TEST_F(IndexTest, NotNullConstraints) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE N(id INT64 PRIMARY KEY, name STRING NOT NULL, x INT64)");
    run(c, "CREATE REL TABLE E(FROM N TO N, w INT64 NOT NULL)");
    run(c, "CREATE (:N {id: 1, name: 'a'}), (:N {id: 2, name: 'b'})");
    EXPECT_NE(error(c, "CREATE (:N {id: 3})").find("Found NULL in N.name"), std::string::npos);
    EXPECT_NE(error(c, "MATCH (n:N {id: 1}) SET n.name = NULL"), "");
    EXPECT_NE(error(c, "MATCH (n:N {id: 1}) REMOVE n.name"), "");
    EXPECT_NE(error(c, "COPY N FROM '" + file("n.csv", "4,,1\n") + "'"), "");
    EXPECT_NE(error(c, "MATCH (a:N {id: 1}), (b:N {id: 2}) CREATE (a)-[:E]->(b)").find("E_w_not_null"), std::string::npos);
    run(c, "MATCH (a:N {id: 1}), (b:N {id: 2}) CREATE (a)-[:E {w: 3}]->(b)");
    EXPECT_NE(error(c, "MATCH ()-[e:E]->() SET e.w = NULL"), "");
    EXPECT_EQ(rows(c, "MATCH (n:N) RETURN n.id, n.name"), "1|a\n2|b");
    EXPECT_NE(error(c, "CREATE CONSTRAINT FOR (n:N) REQUIRE n.x IS NOT NULL").find("Found NULL in N.x"), std::string::npos);
    run(c, "MATCH (n:N) SET n.x = n.id");
    run(c, "CREATE CONSTRAINT FOR (n:N) REQUIRE (n.x) IS NOT NULL");
    EXPECT_NE(error(c, "CREATE (:N {id: 5, name: 'e'})").find("N_x_not_null"), std::string::npos);
    run(c, "CREATE (:N {id: 5, name: 'e', x: 0})");
    EXPECT_NE(error(c, "ALTER TABLE N ADD y INT64 NOT NULL"), "");
}

// CN-03: CHECK conditions, in the table definition and by CREATE CONSTRAINT, evaluated on the GPU over the written rows;
// NULL passes.
TEST_F(IndexTest, CheckConstraints) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "CREATE NODE TABLE C(id INT64 PRIMARY KEY, lo INT64 CHECK (lo >= 0), hi INT64, s STRING, CHECK (lo <= hi))");
    run(c, "CREATE REL TABLE CR(FROM C TO C, w DOUBLE, CHECK (w >= 0 AND w <= 1))");
    run(c, "CREATE (:C {id: 1, lo: 1, hi: 2}), (:C {id: 2, lo: NULL, hi: 5}), (:C {id: 3})");
    EXPECT_NE(error(c, "CREATE (:C {id: 4, lo: -1, hi: 2})").find("C_lo_check"), std::string::npos);
    EXPECT_NE(error(c, "CREATE (:C {id: 4, lo: 3, hi: 2})").find("lo <= hi"), std::string::npos);
    EXPECT_NE(error(c, "MATCH (n:C {id: 1}) SET n.hi = 0"), "");
    EXPECT_NE(error(c, "COPY C FROM '" + file("c.csv", "5,9,1,x\n") + "'"), "");
    EXPECT_NE(error(c, "MATCH (a:C {id: 1}), (b:C {id: 2}) CREATE (a)-[:CR {w: 1.5}]->(b)"), "");
    run(c, "MATCH (a:C {id: 1}), (b:C {id: 2}) CREATE (a)-[:CR {w: 0.5}]->(b)");
    run(c, "CREATE CONSTRAINT short FOR (n:C) REQUIRE CHECK (n.s <> 'long')");
    EXPECT_NE(error(c, "CREATE (:C {id: 6, s: 'long'})").find("short"), std::string::npos);
    run(c, "CREATE CONSTRAINT FOR (n:C) REQUIRE n.id < 1000");
    EXPECT_NE(error(c, "CREATE (:C {id: 1000})").find("C_check_2"), std::string::npos);
    // Many rows at once, one bad.
    EXPECT_NE(error(c, "UNWIND range(10, 500) AS i CREATE (:C {id: i, lo: CASE WHEN i = 333 THEN -5 ELSE i END, hi: 1000})"), "");
    run(c, "UNWIND range(10, 500) AS i CREATE (:C {id: i, lo: i, hi: 1000})");
    EXPECT_EQ(rows(c, "MATCH (n:C) RETURN count(*)"), "494");
    // What a CHECK cannot hold, and the rows a new one finds.
    EXPECT_NE(error(c, "CREATE CONSTRAINT FOR (n:C) REQUIRE CHECK (n.lo < rand())"), "");
    EXPECT_NE(error(c, "CREATE CONSTRAINT FOR (n:C) REQUIRE CHECK (count(n.lo) > 0)"), "");
    EXPECT_NE(error(c, "CREATE CONSTRAINT FOR (n:C) REQUIRE CHECK (n.lo + 1)"), "");
    EXPECT_NE(error(c, "CREATE CONSTRAINT FOR (n:C) REQUIRE CHECK (n.lo > 5)").find("violates"), std::string::npos);
    EXPECT_NE(error(c, "ALTER TABLE C RENAME lo TO low").find("reads it"), std::string::npos);
    run(c, "DROP CONSTRAINT short");
    run(c, "CREATE (:C {id: 7, s: 'long'})");
}

// G18: a property name that starts with an underscore is an ordinary name wherever a property is named.
// CREATE and ALTER ADD took such names, ALTER RENAME refused them and a CHECK could not read them. The names
// the engine reads from every row stay reserved in all three, and a CHECK still reads properties only.
TEST_F(IndexTest, UnderscoreNamesAreOrdinaryProperties) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    const auto npos = std::string::npos;
    run(c, "CREATE NODE TABLE U(id INT64 PRIMARY KEY, _lo INT64 CHECK (_lo >= 0), hi INT64, CHECK (_lo <= hi))");
    run(c, "CREATE REL TABLE UR(FROM U TO U, _w DOUBLE, CHECK (_w >= 0))");
    run(c, "CREATE (:U {id: 1, _lo: 1, hi: 2}), (:U {id: 2, _lo: NULL, hi: 5})");
    EXPECT_NE(error(c, "CREATE (:U {id: 3, _lo: -1, hi: 2})").find("U__lo_check"), npos);
    EXPECT_NE(error(c, "CREATE (:U {id: 3, _lo: 9, hi: 2})").find("_lo <= hi"), npos);
    EXPECT_NE(error(c, "MATCH (a:U {id: 1}), (b:U {id: 2}) CREATE (a)-[:UR {_w: -0.5}]->(b)"), "");
    run(c, "MATCH (a:U {id: 1}), (b:U {id: 2}) CREATE (a)-[:UR {_w: 0.5}]->(b)");
    run(c, "CREATE CONSTRAINT small FOR (n:U) REQUIRE CHECK (n._lo < 100)");
    EXPECT_NE(error(c, "CREATE (:U {id: 4, _lo: 150, hi: 200})").find("small"), npos);
    EXPECT_EQ(rows(c, "MATCH (n:U) RETURN n.id, n._lo"), "1|1\n2|");
    // RENAME to and from such names, and ADD.
    run(c, "CREATE NODE TABLE V(id INT64 PRIMARY KEY, a INT64, _b INT64)");
    run(c, "CREATE (:V {id: 1, a: 10, _b: 20})");
    run(c, "ALTER TABLE V RENAME a TO _a");
    run(c, "ALTER TABLE V RENAME _b TO b");
    run(c, "ALTER TABLE V RENAME b TO __b2");
    run(c, "ALTER TABLE V ADD _c INT64 DEFAULT 7");
    EXPECT_EQ(rows(c, "MATCH (v:V) RETURN v._a, v.__b2, v._c"), "10|20|7");
    run(c, "CREATE CONSTRAINT FOR (v:V) REQUIRE CHECK (v._a < v.__b2)");
    EXPECT_NE(error(c, "CREATE (:V {id: 2, _a: 5, __b2: 5})").find("violates"), npos);
    // Reserved for the engine, whoever names the property and however it is spelled.
    for (const std::string name : {"_ID", "_id", "_LABEL", "_SRC", "_DST", "_VALID", "_valid"}) {
        EXPECT_NE(error(c, "ALTER TABLE V RENAME _c TO " + name).find("reserved property name"), npos) << name;
        EXPECT_NE(error(c, "ALTER TABLE V ADD " + name + " INT64").find("reserved property name"), npos) << name;
        EXPECT_NE(error(c, "CREATE NODE TABLE W(id INT64 PRIMARY KEY, " + name + " INT64)").find("reserved property name"), npos) << name;
    }
    EXPECT_NE(error(c, "ALTER TABLE V RENAME _c TO _a").find("already has property"), npos);
    // The engine's own columns of a row are no properties: a CHECK cannot read them.
    EXPECT_NE(error(c, "CREATE CONSTRAINT FOR (v:V) REQUIRE CHECK (id(v) IS NOT NULL)").find("only the properties of the row"), npos);
    EXPECT_NE(error(c, "CREATE CONSTRAINT FOR (v:V) REQUIRE CHECK (label(v) = 'V')").find("only the properties of the row"), npos);
    EXPECT_EQ(rows(c, "MATCH (v:V) RETURN v._a, v.__b2, v._c"), "10|20|7");
}

} // namespace
