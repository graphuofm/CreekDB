// AS OF SYSTEM TIME end to end (guide/10 TQ-02): an on-disk database with a system-versioned table,
// reads at past commit times through creekdb::Connection, also in front of a T_* call.
#include <filesystem>

#include "e2e_util.h"
#include "expression/fusion.h"
#include "storage/storage_manager.h"

using namespace creekdb;
using namespace creekdb::temporal::testing;

namespace {

class TemporalE2ESystemTimeTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir = std::filesystem::path(::testing::TempDir()) /
              ("creekdb_temporal_asof_" + std::to_string(::getpid()));
        std::filesystem::remove_all(dir);
        db = std::make_unique<Database>(dir.string(), e2eConfig());
        conn = std::make_unique<Connection>(db.get());
    }
    void TearDown() override {
        conn.reset();
        db.reset();
        std::filesystem::remove_all(dir);
    }
    std::vector<std::string> rows(const std::string& q) {
        auto r = conn->query(q);
        EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
        std::vector<std::string> out;
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); i++) {
            std::string s;
            for (uint64_t c = 0; c < r->getNumColumns(); c++) {
                s += (c ? "|" : "") + r->getValue(i, c).toString();
            }
            out.push_back(s);
        }
        return out;
    }
    int64_t now() { return db->impl().storage().lastCommitTs(); }

    std::filesystem::path dir;
    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

using Rows = std::vector<std::string>;

// TT-10: NOW() is one value per statement; the commit time of a write is later than the NOW() of
// the writing statement, so AS OF that NOW() does not see the write.
TEST_F(TemporalE2ESystemTimeTest, NowOncePerStatement) {
    EXPECT_EQ(rows("UNWIND range(1, 2000) AS i RETURN count(DISTINCT NOW())"), Rows{"1"});
    EXPECT_EQ(rows("RETURN NOW() = CURRENT_TIMESTAMP()"), Rows{"true"});
    rows("CREATE NODE TABLE E(id INT64, at TIMESTAMP, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    rows("CREATE (:E {id: 1, at: NOW()})");
    auto at = rows("MATCH (e:E) RETURN e.at")[0];
    EXPECT_EQ(rows("MATCH (e:E) AS OF SYSTEM TIME timestamp('" + at + "') RETURN count(*)"), Rows{"0"});
    EXPECT_EQ(rows("MATCH (e:E) RETURN count(*)"), Rows{"1"});
}

// TQ-03: "at t2, what did we believe held at t1": both qualifiers together; TU-07 corrections stay
// visible in the past.
TEST_F(TemporalE2ESystemTimeTest, Bitemporal) {
    rows("CREATE NODE TABLE Acc(id INT64, bal INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt)) WITH SYSTEM VERSIONING");
    rows("CREATE (:Acc {id: 1, bal: 100, vf: 0, vt: NULL})");
    const int64_t before = now();
    rows("MATCH (a:Acc {id: 1}) SET a.bal = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    const int64_t after = now();
    const auto asOf = [](int64_t t) { return " AS OF SYSTEM TIME " + std::to_string(t) + " "; };
    EXPECT_EQ(rows("MATCH (a:Acc) AT VALID TIME 15" + asOf(after) + "RETURN a.bal"), Rows{"50"});
    EXPECT_EQ(rows("MATCH (a:Acc) AT VALID TIME 15" + asOf(before) + "RETURN a.bal"), Rows{"100"});
    EXPECT_EQ(rows("MATCH (a:Acc) AT VALID TIME 25" + asOf(after) + "RETURN a.bal"), Rows{"100"});
    // AeonG spelling, written before and after the valid-time qualifier.
    EXPECT_EQ(rows("MATCH (a:Acc) FOR TT AS OF " + std::to_string(before) + " AT VALID TIME 15 RETURN a.bal"), Rows{"100"});
}

// Review C7 / V22: inside an explicit transaction AS OF SYSTEM TIME at or after the snapshot's commit
// time reads the snapshot; an earlier time still needs the rebuild path outside transactions.
TEST_F(TemporalE2ESystemTimeTest, AsOfInsideTransaction) {
    rows("CREATE NODE TABLE N(id INT64, x INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    rows("CREATE (:N {id: 1, x: 10})");
    const int64_t t1 = now();
    rows("MATCH (n:N) SET n.x = 11");
    const int64_t t2 = now();
    rows("BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(rows("MATCH (n:N) AS OF SYSTEM TIME " + std::to_string(t2) + " RETURN n.x"), Rows{"11"});
    EXPECT_EQ(rows("MATCH (n:N) AS OF SYSTEM TIME " + std::to_string(t2 + 1000) + " RETURN n.x"), Rows{"11"});
    EXPECT_EQ(rows("MATCH (n:N) AS OF SYSTEM TIME NOW() RETURN n.x"), Rows{"11"});
    rows("COMMIT");
    rows("BEGIN TRANSACTION READ ONLY");
    auto earlier = conn->query("MATCH (n:N) AS OF SYSTEM TIME " + std::to_string(t1) + " RETURN n.x");
    EXPECT_FALSE(earlier->isSuccess());
    EXPECT_NE(earlier->getErrorMessage().find("explicit transactions"), std::string::npos) << earlier->getErrorMessage();
    // (the failed statement ended the transaction)
    EXPECT_EQ(rows("MATCH (n:N) AS OF SYSTEM TIME " + std::to_string(t1) + " RETURN n.x"), Rows{"10"});
    // A write transaction sees its own view at or after the snapshot.
    rows("BEGIN TRANSACTION");
    rows("MATCH (n:N) SET n.x = 12");
    EXPECT_EQ(rows("MATCH (n:N) AS OF SYSTEM TIME " + std::to_string(t2) + " RETURN n.x"), Rows{"12"});
    rows("ROLLBACK");
    EXPECT_EQ(rows("MATCH (n:N) RETURN n.x"), Rows{"11"});
}

// TQ-05 / TE-02: all versions in a range of transaction time; TX_FROM / TX_TO read with them; a rel
// pattern joins version rows by id.
TEST_F(TemporalE2ESystemTimeTest, SystemTimeRange) {
    rows("CREATE NODE TABLE N(id INT64, x INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    rows("CREATE REL TABLE E(FROM N TO N, w INT64) WITH SYSTEM VERSIONING");
    rows("CREATE (:N {id: 1, x: 10}), (:N {id: 2, x: 20})");
    const int64_t t1 = now();
    rows("MATCH (n:N {id: 1}) SET n.x = 11");
    const int64_t t2 = now();
    rows("MATCH (a:N {id: 1}), (b:N {id: 2}) CREATE (a)-[:E {w: 5}]->(b)");
    const int64_t t3 = now();
    rows("MATCH (n:N {id: 1}) SET n.x = 12");
    const int64_t t4 = now();
    rows("MATCH (n:N {id: 2}) DETACH DELETE n");
    const int64_t t5 = now();
    auto range = [](int64_t a, int64_t b) { return " FOR SYSTEM TIME FROM " + std::to_string(a) + " TO " + std::to_string(b) + " "; };
    auto between = [](int64_t a, int64_t b) { return " FOR SYSTEM TIME BETWEEN " + std::to_string(a) + " AND " + std::to_string(b) + " "; };
    // Everything ever, in order.
    EXPECT_EQ(rows("MATCH (n:N)" + range(0, t5 + 1) + "RETURN n.id, n.x ORDER BY n.id, n.x"),
        (Rows{"1|10", "1|11", "1|12", "2|20"}));
    // NEW-4: a LIMIT without ORDER BY over a system-time range keeps its rows (it returned every version).
    EXPECT_EQ(rows("MATCH (n:N)" + range(0, t5 + 1) + "RETURN n.x LIMIT 1").size(), 1u);
    EXPECT_EQ(rows("MATCH (n:N)" + range(0, t5 + 1) + "RETURN n.x SKIP 1 LIMIT 2").size(), 2u);
    // FROM a TO b excludes b, BETWEEN includes it: 11 begins exactly at t2.
    EXPECT_EQ(rows("MATCH (n:N {id: 1})" + range(t1, t2) + "RETURN n.x ORDER BY n.x"), Rows{"10"});
    EXPECT_EQ(rows("MATCH (n:N {id: 1})" + between(t1, t2) + "RETURN n.x ORDER BY n.x"), (Rows{"10", "11"}));
    EXPECT_EQ(rows("MATCH (n:N {id: 1})" + range(t2, t3 + 1) + "RETURN n.x ORDER BY n.x"), Rows{"11"});
    // Review W2: an empty or inverted range is the empty set (SQL:2011), not the versions alive across it;
    // BETWEEN a AND a is the instant a; BETWEEN up to INT64_MAX does not overflow.
    EXPECT_EQ(rows("MATCH (n:N {id: 1})" + range(t2 + 1, t2 + 1) + "RETURN n.x"), Rows{});
    EXPECT_EQ(rows("MATCH (n:N {id: 2})" + range(t4, t1) + "RETURN n.x"), Rows{});
    EXPECT_EQ(rows("MATCH (n:N {id: 2})" + between(t4, t1) + "RETURN n.x"), Rows{});
    EXPECT_EQ(rows("MATCH (n:N {id: 1})" + between(t2 + 1, t2 + 1) + "RETURN n.x"), Rows{"11"});
    EXPECT_EQ(rows("MATCH (n:N {id: 1})" + between(t4, INT64_MAX) + "RETURN n.x"), Rows{"12"});
    EXPECT_EQ(rows("MATCH (a:N)-[e:E]->(b:N)" + range(t4, t3) + "RETURN a.x"), Rows{});
    // AeonG spelling; TX_FROM / TX_TO of the versions.
    EXPECT_EQ(rows("MATCH (n:N {id: 1}) FOR TT FROM " + std::to_string(t2) + " TO " + std::to_string(t3) + " RETURN TX_FROM(n) = TIMESTAMP '1970-01-01', TX_TO(n) IS NULL"),
        Rows{"false|false"});
    // TT-07 on the current rows: TX_FROM is the commit, TX_TO open; TX_PERIOD is both.
    EXPECT_EQ(rows("MATCH (n:N {id: 1}) RETURN TX_TO(n) IS NULL, TO_EPOCH_MS(TX_FROM(n)) * 1000 <= " + std::to_string(t4) + ", TX_PERIOD(n) = PERIOD(TX_FROM(n), NULL)"),
        Rows{"true|true|true"});
    // The rel with both ends, as they were in the range; the deleted node's version is found.
    EXPECT_EQ(rows("MATCH (a:N)-[e:E]->(b:N)" + range(t3, t4) + "RETURN a.x, e.w, b.x"), Rows{"11|5|20"});
    EXPECT_EQ(rows("MATCH (a:N)-[e:E]->(b:N)" + range(0, t5 + 1) + "RETURN a.x, e.w, b.x ORDER BY a.x"),
        (Rows{"10|5|20", "11|5|20", "12|5|20"}));
    auto plan = conn->query("EXPLAIN MATCH (n:N)" + range(0, t5) + "RETURN n.x");
    ASSERT_TRUE(plan->isSuccess()) << plan->getErrorMessage();
    EXPECT_NE(plan->toString().find("SystemVersionScan"), std::string::npos) << plan->toString();
}

// TQ-12: the changes committed in (t1, t2], in commit order.
TEST_F(TemporalE2ESystemTimeTest, Changes) {
    rows("CREATE NODE TABLE M(id INT64, x INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    const int64_t t0 = now();
    rows("CREATE (:M {id: 1, x: 10})");
    const int64_t t1 = now();
    rows("MATCH (n:M {id: 1}) SET n.x = 11");
    const int64_t t2 = now();
    rows("MATCH (n:M {id: 1}) DELETE n");
    const int64_t t3 = now();
    auto call = [](int64_t a, int64_t b) { return "CALL CHANGES('M', " + std::to_string(a) + ", " + std::to_string(b) + ") "; };
    EXPECT_EQ(rows(call(t0, t3) + "RETURN op, txn ORDER BY txn"),
        (Rows{"insert|" + std::to_string(t1), "update|" + std::to_string(t2), "delete|" + std::to_string(t3)}));
    EXPECT_EQ(rows(call(t1, t2) + "RETURN op, x"), Rows{"update|11"});
    auto bad = conn->query("CALL CHANGES('Nope', 0, 1) RETURN op");
    EXPECT_FALSE(bad->isSuccess());
}

// TO-02: at or after the last commit the current store answers: the same rows, no history needed (an
// in-memory database keeps none).
TEST_F(TemporalE2ESystemTimeTest, SnapshotRewrite) {
    rows("CREATE NODE TABLE S(id INT64, x INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    rows("CREATE (:S {id: 1, x: 1}), (:S {id: 2, x: 2})");
    const int64_t t1 = now();
    rows("MATCH (n:S {id: 1}) SET n.x = 5");
    const int64_t t2 = now();
    // History path and current path.
    EXPECT_EQ(rows("MATCH (n:S) AS OF SYSTEM TIME " + std::to_string(t1) + " RETURN n.x ORDER BY n.id"), (Rows{"1", "2"}));
    EXPECT_EQ(rows("MATCH (n:S) AS OF SYSTEM TIME " + std::to_string(t2) + " RETURN n.x ORDER BY n.id"), (Rows{"5", "2"}));
    EXPECT_EQ(rows("MATCH (n:S) AS OF SYSTEM TIME " + std::to_string(t2 + 1000000) + " RETURN n.x ORDER BY n.id"), (Rows{"5", "2"}));
    Database memory(":memory:", e2eConfig());
    Connection c(&memory);
    ASSERT_TRUE(c.query("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")->isSuccess());
    ASSERT_TRUE(c.query("CREATE (:T {id: 1})")->isSuccess());
    auto r = c.query("MATCH (n:T) AS OF SYSTEM TIME NOW() + INTERVAL('1 day') RETURN count(*)");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->getValue(0, 0).toString(), "1");
}

// A state rebuilt for AS OF keeps the table's current offsets, the later ones as dead rows: every graph
// function has to answer as if those vertices were not there, as a database of that state does.
TEST_F(TemporalE2ESystemTimeTest, GraphFunctionsOfAPastState) {
    const std::vector<std::string> before = {
        "CREATE NODE TABLE N(id INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING",
        "CREATE REL TABLE E(FROM N TO N, w DOUBLE) WITH SYSTEM VERSIONING",
    };
    const std::vector<std::string> past = {
        "CREATE (:N {id: 1}), (:N {id: 2}), (:N {id: 3}), (:N {id: 4})",
        "MATCH (a:N {id: 1}), (b:N {id: 2}) CREATE (a)-[:E {w: 1.0}]->(b)",
        "MATCH (a:N {id: 2}), (b:N {id: 3}) CREATE (a)-[:E {w: 1.0}]->(b)",
    };
    Database then(":memory:", e2eConfig());
    Connection reference(&then);
    for (Connection* c : {conn.get(), &reference}) {
        for (const auto& q : before) {
            ASSERT_TRUE(c->query(q)->isSuccess()) << q;
        }
        for (const auto& q : past) {
            ASSERT_TRUE(c->query(q)->isSuccess()) << q;
        }
        ASSERT_TRUE(c->query("CALL PROJECT_GRAPH('G', ['N'], ['E'])")->isSuccess());
    }
    const int64_t t = now();
    rows("CREATE (:N {id: 10}), (:N {id: 11}), (:N {id: 12})");
    rows("MATCH (a:N {id: 10}), (b:N {id: 1}) CREATE (a)-[:E {w: 1.0}]->(b)");
    rows("MATCH (a:N {id: 11}), (b:N {id: 12}) CREATE (a)-[:E {w: 1.0}]->(b)");
    rows("MATCH (a:N {id: 3}), (b:N {id: 4}) CREATE (a)-[:E {w: 1.0}]->(b)");
    const std::string asOf = "AS OF SYSTEM TIME " + std::to_string(t) + " ";
    const auto sameAs = [&](const std::string& q) {
        auto expected = reference.query(q);
        ASSERT_TRUE(expected->isSuccess()) << q << "\n" << expected->getErrorMessage();
        std::vector<std::string> want;
        for (uint64_t i = 0; i < expected->getNumRows(); i++) {
            std::string s;
            for (uint64_t c = 0; c < expected->getNumColumns(); c++) {
                s += (c ? "|" : "") + expected->getValue(i, c).toString();
            }
            want.push_back(s);
        }
        EXPECT_EQ(rows(asOf + q), want) << q;
    };
    sameAs("MATCH (n:N) RETURN count(*)");
    sameAs("CALL WCC('G') RETURN node.id, group_id ORDER BY node.id");
    sameAs("CALL WCC('G') RETURN count(DISTINCT group_id)");
    sameAs("CALL SCC('G') RETURN count(DISTINCT group_id), count(*)");
    sameAs("CALL PAGE_RANK('G') RETURN node.id, round(rank, 6) ORDER BY node.id");
    sameAs("CALL K_CORE_DECOMPOSITION('G') RETURN node.id, k_degree ORDER BY node.id");
    sameAs("CALL LOUVAIN('G') RETURN count(*)");
    sameAs("MATCH (a:N {id: 1})-[e:E*1..5]->(b:N) RETURN b.id ORDER BY b.id");
    sameAs("MATCH (a:N {id: 1})-[e:E* SHORTEST 1..5]->(b:N) RETURN b.id ORDER BY b.id");
}

// K-10: as above, with rows deleted before and after the time read. Rows deleted after it are dead in the
// current offsets but live in the rebuilt state; rows deleted before it stay dead; rows added after it are
// dead offsets past the old end. Graph functions and counts must match a database that only saw what
// happened up to that time.
TEST_F(TemporalE2ESystemTimeTest, GraphFunctionsOfAPastStateWithDeletes) {
    const std::vector<std::string> past = {
        "CREATE NODE TABLE N(id INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING",
        "CREATE REL TABLE E(FROM N TO N, w DOUBLE) WITH SYSTEM VERSIONING",
        "UNWIND range(1, 8) AS i CREATE (:N {id: i})",
        "MATCH (a:N), (b:N) WHERE b.id = a.id + 1 AND a.id < 8 AND a.id <> 4 CREATE (a)-[:E {w: 1.0}]->(b)",
        "MATCH (a:N {id: 8}), (b:N {id: 1}) CREATE (a)-[:E {w: 1.0}]->(b)",
        "MATCH (n:N {id: 2}) DETACH DELETE n", // dead before the time read
        "CREATE (:N {id: 9})",
        "MATCH (a:N {id: 9}), (b:N {id: 5}) CREATE (a)-[:E {w: 1.0}]->(b)",
    };
    Database then(":memory:", e2eConfig());
    Connection reference(&then);
    for (Connection* c : {conn.get(), &reference}) {
        for (const auto& q : past) {
            ASSERT_TRUE(c->query(q)->isSuccess()) << q;
        }
        ASSERT_TRUE(c->query("CALL PROJECT_GRAPH('G', ['N'], ['E'])")->isSuccess());
    }
    const int64_t t = now();
    rows("MATCH (n:N) WHERE n.id IN [5, 7] DETACH DELETE n"); // live at t, dead now
    rows("UNWIND range(20, 25) AS i CREATE (:N {id: i})");
    rows("MATCH (a:N), (b:N) WHERE a.id >= 20 AND b.id = a.id + 1 CREATE (a)-[:E {w: 1.0}]->(b)");
    rows("MATCH (a:N {id: 20}), (b:N {id: 3}) CREATE (a)-[:E {w: 1.0}]->(b)");
    rows("MATCH (n:N {id: 22}) DETACH DELETE n");
    rows("MATCH (a:N {id: 1}), (b:N {id: 6}) CREATE (a)-[:E {w: 1.0}]->(b)");
    ASSERT_EQ(rows("MATCH (n:N) RETURN count(*)"), Rows{"11"}); // the current state differs from t's
    const std::string asOf = "AS OF SYSTEM TIME " + std::to_string(t) + " ";
    const auto sameAs = [&](const std::string& q) {
        auto expected = reference.query(q);
        ASSERT_TRUE(expected->isSuccess()) << q << "\n" << expected->getErrorMessage();
        std::vector<std::string> want;
        for (uint64_t i = 0; i < expected->getNumRows(); i++) {
            std::string s;
            for (uint64_t c = 0; c < expected->getNumColumns(); c++) {
                s += (c ? "|" : "") + expected->getValue(i, c).toString();
            }
            want.push_back(s);
        }
        EXPECT_EQ(rows(asOf + q), want) << q;
    };
    for (int pass = 0; pass < 2; pass++) { // the second time after a checkpoint
        sameAs("MATCH (n:N) RETURN count(*), min(n.id), max(n.id)");
        sameAs("MATCH (n:N) OPTIONAL MATCH (n)-[e:E]-() RETURN n.id, count(e) ORDER BY n.id"); // degree
        sameAs("CALL WCC('G') RETURN node.id, group_id ORDER BY node.id");
        sameAs("CALL WCC('G') RETURN count(DISTINCT group_id), count(*)");
        sameAs("CALL SCC('G') RETURN count(DISTINCT group_id), count(*)");
        sameAs("CALL PAGE_RANK('G') RETURN node.id, round(rank, 6) ORDER BY node.id");
        sameAs("CALL K_CORE_DECOMPOSITION('G') RETURN node.id, k_degree ORDER BY node.id");
        sameAs("CALL LOUVAIN('G') RETURN count(*)");
        ASSERT_TRUE(conn->query("CHECKPOINT")->isSuccess());
    }
}

// Time clauses that must be constant take parameters in a prepared statement: it is bound again at
// each execution, with the values. A batch has no single value, so it must fail, not read now.
TEST_F(TemporalE2ESystemTimeTest, PreparedTimeParameters) {
    auto prepared = [&](const std::string& q, const Parameters& parameters) {
        auto statement = conn->prepare(q);
        EXPECT_TRUE(statement->isSuccess()) << q << "\n" << statement->getErrorMessage();
        auto r = conn->execute(statement.get(), parameters);
        EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
        Rows out;
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); i++) {
            std::string row;
            for (uint64_t c = 0; c < r->getNumColumns(); c++) {
                row += (c ? "|" : "") + r->getValue(i, c).toString();
            }
            out.push_back(row);
        }
        return out;
    };
    rows("CREATE NODE TABLE N(id INT64, x INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    rows("CREATE (:N {id: 1, x: 10})");
    const int64_t t1 = now();
    rows("MATCH (n:N {id: 1}) SET n.x = 11");
    const int64_t t2 = now();
    const std::string asOf = "MATCH (n:N) AS OF SYSTEM TIME $t RETURN n.x";
    EXPECT_EQ(prepared(asOf, {{"t", Value(t1)}}), Rows{"10"});
    EXPECT_EQ(prepared(asOf, {{"t", Value(t2)}}), Rows{"11"});
    EXPECT_EQ(prepared("MATCH (n:N) FOR SYSTEM TIME FROM $a TO $b RETURN n.x", {{"a", Value(t1)}, {"b", Value(t2)}}),
        Rows{"10"});
    EXPECT_EQ(prepared("MATCH (n:N) FOR SYSTEM TIME BETWEEN $a AND $b RETURN n.x ORDER BY n.x",
                  {{"a", Value(t1)}, {"b", Value(t2)}}),
        (Rows{"10", "11"}));
    auto statement = conn->prepare(asOf);
    ASSERT_TRUE(statement->isSuccess()) << statement->getErrorMessage();
    EXPECT_FALSE(conn->executeBatch(statement.get(), {{{"t", Value(t1)}}, {{"t", Value(t2)}}})->isSuccess());

    rows("CREATE NODE TABLE V(id INT64, x INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    rows("CREATE (:V {id: 1, x: 1, vf: 0, vt: NULL})");
    prepared("MATCH (v:V {id: 1}) SET v.x = 2 FOR PORTION OF VALID TIME FROM $a TO $b",
        {{"a", Value(int64_t{10})}, {"b", Value(int64_t{20})}});
    EXPECT_EQ(rows("MATCH (v:V) FOR ALL VERSIONS RETURN v.vf, v.x ORDER BY v.vf"), (Rows{"0|1", "10|2", "20|1"}));
    EXPECT_EQ(prepared("SEQUENCED DURING PERIOD($a, $b) MATCH (v:V) RETURN v.x",
                  {{"a", Value(int64_t{5})}, {"b", Value(int64_t{15})}}),
        (Rows{"[5, 10)|1", "[10, 15)|2"}));
}

// TO-02: the comparison is per table and per entity: a table whose last change is not after t is the
// current store itself; in another one only the rows of entities changed since come from history, and
// segments without such a row stay shared. Same rows as the state recorded at t.
TEST_F(TemporalE2ESystemTimeTest, AsOfComparesEachEntity) {
    conn.reset();
    db.reset();
    std::filesystem::remove_all(dir);
    SystemConfig config = e2eConfig();
    config.segmentSizeLog2 = 14;
    db = std::make_unique<Database>(dir.string(), config);
    conn = std::make_unique<Connection>(db.get());
    auto& storage = db->impl().storage();
    rows("CREATE NODE TABLE Early(id INT64, x INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    rows("CREATE NODE TABLE Late(id INT64, x INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    rows("UNWIND range(1, 40000) AS i CREATE (:Late {id: i, x: i})"); // three segments
    rows("UNWIND range(1, 100) AS i CREATE (:Early {id: i, x: i})");
    rows("MATCH (n:Early {id: 7}) SET n.x = 70");
    const int64_t t = now();
    const auto earlyAtT = rows("MATCH (n:Early) RETURN sum(n.x), count(*)");
    const auto lateAtT = rows("MATCH (n:Late) RETURN sum(n.x), count(*)");
    const auto point = rows("MATCH (n:Late {id: 5}) RETURN n.x");
    rows("MATCH (n:Late {id: 5}) SET n.x = 500"); // first segment: the entity's last change is after t
    rows("MATCH (n:Late {id: 6}) DELETE n");
    const std::string at = " AS OF SYSTEM TIME " + std::to_string(t) + " ";
    const auto before = storage.asOfStats();
    EXPECT_EQ(rows("MATCH (n:Early)" + at + "RETURN sum(n.x), count(*)"), earlyAtT);
    const auto after = storage.asOfStats();
    EXPECT_EQ(after.tablesCurrent - before.tablesCurrent, 1u);    // Early, unchanged since
    EXPECT_EQ(after.tablesRebuilt - before.tablesRebuilt, 1u);    // Late
    EXPECT_EQ(after.entitiesFromHistory - before.entitiesFromHistory, 2u);
    EXPECT_EQ(after.segmentsRebuilt - before.segmentsRebuilt, 1u); // of Late's three
    EXPECT_EQ(after.segmentsShared - before.segmentsShared, 3u);   // Late's other two, Early's one
    EXPECT_EQ(rows("MATCH (n:Late)" + at + "RETURN sum(n.x), count(*)"), lateAtT);
    EXPECT_EQ(rows("MATCH (n:Late {id: 5})" + at + "RETURN n.x"), point);
    EXPECT_EQ(rows("MATCH (n:Late {id: 6})" + at + "RETURN n.x"), Rows{"6"});
    // The plan says which table runs a time test: the other one is the current store as it is.
    auto plan = [&](const std::string& q) {
        auto r = conn->query("EXPLAIN " + q);
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : std::string();
    };
    EXPECT_EQ(plan("MATCH (n:Early)" + at + "RETURN n.x").find("#tx_from"), std::string::npos);
    EXPECT_NE(plan("MATCH (n:Late)" + at + "RETURN n.x").find("#tx_from"), std::string::npos);
    // Later than the last change of Late too: back to the current store for both paths.
    const int64_t end = now();
    EXPECT_EQ(rows("MATCH (n:Late) AS OF SYSTEM TIME " + std::to_string(end) + " RETURN count(*)"), Rows{"39999"});
}

// TE-01: AT, DURING, THROUGHOUT, AS OF and MVCC visibility are one expression over every offset of the
// segment: one kernel under EE-12. No filter above the scan; deleted rows, later versions and versions
// that ended before the time are all left out by that kernel.
TEST_F(TemporalE2ESystemTimeTest, TimeAndVisibilityInOneScanKernel) {
    rows("CREATE NODE TABLE V(id INT64, vf INT64, vt INT64, x INT64, PRIMARY KEY(id), VALID TIME (vf, vt)) WITH SYSTEM VERSIONING");
    rows("UNWIND range(1, 1000) AS i CREATE (:V {id: i, vf: i % 100, vt: i % 100 + 20, x: i})");
    const std::string conds[] = {"AT VALID TIME 50", "DURING VALID TIME PERIOD(40, 45)", "THROUGHOUT VALID TIME PERIOD(40, 45)"};
    const std::string tail = " RETURN count(*), sum(n.x)";
    std::vector<Rows> atT;
    for (const auto& c : conds) {
        atT.push_back(rows("MATCH (n:V) " + c + tail));
    }
    const int64_t t = now();
    rows("MATCH (n:V) WHERE n.id % 7 = 0 SET n.x = n.x + 1000");
    rows("MATCH (n:V) WHERE n.id % 11 = 0 DELETE n");
    rows("UNWIND range(2001, 2100) AS i CREATE (:V {id: i, vf: 45, vt: 60, x: i})");
    // The current state: the kernel leaves deleted rows out too.
    EXPECT_EQ(rows("MATCH (n:V) AT VALID TIME 50 RETURN count(*)"),
        rows("MATCH (n:V) WHERE n.vf + 0 <= 50 AND (n.vt IS NULL OR 50 < n.vt + 0) RETURN count(*)"));
    const std::string asOf = " AS OF SYSTEM TIME " + std::to_string(t);
    int i = 0;
    for (const auto& c : conds) {
        EXPECT_EQ(rows("MATCH (n:V) " + c + asOf + tail), atT[i++]) << c;
    }
    auto explain = conn->query("EXPLAIN MATCH (n:V) AT VALID TIME 50" + asOf + " RETURN n.x");
    ASSERT_TRUE(explain->isSuccess()) << explain->getErrorMessage();
    const auto text = explain->toString();
    EXPECT_NE(text.find("#live"), std::string::npos) << text;
    EXPECT_NE(text.find("#tx_from"), std::string::npos) << text;
    EXPECT_EQ(text.find("Filter"), std::string::npos) << text;
    // Under EE-12: one launch for the segment, every operator of the conjunction in it.
    rows("CALL gpu_jit_threshold=0");
    fusion::resetStats();
    EXPECT_EQ(rows("MATCH (n:V) AT VALID TIME 50" + asOf + tail), atT[0]);
    const auto fused = fusion::stats();
    EXPECT_EQ(fused.compileFailures, 0u) << fused.lastError;
    EXPECT_EQ(fused.launches, 1u);
    // live AND from <= t AND (to IS NULL OR t < to) AND vf <= t AND (vt IS NULL OR t < vt)
    EXPECT_GE(fused.operators, 8u);
}

// TE-01: the scan of a rel table tests the rel's own time columns in its kernel as well.
TEST_F(TemporalE2ESystemTimeTest, RelScanTestsTimeInKernel) {
    conn.reset();
    db.reset();
    std::filesystem::remove_all(dir);
    SystemConfig config = e2eConfig();
    config.segmentSizeLog2 = 14;
    db = std::make_unique<Database>(dir.string(), config);
    conn = std::make_unique<Connection>(db.get());
    rows("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    rows("UNWIND range(0, 99) AS i CREATE (:P {id: i})");
    rows("CREATE REL TABLE K(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    rows("UNWIND range(0, 39999) AS i MATCH (a:P {id: i % 100}), (b:P {id: (i + 1) % 100}) "
         "CREATE (a)-[:K {w: i, vf: i, vt: i + 3}]->(b)");
    rows("MATCH ()-[k:K]->() WHERE k.w = 101 DELETE k");
    const std::string q = "MATCH (a:P)-[k:K]->(b:P) AT VALID TIME 100 RETURN k.w, a.id, b.id ORDER BY k.w";
    auto explain = conn->query("EXPLAIN " + q);
    ASSERT_TRUE(explain->isSuccess()) << explain->getErrorMessage();
    const auto text = explain->toString();
    EXPECT_NE(text.find(":rels"), std::string::npos) << text;
    EXPECT_NE(text.find("#live"), std::string::npos) << text;
    EXPECT_EQ(text.find("Filter"), std::string::npos) << text;
    EXPECT_EQ(rows(q), (Rows{"98|98|99", "99|99|0", "100|0|1"}));
}

// TE-01: a rel reached through an adjacency list is judged in the expand kernel: no rel row is gathered
// for it and no filter runs above. AT with a constant: the snapshot CSR; DURING, THROUGHOUT and a
// parameter: ValidTimeExtend. Same rows as the same condition written as a filter on the columns.
TEST_F(TemporalE2ESystemTimeTest, RelTimeTestedInExpandKernel) {
    rows("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    rows("UNWIND range(0, 19) AS i CREATE (:P {id: i})");
    rows("CREATE REL TABLE K(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    rows("UNWIND range(0, 599) AS i MATCH (a:P {id: i % 20}), (b:P {id: (i * 7 + 3) % 20}) "
         "CREATE (a)-[:K {w: i, vf: i % 50, vt: CASE WHEN i % 9 = 0 THEN NULL ELSE i % 50 + i % 11 + 1 END}]->(b)");
    rows("MATCH ()-[k:K]->() WHERE k.w % 13 = 0 DELETE k");
    const std::string tail = " RETURN a.id, b.id, k.w ORDER BY k.w";
    auto check = [&](const std::string& qualifier, const std::string& asFilter, const std::string& op, const Parameters& params = {}) {
        const std::string q = "MATCH (a:P {id: 4})-[k:K]->(b:P) " + qualifier + tail;
        auto prepared = conn->prepare("EXPLAIN " + q);
        std::string text;
        if (params.empty()) {
            auto r = conn->query("EXPLAIN " + q);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
            text = r->toString();
        } else {
            auto r = conn->execute(prepared.get(), params);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
            text = r->toString();
        }
        EXPECT_NE(text.find(op), std::string::npos) << text;
        EXPECT_EQ(text.find("Filter"), std::string::npos) << text;
        Rows got;
        if (params.empty()) {
            got = rows(q);
        } else {
            auto stmt = conn->prepare(q);
            auto r = conn->execute(stmt.get(), params);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
            for (uint64_t i = 0; i < r->getNumRows(); i++) {
                got.push_back(r->getValue(i, 0).toString() + "|" + r->getValue(i, 1).toString() + "|" + r->getValue(i, 2).toString());
            }
        }
        EXPECT_FALSE(got.empty());
        EXPECT_EQ(got, rows("MATCH (a:P {id: 4})-[k:K]->(b:P) WHERE " + asFilter + tail)) << qualifier;
    };
    const std::string atFilter = "k.vf + 0 <= 12 AND (k.vt IS NULL OR 12 < k.vt + 0)";
    check("AT VALID TIME 12", atFilter, "Extend");
    check("AT VALID TIME $t", atFilter, "ValidTimeExtend", {{"t", Value(int64_t{12})}});
    check("DURING VALID TIME PERIOD(10, 14)", "k.vf + 0 < 14 AND (k.vt IS NULL OR 10 < k.vt + 0)", "ValidTimeExtend");
    check("THROUGHOUT VALID TIME PERIOD(10, 14)", "k.vf + 0 <= 10 AND (k.vt IS NULL OR 14 <= k.vt + 0)", "ValidTimeExtend");
    // Against the arrow: the CSC, and an undirected rel: both.
    EXPECT_EQ(rows("MATCH (b:P {id: 4})<-[k:K]-(a:P) DURING VALID TIME PERIOD(10, 14) RETURN a.id, k.w ORDER BY k.w"),
        rows("MATCH (a:P)-[k:K]->(b:P {id: 4}) WHERE k.vf + 0 < 14 AND (k.vt IS NULL OR 10 < k.vt + 0) RETURN a.id, k.w ORDER BY k.w"));
    EXPECT_EQ(rows("MATCH (b:P {id: 4})-[k:K]-(a:P) THROUGHOUT VALID TIME PERIOD(10, 14) RETURN count(*)"),
        rows("MATCH (b:P {id: 4})-[k:K]-(a:P) WHERE k.vf + 0 <= 10 AND (k.vt IS NULL OR 14 <= k.vt + 0) RETURN count(*)"));
    // OPTIONAL MATCH keeps its left side when the kernel lets no rel through.
    EXPECT_EQ(rows("MATCH (a:P {id: 4}) OPTIONAL MATCH (a)-[k:K]->(b:P) DURING VALID TIME PERIOD(-5, -4) RETURN a.id, k.w"), Rows{"4|"});
    EXPECT_EQ(rows("MATCH (a:P {id: 4}) OPTIONAL MATCH (a)-[k:K]->(b:P) AT VALID TIME 12 WHERE k.w < 0 RETURN a.id, k.w"), Rows{"4|"});
    // Other conjuncts on the rel stay where they were.
    EXPECT_EQ(rows("MATCH (a:P {id: 4})-[k:K]->(b:P) DURING VALID TIME PERIOD(10, 14) WHERE k.w % 2 = 0 RETURN count(*)"),
        rows("MATCH (a:P {id: 4})-[k:K]->(b:P) WHERE k.w % 2 = 0 AND k.vf + 0 < 14 AND (k.vt IS NULL OR 10 < k.vt + 0) RETURN count(*)"));
    // A write changes the table's version: the times in CSR order follow.
    rows("MATCH ()-[k:K]->() WHERE k.w = 1 SET k.vt = 2");
    EXPECT_EQ(rows("MATCH (a:P {id: 1})-[k:K]->(b:P) DURING VALID TIME PERIOD(0, 1000) WHERE k.w = 1 RETURN k.vt"), Rows{"2"});
    EXPECT_EQ(rows("MATCH (a:P {id: 1})-[k:K]->(b:P) DURING VALID TIME PERIOD(5, 1000) WHERE k.w = 1 RETURN k.vt"), Rows{});
}

// CY-T4: the temporal clauses of CREATE TABLE, seen in the catalog.
TEST_F(TemporalE2ESystemTimeTest, TemporalDdl) {
    rows("CREATE NODE TABLE Ev(id INT64, ts TIMESTAMP, PRIMARY KEY(id), EVENT TIME (ts))");
    rows("CREATE NODE TABLE Pe(id INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    rows("CREATE NODE TABLE Sv(id INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING HISTORY RETENTION INTERVAL('90 days')");
    rows("CREATE REL TABLE Tr(FROM Ev TO Ev, ts INT64, EVENT TIME (ts))");
    EXPECT_EQ(rows("CALL SHOW_TEMPORAL_TABLES() RETURN name, type, `event time`, `valid from`, `valid to`, `without overlaps`, `system versioning` ORDER BY name"),
        (Rows{"Ev|NODE|ts|||false|false", "Pe|NODE||vf|vt|true|false", "Sv|NODE||||false|true", "Tr|REL|ts|||false|false"}));
    EXPECT_NE(rows("CALL SHOW_TEMPORAL_TABLES() WHERE name = 'Sv' RETURN `history retention`")[0], "");
}

// CY-T6: VALID FROM .. [TO ..] on CREATE and FOR PORTION OF on SET / DELETE (the portion semantics
// themselves: TemporalE2EPortionTest).
TEST_F(TemporalE2ESystemTimeTest, TemporalUpdates) {
    rows("CREATE NODE TABLE A(id INT64, bal INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    rows("CREATE (:A {id: 1, bal: 100}) VALID FROM 0");
    rows("CREATE (:A {id: 2, bal: 7}) VALID FROM 3 TO 9");
    EXPECT_EQ(rows("MATCH (a:A) RETURN a.id, a.vf, a.vt ORDER BY a.id"), (Rows{"1|0|", "2|3|9"}));
    rows("MATCH (a:A {id: 1}) SET a.bal = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    EXPECT_EQ(rows("MATCH (a:A {id: 1}) RETURN a.vf, a.vt, a.bal ORDER BY a.vf"), (Rows{"0|10|100", "10|20|50", "20||100"}));
    rows("MATCH (a:A {id: 1}) DELETE a FOR PORTION OF VALID TIME FROM 5 TO 12");
    EXPECT_EQ(rows("MATCH (a:A {id: 1}) RETURN a.vf, a.vt, a.bal ORDER BY a.vf"), (Rows{"0|5|100", "12|20|50", "20||100"}));
}

} // namespace

TEST_F(TemporalE2ESystemTimeTest, AsOfPastCommits) {
    rows("CREATE NODE TABLE Account(id INT64, balance INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    rows("CREATE REL TABLE Transfer(FROM Account TO Account, ts INT64)");
    const LogicalType i(TypeID::INT64);
    loadRows(*db, "Account", {i, i}, {{Value(int64_t{1}), Value(int64_t{100})}, {Value(int64_t{2}), Value(int64_t{200})}});
    loadRows(*db, "Transfer", {i, i, i}, {{Value(int64_t{1}), Value(int64_t{2}), Value(int64_t{5})}});
    const int64_t t1 = now();
    loadRows(*db, "Account", {i, i}, {{Value(int64_t{3}), Value(int64_t{300})}});
    loadRows(*db, "Transfer", {i, i, i}, {{Value(int64_t{2}), Value(int64_t{3}), Value(int64_t{7})}});
    const int64_t t2 = now();
    rows("MATCH (a:Account {id: 1}) SET a.balance = 50");
    const int64_t t3 = now();
    EXPECT_EQ(rows("MATCH (a:Account) RETURN count(*)"), Rows{"3"});
    EXPECT_EQ(rows("MATCH (a:Account) AS OF SYSTEM TIME " + std::to_string(t1) + " RETURN count(*)"), Rows{"2"});
    EXPECT_EQ(rows("MATCH (a:Account) FOR TT AS OF " + std::to_string(t2) + " RETURN count(*)"), Rows{"3"});
    EXPECT_EQ(rows("AS OF SYSTEM TIME " + std::to_string(t2) + " MATCH (a:Account {id: 1}) RETURN a.balance"),
        Rows{"100"});
    EXPECT_EQ(rows("MATCH (a:Account {id: 1}) AS OF SYSTEM TIME " + std::to_string(t3) + " RETURN a.balance"),
        Rows{"50"});
    // A temporal graph as it was: before the second transfer, 1 reaches only 2.
    rows("CALL PROJECT_TEMPORAL_GRAPH('TG', ['Account'], ['Transfer'], 'ts')");
    EXPECT_EQ(rows("AS OF SYSTEM TIME " + std::to_string(t1) +
                   " CALL T_REACH('TG', seeds := [{v: 1, t0: 0}]) RETURN node.id AS v ORDER BY v"),
        (Rows{"1", "2"}));
    EXPECT_EQ(rows("CALL T_REACH('TG', seeds := [{v: 1, t0: 0}]) RETURN node.id AS v ORDER BY v"),
        (Rows{"1", "2", "3"}));
    auto r = conn->query("MATCH (a:Account) AS OF SYSTEM TIME 1 AS OF SYSTEM TIME 2 RETURN count(*)");
    EXPECT_FALSE(r->isSuccess());
}
