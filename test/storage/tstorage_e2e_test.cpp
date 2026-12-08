// Temporal storage rows end to end through creekdb::Connection (guide/10 TD, TK, TU, TV).
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <numeric>
#include <fstream>
#include <map>
#include <random>
#include <thread>
#include <tuple>

#include <gtest/gtest.h>
#include <rmm/device_uvector.hpp>

#include "common/gpu.h"
#include "creekdb/creekdb.h"
#include "creekdb_session.h"
#include "kuzu_shell.h"
#include "ref_corpus.h"
#include "creekdb/temporal_stream.h"
#include "main/database_impl.h"
#include "storage/buffer_manager.h"
#include "storage/storage_manager.h"
#include "storage/value_column.h"
#include "storage/compression.h"
#include "storage/temporal_codec.h"
#include "temporal/shortcuts.h"
#include "temporal/tcsr.h"

using namespace creekdb;

namespace {

using Rows = std::vector<std::string>;

SystemConfig config() {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    return c;
}

class TStorageE2E : public ::testing::Test {
protected:
    void open(const std::string& path = ":memory:") {
        conn.reset();
        db.reset();
        db = std::make_unique<Database>(path, config());
        conn = std::make_unique<Connection>(db.get());
    }
    void SetUp() override { open(); }
    Rows rows(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        Rows out;
        if (!r->isSuccess()) {
            return out;
        }
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            std::string s;
            for (uint64_t c = 0; c < r->getNumColumns(); c++) {
                s += (c ? "|" : "") + r->getValue(i, c).toString();
            }
            out.push_back(s);
        }
        return out;
    }
    void run(const std::string& text) { rows(text); }
    std::string error(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_FALSE(r->isSuccess()) << text;
        return r->getErrorMessage();
    }
    int64_t now() { return db->impl().storage().lastCommitTs(); }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

Value I(int64_t v) {
    return Value(v);
}

class TStorageDiskE2E : public TStorageE2E {
protected:
    void SetUp() override {
        dir = std::filesystem::path(::testing::TempDir()) /
              ("creekdb_tstorage_" + std::to_string(::getpid()) + "_" +
                  ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::remove_all(dir);
        open(dir.string());
    }
    void TearDown() override {
        conn.reset();
        db.reset();
        std::filesystem::remove_all(dir);
    }
    std::filesystem::path dir;
};

} // namespace

// ---- TD: DDL

TEST_F(TStorageE2E, TD02NodeEventTime) {
    run("CREATE NODE TABLE Login(id INT64, at TIMESTAMP, PRIMARY KEY(id), EVENT TIME (at))");
    run("CREATE (:Login {id: 1, at: timestamp('2024-01-01 00:00:00')})");
    run("CREATE (:Login {id: 2, at: timestamp('2024-06-01 00:00:00')})");
    EXPECT_EQ(rows("MATCH (l:Login) RETURN l.id, EVENT_TIME(l) ORDER BY EVENT_TIME(l)"),
        (Rows{"1|2024-01-01 00:00:00", "2|2024-06-01 00:00:00"}));
    EXPECT_EQ(rows("MATCH (l:Login) WHERE EVENT_TIME(l) >= timestamp('2024-03-01 00:00:00') RETURN l.id"), Rows{"2"});
    EXPECT_NE(error("CREATE NODE TABLE Bad(id INT64, at STRING, PRIMARY KEY(id), EVENT TIME (at))").find("must be"),
        std::string::npos);
    // Integer and DATE event times.
    run("CREATE NODE TABLE D(id INT64, at DATE, PRIMARY KEY(id), EVENT TIME (at))");
    run("CREATE NODE TABLE I(id INT64, at INT32, PRIMARY KEY(id), EVENT TIME (at))");
    run("CREATE (:D {id: 1, at: date('2024-01-02')})");
    run("CREATE (:I {id: 1, at: 7})");
    EXPECT_EQ(rows("MATCH (x:D) RETURN EVENT_TIME(x)"), Rows{"2024-01-02"});
    EXPECT_EQ(rows("MATCH (x:I) RETURN EVENT_TIME(x)"), Rows{"7"});
}

TEST_F(TStorageE2E, TU01ValidFrom) {
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
        "VALID TIME (vf, vt))");
    run("CREATE (:Account {id: 1, balance: 100}) VALID FROM 0");
    run("CREATE (:Account {id: 2, balance: 200}) VALID FROM 5 TO 9");
    EXPECT_EQ(rows("MATCH (a:Account) RETURN a.id, a.vf, a.vt ORDER BY a.id"), (Rows{"1|0|", "2|5|9"}));
    EXPECT_EQ(rows("MATCH (a:Account) AT VALID TIME 3 RETURN a.id"), Rows{"1"});
    EXPECT_EQ(rows("MATCH (a:Account) AT VALID TIME 6 RETURN a.id ORDER BY a.id"), (Rows{"1", "2"}));
    EXPECT_EQ(rows("MATCH (a:Account) AT VALID TIME 9 RETURN a.id"), Rows{"1"});
    run("CREATE NODE TABLE Plain(id INT64, PRIMARY KEY(id))");
    EXPECT_NE(error("CREATE (:Plain {id: 1}) VALID FROM 0").find("VALID TIME"), std::string::npos);
    EXPECT_NE(error("CREATE (:Account {id: 3, vf: 1}) VALID FROM 0").find("vf"), std::string::npos);
}

TEST_F(TStorageE2E, TD04TU04WithoutOverlaps) {
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
        "VALID TIME (vf, vt))");
    run("CREATE (:Account {id: 1, balance: 100}) VALID FROM 0 TO 10");
    run("CREATE (:Account {id: 1, balance: 200}) VALID FROM 10 TO 20"); // meets: fine
    run("CREATE (:Account {id: 2, balance: 300}) VALID FROM 5 TO 15");  // other key: fine
    EXPECT_NE(error("CREATE (:Account {id: 1, balance: 300}) VALID FROM 15 TO 30").find("WITHOUT OVERLAPS"),
        std::string::npos);
    EXPECT_NE(error("CREATE (:Account {id: 1, balance: 300}) VALID FROM 0").find("WITHOUT OVERLAPS"),
        std::string::npos);
    EXPECT_EQ(rows("MATCH (a:Account) WHERE a.id = 1 RETURN a.vf ORDER BY a.vf"), (Rows{"0", "10"}));
    // A plain update of the time columns is checked too (at commit, here the statement's).
    EXPECT_NE(error("MATCH (a:Account) WHERE a.id = 1 AND a.vf = 0 SET a.vt = 12").find("WITHOUT OVERLAPS"),
        std::string::npos);
    EXPECT_EQ(rows("MATCH (a:Account) WHERE a.id = 1 RETURN a.vt ORDER BY a.vf"), (Rows{"10", "20"}));
}

TEST_F(TStorageE2E, TD05RelsFollowNodeVersions) {
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
        "VALID TIME (vf, vt))");
    run("CREATE REL TABLE Owes(FROM Account TO Account, amount INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    run("CREATE (:Account {id: 1, balance: 100}) VALID FROM 0");
    run("CREATE (:Account {id: 2, balance: 200}) VALID FROM 0 TO 30");
    run("MATCH (a:Account {id: 1}), (b:Account {id: 2}) CREATE (a)-[:Owes {amount: 5}]->(b) VALID FROM 2 TO 25");
    auto owes = [&](int t) {
        return rows("MATCH (a:Account)-[o:Owes]->(b:Account) AT VALID TIME " + std::to_string(t) +
                    " RETURN a.balance, b.balance, o.amount, o.vf, o.vt");
    };
    EXPECT_EQ(owes(1), Rows{});
    EXPECT_EQ(owes(2), Rows{"100|200|5|2|25"});
    // Split the FROM node: the rel is seen with whichever version holds at each time.
    run("MATCH (a:Account {id: 1}) SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    EXPECT_EQ(owes(9), Rows{"100|200|5|2|10"});
    EXPECT_EQ(owes(10), Rows{"50|200|5|10|20"});
    EXPECT_EQ(owes(19), Rows{"50|200|5|10|20"});
    EXPECT_EQ(owes(20), Rows{"100|200|5|20|25"});
    EXPECT_EQ(owes(25), Rows{});
    // Deleting a portion of a node drops the rel for that time only; DELETE does not need DETACH.
    run("MATCH (a:Account {id: 1}) DELETE a FOR PORTION OF VALID TIME FROM 5 TO 12");
    EXPECT_EQ(owes(4), Rows{"100|200|5|2|5"});
    EXPECT_EQ(owes(7), Rows{});
    EXPECT_EQ(owes(11), Rows{});
    EXPECT_EQ(owes(12), Rows{"50|200|5|12|20"});
    // Inserting a rel at a key with several versions attaches it to those it overlaps.
    run("CREATE (:Account {id: 3, balance: 1}) VALID FROM 0 TO 10");
    run("CREATE (:Account {id: 3, balance: 2}) VALID FROM 10");
    run("MATCH (a:Account {id: 3}) WHERE a.vf = 0 MATCH (b:Account {id: 2}) CREATE (a)-[:Owes {amount: 9}]->(b) VALID FROM 8 TO 12");
    EXPECT_EQ(rows("MATCH (a:Account {id: 3})-[o:Owes]->(b) AT VALID TIME 9 RETURN a.balance, o.amount"), Rows{"1|9"});
    EXPECT_EQ(rows("MATCH (a:Account {id: 3})-[o:Owes]->(b) AT VALID TIME 11 RETURN a.balance, o.amount"), Rows{"2|9"});
    EXPECT_EQ(rows("MATCH (a:Account {id: 3})-[o:Owes]->(b) AT VALID TIME 12 RETURN a.balance, o.amount"), Rows{});
}

TEST_F(TStorageE2E, TD05TU05TemporalIntegrity) {
    run("CREATE NODE TABLE P(id INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("CREATE REL TABLE K(FROM P TO P, vf INT64, vt INT64, VALID TIME (vf, vt)) WITH (temporal_integrity = true)");
    run("CREATE (:P {id: 1}) VALID FROM 0 TO 10");
    run("CREATE (:P {id: 2}) VALID FROM 5");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:K]->(b) VALID FROM 5 TO 10");
    EXPECT_EQ(rows("MATCH (:P)-[k:K]->(:P) RETURN k.vf, k.vt"), Rows{"5|10"});
    // Before the TO node, after the FROM node, and open-ended.
    EXPECT_NE(error("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:K]->(b) VALID FROM 4 TO 8").find("temporal integrity"),
        std::string::npos);
    EXPECT_NE(error("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:K]->(b) VALID FROM 6 TO 11").find("temporal integrity"),
        std::string::npos);
    EXPECT_NE(error("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:K]->(b) VALID FROM 6").find("temporal integrity"),
        std::string::npos);
    EXPECT_EQ(rows("MATCH (:P)-[k:K]->(:P) RETURN count(*)"), Rows{"1"});
    // Shrinking a node under its rel is caught too.
    EXPECT_NE(error("MATCH (a:P {id: 1}) SET a.vt = 8").find("temporal integrity"), std::string::npos);
    EXPECT_EQ(rows("MATCH (a:P {id: 1}) RETURN a.vt"), Rows{"10"});
    // In an explicit transaction the check waits for COMMIT (TV-06): a node extended later in the
    // same transaction makes the rel legal.
    run("BEGIN TRANSACTION");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:K]->(b) VALID FROM 6 TO 12");
    run("MATCH (a:P {id: 1}) SET a.vt = 12");
    run("COMMIT");
    EXPECT_EQ(rows("MATCH (:P)-[k:K]->(:P) RETURN count(*)"), Rows{"2"});
    run("BEGIN TRANSACTION");
    run("MATCH (a:P {id: 1}) SET a.vt = 7");
    EXPECT_NE(error("COMMIT").find("temporal integrity"), std::string::npos);
    EXPECT_EQ(rows("MATCH (a:P {id: 1}) RETURN a.vt"), Rows{"12"});
    // Keyed end nodes: the versions together must cover the rel.
    run("CREATE NODE TABLE V(id INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    run("CREATE REL TABLE L(FROM V TO V, vf INT64, vt INT64, VALID TIME (vf, vt)) WITH (temporal_integrity = true)");
    run("CREATE (:V {id: 1}) VALID FROM 0 TO 10");
    run("CREATE (:V {id: 1}) VALID FROM 10 TO 20");
    run("CREATE (:V {id: 1}) VALID FROM 25 TO 30");
    run("CREATE (:V {id: 2}) VALID FROM 0");
    run("MATCH (a:V {id: 1}), (b:V {id: 2}) WHERE a.vf = 0 CREATE (a)-[:L]->(b) VALID FROM 5 TO 15");
    EXPECT_EQ(rows("MATCH (:V)-[l:L]->(:V) RETURN l.vf, l.vt ORDER BY l.vf"), (Rows{"5|10", "10|15"}));
    EXPECT_NE(error("MATCH (a:V {id: 1}), (b:V {id: 2}) WHERE a.vf = 0 CREATE (a)-[:L]->(b) VALID FROM 15 TO 27").find("temporal integrity"),
        std::string::npos);
}

TEST_F(TStorageE2E, TD12Metadata) {
    run("CREATE NODE TABLE Plain(id INT64, PRIMARY KEY(id))");
    run("CREATE NODE TABLE Account(id INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt)) "
        "WITH SYSTEM VERSIONING HISTORY RETENTION INTERVAL('90 days')");
    run("CREATE REL TABLE Transfer(FROM Plain TO Plain, ts INT64, EVENT TIME (ts))");
    EXPECT_EQ(rows("CALL SHOW_TEMPORAL_TABLES() RETURN *"),
        (Rows{"Account|NODE||vf|vt|true|false|true|90 days", "Transfer|REL|ts|||false|false|false|"}));
    EXPECT_EQ(rows("CALL TABLE_INFO('Account') RETURN name, temporal"),
        (Rows{"id|", "vf|VALID FROM", "vt|VALID TO", "_tx_from|TX FROM", "_tx_to|TX TO"}));
    EXPECT_EQ(rows("CALL TABLE_INFO('Transfer') RETURN name, temporal"), Rows{"ts|EVENT TIME"});
    EXPECT_EQ(conn->query("CALL TABLE_INFO('Plain') RETURN *")->getNumColumns(), 5u); // as the reference
}

// ---- system versioning

TEST_F(TStorageE2E, TD06TU06TxColumnsInMemory) {
    run("CREATE NODE TABLE Account(id INT64, balance INT64, name STRING, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run("CREATE (:Account {id: 1, balance: 100, name: 'a'})");
    auto t1 = now();
    run("CREATE (:Account {id: 2, balance: 200, name: 'b'})");
    auto t2 = now();
    EXPECT_GT(t2, t1); // TV-01
    run("MATCH (a:Account {id: 1}) SET a.balance = 50");
    auto t3 = now();
    run("MATCH (a:Account {id: 2}) DELETE a");
    auto t4 = now();
    auto num = [](int64_t t) { return std::to_string(t); };
    // Hidden columns: new versions start at their commit, the current end is +infinity.
    auto rs = conn->query("MATCH (a:Account) RETURN a.id, TX_FROM(a), TX_TO(a), TX_PERIOD(a)");
    ASSERT_TRUE(rs->isSuccess()) << rs->getErrorMessage();
    ASSERT_EQ(rs->getNumRows(), 1u);
    EXPECT_EQ(rs->getValue(0, 1).get<int64_t>(), t3);
    EXPECT_TRUE(rs->getValue(0, 2).isNull());
    // AS OF: rebuilt from the history store, in memory too.
    EXPECT_EQ(rows("MATCH (a:Account) AS OF SYSTEM TIME " + num(t1) + " RETURN a.id, a.balance, a.name"),
        Rows{"1|100|a"});
    EXPECT_EQ(rows("MATCH (a:Account) AS OF SYSTEM TIME " + num(t2) + " RETURN a.id, a.balance ORDER BY a.id"),
        (Rows{"1|100", "2|200"}));
    EXPECT_EQ(rows("MATCH (a:Account) AS OF SYSTEM TIME " + num(t3) + " RETURN a.id, a.balance ORDER BY a.id"),
        (Rows{"1|50", "2|200"}));
    EXPECT_EQ(rows("MATCH (a:Account) AS OF SYSTEM TIME " + num(t4) + " RETURN a.id, a.balance"), Rows{"1|50"});
    EXPECT_EQ(rows("MATCH (a:Account) AS OF SYSTEM TIME " + num(t1 - 1) + " RETURN count(*)"), Rows{"0"});
    // The version as of t1 knows its own transaction times.
    auto past = conn->query("MATCH (a:Account) AS OF SYSTEM TIME " + num(t2) +
                            " WHERE a.id = 1 RETURN TX_FROM(a), TX_TO(a)");
    ASSERT_TRUE(past->isSuccess()) << past->getErrorMessage();
    EXPECT_EQ(past->getValue(0, 0).get<int64_t>(), t1);
    EXPECT_EQ(past->getValue(0, 1).get<int64_t>(), t3);
    // A SET to the same value starts no new version.
    run("MATCH (a:Account {id: 1}) SET a.balance = 50");
    auto same = conn->query("MATCH (a:Account) RETURN TX_FROM(a)");
    EXPECT_EQ(same->getValue(0, 0).get<int64_t>(), t3);
    // Tables without versioning have no such columns.
    run("CREATE NODE TABLE Plain(id INT64, PRIMARY KEY(id))");
    EXPECT_NE(error("MATCH (p:Plain) RETURN TX_FROM(p)").find("system-versioned"), std::string::npos);
}

// TU-07, TD-07: bitemporal. A correction of the past leaves what was believed before.
TEST_F(TStorageE2E, TD07TU07Bitemporal) {
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
        "VALID TIME (vf, vt)) WITH SYSTEM VERSIONING");
    run("CREATE (:Account {id: 1, balance: 100}) VALID FROM 0");
    auto believedThen = now();
    // A correction: during [10, 20) the balance was in fact 50.
    run("MATCH (a:Account {id: 1}) SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    auto corrected = now();
    run("MATCH (a:Account {id: 1}) DELETE a FOR PORTION OF VALID TIME FROM 30 TO NULL");
    auto closed = now();
    auto at = [&](int vt, int64_t tt) {
        return rows("MATCH (a:Account) AT VALID TIME " + std::to_string(vt) + " AS OF SYSTEM TIME " + std::to_string(tt) +
                    " RETURN a.balance");
    };
    EXPECT_EQ(at(15, believedThen), Rows{"100"});
    EXPECT_EQ(at(15, corrected), Rows{"50"});
    EXPECT_EQ(at(25, corrected), Rows{"100"});
    EXPECT_EQ(at(35, corrected), Rows{"100"});
    EXPECT_EQ(at(35, closed), Rows{});
    EXPECT_EQ(at(15, closed), Rows{"50"});
    // Versions in valid time as each transaction saw them.
    auto versions = [&](int64_t tt) {
        return rows("MATCH (a:Account) AS OF SYSTEM TIME " + std::to_string(tt) +
                    " RETURN a.vf, a.vt, a.balance ORDER BY a.vf");
    };
    EXPECT_EQ(versions(believedThen), Rows{"0||100"});
    EXPECT_EQ(versions(corrected), (Rows{"0|10|100", "10|20|50", "20||100"}));
    EXPECT_EQ(versions(closed), (Rows{"0|10|100", "10|20|50", "20|30|100"}));
    // A bitemporal rel table.
    run("CREATE REL TABLE Owes(FROM Account TO Account, amount INT64, vf INT64, vt INT64, VALID TIME (vf, vt)) "
        "WITH SYSTEM VERSIONING");
    run("MATCH (a:Account {id: 1}), (b:Account {id: 1}) WHERE a.vf = 0 AND b.vf = 0 CREATE (a)-[:Owes {amount: 1}]->(b) VALID FROM 2 TO 8");
    auto one = now();
    run("MATCH ()-[o:Owes]->() SET o.amount = 2 FOR PORTION OF VALID TIME FROM 4 TO 6");
    auto two = now();
    auto owed = [&](int vt, int64_t tt) {
        return rows("MATCH ()-[o:Owes]->() AT VALID TIME " + std::to_string(vt) + " AS OF SYSTEM TIME " + std::to_string(tt) +
                    " RETURN o.amount");
    };
    EXPECT_EQ(owed(5, one), Rows{"1"});
    EXPECT_EQ(owed(5, two), Rows{"2"});
    EXPECT_EQ(owed(7, two), Rows{"1"});
}

TEST_F(TStorageE2E, TD08Alter) {
    run("CREATE NODE TABLE P(id INT64, born INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE T(FROM P TO P, ts INT64)");
    run("CREATE (:P {id: 1, born: 5})");
    run("CREATE (:P {id: 2})");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:T {ts: 3}]->(b)");
    // EVENT TIME on an existing column.
    run("ALTER TABLE T ADD EVENT TIME (ts)");
    EXPECT_EQ(rows("MATCH ()-[t:T]->() RETURN EVENT_TIME(t)"), Rows{"3"});
    EXPECT_EQ(rows("CALL T_REACH('T', seeds := [{v: 1, t0: 0}]) RETURN node.id ORDER BY node.id"), (Rows{"1", "2"}));
    EXPECT_NE(error("ALTER TABLE T ADD EVENT TIME (ts)").find("already"), std::string::npos);
    EXPECT_NE(error("ALTER TABLE T DROP ts").find("time column"), std::string::npos);
    run("ALTER TABLE T DROP EVENT TIME");
    EXPECT_NE(error("MATCH ()-[t:T]->() RETURN EVENT_TIME(t)").find("EVENT TIME"), std::string::npos);
    run("ALTER TABLE T DROP ts");
    // VALID TIME: new columns, existing rows hold over [-inf, +inf).
    run("ALTER TABLE P ADD VALID TIME (vf, vt)");
    for (auto t : {"timestamp('1000-01-01 00:00:00')", "timestamp('3000-01-01 00:00:00')"}) {
        EXPECT_EQ(rows(std::string("MATCH (p:P) AT VALID TIME ") + t + " RETURN count(*)"), Rows{"2"});
    }
    // A plain primary key cannot hold two versions (WITHOUT OVERLAPS can); rel tables have no such key.
    EXPECT_NE(error("MATCH (p:P {id: 1}) SET p.born = 6 FOR PORTION OF VALID TIME FROM timestamp('2024-01-01 00:00:00') TO "
                    "timestamp('2025-01-01 00:00:00')").find("WITHOUT OVERLAPS to keep several versions"),
        std::string::npos); // V24: said before the split, not as the insert's "duplicated primary key"
    run("ALTER TABLE T ADD w INT64 DEFAULT 1");
    run("ALTER TABLE T ADD VALID TIME (vf, vt)");
    run("MATCH (:P)-[t:T]->(:P) SET t.w = 2 FOR PORTION OF VALID TIME FROM timestamp('2024-01-01 00:00:00') TO "
        "timestamp('2025-01-01 00:00:00')");
    EXPECT_EQ(rows("MATCH (:P)-[t:T]->(:P) WHERE t.w = 2 RETURN VALID_FROM(t), VALID_TO(t)"),
        Rows{"2024-01-01 00:00:00|2025-01-01 00:00:00"});
    EXPECT_EQ(rows("MATCH (:P)-[t:T]->(:P) AT VALID TIME timestamp('2024-06-01 00:00:00') RETURN t.w"), Rows{"2"});
    EXPECT_EQ(rows("MATCH (:P)-[t:T]->(:P) AT VALID TIME timestamp('2026-06-01 00:00:00') RETURN t.w"), Rows{"1"});
    EXPECT_NE(error("ALTER TABLE P ADD VALID TIME (a, b)").find("already"), std::string::npos);
    // ... on existing integer columns.
    run("CREATE NODE TABLE Q(id INT64, a INT64, b INT64, PRIMARY KEY(id))");
    run("CREATE (:Q {id: 1, a: 2, b: 4})");
    run("CREATE (:Q {id: 2})");
    run("ALTER TABLE Q ADD VALID TIME (a, b)");
    EXPECT_EQ(rows("MATCH (q:Q) AT VALID TIME 3 RETURN q.id ORDER BY q.id"), (Rows{"1", "2"}));
    EXPECT_EQ(rows("MATCH (q:Q) AT VALID TIME 5 RETURN q.id"), Rows{"2"});
    EXPECT_EQ(rows("MATCH (q:Q) AT VALID TIME -9000000000000000000 RETURN q.id"), Rows{"2"});
    run("ALTER TABLE Q DROP VALID TIME");
    EXPECT_NE(error("MATCH (q:Q) AT VALID TIME 5 RETURN VALID_FROM(q)").find("VALID TIME"), std::string::npos);
    // A key with several versions cannot go back to a plain key.
    run("CREATE NODE TABLE K(id INT64, a INT64, b INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (a, b))");
    run("CREATE (:K {id: 1}) VALID FROM 0 TO 1");
    run("CREATE (:K {id: 1}) VALID FROM 1 TO 2");
    EXPECT_NE(error("ALTER TABLE K DROP VALID TIME").find("several versions"), std::string::npos);
    // SYSTEM VERSIONING on and off; history starts when it is added, existing rows have no start.
    run("CREATE NODE TABLE S(id INT64, v INT64, PRIMARY KEY(id))");
    run("CREATE (:S {id: 1, v: 1})");
    run("ALTER TABLE S ADD SYSTEM VERSIONING");
    auto t0 = now();
    run("MATCH (s:S) SET s.v = 2");
    auto t1 = now();
    EXPECT_EQ(rows("MATCH (s:S) AS OF SYSTEM TIME " + std::to_string(t0) + " RETURN s.v"), Rows{"1"});
    EXPECT_EQ(rows("MATCH (s:S) AS OF SYSTEM TIME " + std::to_string(t1) + " RETURN s.v"), Rows{"2"});
    auto from = conn->query("MATCH (s:S) AS OF SYSTEM TIME " + std::to_string(t0) + " RETURN TX_FROM(s), TX_TO(s)");
    ASSERT_TRUE(from->isSuccess()) << from->getErrorMessage();
    EXPECT_EQ(from->getValue(0, 0).get<int64_t>(), INT64_MIN);
    EXPECT_EQ(from->getValue(0, 0).toString(), "-infinity"); // review W8: not a wrapped date
    EXPECT_EQ(from->getValue(0, 1).get<int64_t>(), t1);
    EXPECT_NE(error("ALTER TABLE S ADD SYSTEM VERSIONING").find("already"), std::string::npos);
    run("ALTER TABLE S DROP SYSTEM VERSIONING");
    EXPECT_NE(error("MATCH (s:S) RETURN TX_FROM(s)").find("system-versioned"), std::string::npos);
    EXPECT_EQ(rows("MATCH (s:S) RETURN s.v"), Rows{"2"});
    // Dropping a versioned table takes its history along.
    run("ALTER TABLE S ADD SYSTEM VERSIONING");
    run("DROP TABLE S");
    run("CREATE NODE TABLE S(id INT64, v INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    EXPECT_EQ(rows("MATCH (s:S) RETURN count(*)"), Rows{"0"});
}

// TK-03: versions are deltas against the next newer one, with anchors; every past state rebuilds
// exactly, also after a checkpoint and a reopen.
TEST_F(TStorageDiskE2E, TK03HistoryStore) {
    run("CREATE NODE TABLE T(id INT64, a INT64, s STRING, l INT64[], PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run("CREATE REL TABLE R(FROM T TO T, w INT64) WITH SYSTEM VERSIONING");
    run("CREATE (:T {id: 1, a: 0, s: 'zero', l: [0]})");
    run("CREATE (:T {id: 2, a: 100, s: 'two', l: [2]})");
    run("MATCH (x:T {id: 1}), (y:T {id: 2}) CREATE (x)-[:R {w: 0}]->(y)");
    struct State {
        int64_t ts;
        Rows nodes, rels;
    };
    std::vector<State> states;
    auto record = [&] {
        states.push_back({now(), rows("MATCH (t:T) RETURN t.id, t.a, t.s, t.l ORDER BY t.id"),
            rows("MATCH ()-[r:R]->() RETURN r.w ORDER BY r.w")});
    };
    record();
    for (int i = 1; i <= 30; i++) {
        auto n = std::to_string(i);
        // Mostly one column at a time, so most history rows are deltas.
        if (i % 3 == 0) {
            run("MATCH (t:T {id: 1}) SET t.s = 'v" + n + "'");
        } else if (i % 7 == 0) {
            run("MATCH (t:T {id: 1}) SET t.l = [" + n + "," + n + "]");
        } else {
            run("MATCH (t:T {id: 1}) SET t.a = " + n);
        }
        if (i % 5 == 0) {
            run("MATCH ()-[r:R]->() SET r.w = " + n);
        }
        if (i == 11) {
            run("CREATE (:T {id: 3, a: 3, s: 'three', l: [3]})");
        }
        if (i == 17) {
            run("MATCH (t:T {id: 2}) DETACH DELETE t");
        }
        if (i == 23) {
            run("MATCH (t:T {id: 3}) SET t.a = NULL, t.s = NULL");
        }
        if (i == 12) {
            run("CHECKPOINT");
        }
        record();
    }
    auto check = [&](const char* when) {
        for (const auto& s : states) {
            auto t = std::to_string(s.ts);
            EXPECT_EQ(rows("MATCH (t:T) AS OF SYSTEM TIME " + t + " RETURN t.id, t.a, t.s, t.l ORDER BY t.id"), s.nodes) << when;
            EXPECT_EQ(rows("MATCH ()-[r:R]->() AS OF SYSTEM TIME " + t + " RETURN r.w ORDER BY r.w"), s.rels) << when;
        }
    };
    check("live");
    // What the store holds: one row per ended version, mostly deltas.
    auto& storage = db->impl().storage();
    {
        auto txn = storage.beginReadOnly();
        auto table = txn->catalog().getTable("T").id;
        auto hist = static_cast<catalog::table_id_t>(table | 0x8000);
        auto mask = txn->readSegment(hist, 0, {0xFFFFFF07});
        uint64_t anchors = 0, deltas = 0;
        auto host = mask.table->view().column(0);
        std::vector<int64_t> m(static_cast<size_t>(host.size()));
        GG_CUDA_CHECK(cudaMemcpy(m.data(), host.data<int64_t>(), m.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
        for (auto x : m) {
            (x == -1 ? anchors : deltas)++;
        }
        EXPECT_GT(deltas, anchors);
        EXPECT_GE(anchors, 3u);
        EXPECT_GE(m.size(), 30u);
    }
    open(dir.string());
    check("reopened");
    run("CHECKPOINT");
    open(dir.string());
    check("checkpointed");
    // Writes go on after the reopen.
    run("MATCH (t:T {id: 1}) SET t.a = 999");
    auto after = now();
    check("after");
    EXPECT_EQ(rows("MATCH (t:T {id: 1}) AS OF SYSTEM TIME " + std::to_string(after) + " RETURN t.a"), Rows{"999"});
}

// Past versions read through the storage API (what FOR SYSTEM TIME and CHANGES run on).
TEST_F(TStorageE2E, TK03VersionsAndChanges) {
    run("CREATE NODE TABLE T(id INT64, a INT64, b INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run("CREATE (:T {id: 1, a: 10, b: 20})");
    auto t1 = now();
    run("MATCH (t:T {id: 1}) SET t.a = 11");
    auto t2 = now();
    run("MATCH (t:T {id: 1}) SET t.b = 21");
    auto t3 = now();
    run("CREATE (:T {id: 2, a: 1, b: 2})");
    auto t4 = now();
    run("MATCH (t:T {id: 1}) DELETE t");
    auto t5 = now();
    auto& storage = db->impl().storage();
    auto txn = storage.beginReadOnly();
    auto& e = txn->catalog().getTable("T");
    std::vector<catalog::property_id_t> cols{e.findProperty("a")->id, e.findProperty("b")->id};
    auto dump = [](const Chunk& c, std::initializer_list<int> which) {
        Rows out;
        std::vector<std::vector<Value>> values;
        for (int k : which) {
            values.push_back(storage::columnToValues(c.table->view().column(k), c.types[k]));
        }
        for (size_t r = 0; r < static_cast<size_t>(c.numRows()); r++) {
            std::string s;
            for (size_t k = 0; k < values.size(); k++) {
                s += (k ? "|" : "") + values[k][r].toString();
            }
            out.push_back(s);
        }
        return out;
    };
    // All versions of all time: the deltas come back complete.
    auto all = txn->versionsBetween(e.id, cols, INT64_MIN, std::nullopt);
    EXPECT_EQ(dump(all, {0, 1}), (Rows{"10|20", "11|20", "11|21", "1|2"}));
    // SQL:2011 FROM a TO b excludes b.
    auto range = txn->versionsBetween(e.id, cols, t2, t3);
    EXPECT_EQ(dump(range, {0, 1}), (Rows{"11|20"}));
    auto range2 = txn->versionsBetween(e.id, cols, t2, t3 + 1);
    EXPECT_EQ(dump(range2, {0, 1}), (Rows{"11|20", "11|21"}));
    // The change stream.
    auto changes = txn->changesBetween(e.id, cols, INT64_MIN, INT64_MAX);
    EXPECT_EQ(dump(changes, {2, 0, 1}), (Rows{"insert|10|20", "update|11|20", "update|11|21", "insert|1|2", "delete|11|21"}));
    auto part = txn->changesBetween(e.id, cols, t2, t4);
    EXPECT_EQ(dump(part, {2, 0, 1}), (Rows{"update|11|21", "insert|1|2"}));
    EXPECT_EQ(txn->changesBetween(e.id, cols, t5, INT64_MAX).numRows(), 0);
    (void)t1;
}

// TD-09, TK-09, TS-V09: retention removes old versions in a batch; inside it nothing changes,
// outside it AS OF fails.
TEST_F(TStorageE2E, TD09TK09Retention) {
    run("CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run("CREATE (:T {id: 1, v: 0})");
    auto oldTime = now();
    run("MATCH (t:T) SET t.v = 1");
    auto mid = now();
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    run("MATCH (t:T) SET t.v = 2");
    auto recent = now();
    run("MATCH (t:T) SET t.v = 3");
    run("ALTER TABLE T SET HISTORY RETENTION INTERVAL('2 seconds')");
    EXPECT_EQ(rows("CALL SHOW_TEMPORAL_TABLES() RETURN `history retention`")[0].empty(), false);
    run("CHECKPOINT");
    EXPECT_NE(error("MATCH (t:T) AS OF SYSTEM TIME " + std::to_string(oldTime) + " RETURN t.v").find("not available"),
        std::string::npos);
    EXPECT_NE(error("MATCH (t:T) AS OF SYSTEM TIME " + std::to_string(mid) + " RETURN t.v").find("not available"),
        std::string::npos);
    EXPECT_EQ(rows("MATCH (t:T) AS OF SYSTEM TIME " + std::to_string(recent) + " RETURN t.v"), Rows{"2"});
    EXPECT_EQ(rows("MATCH (t:T) RETURN t.v"), Rows{"3"});
    // The physical history shrank to what is inside the window.
    auto txn = db->impl().storage().beginReadOnly();
    auto table = txn->catalog().getTable("T").id;
    EXPECT_LE(txn->numRows(static_cast<catalog::table_id_t>(table | 0x8000)), 2u);
    // The database default covers tables without their own retention.
    run("CREATE NODE TABLE U(id INT64, v INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run("ALTER TABLE T DROP SYSTEM VERSIONING");
    run("CALL history_retention = '2 seconds'");
    run("CREATE (:U {id: 1, v: 0})");
    auto u0 = now();
    run("MATCH (u:U) SET u.v = 1");
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    run("MATCH (u:U) SET u.v = 2");
    run("CHECKPOINT");
    EXPECT_NE(error("MATCH (u:U) AS OF SYSTEM TIME " + std::to_string(u0) + " RETURN u.v").find("not available"),
        std::string::npos);
}

// TV-01: commit times strictly increase, even within one microsecond's work; TV-02: the past reads the
// same, without blocking, while writers commit and history is purged.
TEST_F(TStorageDiskE2E, TV01TV02TV04ConcurrentPast) {
    run("CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run("UNWIND range(1, 100) AS i CREATE (:T {id: i, v: i})");
    int64_t last = now();
    for (int i = 0; i < 20; i++) {
        run("MATCH (t:T {id: 1}) SET t.v = " + std::to_string(1000 + i));
        ASSERT_GT(now(), last);
        last = now();
    }
    auto t = std::to_string(last);
    auto expected = rows("MATCH (t:T) AS OF SYSTEM TIME " + t + " RETURN sum(t.v), count(*)");
    std::atomic<bool> stop{false};
    std::atomic<int> reads{0};
    std::vector<std::thread> readers;
    std::atomic<int> mismatches{0};
    for (int r = 0; r < 3; r++) {
        readers.emplace_back([&] {
            Connection c(db.get());
            while (!stop.load()) {
                auto q = c.query("MATCH (t:T) AS OF SYSTEM TIME " + t + " RETURN sum(t.v), count(*)");
                if (!q->isSuccess() || q->toString() != expected[0]) {
                    mismatches++;
                }
                reads++;
            }
        });
    }
    // History grows, moves to files and old manifests go, while the past is being read.
    for (int i = 0; i < 25; i++) {
        run("MATCH (t:T) WHERE t.id <= 50 SET t.v = t.v + 1");
        if (i % 4 == 0) {
            run("CHECKPOINT");
        }
    }
    stop = true;
    for (auto& th : readers) {
        th.join();
    }
    EXPECT_EQ(mismatches.load(), 0);
    EXPECT_GT(reads.load(), 0);
    EXPECT_EQ(rows("MATCH (t:T) AS OF SYSTEM TIME " + t + " RETURN sum(t.v), count(*)"), expected);
}

// ---- crash recovery of versions and of the split (TV-03, TV-05, TS-V10)

namespace {

// The same steps in the child and, up to the crash, as the parent expects them.
void crashSteps(Connection& c, const std::string& dir) {
    auto go = [&](const std::string& q) {
        auto r = c.query(q);
        if (!r->isSuccess()) {
            std::abort();
        }
    };
    go("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
       "VALID TIME (vf, vt)) WITH SYSTEM VERSIONING");
    go("CREATE (:Account {id: 1, balance: 100}) VALID FROM 0");
    auto r = c.query("MATCH (a:Account) RETURN TX_FROM(a)");
    std::ofstream(dir + "/t1") << r->getValue(0, 0).get<int64_t>();
    go("MATCH (a:Account {id: 1}) SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    go("CHECKPOINT");
    go("MATCH (a:Account {id: 1}) WHERE a.vf = 10 SET a.balance = 70 FOR PORTION OF VALID TIME FROM 12 TO 14");
}

} // namespace

TEST(TStorageCrashChild, Run) {
    auto dir = std::getenv("CREEKDB_TSTORAGE_CRASH_DIR");
    if (!dir) {
        GTEST_SKIP() << "only run by the crash tests below";
    }
    Database db(dir, config());
    Connection c(&db);
    crashSteps(c, dir);
    // Never committed unless the crash point lets it through; marks a clean run.
    std::ofstream(std::string(dir) + "/finished") << 1;
}

TEST(TStorageCrash, TV03TV05SplitIsAtomicAndHistorySurvives) {
    struct Case {
        const char* point;
        int skip;           // hits of the point to let pass
        bool lastSplitDone; // the second FOR PORTION OF survived
    };
    // In the second split: before / inside it nothing of it is durable; after the WAL record all is.
    // The table DDL and two commits come first; `commit_after_wal` counts them.
    const std::vector<Case> cases = {
        {"portion_split", 1, false},       // the second split, halfway
        {"commit_after_versions", 3, false}, // the second split, history rows built, not yet durable
        {"commit_before_wal", 3, false},
        {"commit_after_wal", 3, true},
        {"checkpoint_after_data", 0, false},     // the checkpoint between the splits: WAL still rules
        {"checkpoint_after_manifest", 0, false},
        {"checkpoint_after_current", 0, false},
    };
    auto self = std::filesystem::read_symlink("/proc/self/exe").string();
    for (const auto& k : cases) {
        auto dir = std::filesystem::path(::testing::TempDir()) /
                   ("creekdb_tstorage_crash_" + std::to_string(::getpid()) + "_" + k.point);
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        auto cmd = "CREEKDB_ISSUE_LEDGER= CREEKDB_TSTORAGE_CRASH_DIR=" + dir.string() + " CREEKDB_STORAGE_CRASH_AT=" + k.point +
                   " CREEKDB_STORAGE_CRASH_SKIP=" + std::to_string(k.skip) + " " + self +
                   " --gtest_filter=TStorageCrashChild.Run > /dev/null 2>&1";
        EXPECT_NE(std::system(cmd.c_str()), 0) << k.point;
        EXPECT_FALSE(std::filesystem::exists(dir / "finished")) << k.point;
        Database db(dir.string(), config());
        Connection c(&db);
        auto versions = [&](const std::string& extra = "") {
            auto r = c.query("MATCH (a:Account) " + extra + " RETURN a.vf, a.vt, a.balance ORDER BY a.vf");
            EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
            return r->isSuccess() ? r->toString() : "";
        };
        // All or nothing.
        EXPECT_EQ(versions(), k.lastSplitDone ? "0|10|100\n10|12|50\n12|14|70\n14|20|50\n20||100"
                                              : "0|10|100\n10|20|50\n20||100")
            << k.point;
        // The history of the earlier commits is intact, as of the first one.
        std::ifstream in(dir / "t1");
        std::string t1;
        in >> t1;
        ASSERT_FALSE(t1.empty()) << k.point;
        EXPECT_EQ(versions("AS OF SYSTEM TIME " + t1), "0||100") << k.point;
        // And the database goes on.
        auto w = c.query("MATCH (a:Account {id: 1}) WHERE a.vf = 0 SET a.balance = 1");
        EXPECT_TRUE(w->isSuccess()) << w->getErrorMessage();
        EXPECT_EQ(versions("AS OF SYSTEM TIME " + t1), "0||100") << k.point;
        std::filesystem::remove_all(dir);
    }
}

// TD-10: UTC microseconds inside; the session zone only changes parsing and display.
// Review M3 (2026-11-10): CALL history_retention committed a write transaction of its own, so it failed
// inside a write transaction and escaped the ROLLBACK of a read-only one. It is a catalog change of the
// statement's transaction, like any other DDL.
TEST_F(TStorageE2E, HistoryRetentionIsPartOfTheTransaction) {
    const auto retention = [&] { return db->impl().storage().catalog()->defaultHistoryRetention(); };
    run("BEGIN TRANSACTION");
    run("CALL history_retention = '2 days'");
    run("ROLLBACK");
    EXPECT_FALSE(retention().has_value());
    run("BEGIN TRANSACTION");
    run("CALL history_retention = '2 days'");
    run("COMMIT");
    ASSERT_TRUE(retention().has_value());
    EXPECT_EQ(retention()->days, 2);
    run("BEGIN TRANSACTION READ ONLY");
    EXPECT_NE(error("CALL history_retention = '1 day'").find("read-only"), std::string::npos);
    run("ROLLBACK");
    ASSERT_TRUE(retention().has_value());
    EXPECT_EQ(retention()->days, 2);
    run("CALL history_retention = ''");
    EXPECT_FALSE(retention().has_value());
}

TEST_F(TStorageE2E, TD10SessionTimeZone) {
    const int64_t midnightUtc = 1704067200000000; // 2024-01-01 00:00:00 UTC
    auto instant = [&](const std::string& q) {
        auto r = conn->query(q);
        EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
        return r->getValue(0, 0).get<int64_t>();
    };
    EXPECT_EQ(rows("RETURN timestamp('2024-01-01 00:00:00')"), Rows{"2024-01-01 00:00:00"});
    EXPECT_EQ(instant("RETURN timestamp('2024-01-01 00:00:00')"), midnightUtc);
    EXPECT_NE(error("CALL timezone = 'Mars/Olympus'").find("time zone"), std::string::npos);
    EXPECT_EQ(rows("CALL current_setting('timezone') RETURN *"), Rows{"UTC"});
    run("CALL timezone = 'Asia/Shanghai'");
    EXPECT_EQ(rows("CALL current_setting('timezone') RETURN *"), Rows{"Asia/Shanghai"});
    // Text without an offset is local; the instant is what is stored.
    EXPECT_EQ(rows("RETURN timestamp('2024-01-01 08:00:00')"), Rows{"2024-01-01 08:00:00"});
    EXPECT_EQ(instant("RETURN timestamp('2024-01-01 08:00:00')"), midnightUtc);
    EXPECT_EQ(instant("RETURN CAST('2024-01-01 08:00:00' AS TIMESTAMP)"), midnightUtc);
    // An explicit offset wins, and the display is still local.
    EXPECT_EQ(instant("RETURN timestamp('2024-01-01 00:00:00Z')"), midnightUtc);
    EXPECT_EQ(instant("RETURN timestamp('2024-01-01 09:00:00+09:00')"), midnightUtc);
    EXPECT_EQ(rows("RETURN timestamp('2024-01-01 00:00:00+00')"), Rows{"2024-01-01 08:00:00"});
    // A date alone is local midnight.
    EXPECT_EQ(instant("RETURN timestamp('2024-01-01')"), midnightUtc - 8 * 3600 * int64_t{1000000});
    // Rows: stored as the instant, shown per session; predicates compare instants.
    run("CREATE NODE TABLE E(id INT64, at TIMESTAMP, PRIMARY KEY(id), EVENT TIME (at))");
    run("CREATE (:E {id: 1, at: timestamp('2024-01-01 08:00:00')})");
    EXPECT_EQ(rows("MATCH (e:E) WHERE e.at = timestamp('2024-01-01 00:00:00Z') RETURN e.at"), Rows{"2024-01-01 08:00:00"});
    // Valid time qualifiers parse in the session zone as well.
    run("CREATE NODE TABLE V(id INT64, vf TIMESTAMP, vt TIMESTAMP, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("CREATE (:V {id: 1}) VALID FROM timestamp('2024-01-01 08:00:00') TO timestamp('2024-01-02 08:00:00')");
    EXPECT_EQ(rows("MATCH (v:V) AT VALID TIME timestamp('2024-01-01 07:59:59') RETURN count(*)"), Rows{"0"});
    EXPECT_EQ(rows("MATCH (v:V) AT VALID TIME timestamp('2024-01-01 08:00:00') RETURN count(*)"), Rows{"1"});
    // Daylight saving: New York is UTC-5 in January, UTC-4 in July.
    run("CALL timezone = 'America/New_York'");
    EXPECT_EQ(rows("MATCH (e:E) RETURN e.at"), Rows{"2023-12-31 19:00:00"});
    EXPECT_EQ(instant("RETURN timestamp('2024-07-01 00:00:00')") - instant("RETURN timestamp('2024-07-01 00:00:00Z')"),
        4 * 3600 * int64_t{1000000});
    EXPECT_EQ(instant("RETURN timestamp('2024-01-01 00:00:00')") - instant("RETURN timestamp('2024-01-01 00:00:00Z')"),
        5 * 3600 * int64_t{1000000});
    // Review W3: a local time in a DST gap or fold takes the pre-transition offset (V12).
    // New York 2024-03-10 02:30 does not exist (02:00 -> 03:00); EST = UTC-5 gives 07:30Z.
    EXPECT_EQ(instant("RETURN timestamp('2024-03-10 02:30:00')"), instant("RETURN timestamp('2024-03-10 07:30:00Z')"));
    EXPECT_EQ(instant("RETURN timestamp('2024-03-10 01:59:00')"), instant("RETURN timestamp('2024-03-10 06:59:00Z')"));
    EXPECT_EQ(instant("RETURN timestamp('2024-03-10 03:00:00')"), instant("RETURN timestamp('2024-03-10 07:00:00Z')"));
    // New York 2024-11-03 01:30 happens twice (02:00 EDT -> 01:00 EST); EDT = UTC-4 gives 05:30Z.
    EXPECT_EQ(instant("RETURN timestamp('2024-11-03 01:30:00')"), instant("RETURN timestamp('2024-11-03 05:30:00Z')"));
    run("CALL timezone = 'Europe/Berlin'");
    // Berlin 2024-10-27 02:30 happens twice (03:00 CEST -> 02:00 CET); CEST = UTC+2 gives 00:30Z.
    EXPECT_EQ(instant("RETURN timestamp('2024-10-27 02:30:00')"), instant("RETURN timestamp('2024-10-27 00:30:00Z')"));
    EXPECT_EQ(instant("RETURN timestamp('2024-10-27 01:59:00')"), instant("RETURN timestamp('2024-10-26 23:59:00Z')"));
    EXPECT_EQ(instant("RETURN timestamp('2024-10-27 03:30:00')"), instant("RETURN timestamp('2024-10-27 02:30:00Z')"));
    // Berlin 2024-03-31 02:30 does not exist (02:00 -> 03:00); CET = UTC+1 gives 01:30Z.
    EXPECT_EQ(instant("RETURN timestamp('2024-03-31 02:30:00')"), instant("RETURN timestamp('2024-03-31 01:30:00Z')"));
    // Review W4: CAST to the other timestamp types parses in the session zone like TIMESTAMP and COPY.
    run("CALL timezone = 'Asia/Shanghai'");
    for (const std::string type : {"TIMESTAMP_TZ", "TIMESTAMP_SEC", "TIMESTAMP_MS", "TIMESTAMP_NS"}) {
        EXPECT_EQ(rows("RETURN CAST('2024-01-01 08:00:00' AS " + type + ") = CAST('2024-01-01 00:00:00Z' AS " + type + ")"),
            Rows{"true"}) << type;
    }
    EXPECT_EQ(rows("RETURN CAST('2024-01-01 08:00:00' AS TIMESTAMP_TZ)"), Rows{"2024-01-01 08:00:00+08"});
    // Review M13: '+5:30' and 'Z' are offsets too; an offset out of range says so.
    run("CALL timezone = '+5:30'");
    EXPECT_EQ(rows("RETURN CAST('2024-01-01 00:00:00Z' AS TIMESTAMP_TZ)"), Rows{"2024-01-01 05:30:00+05:30"});
    EXPECT_NE(error("CALL timezone = '+25:00'").find("out of range"), std::string::npos);
    run("CALL timezone = 'Z'");
    EXPECT_EQ(rows("RETURN timestamp('2024-01-01 00:00:00')"), Rows{"2024-01-01 00:00:00"});
    // Fixed offsets, TIMESTAMP_TZ shows its offset; UTC restores the plain form.
    run("CALL timezone = '+05:30'");
    EXPECT_EQ(rows("RETURN CAST('2024-01-01 00:00:00Z' AS TIMESTAMP_TZ)"), Rows{"2024-01-01 05:30:00+05:30"});
    run("CALL timezone = 'UTC'");
    EXPECT_EQ(rows("MATCH (e:E) RETURN e.at"), Rows{"2024-01-01 00:00:00"});
    EXPECT_EQ(rows("RETURN CAST('2024-01-01 00:00:00Z' AS TIMESTAMP_TZ)"), Rows{"2024-01-01 00:00:00+00"});
    // COPY parses in the session zone too.
    auto csv = std::filesystem::path(::testing::TempDir()) / ("creekdb_tz_" + std::to_string(::getpid()) + ".csv");
    std::ofstream(csv) << "1,2024-01-01 08:00:00\n2,2024-01-01 00:00:00Z\n";
    run("CREATE NODE TABLE C(id INT64, at TIMESTAMP, PRIMARY KEY(id))");
    run("CALL timezone = 'Asia/Shanghai'");
    run("COPY C FROM '" + csv.string() + "' (HEADER = false)");
    std::filesystem::remove(csv);
    EXPECT_EQ(rows("MATCH (c:C) RETURN c.id, c.at ORDER BY c.id"), (Rows{"1|2024-01-01 08:00:00", "2|2024-01-01 08:00:00"}));
    run("CALL timezone = 'UTC'");
    EXPECT_EQ(rows("MATCH (c:C) RETURN c.id, c.at ORDER BY c.id"), (Rows{"1|2024-01-01 00:00:00", "2|2024-01-01 00:00:00"}));
}

// ---- event-time rel tables: T-CSR kept with the table version

TEST_F(TStorageE2E, TD01EventTimeTypes) {
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE (:A {id: 1})");
    run("CREATE (:A {id: 2})");
    run("CREATE (:A {id: 3})");
    const std::vector<std::array<std::string, 3>> cases = {
        {"INT64", "5", "7"},
        {"TIMESTAMP", "timestamp('2024-01-01 00:00:00')", "timestamp('2024-01-02 00:00:00')"},
        {"DATE", "date('2024-01-01')", "date('2024-01-02')"},
    };
    int k = 0;
    for (const auto& [type, t1, t2] : cases) {
        auto rel = "T" + std::to_string(k++);
        run("CREATE REL TABLE " + rel + "(FROM A TO A, amount DOUBLE, ts " + type + ", EVENT TIME (ts))");
        run("MATCH (a:A {id: 1}), (b:A {id: 2}) CREATE (a)-[:" + rel + " {amount: 1.5, ts: " + t1 + "}]->(b)");
        run("MATCH (a:A {id: 2}), (b:A {id: 3}) CREATE (a)-[:" + rel + " {amount: 2.5, ts: " + t2 + "}]->(b)");
        EXPECT_EQ(rows("MATCH ()-[r:" + rel + "]->() RETURN r.amount ORDER BY EVENT_TIME(r)"), (Rows{"1.5", "2.5"}))
            << type;
        // A temporal graph without a projection, in the time order of the table.
        EXPECT_EQ(rows("CALL T_REACH('" + rel + "', seeds := [{v: 1, t0: " + t1 + "}], strict := false) RETURN node.id ORDER BY node.id"),
            (Rows{"1", "2", "3"})) << type;
        EXPECT_EQ(rows("MATCH (a:A {id: 1})-[e:" + rel + "* TEMPORAL EARLIEST FROM " + t1 + " NONSTRICT 1..3]->(b) RETURN b.id ORDER BY b.id"),
            (Rows{"2", "3"})) << type;
    }
    EXPECT_NE(error("CREATE REL TABLE Bad(FROM A TO A, ts STRING, EVENT TIME (ts))").find("must be"), std::string::npos);
    EXPECT_NE(error("CREATE REL TABLE Bad(FROM A TO A, ts INT64, EVENT TIME (nope))").find("nope"), std::string::npos);
}

namespace {

// Rel rows of a Transfer table for the graph tests.
std::string transfer(int a, int b, int64_t t) {
    return "MATCH (x:A {id: " + std::to_string(a) + "}), (y:A {id: " + std::to_string(b) + "}) CREATE (x)-[:Transfer {ts: " +
           std::to_string(t) + "}]->(y)";
}

} // namespace

TEST_F(TStorageE2E, TK01TCsrKeptWithTheTable) {
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE Transfer(FROM A TO A, ts INT64, EVENT TIME (ts))");
    run("UNWIND range(0, 5) AS i CREATE (:A {id: i})");
    // Written out of time order; both directions read back sorted by (time, rel id).
    for (auto [a, b, t] : {std::tuple{0, 1, 30}, {0, 2, 10}, {1, 2, 20}, {0, 3, 20}, {4, 2, 5}}) {
        run(transfer(a, b, t));
    }
    auto& storage = db->impl().storage();
    auto builds = storage.temporalGraphBuilds() + storage.temporalGraphAppends();
    auto reach = [&] {
        return rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}]) RETURN node.id ORDER BY node.id");
    };
    EXPECT_EQ(reach(), (Rows{"0", "1", "2", "3"}));
    auto after = storage.temporalGraphBuilds() + storage.temporalGraphAppends();
    EXPECT_EQ(after, builds + 1);
    // Queries share it: a T_* call and a temporal path pattern do not sort again.
    EXPECT_EQ(reach(), (Rows{"0", "1", "2", "3"}));
    EXPECT_EQ(rows("MATCH (a:A {id: 0})-[e:Transfer* TEMPORAL EARLIEST FROM 0 1..3]->(b) RETURN b.id ORDER BY b.id"),
        (Rows{"1", "2", "3"}));
    EXPECT_EQ(storage.temporalGraphBuilds() + storage.temporalGraphAppends(), after);
    auto txn = storage.beginReadOnly();
    auto table = txn->catalog().getTable("Transfer").id;
    auto g = txn->temporalGraph(table);
    EXPECT_EQ(g->out.hostRowPtr(), (std::vector<int64_t>{0, 3, 4, 4, 4, 5, 5}));
    EXPECT_EQ(g->out.hostTs(), (std::vector<int64_t>{10, 20, 30, 20, 5}));
    EXPECT_EQ(g->in.hostRowPtr(), (std::vector<int64_t>{0, 0, 1, 4, 5, 5, 5}));
    EXPECT_EQ(g->in.hostTs(), (std::vector<int64_t>{30, 5, 10, 20, 20}));
    EXPECT_EQ(temporal::validate(g->out), "");
    EXPECT_EQ(temporal::validate(g->in), "");
    EXPECT_EQ(rows("CALL T_VALIDATE('Transfer') RETURN *").empty(), false);
}

// ST-T5, TK-08: events at or after what a vertex has go to the ends of its segments, without sorting
// the rest; the graph equals one built from scratch; anything else rebuilds.
TEST_F(TStorageE2E, STT5TK08IncrementalTCsr) {
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE Transfer(FROM A TO A, ts INT64, w DOUBLE, EVENT TIME (ts))");
    run("UNWIND range(0, 5) AS i CREATE (:A {id: i})");
    run(transfer(0, 1, 1));
    run(transfer(1, 2, 2));
    auto& storage = db->impl().storage();
    auto table = storage.beginReadOnly()->catalog().getTable("Transfer").id;
    auto graph = [&] { return storage.beginReadOnly()->temporalGraph(table); };
    graph();
    auto builds = storage.temporalGraphBuilds();
    auto appends = storage.temporalGraphAppends();
    std::vector<std::tuple<int, int, int64_t>> edges{{0, 1, 1}, {1, 2, 2}};
    auto expectSameAsFresh = [&](const char* when) {
        // The same rels written at once in another database.
        Database other(":memory:", config());
        Connection c(&other);
        ASSERT_TRUE(c.query("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))")->isSuccess());
        ASSERT_TRUE(c.query("CREATE REL TABLE Transfer(FROM A TO A, ts INT64, w DOUBLE, EVENT TIME (ts))")->isSuccess());
        ASSERT_TRUE(c.query("UNWIND range(0, 5) AS i CREATE (:A {id: i})")->isSuccess());
        for (auto [a, b, t] : edges) {
            ASSERT_TRUE(c.query(transfer(a, b, t))->isSuccess());
        }
        auto fresh = other.impl().storage().beginReadOnly()->temporalGraph(table);
        auto g = graph();
        EXPECT_EQ(g->out.hostRowPtr(), fresh->out.hostRowPtr()) << when;
        EXPECT_EQ(g->out.hostNbr(), fresh->out.hostNbr()) << when;
        EXPECT_EQ(g->out.hostTs(), fresh->out.hostTs()) << when;
        EXPECT_EQ(g->out.hostEid(), fresh->out.hostEid()) << when;
        EXPECT_EQ(g->in.hostRowPtr(), fresh->in.hostRowPtr()) << when;
        EXPECT_EQ(g->in.hostNbr(), fresh->in.hostNbr()) << when;
        EXPECT_EQ(g->in.hostTs(), fresh->in.hostTs()) << when;
        EXPECT_EQ(g->in.hostEid(), fresh->in.hostEid()) << when;
    };
    // Three commits stage three events; the next read merges them at once.
    for (auto [a, b, t] : {std::tuple{0, 2, int64_t{5}}, {2, 3, int64_t{6}}, {0, 3, int64_t{6}}}) {
        run(transfer(a, b, t));
        edges.emplace_back(a, b, t);
    }
    expectSameAsFresh("in order");
    EXPECT_EQ(storage.temporalGraphBuilds(), builds);
    EXPECT_EQ(storage.temporalGraphAppends(), appends + 1);
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}]) RETURN node.id ORDER BY node.id"),
        (Rows{"0", "1", "2", "3"}));
    // Late for its vertex's segments, but only per vertex: vertex 4 has nothing yet.
    run(transfer(4, 5, 0));
    edges.emplace_back(4, 5, 0);
    expectSameAsFresh("new vertex");
    EXPECT_EQ(storage.temporalGraphBuilds(), builds);
    // New vertices alone pad the offsets.
    run("CREATE (:A {id: 6})");
    EXPECT_EQ(graph()->numVertices(), 7);
    EXPECT_EQ(storage.temporalGraphBuilds(), builds);
    EXPECT_EQ(graph()->numEdges(), 6);
    run("MATCH (a:A {id: 6}) DELETE a");
    // Out of order within a vertex: rebuilt.
    run(transfer(0, 1, 3));
    edges.emplace_back(0, 1, 3);
    {
        auto g = graph();
        EXPECT_EQ(temporal::validate(g->out), "");
        EXPECT_EQ(temporal::validate(g->in), "");
        EXPECT_EQ(g->numEdges(), 7);
    }
    EXPECT_EQ(storage.temporalGraphBuilds(), builds + 1);
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 2}]) RETURN node.id ORDER BY node.id"),
        (Rows{"0", "1", "2", "3"}));
    // Deletes rebuild as well; a SET of the time column too.
    run("MATCH ()-[t:Transfer]->() WHERE t.ts = 3 DELETE t");
    EXPECT_EQ(graph()->numEdges(), 6);
    EXPECT_EQ(storage.temporalGraphBuilds(), builds + 2);
    run("MATCH ()-[t:Transfer]->() WHERE t.ts = 0 SET t.ts = 9");
    EXPECT_EQ(graph()->numEdges(), 6);
    EXPECT_EQ(storage.temporalGraphBuilds(), builds + 3);
    // A SET of another column keeps the graph.
    run("MATCH ()-[t:Transfer]->() SET t.w = 1.0");
    graph();
    EXPECT_EQ(storage.temporalGraphBuilds(), builds + 3);
}

// ST-T6: a transaction's temporal queries see the T-CSR of its snapshot.
TEST_F(TStorageE2E, STT6SnapshotVersion) {
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE Transfer(FROM A TO A, ts INT64, EVENT TIME (ts))");
    run("UNWIND range(0, 4) AS i CREATE (:A {id: i})");
    run(transfer(0, 1, 1));
    Connection reader(db.get());
    auto reachOf = [](Connection& c) {
        auto r = c.query("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}]) RETURN node.id ORDER BY node.id");
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        return r->toString();
    };
    ASSERT_TRUE(reader.query("BEGIN TRANSACTION READ ONLY")->isSuccess());
    EXPECT_EQ(reachOf(reader), "0\n1");
    run(transfer(1, 2, 2));
    EXPECT_EQ(reachOf(*conn), "0\n1\n2");
    EXPECT_EQ(reachOf(reader), "0\n1"); // still its snapshot
    run(transfer(2, 3, 3));
    EXPECT_EQ(reachOf(reader), "0\n1");
    ASSERT_TRUE(reader.query("COMMIT")->isSuccess());
    EXPECT_EQ(reachOf(reader), "0\n1\n2\n3");
    // A write transaction sees its own events.
    run("BEGIN TRANSACTION");
    run(transfer(3, 4, 4));
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}]) RETURN count(*)"), Rows{"5"});
    run("ROLLBACK");
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}]) RETURN count(*)"), Rows{"4"});
}

// ---- time partitioning and version storage

namespace {

// Rows a query's table scans read, from its PROFILE.
uint64_t scannedRows(Connection& c, const std::string& q, std::string* result = nullptr) {
    auto r = c.query(q);
    EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
    if (result) {
        *result = r->toString();
    }
    uint64_t rows = 0;
    for (const auto& op : r->impl().profile) {
        if (op.name == "ScanTable") {
            rows += op.rows;
        }
    }
    return rows;
}

constexpr int64_t SEGMENT = int64_t{1} << 20;

} // namespace

// TK-02, TD-02: bulk loads cluster by time, whatever the input order; a time predicate then reads
// only the segments of its range.
TEST_F(TStorageDiskE2E, TK02TimePartitioning) {
    // Three segments, written newest first.
    const int64_t n = 3 * SEGMENT;
    run("CREATE NODE TABLE E(id INT64, at INT64, PRIMARY KEY(id), EVENT TIME (at))");
    run("COPY E FROM (UNWIND range(0, " + std::to_string(n - 1) + ") AS i RETURN i, " + std::to_string(n - 1) + " - i)");
    run("CREATE NODE TABLE V(id INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("COPY V FROM (UNWIND range(0, " + std::to_string(n - 1) + ") AS i RETURN i, " + std::to_string(n - 1) + " - i, " +
        std::to_string(n) + " - i)");
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE (:A {id: 0})");
    run("CREATE (:A {id: 1})");
    run("CREATE REL TABLE T(FROM A TO A, ts INT64, w INT64, EVENT TIME (ts))");
    run("COPY T FROM (UNWIND range(0, " + std::to_string(n - 1) + ") AS i RETURN i % 2, (i + 1) % 2, " + std::to_string(n - 1) +
        " - i, i)");
    run("CHECKPOINT");
    open(dir.string()); // reads come from the files
    std::string out;
    // Event time on nodes. Conditions run inside the scan: the scan's rows are what passed them, and
    // what pruning leaves out shows in the segments it read.
    EXPECT_EQ(scannedRows(*conn, "PROFILE MATCH (e:E) WHERE e.at >= " + std::to_string(2 * SEGMENT) + " RETURN count(*)", &out),
        static_cast<uint64_t>(SEGMENT));
    EXPECT_NE(out.find("segments 1/3"), std::string::npos) << out;
    EXPECT_EQ(rows("MATCH (e:E) WHERE e.at >= " + std::to_string(2 * SEGMENT) + " RETURN count(*), min(e.at)"),
        Rows{std::to_string(SEGMENT) + "|" + std::to_string(2 * SEGMENT)});
    // Valid time: the block summary (start range, latest end) leaves one segment for a time.
    auto t = std::to_string(SEGMENT + 5);
    // The condition runs inside the scan (TE-01): one segment read, and only the visible row leaves it.
    EXPECT_EQ(scannedRows(*conn, "PROFILE MATCH (v:V) AT VALID TIME " + t + " RETURN v.id", &out), 1u);
    EXPECT_NE(out.find("segments 1/3"), std::string::npos) << out;
    EXPECT_EQ(rows("MATCH (v:V) AT VALID TIME " + t + " RETURN v.vf"), Rows{t});
    // A rel scan: only the segments of the range, instead of a topology over all of them.
    auto filter = "WHERE r.ts < 1000 RETURN count(*), max(r.ts), min(r.w)";
    EXPECT_EQ(scannedRows(*conn, std::string("PROFILE MATCH (a)-[r:T]->(b) ") + filter, &out), 1000u);
    EXPECT_NE(out.find("segments 1/3"), std::string::npos) << out;
    EXPECT_EQ(rows(std::string("MATCH (a)-[r:T]->(b) ") + filter),
        Rows{"1000|999|" + std::to_string(n - 1000)});
    // End nodes and their properties come along, either direction; results equal the extend plan's.
    EXPECT_EQ(rows("MATCH (a:A)-[r:T]->(b:A) WHERE r.ts = 0 RETURN a.id, b.id"), Rows{"1|0"});
    EXPECT_EQ(rows("MATCH (b:A)<-[r:T]-(a:A) WHERE r.ts = 0 RETURN a.id, b.id"), Rows{"1|0"});
    EXPECT_EQ(rows("MATCH (a:A {id: 1})-[r:T]->(b:A) WHERE r.ts = 0 RETURN b.id"), Rows{"0"});
    EXPECT_EQ(rows("MATCH (a)-[r:T]->(b) WHERE r.ts < 2 RETURN count(*)"), Rows{"2"});
    // No predicate on time: nothing pruned, same plan as ever.
    EXPECT_EQ(rows("MATCH (a:A)-[r:T]->(b:A) RETURN count(*)"), Rows{std::to_string(n)});
    // KERN-O9: the same with parameters. Segments are chosen from each execution's value, also when the
    // plan is the cached one of an earlier value; answers equal the literal form's.
    auto withParameter = [&](const std::string& text, int64_t value, std::string& segments) {
        auto stmt = conn->prepare(text);
        EXPECT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
        auto r = conn->execute(stmt.get(), {{"t", Value(value)}});
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        segments.clear();
        for (const auto& op : r->impl().profile) {
            if (auto at = op.details.find("segments "); op.name == "ScanTable" && at != std::string::npos) {
                segments += op.details.substr(at + 9, op.details.find_first_of(" ]\n", at + 9) - at - 9);
            }
        }
        return r->isSuccess() ? r->toString() : std::string();
    };
    auto literal = [](std::string text, int64_t value) {
        return text.replace(text.find("$t"), 2, std::to_string(value));
    };
    const std::vector<std::tuple<std::string, int64_t, std::string>> parameterized = {
        {"MATCH (e:E) WHERE e.at >= $t RETURN count(*), min(e.at)", 2 * SEGMENT, "1/3"},
        {"MATCH (e:E) WHERE e.at >= $t RETURN count(*), min(e.at)", SEGMENT + 7, "2/3"}, // cached plan
        {"MATCH (v:V) AT VALID TIME $t RETURN v.vf", SEGMENT + 5, "1/3"},
        {"MATCH (v:V) AT VALID TIME $t RETURN v.vf", 2 * SEGMENT + 9, "1/3"},
        {"MATCH (a)-[r:T]->(b) WHERE r.ts < $t RETURN count(*), max(r.ts), min(r.w)", 1000, "1/3"},
        {"MATCH (a)-[r:T]->(b) WHERE r.ts < $t RETURN count(*), max(r.ts), min(r.w)", SEGMENT + 3, "2/3"},
    };
    for (const auto& [text, value, segments] : parameterized) {
        std::string got;
        EXPECT_EQ(withParameter(text, value, got), conn->query(literal(text, value))->toString()) << text << " " << value;
        EXPECT_EQ(got, segments) << text << " " << value;
    }
}

// TK-04: the versions of a key sorted by start, found through the index; the block summary skips
// segments with no version valid at the time.
TEST_F(TStorageE2E, TK04VersionStorage) {
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
        "VALID TIME (vf, vt))");
    // Written in no particular order.
    for (auto [id, vf, vt] : {std::tuple{1, 20, 30}, {1, 0, 10}, {2, 5, 15}, {1, 10, 20}, {2, 15, 25}, {3, 0, 1}}) {
        run("CREATE (:Account {id: " + std::to_string(id) + ", balance: " + std::to_string(vf) + "}) VALID FROM " +
            std::to_string(vf) + " TO " + std::to_string(vt));
    }
    // By the index, no scan, one row per version in start order (no ORDER BY).
    std::string out;
    EXPECT_EQ(scannedRows(*conn, "PROFILE MATCH (a:Account {id: 1}) FOR ALL VERSIONS RETURN a.vf", &out), 0u) << out;
    EXPECT_EQ(rows("MATCH (a:Account {id: 1}) FOR ALL VERSIONS RETURN a.vf, a.vt"), (Rows{"0|10", "10|20", "20|30"}));
    EXPECT_EQ(rows("MATCH (a:Account {id: 2}) FOR ALL VERSIONS RETURN a.vf"), (Rows{"5", "15"}));
    EXPECT_EQ(rows("MATCH (a:Account {id: 9}) FOR ALL VERSIONS RETURN a.vf"), Rows{});
    EXPECT_EQ(rows("MATCH (a:Account {id: 1}) AT VALID TIME 12 RETURN a.balance"), Rows{"10"});
    // The order survives splits and new versions.
    run("MATCH (a:Account {id: 1}) SET a.balance = 1 FOR PORTION OF VALID TIME FROM 12 TO 14");
    EXPECT_EQ(rows("MATCH (a:Account {id: 1}) FOR ALL VERSIONS RETURN a.vf"), (Rows{"0", "10", "12", "14", "20"}));
    run("CREATE (:Account {id: 1, balance: 0}) VALID FROM -5 TO 0");
    EXPECT_EQ(rows("MATCH (a:Account {id: 1}) FOR ALL VERSIONS RETURN a.vf"), (Rows{"-5", "0", "10", "12", "14", "20"}));
    run("MATCH (a:Account {id: 1}) WHERE a.vf = 0 DELETE a");
    EXPECT_EQ(rows("MATCH (a:Account {id: 1}) FOR ALL VERSIONS RETURN a.vf"), (Rows{"-5", "10", "12", "14", "20"}));
    // A key from an earlier clause.
    EXPECT_EQ(rows("UNWIND [1, 2] AS k MATCH (a:Account) WHERE a.id = k AND a.vf < 11 RETURN k, a.vf"),
        (Rows{"1|-5", "1|10", "2|5"}));
    // Rewriting a start time keeps the index right.
    run("MATCH (a:Account {id: 3}) SET a.vf = -1");
    EXPECT_EQ(rows("MATCH (a:Account {id: 3}) FOR ALL VERSIONS RETURN a.vf"), Rows{"-1"});
}

// TK-10: statistics on the GPU equal the same counts done on the host.
TEST_F(TStorageE2E, TK10TemporalStats) {
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("CREATE (:A {id: 0})");
    run("CREATE REL TABLE T(FROM A TO A, ts INT64, EVENT TIME (ts))");
    std::vector<int64_t> times;
    std::mt19937_64 rng(7);
    for (int i = 0; i < 2000; i++) {
        times.push_back(static_cast<int64_t>(rng() % 1000) * (i % 10 == 0 ? 1 : 3)); // a burst pattern
    }
    std::string list;
    for (auto t : times) {
        list += (list.empty() ? "" : ",") + std::to_string(t);
    }
    run("MATCH (a:A) UNWIND [" + list + "] AS t CREATE (a)-[:T {ts: t}]->(a)");
    const int buckets = 10;
    auto lo = *std::min_element(times.begin(), times.end());
    auto hi = *std::max_element(times.begin(), times.end());
    int64_t width = (hi - lo) / buckets + 1;
    std::vector<int64_t> perBucket(buckets, 0);
    for (auto t : times) {
        perBucket[static_cast<size_t>((t - lo) / width)]++;
    }
    Rows expected;
    for (int i = 0; i < buckets; i++) {
        expected.push_back(std::to_string(lo + i * width) + "|" + std::to_string(lo + (i + 1) * width) + "|" +
                           std::to_string(perBucket[static_cast<size_t>(i)]));
    }
    EXPECT_EQ(rows("CALL TEMPORAL_STATS('T', 10) WHERE metric = 'rows_per_bucket' RETURN bucket_start, bucket_end, count"), expected);
    std::map<int, int64_t> rate;
    for (auto c : perBucket) {
        if (c > 0) {
            int b = 0;
            while ((int64_t{2} << b) <= c) {
                b++;
            }
            rate[b]++;
        }
    }
    Rows expectedRate;
    for (auto [b, n] : rate) {
        expectedRate.push_back(std::to_string(int64_t{1} << b) + "|" + std::to_string(int64_t{2} << b) + "|" + std::to_string(n));
    }
    EXPECT_EQ(rows("CALL TEMPORAL_STATS('T', 10) WHERE metric = 'event_rate' RETURN lo, hi, count ORDER BY lo"), expectedRate);
    // Versions per entity: keys of a WITHOUT OVERLAPS table, rows of a system-versioned one.
    run("CREATE NODE TABLE K(id INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    run("CREATE (:K {id: 1}) VALID FROM 0 TO 10");
    run("CREATE (:K {id: 1}) VALID FROM 10 TO 20");
    run("CREATE (:K {id: 1}) VALID FROM 20 TO 30");
    run("CREATE (:K {id: 2}) VALID FROM 0 TO 10");
    run("CREATE (:K {id: 3}) VALID FROM 5 TO 6");
    EXPECT_EQ(rows("CALL TEMPORAL_STATS('K') WHERE metric = 'versions_per_entity' RETURN lo, count ORDER BY lo"),
        (Rows{"1|2", "3|1"}));
    run("CREATE NODE TABLE S(id INT64, v INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run("CREATE (:S {id: 1, v: 0})");
    run("CREATE (:S {id: 2, v: 0})");
    run("MATCH (s:S {id: 1}) SET s.v = 1");
    run("MATCH (s:S {id: 1}) SET s.v = 2");
    EXPECT_EQ(rows("CALL TEMPORAL_STATS('S') RETURN metric, lo, count ORDER BY lo"),
        (Rows{"versions_per_entity|1|1", "versions_per_entity|3|1"}));
    EXPECT_NE(error("CALL TEMPORAL_STATS('A') RETURN *").find("no time columns"), std::string::npos);
    EXPECT_NE(error("CALL TEMPORAL_STATS('Nope') RETURN *").find("does not exist"), std::string::npos);
}

// TU-08: COPY maps file columns to the time columns, and imports a change log as history.
TEST_F(TStorageE2E, TU08TemporalImport) {
    auto dirPath = std::filesystem::path(::testing::TempDir()) / ("creekdb_tu08_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dirPath);
    auto file = [&](const std::string& name, const std::string& text) {
        auto p = dirPath / name;
        std::ofstream(p) << text;
        return p.string();
    };
    // Valid and event time columns named by the file.
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
        "VALID TIME (vf, vt))");
    auto accounts = file("accounts.csv", "start,finish,id,balance\n0,10,1,100\n10,,1,200\n5,9,2,300\n");
    run("COPY Account FROM '" + accounts + "' (HEADER = true, VALID_FROM = 'start', VALID_TO = 'finish')");
    EXPECT_EQ(rows("MATCH (a:Account {id: 1}) AT VALID TIME 3 RETURN a.balance"), Rows{"100"});
    EXPECT_EQ(rows("MATCH (a:Account {id: 1}) AT VALID TIME 30 RETURN a.balance"), Rows{"200"});
    EXPECT_EQ(rows("MATCH (a:Account {id: 2}) AT VALID TIME 9 RETURN a.balance"), Rows{});
    // WITHOUT OVERLAPS holds for imports too.
    auto bad = file("bad.csv", "start,finish,id,balance\n1,2,1,1\n");
    EXPECT_NE(error("COPY Account FROM '" + bad + "' (HEADER = true, VALID_FROM = 'start', VALID_TO = 'finish')").find("WITHOUT OVERLAPS"),
        std::string::npos);
    EXPECT_NE(error("COPY Account FROM '" + accounts + "' (HEADER = true, VALID_FROM = 'nope')").find("nope"), std::string::npos);
    run("CREATE NODE TABLE E(id INT64, at INT64, PRIMARY KEY(id), EVENT TIME (at))");
    auto events = file("events.csv", "id,when\n1,50\n2,10\n");
    run("COPY E FROM '" + events + "' (HEADER = true, EVENT_TIME = 'when')");
    EXPECT_EQ(rows("MATCH (e:E) RETURN e.id, EVENT_TIME(e) ORDER BY e.id"), (Rows{"1|50", "2|10"}));
    EXPECT_NE(error("COPY Account FROM '" + accounts + "' (HEADER = true, EVENT_TIME = 'start')").find("EVENT TIME"), std::string::npos);
    // A change log becomes the history of a system-versioned table.
    run("CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    auto log = file("log.csv",
        "op,time,id,v\n"
        "I,2020-01-01 00:00:00,1,10\n"
        "UPDATE,2020-02-01 00:00:00,1,11\n"
        "I,2020-01-15 00:00:00,2,20\n"
        "D,2020-03-01 00:00:00,2,0\n"
        "U,2020-04-01 00:00:00,1,12\n"
        "insert,2020-05-01 00:00:00,2,21\n");
    run("COPY T FROM '" + log + "' (HEADER = true, CHANGELOG = true)");
    auto asOf = [&](const std::string& t) {
        return rows("MATCH (x:T) AS OF SYSTEM TIME timestamp('" + t + "') RETURN x.id, x.v ORDER BY x.id");
    };
    EXPECT_NE(error("MATCH (x:T) AS OF SYSTEM TIME timestamp('2019-12-31 00:00:00') RETURN x.id").find("not available"),
        std::string::npos); // before anything is known
    EXPECT_EQ(asOf("2020-01-01 00:00:00"), Rows{"1|10"});
    EXPECT_EQ(asOf("2020-01-20 00:00:00"), (Rows{"1|10", "2|20"}));
    EXPECT_EQ(asOf("2020-02-01 00:00:00"), (Rows{"1|11", "2|20"}));
    EXPECT_EQ(asOf("2020-03-15 00:00:00"), Rows{"1|11"});
    EXPECT_EQ(asOf("2020-04-15 00:00:00"), Rows{"1|12"});
    EXPECT_EQ(asOf("2020-05-15 00:00:00"), (Rows{"1|12", "2|21"}));
    EXPECT_EQ(rows("MATCH (x:T) RETURN x.id, x.v ORDER BY x.id"), (Rows{"1|12", "2|21"}));
    EXPECT_EQ(rows("MATCH (x:T {id: 2}) RETURN TX_FROM(x)"), Rows{"2020-05-01 00:00:00"});
    // Later writes continue the versions of imported rows.
    run("MATCH (x:T {id: 1}) SET x.v = 13");
    EXPECT_EQ(rows("MATCH (x:T {id: 1}) RETURN x.v"), Rows{"13"});
    EXPECT_EQ(asOf("2020-04-15 00:00:00"), Rows{"1|12"});
    // Refused: keys the table has, deletes of nothing, the future, a table without versioning.
    EXPECT_NE(error("COPY T FROM '" + log + "' (HEADER = true, CHANGELOG = true)").find("already has"), std::string::npos);
    auto orphan = file("orphan.csv", "op,time,id,v\nD,2020-01-01 00:00:00,5,0\n");
    EXPECT_NE(error("COPY T FROM '" + orphan + "' (HEADER = true, CHANGELOG = true)").find("not inserted"), std::string::npos);
    auto later = file("later.csv", "op,time,id,v\nI,2999-01-01 00:00:00,6,0\n");
    EXPECT_NE(error("COPY T FROM '" + later + "' (HEADER = true, CHANGELOG = true)").find("future"), std::string::npos);
    EXPECT_NE(error("COPY E FROM '" + log + "' (HEADER = true, CHANGELOG = true)").find("SYSTEM VERSIONING"), std::string::npos);
    // From a query, and for rels.
    run("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    run("CREATE (:N {id: 1})");
    run("CREATE (:N {id: 2})");
    run("CREATE REL TABLE L(FROM N TO N, w INT64) WITH SYSTEM VERSIONING");
    run("COPY L FROM (UNWIND [['I', '2021-01-01 00:00:00', '1', '2', '7'], ['U', '2021-02-01 00:00:00', '1', '2', '8'], "
        "['D', '2021-03-01 00:00:00', '1', '2', '0']] AS r RETURN r[1], timestamp(r[2]), CAST(r[3] AS INT64), CAST(r[4] AS INT64), "
        "CAST(r[5] AS INT64)) (CHANGELOG = true)");
    auto link = [&](const std::string& t) {
        return rows("MATCH (:N)-[l:L]->(:N) AS OF SYSTEM TIME timestamp('" + t + "') RETURN l.w");
    };
    EXPECT_EQ(link("2021-01-15 00:00:00"), Rows{"7"});
    EXPECT_EQ(link("2021-02-15 00:00:00"), Rows{"8"});
    EXPECT_EQ(link("2021-03-15 00:00:00"), Rows{});
    EXPECT_EQ(rows("MATCH (:N)-[l:L]->(:N) RETURN count(*)"), Rows{"0"});
    std::filesystem::remove_all(dirPath);
}

// TK-07: the snapshot CSR of a time is built once per table version; results equal the plain plan's.
TEST_F(TStorageE2E, TK07SnapshotCsrCache) {
    run("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run("UNWIND range(0, 9) AS i CREATE (:P {id: i})");
    run("CREATE REL TABLE K(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    std::vector<std::tuple<int, int, int, int>> edges;
    for (int i = 0; i < 9; i++) {
        for (int j = 0; j < 9; j++) {
            edges.emplace_back(i, j, (i + j) % 7, (i + j) % 7 + 1 + j % 3);
        }
    }
    std::string list;
    for (auto [a, b, f, t] : edges) {
        list += (list.empty() ? "" : ",") + std::string("{a: ") + std::to_string(a) + ", b: " + std::to_string(b) +
                ", f: " + std::to_string(f) + ", t: " + std::to_string(t) + "}";
    }
    run("UNWIND [" + list + "] AS e MATCH (x:P {id: e.a}), (y:P {id: e.b}) CREATE (x)-[:K {w: e.a * 10 + e.b, vf: e.f, vt: e.t}]->(y)");
    auto& storage = db->impl().storage();
    auto query = [](int t) {
        return "MATCH (a:P)-[k:K]->(b:P) AT VALID TIME " + std::to_string(t) + " RETURN a.id, b.id, k.w ORDER BY k.w";
    };
    for (int t = 0; t < 8; t++) {
        Rows expected;
        for (auto [a, b, f, e] : edges) {
            if (f <= t && t < e) {
                expected.push_back(std::to_string(a) + "|" + std::to_string(b) + "|" + std::to_string(a * 10 + b));
            }
        }
        std::sort(expected.begin(), expected.end(), [](const auto& x, const auto& y) {
            auto w = [](const std::string& s) { return std::stoi(s.substr(s.rfind('|') + 1)); };
            return w(x) < w(y);
        });
        auto before = storage.snapshotTopologyBuilds();
        EXPECT_EQ(rows(query(t)), expected) << t;
        EXPECT_EQ(storage.snapshotTopologyBuilds(), before + 1) << t;
        EXPECT_EQ(rows(query(t)), expected) << t; // cached: same answer, no build
        EXPECT_EQ(storage.snapshotTopologyBuilds(), before + 1) << t;
    }
    // Extend reads only the rels valid at that time.
    auto profiled = conn->query("PROFILE " + query(3));
    ASSERT_TRUE(profiled->isSuccess());
    uint64_t extended = 0;
    for (const auto& op : profiled->impl().profile) {
        if (op.name == "Extend") {
            extended += op.rows;
        }
    }
    int valid3 = 0;
    for (auto [a, b, f, e] : edges) {
        valid3 += f <= 3 && 3 < e;
    }
    EXPECT_EQ(extended, static_cast<uint64_t>(valid3));
    // A new version of the rels gets its own.
    run("MATCH (x:P {id: 9}), (y:P {id: 9}) CREATE (x)-[:K {w: 999}]->(y) VALID FROM 3");
    auto before = storage.snapshotTopologyBuilds();
    EXPECT_EQ(rows("MATCH (:P)-[k:K]->(:P) AT VALID TIME 3 WHERE k.w = 999 RETURN k.w"), Rows{"999"});
    EXPECT_EQ(storage.snapshotTopologyBuilds(), before + 1);
    // Past states too.
    auto t = now();
    run("MATCH (:P)-[k:K]->(:P) WHERE k.w = 999 DELETE k");
    EXPECT_EQ(rows("MATCH (:P)-[k:K]->(:P) AT VALID TIME 3 WHERE k.w = 999 RETURN k.w"), Rows{});
    (void)t;
}

// ST-T4: the bucket index of a big vertex answers exactly as the plain binary search.
TEST_F(TStorageE2E, STT4BucketIndex) {
    run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run("UNWIND range(0, 99) AS i CREATE (:A {id: i})");
    run("CREATE REL TABLE T(FROM A TO A, ts INT64, EVENT TIME (ts))");
    // A hub above the threshold, with clumped times, and small vertices below it.
    const int hubEdges = 6000;
    std::string times;
    std::vector<int64_t> hubTimes;
    std::mt19937_64 rng(11);
    for (int i = 0; i < hubEdges; i++) {
        int64_t t = i % 3 == 0 ? static_cast<int64_t>(rng() % 100) : static_cast<int64_t>(rng() % 1000000);
        hubTimes.push_back(t);
    }
    for (int k = 0; k < hubEdges; k += 1000) {
        std::string list;
        for (int i = k; i < std::min(k + 1000, hubEdges); i++) {
            list += (list.empty() ? "" : ",") + std::to_string(hubTimes[static_cast<size_t>(i)]);
        }
        run("MATCH (a:A {id: 0}), (b:A {id: 1}) UNWIND [" + list + "] AS t CREATE (a)-[:T {ts: t}]->(b)");
    }
    run("MATCH (a:A {id: 2}), (b:A {id: 3}) CREATE (a)-[:T {ts: 5}]->(b)");
    auto txn = db->impl().storage().beginReadOnly();
    auto g = txn->temporalGraph(txn->catalog().getTable("T").id);
    EXPECT_EQ(g->out.numIndexedVertices(), 1);
    auto csr = g->out.view();
    ASSERT_NE(csr.bigIndex, nullptr);
    // Every kind of bound against std::lower_bound / upper_bound on the host.
    auto hostTs = g->out.hostTs();
    auto hostRow = g->out.hostRowPtr();
    std::vector<int32_t> vs;
    std::vector<int64_t> taus;
    for (int i = 0; i < 2000; i++) {
        vs.push_back(i % 50 == 0 ? 2 : 0);
        taus.push_back(i % 7 == 0 ? hubTimes[static_cast<size_t>(i)] : static_cast<int64_t>(rng() % 1100000) - 50000);
    }
    taus[0] = INT64_MIN;
    taus[1] = INT64_MAX;
    std::vector<int64_t> lo(vs.size()), hi(vs.size());
    rmm::device_uvector<int32_t> dv(vs.size(), gpu::stream());
    rmm::device_uvector<int64_t> dt(vs.size(), gpu::stream()), dl(vs.size(), gpu::stream()), dh(vs.size(), gpu::stream());
    GG_CUDA_CHECK(cudaMemcpy(dv.data(), vs.data(), vs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    GG_CUDA_CHECK(cudaMemcpy(dt.data(), taus.data(), vs.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    temporal::segmentRanges(csr, temporal::TimeRule::FWD, true, dv.data(), dt.data(), nullptr,
        static_cast<int64_t>(vs.size()), dl.data(), dh.data());
    gpu::stream().sync();
    GG_CUDA_CHECK(cudaMemcpy(lo.data(), dl.data(), vs.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
    GG_CUDA_CHECK(cudaMemcpy(hi.data(), dh.data(), vs.size() * sizeof(int64_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < vs.size(); i++) {
        auto begin = hostTs.begin() + hostRow[static_cast<size_t>(vs[i])];
        auto end = hostTs.begin() + hostRow[static_cast<size_t>(vs[i]) + 1];
        // FWD strict: t > tau. Nothing is after the largest time: an empty range.
        if (taus[i] == INT64_MAX) {
            EXPECT_EQ(lo[i], hi[i]) << i;
            continue;
        }
        auto expectedLo = std::upper_bound(begin, end, taus[i]);
        EXPECT_EQ(lo[i], expectedLo - hostTs.begin()) << i;
        EXPECT_EQ(hi[i], end - hostTs.begin()) << i;
    }
    // Through a query: what the hub reaches after a time.
    for (int64_t t : {int64_t{-1}, int64_t{50}, int64_t{99}, int64_t{500000}, int64_t{2000000}}) {
        bool some = std::any_of(hubTimes.begin(), hubTimes.end(), [&](int64_t x) { return x > t; });
        EXPECT_EQ(rows("CALL T_REACH('T', seeds := [{v: 0, t0: " + std::to_string(t) + "}]) RETURN count(*)"),
            Rows{some ? "2" : "1"}) << t;
    }
}

// ---- streams: TC, TU-09

namespace {

std::vector<std::vector<Value>> events(std::initializer_list<std::array<int64_t, 4>> rows) {
    std::vector<std::vector<Value>> out;
    for (const auto& r : rows) {
        out.push_back({I(r[0]), I(r[1]), I(r[2]), I(r[3])}); // from, to, event id, time
    }
    return out;
}

void streamSchema(Connection& c) {
    ASSERT_TRUE(c.query("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))")->isSuccess());
    ASSERT_TRUE(c.query("UNWIND range(0, 9) AS i CREATE (:A {id: i})")->isSuccess());
    ASSERT_TRUE(c.query("CREATE REL TABLE Transfer(FROM A TO A, eid INT64, ts INT64, EVENT TIME (ts))")->isSuccess());
}

} // namespace

// TC-01, TU-09: batches become durable, go into the T-CSR without a rebuild, and retries are harmless.
TEST_F(TStorageDiskE2E, TC01TU09Appends) {
    streamSchema(*conn);
    EventStreamOptions options;
    options.eventIdProperty = "eid";
    options.allowedLateness = 10;
    auto stream = openEventStream(*conn, "Transfer", options);
    auto& storage = db->impl().storage();
    auto first = stream->append(events({{0, 1, 1, 100}, {1, 2, 2, 110}}));
    EXPECT_EQ(first.accepted, 2u);
    EXPECT_EQ(first.watermark, 110);
    EXPECT_EQ(rows("MATCH ()-[t:Transfer]->() RETURN count(*)"), Rows{"2"});
    auto builds = storage.temporalGraphBuilds();
    auto appends = storage.temporalGraphAppends();
    // A retry of the batch, and repeats inside a batch, are dropped; the new event is taken.
    auto retry = stream->append(events({{0, 1, 1, 100}, {1, 2, 2, 110}, {2, 3, 3, 120}, {2, 3, 3, 120}}));
    EXPECT_EQ(retry.accepted, 1u);
    EXPECT_EQ(retry.duplicates, 3u);
    EXPECT_EQ(rows("MATCH ()-[t:Transfer]->() RETURN t.eid ORDER BY t.eid"), (Rows{"1", "2", "3"}));
    EXPECT_EQ(storage.temporalGraphBuilds(), builds);
    EXPECT_EQ(storage.temporalGraphAppends(), appends + 1);
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}]) RETURN node.id ORDER BY node.id"),
        (Rows{"0", "1", "2", "3"}));
    // Out of order within the watermark: stored, and the graph stays right.
    auto outOfOrder = stream->append(events({{3, 4, 4, 115}}));
    EXPECT_EQ(outOfOrder.accepted, 1u);
    EXPECT_EQ(outOfOrder.late, 0u);
    EXPECT_EQ(outOfOrder.watermark, 120);
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 3, t0: 0}]) RETURN node.id ORDER BY node.id"), (Rows{"3", "4"}));
    // High rate: many batches, one T-CSR kept up; no full build unless a segment's order forces one.
    int64_t id = 100;
    for (int b = 0; b < 50; b++) {
        std::vector<std::vector<Value>> batch;
        for (int i = 0; i < 20; i++, id++) {
            batch.push_back({I(i % 10), I((i + 1) % 10), I(id), I(200 + b)});
        }
        EXPECT_EQ(stream->append(batch).accepted, 20u);
    }
    EXPECT_EQ(stream->batches(), 53u);
    EXPECT_EQ(rows("MATCH ()-[t:Transfer]->() RETURN count(*)"), Rows{"1004"});
    // A new stream after a reopen knows the IDs and the watermark from the table.
    stream.reset();
    open(dir.string());
    stream = openEventStream(*conn, "Transfer", options);
    EXPECT_EQ(stream->watermark(), 249);
    auto again = stream->append(events({{0, 1, 1, 100}, {5, 6, 2000, 300}}));
    EXPECT_EQ(again.accepted, 1u);
    EXPECT_EQ(again.duplicates, 1u);
    EXPECT_EQ(rows("MATCH ()-[t:Transfer]->() RETURN count(*)"), Rows{"1005"});
    // Refused setups.
    EXPECT_THROW(openEventStream(*conn, "A"), std::exception);
    options.eventIdProperty = "nope";
    EXPECT_THROW(openEventStream(*conn, "Transfer", options), std::exception);
    // Timestamps, in microseconds of the column.
    run("CREATE REL TABLE Ts(FROM A TO A, ts TIMESTAMP, EVENT TIME (ts))");
    auto tsStream = openEventStream(*conn, "Ts");
    auto ts = [](int64_t micros) { return Value::fixed(LogicalType(TypeID::TIMESTAMP), micros); };
    EXPECT_EQ(tsStream->append(std::vector<std::vector<Value>>{{I(0), I(1), ts(5000000)}}).watermark, 5000000);
    // A stream into a node table with event time.
    run("CREATE NODE TABLE Ev(id INT64, at INT64, PRIMARY KEY(id), EVENT TIME (at))");
    auto nodeStream = openEventStream(*conn, "Ev");
    EXPECT_EQ(nodeStream->append(std::vector<std::vector<Value>>{{I(1), I(7)}, {I(2), I(9)}}).accepted, 2u);
    EXPECT_EQ(rows("MATCH (e:Ev) RETURN count(*)"), Rows{"2"});
}

// CN-01 through the stream: rows ingested by openEventStream are checked against the table's constraints
// like a statement's rows (the stream writes through storage::Transaction, which checks nothing itself).
TEST_F(TStorageE2E, StreamChecksConstraints) {
    run("CREATE NODE TABLE Ev(id INT64, at INT64, tag INT64, PRIMARY KEY(id), EVENT TIME (at))");
    run("CREATE CONSTRAINT FOR (e:Ev) REQUIRE e.tag IS UNIQUE");
    auto stream = openEventStream(*conn, "Ev");
    // Two rows with the same tag in one batch: the batch is refused and nothing is committed.
    EXPECT_THROW(stream->append(std::vector<std::vector<Value>>{{I(1), I(7), I(5)}, {I(2), I(9), I(5)}}), std::exception);
    EXPECT_EQ(rows("MATCH (e:Ev) RETURN count(*)"), Rows{"0"});
    EXPECT_EQ(stream->append(std::vector<std::vector<Value>>{{I(1), I(7), I(5)}, {I(2), I(9), I(6)}}).accepted, 2u);
    // A later batch repeating a committed tag is refused too; the earlier rows stay.
    EXPECT_THROW(stream->append(std::vector<std::vector<Value>>{{I(3), I(11), I(6)}}), std::exception);
    EXPECT_EQ(rows("MATCH (e:Ev) RETURN e.tag ORDER BY e.tag"), (Rows{"5", "6"}));
    EXPECT_EQ(rows("MATCH (e:Ev) WHERE e.tag = 6 RETURN e.id"), Rows{"2"});
}

// TC-04: late events under each policy.
TEST_F(TStorageE2E, TC04LateEvents) {
    streamSchema(*conn);
    auto count = [&] { return rows("MATCH ()-[t:Transfer]->() RETURN count(*)")[0]; };
    {
        EventStreamOptions reject;
        reject.allowedLateness = 5;
        reject.latePolicy = LateEventPolicy::REJECT;
        auto stream = openEventStream(*conn, "Transfer", reject);
        EXPECT_EQ(stream->append(events({{0, 1, 1, 100}})).accepted, 1u);
        auto r = stream->append(events({{0, 2, 2, 94}, {0, 2, 3, 95}}));
        EXPECT_EQ(r.late, 1u);
        EXPECT_EQ(r.accepted, 1u);
        EXPECT_EQ(count(), "2");
    }
    {
        EventStreamOptions report;
        report.allowedLateness = 0;
        report.latePolicy = LateEventPolicy::REPORT;
        Rows reported;
        report.lateHandler = [&](QueryResult& late) {
            for (uint64_t i = 0; i < late.getNumRows(); i++) {
                reported.push_back(late.getValue(i, 2).toString() + "@" + late.getValue(i, 3).toString());
            }
        };
        auto stream = openEventStream(*conn, "Transfer", report);
        auto r = stream->append(events({{0, 1, 4, 50}, {0, 1, 5, 200}}));
        EXPECT_EQ(r.late, 1u);
        EXPECT_EQ(r.accepted, 1u);
        EXPECT_EQ(reported, Rows{"4@50"});
        EXPECT_EQ(count(), "3");
    }
    {
        // Corrected: stored, the watermark stays, and a continuous query emits what it adds.
        EventStreamOptions correct;
        correct.allowedLateness = 0;
        correct.latePolicy = LateEventPolicy::CORRECT;
        auto stream = openEventStream(*conn, "Transfer", correct);
        Rows added;
        stream->registerContinuousQuery("MATCH (a:A)-[t:Transfer]->(b:A) WHERE a.id = 7 RETURN b.id, t.ts", [&](ContinuousUpdate& u) {
            for (uint64_t i = 0; i < u.added->getNumRows(); i++) {
                added.push_back(u.added->getValue(i, 0).toString() + "@" + u.added->getValue(i, 1).toString());
            }
        });
        auto r = stream->append(events({{7, 8, 6, 60}}));
        EXPECT_EQ(r.late, 1u);
        EXPECT_EQ(r.accepted, 1u);
        EXPECT_EQ(r.watermark, 200);
        EXPECT_EQ(added, Rows{"8@60"});
    }
}

// TC-02, TS-V08: after every batch the accumulated pushes equal running the query on all events so far.
TEST_F(TStorageE2E, TC02ContinuousQueries) {
    streamSchema(*conn);
    EventStreamOptions options;
    options.allowedLateness = -1;
    auto stream = openEventStream(*conn, "Transfer", options);
    using Multiset = std::map<std::string, int>;
    auto rowKey = [](QueryResult& r, uint64_t i) {
        std::string key;
        for (uint64_t c = 0; c < r.getNumColumns(); c++) {
            key += (c ? "|" : "") + r.getValue(i, c).toString();
        }
        return key;
    };
    struct Live {
        std::string query;
        Multiset accumulated;
        int updates = 0;
        int incremental = 0;
    };
    // Money back to where it came from within 24 hours (fixed pattern), a 3-hop chain, a filter on a
    // property, a path over two tables; then queries that must run again: temporal paths, aggregates,
    // DISTINCT.
    std::vector<std::shared_ptr<Live>> live;
    const std::vector<std::pair<std::string, bool>> queries = {
        {"MATCH (a:A)-[x:Transfer]->(b:A)-[y:Transfer]->(a) WHERE x.ts < y.ts AND y.ts - x.ts <= 86400 RETURN a.id, b.id, x.eid, y.eid", true},
        {"MATCH (a:A)-[x:Transfer]->(b:A)-[y:Transfer]->(c:A)-[z:Transfer]->(d:A) WHERE x.ts < y.ts AND y.ts < z.ts RETURN x.eid, y.eid, z.eid", true},
        {"MATCH (a:A)-[x:Transfer]->(b:A) WHERE x.eid % 3 = 0 RETURN a.id, x.eid", true},
        {"MATCH (a:A {id: 0})-[e:Transfer* TEMPORAL FROM 0 1..3]->(b:A) RETURN b.id", false},
        {"MATCH (a:A)-[x:Transfer]->(b:A) RETURN a.id, count(*)", false},
        {"MATCH (a:A)-[x:Transfer]->(b:A) RETURN DISTINCT b.id", false},
    };
    for (const auto& [q, expectIncremental] : queries) {
        auto l = std::make_shared<Live>();
        l->query = q;
        stream->registerContinuousQuery(q, [l, rowKey](ContinuousUpdate& u) {
            l->updates++;
            l->incremental += u.incremental;
            for (uint64_t i = 0; u.added && i < u.added->getNumRows(); i++) {
                l->accumulated[rowKey(*u.added, i)]++;
            }
            for (uint64_t i = 0; u.retracted && i < u.retracted->getNumRows(); i++) {
                auto key = rowKey(*u.retracted, i);
                if (--l->accumulated[key] == 0) {
                    l->accumulated.erase(key);
                }
            }
        });
        live.push_back(l);
    }
    auto full = [&](const std::string& q) {
        Multiset m;
        auto r = conn->query(q);
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); i++) {
            m[rowKey(*r, i)]++;
        }
        return m;
    };
    std::mt19937_64 rng(99);
    int64_t id = 0;
    int64_t now = 1000;
    for (int batch = 0; batch < 8; batch++) {
        std::vector<std::vector<Value>> rows;
        for (int i = 0; i < 12; i++, id++) {
            now += static_cast<int64_t>(rng() % 20000);
            // Some events arrive out of order: the delta rule goes by offset, not by time.
            int64_t t = i % 5 == 4 ? now - 30000 : now;
            rows.push_back({I(static_cast<int64_t>(rng() % 5)), I(static_cast<int64_t>(rng() % 5)), I(id), I(t)});
        }
        stream->append(rows);
        for (const auto& l : live) {
            EXPECT_EQ(l->accumulated, full(l->query)) << "batch " << batch << ": " << l->query;
        }
    }
    for (size_t k = 0; k < live.size(); k++) {
        EXPECT_GT(live[k]->updates, 0) << live[k]->query;
        EXPECT_EQ(live[k]->incremental, queries[k].second ? live[k]->updates : 0) << live[k]->query;
    }
    EXPECT_GT(live[0]->accumulated.size(), 0u);
    // Unregistered: no more pushes.
    auto handle = stream->registerContinuousQuery("MATCH ()-[x:Transfer]->() RETURN x.eid", [&](ContinuousUpdate&) { FAIL(); });
    stream->unregisterContinuousQuery(handle);
    stream->append(std::vector<std::vector<Value>>{{I(0), I(1), I(id), I(now)}});
    // New events are seeds: the plan starts from a scan of the rel table cut to the new ids.
    std::string plan;
    stream->registerContinuousQuery("MATCH (a:A)-[x:Transfer]->(b:A)-[y:Transfer]->(c:A) RETURN x.eid, y.eid",
        [&](ContinuousUpdate& u) { plan = u.plan; });
    stream->append(std::vector<std::vector<Value>>{{I(1), I(2), I(id + 1), I(now)}, {I(2), I(3), I(id + 2), I(now)}});
    EXPECT_NE(plan.find(":rels"), std::string::npos) << plan;
}

// TC-05: changes reach a subscriber as they commit.
TEST_F(TStorageE2E, TC05ChangeSubscription) {
    run("CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    Rows seen;
    std::vector<int64_t> commits;
    auto subscription = subscribeChanges(*conn, "T", [&](QueryResult& changes) {
        for (uint64_t i = 0; i < changes.getNumRows(); i++) {
            seen.push_back(changes.getValue(i, 2).toString() + "|" + changes.getValue(i, 0).toString() + "|" +
                           changes.getValue(i, 1).toString());
            commits.push_back(changes.getValue(i, 3).get<int64_t>());
        }
    });
    run("CREATE (:T {id: 1, v: 10})");
    auto t1 = now();
    run("MATCH (t:T {id: 1}) SET t.v = 11");
    auto t2 = now();
    run("BEGIN TRANSACTION");
    run("CREATE (:T {id: 2, v: 20})");
    run("MATCH (t:T {id: 1}) DELETE t");
    run("COMMIT");
    auto t3 = now();
    run("BEGIN TRANSACTION");
    run("CREATE (:T {id: 3, v: 30})");
    run("ROLLBACK"); // nothing to tell
    run("CREATE NODE TABLE Other(id INT64, PRIMARY KEY(id))");
    run("CREATE (:Other {id: 1})"); // another table: nothing to tell
    EXPECT_EQ(seen, (Rows{"insert|1|10", "update|1|11", "delete|1|11", "insert|2|20"}));
    EXPECT_EQ(commits, (std::vector<int64_t>{t1, t2, t3, t3}));
    subscription.reset();
    run("MATCH (t:T {id: 2}) SET t.v = 21");
    EXPECT_EQ(seen.size(), 4u);
    run("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    EXPECT_THROW(subscribeChanges(*conn, "P", [](QueryResult&) {}), std::exception);
}

// ---- temporal shortcut index: IX-T1..IX-T4

namespace {

// A graph with hubs: a chain of long paths through hub vertices, plus noise; event times ascending.
void hubGraph(Connection& c, int vertices, int edges, uint64_t seed) {
    ASSERT_TRUE(c.query("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))")->isSuccess());
    ASSERT_TRUE(c.query("UNWIND range(0, " + std::to_string(vertices - 1) + ") AS i CREATE (:A {id: i})")->isSuccess());
    ASSERT_TRUE(c.query("CREATE REL TABLE T(FROM A TO A, ts INT64, EVENT TIME (ts))")->isSuccess());
    std::mt19937_64 rng(seed);
    std::string list;
    for (int i = 0; i < edges; i++) {
        // A tenth of the vertices send most edges; time grows with i, with some ties.
        int a = rng() % 5 != 0 ? static_cast<int>(rng() % static_cast<uint64_t>(std::max(vertices / 10, 1))) : static_cast<int>(rng() % static_cast<uint64_t>(vertices));
        int b = static_cast<int>(rng() % static_cast<uint64_t>(vertices));
        list += (list.empty() ? "" : ",") + std::string("{a: ") + std::to_string(a) + ", b: " + std::to_string(b) + ", t: " + std::to_string(i / 3) + "}";
        if (i % 2000 == 1999 || i + 1 == edges) {
            auto r = c.query("UNWIND [" + list + "] AS e MATCH (x:A {id: e.a}), (y:A {id: e.b}) CREATE (x)-[:T {ts: e.t}]->(y)");
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
            list.clear();
        }
    }
}

std::string seedList(int vertices, int edges, int count, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::string list = "[";
    for (int i = 0; i < count; i++) {
        list += std::string(i ? ", " : "") + "{v: " + std::to_string(rng() % static_cast<uint64_t>(vertices)) +
                ", t0: " + std::to_string(rng() % static_cast<uint64_t>(edges / 6)) + "}";
    }
    return list + "]";
}

} // namespace

TEST_F(TStorageE2E, IXT1T2T4Shortcuts) {
    const int vertices = 400, edges = 6000;
    hubGraph(*conn, vertices, edges, 21);
    auto seeds = seedList(vertices, edges, 8, 5);
    auto arrivals = [&](const std::string& q) { return rows(q + " RETURN q, node.id AS v, arrival ORDER BY q, v"); };
    auto metric = [&](const std::string& q) {
        auto r = conn->query(q + " RETURN rounds, relaxations LIMIT 1");
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        return std::make_pair(r->getValue(0, 0).get<int64_t>(), r->getValue(0, 1).get<int64_t>());
    };
    auto earliest = "CALL T_EARLIEST('T', seeds := " + seeds + ")";
    auto reach = arrivals("CALL T_REACH('T', seeds := " + seeds + ")");
    ASSERT_GT(reach.size(), 8u);
    // No index yet: the plain rounds, the same answer as QY-02.
    EXPECT_EQ(arrivals(earliest), reach);
    auto plain = metric(earliest);
    // IX-T4: the time-expanded baseline agrees.
    EXPECT_EQ(arrivals("CALL T_TIME_EXPANDED_REACH('T', seeds := " + seeds + ")"), reach);
    // IX-T1: with shortcuts: the same answer in fewer rounds.
    EXPECT_EQ(rows("CALL CREATE_TEMPORAL_SHORTCUTS('T', min_degree := 20, stride := 2) RETURN *"), Rows{"20|2"});
    EXPECT_NE(error("CALL CREATE_TEMPORAL_SHORTCUTS('T', min_degree := 20, stride := 2) RETURN *").find("already"), std::string::npos);
    EXPECT_EQ(arrivals(earliest), reach);
    auto indexed = metric(earliest);
    EXPECT_LT(indexed.first, plain.first);
    EXPECT_EQ(arrivals("CALL T_EARLIEST('T', seeds := " + seeds + ", use_index := false)"), reach);
    // The index is listed, survives in the catalog; dropping it restores the plain rounds.
    EXPECT_EQ(conn->query("CALL SHOW_INDEXES() RETURN *")->getNumRows(), 1u);
    auto& storage = db->impl().storage();
    auto table = storage.beginReadOnly()->catalog().getTable("T").id;
    EXPECT_EQ(storage.shortcutBuilds(), 1u);
    // IX-T2: appends extend the table, which then equals one built from scratch. Times keep ascending.
    auto current = [&] { return storage.beginReadOnly()->temporalShortcuts(table); };
    auto sameAsFresh = [&](const char* when) {
        auto txn = storage.beginReadOnly();
        auto table1 = txn->temporalShortcuts(table);
        auto graph = txn->temporalGraph(table);
        auto fresh = temporal::buildShortcuts(*graph, table1->config());
        auto host = [](const temporal::ShortcutTable& t) {
            std::vector<std::vector<int64_t>> out;
            auto v = t.rows().view();
            for (int c = 0; c < 4; c++) {
                auto values = storage::columnToValues(v.column(c), c < 2 ? LogicalType(TypeID::INT32) : LogicalType(TypeID::INT64));
                std::vector<int64_t> col;
                for (auto& x : values) {
                    col.push_back(c < 2 ? x.get<int32_t>() : x.get<int64_t>());
                }
                out.push_back(std::move(col));
            }
            return out;
        };
        EXPECT_EQ(host(*table1), host(*fresh)) << when;
    };
    int64_t time = edges;
    std::mt19937_64 rng(31);
    for (int batch = 0; batch < 3; batch++) {
        std::string list;
        for (int i = 0; i < 60; i++, time++) {
            auto a = rng() % 50;
            auto b = rng() % static_cast<uint64_t>(vertices);
            list += (list.empty() ? "" : ",") + std::string("{a: ") + std::to_string(a) + ", b: " + std::to_string(b) + ", t: " + std::to_string(time) + "}";
        }
        run("UNWIND [" + list + "] AS e MATCH (x:A {id: e.a}), (y:A {id: e.b}) CREATE (x)-[:T {ts: e.t}]->(y)");
        auto r = current();
        ASSERT_NE(r, nullptr);
        EXPECT_EQ(storage.shortcutBuilds(), 1u);
        EXPECT_EQ(storage.shortcutExtends(), static_cast<uint64_t>(batch + 1));
        sameAsFresh("after an append");
        EXPECT_EQ(arrivals(earliest), arrivals("CALL T_REACH('T', seeds := " + seeds + ")"));
    }
    // Out of time order: rebuilt, still right.
    run("MATCH (x:A {id: 1}), (y:A {id: 2}) CREATE (x)-[:T {ts: 0}]->(y)");
    current();
    EXPECT_EQ(storage.shortcutBuilds(), 2u);
    EXPECT_EQ(arrivals(earliest), arrivals("CALL T_REACH('T', seeds := " + seeds + ")"));
    run("CALL DROP_TEMPORAL_SHORTCUTS('T') RETURN *");
    EXPECT_EQ(current(), nullptr);
    EXPECT_EQ(arrivals(earliest), arrivals("CALL T_REACH('T', seeds := " + seeds + ")"));
}

// IX-T3: the density the cost model picks costs at most 1.2 times the best candidate on other queries.
TEST_F(TStorageE2E, IXT3DensityChoice) {
    const int vertices = 300, edges = 5000;
    hubGraph(*conn, vertices, edges, 77);
    auto seeds = seedList(vertices, edges, 8, 123);
    auto measure = [&](int64_t minDegree, int64_t stride, bool autoPick) {
        if (autoPick) {
            auto r = conn->query("CALL CREATE_TEMPORAL_SHORTCUTS('T') RETURN *");
            EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        } else {
            run("CALL CREATE_TEMPORAL_SHORTCUTS('T', min_degree := " + std::to_string(minDegree) + ", stride := " + std::to_string(stride) + ") RETURN *");
        }
        auto r = conn->query("CALL T_EARLIEST('T', seeds := " + seeds + ") RETURN rounds, relaxations LIMIT 1");
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        auto txn = db->impl().storage().beginReadOnly();
        auto table = txn->temporalShortcuts(txn->catalog().getTable("T").id);
        auto cost = temporal::shortcutCost(r->getValue(0, 0).get<int64_t>(), r->getValue(0, 1).get<int64_t>(), table->numRows());
        db->impl().storage().commit(*txn);
        run("CALL DROP_TEMPORAL_SHORTCUTS('T') RETURN *");
        return cost;
    };
    auto chosen = measure(0, 0, true);
    double best = chosen;
    auto txn = db->impl().storage().beginReadOnly();
    auto graph = txn->temporalGraph(txn->catalog().getTable("T").id);
    auto rowPtr = graph->out.hostRowPtr();
    std::vector<int64_t> degrees;
    for (size_t v = 0; v + 1 < rowPtr.size(); v++) {
        degrees.push_back(rowPtr[v + 1] - rowPtr[v]);
    }
    db->impl().storage().commit(*txn);
    std::sort(degrees.rbegin(), degrees.rend());
    for (double share : {0.0, 0.005, 0.02, 0.1}) {
        auto minDegree = std::max<int64_t>(degrees[static_cast<size_t>(share * static_cast<double>(degrees.size()))], 2);
        for (int stride : {1, 4, 16, 64}) {
            best = std::min(best, measure(minDegree, stride, false));
        }
    }
    EXPECT_LE(chosen, best * 1.2) << "chosen " << chosen << " best " << best;
}

// ST-T7: an idle T-CSR is kept compressed (times as differences, vertices by degree) and decodes bit
// for bit; queries do not notice.
TEST_F(TStorageE2E, STT7CompressedTCsr) {
    const int vertices = 300, edges = 5000;
    hubGraph(*conn, vertices, edges, 51);
    auto& storage = db->impl().storage();
    auto seeds = seedList(vertices, edges, 8, 9);
    auto query = "CALL T_REACH('T', seeds := " + seeds + ") RETURN q, node.id AS v, arrival, hops ORDER BY q, v";
    auto expected = rows(query);
    ASSERT_GT(expected.size(), 8u);
    auto table = storage.beginReadOnly()->catalog().getTable("T").id;
    struct Copy {
        std::vector<int64_t> rowPtr, ts, eid;
        std::vector<int32_t> nbr;
        bool operator==(const Copy&) const = default;
    };
    auto copy = [](const temporal::TemporalCsr& c) { return Copy{c.hostRowPtr(), c.hostTs(), c.hostEid(), c.hostNbr()}; };
    uint64_t plainBytes = 0;
    Copy out, in;
    {
        auto txn = storage.beginReadOnly();
        auto g = txn->temporalGraph(table);
        out = copy(g->out);
        in = copy(g->in);
        plainBytes = txn->temporalGraphBytes(table);
    }
    run("CHECKPOINT");
    {
        auto txn = storage.beginReadOnly();
        EXPECT_LT(txn->temporalGraphBytes(table) * 2, plainBytes) << "at least half";
    }
    EXPECT_EQ(rows(query), expected);
    {
        auto txn = storage.beginReadOnly();
        EXPECT_EQ(txn->temporalGraphBytes(table), plainBytes); // back in use, whole again
        auto g = txn->temporalGraph(table);
        EXPECT_TRUE(copy(g->out) == out);
        EXPECT_TRUE(copy(g->in) == in);
        // Directly: every edge order and time, in both directions.
        auto compressed = storage::compressTemporalCsr(g->out);
        auto back = storage::decompressTemporalCsr(*compressed);
        EXPECT_TRUE(copy(back) == out);
        EXPECT_LT(compressed->bytes() * 2, g->out.deviceBytes());
    }
    // New events on a compressed graph: decoded, extended.
    run("CHECKPOINT");
    auto appends = storage.temporalGraphAppends();
    run("MATCH (x:A {id: 0}), (y:A {id: 1}) CREATE (x)-[:T {ts: 100000}]->(y)");
    EXPECT_EQ(rows("CALL T_REACH('T', seeds := [{v: 0, t0: 99999}]) RETURN count(*)"), Rows{"2"});
    EXPECT_EQ(storage.temporalGraphAppends(), appends + 1);
}

// ---- time tiers: TK-06, TC-03

namespace {

// Bytes of the segments of a table that are on the GPU, per segment.
// Columns of each segment in GPU memory.
std::vector<int> residentColumns(Database& db, const std::string& table) {
    auto txn = db.impl().storage().beginReadOnly();
    auto id = txn->catalog().getTable(table).id;
    std::vector<int> out(txn->numSegments(id), 0);
    for (const auto& c : txn->storageInfo(id)) {
        if (c.onGpu) {
            out[c.segment]++;
        }
    }
    return out;
}

} // namespace

// TK-06: under pressure the newest time partition stays in GPU memory whatever was read last: old
// partitions go first, however recently they were read.
TEST_F(TStorageDiskE2E, TK06TimeTiers) {
    const int64_t segment = int64_t{1} << 14; // two INT64 columns: 256 KiB a segment
    const int64_t n = 4 * segment;
    SystemConfig cfg = config();
    cfg.segmentSizeLog2 = 14;
    cfg.enableCompression = false; // eviction alone: compressed chunks would stay resident
    cfg.gpuCacheLimit = 600 << 10;
    const auto load = [&](const std::string& table, const std::string& extra) {
        conn.reset();
        db.reset();
        std::filesystem::remove_all(dir); // the segment size is fixed when a database is created
        db = std::make_unique<Database>(dir.string(), cfg);
        conn = std::make_unique<Connection>(db.get());
        run("CREATE NODE TABLE " + table + "(id INT64, at INT64, PRIMARY KEY(id)" + extra + ")");
        run("COPY " + table + " FROM (UNWIND range(0, " + std::to_string(n - 1) + ") AS i RETURN i, i AS t)");
        run("CHECKPOINT");
        conn.reset();
        db.reset();
        db = std::make_unique<Database>(dir.string(), cfg); // reads come from the files
        conn = std::make_unique<Connection>(db.get());
    };
    const auto range = [&](const std::string& table, int64_t from, int64_t to) {
        return "MATCH (e:" + table + ") WHERE e.at >= " + std::to_string(from) + " AND e.at < " + std::to_string(to) +
               " RETURN count(*), sum(e.id)";
    };
    // Reading the newest partition, then old ones that would fill the cache.
    const auto reads = [&](const std::string& table) {
        auto expected = rows(range(table, 3 * segment, n));
        EXPECT_EQ(expected[0].substr(0, expected[0].find('|')), std::to_string(segment));
        // The first query on a cold database brings in the segments it needs and no others, planning included.
        EXPECT_EQ(residentColumns(*db, table), (std::vector<int>{0, 0, 0, 2}));
        rows(range(table, 0, segment));
        rows(range(table, segment, 2 * segment));
        return expected;
    };
    load("E", ", EVENT TIME (at)");
    auto& storage = db->impl().storage();
    auto expected = reads("E");
    // Room for four columns: which old ones stay is up to the cost of bringing them back, but the
    // newest partition is not among those that go.
    auto columns = residentColumns(*db, "E");
    EXPECT_EQ(columns[3], 2) << "the newest partition was evicted by a read of old ones";
    EXPECT_EQ(std::accumulate(columns.begin(), columns.end(), 0), 4);
    auto missesBefore = storage.bufferManager().stats().misses;
    auto hitsBefore = storage.bufferManager().stats().hits;
    EXPECT_EQ(rows(range("E", 3 * segment, n)), expected);
    auto stats = storage.bufferManager().stats();
    EXPECT_EQ(stats.misses, missesBefore) << "a read of recent data found it resident";
    EXPECT_GT(stats.hits, hitsBefore);
    // Old data is still there, only slower.
    EXPECT_EQ(rows(range("E", 0, segment)), Rows{std::to_string(segment) + "|" + std::to_string(segment * (segment - 1) / 2)});
    // New events move the boundary: the new newest partition is the hot one.
    run("COPY E FROM (UNWIND range(" + std::to_string(n) + ", " + std::to_string(n + segment - 1) + ") AS i RETURN i, i AS t)");
    rows(range("E", n, n + segment));
    rows(range("E", 0, segment));
    rows(range("E", segment, 2 * segment));
    columns = residentColumns(*db, "E");
    ASSERT_EQ(columns.size(), 5u);
    EXPECT_EQ(columns[4], 2);
    EXPECT_LT(columns[3], 2) << "the old newest is an old partition now: reads of old ones push it out";
    EXPECT_EQ(std::accumulate(columns.begin(), columns.end(), 0), 4);
    // A cache with room for one segment, through the setting: reads stay whole.
    run("CALL gpu_memory_limit = " + std::to_string(300 << 10));
    EXPECT_EQ(rows(range("E", 0, segment)), Rows{std::to_string(segment) + "|" + std::to_string(segment * (segment - 1) / 2)});
    EXPECT_EQ(rows(range("E", n, n + segment)),
        Rows{std::to_string(segment) + "|" + std::to_string(segment * n + segment * (segment - 1) / 2)});
}

// TK-05: ordered times compress as differences in the GPU cache, NULL ends as a sentinel; bit for bit.
TEST_F(TStorageDiskE2E, TK05TimeDeltaEncoding) {
    SystemConfig cfg = config();
    cfg.segmentSizeLog2 = 14;
    cfg.gpuCacheLimit = 1 << 20; // pressure: chunks go compressed
    conn.reset();
    db.reset();
    std::filesystem::remove_all(dir); // the segment size is fixed when a database is created
    db = std::make_unique<Database>(dir.string(), cfg);
    conn = std::make_unique<Connection>(db.get());
    const int64_t n = int64_t{1} << 16;
    // A wide time range (a frame of reference would need about 40 bits) in small ascending steps; a
    // valid-to that is NULL (+infinity) on one row in eight.
    run("CREATE NODE TABLE V(id INT64, vf TIMESTAMP, vt TIMESTAMP, w INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("COPY V FROM (UNWIND range(0, " + std::to_string(n - 1) + ") AS i RETURN i, "
        "to_timestamp(1000000000 + i * 8), CASE WHEN i % 8 = 0 THEN NULL ELSE to_timestamp(1000000000 + i * 8 + 3) END, i % 3)");
    auto checksum = [&] {
        return rows("MATCH (v:V) RETURN count(*), count(v.vt), sum(v.id), min(v.vf), max(v.vf), max(v.vt)");
    };
    auto expected = checksum();
    auto atTime = rows("MATCH (v:V) AT VALID TIME to_timestamp(1000000800) RETURN v.id ORDER BY v.id");
    run("CHECKPOINT");
    conn.reset();
    db.reset();
    db = std::make_unique<Database>(dir.string(), cfg);
    conn = std::make_unique<Connection>(db.get());
    EXPECT_EQ(checksum(), expected);
    EXPECT_EQ(checksum(), expected); // again, with chunks compressed under pressure
    auto encodings = rows("CALL storage_info('V') WHERE column_name = 'vf' AND compression = 'DELTA' RETURN count(*)");
    EXPECT_NE(encodings, Rows{"0"}) << "the time column stays compressed as differences";
    EXPECT_EQ(rows("MATCH (v:V) AT VALID TIME to_timestamp(1000000800) RETURN v.id ORDER BY v.id"), atTime);
    // Bit for bit, on the codec itself: extremes, NULL runs, descending steps, short types.
    auto roundTrip = [&](const std::vector<Value>& values, const LogicalType& type) {
        auto column = storage::valuesToColumn(values, type);
        auto encoded = storage::encodeTimeDelta(column->view());
        ASSERT_NE(encoded, nullptr);
        auto decoded = storage::decodeTimeDelta(*encoded);
        EXPECT_EQ(storage::columnToValues(decoded->view(), type), values);
        EXPECT_EQ(decoded->null_count(), column->null_count());
        // And through the cache's own entry point.
        auto packed = storage::compressColumn(column->view());
        if (packed) {
            auto back = storage::decompressColumn(*packed);
            EXPECT_EQ(storage::columnToValues(back->view(), type), values);
        }
    };
    const LogicalType ts(TypeID::TIMESTAMP);
    std::vector<Value> values;
    std::mt19937_64 rng(3);
    int64_t t = -1000000;
    for (int i = 0; i < 2000; i++) {
        t += static_cast<int64_t>(rng() % 100);
        values.push_back(i % 11 == 0 ? Value::null(ts) : Value::fixed(ts, t));
    }
    values[0] = Value::null(ts);
    values[1] = Value::null(ts);
    values[5] = Value::fixed(ts, INT64_MIN);
    values[6] = Value::fixed(ts, INT64_MAX);
    values[7] = Value::fixed(ts, INT64_MIN);
    roundTrip(values, ts);
    const LogicalType date(TypeID::DATE);
    std::vector<Value> dates;
    for (int i = 0; i < 1000; i++) {
        dates.push_back(i % 7 == 3 ? Value::null(date) : Value::fixed(date, static_cast<int32_t>(20000 - i)));
    }
    roundTrip(dates, date);
    std::vector<Value> ints;
    for (int i = 0; i < 1000; i++) {
        ints.push_back(Value(int64_t{1} << 50) );
    }
    roundTrip(ints, LogicalType(TypeID::INT64));
    roundTrip(std::vector<Value>(300, Value::null(ts)), ts);
}

// TC-03: only the last gpuWindow of event time stays on the GPU; older segments leave after each batch
// and stay queryable.
TEST_F(TStorageDiskE2E, TC03SlidingRetention) {
    run("CREATE NODE TABLE Ev(id INT64, at INT64, PRIMARY KEY(id), EVENT TIME (at))");
    EventStreamOptions options;
    options.gpuWindow = SEGMENT + 10;
    auto stream = openEventStream(*conn, "Ev", options);
    for (int64_t b = 0; b < 3; b++) {
        auto first = b * SEGMENT;
        auto batch = conn->query("UNWIND range(" + std::to_string(first) + ", " + std::to_string(first + SEGMENT - 1) + ") AS i RETURN i, i AS t");
        ASSERT_TRUE(batch->isSuccess());
        auto table = batch->releaseDeviceTable();
        EXPECT_EQ(stream->append(table->view()).accepted, static_cast<uint64_t>(SEGMENT));
    }
    // Window: the last 2^20 + 10 times: segment 2 and a little of segment 1. Segment 0 is out.
    auto resident = residentColumns(*db, "Ev");
    ASSERT_EQ(resident.size(), 3u);
    EXPECT_FALSE(resident[0]);
    EXPECT_TRUE(resident[1]);
    EXPECT_TRUE(resident[2]);
    // Reading it brings it back for the query; the answers are whole.
    EXPECT_EQ(rows("MATCH (e:Ev) WHERE e.at < 100 RETURN count(*), min(e.id), max(e.id)"), Rows{"100|0|99"});
    EXPECT_EQ(rows("MATCH (e:Ev) RETURN count(*)"), Rows{std::to_string(3 * SEGMENT)});
    // The next batch moves the window past segment 1.
    auto first = 3 * SEGMENT;
    auto batch = conn->query("UNWIND range(" + std::to_string(first) + ", " + std::to_string(first + SEGMENT - 1) + ") AS i RETURN i, i AS t");
    auto table = batch->releaseDeviceTable();
    stream->append(table->view());
    // NEW-7: this commit passes checkpointWalBytes, so a checkpoint runs on the background thread (KERN-B9).
    // It writes segments 0 and 1 (files, exact statistics) and must not leave them on the GPU, also when it
    // held one while the stream evicted.
    ASSERT_TRUE(db->impl().storage().waitForAutoCheckpoint(std::chrono::seconds(60)));
    EXPECT_GE(db->impl().storage().autoCheckpointStats().runs, 1u);
    resident = residentColumns(*db, "Ev");
    EXPECT_FALSE(resident[0]);
    EXPECT_FALSE(resident[1]);
    EXPECT_TRUE(resident[3]);
    // They survive a reopen.
    stream.reset();
    open(dir.string());
    EXPECT_EQ(rows("MATCH (e:Ev) RETURN count(*)"), Rows{std::to_string(4 * SEGMENT)});
}

// TD-13: EXPORT DATABASE with time as ordinary columns: the reference system imports it and answers
// like the temporal database.
TEST_F(TStorageE2E, TD13PlainExportReadByReference) {
    const std::string shellPath = [] {
        const char* e = std::getenv("GG_KUZU_SHELL");
        return e ? std::string(e) : refcorpus::kuzuShell();
    }();
    run("CREATE SEQUENCE S START 5 INCREMENT 2");
    run("RETURN nextval('S')");
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    run("CREATE NODE TABLE Holder(name STRING, born TIMESTAMP, died TIMESTAMP, PRIMARY KEY(name), VALID TIME (born, died))");
    run("CREATE NODE TABLE Audit(id INT64, note STRING, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run("CREATE REL TABLE Transfer(FROM Account TO Account, ts INT64, EVENT TIME (ts))");
    run("CREATE REL TABLE Owns(FROM Holder TO Account, f INT64, t INT64, VALID TIME (f, t))");
    for (int id = 1; id <= 3; id++) {
        run("CREATE (:Account {id: " + std::to_string(id) + ", balance: 0}) VALID FROM 0");
    }
    run("MATCH (a:Account {id: 1}) SET a.balance = 1 FOR PORTION OF VALID TIME FROM 10 TO NULL");
    run("MATCH (a:Account {id: 2}) SET a.balance = 7 FOR PORTION OF VALID TIME FROM 4 TO 20");
    auto transfer = [&](int a, int b, int t) {
        run("MATCH (x:Account {id: " + std::to_string(a) + "}), (y:Account {id: " + std::to_string(b) + "}) CREATE (x)-[:Transfer {ts: " +
            std::to_string(t) + "}]->(y)");
    };
    transfer(1, 2, 5);
    transfer(2, 3, 12);
    transfer(1, 3, 15);
    run("CREATE (:Holder {name: 'ann', born: timestamp('2020-01-01 00:00:00'), died: NULL})");
    run("CREATE (:Holder {name: 'bob', born: timestamp('2021-06-01 12:30:00'), died: timestamp('2022-01-01 00:00:00')})");
    run("MATCH (h:Holder {name: 'ann'}), (a:Account {id: 3}) CREATE (h)-[:Owns {f: 1, t: 9}]->(a)");
    run("CREATE (:Audit {id: 1, note: 'first'})");
    run("CREATE (:Audit {id: 2, note: 'second'})");
    run("MATCH (x:Audit {id: 2}) SET x.note = 'changed'");
    // The same question to both systems: time clauses here, the same conditions on columns there.
    const std::vector<std::pair<std::string, std::string>> questions = {
        {"MATCH (a:Account) RETURN a.id, a.balance, a.vf, a.vt ORDER BY a.id, a.vf", ""},
        {"MATCH (a:Account) AT VALID TIME 7 RETURN a.id, a.balance ORDER BY a.id",
            "MATCH (a:Account) WHERE (a.vf IS NULL OR a.vf <= 7) AND (a.vt IS NULL OR 7 < a.vt) RETURN a.id, a.balance ORDER BY a.id"},
        {"MATCH (a:Account)-[t:Transfer]->(b:Account) RETURN a.id, a.vf, b.id, b.vf, t.ts ORDER BY t.ts", ""},
        {"MATCH (h:Holder) RETURN h.name, h.born, h.died ORDER BY h.name", ""},
        {"MATCH (h:Holder)-[o:Owns]->(a:Account) RETURN h.name, a.id, a.vf, o.f, o.t ORDER BY a.vf", ""},
        {"MATCH (x:Audit) RETURN x.id, x.note, TX_FROM(x), TX_TO(x) ORDER BY x.id",
            "MATCH (x:Audit) RETURN x.id, x.note, x.tx_from, x.tx_to ORDER BY x.id"},
    };
    std::vector<check::ResultTable> ours;
    for (const auto& [here, there] : questions) {
        auto r = conn->query(here);
        ASSERT_TRUE(r->isSuccess()) << here << "\n" << r->getErrorMessage();
        ours.push_back(check::toResultTable(*r));
    }
    ASSERT_EQ(ours[0].rows.size(), 6u); // account 1 in two versions, 2 in three, 3 in one
    const auto base = std::filesystem::temp_directory_path() / ("creekdb_td13_" + std::to_string(getpid()));
    std::filesystem::remove_all(base);
    std::filesystem::create_directories(base / "scratch");
    for (const std::string format : {"parquet", "csv"}) {
        const auto directory = (base / format).string();
        run("EXPORT DATABASE '" + directory + "' (TEMPORAL='plain', format='" + format + "'" +
            (format == "csv" ? ", header=true" : "") + ")");
        std::ifstream in(directory + "/schema.cypher");
        const std::string schema((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (const char* clause : {"WITHOUT OVERLAPS", "EVENT TIME", "VALID TIME", "SYSTEM VERSIONING"}) {
            EXPECT_EQ(schema.find(clause), std::string::npos) << schema;
        }
        if (!std::filesystem::exists(shellPath)) {
            GTEST_SKIP() << "the reference shell is not available";
        }
        check::KuzuShell shell(shellPath, (base / "scratch").string());
        std::vector<std::string> statements{"IMPORT DATABASE '" + directory + "'"};
        for (const auto& [here, there] : questions) {
            statements.push_back(there.empty() ? here : there);
        }
        statements.push_back("RETURN nextval('S')"); // goes on from where the sequence stood: 5, then 7
        auto reference = shell.run("", statements, 120);
        ASSERT_TRUE(reference.problem.empty()) << reference.problem << "\n" << reference.rawOutput;
        ASSERT_EQ(reference.results.size(), statements.size()) << reference.rawOutput;
        ASSERT_TRUE(reference.results[0].ok) << reference.results[0].errorMessage << "\n" << schema;
        check::CompareOptions ordered;
        ordered.ordered = true;
        for (size_t i = 0; i < questions.size(); i++) {
            const auto& answer = reference.results[i + 1];
            ASSERT_TRUE(answer.ok) << statements[i + 1] << "\n" << answer.errorMessage;
            auto compared = check::compareRows(ours[i].rows, answer.rows, ordered, "creekdb", "reference");
            EXPECT_TRUE(compared.equal) << format << ": " << statements[i + 1] << "\n" << compared.diff;
        }
        ASSERT_EQ(reference.results.back().rows.size(), 1u);
        EXPECT_EQ(check::renderRow(reference.results.back().rows[0]), "7");
    }
    // Imported into a database of ours they are plain tables, with the same answers.
    const auto again = base / "again";
    Database second(again.string(), config());
    Connection c(&second);
    auto import = c.query("IMPORT DATABASE '" + (base / "parquet").string() + "'");
    ASSERT_TRUE(import->isSuccess()) << import->getErrorMessage();
    auto plain = c.query("MATCH (a:Account) WHERE (a.vf IS NULL OR a.vf <= 7) AND (a.vt IS NULL OR 7 < a.vt) RETURN a.id, a.balance ORDER BY a.id");
    ASSERT_TRUE(plain->isSuccess()) << plain->getErrorMessage();
    check::CompareOptions ordered;
    ordered.ordered = true;
    EXPECT_TRUE(check::compareRows(ours[1].rows, check::toResultTable(*plain).rows, ordered).equal);
    auto rejected = conn->query("EXPORT DATABASE '" + (base / "bad").string() + "' (TEMPORAL='odd')");
    EXPECT_FALSE(rejected->isSuccess());
    std::filesystem::remove_all(base);
}

// TD-04, TD-05: the versions of a key are one vertex to temporal paths, whichever version an event
// attached to.
TEST_F(TStorageE2E, TD04KeyIsOneVertexOnPaths) {
    run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
        "VALID TIME (vf, vt))");
    run("CREATE REL TABLE Transfer(FROM Account TO Account, ts INT64, EVENT TIME (ts))");
    for (int id = 1; id <= 4; id++) {
        run("CREATE (:Account {id: " + std::to_string(id) + ", balance: 0}) VALID FROM 0");
    }
    // Account 1 in two versions, split at 10, and the same for 2.
    run("MATCH (a:Account {id: 1}) SET a.balance = 1 FOR PORTION OF VALID TIME FROM 10 TO NULL");
    run("MATCH (a:Account {id: 2}) SET a.balance = 1 FOR PORTION OF VALID TIME FROM 10 TO NULL");
    auto transfer = [&](int a, int b, int t) {
        run("MATCH (x:Account {id: " + std::to_string(a) + "}), (y:Account {id: " + std::to_string(b) + "}) AT VALID TIME " +
            std::to_string(t) + " CREATE (x)-[:Transfer {ts: " + std::to_string(t) + "}]->(y)");
    };
    // Each event attaches to the versions holding its time, on both ends.
    transfer(1, 2, 5);
    transfer(2, 3, 12);
    transfer(1, 4, 15);
    EXPECT_EQ(rows("MATCH (:Account)-[t:Transfer]->(:Account) RETURN count(*)"), Rows{"3"});
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 1, t0: 0}]) RETURN node.id AS v, arrival ORDER BY v"),
        (Rows{"1|0", "2|5", "3|12", "4|15"}));
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 2, t0: 0}]) RETURN node.id AS v, arrival ORDER BY v"),
        (Rows{"2|0", "3|12"}));
    EXPECT_EQ(rows("CALL T_EARLIEST('Transfer', seeds := [{v: 1, t0: 0}]) RETURN node.id AS v, arrival ORDER BY v"),
        (Rows{"1|0", "2|5", "3|12", "4|15"}));
    // A temporal path from a key, whichever version the MATCH starts from: one row per start version.
    EXPECT_EQ(rows("MATCH (a:Account {id: 1})-[e:Transfer* TEMPORAL EARLIEST FROM 0 1..3]->(b:Account) RETURN a.vf, b.id, ARRIVAL(e) ORDER BY a.vf, b.id"),
        (Rows{"0|2|5", "0|3|12", "0|4|15", "10|2|5", "10|3|12", "10|4|15"}));
}
