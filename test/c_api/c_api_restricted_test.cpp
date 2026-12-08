// Restricted connections (creekdb_connection_set_restricted, main/restricted.h): only read-only queries
// over the database run; files, network, extensions, ATTACH, settings, writes and side-effect
// functions are refused before binding.
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <unistd.h>
#include <vector>

#include "creekdb/creekdb.h"
#include "creekdb/creekdb_c.h"

namespace {

namespace fs = std::filesystem;

class RestrictedTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        creekdb_system_config config = creekdb_default_system_config();
        config.gpu_memory_limit = uint64_t{1} << 30;
        char* error = nullptr;
        ASSERT_EQ(creekdb_database_open(nullptr, &config, &db_, &error), CREEKDB_SUCCESS);
        ASSERT_EQ(creekdb_connection_open(db_, &admin_), CREEKDB_SUCCESS);
        for (const char* q : {"CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING)",
                 "CREATE REL TABLE Knows(FROM Person TO Person)",
                 "CREATE (:Person {id: 1, name: 'a'}), (:Person {id: 2, name: 'b'}), (:Person {id: 3, name: 'c'})",
                 "MATCH (a:Person {id: 1}), (b:Person {id: 2}) CREATE (a)-[:Knows]->(b)",
                 "MATCH (a:Person {id: 2}), (b:Person {id: 3}) CREATE (a)-[:Knows]->(b)",
                 "CREATE SEQUENCE s", "CREATE MACRO plusone(x) AS x + 1",
                 "CREATE MACRO drawseq(x) AS nextval('s') + x", "CREATE MACRO indirect(x) AS drawseq(x)",
                 "LOAD llm"}) {
            creekdb_query_result* r = nullptr;
            ASSERT_EQ(creekdb_connection_query(admin_, q, &r), CREEKDB_SUCCESS) << q;
            creekdb_query_result_destroy(r);
        }
        char tmpl[] = "/tmp/creekdb_restricted.XXXXXX";
        ASSERT_NE(mkdtemp(tmpl), nullptr);
        dir_ = tmpl;
        std::ofstream(dir_ / "people.csv") << "id,name\n7,x\n";
        // A projected graph made before the switch: algorithms over it stay allowed.
        ASSERT_EQ(creekdb_connection_open(db_, &conn_), CREEKDB_SUCCESS);
        creekdb_query_result* r = nullptr;
        ASSERT_EQ(creekdb_connection_query(conn_, "CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])", &r), CREEKDB_SUCCESS);
        creekdb_query_result_destroy(r);
        ASSERT_FALSE(creekdb_connection_is_restricted(conn_));
        ASSERT_EQ(creekdb_connection_set_restricted(conn_), CREEKDB_SUCCESS);
    }
    static void TearDownTestSuite() {
        creekdb_connection_close(conn_);
        creekdb_connection_close(admin_);
        creekdb_database_close(db_);
        std::error_code ec;
        if (!dir_.empty() && dir_.string().rfind("/tmp/creekdb_restricted.", 0) == 0) {
            fs::remove_all(dir_, ec);
        }
    }

    // The error of a statement on the restricted connection ("" when it succeeded).
    static std::string error(const std::string& q, creekdb_connection* c = nullptr) {
        creekdb_query_result* r = nullptr;
        const creekdb_state state = creekdb_connection_query(c ? c : conn_, q.c_str(), &r);
        std::string message;
        if (state != CREEKDB_SUCCESS) {
            // The first statement that failed (a later one of several).
            creekdb_query_result* cur = r;
            std::vector<creekdb_query_result*> owned;
            while (cur && creekdb_query_result_is_success(cur) && creekdb_query_result_has_next_query_result(cur)) {
                creekdb_query_result* next = nullptr;
                if (creekdb_query_result_get_next_query_result(cur, &next) != CREEKDB_SUCCESS) break;
                owned.push_back(next);
                cur = next;
            }
            char* m = cur ? creekdb_query_result_get_error_message(cur) : nullptr;
            message = m ? m : creekdb_get_last_error();
            creekdb_free(m);
            for (auto* o : owned) creekdb_query_result_destroy(o);
            if (message.empty()) message = "failed";
        }
        creekdb_query_result_destroy(r);
        return message;
    }
    static void refused(const std::string& q) {
        const auto e = error(q);
        EXPECT_NE(e.find("Restricted connection"), std::string::npos) << q << " -> " << (e.empty() ? "succeeded" : e);
    }

    static creekdb_database* db_;
    static creekdb_connection* admin_;
    static creekdb_connection* conn_;
    static fs::path dir_;
};

creekdb_database* RestrictedTest::db_ = nullptr;
creekdb_connection* RestrictedTest::admin_ = nullptr;
creekdb_connection* RestrictedTest::conn_ = nullptr;
fs::path RestrictedTest::dir_;

TEST_F(RestrictedTest, ReadOnlyQueriesRun) {
    EXPECT_TRUE(creekdb_connection_is_restricted(conn_));
    EXPECT_FALSE(creekdb_connection_is_restricted(admin_));
    EXPECT_EQ(error("MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.name, b.name ORDER BY a.name"), "");
    EXPECT_EQ(error("MATCH (p:Person) WHERE p.name STARTS WITH 'a' RETURN count(*), upper(p.name)"), "");
    EXPECT_EQ(error("UNWIND range(1, 3) AS x WITH x WHERE x > 1 RETURN plusone(x)"), "");
    EXPECT_EQ(error("MATCH (p:Person) RETURN p.name AS name UNION ALL MATCH (p:Person) RETURN p.name AS name"), "");
    EXPECT_EQ(error("MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:Knows]->() } RETURN p.id"), "");
    EXPECT_EQ(error("CALL SHOW_TABLES() RETURN *"), "");
    EXPECT_EQ(error("CALL PAGE_RANK('G') RETURN node.id, rank"), "");
    EXPECT_EQ(error("MATCH (p:Person) RETURN {n: p.name} AS m, 'CREATE (x) COPY LOAD' AS s"), ""); // strings are not clauses
}

TEST_F(RestrictedTest, WritesAndDdlRefused) {
    for (const char* q : {"CREATE (:Person {id: 9})", "MERGE (:Person {id: 9})",
             "MATCH (p:Person {id: 1}) SET p.name = 'z'", "MATCH (p:Person {id: 3}) DETACH DELETE p",
             "MATCH (p:Person {id: 1}) REMOVE p.name", "CREATE NODE TABLE T(id INT64 PRIMARY KEY)",
             "DROP TABLE Knows", "ALTER TABLE Person ADD x INT64", "CREATE MACRO m2(x) AS x",
             "CALL { CREATE (:Person {id: 10}) } RETURN 1", "BEGIN TRANSACTION", "CHECKPOINT",
             "EXPLAIN CREATE (:Person {id: 9})", "PROFILE MATCH (p:Person {id: 1}) SET p.name = 'z'",
             "EXPLAIN LOAD FROM 'x.csv' RETURN *", "PROFILE COPY Person FROM 'x.csv'",
             "CALL SHOW_WARNINGS() RETURN *", "CALL QUERY_HISTORY() RETURN *",
             "CALL threads = 2", "CALL timeout = 0", "RETURN nextval('s')", "RETURN drawseq(1)", "RETURN indirect(1)",
             "RETURN setseed(0.5)", "CALL PROJECT_GRAPH('H', ['Person'], ['Knows'])",
             "CALL DROP_PROJECTED_GRAPH('G')", "CALL CURRENT_SETTING('threads') RETURN *",
             "CALL CLEAR_WARNINGS()", "CALL CREATE_FTS_INDEX('Person', 'ix', ['name'])"}) {
        refused(q);
    }
    // A second statement that writes stops at that statement.
    refused("MATCH (p:Person) RETURN count(*); CREATE (:Person {id: 11})");
    EXPECT_EQ(error("MATCH (p:Person) WHERE p.id >= 9 RETURN p", admin_), "");
    creekdb_query_result* r = nullptr;
    ASSERT_EQ(creekdb_connection_query(admin_, "MATCH (p:Person) RETURN count(*)", &r), CREEKDB_SUCCESS);
    creekdb_value* v = nullptr;
    ASSERT_EQ(creekdb_query_result_get_value(r, 0, 0, &v), CREEKDB_SUCCESS);
    int64_t n = 0;
    creekdb_value_get_int64(v, &n);
    EXPECT_EQ(n, 3);
    creekdb_value_destroy(v);
    creekdb_query_result_destroy(r);
}

TEST_F(RestrictedTest, FilesNetworkExtensionsAttachRefused) {
    const auto out = (dir_ / "out.csv").string();
    const auto in = (dir_ / "people.csv").string();
    refused("COPY (MATCH (p:Person) RETURN p.name) TO '" + out + "'");
    refused("COPY (MATCH (p:Person) RETURN p.name) TO 'restricted_relative_out.csv'");
    refused("COPY Person FROM '" + in + "'");
    refused("LOAD FROM '" + in + "' RETURN *");
    refused("LOAD WITH HEADERS (id INT64, name STRING) FROM '" + in + "' RETURN *");
    refused("EXPORT DATABASE '" + (dir_ / "export").string() + "'");
    refused("IMPORT DATABASE '" + (dir_ / "export").string() + "'");
    refused("LOAD EXTENSION '" + (dir_ / "evil.so").string() + "'");
    refused("INSTALL httpfs");
    refused("LOAD httpfs");
    refused("LOAD FROM 'http://127.0.0.1:1/x.csv' RETURN *");
    refused("ATTACH '" + (dir_ / "other").string() + "' AS o (dbtype creekdb)");
    refused("ATTACH 'host=/tmp dbname=postgres' AS p (dbtype postgres)");
    refused("DETACH o");
    refused("USE o");
    refused("CALL SQL_QUERY('p', 'SELECT 1') RETURN *");
    refused("RETURN create_embedding('hello')");
    refused("CALL READ_NPY('" + in + "') RETURN *");
    EXPECT_FALSE(fs::exists(out));
    EXPECT_FALSE(fs::exists("restricted_relative_out.csv"));
    EXPECT_FALSE(fs::exists(dir_ / "export"));
}

TEST_F(RestrictedTest, PreparedStatementsChecked) {
    creekdb_prepared_statement* s = nullptr;
    EXPECT_EQ(creekdb_connection_prepare(conn_, "CREATE (:Person {id: $id})", &s), CREEKDB_ERROR);
    char* m = creekdb_prepared_statement_get_error_message(s);
    EXPECT_NE(std::string(m ? m : "").find("Restricted connection"), std::string::npos);
    creekdb_free(m);
    creekdb_prepared_statement_destroy(s);
    s = nullptr;
    const std::string load = "LOAD FROM '" + (dir_ / "people.csv").string() + "' RETURN *";
    EXPECT_EQ(creekdb_connection_prepare(conn_, load.c_str(), &s), CREEKDB_ERROR);
    creekdb_prepared_statement_destroy(s);
    s = nullptr;
    ASSERT_EQ(creekdb_connection_prepare(conn_, "MATCH (p:Person) WHERE p.id = $id RETURN p.name", &s), CREEKDB_SUCCESS);
    creekdb_prepared_statement_bind_int64(s, "id", 2);
    creekdb_query_result* r = nullptr;
    EXPECT_EQ(creekdb_connection_execute(conn_, s, &r), CREEKDB_SUCCESS);
    creekdb_query_result_destroy(r);
    creekdb_prepared_statement_destroy(s);
}

// Review 2026-12-07: forbidden words are refused where a clause or statement starts, not as names.
TEST_F(RestrictedTest, KeywordsAsNamesAndExplain) {
    for (const char* q : {"MATCH (p:Person) RETURN p.name AS use", "WITH 1 AS set RETURN set",
             "UNWIND [1, 2] AS load RETURN load", "MATCH (delete:Person) RETURN delete.name",
             "MATCH (p:Person) WITH p AS remove RETURN remove.id", "WITH 2 AS copy, 3 AS drop RETURN copy + drop",
             "RETURN size(MERGE(PERIOD(1, 3), PERIOD(5, 6)))", "RETURN size(merge(PERIOD(1, 3), PERIOD(2, 6)))",
             "MATCH (p:Person) RETURN {use: 1, set: p.id} AS m", "WITH 1 AS detach, 2 AS foreach RETURN detach",
             "EXPLAIN MATCH (p:Person) RETURN p", "PROFILE MATCH (p:Person) RETURN p.name",
             "EXPLAIN LOGICAL MATCH (a:Person)-[:Knows]->(b) RETURN count(*)",
             "CALL SHOW_SEQUENCES() RETURN *", "CALL SHOW_MACROS() RETURN *", "CALL SHOW_TEMPORAL_TABLES() RETURN *",
             "CALL STATS_INFO('Person') RETURN *", "CALL STORAGE_INFO('Person') RETURN *"}) {
        EXPECT_EQ(error(q), "") << q;
    }
    // The evasion forms stay refused.
    for (const char* q : {"/*x*/CREATE (:Person {id: 20})", "MATCH (p:Person) /* */ SET p.name = 'q'",
             "cReAtE (:Person {id: 21})", "MATCH (p:Person {id: 1}) MeRgE (p)-[:Knows]->(p)",
             "MATCH (p:Person) WHERE EXISTS { MATCH (p) CREATE (:Person {id: 22}) } RETURN p",
             "MATCH (p:Person) RETURN COUNT { MATCH (p) SET p.name = 'w' RETURN p }",
             "MATCH (p:Person) CALL { WITH p DETACH DELETE p } RETURN 1",
             "UNWIND [1] AS x FOREACH (y IN [1] | CREATE (:Person {id: 23}))",
             "LOAD FROM 'x.csv' RETURN *", "lOaD FROM 'x.csv' RETURN *", "`CREATE` (:Person {id: 24})",
             "EXPLAIN EXPLAIN CREATE (:Person {id: 25})"}) {
        const auto e = error(q);
        EXPECT_FALSE(e.empty()) << q << " succeeded";
    }
}

// Review 2026-12-07: a qualified name is not judged by its last part.
TEST_F(RestrictedTest, QualifiedFunctionNamesRefused) {
    const auto in = (dir_ / "people.csv").string();
    refused("CALL a.read_npy('" + in + "') RETURN *");
    refused("CALL a.show_tables() RETURN *");
    refused("RETURN a.upper('x')");
    refused("RETURN `a.upper`('x')");
    refused("CALL `x.read_npy`('" + in + "') RETURN *");
}

// The C++ API: prepared statements, session resets, transactions and the batch window.
class RestrictedCppTest : public ::testing::Test {
protected:
    void SetUp() override {
        creekdb::SystemConfig config;
        config.gpuMemoryLimit = uint64_t{512} << 20;
        db_ = std::make_unique<creekdb::Database>(":memory:", config);
        creekdb::Connection admin(db_.get());
        ASSERT_TRUE(admin.query("CREATE NODE TABLE P(id INT64 PRIMARY KEY)")->isSuccess());
        ASSERT_TRUE(admin.query("CREATE (:P {id: 1}), (:P {id: 2})")->isSuccess());
        char tmpl[] = "/tmp/creekdb_restricted.XXXXXX";
        ASSERT_NE(mkdtemp(tmpl), nullptr);
        dir_ = tmpl;
        std::ofstream(dir_ / "f.csv") << "a\n7\n";
    }
    void TearDown() override {
        std::error_code ec;
        if (!dir_.empty() && dir_.string().rfind("/tmp/creekdb_restricted.", 0) == 0) {
            fs::remove_all(dir_, ec);
        }
    }
    static bool refusedResult(const creekdb::QueryResult& r) {
        return !r.isSuccess() && r.getErrorMessage().find("Restricted connection") != std::string::npos;
    }
    std::unique_ptr<creekdb::Database> db_;
    fs::path dir_;
};

TEST_F(RestrictedCppTest, PreparedBeforeSwitchCheckedAtExecute) {
    creekdb::Connection c(db_.get());
    auto create = c.prepare("CREATE (:P {id: 9})");
    auto load = c.prepare("LOAD FROM '" + (dir_ / "f.csv").string() + "' RETURN *");
    auto read = c.prepare("MATCH (p:P) RETURN count(*)");
    ASSERT_TRUE(create->isSuccess());
    ASSERT_TRUE(load->isSuccess());
    c.setRestricted();
    EXPECT_TRUE(refusedResult(*c.execute(create.get())));
    EXPECT_TRUE(refusedResult(*c.execute(load.get())));
    EXPECT_TRUE(refusedResult(*c.executeBatch(load.get(), {{}, {}})));
    EXPECT_TRUE(c.execute(read.get())->isSuccess());
    creekdb::Connection admin(db_.get());
    EXPECT_EQ(admin.query("MATCH (p:P) RETURN count(*)")->getValue(0, 0).toString(), "2");
}

TEST_F(RestrictedCppTest, NotInsideExplicitTransaction) {
    creekdb::Connection c(db_.get());
    ASSERT_TRUE(c.query("BEGIN TRANSACTION")->isSuccess());
    try {
        c.setRestricted();
        ADD_FAILURE() << "setRestricted inside a transaction succeeded";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("explicit transaction"), std::string::npos) << e.what();
    }
    EXPECT_FALSE(c.isRestricted());
    ASSERT_TRUE(c.query("ROLLBACK")->isSuccess());
    c.setRestricted();
    EXPECT_TRUE(c.isRestricted());
}

TEST_F(RestrictedTest, SetRestrictedInsideTransactionFails) {
    creekdb_connection* c = nullptr;
    ASSERT_EQ(creekdb_connection_open(db_, &c), CREEKDB_SUCCESS);
    EXPECT_EQ(error("BEGIN TRANSACTION", c), "");
    EXPECT_EQ(creekdb_connection_set_restricted(c), CREEKDB_ERROR);
    EXPECT_NE(std::string(creekdb_get_last_error()).find("explicit transaction"), std::string::npos);
    EXPECT_FALSE(creekdb_connection_is_restricted(c));
    EXPECT_EQ(error("ROLLBACK", c), "");
    EXPECT_EQ(creekdb_connection_set_restricted(c), CREEKDB_SUCCESS);
    creekdb_connection_close(c);
}

TEST_F(RestrictedCppTest, SessionResetKeepsRestriction) {
    creekdb::ConnectionPool pool(db_.get(), 1);
    {
        auto lease = pool.acquire();
        lease->setRestricted();
    }
    auto lease = pool.acquire();
    EXPECT_TRUE(lease->isRestricted());
    EXPECT_TRUE(refusedResult(*lease->query("CREATE (:P {id: 10})")));
}

TEST_F(RestrictedCppTest, BatchWindowSeparatesRestricted) {
    creekdb::Connection open(db_.get());
    creekdb::Connection restricted(db_.get());
    const std::string text = "LOAD FROM '" + (dir_ / "f.csv").string() + "' RETURN *";
    for (auto* c : {&open, &restricted}) {
        ASSERT_TRUE(c->query("CALL gpu_batch_window_ms = 300")->isSuccess());
    }
    auto a = open.prepare(text);
    auto b = restricted.prepare(text); // before the switch: checked again when it runs
    ASSERT_TRUE(a->isSuccess());
    ASSERT_TRUE(b->isSuccess());
    restricted.setRestricted();
    for (int round = 0; round < 3; round++) {
        auto fa = open.executeAsync(a.get());
        auto fb = restricted.executeAsync(b.get());
        auto ra = fa.get();
        auto rb = fb.get();
        EXPECT_TRUE(ra->isSuccess()) << ra->getErrorMessage();
        EXPECT_TRUE(refusedResult(*rb)) << (rb->isSuccess() ? rb->toString() : rb->getErrorMessage());
    }
}

// creek's time layer: the read-only temporal constructs and T_* functions run on a restricted connection;
// what creates or drops state, reads a file or belongs to transaction time stays refused.
class RestrictedTemporalTest : public RestrictedCppTest {
protected:
    void SetUp() override {
        RestrictedCppTest::SetUp();
        creekdb::Connection admin(db_.get());
        for (const char* q : {"CREATE NODE TABLE A(id INT64 PRIMARY KEY)",
                 "CREATE REL TABLE T(FROM A TO A, vf INT64, vt INT64, VALID TIME (vf, vt), EVENT TIME (vf))",
                 "UNWIND range(0, 3) AS i CREATE (:A {id: i})",
                 "UNWIND [[0, 1, 1, 9], [1, 2, 2, NULL], [2, 3, 5, 6], [0, 3, 8, NULL]] AS e "
                 "MATCH (a:A {id: e[1]}), (b:A {id: e[2]}) CREATE (a)-[:T {vf: e[3], vt: e[4]}]->(b)",
                 "CALL PROJECT_TEMPORAL_GRAPH('TG', ['A'], ['T'], 'vf')"}) {
            auto r = admin.query(q);
            ASSERT_TRUE(r->isSuccess()) << q << ": " << r->getErrorMessage();
        }
        std::ofstream(dir_ / "seeds.csv") << "v,t0\n0,0\n";
    }
    static std::string rows(creekdb::QueryResult& r) {
        if (!r.isSuccess()) {
            return "ERROR " + r.getErrorMessage();
        }
        std::string out;
        for (uint64_t i = 0; i < r.getNumRows(); i++) {
            for (uint64_t c = 0; c < r.getNumColumns(); c++) {
                out += r.getValue(i, c).toString() + (c + 1 < r.getNumColumns() ? "," : ";");
            }
        }
        return out;
    }
};

TEST_F(RestrictedTemporalTest, ReadOnlyTemporalQueriesRun) {
    creekdb::Connection open(db_.get());
    creekdb::Connection c(db_.get());
    c.setRestricted();
    for (const char* q : {
             "MATCH (a)-[k:T]->(b) AT VALID TIME 5 RETURN a.id, b.id ORDER BY a.id, b.id",
             "MATCH (a)-[k:T]->(b) DURING VALID TIME PERIOD(6, 9) RETURN a.id, b.id ORDER BY a.id, b.id",
             "SEQUENCED DURING PERIOD(0, 10) MATCH ()-[k:T]->() RETURN count(*) AS n",
             "MATCH (:A {id: 0})-[e:T* TEMPORAL EARLIEST FROM 0]->(b) RETURN b.id, ARRIVAL(e) ORDER BY b.id",
             "MATCH (a:A {id: 0}), (b:A) WHERE TEMPORAL_REACHABLE(a, b, 0, 4) RETURN b.id ORDER BY b.id",
             "CALL T_REACH('TG', seeds := [{v: 0, t0: 0}, {v: 2, t0: 0}]) RETURN q, node.id, arrival, hops ORDER BY q, node.id",
             "CALL T_EARLIEST('T', seeds := [{v: 0, t0: 0}]) RETURN q, node.id, arrival ORDER BY node.id",
             "CALL T_SNAPSHOT_WCC('TG', [1, 5, 7]) RETURN t, node.id, group_id ORDER BY t, node.id",
             "CALL TEMPORAL_DIFF(['A'], ['T'], 1, 7) RETURN kind, key, _diff ORDER BY kind, key",
             "CALL T_PAGERANK('TG') RETURN node.id ORDER BY node.id",
             "CALL T_GRAPH_STATS('TG') RETURN direction, edges ORDER BY direction"}) {
        auto expected = open.query(q);
        auto got = c.query(q);
        ASSERT_TRUE(expected->isSuccess()) << q << ": " << expected->getErrorMessage();
        EXPECT_EQ(rows(*got), rows(*expected)) << q;
        EXPECT_GT(got->getNumRows(), 0u) << q;
    }
    // Seeds from parameters, one by one and as a batch of parameter sets.
    auto s = c.prepare("CALL T_REACH('TG', seeds := [{v: $v, t0: $t}]) RETURN node.id, arrival ORDER BY node.id");
    ASSERT_TRUE(s->isSuccess()) << s->getErrorMessage();
    auto one = c.execute(s.get(), {{"v", creekdb::Value(int64_t{0})}, {"t", creekdb::Value(int64_t{0})}});
    EXPECT_EQ(rows(*one), "0,0;1,1;2,2;3,5;");
    auto batch = c.executeBatch(s.get(), {{{"v", creekdb::Value(int64_t{0})}, {"t", creekdb::Value(int64_t{0})}},
                                             {{"v", creekdb::Value(int64_t{2})}, {"t", creekdb::Value(int64_t{0})}}});
    EXPECT_EQ(rows(*batch), "0,0,0;0,1,1;0,2,2;0,3,5;1,2,0;1,3,5;");
}

TEST_F(RestrictedTemporalTest, StateFilesAndTransactionTimeRefused) {
    const auto file = (dir_ / "seeds.csv").string();
    creekdb::Connection open(db_.get());
    // The same text first on an unrestricted connection: its plan must not answer the restricted one.
    const std::string fromFile = "CALL T_REACH('TG', seeds := '" + file + "') RETURN q, node.id ORDER BY node.id";
    auto allowed = open.query(fromFile);
    ASSERT_TRUE(allowed->isSuccess()) << allowed->getErrorMessage();
    creekdb::Connection c(db_.get());
    auto prepared = c.prepare("CALL T_REACH('TG', seeds := $s) RETURN q, node.id ORDER BY node.id");
    ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
    c.setRestricted();
    for (const std::string& q : {fromFile, fromFile,
             std::string("CALL T_EARLIEST('T', seeds := '") + file + "') RETURN q",
             std::string("CALL T_SHORTEST('TG', '") + file + "') RETURN q",
             std::string("CALL PROJECT_TEMPORAL_GRAPH('X', ['A'], ['T'], 'vf')"),
             std::string("CALL DROP_TEMPORAL_GRAPH('TG')"),
             std::string("CALL CREATE_TEMPORAL_SHORTCUTS('T')"),
             std::string("CALL DROP_TEMPORAL_SHORTCUTS('T')"),
             std::string("CALL CHANGES('T', 0, 1) RETURN *"),
             std::string("CALL T_KERNEL_TRAFFIC('TG', seeds := [{v: 0, t0: 0}]) RETURN *"),
             std::string("CALL T_TIME_EXPANDED_REACH('TG', seeds := [{v: 0, t0: 0}]) RETURN *"),
             std::string("CALL T_WALK('TG', seeds := [{v: 0, t0: 0}], length := 2) RETURN *"),
             std::string("CALL T_SAMPLE_RECENT('TG', seeds := [{v: 0, t0: 9}], fanouts := [2]) RETURN *"),
             std::string("CALL T_NODE2VEC('TG', seeds := [{v: 0, t0: 0}], length := 2) RETURN *"),
             std::string("CALL T_NEGATIVE_SAMPLES('TG', seeds := [{v: 0, t0: 0, dst: 1}]) RETURN *"),
             std::string("CALL T_INFLUENCE('TG', seeds := [{v: 0, t0: 0}], prob := 0.5) RETURN *"),
             std::string("CALL TEMPORAL.T_REACH('TG', seeds := [{v: 0, t0: 0}]) RETURN *"),
             std::string("CALL valid_time = 5"),
             std::string("MATCH (a:A) SET a.id = 9 FOR PORTION OF VALID TIME FROM 1 TO 2"),
             std::string("CREATE (:A {id: 9}) VALID FROM 3")}) {
        auto r = c.query(q);
        EXPECT_TRUE(refusedResult(*r)) << q << " -> " << (r->isSuccess() ? "succeeded" : r->getErrorMessage());
    }
    // The file name as a parameter: one execution, and one set of a batch (the other set still answers).
    EXPECT_TRUE(refusedResult(*c.execute(prepared.get(), {{"s", creekdb::Value(file)}})));
    const auto seedType = creekdb::LogicalType::structOf({{"v", creekdb::TypeID::INT64}, {"t0", creekdb::TypeID::INT64}});
    auto seeds = creekdb::Value::nested(creekdb::LogicalType::list(seedType),
        {creekdb::Value::nested(seedType, {creekdb::Value(int64_t{0}), creekdb::Value(int64_t{0})})});
    auto batch = c.executeBatch(prepared.get(), {{{"s", seeds}}, {{"s", creekdb::Value(file)}}});
    ASSERT_EQ(batch->getBatchErrors().size(), 1u) << (batch->isSuccess() ? rows(*batch) : batch->getErrorMessage());
    EXPECT_NE(batch->getBatchErrors().at(1).find("Restricted connection"), std::string::npos);
    EXPECT_EQ(rows(*batch), "0,0,0;0,0,1;0,0,2;0,0,3;");
    // Nothing was created or dropped.
    EXPECT_EQ(rows(*open.query("CALL T_REACH('TG', seeds := [{v: 0, t0: 0}]) RETURN count(*)")), "4;");
    EXPECT_FALSE(open.query("CALL T_REACH('X', seeds := [{v: 0, t0: 0}]) RETURN count(*)")->isSuccess());
    EXPECT_EQ(rows(*open.query("MATCH (a:A) RETURN count(*)")), "4;");
}

} // namespace
