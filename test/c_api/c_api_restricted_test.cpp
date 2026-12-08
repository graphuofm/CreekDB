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

} // namespace
