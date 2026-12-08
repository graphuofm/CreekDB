// ATTACH another creekdb database (guide/09 XT-69), read-only, through creekdb::Connection.
#include <signal.h>

#include <cerrno>
#include <fstream>
#include <map>
#include <optional>
#include <thread>

#include "connector_test.h"
#include "test_http_server.h"

namespace creekdb::extension::test {
namespace {

class CreekdbAttachTest : public ConnectorTest {
protected:
    static void SetUpTestSuite() {
        ConnectorTest::SetUpTestSuite();
        path_ = (dir_ / "other").string();
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        Database other(path_, config);
        Connection c(&other);
        for (const char* q : {
                 "CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, tags STRING[])",
                 "CREATE REL TABLE Knows(FROM Person TO Person, since INT64)",
                 "CREATE NODE TABLE `Dog's`(id INT64 PRIMARY KEY)",
                 "CREATE (:`Dog's` {id: 7})",
                 "CREATE (:Person {id: 1, name: 'Alice', age: 30, tags: ['a']})",
                 "CREATE (:Person {id: 2, name: 'Bob', age: 25, tags: []})",
                 "CREATE (:Person {id: 3, name: 'Carol', age: NULL, tags: NULL})",
                 "MATCH (a:Person {id: 1}), (b:Person {id: 2}) CREATE (a)-[:Knows {since: 2020}]->(b)",
                 "MATCH (a:Person {id: 2}), (b:Person {id: 3}) CREATE (a)-[:Knows {since: 2021}]->(b)",
             }) {
            auto r = c.query(q);
            ASSERT_TRUE(r->isSuccess()) << q << ": " << r->getErrorMessage();
        }
    }
    static inline std::string path_;
};

TEST_F(CreekdbAttachTest, ReadOnlyTablesAndCypher) {
    // No dbtype: another creekdb database; no LOAD needed.
    EXPECT_EQ(run("ATTACH '" + path_ + "' AS g"), "Attached database successfully.");
    EXPECT_EQ(rows("CALL SHOW_ATTACHED_DATABASES() RETURN *"), (Rows{{"g", "creekdb"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('g.Person') RETURN id, name, age, tags ORDER BY id"),
              (Rows{{"1", "Alice", "30", "[a]"}, {"2", "Bob", "25", "[]"}, {"3", "Carol", "NULL", "NULL"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('g.Person') RETURN typeof(age), typeof(tags) LIMIT 1"),
              (Rows{{"INT32", "STRING[]"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('g.Knows') RETURN since ORDER BY since"), (Rows{{"2020"}, {"2021"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('g.Dog\\'s') RETURN id"), (Rows{{"7"}})); // review S6: quoted in Cypher
    EXPECT_EQ(rows("CALL SQL_QUERY('g', 'MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name AS a, b.name AS b, "
                   "k.since AS s ORDER BY s') RETURN *"),
              (Rows{{"Alice", "Bob", "2020"}, {"Bob", "Carol", "2021"}}));
    // Combined with this database's own data.
    ASSERT_TRUE(connection_->query("CREATE NODE TABLE City(name STRING PRIMARY KEY, person INT64)")->isSuccess());
    ASSERT_TRUE(connection_->query("CREATE (:City {name: 'Paris', person: 1}), (:City {name: 'Rome', person: 3})")
                    ->isSuccess());
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('g.Person') WITH id, name MATCH (c:City) WHERE c.person = id "
                   "RETURN name, c.name ORDER BY name"),
              (Rows{{"Alice", "Paris"}, {"Carol", "Rome"}}));
    // Read-only.
    EXPECT_NE(error("CALL SQL_QUERY('g', 'CREATE (:Person {id: 9})') RETURN *").find("read"), std::string::npos);
    EXPECT_NE(error("CALL ATTACHED_SCAN('g.Nothing') RETURN *").find("does not exist"), std::string::npos);
    EXPECT_EQ(run("DETACH g"), "Detached database successfully.");
    EXPECT_EQ(run("ATTACH '" + path_ + "' AS k (dbtype kuzu)"), "Attached database successfully.");
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('k.Person') RETURN count(*)"), (Rows{{"3"}}));
    EXPECT_EQ(run("DETACH k"), "Detached database successfully.");
}

// F-4 / G-2 (review of 2026-11-17): USE belongs to the connection that ran it. It used to be one value for the
// process, so one session's USE sent every other connection's queries, of every database, to the attached one.
TEST_F(CreekdbAttachTest, UseIsPerConnection) {
    ASSERT_TRUE(connection_->query("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING)")->isSuccess());
    ASSERT_TRUE(connection_->query("CREATE (:Person {id: 100, name: 'Own'})")->isSuccess());
    Connection second(database_);
    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    Database otherDatabase("", config);
    Connection third(&otherDatabase);
    ASSERT_TRUE(third.query("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING)")->isSuccess());
    ASSERT_TRUE(third.query("CREATE (:Person {id: 200, name: 'Third'})")->isSuccess());
    const std::string names = "MATCH (p:Person) RETURN p.name ORDER BY p.name";

    EXPECT_EQ(run("ATTACH '" + path_ + "' AS g"), "Attached database successfully.");
    EXPECT_EQ(run("USE g"), "Used database successfully.");
    EXPECT_EQ(rows(names), (Rows{{"Alice"}, {"Bob"}, {"Carol"}})); // this session reads the attached database
    // The others still read, and write, their own.
    EXPECT_EQ(second.query(names)->toString(), "Own");
    EXPECT_EQ(third.query(names)->toString(), "Third");
    auto written = second.query("CREATE (:Person {id: 101, name: 'Second'})");
    EXPECT_TRUE(written->isSuccess()) << written->getErrorMessage();
    // A USE of their own is theirs alone, and ends with the DETACH.
    EXPECT_TRUE(second.query("USE g")->isSuccess());
    EXPECT_EQ(second.query(names)->toString(), "Alice\nBob\nCarol");
    EXPECT_EQ(third.query(names)->toString(), "Third");
    EXPECT_EQ(run("DETACH g"), "Detached database successfully.");
    EXPECT_EQ(rows(names), (Rows{{"Own"}, {"Second"}}));
    // F-4: the other connection's USE pointed at what this one detached: one clear error, then its own data.
    auto gone = second.query(names);
    EXPECT_FALSE(gone->isSuccess());
    EXPECT_NE(gone->getErrorMessage().find("detached"), std::string::npos) << gone->getErrorMessage();
    EXPECT_EQ(second.query(names)->toString(), "Own\nSecond");
    // The alias attached again is not what the earlier USE chose.
    EXPECT_EQ(run("ATTACH '" + path_ + "' AS g"), "Attached database successfully.");
    EXPECT_EQ(second.query(names)->toString(), "Own\nSecond");
    EXPECT_EQ(run("DETACH g"), "Detached database successfully.");
    ASSERT_TRUE(connection_->query("DROP TABLE Person")->isSuccess());
}

// F-4 follow-up: the error for a USE another connection detached reaches the caller of executeBatch. The batch
// used to fail with it, reset the USE, and rerun set by set on the local database, returning local rows.
TEST_F(CreekdbAttachTest, RevokedUseFailsTheWholeCall) {
    ASSERT_TRUE(connection_->query("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING)")->isSuccess());
    ASSERT_TRUE(connection_->query("CREATE (:Person {id: 100, name: 'Own'})")->isSuccess());
    Connection second(database_);
    auto statement = second.prepare("MATCH (p:Person) WHERE p.id > $x RETURN p.name");
    ASSERT_TRUE(statement->isSuccess()) << statement->getErrorMessage();
    EXPECT_EQ(run("ATTACH '" + path_ + "' AS g"), "Attached database successfully.");
    ASSERT_TRUE(second.query("USE g")->isSuccess());
    EXPECT_EQ(run("DETACH g"), "Detached database successfully.");
    auto r = second.executeBatch(statement.get(), {{{"x", Value(int64_t{0})}}, {{"x", Value(int64_t{1})}}});
    EXPECT_FALSE(r->isSuccess()) << r->toString();
    if (!r->isSuccess()) {
        EXPECT_NE(r->getErrorMessage().find("detached"), std::string::npos) << r->getErrorMessage();
    }
    // The next call runs on the local database.
    auto local = second.executeBatch(statement.get(), {{{"x", Value(int64_t{0})}}});
    EXPECT_TRUE(local->isSuccess()) << local->getErrorMessage();
    ASSERT_TRUE(connection_->query("DROP TABLE Person")->isSuccess());
}

// NEW-2: executions batched within gpu_batch_window_ms run with the leader's USE; the batch key now holds the
// USE target, so a connection without USE never gets the attached database's rows (or the reverse).
TEST_F(CreekdbAttachTest, BatchKeyHoldsUseTarget) {
    ASSERT_TRUE(connection_->query("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING)")->isSuccess());
    ASSERT_TRUE(connection_->query("CREATE (:Person {id: 100, name: 'Own'})")->isSuccess());
    EXPECT_EQ(run("ATTACH '" + path_ + "' AS g"), "Attached database successfully.");
    Connection using_(database_), local(database_);
    ASSERT_TRUE(using_.query("USE g")->isSuccess());
    const std::string text = "MATCH (p:Person) RETURN p.name ORDER BY p.name";
    std::vector<Connection*> connections{&using_, &local};
    std::vector<std::unique_ptr<PreparedStatement>> statements;
    for (auto* c : connections) {
        ASSERT_TRUE(c->query("CALL gpu_batch_window_ms = 300")->isSuccess());
        statements.push_back(c->prepare(text));
        ASSERT_TRUE(statements.back()->isSuccess()) << statements.back()->getErrorMessage();
    }
    for (int round = 0; round < 2; round++) {
        std::vector<std::string> answers(2);
        std::vector<std::thread> threads;
        for (size_t t = 0; t < 2; t++) {
            threads.emplace_back([&, t] {
                auto r = connections[t]->execute(statements[t].get(), {});
                answers[t] = r->isSuccess() ? r->toString() : "error: " + r->getErrorMessage();
            });
        }
        for (auto& th : threads) th.join();
        EXPECT_EQ(answers[0], "Alice\nBob\nCarol") << "round " << round;
        EXPECT_EQ(answers[1], "Own") << "round " << round;
    }
    EXPECT_EQ(run("DETACH g"), "Detached database successfully.");
    ASSERT_TRUE(connection_->query("DROP TABLE Person")->isSuccess());
}

// F-4 (review of 2026-11-17): the attached databases belong to one Database, shared by its connections. Two
// Databases in one process attach the same alias to different files and each sees its own; a connection of
// one cannot see or DETACH the other's.
TEST_F(CreekdbAttachTest, AttachedDatabasesArePerDatabase) {
    const std::string otherPath = (dir_ / "other2").string();
    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    {
        Database d(otherPath, config);
        Connection c(&d);
        ASSERT_TRUE(c.query("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING)")->isSuccess());
        ASSERT_TRUE(c.query("CREATE (:Person {id: 9, name: 'Zed'})")->isSuccess());
    }
    Database otherDatabase("", config);
    Connection third(&otherDatabase);
    const std::string names = "CALL ATTACHED_SCAN('g.Person') RETURN name ORDER BY name";

    EXPECT_EQ(run("ATTACH '" + path_ + "' AS g"), "Attached database successfully.");
    auto attached = third.query("ATTACH '" + otherPath + "' AS g");
    ASSERT_TRUE(attached->isSuccess()) << attached->getErrorMessage(); // not "Duplicate attached database name"
    EXPECT_EQ(rows(names), (Rows{{"Alice"}, {"Bob"}, {"Carol"}}));
    EXPECT_EQ(third.query(names)->toString(), "Zed");
    EXPECT_EQ(third.query("CALL SHOW_ATTACHED_DATABASES() RETURN *")->toString(), "g|creekdb");
    // DETACH on the other Database removes its own attachment only.
    EXPECT_TRUE(third.query("DETACH g")->isSuccess());
    EXPECT_FALSE(third.query("DETACH g")->isSuccess());
    EXPECT_EQ(rows(names), (Rows{{"Alice"}, {"Bob"}, {"Carol"}}));
    // A second connection of this Database shares its attachments.
    Connection second(database_);
    EXPECT_EQ(second.query(names)->toString(), "Alice\nBob\nCarol");
    EXPECT_FALSE(third.query(names)->isSuccess());
    EXPECT_EQ(run("DETACH g"), "Detached database successfully.");
}

// A database on a server: the files of its current version are fetched through the httpfs cache,
// and a later attach sees new data while downloading only what changed.
TEST_F(CreekdbAttachTest, RemoteDatabaseOverHttpAndS3) {
    namespace fs = std::filesystem;
    const fs::path www = dir_ / "www";
    fs::create_directories(www / "bucket");
    setenv("CREEKDB_HTTPFS_CACHE_DIR", (dir_ / "cache").c_str(), 1);
    const fs::path served = www / "bucket" / "db";
    fs::copy(path_, served, fs::copy_options::recursive);
    creekdb::test::TestHttpServer server(www.string());
    setenv("S3_ENDPOINT", server.url().c_str(), 1);
    setenv("S3_URL_STYLE", "path", 1);
    setenv("S3_ACCESS_KEY_ID", "AKIDATTACH", 1);
    setenv("S3_SECRET_ACCESS_KEY", "secret", 1);
    const auto gets = [&server] {
        std::map<std::string, size_t> n;
        for (const auto& r : server.requests()) {
            n[r.path] += r.method == "GET";
        }
        return n;
    };

    // Review L5: what a crashed process left under attached/<pid>-<n> is removed by the next attach.
    long deadPid = 4000000;
    while (kill(static_cast<pid_t>(deadPid), 0) == 0 || errno != ESRCH) {
        --deadPid;
    }
    const fs::path stale = dir_ / "cache" / "attached" / (std::to_string(deadPid) + "-0");
    fs::create_directories(stale / "data");
    std::ofstream(stale / "CURRENT") << "x\n";
    const fs::path mine = dir_ / "cache" / "attached" / (std::to_string(getpid()) + "-999");
    fs::create_directories(mine);

    const std::string url = server.url() + "/bucket/db";
    EXPECT_EQ(run("ATTACH '" + url + "/' AS remote (dbtype creekdb)"), "Attached database successfully.");
    EXPECT_FALSE(fs::exists(stale));
    EXPECT_TRUE(fs::exists(mine)); // this process's own directories are not touched
    fs::remove_all(mine);
    EXPECT_EQ(rows("LOAD FROM remote.Person RETURN name ORDER BY name"), (Rows{{"Alice"}, {"Bob"}, {"Carol"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('remote.Person') RETURN id, name ORDER BY id"),
              (Rows{{"1", "Alice"}, {"2", "Bob"}, {"3", "Carol"}}));
    EXPECT_EQ(rows("CALL SQL_QUERY('remote', 'MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name AS a, b.name AS b "
                   "ORDER BY a') RETURN *"),
              (Rows{{"Alice", "Bob"}, {"Bob", "Carol"}}));
    // Read-only, as a local attach is.
    EXPECT_NE(error("CALL SQL_QUERY('remote', 'CREATE (:Person {id: 9})') RETURN *"), "<no error>");
    EXPECT_EQ(run("DETACH remote"), "Detached database successfully.");

    // The same files from s3:// (a different URL, so its own cache entries), signed.
    EXPECT_EQ(run("ATTACH 's3://bucket/db' AS bucketdb"), "Attached database successfully.");
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('bucketdb.Person') RETURN count(*)"), (Rows{{"3"}}));
    EXPECT_EQ(run("DETACH bucketdb"), "Detached database successfully.");

    // The database changes on the server; a data file that did not change is not fetched again.
    const auto before = gets();
    size_t dataFiles = 0;
    for (const auto& [path, count] : before) {
        dataFiles += path.rfind("/bucket/db/data/", 0) == 0;
    }
    EXPECT_GT(dataFiles, 0u);
    {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        Database other(served.string(), config);
        Connection c(&other);
        ASSERT_TRUE(c.query("CREATE (:Person {id: 4, name: 'Dan', age: 40, tags: []})")->isSuccess());
        ASSERT_TRUE(c.query("CHECKPOINT")->isSuccess());
    }
    EXPECT_EQ(run("ATTACH '" + url + "' AS remote"), "Attached database successfully.");
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('remote.Person') RETURN id, name ORDER BY id"),
              (Rows{{"1", "Alice"}, {"2", "Bob"}, {"3", "Carol"}, {"4", "Dan"}}));
    EXPECT_EQ(run("DETACH remote"), "Detached database successfully.");
    size_t refetched = 0;
    const auto after = gets();
    for (const auto& [path, count] : before) {
        if (path.rfind("/bucket/db/data/", 0) == 0 && after.count(path)) {
            refetched += after.at(path) != count;
        }
    }
    EXPECT_EQ(refetched, 0u);

    // Not there, and nothing left behind by failed attaches.
    EXPECT_NE(runError("ATTACH '" + server.url() + "/nothing' AS missing").find("Cannot attach"), std::string::npos);
    EXPECT_NE(runError("ATTACH '" + server.url() + "/nothing' AS missing").find("HTTP 404"), std::string::npos);
    EXPECT_TRUE(fs::is_empty(dir_ / "cache" / "attached"));
}

// A hostile server names files outside the private directory (CURRENT with ../ or an absolute
// path): the attach fails before anything is fetched, and nothing is written there.
TEST_F(CreekdbAttachTest, HostileServerCannotWriteOutsideItsDirectory) {
    namespace fs = std::filesystem;
    const fs::path www = dir_ / "www_hostile";
    const fs::path cache = dir_ / "cache_hostile";
    fs::create_directories(www);
    setenv("CREEKDB_HTTPFS_CACHE_DIR", cache.c_str(), 1);
    const fs::path served = www / "evil";
    fs::copy(path_, served, fs::copy_options::recursive);
    creekdb::test::TestHttpServer server(www.string());
    // Anything named "escape" exists on the server, wherever the client resolves it.
    server.onGet([](const creekdb::test::TestHttpServer::Request& r) -> std::optional<creekdb::test::TestHttpServer::Response> {
        if (r.path.find("escape") != std::string::npos) {
            return creekdb::test::TestHttpServer::Response{200, "application/octet-stream", "pwned"};
        }
        return std::nullopt;
    });
    const fs::path absolute = dir_ / "abs_escape.txt";
    for (const std::string& manifest : {std::string("../../escape.txt"), absolute.string(), std::string("data/../../escape.txt")}) {
        { std::ofstream(served / "CURRENT", std::ios::trunc) << manifest << "\n"; }
        const std::string err = runError("ATTACH '" + server.url() + "/evil' AS evil");
        EXPECT_NE(err.find("outside the database directory"), std::string::npos) << manifest << ": " << err;
        size_t fetched = 0;
        for (const auto& r : server.requests()) {
            fetched += r.path.find("escape") != std::string::npos;
        }
        EXPECT_EQ(fetched, 0u) << manifest;
    }
    EXPECT_FALSE(fs::exists(cache / "escape.txt"));
    EXPECT_FALSE(fs::exists(absolute));
    EXPECT_TRUE(!fs::exists(cache / "attached") || fs::is_empty(cache / "attached"));
}

} // namespace
} // namespace creekdb::extension::test
