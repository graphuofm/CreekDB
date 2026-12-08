// End-to-end tests of the storage rows through creekdb::Database / creekdb::Connection: DDL, COPY,
// writes, transactions, persistence and recovery driven by Cypher.
#include <csignal>
#include <filesystem>
#include <fstream>
#include <thread>

#include <gtest/gtest.h>

#include "common/gpu.h"
#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "ref_corpus.h"
#include "storage/storage_manager.h"

using namespace creekdb;

namespace {

const std::string DATASET = refcorpus::ladybugDataset();

SystemConfig config(bool readOnly = false) {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    c.readOnly = readOnly;
    return c;
}

std::string run(Connection& conn, const std::string& text) {
    auto r = conn.query(text);
    EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    return r->isSuccess() ? r->toString() : "";
}

std::string fail(Connection& conn, const std::string& text) {
    auto r = conn.query(text);
    EXPECT_FALSE(r->isSuccess()) << text;
    return r->getErrorMessage();
}

struct TempDir {
    std::string path;
    explicit TempDir(const std::string& name)
        : path((std::filesystem::temp_directory_path() /
                ("creekdb_e2e_" + name + "_" + std::to_string(::getpid())))
                   .string()) {
        std::filesystem::remove_all(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

// tinysnb's schema with UNION -> STRING and INT128 -> DOUBLE (types we do not have); no movies.
void createTinySnb(Connection& c) {
    run(c, "CREATE NODE TABLE person (ID INT64, fName STRING, gender INT64, isStudent BOOLEAN, "
           "isWorker BOOLEAN, age INT64, eyeSight DOUBLE, birthdate DATE, registerTime TIMESTAMP, "
           "lastJobDuration INTERVAL, workedHours INT64[], usedNames STRING[], "
           "courseScoresPerTerm INT64[][], grades INT64[4], height FLOAT, u UUID, "
           "PRIMARY KEY (ID))");
    run(c, "CREATE NODE TABLE organisation (ID INT64, name STRING, orgCode INT64, mark DOUBLE, "
           "score INT64, history STRING, licenseValidInterval INTERVAL, rating DOUBLE, "
           "state STRUCT(revenue INT16, location STRING[], stock STRUCT(price INT64[], volume "
           "INT64)), info STRING, PRIMARY KEY (ID))");
    run(c, "CREATE REL TABLE knows (FROM person TO person, date DATE, meetTime TIMESTAMP, "
           "validInterval INTERVAL, comments STRING[], summary STRUCT(locations STRING[], "
           "transfer STRUCT(day DATE, amount INT64[])), notes STRING, someMap MAP(STRING, "
           "STRING), MANY_MANY)");
    run(c, "CREATE REL TABLE studyAt (FROM person TO organisation, year INT64, places STRING[], "
           "length INT16, level INT8, code UINT64, temperature UINT32, ulength UINT16, ulevel "
           "UINT8, hugedata DOUBLE, MANY_ONE)");
    run(c, "CREATE REL TABLE workAt (FROM person TO organisation, year INT64, grading DOUBLE[2], "
           "rating FLOAT, MANY_ONE)");
    run(c, "CREATE REL TABLE meets (FROM person TO person, location FLOAT[2], times INT64, data "
           "BLOB, MANY_ONE)");
    run(c, "CREATE REL TABLE marries (FROM person TO person, usedAddress STRING[], address "
           "INT16[2], note STRING, ONE_ONE)");
    auto dir = DATASET + "tinysnb/";
    for (auto [table, file] : std::vector<std::pair<std::string, std::string>>{
             {"person", "vPerson.csv"}, {"person", "vPerson2.csv"},
             {"organisation", "vOrganisation.csv"}, {"knows", "eKnows.csv"},
             {"knows", "eKnows_2.csv"}, {"studyAt", "eStudyAt.csv"}, {"workAt", "eWorkAt.csv"},
             {"meets", "eMeets.csv"}, {"marries", "eMarries.csv"}}) {
        run(c, "COPY " + table + " FROM \"" + dir + file + "\"");
    }
}

// Answers checked against the reference (Kuzu) on the same data.
void checkTinySnb(Connection& c) {
    EXPECT_EQ(run(c, "MATCH (p:person) RETURN count(*)"), "8");
    EXPECT_EQ(run(c, "MATCH (a:person)-[:knows]->(b:person) RETURN count(*)"), "14");
    EXPECT_EQ(run(c, "MATCH (a:person)-[e:knows]->(b:person) WHERE a.ID = 0 RETURN b.fName, "
                     "e.date ORDER BY b.fName"),
        "Bob|2021-06-30\nCarol|2021-06-30\nDan|2021-06-30");
    EXPECT_EQ(run(c, "MATCH (p:person) WHERE p.ID = 2 RETURN p.fName, p.registerTime, p.u"),
        "Bob|2008-11-03 15:25:30.000526|a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a12");
    EXPECT_EQ(run(c, "MATCH (p:person)-[s:studyAt]->(o:organisation) RETURN p.fName, o.name, "
                     "s.year ORDER BY p.fName"),
        "Alice|ABFsUni|2021\nBob|ABFsUni|2020\nFarooq|ABFsUni|2020");
    EXPECT_EQ(run(c, "MATCH (a:person)-[:meets]->(b:person) RETURN count(*)"), "7");
    EXPECT_EQ(run(c, "MATCH (p:person) RETURN sum(p.age)"), "298");
}

} // namespace

TEST(StorageE2E, TinySnbCopyAndQuery) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    Database db(":memory:", config());
    Connection c(&db);
    createTinySnb(c);
    checkTinySnb(c);
    // COPY reports and errors.
    auto msg = fail(c, "COPY person FROM \"" + DATASET + "tinysnb/vPerson.csv\"");
    EXPECT_NE(msg.find("duplicated primary key"), std::string::npos) << msg;
    EXPECT_EQ(run(c, "MATCH (p:person) RETURN count(*)"), "8"); // the failed COPY left nothing
    msg = fail(c, "COPY person FROM \"" + DATASET + "tinysnb/nothing*.csv\"");
    EXPECT_NE(msg.find("No file found"), std::string::npos) << msg;
}

TEST(StorageE2E, WritesPersistAcrossReopen) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    TempDir dir("reopen");
    {
        Database db(dir.path, config());
        Connection c(&db);
        createTinySnb(c);
        run(c, "CREATE (:person {ID: 100, fName: 'Zed', age: 50})");
        run(c, "MATCH (a:person {ID: 100}), (b:person {ID: 0}) CREATE (a)-[:knows {date: "
               "date('2024-01-02')}]->(b)");
        run(c, "MATCH (p:person) WHERE p.ID = 2 SET p.age = 31");
        run(c, "MATCH (p:person {ID: 10}) DETACH DELETE p");
        run(c, "CHECKPOINT");
        run(c, "MATCH (p:person {ID: 3}) SET p.fName = 'Caroline'"); // only in the WAL
    }
    Database db(dir.path, config());
    Connection c(&db);
    EXPECT_EQ(run(c, "MATCH (p:person) RETURN count(*)"), "8");
    EXPECT_EQ(run(c, "MATCH (p:person) WHERE p.ID = 2 RETURN p.age"), "31");
    EXPECT_EQ(run(c, "MATCH (p:person) WHERE p.ID = 3 RETURN p.fName"), "Caroline");
    EXPECT_EQ(run(c, "MATCH (a:person {ID: 100})-[e:knows]->(b:person) RETURN b.fName, e.date"),
        "Alice|2024-01-02");
    EXPECT_EQ(run(c, "MATCH (p:person {ID: 10}) RETURN count(*)"), "0");
    EXPECT_EQ(run(c, "MATCH (a:person)-[:knows]->(b:person) RETURN count(*)"), "15"); // 14 + 1
    // Person 10's only rel was a meets rel, removed by DETACH DELETE.
    EXPECT_EQ(run(c, "MATCH (a:person)-[:meets]->(b:person) RETURN count(*)"), "6");
    EXPECT_EQ(run(c, "MATCH (p:person)-[s:studyAt]->(o:organisation) RETURN p.fName, o.name, "
                     "s.year ORDER BY p.fName"),
        "Alice|ABFsUni|2021\nBob|ABFsUni|2020\nFarooq|ABFsUni|2020");
}

// Runs in a child process (see CrashRecovery): writes, then dies at the crash point.
TEST(StorageE2ECrashChild, Run) {
    auto dir = std::getenv("CREEKDB_E2E_CRASH_DIR");
    if (!dir) {
        GTEST_SKIP() << "only run by StorageE2E.CrashRecovery";
    }
    Database db(dir, config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v STRING, PRIMARY KEY(id))");
    for (int i = 0; i < 5; i++) {
        run(c, "CREATE (:T {id: " + std::to_string(i) + ", v: 'x" + std::to_string(i) + "'})");
        std::ofstream(std::string(dir) + "/committed", std::ios::app) << i << "\n";
    }
}

TEST(StorageE2E, CrashRecovery) {
    TempDir dir("crash");
    std::filesystem::create_directories(dir.path);
    auto self = std::filesystem::read_symlink("/proc/self/exe").string();
    // Dies right after the WAL record of the fourth CREATE is durable (TR-07, TR-15).
    auto cmd = "CREEKDB_ISSUE_LEDGER= CREEKDB_E2E_CRASH_DIR=" + dir.path +
               " CREEKDB_STORAGE_CRASH_AT=commit_after_wal CREEKDB_STORAGE_CRASH_SKIP=4 " + self +
               " --gtest_filter=StorageE2ECrashChild.Run > /dev/null 2>&1";
    EXPECT_NE(std::system(cmd.c_str()), 0);
    Database db(dir.path, config());
    Connection c(&db);
    // CREATE TABLE and the first three CREATEs returned; the fourth was durable when killed.
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN t.id, t.v ORDER BY t.id"), "0|x0\n1|x1\n2|x2\n3|x3");
    run(c, "CREATE (:T {id: 9, v: 'after'})");
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*)"), "5");
}

TEST(StorageE2E, TransactionsAcrossConnections) {
    Database db(":memory:", config());
    Connection a(&db), b(&db);
    run(a, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(a, "CREATE (:T {id: 1, v: 10})");
    // TR-02 / TR-11: a manual transaction sees its own writes, others do not (TR-03, TR-12).
    run(a, "BEGIN TRANSACTION");
    run(a, "CREATE (:T {id: 2, v: 20})");
    run(a, "MATCH (t:T {id: 1}) SET t.v = 11");
    EXPECT_EQ(run(a, "MATCH (t:T) RETURN t.id, t.v ORDER BY t.id"), "1|11\n2|20");
    EXPECT_EQ(run(b, "MATCH (t:T) RETURN t.id, t.v ORDER BY t.id"), "1|10");
    // One write transaction at a time: a second writer fails (no deadlock); at once with write_wait_timeout 0.
    run(b, "CALL write_wait_timeout = 0");
    auto msg = fail(b, "CREATE (:T {id: 9, v: 90})");
    EXPECT_NE(msg.find("Only one write transaction"), std::string::npos) << msg;
    run(a, "COMMIT");
    EXPECT_EQ(run(b, "MATCH (t:T) RETURN t.id, t.v ORDER BY t.id"), "1|11\n2|20");
    // A reader's snapshot holds while another connection commits.
    run(b, "BEGIN TRANSACTION READ ONLY");
    run(a, "CREATE (:T {id: 3, v: 30})");
    EXPECT_EQ(run(b, "MATCH (t:T) RETURN count(*)"), "2");
    fail(b, "CREATE (:T {id: 4, v: 40})");
    run(b, "COMMIT");
    EXPECT_EQ(run(b, "MATCH (t:T) RETURN count(*)"), "3");
    // ROLLBACK discards everything and frees the device memory it used (TR-13).
    gpu::stream().sync();
    auto baseline = gpu::memoryUsed();
    run(a, "BEGIN TRANSACTION");
    run(a, "UNWIND range(100, 5000) AS i CREATE (:T {id: i, v: i})");
    EXPECT_EQ(run(a, "MATCH (t:T) RETURN count(*)"), "4904");
    run(a, "ROLLBACK");
    gpu::stream().sync();
    EXPECT_EQ(gpu::memoryUsed(), baseline);
    EXPECT_EQ(run(a, "MATCH (t:T) RETURN count(*)"), "3");
    // TR-01: a failing auto-commit statement changes nothing.
    fail(a, "UNWIND [5, 6, 1] AS i CREATE (:T {id: i, v: 0})"); // 1 already exists
    EXPECT_EQ(run(a, "MATCH (t:T) RETURN count(*)"), "3");
}

TEST(StorageE2E, ConcurrentReadersAndWriter) {
    Database db(":memory:", config());
    Connection w(&db);
    run(w, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
    std::atomic<bool> done{false};
    std::atomic<int> bad{0}, reads{0};
    std::thread reader([&] {
        Connection r(&db);
        while (!done) {
            auto res = r.query("MATCH (t:T) RETURN count(*)");
            if (!res->isSuccess() || std::stoll(res->toString()) % 10 != 0) {
                bad++;
            }
            reads++;
        }
    });
    for (int i = 0; i < 20; i++) {
        run(w, "UNWIND range(" + std::to_string(i * 10) + ", " + std::to_string(i * 10 + 9) +
                   ") AS i CREATE (:T {id: i})");
    }
    done = true;
    reader.join();
    EXPECT_EQ(bad, 0);
    EXPECT_GT(reads, 0);
    EXPECT_EQ(run(w, "MATCH (t:T) RETURN count(*)"), "200");
}

TEST(StorageE2E, ReadOnlyDatabase) {
    TempDir dir("readonly");
    {
        Database db(dir.path, config());
        Connection c(&db);
        run(c, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
        run(c, "CREATE (:T {id: 7})");
    }
    Database ro(dir.path, config(true));
    Connection c(&ro);
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN t.id"), "7");
    auto msg = fail(c, "CREATE (:T {id: 8})");
    EXPECT_NE(msg.find("read-only"), std::string::npos) << msg;
}

TEST(StorageE2E, CopyParquetAndRelPairs) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE User(name STRING, age INT64, PRIMARY KEY (name))");
    run(c, "CREATE NODE TABLE City(name STRING, population INT64, PRIMARY KEY (name))");
    run(c, "CREATE REL TABLE Follows(FROM User TO User, since INT64)");
    run(c, "CREATE REL TABLE Links(FROM User TO City, FROM User TO User)");
    auto dir = DATASET + "demo-db/parquet/";
    EXPECT_EQ(run(c, "COPY User FROM \"" + dir + "user.parquet\""),
        "4 tuples have been copied to the User table.");
    run(c, "COPY City FROM \"" + dir + "city.parquet\"");
    run(c, "COPY Follows FROM \"" + dir + "follows.parquet\"");
    EXPECT_EQ(run(c, "MATCH (a:User)-[f:Follows]->(b:User) RETURN a.name, b.name, f.since ORDER BY "
                     "a.name, b.name"),
        "Adam|Karissa|2020\nAdam|Zhang|2020\nKarissa|Zhang|2021\nZhang|Noura|2022");
    // A rel table with two FROM-TO pairs: each pair is copied and stored separately.
    run(c, "COPY Links FROM \"" + dir + "lives-in.parquet\" (from = 'User', to = 'City')");
    TempDir tmp("pairs");
    std::filesystem::create_directories(tmp.path);
    std::ofstream(tmp.path + "/uu.csv") << "Adam,Karissa\nKarissa,Zhang\nZhang,Noura\nNoura,Adam\n";
    run(c, "COPY Links FROM \"" + tmp.path + "/uu.csv\" (from = 'User', to = 'User')");
    EXPECT_EQ(run(c, "MATCH (u:User)-[:Links]->(x:City) RETURN count(*)"), "4");
    EXPECT_EQ(run(c, "MATCH (u:User)-[:Links]->(x:User) RETURN count(*)"), "4");
    fail(c, "COPY Links FROM \"" + dir + "follows.parquet\"");
}

TEST(StorageE2E, CatalogPersists) {
    TempDir dir("catalog");
    {
        Database db(dir.path, config());
        Connection c(&db);
        run(c, "CREATE NODE TABLE T(id SERIAL, v STRING DEFAULT 'none', w INT64, PRIMARY KEY(id))");
        run(c, "CREATE SEQUENCE seq START 10 INCREMENT 5");
        run(c, "COMMENT ON TABLE T IS 'a table'");
        run(c, "CREATE (:T {v: 'a'})");
        run(c, "CREATE (:T {w: 1})");
        run(c, "CREATE (:T)"); // all defaults: SERIAL id, DEFAULT v, NULL w
        run(c, "CREATE TYPE pair AS STRUCT(a INT64, b STRING)");
        run(c, "CREATE MACRO addTen(x) AS x + 10");
    }
    Database db(dir.path, config());
    Connection c(&db);
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN t.id, t.v, t.w ORDER BY t.id"), "0|a|\n1|none|1\n2|none|");
    run(c, "CREATE (:T {v: 'b'})");
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN max(t.id)"), "3"); // SERIAL continues after reopen
    auto tables = run(c, "CALL show_tables() RETURN name, comment");
    EXPECT_NE(tables.find("a table"), std::string::npos) << tables;
    EXPECT_NE(fail(c, "CREATE SEQUENCE seq").find("already exists"), std::string::npos);
    // User types and macros come back too.
    run(c, "CREATE NODE TABLE U(id INT64, p pair, PRIMARY KEY(id))");
    run(c, "CREATE (:U {id: 1, p: {a: 2, b: 'x'}})");
    EXPECT_EQ(run(c, "MATCH (u:U) RETURN u.p.b"), "x");
    EXPECT_EQ(run(c, "RETURN addTen(5)"), "15");
}

TEST(StorageE2E, MultiplicityAndCheckpointWhileReading) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    TempDir dir("multiplicity");
    Database db(dir.path, config());
    Connection c(&db), reader(&db);
    createTinySnb(c);
    // studyAt is MANY_ONE: a person studies at one organisation at most (ST-08).
    auto msg = fail(c, "MATCH (p:person {ID: 0}), (o:organisation {ID: 4}) CREATE (p)-[:studyAt "
                       "{year: 2022}]->(o)");
    EXPECT_NE(msg.find("more than one"), std::string::npos) << msg;
    run(c, "MATCH (p:person {ID: 3}), (o:organisation {ID: 4}) CREATE (p)-[:studyAt {year: "
           "2022}]->(o)");
    // A reader keeps its snapshot while another connection writes and checkpoints (TR-14).
    run(reader, "BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(run(reader, "MATCH (p:person)-[:studyAt]->(o) RETURN count(*)"), "4");
    run(c, "MATCH (p:person)-[s:studyAt]->(o) WHERE p.ID = 0 DELETE s");
    run(c, "MATCH (p:person) SET p.age = p.age + 1");
    run(c, "CHECKPOINT");
    EXPECT_EQ(run(reader, "MATCH (p:person)-[:studyAt]->(o) RETURN count(*)"), "4");
    EXPECT_EQ(run(reader, "MATCH (p:person) RETURN sum(p.age)"), "298");
    run(reader, "COMMIT");
    EXPECT_EQ(run(reader, "MATCH (p:person)-[:studyAt]->(o) RETURN count(*)"), "3");
    EXPECT_EQ(run(reader, "MATCH (p:person) RETURN sum(p.age)"), "306");
}

TEST(StorageE2E, CopyToRoundTrip) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    Database db(":memory:", config());
    Connection c(&db);
    createTinySnb(c);
    TempDir dir("copyto");
    std::filesystem::create_directories(dir.path);
    for (std::string ext : {".csv", ".parquet"}) {
        auto file = dir.path + "/people" + ext;
        EXPECT_EQ(run(c, "COPY (MATCH (p:person) RETURN p.ID, p.fName, p.usedNames, "
                         "p.lastJobDuration, p.u ORDER BY p.ID) TO '" + file + "' (HEADER = true)"),
            "");
        auto table = "people" + ext.substr(1);
        run(c, "CREATE NODE TABLE " + table + "(id INT64, name STRING, names STRING[], d "
               "INTERVAL, u UUID, PRIMARY KEY(id))");
        run(c, "COPY " + table + " FROM '" + file + "' (HEADER = true)");
        EXPECT_EQ(run(c, "MATCH (p:" + table + ") RETURN p.id, p.name, p.names, p.d, p.u ORDER BY p.id"),
            run(c, "MATCH (p:person) RETURN p.ID, p.fName, p.usedNames, p.lastJobDuration, p.u "
                   "ORDER BY p.ID"))
            << ext;
    }
    auto msg = fail(c, "COPY person TO '" + dir.path + "/x.csv'");
    EXPECT_NE(msg.find("not supported"), std::string::npos) << msg;
}

TEST(StorageE2E, ErrorRollsBackExplicitTransaction) {
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:T {id: 1})");
    // As in Kuzu: any error inside an explicit read-write transaction rolls it back entirely.
    run(c, "BEGIN TRANSACTION");
    run(c, "CREATE (:T {id: 2})");
    fail(c, "UNWIND [3, 4, 3] AS x CREATE (:T {id: x})");
    auto msg = fail(c, "COMMIT");
    EXPECT_NE(msg.find("No active transaction"), std::string::npos) << msg;
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*)"), "1");
    run(c, "BEGIN TRANSACTION");
    run(c, "CREATE (:T {id: 5})");
    fail(c, "MATCH (x:Nope) RETURN x"); // a binder error too
    fail(c, "COMMIT");
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*)"), "1");
    // The connection keeps working afterwards.
    run(c, "BEGIN TRANSACTION");
    run(c, "CREATE (:T {id: 6})");
    run(c, "COMMIT");
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*)"), "2");
}

TEST(StorageE2E, CopyStopsAtTimeout) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, a INT64, b DOUBLE, c BOOLEAN, d DATE, e TIMESTAMP, f "
           "STRING, g INT64[], PRIMARY KEY(id))");
    // A file of many small blocks: the copy checks the timeout between blocks.
    TempDir dir("timeout");
    std::filesystem::create_directories(dir.path);
    auto big = dir.path + "/big.csv";
    {
        std::ifstream in(DATASET + "copy-test/node/csv/types_50k.csv");
        std::ofstream out(big);
        std::string line;
        std::getline(in, line); // header
        int64_t id = 0;
        std::vector<std::string> rows;
        while (std::getline(in, line)) {
            rows.push_back(line.substr(line.find(',')));
        }
        for (int copy = 0; copy < 8; copy++) {
            for (auto& r : rows) {
                out << id++ << r << "\n";
            }
        }
    }
    c.setQueryTimeout(1);
    auto msg = fail(c, "COPY T FROM '" + big + "' (HEADER = false)");
    EXPECT_NE(msg.find("timeout"), std::string::npos) << msg;
    c.setQueryTimeout(0);
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*)"), "0");
    EXPECT_EQ(run(c, "COPY T FROM '" + big + "' (HEADER = false)"),
        "399992 tuples have been copied to the T table.");
}

// The queries of the reference corpus over STORAGE_INFO (dml_node/stats.test, rel stats).
TEST(StorageE2E, StorageInfo) {
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE test(id SERIAL, value INT8, PRIMARY KEY(id))");
    run(c, "CREATE (a:test {value:1})");
    EXPECT_EQ(run(c, "CALL storage_info('test') WHERE column_name = \"value\" RETURN min, max"), "1|1");
    run(c, "CREATE (a:test {value:5})");
    run(c, "CREATE (a:test {value:2})");
    EXPECT_EQ(run(c, "CALL storage_info('test') WHERE column_name = \"value\" RETURN min, max"), "1|5");
    run(c, "MATCH (a:test) WHERE a.value = 5 DELETE a");
    EXPECT_EQ(run(c, "CALL storage_info('test') WHERE column_name = \"value\" RETURN to_int8(max) >= 2"),
        "true");
    EXPECT_EQ(run(c, "CALL storage_info(\"test\") WHERE column_name = \"value\" return compression"),
        "UNCOMPRESSED");
    run(c, "CREATE NODE TABLE d(id SERIAL, value DOUBLE, PRIMARY KEY(id))");
    run(c, "CREATE (a:d {value:1})");
    run(c, "CREATE (a:d {value:5})");
    EXPECT_EQ(run(c, "CALL storage_info('d') WHERE column_name = \"value\" RETURN min, max"),
        "1.000000|5.000000");
    run(c, "CREATE NODE TABLE N1(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE Rel1(FROM N1 TO N1, value INT64)");
    run(c, "CREATE (:N1 {id: 1}), (:N1 {id: 2})");
    run(c, "MATCH (n1:N1), (n2:N1) WHERE n1.id = 1 AND n2.id = 2 CREATE (n1)-[r:Rel1 {value: 1}]->(n2)");
    run(c, "MATCH (n1)-[a:Rel1 {value: 1}]->(n2) SET a.value = 3");
    EXPECT_EQ(run(c, "CALL storage_info('Rel1') WHERE column_name = \"fwd_value\" RETURN max"), "3");
    EXPECT_EQ(run(c, "CALL storage_info('Rel1') WHERE column_name = \"bwd_value\" RETURN min"), "3");
    EXPECT_EQ(run(c, "CALL storage_info('test') WHERE node_group_id = 0 AND column_name = 'value' "
                     "RETURN table_type, residency, data_type, num_values"),
        "NODE|IN_MEMORY|INT8|3");
}

TEST(StorageE2E, LdbcPipeDelimited) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    Database db(":memory:", config());
    Connection c(&db);
    auto dir = DATASET + "ldbc-sf01/";
    std::ifstream schema(dir + "schema.cypher");
    for (std::string line; std::getline(schema, line);) {
        if (!line.empty()) {
            run(c, line);
        }
    }
    std::ifstream copies(dir + "copy.cypher");
    for (std::string line; std::getline(copies, line);) {
        if (line.empty()) {
            continue;
        }
        auto pos = line.find("dataset/ldbc-sf01/");
        run(c, line.substr(0, line.find('"') + 1) + dir + line.substr(pos + 18));
    }
    EXPECT_EQ(run(c, "MATCH (c:Comment) RETURN count(*)"), "151043");
    EXPECT_EQ(run(c, "MATCH (a:Person)-[:knows]->(b:Person) RETURN count(*)"), "14073");
    // ddl/ddl_empty.test: AddInt64PropertyWithoutDefault, CopyNodeAfterDropAddColNewGroup.
    run(c, "ALTER TABLE comment ADD random INT64");
    EXPECT_EQ(run(c, "MATCH (c:Comment) return Count(c.random)"), "0");
    Database db2(":memory:", config());
    Connection c2(&db2);
    run(c2, "create node table Comment (id int64, creationDate INT64, locationIP STRING, "
            "browserUsed STRING, content STRING, length INT32, PRIMARY KEY (id))");
    run(c2, "ALTER TABLE Comment DROP length");
    run(c2, "ALTER TABLE Comment ADD size INT64");
    run(c2, "COPY Comment FROM '" + dir + "Comment.csv'");
    EXPECT_EQ(run(c2, "MATCH (n:Comment) WHERE n.id = 1030792151057 return n.size"), "86");
}

// The unmodified tinysnb schema and copy script, movies included (UNION, INT128, TIMESTAMP_*).
TEST(StorageE2E, TinySnbFullSchema) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    TempDir tmp("fullschema");
    auto db = std::make_unique<Database>(tmp.path, config());
    auto conn = std::make_unique<Connection>(db.get());
    auto& c = *conn;
    auto dir = DATASET + "tinysnb/";
    std::ifstream schema(dir + "schema.cypher");
    for (std::string line; std::getline(schema, line);) {
        if (!line.empty()) {
            run(c, line);
        }
    }
    std::ifstream copies(dir + "copy.cypher");
    for (std::string line; std::getline(copies, line);) {
        if (line.empty()) {
            continue;
        }
        auto pos = line.find("dataset/tinysnb/");
        run(c, line.substr(0, line.find('"') + 1) + dir + line.substr(pos + 16));
    }
    checkTinySnb(c);
    EXPECT_EQ(run(c, "MATCH (m:movies) RETURN m.name ORDER BY m.length"),
        "Sóló cón tu párejâ\nRoma\nThe 😂😃🧘🏻‍♂️🌍🌦️🍞🚗 movie");
    // Nanoseconds print in full; the reference cuts them to microseconds (a deliberate difference).
    EXPECT_EQ(run(c, "MATCH (m:movies) WHERE m.length = 298 RETURN m.description.hugedata, "
                     "m.description.release_ns"),
        "-15|2011-02-11 16:44:22.1234567");
    EXPECT_EQ(run(c, "MATCH (o:organisation) RETURN o.info ORDER BY o.ID"), "3.12\nabcd\n2023-12-15");
    EXPECT_EQ(run(c, "MATCH (:person)-[e:knows]->(:person) WHERE e.date = date('1950-05-14') "
                     "RETURN count(e.notes)"),
        "4");
    EXPECT_EQ(run(c, "MATCH (:person)-[s:studyAt]->(:organisation) RETURN s.hugedata ORDER BY s.hugedata"),
        "-1844674407370955161511\n-15\n1844674407370955161811111111");
    // The new types survive the WAL (no checkpoint yet) and then a checkpoint.
    for (int round = 0; round < 2; round++) {
        conn.reset();
        db.reset();
        db = std::make_unique<Database>(tmp.path, config());
        conn = std::make_unique<Connection>(db.get());
        checkTinySnb(*conn);
        EXPECT_EQ(run(*conn, "MATCH (o:organisation) RETURN o.info ORDER BY o.ID"),
            "3.12\nabcd\n2023-12-15");
        EXPECT_EQ(run(*conn, "MATCH (m:movies) RETURN count(*)"), "3");
    }
}

// The reference corpus' FSM_INFO cases (rel_group/basic.test DropReclaim, transaction/ddl
// DropNodeTableRollbackRecovery): dropped data shows up as freed pages after a checkpoint.
TEST(StorageE2E, FreedSpaceAndFileGarbage) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    TempDir tmp("fsm");
    auto dataFiles = [&] {
        size_t n = 0;
        for (auto& e : std::filesystem::directory_iterator(tmp.path + "/data")) {
            (void)e;
            n++;
        }
        return n;
    };
    {
        Database db(tmp.path, config());
        Connection c(&db);
        createTinySnb(c);
        EXPECT_EQ(run(c, "CALL fsm_info() RETURN *"), "");
        run(c, "BEGIN TRANSACTION");
        run(c, "DROP TABLE knows");
        run(c, "ROLLBACK");
        run(c, "CHECKPOINT");
        EXPECT_EQ(run(c, "CALL fsm_info() RETURN *"), "");
        auto before = dataFiles();
        run(c, "DROP TABLE knows");
        run(c, "CHECKPOINT");
        EXPECT_EQ(run(c, "CALL fsm_info() RETURN sum(num_pages) > 0"), "true");
        EXPECT_EQ(run(c, "CALL fsm_info() RETURN count(*) <= 1"), "true");
        EXPECT_LT(dataFiles(), before); // the dropped table's files are gone
        run(c, "ALTER TABLE person DROP fName");
    }
    // Persisted, and the dropped column counts after the close-time checkpoint.
    Database db(tmp.path, config());
    Connection c(&db);
    EXPECT_EQ(run(c, "CALL fsm_info() RETURN sum(num_pages) > 0"), "true");
    EXPECT_EQ(run(c, "MATCH (p:person) RETURN count(*)"), "8");
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(tmp.path),
                  std::filesystem::directory_iterator{}) > 0,
        true);
    EXPECT_FALSE(std::filesystem::exists(tmp.path + "/manifest-1"));
}

// Sequence-backed defaults as in the reference (ddl/sequence.test, copy/copy_pk_serial.test).
TEST(StorageE2E, SequenceDefaults) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE test(id SERIAL, PRIMARY KEY(id))");
    run(c, "COPY test FROM \"" + DATASET + "large-serial/serialtable0.csv\"");
    EXPECT_EQ(run(c, "MATCH (t:test) RETURN sum(t.id)"), "431985");
    EXPECT_EQ(run(c, "RETURN currval('test_id_serial')"), "929");
    run(c, "CREATE (:test)");
    EXPECT_EQ(run(c, "MATCH (t:test) RETURN max(t.id)"), "930");
    run(c, "CREATE SEQUENCE seq START 5");
    run(c, "CREATE NODE TABLE t2(id INT64, w INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:t2 {id: 1, w: 10})");
    run(c, "CREATE (:t2 {id: 2, w: 20})");
    run(c, "ALTER TABLE t2 ADD z INT64 DEFAULT nextval('seq')");
    EXPECT_EQ(run(c, "MATCH (t:t2) RETURN t.id, t.z ORDER BY t.id"), "1|5\n2|6");
    run(c, "CREATE (:t2 {id: 3, w: 30})"); // z drawn from the sequence
    EXPECT_EQ(run(c, "MATCH (t:t2) WHERE t.id = 3 RETURN t.z"), "7");
    run(c, "CREATE REL TABLE r(FROM t2 TO t2, k INT64)");
    auto msg = fail(c, "ALTER TABLE r ADD x INT64 DEFAULT nextval('seq')");
    EXPECT_NE(msg.find("non-constant default"), std::string::npos) << msg;
    // TR-18: values handed out are not returned by a rollback.
    run(c, "BEGIN TRANSACTION");
    EXPECT_EQ(run(c, "RETURN nextval('seq')"), "8");
    run(c, "ROLLBACK");
    EXPECT_EQ(run(c, "RETURN nextval('seq')"), "9");
    EXPECT_EQ(run(c, "UNWIND range(1, 3) AS i RETURN nextval('seq') ORDER BY 1"), "10\n11\n12");
}

// Corpus cases routed to storage by the issue ledger (transaction/, copy/, ddl/).
TEST(StorageE2E, ReferenceCorpusCases) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    Database db(":memory:", config());
    Connection c(&db);
    // transaction/basic.test CommitAfterCheckPoint
    run(c, "BEGIN TRANSACTION");
    fail(c, "CHECKPOINT");
    EXPECT_NE(fail(c, "COMMIT").find("No active transaction"), std::string::npos);
    // transaction/concurrency/ddl_serial_execution.test DropTableRollback
    run(c, "CREATE NODE TABLE t(a INT32, b INT32, PRIMARY KEY(a))");
    run(c, "BEGIN TRANSACTION");
    run(c, "DROP TABLE t");
    fail(c, "CALL table_info('t') RETURN *");
    EXPECT_NE(run(c, "CALL table_info('t') RETURN *"), "");
    // transaction/ddl/sequence.test SequenceReadTrxError
    run(c, "CREATE SEQUENCE before");
    run(c, "BEGIN TRANSACTION READ ONLY");
    fail(c, "RETURN nextval('before')");
    EXPECT_NE(fail(c, "BEGIN TRANSACTION READ ONLY").find("already has an active transaction"),
        std::string::npos);
    run(c, "CREATE SEQUENCE after");
    // copy/mismatch_from_to.test MismatchFromToType: INT64 Parquet keys into STRING keys
    run(c, "CREATE NODE TABLE N2 (id STRING PRIMARY KEY)");
    run(c, "CREATE (:N2 {id:'Waterloo'}), (:N2 {id:'Kitchener'}), (:N2 {id:'Guelph'})");
    run(c, "CREATE (:N2 {id:'150000'}), (:N2 {id:'200000'}), (:N2 {id:'75000'})");
    run(c, "CREATE REL TABLE R2 (FROM N2 TO N2)");
    run(c, "COPY R2 FROM '" + DATASET + "demo-db/parquet/city.parquet'");
    EXPECT_EQ(run(c, "MATCH (a:N2)-[:R2]->(b:N2) RETURN a.id, b.id ORDER BY a.id"),
        "Guelph|75000\nKitchener|200000\nWaterloo|150000");
    // copy/copy_map_with_duplicate_key.test
    run(c, "CREATE NODE TABLE person(id INT64, m MAP(STRING, INT64), PRIMARY KEY(id))");
    fail(c, "COPY person FROM '" + DATASET + "copy-test/map-copy-error/duplicate-map-key.csv'");
    // exceptions/copy/null_pk.test, invalid_utf8.test
    run(c, "CREATE NODE TABLE p2(ID STRING, PRIMARY KEY(ID))");
    fail(c, "COPY p2 FROM \"" + DATASET + "copy-fault-tests/null-pk/vPerson.csv\"");
    fail(c, "COPY p2 FROM \"" + DATASET + "copy-fault-tests/invalid-utf8/invalid-utf8.csv\"(IGNORE_ERRORS=true)");
    // A rel created without property values on the full tinysnb knows (UNION, MAP, STRUCT).
    run(c, "CREATE NODE TABLE pp(ID INT64, PRIMARY KEY(ID))");
    run(c, "CREATE REL TABLE kk(FROM pp TO pp, notes UNION(firstmet DATE, type INT16, comment "
           "STRING), someMap MAP(STRING, STRING), summary STRUCT(locations STRING[]))");
    run(c, "CREATE (:pp {ID: 1}), (:pp {ID: 2})");
    run(c, "MATCH (a:pp), (b:pp) WHERE a.ID = 1 AND b.ID = 2 CREATE (a)-[:kk]->(b)");
    EXPECT_EQ(run(c, "MATCH (:pp)-[e:kk]->(:pp) RETURN count(*)"), "1");
}

// GM-05 / GM-08 in queries: zone maps skip segments, the scan prefetches the next one.
TEST(StorageE2E, ZoneMapPruningInScans) {
    TempDir tmp("zonemap");
    {
        Database db(tmp.path, config());
        Connection c(&db);
        run(c, "CREATE NODE TABLE T(id INT64, v INT64, s STRING, PRIMARY KEY(id))");
        // 3 segments of 2^20 rows (ids ascending, so each segment covers one id range).
        run(c, "UNWIND range(0, 3145727) AS i CREATE (:T {id: i, v: i % 7, s: CASE WHEN i < 10 "
               "THEN 'x' ELSE NULL END})");
    } // checkpoint on close: the reopened database reads segments from files
    Database db(tmp.path, config());
    Connection c(&db);
    // Segments the scans read, as PROFILE shows them (conditions run inside the scan, so its row
    // count is what passed them).
    auto scanSegments = [&](const std::string& q) {
        auto r = c.query(q);
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        std::string segments;
        for (const auto& op : r->impl().profile) {
            if (op.name == "ScanTable") {
                auto at = op.details.find("segments ");
                EXPECT_NE(at, std::string::npos) << op.details;
                segments += at == std::string::npos ? "" : op.details.substr(at + 9, op.details.find_first_of(" ]", at + 9) - at - 9);
            }
        }
        return std::make_pair(r->toString(), segments);
    };
    auto [count, segments] = scanSegments("MATCH (t:T) WHERE t.id < 100 RETURN count(*)");
    EXPECT_EQ(count, "100");
    EXPECT_EQ(segments, "1/3"); // only the first segment
    std::tie(count, segments) = scanSegments("MATCH (t:T) WHERE 3000000 <= t.id RETURN count(*)");
    EXPECT_EQ(count, "145728");
    EXPECT_EQ(segments, "1/3");
    std::tie(count, segments) = scanSegments("MATCH (t:T) WHERE t.s IS NOT NULL RETURN count(*)");
    EXPECT_EQ(count, "10");
    EXPECT_EQ(segments, "1/3");
    std::tie(count, segments) = scanSegments("MATCH (t:T) WHERE t.v = 3 RETURN count(*)");
    EXPECT_EQ(count, "449390");
    EXPECT_EQ(segments, "3/3"); // no pruning possible
    EXPECT_EQ(run(c, "MATCH (t:T) WHERE t.id = 2000000 RETURN t.v"), "2");
}
