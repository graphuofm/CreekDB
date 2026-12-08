// The postgres extension (guide/09 XT-63) through creekdb::Connection, against a PostgreSQL server
// the test starts in a temporary directory (binaries from $CREEKDB_TEST_POSTGRES_BIN, default the
// conda env creekdb-pg under $CREEKDB_CONDA_ROOT, itself by default ~/miniforge3; the test is skipped
// without them).
#include <libpq-fe.h>

#include <cstdio>
#include <sys/wait.h>

#include "connector_test.h"

namespace creekdb::extension::test {
namespace {

std::string postgresBin() {
    if (const char* bin = std::getenv("CREEKDB_TEST_POSTGRES_BIN"); bin && *bin) {
        return bin;
    }
    if (const char* root = std::getenv("CREEKDB_CONDA_ROOT"); root && *root) {
        return std::string(root) + "/envs/creekdb-pg/bin";
    }
    const char* home = std::getenv("HOME");
    return std::string(home ? home : "") + "/miniforge3/envs/creekdb-pg/bin";
}

int shell(const std::string& command) {
    const int status = std::system(command.c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

class PostgresTest : public ConnectorTest {
protected:
    static void SetUpTestSuite() {
        ConnectorTest::SetUpTestSuite();
        bin_ = postgresBin();
        if (!std::filesystem::exists(bin_ + "/pg_ctl")) {
            return;
        }
        data_ = (dir_ / "pgdata").string();
        port_ = 20000 + static_cast<int>(getpid() % 20000);
        ASSERT_EQ(shell(bin_ + "/initdb -D " + data_ + " -U postgres --auth=trust -E UTF8 >" + data_ + ".log 2>&1"), 0);
        ASSERT_EQ(shell(bin_ + "/pg_ctl -D " + data_ + " -w -l " + data_ + ".server.log -o \"-p " + std::to_string(port_) +
                        " -k " + dir_.string() + " -c listen_addresses=''\" start >/dev/null"),
                  0);
        started_ = true;
        execute("postgres", {"CREATE DATABASE shop"});
        execute("shop", {
            "CREATE TABLE item (id int4 PRIMARY KEY, name varchar(20), price numeric(10, 2), weight float8, "
            "small int2, big int8, ok bool, added date, seen timestamp, seen_tz timestamptz, wait interval, "
            "u uuid, raw bytea, tags text[], nums int8[], doc jsonb, f4 float4)",
            "INSERT INTO item VALUES (1, 'pen', 1.25, 0.5, -3, 9000000000, true, '2024-01-02', "
            "'2024-01-02 03:04:05.123456', '2024-01-02 05:04:05+02', '1 year 2 months 3 days 04:05:06', "
            "'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', '\\x00ff', ARRAY['a', 'b c', NULL, 'd\"e'], ARRAY[1, NULL, 3], "
            "'{\"k\": [1, 2]}', 1.5)",
            "INSERT INTO item (id) VALUES (2)",
            "CREATE SCHEMA archive",
            "CREATE TABLE archive.old AS SELECT g AS k FROM generate_series(0, 119999) g",
            "CREATE TABLE special (id int4, d date, ts timestamp)",
            "INSERT INTO special VALUES (1, 'infinity', '-infinity'), (2, '2024-01-02', '2024-01-02 03:04:05')",
            "CREATE TABLE grid (g int8[][], w text[][])",
            "INSERT INTO grid VALUES ('{{1,2},{3,4}}', '{{a,b},{c,d}}')",
        });
    }
    static void TearDownTestSuite() {
        if (started_) {
            shell(bin_ + "/pg_ctl -D " + data_ + " -w -m immediate stop >/dev/null");
        }
        ConnectorTest::TearDownTestSuite();
    }
    void SetUp() override {
        if (!started_) {
            GTEST_SKIP() << "no PostgreSQL binaries in " << bin_;
        }
    }
    static std::string connInfo(const std::string& db) {
        return "dbname=" + db + " user=postgres host=" + dir_.string() + " port=" + std::to_string(port_);
    }
    static void execute(const std::string& db, const std::vector<std::string>& statements) {
        PGconn* conn = PQconnectdb(connInfo(db).c_str());
        ASSERT_EQ(PQstatus(conn), CONNECTION_OK) << PQerrorMessage(conn);
        for (const auto& s : statements) {
            PGresult* r = PQexec(conn, s.c_str());
            EXPECT_TRUE(PQresultStatus(r) == PGRES_COMMAND_OK || PQresultStatus(r) == PGRES_TUPLES_OK)
                << s << ": " << PQresultErrorMessage(r);
            PQclear(r);
        }
        PQfinish(conn);
    }

    static inline std::string bin_, data_;
    static inline int port_ = 0;
    static inline bool started_ = false;
};

TEST_F(PostgresTest, AttachScanQuery) {
    EXPECT_EQ(run("LOAD postgres"), "Extension: postgres has been loaded.");
    EXPECT_EQ(run("ATTACH '" + connInfo("shop") + "' AS p (dbtype postgres)"), "Attached database successfully.");
    EXPECT_EQ(rows("LOAD FROM p.item RETURN id ORDER BY id"), (Rows{{"1"}, {"2"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('p.item') RETURN *"),
              (Rows{{"1", "pen", "1.25", "0.5", "-3", "9000000000", "true", "2024-01-02", "2024-01-02 03:04:05.123456",
                     "2024-01-02 03:04:05", "1 year 2 months 3 days 04:05:06", "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
                     "\\x00\\xFF", "[a, b c, , d\"e]", "[1, , 3]", "{\"k\": [1, 2]}", "1.5"},
                    {"2", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL",
                     "NULL", "NULL", "NULL", "NULL", "NULL"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('p.item') RETURN typeof(price), typeof(small), typeof(ok), typeof(seen_tz), "
                   "typeof(wait), typeof(u), typeof(raw), typeof(tags), typeof(nums), typeof(f4) LIMIT 1"),
              (Rows{{"DECIMAL(10, 2)", "INT16", "BOOL", "TIMESTAMP", "INTERVAL", "UUID", "BLOB", "STRING[]", "INT64[]",
                     "FLOAT"}}));
    // More rows than one cursor batch.
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('p.archive.old') RETURN count(*), sum(k)"), (Rows{{"120000", "7199940000"}}));
    EXPECT_EQ(rows("CALL SQL_QUERY('p', 'SELECT k % 2 AS parity, count(*) AS n FROM archive.old GROUP BY 1 ORDER BY 1') "
                   "RETURN *"),
              (Rows{{"0", "60000"}, {"1", "60000"}}));
    EXPECT_NE(error("CALL SQL_QUERY('p', 'DELETE FROM item') RETURN *").find("read-only"), std::string::npos);
    // Review W21: infinite dates and timestamps are NULL here, not a failed scan.
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('p.special') RETURN id, d, ts ORDER BY id"),
              (Rows{{"1", "NULL", "NULL"}, {"2", "2024-01-02", "2024-01-02 03:04:05"}}));
    // Review W15: arrays of two dimensions are refused as such, not read as ['{a', 'b'] or a bare std::exception.
    EXPECT_NE(error("CALL ATTACHED_SCAN('p.grid') RETURN w").find("more than one dimension"), std::string::npos);
    EXPECT_NE(error("CALL ATTACHED_SCAN('p.grid') RETURN g").find("more than one dimension"), std::string::npos);
    // Review M19: duplicate output names are made unique.
    auto dup = connection_->query("CALL SQL_QUERY('p', 'SELECT 1, 1, 2 AS x, 3 AS x') RETURN *");
    ASSERT_TRUE(dup->isSuccess()) << dup->getErrorMessage();
    EXPECT_EQ(dup->getColumnNames(), (std::vector<std::string>{"?column?", "?column?_1", "x", "x_1"}));
    EXPECT_NE(error("CALL ATTACHED_SCAN('p.nothere') RETURN *").find("nothere"), std::string::npos);
    EXPECT_EQ(run("DETACH p"), "Detached database successfully.");
    EXPECT_NE(runError("ATTACH 'host=" + dir_.string() + " port=1 dbname=x' AS q (dbtype postgres)").find("Cannot attach"),
              std::string::npos);
    // Review M22: without an alias, a conninfo string is attached as its dbname (not the socket directory's name).
    EXPECT_EQ(run("ATTACH '" + connInfo("shop") + "' (dbtype postgres)"), "Attached database successfully.");
    EXPECT_EQ(rows("CALL SHOW_ATTACHED_DATABASES() RETURN name"), (Rows{{"shop"}}));
    EXPECT_EQ(run("DETACH shop"), "Detached database successfully.");
}

} // namespace
} // namespace creekdb::extension::test
