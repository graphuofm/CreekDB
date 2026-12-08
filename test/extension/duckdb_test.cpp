// The duckdb extension (guide/09 XT-62) through creekdb::Connection: ATTACH (dbtype duckdb), then
// ATTACHED_SCAN / SQL_QUERY / CLEAR_ATTACHED_DB_CACHE.
#include <duckdb.h>

#include "connector_test.h"

namespace creekdb::extension::test {
namespace {

class DuckDbTest : public ConnectorTest {
protected:
    static void SetUpTestSuite() {
        ConnectorTest::SetUpTestSuite();
        path_ = (dir_ / "shop.duckdb").string();
        execute({
            "CREATE TABLE item (id INTEGER, name VARCHAR, price DECIMAL(10, 2), weight DOUBLE, added DATE, "
            "seen TIMESTAMP, tags VARCHAR[], dims STRUCT(w INTEGER, h INTEGER), big HUGEINT, flag BOOLEAN, "
            "u UUID, tiny TINYINT, ub UBIGINT)",
            "INSERT INTO item VALUES (1, 'pen', 1.25, 0.5, DATE '2024-01-02', TIMESTAMP '2024-01-02 03:04:05.123456', "
            "['a', 'b'], {'w': 1, 'h': 2}, 12345678901234567890, true, 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', -3, "
            "18446744073709551615)",
            "INSERT INTO item VALUES (2, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
            "CREATE SCHEMA archive",
            "CREATE TABLE archive.old (k BIGINT)",
            "INSERT INTO archive.old SELECT range FROM range(100000)",
            "CREATE VIEW cheap AS SELECT name FROM item WHERE price < 2",
            "CREATE TYPE mood AS ENUM ('sad', 'ok', 'happy')",
            "CREATE TABLE odd (id INTEGER, m mood, wait INTERVAL, t TIME, kv MAP(VARCHAR, INTEGER), tz TIMESTAMPTZ, "
            "nested STRUCT(a INTEGER, w INTERVAL))",
            "INSERT INTO odd VALUES (1, 'happy', INTERVAL 1 DAY, TIME '03:04:05', MAP {'a': 1}, "
            "TIMESTAMPTZ '2024-01-02 03:04:05+00', {'a': 2, 'w': INTERVAL 2 HOUR})",
            "INSERT INTO odd VALUES (2, NULL, NULL, NULL, NULL, NULL, NULL)",
        });
    }
    static void execute(const std::vector<std::string>& statements) {
        duckdb_database db;
        duckdb_connection con;
        ASSERT_EQ(duckdb_open(path_.c_str(), &db), DuckDBSuccess);
        ASSERT_EQ(duckdb_connect(db, &con), DuckDBSuccess);
        for (const auto& s : statements) {
            duckdb_result result;
            EXPECT_EQ(duckdb_query(con, s.c_str(), &result), DuckDBSuccess) << s << ": " << duckdb_result_error(&result);
            duckdb_destroy_result(&result);
        }
        duckdb_disconnect(&con);
        duckdb_close(&db);
    }
    static inline std::string path_;
};

TEST_F(DuckDbTest, AttachScanQuery) {
    EXPECT_EQ(run("LOAD duckdb"), "Extension: duckdb has been loaded.");
    EXPECT_EQ(run("ATTACH '" + path_ + "' AS d (dbtype duckdb)"), "Attached database successfully.");
    EXPECT_EQ(rows("LOAD FROM d.item RETURN id ORDER BY id"), (Rows{{"1"}, {"2"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('d.item') RETURN id, name, price, weight, added, seen, tags, dims, big, flag, "
                   "u, tiny, ub"),
              (Rows{{"1", "pen", "1.25", "0.5", "2024-01-02", "2024-01-02 03:04:05.123456", "[a, b]", "{w: 1, h: 2}",
                     "12345678901234567890", "true", "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11", "-3",
                     "18446744073709551615"},
                    {"2", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL",
                     "NULL"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('d.item') RETURN typeof(id), typeof(price), typeof(seen), typeof(tags), "
                   "typeof(dims), typeof(big), typeof(tiny), typeof(ub) LIMIT 1"),
              (Rows{{"INT32", "DECIMAL(10, 2)", "TIMESTAMP", "STRING[]", "STRUCT(w INT32, h INT32)", "DECIMAL(38, 0)",
                     "INT8", "UINT64"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('d.archive.old') RETURN count(*), sum(k)"), (Rows{{"100000", "4999950000"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('d.cheap') RETURN *"), (Rows{{"pen"}}));
    // Review W16: ENUM, INTERVAL, TIME, MAP and nested INTERVAL columns are read as text; TIMESTAMPTZ stays a timestamp.
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('d.odd') RETURN id, m, wait, t, kv, nested ORDER BY id"),
              (Rows{{"1", "happy", "1 day", "03:04:05", "{a=1}", "{'a': 2, 'w': 02:00:00}"},
                    {"2", "NULL", "NULL", "NULL", "NULL", "NULL"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('d.odd') RETURN typeof(m), typeof(wait), typeof(tz) LIMIT 1"),
              (Rows{{"STRING", "STRING", "TIMESTAMP"}}));
    EXPECT_EQ(rows("CALL SQL_QUERY('d', 'SELECT k % 3 AS g, count(*) AS c FROM archive.old GROUP BY g ORDER BY g') "
                   "RETURN *"),
              (Rows{{"0", "33334"}, {"1", "33333"}, {"2", "33333"}}));
    EXPECT_EQ(rows("CALL CLEAR_ATTACHED_DB_CACHE() RETURN *"), (Rows{{"All attached database caches have been cleared."}}));
    EXPECT_NE(error("CALL ATTACHED_SCAN('d.nothere') RETURN *").find("nothere"), std::string::npos);
    EXPECT_NE(error("CALL SQL_QUERY('d', 'INSERT INTO item (id) VALUES (3)') RETURN *").find("read-only"),
              std::string::npos);
    // Review S3: DuckDB SQL cannot reach the host's files or the network.
    EXPECT_NE(error("CALL SQL_QUERY('d', 'SELECT content FROM read_text(\\'/etc/passwd\\')') RETURN *")
                  .find("disabled by configuration"),
              std::string::npos);
    EXPECT_NE(error("CALL SQL_QUERY('d', 'SELECT * FROM glob(\\'/**\\')') RETURN *"), "<no error>");
    EXPECT_NE(error("CALL SQL_QUERY('d', 'INSTALL httpfs') RETURN *"), "<no error>");
    EXPECT_NE(error("CALL SQL_QUERY('d', 'SET enable_external_access = true') RETURN *"), "<no error>");
    EXPECT_EQ(rows("CALL SQL_QUERY('d', 'SELECT count(*) AS c FROM item') RETURN *"), (Rows{{"2"}}));
    EXPECT_EQ(run("DETACH d"), "Detached database successfully.");
}

} // namespace
} // namespace creekdb::extension::test
