// The sqlite extension (guide/09 XT-64) through creekdb::Connection: ATTACH (dbtype sqlite), then
// ATTACHED_SCAN / SQL_QUERY.
#include <sqlite3.h>

#include "connector_test.h"

namespace creekdb::extension::test {
namespace {

class SqliteTest : public ConnectorTest {
protected:
    static void SetUpTestSuite() {
        ConnectorTest::SetUpTestSuite();
        path_ = (dir_ / "people.db").string();
        sqlite3* db = nullptr;
        ASSERT_EQ(sqlite3_open(path_.c_str(), &db), SQLITE_OK);
        std::string sql = R"(
            CREATE TABLE person (id INTEGER PRIMARY KEY, name VARCHAR(20), score REAL, born DATE,
                                 seen TIMESTAMP, active BOOLEAN, photo BLOB, note);
            INSERT INTO person VALUES (1, 'Alice', 1.5, '1990-01-02', '2020-05-06 07:08:09', 1, x'00ff', 'n1');
            INSERT INTO person VALUES (2, 'Bob', NULL, NULL, NULL, 0, NULL, 42);
            INSERT INTO person VALUES (3, 'Zoë', 3, '2001-12-31', '2021-01-01 00:00:00.5', NULL, x'', NULL);
            CREATE TABLE "odd ""name""" (v INTEGER);
            INSERT INTO "odd ""name""" VALUES (7);
            CREATE TABLE bad (v INTEGER);
            INSERT INTO bad VALUES ('text');
            CREATE TABLE huge (v INTEGER);
            INSERT INTO huge VALUES (2.0), (1e300);
            CREATE TABLE times (id INTEGER, d DATE, dt DATETIME, j DATE, jt TIMESTAMP);
            INSERT INTO times VALUES (1, 1700000000, 1700000000, 2460000.5, 2460000.75);
            INSERT INTO times VALUES (2, 1700000000500, 1700000000500, '2024-01-02', '2024-01-02 03:04:05');
            CREATE VIEW adults AS SELECT name FROM person WHERE id < 3;
            CREATE TABLE big (k INTEGER, v TEXT);
            WITH RECURSIVE n(k) AS (SELECT 0 UNION ALL SELECT k + 1 FROM n WHERE k < 49999)
                INSERT INTO big SELECT k, 'v' || k FROM n;
        )";
        char* message = nullptr;
        ASSERT_EQ(sqlite3_exec(db, sql.c_str(), nullptr, nullptr, &message), SQLITE_OK) << message;
        sqlite3_close(db);
    }
    static inline std::string path_;
};

TEST_F(SqliteTest, AttachScanQueryDetach) {
    EXPECT_NE(runError("ATTACH '" + path_ + "' AS s (dbtype sqlite)").find("Did you forget to load the sqlite"),
              std::string::npos);
    EXPECT_EQ(run("LOAD sqlite"), "Extension: sqlite has been loaded.");
    EXPECT_EQ(run("ATTACH '" + path_ + "' AS s (dbtype sqlite)"), "Attached database successfully.");

    EXPECT_EQ(rows("LOAD FROM s.big RETURN count(*)"), (Rows{{"50000"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('s.person') RETURN *"),
              (Rows{{"1", "Alice", "1.5", "1990-01-02", "2020-05-06 07:08:09", "true", "\\x00\\xFF", "n1"},
                    {"2", "Bob", "NULL", "NULL", "NULL", "false", "NULL", "42"},
                    {"3", "Zoë", "3.0", "2001-12-31", "2021-01-01 00:00:00.5", "NULL", "", "NULL"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('s.person') RETURN typeof(id), typeof(name), typeof(score), typeof(born), "
                   "typeof(seen), typeof(active), typeof(photo), typeof(note) LIMIT 1"),
              (Rows{{"INT64", "STRING", "DOUBLE", "DATE", "TIMESTAMP", "BOOL", "BLOB", "STRING"}}));
    // The rows are ordinary query input: filters, aggregates, joins with other sources.
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('s.person') WITH * WHERE born > date('1995-01-01') RETURN name"),
              (Rows{{"Zoë"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('s.big') RETURN count(*), sum(k), max(v)"), (Rows{{"50000", "1249975000", "v9999"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('s.odd \"name\"') RETURN v"), (Rows{{"7"}}));
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('s.adults') RETURN name"), (Rows{{"Alice"}, {"Bob"}}));
    // Review W17: dates stored as Unix seconds / milliseconds or Julian days are read.
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('s.times') RETURN id, d, dt, j, jt ORDER BY id"),
              (Rows{{"1", "2023-11-14", "2023-11-14 22:13:20", "2023-02-25", "2023-02-25 06:00:00"},
                    {"2", "2023-11-14", "2023-11-14 22:13:20.5", "2024-01-02", "2024-01-02 03:04:05"}}));
    // Review W18: a REAL in an INTEGER column must be a whole number in range.
    EXPECT_NE(error("CALL ATTACHED_SCAN('s.huge') RETURN v").find("holds the REAL value"), std::string::npos);
    EXPECT_EQ(rows("CALL SQL_QUERY('s', 'SELECT v FROM huge WHERE v < 3') RETURN *"), (Rows{{"2"}}));
    // Review M19: duplicate output names are made unique.
    auto dup = connection_->query("CALL SQL_QUERY('s', 'SELECT 1, 1, 2 AS x, 3 AS x') RETURN *");
    ASSERT_TRUE(dup->isSuccess()) << dup->getErrorMessage();
    EXPECT_EQ(dup->getColumnNames(), (std::vector<std::string>{"1", "1_1", "x", "x_1"}));
    // Review L4: a failed ATTACH leaves the alias free.
    EXPECT_NE(runError("ATTACH '/nonexistent/dir/x.db' AS z (dbtype sqlite)"), "<no error>");
    EXPECT_EQ(run("ATTACH '" + path_ + "' AS z (dbtype sqlite)"), "Attached database successfully.");
    EXPECT_EQ(run("DETACH z"), "Detached database successfully.");

    EXPECT_EQ(rows("CALL SQL_QUERY('s', \"SELECT id * 2 AS d, name || '!' AS n, 1.5 AS f FROM person ORDER BY id\") "
                   "RETURN *"),
              (Rows{{"2", "Alice!", "1.5"}, {"4", "Bob!", "1.5"}, {"6", "Zoë!", "1.5"}}));
    EXPECT_EQ(rows("CALL SHOW_ATTACHED_DATABASES() RETURN *"), (Rows{{"s", "sqlite"}}));

    EXPECT_NE(error("CALL ATTACHED_SCAN('s.bad') RETURN *").find("holds a TEXT value"), std::string::npos);
    EXPECT_NE(error("CALL ATTACHED_SCAN('s.nothere') RETURN *").find("does not exist"), std::string::npos);
    EXPECT_NE(error("CALL SQL_QUERY('s', 'SELEC 1') RETURN *").find("SQLite"), std::string::npos);
    EXPECT_NE(error("CALL SQL_QUERY('s', 'DELETE FROM person') RETURN *").find("readonly"), std::string::npos);

    // USE makes the alias the default for unqualified names.
    EXPECT_EQ(run("USE s"), "Used database successfully.");
    EXPECT_EQ(rows("CALL ATTACHED_SCAN('person') RETURN count(*)"), (Rows{{"3"}}));
    EXPECT_EQ(run("DETACH s"), "Detached database successfully.");
    EXPECT_NE(error("CALL ATTACHED_SCAN('s.person') RETURN *").find("s"), std::string::npos);
    EXPECT_NE(runError("ATTACH '" + (dir_ / "missing" / "x.db").string() + "' AS m (dbtype sqlite)").find("Cannot attach"),
              std::string::npos);
}

} // namespace
} // namespace creekdb::extension::test
