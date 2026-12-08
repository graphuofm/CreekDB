package org.creekdb;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.SQLFeatureNotSupportedException;
import java.sql.Statement;
import java.sql.Types;
import java.time.Instant;
import java.time.LocalDate;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.creekdb.jdbc.CreekdbJdbcStatement;

/**
 * Driver test of the Java binding, on the GPU with a database on disk. Run by ctest as bindings.java
 * through tools/bindings/run_driver_test.sh, which sets CREEKDB_TEST_DATA and CREEKDB_TEST_DIR.
 */
public final class DriverTest {
    private static void check(boolean condition, String what) {
        if (!condition) {
            throw new AssertionError(what);
        }
    }

    private static void same(Object actual, Object expected) {
        boolean equal = actual instanceof byte[] a && expected instanceof byte[] b
                ? Arrays.equals(a, b) : java.util.Objects.equals(actual, expected);
        if (!equal) {
            throw new AssertionError("expected <" + expected + "> but got <" + actual + ">");
        }
    }

    private static void fails(Runnable call, String messagePart) {
        try {
            call.run();
        } catch (CreekdbException e) {
            check(e.getMessage().contains(messagePart), "wrong message: " + e.getMessage());
            return;
        }
        throw new AssertionError("expected a failure mentioning " + messagePart);
    }

    private interface SqlCall {
        void run() throws SQLException;
    }

    private static void sqlFails(SqlCall call) {
        try {
            call.run();
        } catch (SQLException e) {
            check(e.getMessage() != null && !e.getMessage().isEmpty(), "an SQLException without a message");
            return;
        }
        throw new AssertionError("expected an SQLException");
    }

    public static void main(String[] args) throws Exception {
        String data = System.getenv("CREEKDB_TEST_DATA");
        String dir = System.getenv("CREEKDB_TEST_DIR");
        nativeApi(dir + "/db", data);
        jdbc(dir + "/db", data);
        System.out.println("bindings.java passed, library version " + Database.version());
    }

    private static Database.Options options() {
        return new Database.Options().gpuMemoryLimit(1L << 30);
    }

    private static void nativeApi(String path, String data) {
        try (Database db = new Database(path, options()); Connection conn = db.connect()) {
            // Create and load.
            conn.query("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, score DOUBLE, born DATE)").close();
            conn.query("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)").close();
            conn.query("COPY Person FROM '" + data + "/person.csv' (HEADER=true)").close();
            conn.query("COPY Knows FROM '" + data + "/knows.csv' (HEADER=true)").close();

            // Query: rows, columns, types.
            try (QueryResult r = conn.query(
                    "MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name AS a, b.name AS b, k.since AS since ORDER BY since")) {
                same(r.numRows(), 4L);
                same(r.columnNames(), List.of("a", "b", "since"));
                same(r.columnType(2), "INT64");
                same(r.rows().get(0), List.of("Ada", "Bob", 2010L));
                same(r.value(3, 1), "Dee");
                check(r.executionTimeMs() >= 0 && r.compileTimeMs() >= 0, "times");
                check(r.toString().contains("Ada|Bob|2010"), r.toString());
                check(r.next(), "first row");
                same(r.get(0), "Ada");
                same(r.getText(2), "2010");
                r.reset();
                int rows = 0;
                while (r.next()) {
                    rows++;
                }
                same(rows, 4);
                fails(() -> r.get(0), "not on a row");
            }

            // Value types.
            try (QueryResult r = conn.query("RETURN NULL AS n, true AS b, CAST(7 AS INT8) AS i8, CAST(250 AS UINT8) AS u8, "
                    + "9007199254740993 AS big, CAST(18446744073709551615 AS UINT64) AS u64, "
                    + "CAST(-170141183460469231731687303715884105728 AS INT128) AS i128, "
                    + "CAST(1.5 AS FLOAT) AS f, 2.25 AS d, CAST('12.50' AS DECIMAL(6,2)) AS dec, 'tëxt😀' AS s, BLOB('ab') AS bin, "
                    + "UUID('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11') AS id, DATE('2024-02-29') AS day, "
                    + "TIMESTAMP('2024-02-29 12:00:00.123456') AS ts, INTERVAL('1 month 2 days') AS iv, [1, 2, 3] AS l, "
                    + "{x: 1, y: 'two'} AS st, MAP(['k'], [1]) AS m")) {
                r.next();
                same(r.get(0), null);
                same(r.get(1), true);
                same(r.get(2), (byte) 7);
                same(r.get(3), (short) 250);
                same(r.get(4), 9007199254740993L);
                same(r.get(5), new BigInteger("18446744073709551615"));
                same(r.get(6), new BigInteger("-170141183460469231731687303715884105728"));
                same(r.get(7), 1.5f);
                same(r.get(8), 2.25);
                same(r.get(9), new BigDecimal("12.50"));
                same(r.get(10), "tëxt😀");
                same(r.get(11), new byte[] {97, 98});
                same(r.get(12), UUID.fromString("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"));
                same(r.get(13), LocalDate.of(2024, 2, 29));
                same(r.get(14), Instant.parse("2024-02-29T12:00:00.123456Z"));
                same(r.get(15), new Values.Interval(1, 2, 0));
                same(r.get(16), List.of(1L, 2L, 3L));
                same(r.get(17), Map.of("x", 1L, "y", "two"));
                same(r.get(18), List.of(Map.of("key", "k", "value", 1L)));
            }

            // A node, a relationship, a path.
            try (QueryResult r = conn.query(
                    "MATCH p = (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 1 AND b.id = 2 RETURN a, k, p, id(a)")) {
                r.next();
                Map<?, ?> node = (Map<?, ?>) r.get(0);
                same(node.get("name"), "Ada");
                same(node.get("_LABEL"), "Person");
                same(((Map<?, ?>) r.get(1)).get("since"), 2010L);
                same(((List<?>) ((Map<?, ?>) r.get(2)).get("_NODES")).size(), 2);
                same(((Values.InternalId) r.get(3)).offset(), 0L);
            }

            // Prepared statement with parameters.
            try (PreparedStatement byAge = conn.prepare("MATCH (p:Person) WHERE p.age >= $min RETURN p.name ORDER BY p.id")) {
                same(conn.execute(byAge, Map.of("min", 35)).rows(), List.of(List.of("Ada"), List.of("Cid")));
                same(conn.execute(byAge, Map.of("$min", 40L)).rows(), List.of(List.of("Cid")));
                byAge.bind("min", 100);
                same(conn.execute(byAge).numRows(), 0L);
                byAge.clearBindings();

                // A batch: one execution for all the sets, with the column q.
                byAge.addBatch(Map.of("min", 35)).addBatch(Map.of("min", 40)).addBatch(Map.of("min", 100));
                same(byAge.batchSize(), 3L);
                try (QueryResult batch = conn.executeBatch(byAge)) {
                    same(batch.columnNames(), List.of("q", "p.name"));
                    same(batch.rows(), List.of(List.of(0L, "Ada"), List.of(0L, "Cid"), List.of(1L, "Cid")));
                }
                same(byAge.batchSize(), 0L);
            }

            // Each parameter type reaches the engine and comes back with the same value.
            try (PreparedStatement echo = conn.prepare("RETURN $v AS v")) {
                for (Object v : new Object[] {true, (byte) 7, (short) 8, 9, 10L, 1.5f, 2.5, "héllo😀", new byte[] {1, 0, (byte) 255},
                        new BigInteger("18446744073709551615"), new BigInteger("-170141183460469231731687303715884105728"),
                        new BigInteger("340282366920938463463374607431768211455"), LocalDate.of(2000, 2, 29),
                        Instant.parse("1969-12-31T23:59:59.999999Z"), Instant.parse("2024-01-02T03:04:05.123456789Z"),
                        new Values.Interval(1, 2, 3), List.of(1L, 2L), List.of("a", "b")}) {
                    same(conn.execute(echo, Map.of("v", v)).value(0, 0), v);
                }
                same(conn.execute(echo.bind("v", null)).value(0, 0), null);
                Map<String, Object> struct = new java.util.LinkedHashMap<>();
                struct.put("a", 1L);
                struct.put("b", "x");
                same(conn.execute(echo, Map.of("v", struct)).value(0, 0), struct);
                fails(() -> echo.bind("v", new Object()), "cannot be a parameter");
                fails(() -> echo.bind("v", "a\0b"), "NUL");
            }

            // Several statements in one call; a write.
            try (QueryResult r = conn.query("RETURN 1 AS a; RETURN 2 AS b")) {
                check(r.hasNextResult(), "second statement");
                same(r.nextResult().value(0, 0), 2L);
            }
            conn.query("CREATE (:Person {id: 5, name: 'Eve', age: 22})").close();

            // Errors carry the database's message.
            fails(() -> conn.query("MATCH (p:Person RETURN p"), "Parser");
            fails(() -> conn.query("MATCH (p:Nope) RETURN p"), "Nope");
            fails(() -> conn.prepare("MATCH (p:Nope) WHERE p.x = $x RETURN p"), "Nope");
            fails(() -> conn.query("CREATE (:Person {id: 5, name: 'dup'})"), "5");

            // Closing a parent closes the children.
            QueryResult open = conn.query("RETURN 1");
            PreparedStatement prepared = conn.prepare("RETURN 1");
            conn.close();
            fails(open::numRows, "closed");
            fails(prepared::batchSize, "closed");
            fails(() -> conn.query("RETURN 1"), "closed");
        }
        fails(() -> new Database("/proc/nope/db", options()), "");
    }

    private static long count(Statement s) throws SQLException {
        try (ResultSet rs = s.executeQuery("MATCH (p:Person) RETURN count(*)")) {
            check(rs.next(), "a row");
            return rs.getLong(1);
        }
    }

    // JDBC on the directory the native API just closed: this is also the reopen check.
    private static void jdbc(String path, String data) throws SQLException {
        String url = "jdbc:creekdb:" + path + "?gpuMemoryLimit=" + (1L << 30);
        same(DriverManager.getDriver(url).getClass().getSimpleName(), "CreekdbDriver"); // found by ServiceLoader
        try (java.sql.Connection c = DriverManager.getConnection(url); Statement s = c.createStatement()) {
            same(s.getConnection(), c);
            same(c.getMetaData().getDatabaseProductName(), "creekdb");
            same(c.getMetaData().getDatabaseProductVersion(), Database.version());

            try (ResultSet rs = s.executeQuery(
                    "MATCH (p:Person) RETURN p.id AS id, p.name AS name, p.age AS age, p.score AS score, p.born AS born ORDER BY id")) {
                java.sql.ResultSetMetaData meta = rs.getMetaData();
                same(meta.getColumnCount(), 5);
                same(meta.getColumnName(2), "name");
                same(meta.getColumnType(1), Types.BIGINT);
                same(meta.getColumnType(4), Types.DOUBLE);
                same(meta.getColumnTypeName(2), "STRING");
                check(rs.next(), "first row");
                same(rs.getLong(1), 1L);
                same(rs.getInt("id"), 1);
                same(rs.getString("name"), "Ada");
                same(rs.getInt(3), 36);
                same(rs.getDouble("score"), 9.5);
                same(rs.getBigDecimal("score"), new BigDecimal("9.5"));
                same(rs.getDate("born").toString(), "1990-12-10");
                same(rs.getObject("born", LocalDate.class), LocalDate.of(1990, 12, 10));
                rs.next();
                rs.next(); // Cid has no score
                same(rs.getDouble("score"), 0.0);
                check(rs.wasNull(), "wasNull");
                same(rs.getObject("score"), null);
                same(rs.getString("score"), null);
                check(rs.getInt("id") == 3 && !rs.wasNull(), "wasNull after a value");
                rs.next();
                rs.next();
                same(rs.getString("name"), "Eve"); // written through the native API, before the reopen
                check(!rs.next(), "five rows");
                sqlFails(() -> rs.getString("no such column"));
                sqlFails(() -> rs.getRow()); // not implemented: SQLFeatureNotSupportedException
            }

            // Numeric ranges are checked.
            try (ResultSet rs = s.executeQuery("RETURN 300 AS v, 2.5 AS d")) {
                rs.next();
                same(rs.getShort(1), (short) 300);
                sqlFails(() -> rs.getByte(1));
                sqlFails(() -> rs.getLong(2));
            }

            // Positional parameters are the distinct $names in order; literals and comments don't count.
            try (java.sql.PreparedStatement ps = c.prepareStatement(
                    "MATCH (p:Person) /* $notThis */ WHERE p.age >= $min AND p.name <> $skip AND p.age >= $min "
                            + "RETURN p.name, '$nor this' AS lit ORDER BY p.id")) {
                ps.setInt(1, 30);
                ps.setString(2, "Cid");
                try (ResultSet rs = ps.executeQuery()) {
                    check(rs.next(), "row");
                    same(rs.getString(1), "Ada");
                    same(rs.getString("lit"), "$nor this");
                    check(rs.next(), "row");
                    same(rs.getString(1), "Dee");
                    check(!rs.next(), "two rows");
                }
                sqlFails(() -> ps.setInt(3, 1));
                ps.unwrap(CreekdbJdbcStatement.class).setNamed("min", 100);
                try (ResultSet rs = ps.executeQuery()) {
                    check(!rs.next(), "no rows");
                }

                // A batch.
                ps.setInt(1, 30);
                ps.setString(2, "Cid");
                ps.addBatch();
                ps.setInt(1, 40);
                ps.setString(2, "x");
                ps.addBatch();
                int[] counts = ps.executeBatch();
                same(counts.length, 2);
                same(counts[0], Statement.SUCCESS_NO_INFO);
                try (ResultSet rs = ps.getResultSet()) {
                    same(rs.getMetaData().getColumnName(1), "q");
                    rs.next();
                    same(rs.getLong("q"), 0L);
                    same(rs.getString(2), "Ada");
                    rs.next();
                    same(rs.getLong("q"), 0L);
                    same(rs.getString(2), "Dee");
                    rs.next();
                    same(rs.getLong("q"), 1L);
                    same(rs.getString(2), "Cid");
                    check(!rs.next(), "three rows");
                }
                sqlFails(ps::executeBatch); // the batch is empty now

                // Other setters.
                ps.clearParameters();
                ps.setNull(1, Types.BIGINT);
                ps.setObject(2, "x");
                try (ResultSet rs = ps.executeQuery()) {
                    check(!rs.next(), "a comparison with NULL matches nothing");
                }
            }
            try (java.sql.PreparedStatement ps = c.prepareStatement("RETURN $a AS a, $b AS b, $c AS c, $d AS d")) {
                ps.setBoolean(1, true);
                ps.setDouble(2, 2.5);
                ps.setDate(3, java.sql.Date.valueOf("2024-02-29"));
                ps.setTimestamp(4, java.sql.Timestamp.valueOf(java.time.LocalDateTime.of(2024, 1, 1, 0, 0, 0, 123456000)));
                try (ResultSet rs = ps.executeQuery()) {
                    rs.next();
                    check(rs.getBoolean(1), "bool");
                    same(rs.getDouble(2), 2.5);
                    same(rs.getDate(3).toString(), "2024-02-29");
                    same(rs.getTimestamp(4).getNanos(), 123456000);
                }
            }

            // Several statements.
            check(s.execute("RETURN 1 AS a; RETURN 2 AS b"), "a result set");
            same(s.getUpdateCount(), -1);
            check(s.getMoreResults(), "second statement");
            try (ResultSet rs = s.getResultSet()) {
                rs.next();
                same(rs.getInt("b"), 2);
            }
            check(!s.getMoreResults(), "no third statement");
            same(s.getResultSet(), null);

            // Transactions.
            check(c.getAutoCommit(), "auto-commit by default");
            sqlFails(c::commit);
            c.setAutoCommit(false);
            s.executeUpdate("CREATE (:Person {id: 6, name: 'Fay', age: 50})");
            same(count(s), 6L);
            c.rollback();
            same(count(s), 5L);
            s.executeUpdate("CREATE (:Person {id: 6, name: 'Fay', age: 50})");
            c.commit();
            c.setAutoCommit(true);
            same(count(s), 6L);

            // Errors are SQLExceptions with the database's message; what isn't there says so.
            sqlFails(() -> s.executeQuery("MATCH (p:Person RETURN p"));
            sqlFails(() -> c.prepareStatement("MATCH (p:Nope) RETURN p"));
            try {
                c.createBlob();
                throw new AssertionError("createBlob should not be supported");
            } catch (SQLFeatureNotSupportedException e) {
                check(e.getMessage().contains("createBlob"), e.getMessage());
            }
            check(c.isWrapperFor(Object.class), "wrapper");

            // A second connection to the directory shares the open database.
            try (java.sql.Connection c2 = DriverManager.getConnection(url); Statement s2 = c2.createStatement()) {
                same(count(s2), 6L);
            }
            same(count(s), 6L);
        }

        // The last connection closed the database, so the directory can be opened again.
        java.sql.Connection closed;
        try (java.sql.Connection c = DriverManager.getConnection(url); Statement s = c.createStatement()) {
            same(count(s), 6L);
            closed = c;
            sqlFails(() -> s.executeQuery("MATCH (p:Person RETURN p"));
        }
        check(closed.isClosed(), "closed");
        sqlFails(closed::createStatement);

        // Each :memory: connection has its own database.
        try (java.sql.Connection m = DriverManager.getConnection("jdbc:creekdb::memory:");
                Statement s = m.createStatement()) {
            sqlFails(() -> count(s));
            s.executeUpdate("CREATE NODE TABLE T(id INT64 PRIMARY KEY)");
            same(s.execute("MATCH (t:T) RETURN t.id"), true);
        }
        sqlFails(() -> DriverManager.getConnection("jdbc:creekdb:/proc/nope/db"));
    }
}
