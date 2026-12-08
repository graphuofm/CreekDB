package org.creekdb.jdbc;

import java.math.BigDecimal;
import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.SQLWarning;
import java.sql.Statement;
import java.sql.Timestamp;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.creekdb.PreparedStatement;
import org.creekdb.QueryResult;

/** Target of the java.sql.Statement and PreparedStatement proxies. */
public final class CreekdbJdbcStatement {
    private final CreekdbJdbcConnection owner;
    private final Connection self;
    private final PreparedStatement prepared; // null for a plain Statement
    private final List<String> parameterNames;
    private QueryResult current;
    private boolean closed;
    private int queryTimeoutSeconds;
    Object proxy; // what the application holds, for ResultSet.getStatement()

    CreekdbJdbcStatement(CreekdbJdbcConnection owner, Connection self, PreparedStatement prepared, String text) {
        this.owner = owner;
        this.self = self;
        this.prepared = prepared;
        this.parameterNames = parameterNames(text);
    }

    /** The distinct $names of a query in order of first appearance, skipping literals and comments. */
    static List<String> parameterNames(String text) {
        List<String> names = new ArrayList<>();
        int n = text.length();
        for (int i = 0; i < n; i++) {
            char c = text.charAt(i);
            if (c == '\'' || c == '"' || c == '`') {
                for (i++; i < n && text.charAt(i) != c; i++) {
                    if (text.charAt(i) == '\\' && c != '`') {
                        i++;
                    }
                }
            } else if (c == '/' && i + 1 < n && text.charAt(i + 1) == '/') {
                while (i < n && text.charAt(i) != '\n') {
                    i++;
                }
            } else if (c == '/' && i + 1 < n && text.charAt(i + 1) == '*') {
                int end = text.indexOf("*/", i + 2);
                i = end < 0 ? n : end + 1;
            } else if (c == '$') {
                int start = i + 1;
                int end = start;
                while (end < n && (Character.isLetterOrDigit(text.charAt(end)) || text.charAt(end) == '_')) {
                    end++;
                }
                if (end > start && !names.contains(text.substring(start, end))) {
                    names.add(text.substring(start, end));
                }
                i = end - 1;
            }
        }
        return names;
    }

    private void checkOpen() throws SQLException {
        if (closed) {
            throw new SQLException("the statement is closed");
        }
    }

    private void closeCurrent() {
        if (current != null) {
            current.close();
            current = null;
        }
    }

    private void applyTimeout() throws SQLException {
        owner.nativeConnection().setQueryTimeout(queryTimeoutSeconds * 1000L);
    }

    // ---- Statement

    public boolean execute(String sql) throws SQLException {
        checkOpen();
        closeCurrent();
        applyTimeout();
        current = owner.nativeConnection().query(sql);
        return current.numColumns() > 0;
    }

    public ResultSet executeQuery(String sql) throws SQLException {
        execute(sql);
        return getResultSet();
    }

    /** The engine reports no row counts: 0. */
    public int executeUpdate(String sql) throws SQLException {
        execute(sql);
        return 0;
    }

    public long executeLargeUpdate(String sql) throws SQLException {
        return executeUpdate(sql);
    }

    public ResultSet getResultSet() throws SQLException {
        checkOpen();
        if (current == null) {
            return null;
        }
        return Jdbc.proxy(ResultSet.class, new CreekdbJdbcResultSet(current, proxy));
    }

    public int getUpdateCount() {
        return -1;
    }

    /** The next statement of a multi-statement call. */
    public boolean getMoreResults() throws SQLException {
        checkOpen();
        if (current == null || !current.hasNextResult()) {
            closeCurrent();
            return false;
        }
        QueryResult next = current.nextResult();
        current.close();
        current = next;
        return current.numColumns() > 0;
    }

    public Connection getConnection() {
        return self;
    }

    public int getQueryTimeout() {
        return queryTimeoutSeconds;
    }

    public void setQueryTimeout(int seconds) {
        queryTimeoutSeconds = seconds;
    }

    public void cancel() throws SQLException {
        owner.nativeConnection().interrupt();
    }

    public void setFetchSize(int rows) {}

    public int getFetchSize() {
        return 0;
    }

    public void setEscapeProcessing(boolean enable) {}

    public SQLWarning getWarnings() {
        return null;
    }

    public void clearWarnings() {}

    public boolean isClosed() {
        return closed;
    }

    public void close() {
        if (!closed) {
            closeCurrent();
            if (prepared != null) {
                prepared.close();
            }
            closed = true;
        }
    }

    // ---- PreparedStatement

    /** Binds by name, with or without '$'. Reached through unwrap(CreekdbJdbcStatement.class). */
    public void setNamed(String name, Object value) throws SQLException {
        checkOpen();
        prepared.bind(name, value);
    }

    private void set(int index, Object value) throws SQLException {
        if (index < 1 || index > parameterNames.size()) {
            throw new SQLException("parameter " + index + " out of range: the query has " + parameterNames);
        }
        setNamed(parameterNames.get(index - 1), value);
    }

    public void setNull(int index, int sqlType) throws SQLException {
        set(index, null);
    }

    public void setBoolean(int index, boolean v) throws SQLException {
        set(index, v);
    }

    public void setByte(int index, byte v) throws SQLException {
        set(index, v);
    }

    public void setShort(int index, short v) throws SQLException {
        set(index, v);
    }

    public void setInt(int index, int v) throws SQLException {
        set(index, v);
    }

    public void setLong(int index, long v) throws SQLException {
        set(index, v);
    }

    public void setFloat(int index, float v) throws SQLException {
        set(index, v);
    }

    public void setDouble(int index, double v) throws SQLException {
        set(index, v);
    }

    public void setBigDecimal(int index, BigDecimal v) throws SQLException {
        set(index, v);
    }

    public void setString(int index, String v) throws SQLException {
        set(index, v);
    }

    public void setBytes(int index, byte[] v) throws SQLException {
        set(index, v);
    }

    public void setDate(int index, java.sql.Date v) throws SQLException {
        set(index, v);
    }

    public void setTimestamp(int index, Timestamp v) throws SQLException {
        set(index, v);
    }

    public void setObject(int index, Object v) throws SQLException {
        set(index, v);
    }

    public void clearParameters() throws SQLException {
        checkOpen();
        prepared.clearBindings();
    }

    public boolean execute() throws SQLException {
        checkOpen();
        closeCurrent();
        applyTimeout();
        current = owner.nativeConnection().execute(prepared);
        return current.numColumns() > 0;
    }

    public ResultSet executeQuery() throws SQLException {
        execute();
        return getResultSet();
    }

    public int executeUpdate() throws SQLException {
        execute();
        return 0;
    }

    public void addBatch() throws SQLException {
        checkOpen();
        prepared.addBatch();
    }

    public void clearBatch() throws SQLException {
        checkOpen();
        prepared.clearBatch();
    }

    public int[] executeBatch() throws SQLException {
        checkOpen();
        closeCurrent();
        applyTimeout();
        int[] counts = new int[(int) prepared.batchSize()];
        Arrays.fill(counts, Statement.SUCCESS_NO_INFO);
        current = owner.nativeConnection().executeBatch(prepared);
        return counts;
    }
}
