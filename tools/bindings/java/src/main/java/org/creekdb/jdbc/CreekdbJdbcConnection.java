package org.creekdb.jdbc;

import java.sql.Connection;
import java.sql.DatabaseMetaData;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.SQLFeatureNotSupportedException;
import java.sql.SQLWarning;
import java.sql.Statement;
import org.creekdb.Database;

/** Target of the java.sql.Connection proxy. */
final class CreekdbJdbcConnection {
    private final CreekdbDriver.Shared shared;
    private final String url;
    private volatile org.creekdb.Connection connection;
    private boolean autoCommit = true;
    private Connection self; // the proxy, for getConnection()

    CreekdbJdbcConnection(CreekdbDriver.Shared shared, String url) {
        this.shared = shared;
        this.url = url;
        connection = shared.database.connect();
    }

    /** Wraps a new target in its proxy. */
    static Connection open(CreekdbDriver.Shared shared, String url) {
        CreekdbJdbcConnection target = new CreekdbJdbcConnection(shared, url);
        target.self = Jdbc.proxy(Connection.class, target);
        return target.self;
    }

    org.creekdb.Connection nativeConnection() throws SQLException {
        if (connection == null) {
            throw new SQLException("the connection is closed");
        }
        return connection;
    }

    private void run(String text) throws SQLException {
        nativeConnection().query(text).close();
    }

    public Statement createStatement() throws SQLException {
        nativeConnection();
        CreekdbJdbcStatement target = new CreekdbJdbcStatement(this, self, null, "");
        target.proxy = Jdbc.proxy(Statement.class, target);
        return (Statement) target.proxy;
    }

    public Statement createStatement(int resultSetType, int concurrency) throws SQLException {
        checkCursor(resultSetType, concurrency);
        return createStatement();
    }

    public PreparedStatement prepareStatement(String sql) throws SQLException {
        CreekdbJdbcStatement target = new CreekdbJdbcStatement(this, self, nativeConnection().prepare(sql), sql);
        target.proxy = Jdbc.proxy(PreparedStatement.class, target);
        return (PreparedStatement) target.proxy;
    }

    public PreparedStatement prepareStatement(String sql, int resultSetType, int concurrency) throws SQLException {
        checkCursor(resultSetType, concurrency);
        return prepareStatement(sql);
    }

    private static void checkCursor(int type, int concurrency) throws SQLException {
        if (type != ResultSet.TYPE_FORWARD_ONLY || concurrency != ResultSet.CONCUR_READ_ONLY) {
            throw new SQLFeatureNotSupportedException("only forward-only, read-only result sets");
        }
    }

    public String nativeSQL(String sql) {
        return sql;
    }

    public boolean getAutoCommit() {
        return autoCommit;
    }

    public void setAutoCommit(boolean value) throws SQLException {
        if (value == autoCommit) {
            return;
        }
        run(value ? "COMMIT" : "BEGIN TRANSACTION"); // JDBC: leaving manual mode commits
        autoCommit = value;
    }

    public void commit() throws SQLException {
        requireManual();
        run("COMMIT; BEGIN TRANSACTION");
    }

    public void rollback() throws SQLException {
        requireManual();
        run("ROLLBACK; BEGIN TRANSACTION");
    }

    private void requireManual() throws SQLException {
        if (autoCommit) {
            throw new SQLException("the connection is in auto-commit mode");
        }
    }

    public boolean isClosed() {
        return connection == null;
    }

    // A-9: two threads closing must release the shared database once.
    public void close() {
        org.creekdb.Connection closing;
        synchronized (this) {
            closing = connection;
            connection = null;
        }
        if (closing != null) {
            try {
                closing.close();
            } finally {
                CreekdbDriver.release(shared);
            }
        }
    }

    public boolean isValid(int timeoutSeconds) {
        return connection != null;
    }

    public DatabaseMetaData getMetaData() {
        return Jdbc.proxy(DatabaseMetaData.class, new MetaData());
    }

    public int getTransactionIsolation() {
        return Connection.TRANSACTION_SERIALIZABLE; // one writer, snapshot reads
    }

    public void setTransactionIsolation(int level) throws SQLException {
        if (level != Connection.TRANSACTION_SERIALIZABLE) {
            throw new SQLFeatureNotSupportedException("only TRANSACTION_SERIALIZABLE");
        }
    }

    public boolean isReadOnly() {
        return shared.readOnly;
    }

    // A-10: read-only is a property of the open database (readOnly=true in the URL); a request the
    // connection cannot honour is an error, not silence.
    public void setReadOnly(boolean readOnly) throws SQLException {
        nativeConnection();
        if (readOnly != shared.readOnly) {
            throw new SQLFeatureNotSupportedException(
                "read-only is chosen when the database is opened: use readOnly=" + readOnly + " in the URL");
        }
    }

    public String getCatalog() {
        return null;
    }

    public String getSchema() {
        return null;
    }

    public SQLWarning getWarnings() {
        return null;
    }

    public void clearWarnings() {}

    /** Target of the java.sql.DatabaseMetaData proxy. */
    final class MetaData {
        public String getDatabaseProductName() {
            return "creekdb";
        }

        public String getDatabaseProductVersion() {
            return Database.version();
        }

        public String getDriverName() {
            return "creekdb JDBC";
        }

        public String getDriverVersion() {
            return Database.version();
        }

        public int getDriverMajorVersion() {
            return 0;
        }

        public int getDriverMinorVersion() {
            return 1;
        }

        public String getURL() {
            return url;
        }

        public Connection getConnection() {
            return self;
        }
    }
}
