package org.creekdb.jdbc;

import java.sql.Connection;
import java.sql.Driver;
import java.sql.DriverManager;
import java.sql.DriverPropertyInfo;
import java.sql.SQLException;
import java.sql.SQLFeatureNotSupportedException;
import java.util.HashMap;
import java.util.Map;
import java.util.Properties;
import java.util.logging.Logger;
import org.creekdb.Database;
import org.creekdb.CreekdbException;

/**
 * JDBC access: {@code jdbc:creekdb:/path/to/db} or {@code jdbc:creekdb::memory:}, optionally followed by
 * {@code ?gpuMemoryLimit=1073741824&readOnly=true}; the same names work as connection properties
 * (gpuMemoryLimit, hostMemoryLimit, readOnly, gpuDevice).
 *
 * <p>The language is Cypher. {@code ?} is not a Cypher parameter: write {@code $name}, and
 * {@code setInt(1, x)} binds the first distinct {@code $name} in the text, {@code setInt(2, y)} the
 * second, and so on. {@code PreparedStatement.unwrap(CreekdbJdbcStatement.class).setNamed("name", x)}
 * binds by name. {@code executeBatch} runs one execution for all sets; its rows, with the leading
 * column "q", are in {@code getResultSet()}, and the counts are all SUCCESS_NO_INFO. Connections of one
 * directory share one database, closed with the last of them; each {@code :memory:} URL opens its own.
 * What JDBC asks for and the engine has no notion of throws SQLFeatureNotSupportedException.
 */
public final class CreekdbDriver implements Driver {
    static final String PREFIX = "jdbc:creekdb:";

    static {
        try {
            DriverManager.registerDriver(new CreekdbDriver());
        } catch (SQLException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    /** A database with the number of JDBC connections on it. */
    static final class Shared {
        final String path;
        final Database database;
        final boolean readOnly;
        final String options; // what it was opened with, to compare later requests
        int users;

        Shared(String path, Database database, boolean readOnly, String options) {
            this.path = path;
            this.database = database;
            this.readOnly = readOnly;
            this.options = options;
        }
    }

    private static final Map<String, Shared> OPEN = new HashMap<>();

    private static Shared acquire(String path, Properties settings) {
        synchronized (OPEN) {
            boolean memory = path.isEmpty() || path.equals(":memory:");
            boolean readOnly = Boolean.parseBoolean(settings.getProperty("readOnly", "false"));
            // A-10: /db, /db/ and a symbolic link to it are one database.
            String key = path;
            if (!memory) {
                try {
                    key = new java.io.File(path).getCanonicalPath();
                } catch (java.io.IOException e) {
                    key = new java.io.File(path).getAbsolutePath();
                }
            }
            StringBuilder requested = new StringBuilder("readOnly=" + readOnly);
            for (String name : new String[] {"gpuMemoryLimit", "hostMemoryLimit", "gpuDevice"}) {
                if (settings.containsKey(name)) {
                    requested.append(' ').append(name).append('=').append(settings.getProperty(name).trim());
                }
            }
            Shared shared = memory ? null : OPEN.get(key);
            if (shared != null) {
                // A-10: the open database is shared as it is; asking for another one is an error, most
                // of all readOnly=true on a database that is open for writing.
                if (shared.readOnly != readOnly) {
                    throw new CreekdbException("the database " + path + " is already open in this JVM with readOnly="
                        + shared.readOnly + "; close its connections before opening it with readOnly=" + readOnly);
                }
                if (requested.length() > ("readOnly=" + readOnly).length() && !requested.toString().equals(shared.options)) {
                    throw new CreekdbException("the database " + path + " is already open in this JVM with other settings ("
                        + shared.options + ")");
                }
            }
            if (shared == null) {
                Database.Options options = new Database.Options();
                if (settings.containsKey("gpuMemoryLimit")) {
                    options.gpuMemoryLimit(Long.parseLong(settings.getProperty("gpuMemoryLimit")));
                }
                if (settings.containsKey("hostMemoryLimit")) {
                    options.hostMemoryLimit(Long.parseLong(settings.getProperty("hostMemoryLimit")));
                }
                if (settings.containsKey("gpuDevice")) {
                    options.gpuDevice(Integer.parseInt(settings.getProperty("gpuDevice")));
                }
                options.readOnly(readOnly);
                shared = new Shared(key, new Database(path, options), readOnly, requested.toString());
                if (!memory) {
                    OPEN.put(key, shared);
                }
            }
            shared.users++;
            return shared;
        }
    }

    static void release(Shared shared) {
        synchronized (OPEN) {
            if (--shared.users == 0) {
                OPEN.remove(shared.path, shared);
                shared.database.close();
            }
        }
    }

    @Override
    public Connection connect(String url, Properties info) throws SQLException {
        if (!acceptsURL(url)) {
            return null; // the JDBC contract: another driver's URL
        }
        String rest = url.substring(PREFIX.length());
        Properties settings = new Properties();
        if (info != null) {
            settings.putAll(info);
        }
        int query = rest.indexOf('?');
        if (query >= 0) {
            for (String pair : rest.substring(query + 1).split("&")) {
                int equals = pair.indexOf('=');
                if (equals < 0) {
                    throw new SQLException("bad URL setting: " + pair);
                }
                settings.setProperty(pair.substring(0, equals), pair.substring(equals + 1));
            }
            rest = rest.substring(0, query);
        }
        try {
            Shared shared = acquire(rest, settings);
            try {
                return CreekdbJdbcConnection.open(shared, url);
            } catch (RuntimeException e) {
                release(shared);
                throw e;
            }
        } catch (CreekdbException | NumberFormatException e) {
            throw new SQLException(e.getMessage(), e);
        }
    }

    @Override
    public boolean acceptsURL(String url) {
        return url != null && url.startsWith(PREFIX);
    }

    @Override
    public DriverPropertyInfo[] getPropertyInfo(String url, Properties info) {
        return new DriverPropertyInfo[0];
    }

    @Override
    public int getMajorVersion() {
        return 0;
    }

    @Override
    public int getMinorVersion() {
        return 1;
    }

    @Override
    public boolean jdbcCompliant() {
        return false; // not SQL
    }

    @Override
    public Logger getParentLogger() throws SQLFeatureNotSupportedException {
        throw new SQLFeatureNotSupportedException("getParentLogger");
    }
}
