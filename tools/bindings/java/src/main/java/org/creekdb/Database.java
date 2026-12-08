package org.creekdb;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;

/**
 * A database directory, or an in-memory database for ":memory:". Closing it closes its connections.
 *
 * <pre>
 * try (Database db = new Database("/path/to/db", new Database.Options().gpuMemoryLimit(1L &lt;&lt; 30));
 *      Connection conn = db.connect();
 *      QueryResult result = conn.query("MATCH (p:Person) RETURN p.name, p.age")) {
 *     while (result.next()) {
 *         Object name = result.get(0);
 *     }
 * }
 * </pre>
 *
 * <p>Plain JDBC works too: {@code DriverManager.getConnection("jdbc:creekdb:/path/to/db")}; see
 * {@link org.creekdb.jdbc.CreekdbDriver}. Loading needs libcreekdb_jni.so on java.library.path.
 */
public final class Database implements AutoCloseable {
    /** Settings of creekdb_system_config; zero means the library's default. */
    public static final class Options {
        long gpuMemoryLimit;
        long hostMemoryLimit;
        boolean readOnly;
        int gpuDevice;

        public Options gpuMemoryLimit(long bytes) {
            gpuMemoryLimit = bytes;
            return this;
        }

        public Options hostMemoryLimit(long bytes) {
            hostMemoryLimit = bytes;
            return this;
        }

        public Options readOnly(boolean value) {
            readOnly = value;
            return this;
        }

        public Options gpuDevice(int device) {
            gpuDevice = device;
            return this;
        }
    }

    private long handle;
    private final Set<Connection> connections = Collections.synchronizedSet(new LinkedHashSet<>());

    public Database(String path) {
        this(path, new Options());
    }

    public Database(String path, Options options) {
        handle = Native.databaseOpen(path, options.gpuMemoryLimit, options.hostMemoryLimit, options.readOnly,
                options.gpuDevice);
    }

    /** The version of the native library. */
    public static String version() {
        return Native.version();
    }

    public Connection connect() {
        if (handle == 0) {
            throw new CreekdbException("the database is closed");
        }
        Connection connection = new Connection(this, Native.connectionOpen(handle));
        connections.add(connection);
        return connection;
    }

    void forget(Connection connection) {
        connections.remove(connection);
    }

    @Override
    public void close() {
        if (handle == 0) {
            return;
        }
        Connection[] open;
        synchronized (connections) {
            open = connections.toArray(new Connection[0]);
        }
        for (Connection connection : open) {
            connection.close();
        }
        Native.databaseClose(handle);
        handle = 0;
    }
}
