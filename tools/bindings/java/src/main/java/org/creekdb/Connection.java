package org.creekdb;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;

/** One session. Not for two threads at a time; closing it closes its statements and results. */
public final class Connection implements AutoCloseable {
    private final Database database;
    // A-9: interrupt() comes from any thread and must not meet close(): both hold handleLock.
    private final Object handleLock = new Object();
    private volatile long handle;
    private boolean closing;
    private final Set<AutoCloseable> children = Collections.synchronizedSet(new LinkedHashSet<>());

    Connection(Database database, long handle) {
        this.database = database;
        this.handle = handle;
    }

    long handle() {
        if (handle == 0) {
            throw new CreekdbException("the connection is closed");
        }
        return handle;
    }

    void forget(AutoCloseable child) {
        children.remove(child);
    }

    QueryResult track(QueryResult result) {
        children.add(result);
        return result;
    }

    /** Runs one or more ';'-separated statements; throws CreekdbException if one fails. */
    public QueryResult query(String text) {
        return track(new QueryResult(this, Native.connectionQuery(handle(), text)));
    }

    public PreparedStatement prepare(String text) {
        PreparedStatement statement = new PreparedStatement(this, Native.connectionPrepare(handle(), text));
        children.add(statement);
        return statement;
    }

    /** Runs a statement with the bindings made on it so far. */
    public QueryResult execute(PreparedStatement statement) {
        return track(new QueryResult(this, Native.connectionExecute(handle(), statement.handle())));
    }

    /** Binds {@code parameters} and runs the statement. */
    public QueryResult execute(PreparedStatement statement, Map<String, ?> parameters) {
        statement.bind(parameters);
        return execute(statement);
    }

    /**
     * Runs a statement once for all parameter sets added with {@link PreparedStatement#addBatch()}: one
     * execution, one snapshot. The result has a leading INT64 column "q", the index of each row's set.
     * The batch is empty afterwards.
     */
    public QueryResult executeBatch(PreparedStatement statement) {
        try {
            return track(new QueryResult(this, Native.connectionExecuteBatch(handle(), statement.handle())));
        } finally {
            statement.clearBatch();
        }
    }

    public void setQueryTimeout(long timeoutMs) {
        Native.connectionSetQueryTimeout(handle(), timeoutMs);
    }

    /** May be called from any thread; does nothing on a closed connection. */
    public void interrupt() {
        synchronized (handleLock) {
            if (handle != 0) {
                Native.connectionInterrupt(handle);
            }
        }
    }

    @Override
    public void close() {
        synchronized (handleLock) {
            if (handle == 0 || closing) {
                return; // closed, or another thread is closing it
            }
            closing = true;
        }
        AutoCloseable[] open;
        synchronized (children) {
            open = children.toArray(new AutoCloseable[0]);
        }
        for (AutoCloseable child : open) {
            try {
                child.close();
            } catch (Exception e) {
                throw new CreekdbException(e.toString());
            }
        }
        synchronized (handleLock) {
            long closed = handle;
            handle = 0;
            Native.connectionClose(closed);
        }
        database.forget(this);
    }
}
