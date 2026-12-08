package org.creekdb;

import java.util.Map;

/** A prepared query. Parameters ($name) are bound by name, with or without '$'. */
public final class PreparedStatement implements AutoCloseable {
    private final Connection connection;
    private long handle;

    PreparedStatement(Connection connection, long handle) {
        this.connection = connection;
        this.handle = handle;
    }

    long handle() {
        if (handle == 0) {
            throw new CreekdbException("the statement is closed");
        }
        return handle;
    }

    /** See {@link Values} for the classes accepted. */
    public PreparedStatement bind(String name, Object value) {
        long v = Values.fromJava(value);
        try {
            Native.statementBindValue(handle(), name, v);
        } finally {
            Native.valueDestroy(v);
        }
        return this;
    }

    public PreparedStatement bind(Map<String, ?> parameters) {
        parameters.forEach(this::bind);
        return this;
    }

    public PreparedStatement clearBindings() {
        Native.statementClearBindings(handle());
        return this;
    }

    /** Moves the current bindings into the batch. */
    public PreparedStatement addBatch() {
        Native.statementAddBatch(handle());
        return this;
    }

    /** Binds {@code parameters} and adds them to the batch. */
    public PreparedStatement addBatch(Map<String, ?> parameters) {
        bind(parameters);
        return addBatch();
    }

    public long batchSize() {
        return Native.statementBatchSize(handle());
    }

    public PreparedStatement clearBatch() {
        Native.statementClearBatch(handle());
        return this;
    }

    @Override
    public void close() {
        if (handle != 0) {
            Native.statementDestroy(handle);
            handle = 0;
            connection.forget(this);
        }
    }
}
