package org.creekdb;

import java.util.ArrayList;
import java.util.List;

/**
 * The outcome of a statement: a cursor over its rows. {@code next()} moves to the first row and then
 * on, {@code get(column)} reads the current row, {@code value(row, column)} any row.
 */
public final class QueryResult implements AutoCloseable {
    private final Connection connection;
    private long handle;
    private long row = -1;

    QueryResult(Connection connection, long handle) {
        this.connection = connection;
        this.handle = handle;
    }

    private long handle() {
        if (handle == 0) {
            throw new CreekdbException("the result is closed");
        }
        return handle;
    }

    public long numRows() {
        return Native.resultNumRows(handle());
    }

    public long numColumns() {
        return Native.resultNumColumns(handle());
    }

    public List<String> columnNames() {
        long count = numColumns();
        List<String> names = new ArrayList<>((int) count);
        for (long i = 0; i < count; i++) {
            names.add(Native.resultColumnName(handle, i));
        }
        return names;
    }

    /** The type of a column as text, e.g. "INT64" or "STRING[]". */
    public String columnType(long column) {
        long type = Native.resultColumnType(handle(), column);
        try {
            return Native.typeToString(type);
        } finally {
            Native.typeDestroy(type);
        }
    }

    /** The creekdb_type_id of a column; the numbers are in the C header. */
    public int columnTypeId(long column) {
        long type = Native.resultColumnType(handle(), column);
        try {
            return Native.typeId(type);
        } finally {
            Native.typeDestroy(type);
        }
    }

    public boolean next() {
        if (row + 1 >= numRows()) {
            row = numRows();
            return false;
        }
        row++;
        return true;
    }

    /** Back to before the first row. */
    public void reset() {
        row = -1;
    }

    /** A cell of the current row; see {@link Values} for the classes. */
    public Object get(long column) {
        if (row < 0 || row >= numRows()) {
            throw new CreekdbException("the result is not on a row: call next()");
        }
        return value(row, column);
    }

    public Object value(long rowIndex, long column) {
        long v = Native.resultValue(handle(), rowIndex, column);
        try {
            return Values.toJava(v);
        } finally {
            Native.valueDestroy(v);
        }
    }

    /** A cell of the current row as the database prints it. */
    public String getText(long column) {
        if (row < 0 || row >= numRows()) {
            throw new CreekdbException("the result is not on a row: call next()");
        }
        long v = Native.resultValue(handle(), row, column);
        try {
            return Native.valueIsNull(v) ? null : Native.valueToString(v);
        } finally {
            Native.valueDestroy(v);
        }
    }

    /** All rows as lists. */
    public List<List<Object>> rows() {
        long rows = numRows();
        long columns = numColumns();
        List<List<Object>> out = new ArrayList<>((int) rows);
        for (long r = 0; r < rows; r++) {
            List<Object> cells = new ArrayList<>((int) columns);
            for (long c = 0; c < columns; c++) {
                cells.add(value(r, c));
            }
            out.add(cells);
        }
        return out;
    }

    public double compileTimeMs() {
        return Native.resultCompileTimeMs(handle());
    }

    public double executionTimeMs() {
        return Native.resultExecutionTimeMs(handle());
    }

    public boolean hasNextResult() {
        return Native.resultHasNextResult(handle());
    }

    /** The result of the next statement of a multi-statement query. */
    public QueryResult nextResult() {
        return connection.track(new QueryResult(connection, Native.resultNextResult(handle())));
    }

    @Override
    public String toString() {
        return handle == 0 ? "[closed QueryResult]" : Native.resultToString(handle);
    }

    @Override
    public void close() {
        if (handle != 0) {
            Native.resultDestroy(handle);
            handle = 0;
            connection.forget(this);
        }
    }
}
