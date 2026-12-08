package org.creekdb.jdbc;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.sql.ResultSet;
import java.sql.ResultSetMetaData;
import java.sql.SQLException;
import java.sql.SQLWarning;
import java.sql.Timestamp;
import java.sql.Types;
import java.time.Instant;
import java.time.LocalDate;
import java.util.List;
import org.creekdb.QueryResult;

/** Target of the java.sql.ResultSet proxy. The statement owns the QueryResult underneath. */
final class CreekdbJdbcResultSet {
    private final QueryResult result;
    private final Object statement;
    private List<String> columns;
    private boolean wasNull;
    private boolean closed;

    CreekdbJdbcResultSet(QueryResult result, Object statement) {
        this.result = result;
        this.statement = statement;
        this.result.reset();
    }

    public boolean next() {
        return result.next();
    }

    public void close() {
        closed = true;
    }

    public boolean isClosed() {
        return closed;
    }

    public boolean wasNull() {
        return wasNull;
    }

    public int findColumn(String label) throws SQLException {
        if (columns == null) {
            columns = result.columnNames();
        }
        int index = columns.indexOf(label);
        if (index < 0) {
            throw new SQLException("no column named " + label);
        }
        return index + 1;
    }

    public ResultSetMetaData getMetaData() {
        return Jdbc.proxy(ResultSetMetaData.class, new MetaData());
    }

    public int getType() {
        return ResultSet.TYPE_FORWARD_ONLY;
    }

    public int getConcurrency() {
        return ResultSet.CONCUR_READ_ONLY;
    }

    public Object getStatement() {
        return statement;
    }

    public SQLWarning getWarnings() {
        return null;
    }

    public void clearWarnings() {}

    public Object getObject(int column) {
        Object value = result.get(column - 1L);
        wasNull = value == null;
        return value;
    }

    public <T> T getObject(int column, Class<T> type) {
        return type.cast(getObject(column));
    }

    public String getString(int column) {
        String text = result.getText(column - 1L);
        wasNull = text == null;
        return text;
    }

    private BigDecimal number(int column) throws SQLException {
        Object value = getObject(column);
        if (value == null) {
            return null;
        }
        if (value instanceof BigDecimal d) {
            return d;
        }
        if (value instanceof BigInteger i) {
            return new BigDecimal(i);
        }
        if (value instanceof Float || value instanceof Double) {
            return new BigDecimal(value.toString());
        }
        if (value instanceof Number n) {
            return BigDecimal.valueOf(n.longValue());
        }
        if (value instanceof String s) {
            return new BigDecimal(s.trim());
        }
        throw new SQLException("column " + column + " holds " + value.getClass().getSimpleName() + ", not a number");
    }

    public boolean getBoolean(int column) throws SQLException {
        Object value = getObject(column);
        if (value == null) {
            return false;
        }
        return value instanceof Boolean b ? b : number(column).signum() != 0;
    }

    public byte getByte(int column) throws SQLException {
        BigDecimal v = number(column);
        return v == null ? 0 : v.byteValueExact();
    }

    public short getShort(int column) throws SQLException {
        BigDecimal v = number(column);
        return v == null ? 0 : v.shortValueExact();
    }

    public int getInt(int column) throws SQLException {
        BigDecimal v = number(column);
        return v == null ? 0 : v.intValueExact();
    }

    public long getLong(int column) throws SQLException {
        BigDecimal v = number(column);
        return v == null ? 0 : v.longValueExact();
    }

    public float getFloat(int column) throws SQLException {
        Object value = getObject(column);
        if (value instanceof Number n) {
            return n.floatValue();
        }
        BigDecimal v = number(column);
        return v == null ? 0 : v.floatValue();
    }

    public double getDouble(int column) throws SQLException {
        Object value = getObject(column);
        if (value instanceof Number n) {
            return n.doubleValue();
        }
        BigDecimal v = number(column);
        return v == null ? 0 : v.doubleValue();
    }

    public BigDecimal getBigDecimal(int column) throws SQLException {
        return number(column);
    }

    public byte[] getBytes(int column) throws SQLException {
        Object value = getObject(column);
        if (value == null || value instanceof byte[]) {
            return (byte[]) value;
        }
        if (value instanceof String s) {
            return s.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        }
        throw new SQLException("column " + column + " is not a BLOB");
    }

    public java.sql.Date getDate(int column) throws SQLException {
        Object value = getObject(column);
        if (value == null) {
            return null;
        }
        if (value instanceof LocalDate d) {
            return java.sql.Date.valueOf(d);
        }
        throw new SQLException("column " + column + " is not a DATE");
    }

    public Timestamp getTimestamp(int column) throws SQLException {
        Object value = getObject(column);
        if (value == null) {
            return null;
        }
        if (value instanceof Instant t) {
            return Timestamp.from(t);
        }
        if (value instanceof LocalDate d) {
            return Timestamp.valueOf(d.atStartOfDay());
        }
        throw new SQLException("column " + column + " is not a timestamp");
    }

    /** Target of the java.sql.ResultSetMetaData proxy. */
    final class MetaData {
        public int getColumnCount() {
            return (int) result.numColumns();
        }

        public String getColumnName(int column) {
            return result.columnNames().get(column - 1);
        }

        public String getColumnLabel(int column) {
            return getColumnName(column);
        }

        public String getColumnTypeName(int column) {
            return result.columnType(column - 1L);
        }

        public int getColumnType(int column) {
            return sqlType(result.columnTypeId(column - 1L));
        }

        public int isNullable(int column) {
            return ResultSetMetaData.columnNullableUnknown;
        }
    }

    // creekdb_type_id numbers to java.sql.Types. Unsigned types take the next wider signed one.
    private static int sqlType(int id) {
        switch (id) {
            case 1: return Types.BOOLEAN;
            case 2: return Types.TINYINT;
            case 3:
            case 6: return Types.SMALLINT;
            case 4:
            case 7: return Types.INTEGER;
            case 5:
            case 8: return Types.BIGINT;
            case 9:
            case 28:
            case 29: return Types.NUMERIC; // does not fit in BIGINT
            case 10: return Types.REAL;
            case 11: return Types.DOUBLE;
            case 12: return Types.DECIMAL;
            case 13:
            case 15:
            case 35: return Types.VARCHAR;
            case 14: return Types.BLOB;
            case 16: return Types.DATE;
            case 17:
            case 31:
            case 32:
            case 33: return Types.TIMESTAMP;
            case 34: return Types.TIMESTAMP_WITH_TIMEZONE;
            case 19:
            case 20: return Types.ARRAY;
            case 21:
            case 25:
            case 26: return Types.STRUCT;
            default: return Types.OTHER;
        }
    }
}
