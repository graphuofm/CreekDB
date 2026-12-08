package org.creekdb;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.time.Instant;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * Conversion between database values and Java objects.
 *
 * <p>Reading: BOOL Boolean; INT8 Byte; INT16 and UINT8 Short; INT32 and UINT16 Integer; INT64 and
 * UINT32 Long; UINT64, INT128, UINT128 BigInteger; FLOAT Float; DOUBLE Double; DECIMAL BigDecimal;
 * STRING and JSON String; UUID java.util.UUID; BLOB byte[]; DATE LocalDate; timestamps Instant;
 * INTERVAL {@link Interval}; PERIOD {@link Period}; INTERNAL_ID {@link InternalId}; LIST and ARRAY
 * List; MAP List of Map with keys "key" and "value"; STRUCT, NODE, REL, PATH a Map of the fields in
 * order; UNION {@link UnionValue}.
 *
 * <p>Parameters: those same classes, except that a Map is a STRUCT and a List a LIST.
 */
public final class Values {
    private Values() {}

    /** Months, days and microseconds. */
    public record Interval(int months, int days, long micros) {}

    /** [start, end) in microseconds since the epoch; end is Long.MAX_VALUE when unbounded. */
    public record Period(long start, long end) {}

    public record InternalId(long tableId, long offset) {}

    public record UnionValue(String tag, Object value) {}

    // Numbers of creekdb_type_id, part of the C ABI.
    static final int ANY = 0, BOOL = 1, INT8 = 2, INT16 = 3, INT32 = 4, INT64 = 5, UINT8 = 6, UINT16 = 7, UINT32 = 8,
            UINT64 = 9, FLOAT = 10, DOUBLE = 11, DECIMAL = 12, STRING = 13, BLOB = 14, UUID_ = 15, DATE = 16,
            TIMESTAMP = 17, INTERVAL = 18, LIST = 19, ARRAY = 20, STRUCT = 21, MAP = 22, PERIOD = 23, INTERNAL_ID = 24,
            NODE = 25, REL = 26, PATH = 27, INT128 = 28, UINT128 = 29, UNION = 30, TIMESTAMP_SEC = 31, TIMESTAMP_MS = 32,
            TIMESTAMP_NS = 33, TIMESTAMP_TZ = 34, JSON = 35;

    private static final BigInteger TWO_64 = BigInteger.ONE.shiftLeft(64);
    private static final BigInteger MIN_INT128 = BigInteger.ONE.shiftLeft(127).negate();
    private static final BigInteger LIMIT_UINT128 = BigInteger.ONE.shiftLeft(128);

    /** Converts a value handle; the handle stays owned by the caller. */
    static Object toJava(long v) {
        if (Native.valueIsNull(v)) {
            return null;
        }
        int id = Native.valueTypeId(v);
        switch (id) {
            case ANY: return null;
            case BOOL: return Native.valueBool(v);
            case INT8: return (byte) Native.valueInt64(v);
            case INT16:
            case UINT8: return (short) Native.valueInt64(v);
            case INT32:
            case UINT16: return (int) Native.valueInt64(v);
            case INT64:
            case UINT32: return Native.valueInt64(v);
            case UINT64: {
                BigInteger bits = BigInteger.valueOf(Native.valueUint64(v));
                return bits.signum() < 0 ? bits.add(TWO_64) : bits;
            }
            case INT128:
            case UINT128: return new BigInteger(Native.valueInt128Text(v));
            case FLOAT: return Native.valueFloat(v);
            case DOUBLE: return Native.valueDouble(v);
            case DECIMAL: return new BigDecimal(Native.valueDecimalText(v));
            case STRING:
            case JSON: return Native.valueString(v);
            case UUID_: return UUID.fromString(Native.valueString(v));
            case BLOB: return Native.valueBlob(v);
            case DATE: return LocalDate.ofEpochDay(Native.valueDate(v));
            case TIMESTAMP:
            case TIMESTAMP_SEC:
            case TIMESTAMP_MS:
            case TIMESTAMP_NS:
            case TIMESTAMP_TZ: {
                long[] parts = Native.valueTimestamp(v);
                return Instant.ofEpochSecond(parts[0], parts[1]);
            }
            case INTERVAL: {
                long[] parts = Native.valueInterval(v);
                return new Interval((int) parts[0], (int) parts[1], parts[2]);
            }
            case PERIOD: {
                long[] parts = Native.valuePeriod(v);
                return new Period(parts[0], parts[1]);
            }
            case INTERNAL_ID: {
                long[] parts = Native.valueInternalId(v);
                return new InternalId(parts[0], parts[1]);
            }
            case LIST:
            case ARRAY:
            case MAP: {
                long count = Native.valueChildCount(v);
                List<Object> out = new ArrayList<>((int) count);
                for (long i = 0; i < count; i++) {
                    out.add(childToJava(v, i));
                }
                return out;
            }
            case STRUCT:
            case NODE:
            case REL:
            case PATH: {
                long count = Native.valueChildCount(v);
                Map<String, Object> out = new LinkedHashMap<>();
                for (long i = 0; i < count; i++) {
                    out.put(Native.valueFieldName(v, i), childToJava(v, i));
                }
                return out;
            }
            case UNION: {
                String tag = Native.valueUnionMemberName(v);
                long member = Native.valueUnionValue(v);
                try {
                    return new UnionValue(tag, toJava(member));
                } finally {
                    Native.valueDestroy(member);
                }
            }
            default: throw new CreekdbException("unknown value type " + id);
        }
    }

    private static Object childToJava(long v, long index) {
        long child = Native.valueChild(v, index);
        try {
            return toJava(child);
        } finally {
            Native.valueDestroy(child);
        }
    }

    /** A new value handle for a parameter; the caller destroys it. */
    static long fromJava(Object o) {
        if (o == null) return Native.createNull();
        if (o instanceof Boolean b) return Native.createBool(b);
        if (o instanceof Byte b) return Native.createInt8(b);
        if (o instanceof Short s) return Native.createInt16(s);
        if (o instanceof Integer i) return Native.createInt32(i);
        if (o instanceof Long l) return Native.createInt64(l);
        if (o instanceof Float f) return Native.createFloat(f);
        if (o instanceof Double d) return Native.createDouble(d);
        if (o instanceof BigInteger i) return integerFromJava(i);
        // Text of the exact value; the query casts it (CAST($d AS DECIMAL(p, s))) where it needs one.
        if (o instanceof BigDecimal d) return Native.createString(d.toPlainString());
        if (o instanceof String s) return Native.createString(s);
        if (o instanceof UUID u) return Native.createString(u.toString());
        if (o instanceof byte[] bytes) return Native.createBlob(bytes);
        if (o instanceof LocalDate d) return Native.createDate(Math.toIntExact(d.toEpochDay()));
        if (o instanceof Instant t) return timestampFromJava(t);
        if (o instanceof java.sql.Timestamp t) return timestampFromJava(t.toInstant());
        if (o instanceof java.sql.Date d) return Native.createDate(Math.toIntExact(d.toLocalDate().toEpochDay()));
        if (o instanceof Interval i) return Native.createInterval(i.months(), i.days(), i.micros());
        if (o instanceof List<?> list) {
            long[] elements = new long[list.size()];
            try {
                for (int i = 0; i < elements.length; i++) {
                    elements[i] = fromJava(list.get(i));
                }
                return Native.createList(elements);
            } finally {
                destroyAll(elements);
            }
        }
        if (o instanceof Map<?, ?> map) {
            String[] names = new String[map.size()];
            long[] fields = new long[map.size()];
            int i = 0;
            try {
                for (Map.Entry<?, ?> entry : map.entrySet()) {
                    names[i] = String.valueOf(entry.getKey());
                    fields[i++] = fromJava(entry.getValue());
                }
                return Native.createStruct(names, fields);
            } finally {
                destroyAll(fields);
            }
        }
        throw new CreekdbException("a " + o.getClass().getName() + " cannot be a parameter");
    }

    private static long integerFromJava(BigInteger i) {
        if (i.bitLength() < 64) {
            return Native.createInt64(i.longValue());
        }
        if (i.signum() > 0 && i.bitLength() == 64) {
            return Native.createUint64(i.longValue());
        }
        if (i.compareTo(MIN_INT128) < 0 || i.compareTo(LIMIT_UINT128) >= 0) {
            throw new CreekdbException(i + " does not fit in 128 bits");
        }
        long low = i.longValue();
        long high = i.shiftRight(64).longValue();
        return i.bitLength() < 128 ? Native.createInt128(low, high) : Native.createUint128(low, high);
    }

    /** Microsecond TIMESTAMP, or TIMESTAMP_NS if the Instant has finer digits. */
    private static long timestampFromJava(Instant t) {
        long micros = Math.multiplyExact(t.getEpochSecond(), 1_000_000L) + t.getNano() / 1000;
        if (t.getNano() % 1000 == 0) {
            return Native.createTimestamp(micros);
        }
        return Native.createTimestampNs(Math.multiplyExact(t.getEpochSecond(), 1_000_000_000L) + t.getNano());
    }

    private static void destroyAll(long[] handles) {
        for (long handle : handles) {
            Native.valueDestroy(handle); // destroying 0 (NULL) is a no-op
        }
    }
}
