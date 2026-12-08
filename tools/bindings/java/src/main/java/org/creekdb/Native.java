package org.creekdb;

/** The JNI layer, src/main/cpp/creekdb_jni.cpp: one method per C API function used. Handles are longs. */
final class Native {
    private Native() {}

    static {
        // -Dcreekdb.jni.path=/full/path/libcreekdb_jni.so, otherwise the normal java.library.path search.
        String path = System.getProperty("creekdb.jni.path");
        if (path != null) {
            System.load(path);
        } else {
            System.loadLibrary("creekdb_jni");
        }
    }

    static native String version();

    static native long databaseOpen(String path, long gpuMemoryLimit, long hostMemoryLimit, boolean readOnly, int gpuDevice);
    static native void databaseClose(long database);

    static native long connectionOpen(long database);
    static native void connectionClose(long connection);
    static native long connectionQuery(long connection, String query);
    static native void connectionSetQueryTimeout(long connection, long timeoutMs);
    static native void connectionInterrupt(long connection);
    static native long connectionPrepare(long connection, String query);
    static native long connectionExecute(long connection, long statement);
    static native long connectionExecuteBatch(long connection, long statement);

    static native void statementDestroy(long statement);
    static native void statementBindValue(long statement, String name, long value);
    static native void statementClearBindings(long statement);
    static native void statementAddBatch(long statement);
    static native long statementBatchSize(long statement);
    static native void statementClearBatch(long statement);

    static native void resultDestroy(long result);
    static native long resultNumColumns(long result);
    static native long resultNumRows(long result);
    static native String resultColumnName(long result, long column);
    static native long resultColumnType(long result, long column);
    static native long resultValue(long result, long row, long column);
    static native double resultCompileTimeMs(long result);
    static native double resultExecutionTimeMs(long result);
    static native String resultToString(long result);
    static native boolean resultHasNextResult(long result);
    static native long resultNextResult(long result);

    static native void valueDestroy(long value);
    static native boolean valueIsNull(long value);
    static native int valueTypeId(long value);
    static native boolean valueBool(long value);
    static native long valueInt64(long value);
    static native long valueUint64(long value);
    static native String valueInt128Text(long value);
    static native float valueFloat(long value);
    static native double valueDouble(long value);
    static native String valueDecimalText(long value);
    static native String valueString(long value);
    static native byte[] valueBlob(long value);
    static native int valueDate(long value);
    static native long[] valueTimestamp(long value);
    static native long[] valueInterval(long value);
    static native long[] valuePeriod(long value);
    static native long[] valueInternalId(long value);
    static native String valueUnionMemberName(long value);
    static native long valueUnionValue(long value);
    static native long valueChildCount(long value);
    static native long valueChild(long value, long index);
    static native String valueFieldName(long value, long index);
    static native String valueToString(long value);

    static native long createNull();
    static native long createBool(boolean v);
    static native long createInt8(byte v);
    static native long createInt16(short v);
    static native long createInt32(int v);
    static native long createInt64(long v);
    static native long createUint64(long bits);
    static native long createInt128(long low, long high);
    static native long createUint128(long low, long high);
    static native long createFloat(float v);
    static native long createDouble(double v);
    static native long createDate(int days);
    static native long createTimestamp(long micros);
    static native long createTimestampNs(long nanos);
    static native long createInterval(int months, int days, long micros);
    static native long createString(String v);
    static native long createBlob(byte[] v);
    static native long createList(long[] elements);
    static native long createStruct(String[] names, long[] fields);

    static native void typeDestroy(long type);
    static native int typeId(long type);
    static native String typeToString(long type);
}
