// Swift binding of creekdb over its C API.
//
//     let db = try Database(path: "/path/to/db", gpuMemoryLimit: 1 << 30)   // or ":memory:"
//     let conn = try Connection(db)
//     let result = try conn.query("MATCH (p:Person) RETURN p.name, p.age")
//     for row in try result.rows() { print(row) }
//     let s = try conn.prepare("MATCH (p:Person) WHERE p.age > $min RETURN p.name")
//     let adults = try conn.execute(s, ["min": 30])
//     let perSet = try conn.executeBatch(s, [["min": 30], ["min": 40]])     // leading column "q"
//
// Failures are thrown as CreekdbError with the database's message. Each object keeps its parent alive,
// so release order does not matter. A Connection must not be used by two threads at once; different
// connections of one Database may run concurrently.
import CCreekdb

#if canImport(Glibc)
import Glibc
#endif

public struct CreekdbError: Error, CustomStringConvertible, Equatable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
}

private func lastError() -> CreekdbError {
    CreekdbError(String(cString: creekdb_get_last_error()))
}

private func check(_ state: creekdb_state) throws {
    if state != CREEKDB_SUCCESS { throw lastError() }
}

/// A string for C. C strings end at the first NUL, so one inside is an error, not a truncation.
private func withChecked<R>(_ text: String, _ body: (UnsafePointer<CChar>) throws -> R) throws -> R {
    if text.utf8.contains(0) {
        throw CreekdbError("a string containing NUL cannot be passed to the database")
    }
    return try text.withCString(body)
}

/// Takes a string the library allocated.
private func takeString(_ text: UnsafeMutablePointer<CChar>?) throws -> String {
    guard let text else { throw lastError() }
    defer { creekdb_free(text) }
    return String(cString: text)
}

/// The version of the library.
public func version() -> String {
    String(cString: creekdb_get_version())
}

/// A database directory, or an in-memory database for ":memory:".
public final class Database: @unchecked Sendable {
    let handle: OpaquePointer

    /// Zero means the library's default.
    public init(path: String = ":memory:", gpuMemoryLimit: UInt64 = 0, hostMemoryLimit: UInt64 = 0,
        readOnly: Bool = false, gpuDevice: Int32 = 0) throws {
        var config = creekdb_default_system_config()
        config.gpu_memory_limit = gpuMemoryLimit
        config.host_memory_limit = hostMemoryLimit
        config.read_only = readOnly
        config.gpu_device = gpuDevice
        var database: OpaquePointer?
        var message: UnsafeMutablePointer<CChar>?
        let state = try withChecked(path) { creekdb_database_open($0, &config, &database, &message) }
        guard state == CREEKDB_SUCCESS, let database else { throw CreekdbError(try takeString(message)) }
        handle = database
    }

    deinit { creekdb_database_close(handle) }
}

/// One session.
public final class Connection {
    let database: Database
    let handle: OpaquePointer

    public init(_ database: Database) throws {
        var connection: OpaquePointer?
        try check(creekdb_connection_open(database.handle, &connection))
        self.database = database
        handle = connection!
    }

    deinit { creekdb_connection_close(handle) }

    /// A failed query may still hand out a result, which only says what went wrong.
    private func finish(_ state: creekdb_state, _ result: OpaquePointer?) throws -> QueryResult {
        if state != CREEKDB_SUCCESS {
            let failure = lastError()
            creekdb_query_result_destroy(result)
            throw failure
        }
        return QueryResult(self, result!)
    }

    /// Runs one or more ';'-separated statements.
    public func query(_ text: String) throws -> QueryResult {
        var result: OpaquePointer?
        let state = try withChecked(text) { creekdb_connection_query(handle, $0, &result) }
        return try finish(state, result)
    }

    public func prepare(_ text: String) throws -> PreparedStatement {
        var statement: OpaquePointer?
        let state = try withChecked(text) { creekdb_connection_prepare(handle, $0, &statement) }
        if state != CREEKDB_SUCCESS {
            let failure = lastError()
            creekdb_prepared_statement_destroy(statement)
            throw failure
        }
        return PreparedStatement(self, statement!)
    }

    /// Binds the parameters and runs the statement.
    public func execute(_ statement: PreparedStatement, _ parameters: [String: Value] = [:]) throws -> QueryResult {
        try statement.bind(parameters)
        var result: OpaquePointer?
        let state = creekdb_connection_execute(handle, statement.handle, &result)
        return try finish(state, result)
    }

    /// Runs the statement once for all the sets given here and those already added with `addBatch`: one
    /// execution, one snapshot. The result has a leading INT64 column "q", the index of each row's set.
    /// The batch is empty afterwards.
    public func executeBatch(_ statement: PreparedStatement, _ sets: [[String: Value]] = []) throws -> QueryResult {
        do {
            for set in sets {
                try statement.addBatch(set)
            }
        } catch { // a bad set does not stay for the next call
            creekdb_prepared_statement_clear_batch(statement.handle)
            throw error
        }
        var result: OpaquePointer?
        let state = creekdb_connection_execute_batch(handle, statement.handle, &result)
        let failure = state == CREEKDB_SUCCESS ? nil : lastError()
        creekdb_prepared_statement_clear_batch(statement.handle)
        if let failure {
            creekdb_query_result_destroy(result)
            throw failure
        }
        return QueryResult(self, result!)
    }

    public func setQueryTimeout(milliseconds: UInt64) {
        creekdb_connection_set_query_timeout(handle, milliseconds)
    }

    /// Cancels the running query; may be called from any thread.
    public func interrupt() {
        creekdb_connection_interrupt(handle)
    }
}

/// A prepared query. Parameters ($name) are bound by name, with or without '$'.
public final class PreparedStatement {
    let connection: Connection
    let handle: OpaquePointer

    init(_ connection: Connection, _ handle: OpaquePointer) {
        self.connection = connection
        self.handle = handle
    }

    deinit { creekdb_prepared_statement_destroy(handle) }

    public func bind(_ name: String, _ value: Value) throws {
        let v = try value.toC()
        defer { creekdb_value_destroy(v) }
        try withChecked(name) { try check(creekdb_prepared_statement_bind_value(handle, $0, v)) }
    }

    public func bind(_ parameters: [String: Value]) throws {
        for (name, value) in parameters {
            try bind(name, value)
        }
    }

    public func clearBindings() {
        creekdb_prepared_statement_clear_bindings(handle)
    }

    /// Binds these parameters and moves the bindings into the batch.
    public func addBatch(_ parameters: [String: Value] = [:]) throws {
        try bind(parameters)
        try check(creekdb_prepared_statement_add_batch(handle))
    }

    public var batchSize: UInt64 { creekdb_prepared_statement_get_batch_size(handle) }

    public func clearBatch() {
        creekdb_prepared_statement_clear_batch(handle)
    }
}

/// The outcome of a statement.
public final class QueryResult: CustomStringConvertible {
    let connection: Connection
    let handle: OpaquePointer

    init(_ connection: Connection, _ handle: OpaquePointer) {
        self.connection = connection
        self.handle = handle
    }

    deinit { creekdb_query_result_destroy(handle) }

    public var numRows: UInt64 { creekdb_query_result_get_num_rows(handle) }
    public var numColumns: UInt64 { creekdb_query_result_get_num_columns(handle) }
    public var compileTimeMs: Double { creekdb_query_result_get_compile_time_ms(handle) }
    public var executionTimeMs: Double { creekdb_query_result_get_execution_time_ms(handle) }

    public func columnNames() throws -> [String] {
        try (0..<numColumns).map { column in
            var name: UnsafeMutablePointer<CChar>?
            try check(creekdb_query_result_get_column_name(handle, column, &name))
            return try takeString(name)
        }
    }

    /// The types of the columns as text, such as "INT64" or "STRING[]".
    public func columnTypes() throws -> [String] {
        try (0..<numColumns).map { column in
            var type: OpaquePointer?
            try check(creekdb_query_result_get_column_type(handle, column, &type))
            defer { creekdb_logical_type_destroy(type) }
            return try takeString(creekdb_logical_type_to_string(type))
        }
    }

    public func value(row: UInt64, column: UInt64) throws -> Value {
        var v: OpaquePointer?
        try check(creekdb_query_result_get_value(handle, row, column, &v))
        defer { creekdb_value_destroy(v) }
        return try Value(fromC: v!)
    }

    public func rows() throws -> [[Value]] {
        let columns = numColumns
        return try (0..<numRows).map { row in
            try (0..<columns).map { column in try value(row: row, column: column) }
        }
    }

    /// The result of the next statement of a multi-statement query, or nil.
    public func nextResult() throws -> QueryResult? {
        if !creekdb_query_result_has_next_query_result(handle) { return nil }
        var next: OpaquePointer?
        try check(creekdb_query_result_get_next_query_result(handle, &next))
        return QueryResult(connection, next!)
    }

    /// Rows separated by newlines, columns by '|'.
    public var description: String {
        (try? takeString(creekdb_query_result_to_string(handle))) ?? ""
    }
}

/// A database value. Reading gives the case of the column's type. DECIMAL, UUID and JSON go in as
/// parameters as their text: the C API builds no such values.
public indirect enum Value: Equatable, ExpressibleByIntegerLiteral, ExpressibleByFloatLiteral,
    ExpressibleByStringLiteral, ExpressibleByBooleanLiteral, ExpressibleByNilLiteral, ExpressibleByArrayLiteral {
    case null
    case bool(Bool)
    case int8(Int8), int16(Int16), int32(Int32), int64(Int64), int128(Int128)
    case uint8(UInt8), uint16(UInt16), uint32(UInt32), uint64(UInt64), uint128(UInt128)
    case float(Float), double(Double)
    /// Exact text, such as "-12.50".
    case decimal(String)
    case string(String), json(String), uuid(String)
    case blob([UInt8])
    /// Days since 1970-01-01.
    case date(Int32)
    /// Microseconds since the epoch, UTC.
    case timestamp(Int64)
    case timestampSec(Int64), timestampMs(Int64), timestampNs(Int64), timestampTz(Int64)
    case interval(months: Int32, days: Int32, micros: Int64)
    /// [start, end) in microseconds; end is Int64.max when unbounded.
    case period(start: Int64, end: Int64)
    case internalId(tableId: UInt64, offset: UInt64)
    case list([Value]), array([Value])
    case map([(key: Value, value: Value)])
    /// Fields in order, as for the three below: NODE has _ID, _LABEL, then the properties; REL _SRC,
    /// _DST, _ID, _LABEL, then the properties; PATH _NODES, _RELS.
    case structure([(name: String, value: Value)])
    case node([(name: String, value: Value)])
    case rel([(name: String, value: Value)])
    case path([(name: String, value: Value)])
    case union(tag: String, value: Value)

    public init(integerLiteral value: Int64) { self = .int64(value) }
    public init(floatLiteral value: Double) { self = .double(value) }
    public init(stringLiteral value: String) { self = .string(value) }
    public init(booleanLiteral value: Bool) { self = .bool(value) }
    public init(nilLiteral: ()) { self = .null }
    public init(arrayLiteral elements: Value...) { self = .list(elements) }

    /// A field of a STRUCT, NODE, REL or PATH.
    public subscript(field: String) -> Value? {
        switch self {
        case .structure(let fields), .node(let fields), .rel(let fields), .path(let fields):
            return fields.first { $0.name == field }?.value
        default: return nil
        }
    }

    public static func == (a: Value, b: Value) -> Bool {
        func same(_ x: [(name: String, value: Value)], _ y: [(name: String, value: Value)]) -> Bool {
            x.count == y.count && zip(x, y).allSatisfy { $0.name == $1.name && $0.value == $1.value }
        }
        switch (a, b) {
        case (.null, .null): return true
        case (.bool(let x), .bool(let y)): return x == y
        case (.int8(let x), .int8(let y)): return x == y
        case (.int16(let x), .int16(let y)): return x == y
        case (.int32(let x), .int32(let y)): return x == y
        case (.int64(let x), .int64(let y)): return x == y
        case (.int128(let x), .int128(let y)): return x == y
        case (.uint8(let x), .uint8(let y)): return x == y
        case (.uint16(let x), .uint16(let y)): return x == y
        case (.uint32(let x), .uint32(let y)): return x == y
        case (.uint64(let x), .uint64(let y)): return x == y
        case (.uint128(let x), .uint128(let y)): return x == y
        case (.float(let x), .float(let y)): return x == y
        case (.double(let x), .double(let y)): return x == y
        case (.decimal(let x), .decimal(let y)), (.string(let x), .string(let y)), (.json(let x), .json(let y)),
            (.uuid(let x), .uuid(let y)):
            return x == y
        case (.blob(let x), .blob(let y)): return x == y
        case (.date(let x), .date(let y)): return x == y
        case (.timestamp(let x), .timestamp(let y)), (.timestampSec(let x), .timestampSec(let y)),
            (.timestampMs(let x), .timestampMs(let y)), (.timestampNs(let x), .timestampNs(let y)),
            (.timestampTz(let x), .timestampTz(let y)):
            return x == y
        case (.interval(let m, let d, let u), .interval(let m2, let d2, let u2)): return m == m2 && d == d2 && u == u2
        case (.period(let s, let e), .period(let s2, let e2)): return s == s2 && e == e2
        case (.internalId(let t, let o), .internalId(let t2, let o2)): return t == t2 && o == o2
        case (.list(let x), .list(let y)), (.array(let x), .array(let y)): return x == y
        case (.map(let x), .map(let y)):
            return x.count == y.count && zip(x, y).allSatisfy { $0.key == $1.key && $0.value == $1.value }
        case (.structure(let x), .structure(let y)), (.node(let x), .node(let y)), (.rel(let x), .rel(let y)),
            (.path(let x), .path(let y)):
            return same(x, y)
        case (.union(let t, let v), .union(let t2, let v2)): return t == t2 && v == v2
        default: return false
        }
    }

    /// A new value for a parameter; the caller destroys it.
    func toC() throws -> OpaquePointer {
        func checked(_ v: OpaquePointer?) throws -> OpaquePointer {
            guard let v else { throw lastError() }
            return v
        }
        func list(_ values: [Value]) throws -> OpaquePointer {
            var owned: [OpaquePointer?] = []
            defer { owned.forEach { creekdb_value_destroy($0) } }
            for value in values { owned.append(try value.toC()) }
            return try owned.withUnsafeBufferPointer {
                try checked(creekdb_value_create_list($0.baseAddress, UInt64($0.count)))
            }
        }
        switch self {
        case .null: return try checked(creekdb_value_create_null())
        case .bool(let v): return try checked(creekdb_value_create_bool(v))
        case .int8(let v): return try checked(creekdb_value_create_int8(v))
        case .int16(let v): return try checked(creekdb_value_create_int16(v))
        case .int32(let v): return try checked(creekdb_value_create_int32(v))
        case .int64(let v): return try checked(creekdb_value_create_int64(v))
        case .uint8(let v): return try checked(creekdb_value_create_uint8(v))
        case .uint16(let v): return try checked(creekdb_value_create_uint16(v))
        case .uint32(let v): return try checked(creekdb_value_create_uint32(v))
        case .uint64(let v): return try checked(creekdb_value_create_uint64(v))
        case .int128(let v):
            return try checked(creekdb_value_create_int128(creekdb_int128(low: UInt64(truncatingIfNeeded: v), high: Int64(truncatingIfNeeded: v >> 64))))
        case .uint128(let v):
            return try checked(creekdb_value_create_uint128(creekdb_uint128(low: UInt64(truncatingIfNeeded: v), high: UInt64(truncatingIfNeeded: v >> 64))))
        case .float(let v): return try checked(creekdb_value_create_float(v))
        case .double(let v): return try checked(creekdb_value_create_double(v))
        case .string(let s), .decimal(let s), .json(let s), .uuid(let s):
            return try withChecked(s) { try checked(creekdb_value_create_string($0)) }
        case .blob(let bytes):
            return try bytes.withUnsafeBufferPointer { try checked(creekdb_value_create_blob($0.baseAddress, UInt64($0.count))) }
        case .date(let v): return try checked(creekdb_value_create_date(v))
        case .timestamp(let v): return try checked(creekdb_value_create_timestamp(v))
        case .timestampSec(let v): return try checked(creekdb_value_create_timestamp_sec(v))
        case .timestampMs(let v): return try checked(creekdb_value_create_timestamp_ms(v))
        case .timestampNs(let v): return try checked(creekdb_value_create_timestamp_ns(v))
        case .timestampTz(let v): return try checked(creekdb_value_create_timestamp_tz(v))
        case .interval(let months, let days, let micros):
            return try checked(creekdb_value_create_interval(creekdb_interval(months: months, days: days, micros: micros)))
        case .list(let values), .array(let values): return try list(values)
        case .map(let entries):
            return try list(entries.map { .structure([(name: "key", value: $0.key), (name: "value", value: $0.value)]) })
        case .structure(let fields):
            var owned: [OpaquePointer?] = []
            defer { owned.forEach { creekdb_value_destroy($0) } }
            for field in fields { owned.append(try field.value.toC()) }
            var names: [UnsafeMutablePointer<CChar>?] = []
            defer { names.forEach { free($0) } }
            for field in fields {
                if field.name.utf8.contains(0) { throw CreekdbError("a string containing NUL cannot be passed to the database") }
                names.append(strdup(field.name))
            }
            let constNames = names.map { UnsafePointer<CChar>($0) }
            return try checked(creekdb_value_create_struct(constNames, owned, UInt64(fields.count)))
        case .period, .internalId, .node, .rel, .path, .union:
            throw CreekdbError("this kind of value cannot be a parameter")
        }
    }

    /// Converts a value; v stays owned by the caller.
    init(fromC v: OpaquePointer) throws {
        func fixed<T>(_ initial: T, _ get: (OpaquePointer, UnsafeMutablePointer<T>) -> creekdb_state) throws -> T {
            var out = initial
            try check(get(v, &out))
            return out
        }
        func text(_ get: (OpaquePointer, UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> creekdb_state) throws -> String {
            var out: UnsafeMutablePointer<CChar>?
            try check(get(v, &out))
            return try takeString(out)
        }
        func child(_ index: UInt64) throws -> Value {
            var out: OpaquePointer?
            try check(creekdb_value_get_child(v, index, &out))
            defer { creekdb_value_destroy(out) }
            return try Value(fromC: out!)
        }
        func children() throws -> [Value] {
            try (0..<creekdb_value_get_child_count(v)).map(child)
        }
        func fields() throws -> [(name: String, value: Value)] {
            try (0..<creekdb_value_get_child_count(v)).map { index in
                var name: UnsafeMutablePointer<CChar>?
                try check(creekdb_value_get_field_name(v, index, &name))
                return (name: try takeString(name), value: try child(index))
            }
        }
        if creekdb_value_is_null(v) {
            self = .null
            return
        }
        switch creekdb_value_get_type_id(v) {
        case CREEKDB_TYPE_ANY: self = .null
        case CREEKDB_TYPE_BOOL: self = .bool(try fixed(false, creekdb_value_get_bool))
        case CREEKDB_TYPE_INT8: self = .int8(try fixed(0, creekdb_value_get_int8))
        case CREEKDB_TYPE_INT16: self = .int16(try fixed(0, creekdb_value_get_int16))
        case CREEKDB_TYPE_INT32: self = .int32(try fixed(0, creekdb_value_get_int32))
        case CREEKDB_TYPE_INT64: self = .int64(try fixed(0, creekdb_value_get_int64))
        case CREEKDB_TYPE_UINT8: self = .uint8(try fixed(0, creekdb_value_get_uint8))
        case CREEKDB_TYPE_UINT16: self = .uint16(try fixed(0, creekdb_value_get_uint16))
        case CREEKDB_TYPE_UINT32: self = .uint32(try fixed(0, creekdb_value_get_uint32))
        case CREEKDB_TYPE_UINT64: self = .uint64(try fixed(0, creekdb_value_get_uint64))
        case CREEKDB_TYPE_INT128:
            let parts = try fixed(creekdb_int128(), creekdb_value_get_int128)
            self = .int128(Int128(parts.high) << 64 | Int128(parts.low))
        case CREEKDB_TYPE_UINT128:
            let parts = try fixed(creekdb_uint128(), creekdb_value_get_uint128)
            self = .uint128(UInt128(parts.high) << 64 | UInt128(parts.low))
        case CREEKDB_TYPE_FLOAT: self = .float(try fixed(0, creekdb_value_get_float))
        case CREEKDB_TYPE_DOUBLE: self = .double(try fixed(0, creekdb_value_get_double))
        case CREEKDB_TYPE_DECIMAL: self = .decimal(try text(creekdb_value_get_decimal_string))
        case CREEKDB_TYPE_STRING: self = .string(try text(creekdb_value_get_string))
        case CREEKDB_TYPE_JSON: self = .json(try text(creekdb_value_get_string))
        case CREEKDB_TYPE_UUID: self = .uuid(try text(creekdb_value_get_string))
        case CREEKDB_TYPE_BLOB:
            var data: UnsafeMutablePointer<UInt8>?
            var size: UInt64 = 0
            try check(creekdb_value_get_blob(v, &data, &size))
            defer { creekdb_free(data) }
            self = .blob(Array(UnsafeBufferPointer(start: data, count: Int(size))))
        case CREEKDB_TYPE_DATE: self = .date(try fixed(0, creekdb_value_get_date))
        case CREEKDB_TYPE_TIMESTAMP: self = .timestamp(try fixed(0, creekdb_value_get_timestamp))
        case CREEKDB_TYPE_TIMESTAMP_SEC: self = .timestampSec(try fixed(0, creekdb_value_get_timestamp_sec))
        case CREEKDB_TYPE_TIMESTAMP_MS: self = .timestampMs(try fixed(0, creekdb_value_get_timestamp_ms))
        case CREEKDB_TYPE_TIMESTAMP_NS: self = .timestampNs(try fixed(0, creekdb_value_get_timestamp_ns))
        case CREEKDB_TYPE_TIMESTAMP_TZ: self = .timestampTz(try fixed(0, creekdb_value_get_timestamp_tz))
        case CREEKDB_TYPE_INTERVAL:
            let parts = try fixed(creekdb_interval(), creekdb_value_get_interval)
            self = .interval(months: parts.months, days: parts.days, micros: parts.micros)
        case CREEKDB_TYPE_PERIOD:
            var start: Int64 = 0
            var end: Int64 = 0
            try check(creekdb_value_get_period(v, &start, &end))
            self = .period(start: start, end: end)
        case CREEKDB_TYPE_INTERNAL_ID:
            let parts = try fixed(creekdb_internal_id(), creekdb_value_get_internal_id)
            self = .internalId(tableId: parts.table_id, offset: parts.offset)
        case CREEKDB_TYPE_LIST: self = .list(try children())
        case CREEKDB_TYPE_ARRAY: self = .array(try children())
        case CREEKDB_TYPE_MAP:
            self = .map(try children().map { entry in
                guard let key = entry["key"], let value = entry["value"] else {
                    throw CreekdbError("a MAP entry without key and value")
                }
                return (key: key, value: value)
            })
        case CREEKDB_TYPE_STRUCT: self = .structure(try fields())
        case CREEKDB_TYPE_NODE: self = .node(try fields())
        case CREEKDB_TYPE_REL: self = .rel(try fields())
        case CREEKDB_TYPE_PATH: self = .path(try fields())
        case CREEKDB_TYPE_UNION:
            let tag = try text(creekdb_value_get_union_member_name)
            var member: OpaquePointer?
            try check(creekdb_value_get_union_value(v, &member))
            defer { creekdb_value_destroy(member) }
            self = .union(tag: tag, value: try Value(fromC: member!))
        default:
            throw CreekdbError("unknown value type \(creekdb_value_get_type_id(v).rawValue)")
        }
    }
}
