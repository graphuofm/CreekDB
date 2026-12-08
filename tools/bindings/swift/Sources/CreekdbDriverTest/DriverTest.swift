// Driver test of the Swift binding, on the GPU with a database on disk. Run by ctest as bindings.swift
// through tools/bindings/run_driver_test.sh, which sets CREEKDB_TEST_DATA and CREEKDB_TEST_DIR.
import Creekdb

#if canImport(Glibc)
import Glibc
#endif

func environment(_ name: String) -> String {
    guard let value = getenv(name) else { fatalError("\(name) is not set") }
    return String(cString: value)
}

func same(_ actual: Value, _ expected: Value, line: Int = #line) {
    if actual != expected {
        print("line \(line): expected \(expected), got \(actual)")
        exit(1)
    }
}

func same<T: Equatable>(_ actual: T, _ expected: T, line: Int = #line) {
    if actual != expected {
        print("line \(line): expected \(expected), got \(actual)")
        exit(1)
    }
}

func fails<T>(_ part: String, line: Int = #line, _ call: () throws -> T) {
    do {
        _ = try call()
    } catch let error as CreekdbError {
        if !part.isEmpty && !contains(error.message, part) {
            print("line \(line): the message should mention \(part): \(error.message)")
            exit(1)
        }
        return
    } catch {
        print("line \(line): not a CreekdbError: \(error)")
        exit(1)
    }
    print("line \(line): expected a failure mentioning \(part)")
    exit(1)
}

func contains(_ text: String, _ part: String) -> Bool {
    let (t, p) = (Array(text.utf8), Array(part.utf8))
    if p.count > t.count { return false }
    return (0...(t.count - p.count)).contains { Array(t[$0..<($0 + p.count)]) == p }
}

func writer(path: String, data: String) throws {
    let db = try Database(path: path, gpuMemoryLimit: 1 << 30)
    let conn = try Connection(db)

    // Create and load.
    _ = try conn.query("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, score DOUBLE, born DATE)")
    _ = try conn.query("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)")
    _ = try conn.query("COPY Person FROM '\(data)/person.csv' (HEADER=true)")
    _ = try conn.query("COPY Knows FROM '\(data)/knows.csv' (HEADER=true)")

    // Query: rows, columns, types.
    var r = try conn.query("MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name AS a, b.name AS b, k.since AS since ORDER BY since")
    same(r.numRows, 4)
    same(r.numColumns, 3)
    same(try r.columnNames(), ["a", "b", "since"])
    same(try r.columnTypes(), ["STRING", "STRING", "INT64"])
    same(.list(try r.rows()[0]), ["Ada", "Bob", 2010])
    same(try r.value(row: 3, column: 1), "Dee")
    same(r.executionTimeMs >= 0 && r.compileTimeMs >= 0, true)
    same(contains(r.description, "Ada|Bob|2010"), true)
    fails("") { try r.value(row: 99, column: 0) }

    // Value types.
    r = try conn.query("""
        RETURN NULL AS n, true AS b, CAST(7 AS INT8) AS i8, CAST(250 AS UINT8) AS u8,
        9007199254740993 AS big, CAST(18446744073709551615 AS UINT64) AS u64,
        CAST(-170141183460469231731687303715884105728 AS INT128) AS i128,
        CAST(1.5 AS FLOAT) AS f, 2.25 AS d, CAST('12.50' AS DECIMAL(6,2)) AS dec, 'tëxt😀' AS s, BLOB('ab') AS bin,
        UUID('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11') AS id, DATE('2024-02-29') AS day,
        TIMESTAMP('2024-02-29 12:00:00.123456') AS ts, INTERVAL('1 month 2 days') AS iv, [1, 2, 3] AS l,
        {x: 1, y: 'two'} AS st, MAP(['k'], [1]) AS m
        """)
    var row = try r.rows()[0]
    same(row[0], .null)
    same(row[1], .bool(true))
    same(row[2], .int8(7))
    same(row[3], .uint8(250))
    same(row[4], .int64(9007199254740993))
    same(row[5], .uint64(UInt64.max))
    same(row[6], .int128(Int128.min))
    same(row[7], .float(1.5))
    same(row[8], .double(2.25))
    same(row[9], .decimal("12.50"))
    same(row[10], "tëxt😀")
    same(row[11], .blob([97, 98]))
    same(row[12], .uuid("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"))
    same(row[13], .date(19782))
    same(row[14], .timestamp(1709208000123456))
    same(row[15], .interval(months: 1, days: 2, micros: 0))
    same(row[16], [1, 2, 3])
    same(row[17], .structure([(name: "x", value: 1), (name: "y", value: "two")]))
    same(row[18], .map([(key: "k", value: 1)]))

    // A node, a relationship, a path.
    r = try conn.query("MATCH p = (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 1 AND b.id = 2 RETURN a, k, p, id(a)")
    row = try r.rows()[0]
    if case .node = row[0] {} else { fatalError("not a node: \(row[0])") }
    same(row[0]["name"]!, "Ada")
    same(row[0]["_LABEL"]!, "Person")
    if case .rel = row[1] {} else { fatalError("not a rel: \(row[1])") }
    same(row[1]["since"]!, 2010)
    guard case .list(let nodes)? = row[2]["_NODES"] else { fatalError("no _NODES") }
    same(nodes.count, 2)
    guard case .internalId(_, let offset) = row[3] else { fatalError("no id") }
    same(offset, 0)

    // Prepared statement with parameters.
    let byAge = try conn.prepare("MATCH (p:Person) WHERE p.age >= $min RETURN p.name ORDER BY p.id")
    r = try conn.execute(byAge, ["min": 35])
    same(.list(try r.rows().map { .list($0) }), [["Ada"], ["Cid"]])
    r = try conn.execute(byAge, ["$min": .int32(40)])
    same(.list(try r.rows().map { .list($0) }), [["Cid"]])
    byAge.clearBindings()

    // A batch: one execution for all the sets, with the column q.
    r = try conn.executeBatch(byAge, [["min": 35], ["min": 40], ["min": 100]])
    same(try r.columnNames(), ["q", "p.name"])
    same(.list(try r.rows().map { .list($0) }), [[0, "Ada"], [0, "Cid"], [1, "Cid"]])
    same(byAge.batchSize, 0)
    fails("empty") { try conn.executeBatch(byAge) }
    // A set that cannot be bound fails the call and leaves nothing for the next one (review W19).
    fails("NUL") { try conn.executeBatch(byAge, [["min": 35], ["min": "a\0b"]]) }
    same(byAge.batchSize, 0)
    r = try conn.executeBatch(byAge, [["min": 40]])
    same(.list(try r.rows().map { .list($0) }), [[0, "Cid"]])

    // Each parameter type reaches the engine and comes back with the same value.
    let echo = try conn.prepare("RETURN $v AS v")
    let values: [Value] = [
        .null, .bool(true), .int8(-7), .int16(-300), .int32(70000), .int64(Int64.min), .uint8(255), .uint16(65535),
        .uint32(UInt32.max), .uint64(UInt64.max), .int128(Int128.min), .int128(Int128.max), .uint128(UInt128.max),
        .float(1.5), .double(-2.5), "héllo😀", .blob([1, 0, 255]), .date(-1), .timestamp(-1), .timestampSec(5),
        .timestampMs(6), .timestampNs(7), .timestampTz(8), .interval(months: 1, days: 2, micros: 3), [1, 2],
        .structure([(name: "a", value: 1), (name: "b", value: "x")]),
    ]
    for value in values {
        same(try conn.execute(echo, ["v": value]).value(row: 0, column: 0), value)
    }
    fails("NUL") { try echo.bind("v", "a\0b") }
    fails("cannot be a parameter") { try echo.bind("v", .period(start: 0, end: 1)) }

    // Several statements in one call; a write.
    r = try conn.query("RETURN 1 AS a; RETURN 2 AS b")
    let next = try r.nextResult()!
    same(try next.value(row: 0, column: 0), 2)
    same(try next.nextResult() == nil, true)
    _ = try conn.query("CREATE (:Person {id: 5, name: 'Eve', age: 22})")

    // Errors carry the database's message.
    fails("Parser") { try conn.query("MATCH (p:Person RETURN p") }
    fails("Nope") { try conn.query("MATCH (p:Nope) RETURN p") }
    fails("Nope") { try conn.prepare("MATCH (p:Nope) WHERE p.x = $x RETURN p") }
    fails("5") { try conn.query("CREATE (:Person {id: 5, name: 'dup'})") }
    fails("") { try Database(path: "/proc/nope/db", gpuMemoryLimit: 1 << 30) }
}

@main
struct DriverTest {
    static func main() throws {
        let path = environment("CREEKDB_TEST_DIR") + "/db"
        same(version().isEmpty, false)

        // Everything is released on return, the database last, however the variables were declared.
        try writer(path: path, data: environment("CREEKDB_TEST_DATA"))

        // What was written is there after reopening.
        let db = try Database(path: path, gpuMemoryLimit: 1 << 30)
        let conn = try Connection(db)
        let r = try conn.query("MATCH (p:Person) WHERE p.id >= 4 RETURN p.name, p.age ORDER BY p.id")
        same(.list(try r.rows().map { .list($0) }), [["Dee", .int32(30)], ["Eve", .int32(22)]])
        print("bindings.swift passed, library version \(version())")
    }
}
