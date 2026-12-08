// Durability through creekdb::Connection: every type comes back unchanged from every tier.
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <filesystem>
#include <fstream>
#include <limits>

#include <gtest/gtest.h>

#include "common/gpu.h"
#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "storage/buffer_manager.h"
#include "storage/compression.h"
#include "storage/storage_manager.h"
#include "storage/value_column.h"
#include "storage/transaction.h"

using namespace creekdb;

namespace {

SystemConfig config() {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    return c;
}

std::string run(Connection& conn, const std::string& text) {
    auto r = conn.query(text);
    EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    return r->isSuccess() ? r->toString() : "";
}

struct TempDir {
    std::string path;
    explicit TempDir(const std::string& name)
        : path((std::filesystem::temp_directory_path() /
                ("creekdb_durability_" + name + "_" + std::to_string(::getpid())))
                   .string()) {
        std::filesystem::remove_all(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

const char* ALL_TYPES =
    "CREATE NODE TABLE t (id INT64, b BOOLEAN, i8 INT8, i16 INT16, i32 INT32, u8 UINT8, u16 UINT16, "
    "u32 UINT32, u64 UINT64, i128 INT128, f FLOAT, d DOUBLE, d1 DECIMAL(9, 2), d2 DECIMAL(18, 4), "
    "d3 DECIMAL(38, 10), dt DATE, ts TIMESTAMP, tss TIMESTAMP_SEC, tsm TIMESTAMP_MS, tsn TIMESTAMP_NS, "
    "tz TIMESTAMP_TZ, iv INTERVAL, s STRING, bl BLOB, u UUID, l INT64[], ll STRING[][], a INT64[3], "
    "st STRUCT(x INT64, y STRING[]), m MAP(STRING, INT64), PRIMARY KEY (id))";

const std::vector<std::string> ROWS = {
    // Extremes.
    "{id: 1, b: true, i8: -128, i16: -32768, i32: -2147483648, u8: 255, u16: 65535, u32: 4294967295, "
    "u64: 18446744073709551615, i128: to_int128('170141183460469231731687303715884105727'), "
    "f: 1.5, d: -1.7976931348623157e308, d1: 9999999.99, d2: CAST('-99999999999999.9999' AS DECIMAL(18, 4)), "
    "d3: CAST('1234567890123456789012345678.0123456789' AS DECIMAL(38, 10)), dt: date('9999-12-31'), "
    "ts: timestamp('2262-04-11 23:47:16'), tss: CAST(timestamp('2000-01-01 00:00:01') AS TIMESTAMP_SEC), "
    "tsm: CAST(timestamp('1960-01-01 00:00:00.001') AS TIMESTAMP_MS), tsn: CAST(timestamp('2000-01-01 00:00:00.000001') AS TIMESTAMP_NS), "
    "tz: CAST(timestamp('2000-01-01 00:00:00') AS TIMESTAMP_TZ), iv: interval('2 years 3 days 4 hours'), "
    "s: 'plain', bl: encode('abc'), u: UUID('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'), "
    "l: [1, NULL, -3], ll: [['a', NULL], [], NULL], a: [1, 2, 3], st: {x: 1, y: ['p', NULL]}, "
    "m: map(['k1', 'k2'], [1, NULL])}",
    // Empties and NULL children.
    "{id: 2, s: '', l: [], ll: [], st: {x: NULL, y: []}, m: map(CAST([] AS STRING[]), CAST([] AS INT64[]))}",
    // All NULL.
    "{id: 3}",
    "{id: 4, d: 0.0 / 0.0, f: 1.0 / 0.0, s: concat('x', 'y'), d1: -0.01, i128: to_int128('-170141183460469231731687303715884105727')}",
};

std::string dump(Connection& c) {
    return run(c, "MATCH (n:t) RETURN n.id, n.b, n.i8, n.i16, n.i32, n.u8, n.u16, n.u32, n.u64, n.i128, n.f, n.d, "
                  "n.d1, n.d2, n.d3, n.dt, n.ts, n.tss, n.tsm, n.tsn, n.tz, n.iv, n.s, n.bl, n.u, n.l, n.ll, n.a, "
                  "n.st, n.m ORDER BY n.id");
}

} // namespace

TEST(DurabilityE2E, EveryTypeFromEveryTier) {
    TempDir dir("types");
    std::string expected;
    {
        Database db(dir.path, config());
        Connection c(&db);
        run(c, ALL_TYPES);
        for (auto& row : ROWS) {
            run(c, "CREATE (:t " + row + ")");
        }
        expected = dump(c);
        ASSERT_FALSE(expected.empty());
        // Host tier and spill.
        db.impl().storage().bufferManager().shrinkTo(0);
        EXPECT_EQ(dump(c), expected);
        db.impl().storage().bufferManager().setHostLimit(1);
        db.impl().storage().bufferManager().shrinkTo(0);
        EXPECT_EQ(dump(c), expected);
    }
    // Parquet (checkpoint on close).
    {
        Database db(dir.path, config());
        Connection c(&db);
        EXPECT_EQ(dump(c), expected);
        run(c, "CALL force_checkpoint_on_close = false");
        run(c, "MATCH (n:t {id: 3}) SET n.s = 'wal'"); // only in the WAL now
        run(c, "CREATE (:t " + ROWS[0].substr(0, 1) + "id: 5" + ROWS[0].substr(6) + ")");
        expected = dump(c);
    }
    // WAL replay.
    {
        Database db(dir.path, config());
        Connection c(&db);
        EXPECT_EQ(dump(c), expected);
        // Compressed in GPU memory, column by column.
        auto& sm = db.impl().storage();
        auto r = sm.beginReadOnly();
        auto& entry = r->catalog().getTable("t");
        std::vector<storage::property_id_t> ids;
        for (auto& p : entry.properties) {
            auto chunk = r->readSegment(entry.id, 0, {p.id});
            auto column = chunk.table->view().column(0);
            // Long enough to compress.
            std::vector<cudf::column_view> copies(100, column);
            auto many = cudf::concatenate(copies, gpu::stream(), gpu::memoryResource());
            auto compressed = storage::compressColumn(many->view());
            if (!compressed) {
                continue;
            }
            auto back = storage::decompressColumn(*compressed);
            auto a = storage::columnToValues(many->view(), p.type);
            auto b = storage::columnToValues(back->view(), p.type);
            ASSERT_EQ(a.size(), b.size()) << p.name;
            for (size_t i = 0; i < a.size(); i++) {
                ASSERT_EQ(a[i].toString(), b[i].toString()) << p.name << " row " << i << " " << compressed->name();
            }
        }
    }
}

// A list column whose lists are all empty has a child without children; compressing it threw, and the
// exception came out of whichever read or write was making room in the cache.
TEST(DurabilityE2E, EvictingEmptyListColumns) {
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE e (id INT64, tags STRING[], nested STRING[][], PRIMARY KEY (id))");
    run(c, "UNWIND range(1, 300) AS x CREATE (:e {id: x, tags: CAST([] AS STRING[]), nested: CAST([] AS STRING[][])})");
    auto& manager = db.impl().storage().bufferManager();
    manager.shrinkTo(1);
    EXPECT_EQ(run(c, "MATCH (n:e) RETURN count(*), sum(size(n.tags))"), "300|0");
}

// Parquet has no seconds: TIMESTAMP_SEC came back from a data file with every value multiplied by 1000
// (2000-01-01 read as the year 31969), also inside lists.
TEST(DurabilityE2E, TimestampSecondsFromAFile) {
    TempDir dir("seconds");
    const std::string q = "MATCH (n:e) RETURN n.id, n.t, n.l ORDER BY n.id";
    std::string expected;
    {
        Database db(dir.path, config());
        Connection c(&db);
        run(c, "CREATE NODE TABLE e (id INT64, t TIMESTAMP_SEC, l TIMESTAMP_SEC[], PRIMARY KEY (id))");
        run(c, "CREATE (:e {id: 1, t: CAST(timestamp('2000-01-01 00:00:01') AS TIMESTAMP_SEC), "
               "l: [CAST(timestamp('1960-05-05 12:00:00') AS TIMESTAMP_SEC), NULL]})");
        run(c, "CREATE (:e {id: 2})");
        expected = run(c, q);
        EXPECT_NE(expected.find("2000-01-01 00:00:01"), std::string::npos) << expected;
    }
    Database db(dir.path, config());
    Connection c(&db);
    EXPECT_EQ(run(c, q), expected);
    EXPECT_EQ(run(c, "MATCH (n:e) WHERE n.t > CAST(timestamp('1999-01-01') AS TIMESTAMP_SEC) RETURN n.id"), "1");
}

// Zone maps with NaN in a segment: cuDF's minmax may return NaN or skip it, and neither is a bound.
TEST(DurabilityE2E, ZoneMapsWithNaN) {
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE f (id INT64, d DOUBLE, PRIMARY KEY (id))");
    run(c, "CREATE (:f {id: 1, d: 0.0 / 0.0})");
    run(c, "CREATE (:f {id: 2, d: 5.0})");
    run(c, "CREATE (:f {id: 3, d: 5.0})");
    run(c, "CREATE (:f {id: 4, d: 0.0 / 0.0})");
    auto count = [&](const std::string& where) {
        return run(c, "MATCH (n:f) WHERE n.d " + where + " RETURN count(*)");
    };
    auto plain = [&](const std::string& where) {
        return run(c, "MATCH (n:f) WITH n.d + 0.0 AS d WHERE d " + where + " RETURN count(*)");
    };
    for (auto where : {"< 6.0", "<= 5.0", "> 4.0", ">= 5.0", "= 5.0", "<> 5.0", "<> 6.0", "> 6.0", "< 4.0"}) {
        EXPECT_EQ(count(where), plain(where)) << where;
    }
    // A NaN constant: <> holds for every row.
    auto r = db.impl().storage().beginReadOnly();
    auto& entry = r->catalog().getTable("f");
    auto nan = Value::fixed(LogicalType(TypeID::DOUBLE), std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(r->segmentsMatching(entry.id, entry.findProperty("d")->id, storage::CompareOp::NE, nan).size(), 1u);
}

// DDL and data mixed in the WAL, replayed without a checkpoint; then the same from the manifest.
TEST(DurabilityE2E, DdlInTheWal) {
    TempDir dir("ddl");
    auto noCheckpoint = [] {
        auto c = config();
        c.forceCheckpointOnClose = false;
        c.autoCheckpoint = false;
        return c;
    };
    auto state = [](Connection& c) {
        std::string s;
        for (auto q : {"CALL show_tables() RETURN name, comment ORDER BY name",
                 "MATCH (a:Renamed) RETURN a.id, a.w, a.added, a.seq ORDER BY a.id",
                 "MATCH (b:B) RETURN b.k ORDER BY b.k",
                 "MATCH (a:Renamed)-[e:R]->(b:Renamed) RETURN a.id, b.id, e.x, e.y ORDER BY a.id, b.id",
                 "MATCH (a:Renamed)-[e:R]->(b:B) RETURN a.id, b.k, e.x, e.y ORDER BY a.id, b.k",
                 "CALL show_sequences() RETURN name ORDER BY name", "RETURN m1(1)",
                 "RETURN currval('s1'), nextval('s1')"}) {
            s += run(c, q) + "\n--\n";
        }
        return s;
    };
    std::string expected;
    {
        Database db(dir.path, noCheckpoint());
        Connection c(&db);
        run(c, "CREATE NODE TABLE A (id INT64, v INT64, gone STRING, PRIMARY KEY (id))");
        run(c, "CREATE NODE TABLE B (k STRING, PRIMARY KEY (k))");
        run(c, "CREATE NODE TABLE Temp (id INT64, PRIMARY KEY (id))");
        run(c, "CREATE (:Temp {id: 1})");
        run(c, "CREATE REL TABLE R (FROM A TO A, x INT64)");
        run(c, "CREATE SEQUENCE s1 START 10 INCREMENT 5");
        run(c, "CREATE MACRO m1(x) AS x + 1");
        run(c, "UNWIND range(1, 40) AS i CREATE (:A {id: i, v: i * 2, gone: 'g'})");
        run(c, "CREATE (:B {k: 'p'})");
        run(c, "MATCH (a:A), (b:A) WHERE a.id = 1 AND b.id <= 3 CREATE (a)-[:R {x: b.id}]->(b)");
        run(c, "ALTER TABLE A DROP gone");
        run(c, "ALTER TABLE A RENAME v TO w");
        run(c, "ALTER TABLE A ADD added STRING DEFAULT 'dflt'");
        run(c, "ALTER TABLE A ADD seq INT64 DEFAULT nextval('s1')");
        run(c, "ALTER TABLE A RENAME TO Renamed");
        run(c, "COMMENT ON TABLE Renamed IS 'a comment'");
        run(c, "DROP TABLE Temp");
        run(c, "CREATE NODE TABLE Temp (other STRING, PRIMARY KEY (other))");
        run(c, "DROP TABLE Temp");
        run(c, "ALTER TABLE R ADD y STRING DEFAULT 'why'");
        run(c, "ALTER TABLE R ADD FROM Renamed TO B");
        run(c, "MATCH (a:Renamed {id: 2}), (b:B) CREATE (a)-[:R {x: 7}]->(b)");
        run(c, "MATCH (a:Renamed {id: 3}) SET a.added = 'set', a.w = NULL");
        run(c, "MATCH (a:Renamed {id: 1})-[e:R]->(b:Renamed {id: 2}) DELETE e");
        run(c, "BEGIN TRANSACTION");
        run(c, "CREATE (:B {k: 'rolled back'})");
        run(c, "ALTER TABLE Renamed ADD never INT64");
        run(c, "ROLLBACK");
        run(c, "BEGIN TRANSACTION");
        run(c, "CREATE (:B {k: 'q'})");
        run(c, "ALTER TABLE B ADD z INT64 DEFAULT 5");
        run(c, "MATCH (b:B {k: 'q'}) SET b.z = 6");
        run(c, "COMMIT");
        expected = state(c);
    }
    auto again = [&](const char* where) {
        Database db(dir.path, noCheckpoint());
        Connection c(&db);
        // currval of a fresh session, then one more value: advances s1 per reopen.
        auto got = state(c);
        EXPECT_NE(got.find("Renamed"), std::string::npos) << where;
        return got;
    };
    auto strip = [](std::string s) { return s.substr(0, s.rfind("\n--\n", s.size() - 5)); };
    auto first = again("wal");
    EXPECT_EQ(strip(first), strip(expected));
    {
        Database db(dir.path, config());
        Connection c(&db);
        run(c, "CHECKPOINT");
    }
    auto second = again("manifest");
    EXPECT_EQ(strip(second), strip(expected));
    Database db(dir.path, noCheckpoint());
    Connection c(&db);
    EXPECT_EQ(run(c, "MATCH (b:B) RETURN b.k, b.z ORDER BY b.k"), "p|5\nq|6");
    run(c, "ALTER TABLE R DROP FROM Renamed TO B");
    EXPECT_EQ(run(c, "MATCH (a:Renamed)-[e:R]->(b:B) RETURN count(*)"), "0");
    EXPECT_EQ(run(c, "MATCH (a:Renamed)-[e:R]->(b:Renamed) RETURN count(*)"), "2");
}

// A COPY that fails in its last file leaves nothing, and the table stays usable.
TEST(DurabilityE2E, FailedCopyLeavesNothing) {
    TempDir dir("copy");
    std::filesystem::create_directories(dir.path);
    auto file = [&](const std::string& name, const std::string& text) {
        auto path = dir.path + "/../" + std::to_string(::getpid()) + name;
        std::ofstream(path) << text;
        return path;
    };
    auto good = file("good.csv", "1,a\n2,b\n");
    auto dup = file("dup.csv", "3,c\n1,again\n");
    auto rel = file("rel.csv", "1,2\n1,99\n");
    std::string db1 = dir.path + "/db";
    {
        Database db(db1, config());
        Connection c(&db);
        run(c, "CREATE NODE TABLE N (id INT64, s STRING, PRIMARY KEY (id))");
        run(c, "CREATE REL TABLE E (FROM N TO N)");
        EXPECT_FALSE(c.query("COPY N FROM ['" + good + "', '" + dup + "']")->isSuccess());
        EXPECT_EQ(run(c, "MATCH (n:N) RETURN count(*)"), "0");
        run(c, "COPY N FROM '" + good + "'");
        EXPECT_EQ(run(c, "MATCH (n:N) RETURN n.id, n.s ORDER BY n.id"), "1|a\n2|b");
        EXPECT_FALSE(c.query("COPY E FROM '" + rel + "'")->isSuccess());
        EXPECT_EQ(run(c, "MATCH ()-[e:E]->() RETURN count(*)"), "0");
        run(c, "CREATE (:N {id: 3, s: 'c'})");
    }
    Database db(db1, config());
    Connection c(&db);
    EXPECT_EQ(run(c, "MATCH (n:N) RETURN count(*)"), "3");
    EXPECT_EQ(run(c, "MATCH ()-[e:E]->() RETURN count(*)"), "0");
    for (auto& p : {good, dup, rel}) {
        std::filesystem::remove(p);
    }
}

// A JSON column: the type reader stopped at the type before it, so a database with one could not be
// opened again ("Corrupted file: unknown type id").
TEST(DurabilityE2E, JsonColumnSurvivesReopen) {
    TempDir dir("json");
    {
        Database db(dir.path, config());
        Connection c(&db);
        run(c, "CREATE NODE TABLE j (id INT64, d JSON, PRIMARY KEY (id))");
        run(c, "CREATE (:j {id: 1, d: to_json('{\"a\": 1}')})");
        EXPECT_NE(run(c, "MATCH (n:j) RETURN n.d").find("a"), std::string::npos);
        run(c, "CALL force_checkpoint_on_close = false");
    } // WAL only: the catalog record names the type
    {
        Database db(dir.path, config());
        Connection c(&db);
        EXPECT_EQ(run(c, "MATCH (n:j) RETURN count(*)"), "1");
        run(c, "CHECKPOINT");
    }
    Database db(dir.path, config()); // manifest: catalog and statistics
    Connection c(&db);
    EXPECT_NE(run(c, "MATCH (n:j) RETURN n.d").find("a"), std::string::npos);
}

// Column types with their defaults: the catalog, the WAL's ADD_COLUMN and the data files.
TEST(DurabilityE2E, DefaultsOfEveryType) {
    TempDir dir("defaults");
    struct Case {
        std::string type, literal;
    };
    const std::vector<Case> cases = {
        {"BOOLEAN", "true"},
        {"INT8", "-5"},
        {"UINT16", "65000"},
        {"INT128", "to_int128('-170141183460469231731687303715884105727')"},
        {"UINT128", "CAST('340282366920938463463374607431768211455' AS UINT128)"},
        {"FLOAT", "1.5"},
        {"DOUBLE", "-2.25"},
        {"DECIMAL(9, 2)", "CAST('-1.25' AS DECIMAL(9, 2))"},
        {"DECIMAL(38, 3)", "CAST('-12345678901234567890123.456' AS DECIMAL(38, 3))"},
        {"DATE", "date('1960-02-29')"},
        {"TIMESTAMP", "timestamp('1960-02-29 01:02:03')"},
        {"TIMESTAMP_SEC", "CAST(timestamp('1960-02-29 01:02:03') AS TIMESTAMP_SEC)"},
        {"INTERVAL", "interval('3 days')"},
        {"STRING", "'text'"},
        {"BLOB", "encode('abc')"},
        {"UUID", "UUID('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11')"},
        {"JSON", "to_json('[1, 2]')"},
        {"INT64[]", "[1, 2]"},
        {"STRING[][]", "[['a'], []]"},
        {"INT64[2]", "[3, 4]"},
        {"STRUCT(a INT64, b STRING)", "{a: 1, b: 'x'}"},
        {"MAP(STRING, INT64)", "map(['k'], [1])"},
        {"UNION(x INT64, y STRING)", "union_value(y := 'u')"},
    };
    auto noCheckpoint = [] {
        auto c = config();
        c.forceCheckpointOnClose = false;
        c.autoCheckpoint = false;
        return c;
    };
    std::vector<std::string> columns;
    std::string expected;
    auto dumpAll = [&](Connection& c) {
        std::string s;
        for (auto& name : columns) {
            s += name + "=" + run(c, "MATCH (n:d) RETURN n." + name + " ORDER BY n.id") + "\n";
        }
        return s;
    };
    {
        Database db(dir.path, noCheckpoint());
        Connection c(&db);
        run(c, "CREATE NODE TABLE d (id INT64, PRIMARY KEY (id))");
        run(c, "CREATE (:d {id: 1})");
        run(c, "CREATE (:d {id: 2})");
        int i = 0;
        for (auto& k : cases) {
            auto name = "c" + std::to_string(i++);
            auto r = c.query("ALTER TABLE d ADD " + name + " " + k.type + " DEFAULT " + k.literal);
            ASSERT_TRUE(r->isSuccess()) << k.type << ": " << r->getErrorMessage();
            columns.push_back(name);
        }
        run(c, "CREATE (:d {id: 3})");
        expected = dumpAll(c);
    }
    {
        Database db(dir.path, noCheckpoint());
        Connection c(&db);
        EXPECT_EQ(dumpAll(c), expected); // WAL
        run(c, "CHECKPOINT");
    }
    {
        Database db(dir.path, noCheckpoint());
        Connection c(&db);
        EXPECT_EQ(dumpAll(c), expected); // files
        db.impl().storage().bufferManager().shrinkTo(0);
        EXPECT_EQ(dumpAll(c), expected); // host tier
    }
}

// A Parquet file with another time resolution than the column: the numbers must be converted.
TEST(DurabilityE2E, CopyParquetOtherTimeResolution) {
    TempDir dir("copyms");
    std::filesystem::create_directories(dir.path);
    Database db(":memory:", config());
    Connection c(&db);
    auto file = dir.path + "/ms.parquet";
    run(c, "CREATE NODE TABLE s (id INT64, t TIMESTAMP_MS, PRIMARY KEY (id))");
    run(c, "CREATE (:s {id: 1, t: CAST(timestamp('2000-01-01 00:00:01') AS TIMESTAMP_MS)})");
    run(c, "COPY (MATCH (n:s) RETURN n.id, n.t) TO '" + file + "'");
    for (auto type : {"TIMESTAMP", "TIMESTAMP_SEC", "TIMESTAMP_NS"}) {
        auto name = std::string("d") + type;
        run(c, "CREATE NODE TABLE " + name + " (id INT64, t " + type + ", PRIMARY KEY (id))");
        run(c, "COPY " + name + " FROM '" + file + "'");
        auto got = run(c, "MATCH (n:" + name + ") RETURN n.t");
        EXPECT_NE(got.find("2000-01-01 00:00:01"), std::string::npos) << type << ": " << got;
    }
}

// A write of zero rows is still a WAL record, and must replay.
TEST(DurabilityE2E, EmptyWritesReplay) {
    TempDir dir("emptywal");
    std::filesystem::create_directories(dir.path);
    auto file = dir.path + "/dup.csv";
    std::ofstream(file) << "1,a\n";
    auto db1 = dir.path + "/db";
    auto noCheckpoint = [] {
        auto c = config();
        c.forceCheckpointOnClose = false;
        c.autoCheckpoint = false;
        return c;
    };
    {
        Database db(db1, noCheckpoint());
        Connection c(&db);
        run(c, "CREATE NODE TABLE N (id INT64, s STRING, l INT64[], PRIMARY KEY (id))");
        run(c, "CREATE REL TABLE E (FROM N TO N, w STRING)");
        run(c, "CREATE (:N {id: 1, s: 'keep'})");
        // Every row of the file is a duplicate: a batch of no rows goes in.
        run(c, "COPY N (id, s) FROM '" + file + "' (IGNORE_ERRORS = true)");
        run(c, "MATCH (a:N {id: 1}), (b:N) WHERE b.id = 99 CREATE (a)-[:E {w: 'x'}]->(b)");
        run(c, "MATCH (n:N) WHERE n.id = 99 SET n.s = 'none'");
        run(c, "MATCH (n:N) WHERE n.id = 99 DELETE n");
    }
    Database db(db1, noCheckpoint());
    Connection c(&db);
    EXPECT_EQ(run(c, "MATCH (n:N) RETURN n.id, n.s"), "1|keep");
}

// Only a call of a macro that reaches nextval, or of nextval, makes a read a write: naming one in a string,
// a comment or a property does not. Those failed in a read-only transaction and while another connection wrote.
TEST(DurabilityE2E, MentioningASequenceMacroIsARead) {
    TempDir dir("macro_mention");
    Database db(dir.path, config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, next_id INT64, PRIMARY KEY(id))");
    run(c, "CREATE (:T {id: 1, next_id: 5})");
    run(c, "CREATE SEQUENCE s");
    run(c, "CREATE MACRO next_id() AS nextval('s')");
    run(c, "CREATE MACRO other() AS next_id() + 1");
    run(c, "CREATE MACRO plain() AS 'next_id() nextval(1)'");
    const std::vector<std::string> reads = {
        "RETURN 'next_id' AS x",
        "RETURN 'next_id()' AS x",
        "RETURN \"nextval('s')\" AS x",
        "/* next_id() nextval('s') */ RETURN 1 AS x",
        "MATCH (t:T) RETURN t.next_id",
        "MATCH (t:T) RETURN t.next_id AS nextval",
        "RETURN plain()",
    };
    // In an explicit read-only transaction, with nobody else around.
    run(c, "BEGIN TRANSACTION READ ONLY");
    for (const auto& q : reads) {
        run(c, q);
    }
    for (const auto* q : {"RETURN next_id()", "RETURN other()", "RETURN nextval('s')", "RETURN NEXTVAL ('s')"}) {
        EXPECT_FALSE(c.query(q)->isSuccess()) << q;
    }
    run(c, "COMMIT");
    // While another connection holds the write slot.
    Connection writer(&db);
    run(writer, "BEGIN TRANSACTION");
    run(writer, "CREATE (:T {id: 2})");
    for (const auto& q : reads) {
        run(c, q);
    }
    run(writer, "ROLLBACK");
    // The calls still write.
    run(c, "RETURN next_id()");
    run(c, "RETURN other()");
    EXPECT_EQ(run(c, "RETURN currval('s')"), "2");
}

// nextval behind a macro: the text of the statement does not say it writes, so it ran in a read-only
// transaction, whose values reach no log. After a crash the same numbers are handed out again.
TEST(DurabilityE2E, SequenceBehindAMacroIsDurable) {
    TempDir dir("macroseq");
    auto noCheckpoint = [] {
        auto c = config();
        c.forceCheckpointOnClose = false;
        c.autoCheckpoint = false;
        return c;
    };
    std::string first;
    {
        Database db(dir.path, noCheckpoint());
        Connection c(&db);
        run(c, "CREATE SEQUENCE s START 100");
        run(c, "CREATE MACRO next_id() AS nextval('s')");
        first = run(c, "RETURN next_id()");
    }
    Database db(dir.path, noCheckpoint());
    Connection c(&db);
    EXPECT_NE(run(c, "RETURN next_id()"), first);
}
