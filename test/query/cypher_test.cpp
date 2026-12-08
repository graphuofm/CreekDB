// End-to-end tests of the language surface (guide/07): statements CY, table functions TF, settings
// CFG, through creekdb::Connection on the GPU.
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <thread>

#include <cudf/interop.hpp>

#include "common/gpu.h"
#include "db_util.h"
#include "expression/fusion.h"
#include "creekdb/creekdb.h"
#include "creekdb/creekdb_c.h" // the Arrow C data interface structs
#include "main/connection_impl.h"
#include "main/host_threads.h"
#include "main/query_result_impl.h"
#include "processor/chunk_util.h"
#include "processor/table_function.h"
#include "storage/buffer_manager.h"

using namespace creekdb;
namespace fs = std::filesystem;

namespace {

// A WAL without commit records holds just its file header.
constexpr uint64_t EMPTY_WAL = 24;

// KERN-B9: automatic checkpoints run on a background thread; the WAL size of a file after one, waited for (30 s).
uint64_t walSizeAfterAutoCheckpoint(const fs::path& wal) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (fs::file_size(wal) != EMPTY_WAL && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return fs::file_size(wal);
}

fs::path tempDir(const std::string& name) {
    auto dir = fs::path(::testing::TempDir()) / "creekdb_cypher_test" / name;
    fs::remove_all(dir);
    fs::create_directories(dir);
    return dir;
}

void writeText(const fs::path& path, const std::string& content) {
    std::ofstream(path) << content;
}

std::string readText(const fs::path& path) {
    std::ifstream in(path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

} // namespace

class CypherTest : public ::testing::Test {
protected:
    void SetUp() override {
        db = std::make_unique<Database>(":memory:", qtest::testConfig());
        conn = std::make_unique<Connection>(db.get());
    }

    std::string q(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "";
    }
    std::string err(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_FALSE(r->isSuccess()) << text;
        return r->getErrorMessage();
    }
    std::string setting(const std::string& name) {
        return q("CALL current_setting('" + name + "') RETURN *");
    }

    void people() {
        q("CREATE NODE TABLE P(id INT64, name STRING, age INT64, PRIMARY KEY(id))");
        q("CREATE REL TABLE Knows(FROM P TO P, since INT64)");
        q("CREATE (:P {id: 1, name: 'a', age: 10})");
        q("CREATE (:P {id: 2, name: 'b', age: 20})");
        q("CREATE (:P {id: 3, name: 'c', age: 30})");
        q("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:Knows {since: 2000}]->(b)");
        q("MATCH (a:P {id: 2}), (b:P {id: 3}) CREATE (a)-[:Knows {since: 2010}]->(b)");
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

// ---- CY-52: REL TABLE GROUP

TEST_F(CypherTest, RelTableGroup) {
    q("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE B(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE GROUP G(FROM A TO B, FROM B TO A, w INT64)");
    q("CREATE (:A {id: 1}), (:B {id: 2})");
    q("MATCH (a:A), (b:B) CREATE (a)-[:G {w: 5}]->(b), (b)-[:G {w: 6}]->(a)");
    EXPECT_EQ(q("MATCH (a:A)-[e:G]->(b:B) RETURN e.w, label(e)"), "5|G");
    EXPECT_EQ(q("MATCH (a)-[e:G]->(b) RETURN sum(e.w)"), "11");
    EXPECT_EQ(q("CALL show_connection('G') RETURN *"), "A|B|id|id\nB|A|id|id");
    q("DROP TABLE G");
    EXPECT_NE(err("MATCH ()-[e:G]->() RETURN e").find("G"), std::string::npos);
}

// ---- CY-58: CREATE TYPE

TEST_F(CypherTest, UserDefinedTypes) {
    q("CREATE TYPE D AS STRUCT(age INT64, name STRING)");
    EXPECT_NE(err("CREATE TYPE D AS INT64").find("Duplicated"), std::string::npos);
    q("CREATE NODE TABLE T(id INT64, d D, PRIMARY KEY(id))");
    q("CREATE (:T {id: 5, d: {age: 3, name: 'x'}})");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.d, struct_extract(t.d, 'age')"), "{age: 3, name: x}|3");
    // A user-defined name may shadow a built-in type name.
    q("CREATE TYPE SMALLINT AS INT32");
    EXPECT_EQ(q("RETURN typeof(CAST(3 AS SMALLINT))"), "INT32");
    q("CREATE TYPE H AS STRING");
    q("ALTER TABLE T ADD h H DEFAULT 'tall'");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.h"), "tall");
    EXPECT_EQ(q("RETURN CAST(1 AS H)"), "1");
    q("DROP TYPE H");
    EXPECT_NE(err("RETURN CAST(1 AS H)").find("H"), std::string::npos);
}

// ---- CY-80, CY-81, CY-82, CY-83: lexical rules and errors

TEST_F(CypherTest, LexicalRules) {
    // Comments, semicolons, keyword case, backquotes, UTF-8.
    people();
    EXPECT_EQ(q("mAtCh (p:P) /* comment; with semicolon */ wHeRe p.id = 1 // tail\n rEtUrN p.name"), "a");
    EXPECT_EQ(q("MATCH (`a b`:P {id: 2}) RETURN `a b`.name AS `x y`"), "b");
    q("CREATE NODE TABLE 日本(名前 STRING, PRIMARY KEY(名前))");
    q("CREATE (:日本 {名前: 'é'})");
    EXPECT_EQ(q("MATCH (あ:日本) RETURN あ.名前"), "é");
    // Names are case-insensitive: tables, properties, variables.
    EXPECT_EQ(q("MATCH (Abc:p {ID: 3}) RETURN abc.NAME, ABC.Age"), "c|30");
    EXPECT_EQ(q("WITH 1 AS x RETURN X"), "1");
    // Several statements, empty ones skipped: each has its result.
    auto r = conn->query("RETURN 1;; RETURN 2; ");
    ASSERT_TRUE(r->isSuccess());
    EXPECT_EQ(r->toString(), "1");
    ASSERT_NE(r->getNextResult(), nullptr);
    EXPECT_EQ(r->getNextResult()->toString(), "2");
}

TEST_F(CypherTest, ReservedWords) {
    // Reserved in the reference shell: rejected unquoted, fine with backquotes.
    for (const char* word : {"ORDER", "where", "UNION", "Table", "NULL", "CASE", "GROUP", "DISTINCT", "PRIMARY"}) {
        EXPECT_NE(err(std::string("RETURN 1 AS ") + word).find("Parser error"), std::string::npos) << word;
        EXPECT_EQ(q(std::string("RETURN 1 AS `") + word + "`"), "1");
    }
    // Keywords that are not reserved work as names.
    for (const char* word : {"MATCH", "RETURN", "limit", "COUNT", "SKIP", "COPY", "Node", "Rel"}) {
        EXPECT_EQ(q(std::string("RETURN 1 AS ") + word), "1") << word;
    }
}

TEST_F(CypherTest, OpenCypherDifferences) {
    people();
    // Not in this dialect (as in the reference); S1 in SPEC_DECISIONS lists what we add.
    EXPECT_NE(err("MATCH (n:P) FINISH").find("Parser error"), std::string::npos);
    EXPECT_NE(err("LOAD CSV FROM 'x' AS line RETURN line").find("Parser error"), std::string::npos);
    EXPECT_NE(err("CREATE INDEX ON :P(id)").find("Parser error"), std::string::npos);
    EXPECT_NE(err("MATCH (n:P) USING INDEX n:P(id) RETURN n").find("Parser error"), std::string::npos);
}

TEST_F(CypherTest, ErrorKinds) {
    people();
    // Each kind of failure reports its kind (S3: the wording is ours).
    EXPECT_EQ(err("MATCH (n:P RETURN n").rfind("Parser error", 0), 0u);
    EXPECT_EQ(err("MATCH (n:Nope) RETURN n").rfind("Binder error", 0), 0u);
    EXPECT_EQ(err("MATCH (n:P) RETURN m").rfind("Binder error", 0), 0u);
    EXPECT_EQ(err("MATCH (n:P) RETURN abs(n.name)").rfind("Binder error", 0), 0u);
    EXPECT_EQ(err("CALL nope() RETURN *").rfind("Catalog error", 0), 0u);
    EXPECT_EQ(err("RETURN 1 / 0 + error('boom')").rfind("Runtime error", 0), 0u);
    EXPECT_EQ(err("COMMIT").rfind("Transaction error", 0), 0u);
    EXPECT_EQ(err("COPY P FROM '/nonexistent/file.csv'").rfind("Copy error", 0), 0u);
    EXPECT_EQ(err("CREATE (:P {id: 1, name: 'dup', age: 1})").rfind("Runtime error", 0), 0u);
}

// ---- TF-02

TEST_F(CypherTest, StorageMetadataFunctions) {
    people();
    EXPECT_EQ(q("CALL storage_info('P') WHERE column_name = 'id' RETURN sum(num_values)"), "3");
    EXPECT_EQ(q("CALL stats_info('P') RETURN cardinality, id_distinct_count"), "3|3");
    EXPECT_EQ(q("CALL fsm_info() RETURN count(*)"), "0");
    EXPECT_EQ(q("CALL file_info() RETURN count(*) > 0"), "true");
    EXPECT_EQ(q("CALL bm_info() RETURN `gpu memory limit` > 0, `gpu cache limit` > 0"), "true|true");
}

// ---- CFG-01, CFG-20: threads

TEST_F(CypherTest, Threads) {
    auto max = db->impl().config().maxNumThreads;
    EXPECT_EQ(setting("threads"), std::to_string(max));
    q("CALL threads = 2");
    EXPECT_EQ(setting("threads"), "2");
    EXPECT_EQ(main::hostThreads(), 2u);
    EXPECT_NE(err("CALL threads = 0").find("threads"), std::string::npos);
    EXPECT_NE(err("CALL threads = " + std::to_string(max + 1)).find("maxNumThreads"), std::string::npos);
    q("CALL threads = " + std::to_string(max));
}

TEST(CypherConfigTest, MaxNumThreadsAndBufferPool) {
    auto config = qtest::testConfig();
    config.maxNumThreads = 3;
    config.hostMemoryLimit = uint64_t{1} << 30;
    Database db(":memory:", config);
    Connection conn(&db);
    EXPECT_EQ(conn.query("CALL current_setting('threads') RETURN *")->toString(), "3");
    EXPECT_FALSE(conn.query("CALL threads = 4")->isSuccess());
    EXPECT_TRUE(conn.query("CALL threads = 1")->isSuccess());
    EXPECT_EQ(main::hostThreads(), 1u);
    EXPECT_EQ(db.impl().storage().config().hostCacheBytes, uint64_t{1} << 30);
    Connection other(&db);
    EXPECT_TRUE(other.query("CALL threads = 3")->isSuccess());
}

// ---- CFG-03

TEST_F(CypherTest, VarLengthDefaultDepth) {
    people();
    EXPECT_EQ(setting("var_length_extend_max_depth"), "30");
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[:Knows*]->(b:P) RETURN count(*)"), "2");
    q("CALL var_length_extend_max_depth = 1");
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[:Knows*]->(b:P) RETURN count(*)"), "1");
    // An explicit upper bound is unaffected.
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[:Knows*1..2]->(b:P) RETURN count(*)"), "2");
}

// ---- CFG-05

TEST_F(CypherTest, ZoneMapSetting) {
    people();
    const std::string query = "MATCH (p:P) WHERE p.age > 15 RETURN p.id ORDER BY p.id";
    auto plan = [&] { return conn->query("EXPLAIN " + query)->impl().planText; };
    EXPECT_NE(plan().find("zone filters: 1"), std::string::npos);
    EXPECT_EQ(q(query), "2\n3");
    q("CALL enable_zone_map = false");
    EXPECT_EQ(plan().find("zone filters"), std::string::npos);
    EXPECT_EQ(q(query), "2\n3");
}

// ---- CFG-06

TEST_F(CypherTest, FilePaths) {
    people();
    auto home = tempDir("home");
    auto search = tempDir("search");
    writeText(search / "extra.csv", "10,x,1\n");
    writeText(home / "homefile.csv", "11,y,2\n");
    // Relative paths are searched in file_search_path; `~` is home_directory.
    EXPECT_NE(err("COPY P FROM 'extra.csv'").find("extra.csv"), std::string::npos);
    q("CALL file_search_path = '/nonexistent," + search.string() + "'");
    q("COPY P FROM 'extra.csv'");
    q("CALL home_directory = '" + home.string() + "'");
    q("COPY P FROM '~/homefile.csv'");
    EXPECT_EQ(q("LOAD FROM '~/homefile.csv' RETURN column0"), "11");
    q("COPY (RETURN 1 AS x) TO '~/out.csv'");
    EXPECT_EQ(readText(home / "out.csv"), "1\n");
    EXPECT_EQ(q("MATCH (p:P) WHERE p.id >= 10 RETURN p.name ORDER BY p.id"), "x\ny");
}

// ---- CFG-11

TEST_F(CypherTest, DebugSwitches) {
    people();
    // enable_plan_optimizer off: same rows, no reordering.
    const std::string query = "MATCH (a:P)-[:Knows]->(b:P {id: 3}) RETURN a.id";
    EXPECT_EQ(q(query), "2");
    q("CALL enable_plan_optimizer = false");
    EXPECT_EQ(q(query), "2");
    // enable_internal_catalog: rel tables' storage tables appear in SHOW_TABLES.
    EXPECT_EQ(q("CALL show_tables() WHERE name = 'Knows_P_P' RETURN count(*)"), "0");
    q("CALL enable_internal_catalog = true");
    EXPECT_EQ(q("CALL show_tables() WHERE name = 'Knows_P_P' RETURN type"), "INTERNAL");
    // disable_map_key_check (default on): duplicates pass; off: a runtime error.
    EXPECT_EQ(q("RETURN map(['a', 'a'], [1, 2])"), "{a=1, a=2}");
    q("CALL disable_map_key_check = false");
    EXPECT_NE(err("RETURN map(['a', 'a'], [1, 2])").find("duplicate key"), std::string::npos);
    EXPECT_EQ(q("RETURN map(['a', 'b'], [1, 2])"), "{a=1, b=2}");
    // debug_enable_multi_writes: a second writer waits for the first instead of failing.
    Connection other(db.get());
    q("BEGIN TRANSACTION");
    q("CREATE (:P {id: 10, name: 'x', age: 1})");
    EXPECT_FALSE(other.query("CREATE (:P {id: 11, name: 'y', age: 2})")->isSuccess());
    other.query("CALL debug_enable_multi_writes = true");
    std::thread writer([&] {
        EXPECT_TRUE(other.query("CREATE (:P {id: 11, name: 'y', age: 2})")->isSuccess());
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    q("COMMIT");
    writer.join();
    EXPECT_EQ(q("MATCH (p:P) WHERE p.id >= 10 RETURN count(*)"), "2");
}

// ---- CFG-21, CFG-24

TEST(CypherConfigTest, InMemoryPaths) {
    auto dir = tempDir("cwd_check");
    auto before = fs::current_path();
    fs::current_path(dir);
    for (const char* path : {"", ":memory:"}) {
        Database db(path, qtest::testConfig());
        Connection conn(&db);
        ASSERT_TRUE(conn.query("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")->isSuccess());
        ASSERT_TRUE(conn.query("CREATE (:T {id: 1})")->isSuccess());
        EXPECT_EQ(conn.query("MATCH (t:T) RETURN t.id")->toString(), "1");
        EXPECT_TRUE(conn.query("CHECKPOINT")->isSuccess());
    }
    EXPECT_TRUE(fs::is_empty(dir));
    fs::current_path(before);
}

TEST(CypherConfigTest, CompressionReadOnlyAndMaxSize) {
    auto bytesOf = [](bool compress) {
        auto dir = tempDir(compress ? "zstd" : "plain");
        auto config = qtest::testConfig();
        config.enableCompression = compress;
        {
            Database db((dir / "db").string(), config);
            Connection conn(&db);
            EXPECT_TRUE(conn.query("CREATE NODE TABLE T(id INT64, s STRING, PRIMARY KEY(id))")->isSuccess());
            EXPECT_TRUE(conn.query("UNWIND range(1, 20000) AS i CREATE (:T {id: i, s: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'})")->isSuccess());
            EXPECT_TRUE(conn.query("CHECKPOINT")->isSuccess());
            EXPECT_EQ(conn.query("MATCH (t:T) RETURN count(*)")->toString(), "20000");
        }
        uint64_t total = 0;
        for (const auto& f : fs::directory_iterator(dir / "db" / "data")) {
            total += f.file_size();
        }
        return total;
    };
    auto compressed = bytesOf(true);
    auto plain = bytesOf(false);
    EXPECT_GT(plain, 2 * compressed);

    // Read-only: reads work, writes fail.
    auto dir = tempDir("readonly");
    auto path = (dir / "db").string();
    auto config = qtest::testConfig();
    {
        Database db(path, config);
        Connection conn(&db);
        ASSERT_TRUE(conn.query("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")->isSuccess());
        ASSERT_TRUE(conn.query("CREATE (:T {id: 1})")->isSuccess());
    }
    {
        auto ro = config;
        ro.readOnly = true;
        Database db(path, ro);
        Connection conn(&db);
        EXPECT_EQ(conn.query("MATCH (t:T) RETURN t.id")->toString(), "1");
        EXPECT_FALSE(conn.query("CREATE (:T {id: 2})")->isSuccess());
    }
    // maxDBSize: the commit that would pass it fails, the database stays as it was.
    {
        auto small = config;
        small.maxDBSize = 64 * 1024;
        auto dir2 = tempDir("maxsize");
        Database db((dir2 / "db").string(), small);
        Connection conn(&db);
        ASSERT_TRUE(conn.query("CREATE NODE TABLE T(id INT64, s STRING, PRIMARY KEY(id))")->isSuccess());
        ASSERT_TRUE(conn.query("CREATE (:T {id: 0, s: 'x'})")->isSuccess());
        auto big = conn.query("UNWIND range(1, 100000) AS i CREATE (:T {id: i, s: 'yyyyyyyyyyyyyyyyyyyyyyyy'})");
        ASSERT_FALSE(big->isSuccess());
        EXPECT_NE(big->getErrorMessage().find("maxDBSize"), std::string::npos);
        EXPECT_EQ(conn.query("MATCH (t:T) RETURN count(*)")->toString(), "1");
    }
}

TEST(CypherConfigTest, ThreadQosIgnoredOffMacOs) {
    auto config = qtest::testConfig();
    config.threadQos = 0x19; // QOS_CLASS_USER_INITIATED on macOS
    Database db(":memory:", config);
    Connection conn(&db);
    EXPECT_EQ(conn.query("RETURN 1")->toString(), "1");
}

// ---- CFG-30, CFG-31, CFG-32, CFG-35

TEST_F(CypherTest, GpuDevices) {
    EXPECT_EQ(setting("gpu_devices"), "0");
    q("CALL gpu_devices = '0'");
    EXPECT_NE(err("CALL gpu_devices = '1'").find("runs on GPU 0"), std::string::npos);
    EXPECT_NE(err("CALL gpu_devices = ''").find("CPU"), std::string::npos);
}

TEST_F(CypherTest, GpuMemoryLimit) {
    people();
    const auto limit = [&] { return q("CALL bm_info() RETURN `gpu cache limit`"); };
    const auto initial = limit();
    q("CALL gpu_memory_limit = 4096");
    EXPECT_EQ(setting("gpu_memory_limit"), "4096");
    EXPECT_EQ(limit(), "4096");
    // Past the limit segments are evicted and the query still answers.
    EXPECT_EQ(q("MATCH (a:P)-[:Knows]->(b:P) RETURN sum(a.age + b.age)"), "80");
    EXPECT_LE(db->impl().storage().bufferManager().stats().deviceBytes, uint64_t{1} << 20);
    q("CALL gpu_memory_limit = 0");
    EXPECT_EQ(limit(), initial);
}

TEST_F(CypherTest, DevicePlacement) {
    EXPECT_EQ(setting("device_placement"), "AUTO");
    q("CALL device_placement = 'gpu'");
    EXPECT_EQ(setting("device_placement"), "GPU");
    EXPECT_EQ(q("RETURN 1"), "1");
    q("CALL device_placement = 'auto'");
    EXPECT_NE(err("CALL device_placement = 'cpu'").find("no CPU execution path"), std::string::npos);
    EXPECT_NE(err("CALL device_placement = 'tpu'").find("device_placement"), std::string::npos);
}

TEST_F(CypherTest, GpuDeterministic) {
    q("CREATE NODE TABLE N(id INT64, g INT64, x DOUBLE, PRIMARY KEY(id))");
    q("CREATE NODE TABLE M(id INT64, g INT64, PRIMARY KEY(id))");
    q("UNWIND range(1, 5000) AS i CREATE (:N {id: i, g: i % 97, x: 0.1 * i + 1.0 / i})");
    q("UNWIND range(1, 300) AS i CREATE (:M {id: i, g: i % 97})");
    q("CALL gpu_deterministic = true");
    const std::string join = "MATCH (n:N), (m:M) WHERE n.g = m.g RETURN n.id, m.id";
    const std::string group = "MATCH (n:N) RETURN n.g, sum(n.x), collect(n.id)";
    const std::string sum = "MATCH (n:N), (m:M) WHERE n.g = m.g RETURN n.g, sum(n.x * m.id)";
    auto a = q(join), b = q(group), c = q(sum);
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(q(join), a);
        EXPECT_EQ(q(group), b);
        EXPECT_EQ(q(sum), c);
    }
    // Groups in key order, join rows in (probe row, build row) order.
    EXPECT_EQ(q(group).rfind("0|", 0), 0u);
}

// ---- CY-07, CY-08, CY-11: recursive patterns

TEST_F(CypherTest, RecursivePredicatesAndProjection) {
    people();
    // Predicates on rels and on intermediate nodes; a conjunct mixing both is rejected.
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[e:Knows*1..2 (r, n | WHERE r.since < 2005)]->(b:P) RETURN b.id"), "2");
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[e:Knows*1..2 (r, n | WHERE n.age > 25)]->(b:P) RETURN b.id"), "2");
    EXPECT_NE(err("MATCH (a:P)-[e:Knows*1..2 (r, n | WHERE r.since > n.age)]->(b:P) RETURN b.id").find("not both"),
        std::string::npos);
    // Projection: path values carry only the listed properties.
    auto r = conn->query("MATCH (a:P {id: 1})-[e:Knows*2..2 (r, n | {r.since}, {n.name})]->(b:P) RETURN e");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    const auto& type = r->getColumnTypes()[0];
    EXPECT_EQ(type.toString().find("age"), std::string::npos) << type.toString();
    auto text = r->toString();
    EXPECT_NE(text.find("name: b"), std::string::npos) << text;
    EXPECT_NE(text.find("since: 2000"), std::string::npos) << text;
    EXPECT_EQ(text.find("age"), std::string::npos) << text;
    EXPECT_NE(err("MATCH (a:P)-[e:Knows*1..2 (r, n | {r.nope}, {})]->(b:P) RETURN e").find("nope"), std::string::npos);
    // Empty lists keep only ids and labels; WHERE and projection together.
    auto ids = q("MATCH (a:P {id: 1})-[e:Knows*2..2 (r, n | WHERE r.since > 1 | {}, {})]->(b:P) RETURN e");
    EXPECT_EQ(ids.find("name"), std::string::npos) << ids;
    EXPECT_EQ(ids.find("since"), std::string::npos) << ids;
    // A named path: end nodes keep every property, intermediate nodes only the listed ones.
    EXPECT_EQ(q("MATCH p = (a:P {id: 1})-[e:Knows*2..2 (r, n | {r.since}, {n.name})]->(b:P) "
                "RETURN properties(nodes(p), 'name'), properties(nodes(p), 'age'), properties(rels(p), 'since')"),
        "[a, b, c]|[10, , 30]|[2000, 2010]");
}

TEST_F(CypherTest, WeightedShortestCost) {
    people();
    q("MATCH (a:P {id: 1}), (b:P {id: 3}) CREATE (a)-[:Knows {since: 7000}]->(b)");
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[e:Knows* WSHORTEST(since) 1..3]->(b:P {id: 3}) RETURN cost(e), length(e)"),
        "4010.0|2");
    EXPECT_EQ(q("MATCH p = (a:P {id: 1})-[e:Knows* ALL WSHORTEST(since) 1..3]->(b:P {id: 3}) RETURN cost(p)"),
        "4010.0");
    EXPECT_NE(err("MATCH (a:P)-[e:Knows*1..2]->(b:P) RETURN cost(e)").find("COST"), std::string::npos);
}

// ---- CY-17, CY-20, CY-21, CY-59

TEST_F(CypherTest, UnionRules) {
    people();
    EXPECT_EQ(q("RETURN 1 AS a UNION ALL RETURN 1 AS b"), "1\n1");
    EXPECT_EQ(q("MATCH (p:P) RETURN p.age AS a UNION MATCH (p:P) WHERE p.id = 1 RETURN p.age AS a ORDER BY a"),
        "10\n20\n30");
    EXPECT_NE(err("RETURN 1 AS a, 2 AS b UNION RETURN 3 AS a").find("number of columns"), std::string::npos);
    EXPECT_NE(err("RETURN 1 AS a UNION RETURN 2.5 AS a").find("data type"), std::string::npos);
    EXPECT_NE(err("RETURN 1 AS a UNION ALL RETURN 2 AS a UNION RETURN 3 AS a").find("together"), std::string::npos);
}

TEST_F(CypherTest, CountSubqueryDistinct) {
    people();
    q("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:Knows {since: 2001}]->(b)");
    EXPECT_EQ(q("MATCH (a:P) RETURN a.id, COUNT { MATCH (a)-[:Knows]->(b:P) } ORDER BY a.id"), "1|2\n2|1\n3|0");
    EXPECT_EQ(q("MATCH (a:P) RETURN a.id, COUNT { MATCH (a)-[:Knows]->(b:P) RETURN DISTINCT b.id } ORDER BY a.id"),
        "1|1\n2|1\n3|0");
    EXPECT_EQ(q("MATCH (a:P) WHERE COUNT { MATCH (a)-[r:Knows]->(b:P) RETURN DISTINCT b.id, r.since } = 2 RETURN a.id"), "1");
    EXPECT_EQ(q("RETURN COUNT { MATCH (b:P) RETURN DISTINCT b.age > 15 }"), "2");
}

TEST_F(CypherTest, CallYieldRules) {
    people();
    EXPECT_EQ(q("CALL show_tables() WHERE name = 'P' RETURN name, type"), "P|NODE");
    // YIELD lists every column, optionally renamed.
    EXPECT_EQ(q("CALL show_connection('Knows') YIELD `source table name` AS s, `destination table name`, "
                "`source table primary key`, `destination table primary key` RETURN s"),
        "P");
    EXPECT_NE(err("CALL show_tables() YIELD id RETURN id").find("YIELD"), std::string::npos);
    EXPECT_NE(err("CALL show_tables() YIELD nope RETURN 1").find("nope"), std::string::npos);
    EXPECT_NE(err("CALL nope() RETURN 1").find("nope"), std::string::npos);
}

TEST_F(CypherTest, MacroKinds) {
    people();
    q("CREATE MACRO lit() AS 42");
    q("CREATE MACRO add(x, y := 40, z := 7) AS x + y + z");
    q("CREATE MACRO kind(x) AS CASE WHEN x > 15 THEN 'old' ELSE 'young' END");
    q("CREATE MACRO fn(s) AS upper(s) + 'X'");
    q("CREATE MACRO prop(n) AS n.age");
    q("CREATE MACRO var(v) AS v");
    EXPECT_EQ(q("RETURN lit(), add(1), add(1, 2), add(1, 2, 3), add(1, z := 0)"), "42|48|10|6|41");
    EXPECT_EQ(q("MATCH (p:P) RETURN kind(p.age), fn(p.name), prop(p), var(p.id) ORDER BY p.id"),
        "young|AX|10|1\nold|BX|20|2\nold|CX|30|3");
    EXPECT_NE(err("RETURN add()").find("add"), std::string::npos);
    EXPECT_NE(err("CREATE MACRO lit() AS 1").find("lit"), std::string::npos);
    EXPECT_EQ(q("CALL show_macros() WHERE name = 'lit' RETURN body"), "42");
    q("DROP MACRO lit");
    EXPECT_NE(err("RETURN lit()").find("LIT"), std::string::npos);
}

// ---- TF-05

TEST_F(CypherTest, ProjectGraphCypher) {
    people();
    q("CREATE (:P {id: 4, name: 'd', age: 40})");
    q("MATCH (a:P {id: 3}), (b:P {id: 4}) CREATE (a)-[:Knows {since: 2020}]->(b)");
    // Only the rels since before 2015 and their ends; node 4 is out of the graph.
    q("CALL PROJECT_GRAPH_CYPHER('G', 'MATCH (a:P)-[r:Knows]->(b:P) WHERE r.since < 2015 RETURN a, r, b')");
    EXPECT_EQ(q("CALL SHOW_PROJECTED_GRAPHS() RETURN *"), "G|CYPHER");
    EXPECT_EQ(q("CALL PROJECTED_GRAPH_INFO('G') RETURN *"),
        "MATCH (a:P)-[r:Knows]->(b:P) WHERE r.since < 2015 RETURN a, r, b");
    EXPECT_EQ(q("CALL WEAKLY_CONNECTED_COMPONENTS('G') WITH group_id, count(*) AS c RETURN c ORDER BY c"), "3");
    q("CALL PROJECT_GRAPH('Whole', ['P'], ['Knows'])");
    EXPECT_EQ(q("CALL WEAKLY_CONNECTED_COMPONENTS('Whole') WITH group_id, count(*) AS c RETURN c"), "4");
    // The graph follows the data: the next call sees a new qualifying rel.
    q("MATCH (a:P {id: 3}), (b:P {id: 4}) CREATE (a)-[:Knows {since: 2001}]->(b)");
    EXPECT_EQ(q("CALL WEAKLY_CONNECTED_COMPONENTS('G') WITH group_id, count(*) AS c RETURN c"), "4");
    // Nodes only, no rels.
    q("CALL PROJECT_GRAPH_CYPHER('N', 'MATCH (n:P) WHERE n.age < 25 RETURN n')");
    EXPECT_EQ(q("CALL WEAKLY_CONNECTED_COMPONENTS('N') RETURN count(*)"), "2");
    EXPECT_NE(err("CALL PROJECT_GRAPH_CYPHER('X', 'MATCH (n:P) RETURN n.id')").find("variables"), std::string::npos);
    EXPECT_NE(err("CALL PROJECT_GRAPH_CYPHER('G', 'MATCH (n:P) RETURN n')").find("already exists"), std::string::npos);
    q("CALL DROP_PROJECTED_GRAPH('G')");
    EXPECT_EQ(q("CALL SHOW_PROJECTED_GRAPHS() WHERE name = 'G' RETURN count(*)"), "0");
}

// ---- CY-23, CY-36: other sources of LOAD FROM and COPY FROM

TEST_F(CypherTest, ClientTablesAndOtherSources) {
    people();
    auto rows = [](std::vector<std::vector<Value>> values) {
        processor::Schema schema;
        schema.add("k", TypeID::INT64);
        schema.add("v", TypeID::STRING);
        return processor::chunkFromRows(schema, values);
    };
    auto frame = rows({{Value(int64_t{7}), Value("x")}, {Value(int64_t{8}), Value("y")}});
    conn->registerTable("df", std::move(frame.table), {"k", "v"}, {TypeID::INT64, TypeID::STRING});
    EXPECT_EQ(q("LOAD FROM df WHERE k > 7 RETURN k, v"), "8|y");
    EXPECT_EQ(q("LOAD FROM $df RETURN sum(k)"), "15");
    EXPECT_NE(err("LOAD FROM nope RETURN *").find("nope"), std::string::npos);
    q("CREATE NODE TABLE T(id INT64, name STRING, PRIMARY KEY(id))");
    q("COPY T FROM df");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.id, t.name ORDER BY t.id"), "7|x\n8|y");
    conn->unregisterTable("df");
    EXPECT_NE(err("LOAD FROM df RETURN *").find("df"), std::string::npos);
    // A table function and a query as the source.
    EXPECT_EQ(q("LOAD FROM show_connection('Knows') RETURN `source table name`"), "P");
    EXPECT_NE(err("LOAD FROM (MATCH (p:P) RETURN p.id) RETURN *").find("subquery"), std::string::npos); // as the reference
    q("COPY T FROM (MATCH (p:P {id: 1}) RETURN p.id + 100, p.name)");
    EXPECT_EQ(q("MATCH (t:T) WHERE t.id > 100 RETURN t.name"), "a");
}

TEST_F(CypherTest, LoadFromFileOptions) {
    auto dir = tempDir("load");
    writeText(dir / "a.csv", "x|y\n1|a\n2|b\nbad|c\n");
    const std::string a = (dir / "a.csv").string();
    EXPECT_EQ(q("LOAD WITH HEADERS (x INT64, y STRING) FROM '" + a + "' (HEADER=true, DELIM='|', IGNORE_ERRORS=true) "
                "WHERE x > 1 RETURN y, x"), "b|2");
    EXPECT_EQ(q("LOAD WITH HEADERS (x INT64, y STRING) FROM '" + a + "' (HEADER=true, DELIM='|', IGNORE_ERRORS=true) "
                "RETURN count(*), sum(x)"), "2|3");
    EXPECT_EQ(q("LOAD FROM '" + a + "' (HEADER=true, DELIM='|') RETURN x, y"), "1|a\n2|b\nbad|c");
    EXPECT_EQ(q("LOAD WITH HEADERS (x INT64, y STRING) FROM '" + a + "' (HEADER=true, DELIM='|', SKIP=1, IGNORE_ERRORS=true) RETURN x"), "2");
}

// ---- CY-72, CY-73, TF-04

TEST_F(CypherTest, AttachUseDetach) {
    auto dir = tempDir("attach");
    const auto other = (dir / "other").string();
    {
        Database d(other, qtest::testConfig());
        Connection c(&d);
        ASSERT_TRUE(c.query("CREATE NODE TABLE Far(id INT64, name STRING, PRIMARY KEY(id))")->isSuccess());
        ASSERT_TRUE(c.query("CREATE (:Far {id: 1, name: 'far'})")->isSuccess());
    }
    q("CREATE NODE TABLE Near(id INT64, name STRING, PRIMARY KEY(id))");
    q("ATTACH '" + other + "' AS g (dbtype creekdb)");
    EXPECT_EQ(q("CALL show_attached_databases() RETURN *"), "g|creekdb");
    EXPECT_EQ(q("LOAD FROM g.Far RETURN *"), "1|far");
    q("COPY Near FROM g.Far");
    EXPECT_EQ(q("MATCH (n:Near) RETURN n.name"), "far");
    // USE: queries run on the attached database; unqualified LOAD FROM names read its tables.
    q("USE g");
    EXPECT_EQ(q("MATCH (f:Far) RETURN f.name"), "far");
    EXPECT_EQ(q("LOAD FROM Far RETURN id"), "1");
    q("DETACH g");
    EXPECT_EQ(q("CALL show_attached_databases() RETURN count(*)"), "0");
    EXPECT_NE(err("MATCH (f:Far) RETURN f.name").find("Far"), std::string::npos);
    EXPECT_EQ(q("MATCH (n:Near) RETURN count(*)"), "1");
}

TEST_F(CypherTest, ExtensionStatements) {
    EXPECT_NE(q("LOAD EXTENSION json").find("json"), std::string::npos);
    EXPECT_NE(q("INSTALL json").find("json"), std::string::npos);
    EXPECT_NE(q("UPDATE json").find("json"), std::string::npos);
    EXPECT_NE(q("LOAD sqlite").find("sqlite"), std::string::npos);
    EXPECT_EQ(q("CALL show_loaded_extensions() WHERE `extension name` = 'sqlite' RETURN `extension source`"), "OFFICIAL");
    EXPECT_EQ(q("CALL show_official_extensions() WHERE name = 'sqlite' RETURN preinstalled"), "false");
    EXPECT_NE(err("UNINSTALL nope").find("nope"), std::string::npos);
    EXPECT_NE(err("LOAD EXTENSION nope").find("nope"), std::string::npos);
}

// ---- CY-30, CY-31, CY-34

TEST_F(CypherTest, MergePatterns) {
    q("CREATE NODE TABLE P(id INT64, age INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE K(FROM P TO P, w INT64)");
    // Nothing matches: the whole pattern is created; then it matches.
    EXPECT_EQ(q("MERGE (a:P {id: 1})-[e:K {w: 1}]->(b:P {id: 2}) RETURN a.id, e.w, b.id"), "1|1|2");
    EXPECT_EQ(q("MERGE (a:P {id: 1})-[e:K {w: 1}]->(b:P {id: 2}) RETURN a.id, e.w, b.id"), "1|1|2");
    EXPECT_EQ(q("MATCH ()-[e:K]->() RETURN count(*)"), "1");
    // The ends exist, the rel does not: creating the nodes again violates the key.
    EXPECT_NE(err("MERGE (a:P {id: 1})-[e:K {w: 2}]->(b:P {id: 2})").find("uplicate"), std::string::npos);
    EXPECT_EQ(q("MATCH (p:P) RETURN count(*)"), "2");
    // Named path, several patterns.
    EXPECT_EQ(q("MERGE p = (a:P {id: 5})-[:K]->(b:P {id: 6}) RETURN length(p), a.id"), "1|5");
    EXPECT_EQ(q("MERGE (a:P {id: 7}), (b:P {id: 8}) RETURN a.id, b.id"), "7|8");
    EXPECT_EQ(q("MERGE (a:P {id: 7}), (b:P {id: 8}) RETURN a.id, b.id"), "7|8");
    // A bound end and a new end; ON CREATE / ON MATCH on each.
    EXPECT_EQ(q("MATCH (a:P {id: 1}) MERGE (a)-[e:K {w: 7}]->(b:P {id: 9}) ON CREATE SET e.w = 100, b.age = 3 "
                "RETURN e.w, b.id, b.age"),
        "100|9|3");
    EXPECT_EQ(q("MATCH (a:P {id: 1}) MERGE (a)-[e:K {w: 100}]->(b:P {id: 9}) ON CREATE SET e.w = 0 ON MATCH SET e.w = 200 "
                "RETURN e.w"),
        "200");
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[e:K]->(b:P) RETURN e.w, b.id ORDER BY b.id"), "1|2\n200|9");
    // Once per distinct key among the rows without a match, values from the rows.
    EXPECT_EQ(q("UNWIND [20, 20, 21] AS x MERGE (a:P {id: x})-[e:K {w: x}]->(b:P {id: x + 1000}) "
                "RETURN x, a.id, e.w, b.id ORDER BY x"),
        "20|20|20|1020\n20|20|20|1020\n21|21|21|1021");
    EXPECT_EQ(q("MATCH (a:P)-[e:K]->(b:P) WHERE a.id >= 20 RETURN count(*)"), "2");
    // Reversed pattern: the rel goes from the left end's right.
    EXPECT_EQ(q("MATCH (a:P {id: 2}) MERGE (x:P {id: 50})<-[e:K {w: 9}]-(a) RETURN x.id"), "50");
    EXPECT_EQ(q("MATCH (a:P {id: 2})-[e:K {w: 9}]->(b:P) RETURN b.id"), "50");
    // Errors.
    EXPECT_NE(err("MERGE (:P)").find("primary key"), std::string::npos);
    EXPECT_NE(err("MERGE (n:P {age: 10})").find("primary key"), std::string::npos);
    EXPECT_NE(err("MATCH (a:P {id: 1}) MERGE (a) RETURN a.id").find("create"), std::string::npos);
    EXPECT_NE(err("MERGE (a:P {id: 1})-[e:K]-(b:P {id: 2})").find("directed"), std::string::npos);
    // SET forms after ON CREATE / ON MATCH.
    EXPECT_EQ(q("MERGE (n:P {id: 60}) ON CREATE SET n = {age: 4} RETURN n.age"), "4");
    EXPECT_EQ(q("MERGE (n:P {id: 60}) ON MATCH SET n += {age: 5} RETURN n.age"), "5");
}

TEST_F(CypherTest, CreateForms) {
    q("CREATE NODE TABLE S(id SERIAL, v INT64 DEFAULT 7, PRIMARY KEY(id))");
    q("CREATE NODE TABLE D(id INT64 DEFAULT nextval('q'), PRIMARY KEY(id))");
    q("CREATE SEQUENCE q START 10");
    q("CREATE NODE TABLE T(id INT64, name STRING, PRIMARY KEY(id))");
    q("CREATE REL TABLE R(FROM T TO T, FROM T TO S, w INT64 DEFAULT 1)");
    // A node without any property; defaults fill in.
    q("CREATE (:S)");
    q("CREATE (:S {v: 8}), (:S)");
    EXPECT_EQ(q("MATCH (s:S) RETURN s.id, s.v ORDER BY s.id"), "0|7\n1|8\n2|7");
    q("CREATE (:D)");
    EXPECT_EQ(q("MATCH (d:D) RETURN d.id"), "10");
    // Rels between new and bound nodes, either direction, and back references.
    q("CREATE (a:T {id: 1, name: 'x'})-[:R {w: 2}]->(b:T {id: 2}), (b)<-[:R]-(c:T {id: 3})");
    EXPECT_EQ(q("MATCH (a:T)-[e:R]->(b:T) RETURN a.id, e.w, b.id ORDER BY a.id"), "1|2|2\n3|1|2");
    EXPECT_EQ(q("MATCH (s:S {id: 0}), (t:T {id: 1}) CREATE (t)-[r:R]->(s) RETURN r.w, label(r)"), "1|R");
    // Rows give one node per row.
    q("UNWIND [10, 11] AS i CREATE (:T {id: i, name: 'n' + cast(i AS STRING)})");
    EXPECT_EQ(q("MATCH (t:T) WHERE t.id >= 10 RETURN t.name ORDER BY t.name"), "n10\nn11");
    // Errors.
    EXPECT_NE(err("CREATE (:T {name: 'x'})").find("primary key"), std::string::npos);
    EXPECT_NE(err("CREATE (a:T {id: 100})-[:R]-(b:T {id: 101})").find("directed"), std::string::npos);
    EXPECT_NE(err("CREATE (:T {id: 1})").find("uplicate"), std::string::npos);
    EXPECT_NE(err("CREATE (:T {id: 200, nope: 1})").find("nope"), std::string::npos);
}

TEST_F(CypherTest, ReadsSeeEarlierWrites) {
    people();
    // Within a statement: clauses after a write read the new state.
    EXPECT_EQ(q("MATCH (p:P {id: 1}) SET p.age = 11 WITH p MATCH (q:P) WHERE q.age <= 11 RETURN q.id"), "1");
    EXPECT_EQ(q("CREATE (n:P {id: 9, name: 'n', age: 90}) WITH n MATCH (m:P) RETURN count(*), max(m.age)"), "4|90");
    EXPECT_EQ(q("MATCH (a:P {id: 9}), (b:P {id: 1}) CREATE (a)-[:Knows {since: 1}]->(b) "
                "WITH a MATCH (a)-[r:Knows]->(c:P) RETURN c.name, r.since"), "a|1");
    EXPECT_EQ(q("MATCH (a:P {id: 9})-[r:Knows]->() DELETE r WITH 1 AS x MATCH (:P {id: 9})-[r2:Knows]->() RETURN count(*)"),
        "0");
    EXPECT_EQ(q("MATCH (n:P {id: 9}) DELETE n WITH 1 AS x MATCH (m:P) RETURN count(*)"), "3");
    // In the same clause chain: RETURN after SET sees the new value of the variable.
    EXPECT_EQ(q("MATCH (p:P {id: 2}) SET p.age = p.age + 1 RETURN p.age"), "21");
    // Within a transaction: later statements read earlier ones.
    q("BEGIN TRANSACTION");
    q("CREATE (:P {id: 30, name: 't', age: 1})");
    EXPECT_EQ(q("MATCH (p:P {id: 30}) RETURN p.name"), "t");
    q("MATCH (p:P {id: 30}) SET p.name = 'u'");
    EXPECT_EQ(q("MATCH (p:P {id: 30}) RETURN p.name"), "u");
    q("ROLLBACK");
    EXPECT_EQ(q("MATCH (p:P {id: 30}) RETURN count(*)"), "0");
}

// ---- CY-74

TEST_F(CypherTest, ExportImportDatabase) {
    q("CREATE SEQUENCE sq START 5 INCREMENT 2");
    q("CREATE TYPE TT AS STRUCT(a INT64, b STRING)");
    q("CREATE NODE TABLE P(id SERIAL, name STRING DEFAULT 'x', c INT64 DEFAULT nextval('sq'), t TT, l INT64[], "
      "PRIMARY KEY(id))");
    q("CREATE NODE TABLE Q(k STRING, PRIMARY KEY(k))");
    q("CREATE REL TABLE R(FROM P TO P, FROM P TO Q, w DOUBLE, MANY_ONE)");
    q("CREATE REL TABLE E(FROM Q TO Q)");
    q("COMMENT ON TABLE P IS 'it\\'s people'");
    q("CREATE MACRO m(x, y := 2) AS x + y");
    q("CREATE (:P {name: 'a,b', t: {a: 1, b: 'u'}, l: [1, 2]}), (:P), (:Q {k: 'q1'}), (:Q {k: 'q2'})");
    q("MATCH (a:P {id: 0}), (b:P {id: 1}) CREATE (a)-[:R {w: 1.5}]->(b)");
    q("MATCH (a:P {id: 1}), (b:Q {k: 'q1'}) CREATE (a)-[:R {w: 2.5}]->(b)");
    q("MATCH (a:Q {k: 'q1'}), (b:Q {k: 'q2'}) CREATE (a)-[:E]->(b)");
    q("RETURN nextval('sq')");
    auto base = tempDir("export");
    auto check = [&](Connection& c) {
        auto one = [&](const std::string& text) {
            auto r = c.query(text);
            EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
            return r->isSuccess() ? r->toString() : "";
        };
        EXPECT_EQ(one("MATCH (p:P) RETURN p.id, p.name, p.c, p.t, p.l ORDER BY p.id"),
            "0|a,b|5|{a: 1, b: u}|[1, 2]\n1|x|7||");
        EXPECT_EQ(one("MATCH (a:P)-[r:R]->(b) RETURN a.id, r.w, label(b) ORDER BY r.w"), "0|1.5|P\n1|2.5|Q");
        EXPECT_EQ(one("MATCH (a:Q)-[:E]->(b:Q) RETURN a.k, b.k"), "q1|q2");
        EXPECT_EQ(one("RETURN m(1)"), "3");
        EXPECT_EQ(one("CALL show_tables() WHERE name = 'P' RETURN comment"), "it's people");
        EXPECT_EQ(one("RETURN currval('sq'), nextval('sq')"), "9|11");
        // The serial column goes on where it stopped; defaults are kept; multiplicity too.
        EXPECT_TRUE(c.query("CREATE (:P {name: 'next'})")->isSuccess());
        EXPECT_EQ(one("MATCH (p:P {name: 'next'}) RETURN p.id, p.c"), "2|13");
        EXPECT_EQ(one("RETURN CAST({a: 1, b: 'x'} AS TT).a"), "1");
        EXPECT_FALSE(c.query("MATCH (a:P {id: 1}), (b:Q {k: 'q2'}) CREATE (a)-[:R {w: 0.0}]->(b)")->isSuccess());
    };
    for (const std::string options : {"", " (format='parquet', compression='zstd')", " (format='csv', header=true, delim='|')",
             " (format='csv')"}) {
        auto dir = base / std::to_string(std::hash<std::string>{}(options));
        q("EXPORT DATABASE '" + dir.string() + "'" + options);
        EXPECT_TRUE(fs::exists(dir / "schema.cypher"));
        EXPECT_TRUE(fs::exists(dir / "copy.cypher"));
        EXPECT_TRUE(fs::exists(dir / (options.find("csv") != std::string::npos ? "R_P_Q.csv" : "R_P_Q.parquet")));
        Database other(":memory:", qtest::testConfig());
        Connection c(&other);
        auto r = c.query("IMPORT DATABASE '" + dir.string() + "'");
        ASSERT_TRUE(r->isSuccess()) << options << ": " << r->getErrorMessage();
        check(c);
        // Importing again fails and leaves the database as it was.
        EXPECT_FALSE(c.query("IMPORT DATABASE '" + dir.string() + "'")->isSuccess());
        EXPECT_EQ(c.query("MATCH (q:Q) RETURN count(*)")->toString(), "2");
    }
    // SCHEMA_ONLY: tables without rows.
    auto schemaDir = base / "schema_only";
    q("EXPORT DATABASE '" + schemaDir.string() + "' (SCHEMA_ONLY=true)");
    EXPECT_FALSE(fs::exists(schemaDir / "copy.cypher"));
    Database empty(":memory:", qtest::testConfig());
    Connection c(&empty);
    auto imported = c.query("IMPORT DATABASE '" + schemaDir.string() + "'");
    ASSERT_TRUE(imported->isSuccess()) << imported->getErrorMessage();
    EXPECT_EQ(c.query("MATCH (p:P) RETURN count(*)")->toString(), "0");
    EXPECT_EQ(c.query("CALL show_tables() RETURN count(*)")->toString(), "4");
    // Errors.
    EXPECT_NE(err("EXPORT DATABASE '" + schemaDir.string() + "'").find("already exists"), std::string::npos);
    EXPECT_NE(err("EXPORT DATABASE '" + (base / "x").string() + "' (format='orc')").find("format"), std::string::npos);
    EXPECT_NE(err("EXPORT DATABASE '" + (base / "y").string() + "' (nope=1)").find("nope"), std::string::npos);
    EXPECT_NE(err("IMPORT DATABASE '" + (base / "nothing").string() + "'").find("schema.cypher"), std::string::npos);
}

// Review W12 (REVIEW_2026-11-10_frontend): the simple node and rel forms of MERGE left non-constant
// DEFAULTs (current_timestamp()) NULL; CREATE and the pattern form filled them.
TEST_F(CypherTest, MergeFillsNonConstantDefaults) {
    q("CREATE NODE TABLE T(id INT64 PRIMARY KEY, created TIMESTAMP DEFAULT current_timestamp(), n INT64 DEFAULT 7)");
    q("CREATE REL TABLE R(FROM T TO T, at TIMESTAMP DEFAULT current_timestamp(), w INT64 DEFAULT 3)");
    EXPECT_EQ(q("MERGE (a:T {id: 1}) RETURN a.created IS NOT NULL, a.n"), "true|7");
    EXPECT_EQ(q("MERGE (a:T {id: 2}) RETURN a.created IS NOT NULL"), "true");
    EXPECT_EQ(q("MATCH (a:T {id: 1}), (b:T {id: 2}) MERGE (a)-[r:R]->(b) RETURN r.at IS NOT NULL, r.w"), "true|3");
    // Matching an existing row keeps its values.
    EXPECT_EQ(q("MERGE (a:T {id: 1}) RETURN a.n"), "7");
    EXPECT_EQ(q("MATCH (a:T)-[r:R]->(b:T) RETURN count(*)"), "1");
}

// Review W13: the CREATE INDEX statement EXPORT DATABASE wrote was the text of the original statement,
// stale after a RENAME of the table or of the indexed property; it is generated from the catalog.
TEST_F(CypherTest, ExportedIndexStatementsUseCurrentNames) {
    q("CREATE NODE TABLE T(id INT64 PRIMARY KEY, a INT64)");
    q("CREATE INDEX ix FOR (n:T) ON (n.a)");
    q("ALTER TABLE T RENAME a TO b");
    q("ALTER TABLE T RENAME TO U");
    q("CREATE (:U {id: 1, b: 2})");
    EXPECT_EQ(q("CALL SHOW_INDEXES() RETURN index_definition"), "CREATE INDEX ix FOR (x:U) ON (x.b)");
    auto dir = tempDir("export_renamed_index") / "db";
    q("EXPORT DATABASE '" + dir.string() + "'");
    Database other(":memory:", qtest::testConfig());
    Connection c(&other);
    auto r = c.query("IMPORT DATABASE '" + dir.string() + "'");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(c.query("MATCH (u:U) WHERE u.b = 2 RETURN u.id")->toString(), "1");
    EXPECT_EQ(c.query("CALL SHOW_INDEXES() RETURN table_name, property_names")->toString(), "U|[b]");
}

// Review W14: DROP TABLE of a rel table left its SERIAL sequence behind, and a table created again with
// the same name bound to the old counter.
TEST_F(CypherTest, DroppedRelTableTakesItsSerialSequence) {
    q("CREATE NODE TABLE A(id INT64 PRIMARY KEY)");
    q("CREATE (:A {id: 1}), (:A {id: 2})");
    q("CREATE REL TABLE R(FROM A TO A, n SERIAL)");
    q("MATCH (a:A {id: 1}), (b:A {id: 2}) CREATE (a)-[:R]->(b), (a)-[:R]->(b), (a)-[:R]->(b)");
    EXPECT_EQ(q("MATCH ()-[r:R]->() RETURN max(r.n)"), "2");
    q("DROP TABLE R");
    EXPECT_EQ(q("CALL show_sequences() RETURN count(*)"), "0");
    q("CREATE REL TABLE R(FROM A TO A, n SERIAL)");
    q("MATCH (a:A {id: 1}), (b:A {id: 2}) CREATE (a)-[:R]->(b)");
    EXPECT_EQ(q("MATCH ()-[r:R]->() RETURN r.n"), "0"); // a fresh counter
    EXPECT_EQ(q("CALL show_sequences() RETURN count(*)"), "1");
}

// Review M1 (frontend): a macro named like a built-in function shadowed it for every later call.
TEST_F(CypherTest, MacroCannotTakeABuiltInName) {
    EXPECT_NE(err("CREATE MACRO count(x) AS x").find("built-in"), std::string::npos);
    EXPECT_NE(err("CREATE MACRO Lower(x) AS x").find("built-in"), std::string::npos);
    EXPECT_EQ(q("RETURN count(*)"), "1");
    q("CREATE MACRO twice(x) AS x * 2");
    EXPECT_EQ(q("RETURN twice(2)"), "4");
}

// Review M2 (frontend): DROP SEQUENCE was allowed while a column had DEFAULT nextval() on it; the next
// insert failed at run time naming the sequence.
TEST_F(CypherTest, SequenceInADefaultCannotBeDropped) {
    q("CREATE SEQUENCE s");
    q("CREATE NODE TABLE T(id INT64 PRIMARY KEY, c INT64 DEFAULT nextval('s'))");
    const auto message = err("DROP SEQUENCE s");
    EXPECT_NE(message.find("T.c"), std::string::npos) << message;
    EXPECT_EQ(q("CREATE (:T {id: 1}) RETURN 1"), "1");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.c"), "1");
    q("ALTER TABLE T DROP c");
    q("DROP SEQUENCE s");
}

// Review M3 (frontend): a projected graph used after a member table was dropped reached the catalog by
// id and failed with an internal error; it is a Binder error naming the graph.
TEST_F(CypherTest, ProjectedGraphOfADroppedTable) {
    people();
    q("CALL PROJECT_GRAPH('G', ['P'], ['Knows'])");
    EXPECT_EQ(q("CALL page_rank('G') RETURN count(*)"), "3");
    q("DROP TABLE Knows");
    const auto message = err("CALL page_rank('G') RETURN count(*)");
    EXPECT_NE(message.find("Binder"), std::string::npos) << message;
    EXPECT_NE(message.find("Projected graph G"), std::string::npos) << message;
    q("CALL DROP_PROJECTED_GRAPH('G')");
    q("CALL PROJECT_GRAPH('G', ['P'], [])");
    EXPECT_EQ(q("CALL page_rank('G') RETURN count(*)"), "3");
}

// Review M2 (REVIEW_2026-11-10_storage): an EXPORT DATABASE whose COPY TO fails half-way must not
// leave a directory that imports as an empty database. schema.cypher is written last, so the half
// has none and IMPORT DATABASE refuses it.
TEST_F(CypherTest, FailedExportDoesNotImportAsEmpty) {
    q("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    q("CREATE (:P {id: 1}), (:P {id: 2})");
    // Its data file would lie in a directory that does not exist: this COPY TO fails after P's.
    q("CREATE NODE TABLE `no/dir`(id INT64, PRIMARY KEY(id))");
    auto dir = tempDir("export_failed") / "half";
    EXPECT_FALSE(err("EXPORT DATABASE '" + dir.string() + "'").empty());
    EXPECT_TRUE(fs::exists(dir / "P.parquet"));
    EXPECT_FALSE(fs::exists(dir / "schema.cypher"));
    Database other(":memory:", qtest::testConfig());
    Connection c(&other);
    auto r = c.query("IMPORT DATABASE '" + dir.string() + "'");
    EXPECT_FALSE(r->isSuccess());
    EXPECT_NE(r->getErrorMessage().find("schema.cypher"), std::string::npos) << r->getErrorMessage();
    EXPECT_EQ(c.query("CALL show_tables() RETURN count(*)")->toString(), "0");
}

// ---- CY-35..CY-40, TF-03, TF-06, TF-07

namespace {

// A little-endian NPY file with these bytes of values.
template <typename T>
void writeNpy(const fs::path& path, const char* descr, const std::string& shape, const std::vector<T>& values,
    bool fortran = false) {
    std::string header = "{'descr': '" + std::string(descr) + "', 'fortran_order': " + (fortran ? "True" : "False") +
                         ", 'shape': " + shape + ", }";
    while ((10 + header.size() + 1) % 64 != 0) {
        header += ' ';
    }
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    uint16_t length = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&length), 2);
    out << header;
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
}

} // namespace

TEST_F(CypherTest, CopyFromCsvOptions) {
    auto dir = tempDir("copy_csv");
    q("CREATE NODE TABLE A(id INT64, name STRING, PRIMARY KEY(id))");
    auto path = [&](const char* name) { return (dir / name).string(); };
    auto copy = [&](const char* file, const std::string& options) {
        q("COPY A FROM '" + path(file) + "'" + options);
    };
    auto rows = [&](int64_t from, int64_t to) {
        return q("MATCH (a:A) WHERE a.id >= " + std::to_string(from) + " AND a.id <= " + std::to_string(to) +
                 " RETURN a.id, a.name ORDER BY a.id");
    };
    // HEADER, DELIM.
    writeText(dir / "h.csv", "id,name\n1,a\n2,b\n");
    copy("h.csv", " (HEADER=true)");
    EXPECT_EQ(rows(1, 2), "1|a\n2|b");
    writeText(dir / "d.csv", "3|x\n4|y\n");
    copy("d.csv", " (DELIM='|', HEADER=false)");
    EXPECT_EQ(rows(3, 4), "3|x\n4|y");
    // QUOTE, ESCAPE.
    writeText(dir / "q.csv", "5,'c,d'\n6,'e\\'f'\n");
    copy("q.csv", " (QUOTE=\"'\", ESCAPE=\"\\\\\")");
    EXPECT_EQ(rows(5, 6), "5|c,d\n6|e'f");
    // SKIP, PARALLEL, NULL_STRINGS.
    writeText(dir / "s.csv", "junk\nmore junk\n7,NA\n8,z\n");
    copy("s.csv", " (SKIP=2, PARALLEL=false, NULL_STRINGS=['NA'])");
    EXPECT_EQ(rows(7, 8), "7|\n8|z");
    // IGNORE_ERRORS: rows that do not convert are skipped; without it the COPY fails whole.
    writeText(dir / "e.csv", "9,ok\nbad,no\n10,ok\n");
    EXPECT_NE(err("COPY A FROM '" + path("e.csv") + "'").find("Copy error"), std::string::npos);
    EXPECT_EQ(rows(9, 10), "");
    copy("e.csv", " (IGNORE_ERRORS=true)");
    EXPECT_EQ(rows(9, 10), "9|ok\n10|ok");
    // AUTO_DETECT: off, the delimiter must be given and nothing is taken for a header.
    q("CREATE NODE TABLE S(a STRING, b STRING, PRIMARY KEY(a))");
    writeText(dir / "a.csv", "x;1\ny;2\n");
    EXPECT_EQ(q("LOAD FROM '" + path("a.csv") + "' RETURN typeof(column1), sum(column1)"), "INT64|3");
    EXPECT_EQ(q("LOAD FROM '" + path("a.csv") + "' (AUTO_DETECT=false) RETURN column0"), "x;1\ny;2");
    EXPECT_EQ(q("LOAD FROM '" + path("a.csv") + "' (AUTO_DETECT=false, DELIM=';') RETURN typeof(column1), column1"),
        "STRING|1\nSTRING|2");
    // SAMPLE_SIZE: rows sniffing looks at.
    writeText(dir / "z.csv", "1,1\n2,2\n3,x\n");
    EXPECT_EQ(q("LOAD FROM '" + path("z.csv") + "' (SAMPLE_SIZE=3) RETURN DISTINCT typeof(column1)"), "STRING");
    EXPECT_EQ(q("LOAD FROM '" + path("z.csv") + "' (SAMPLE_SIZE=2, IGNORE_ERRORS=true) RETURN DISTINCT typeof(column1), count(*)"),
        "INT64|2");
    EXPECT_NE(err("LOAD FROM '" + path("z.csv") + "' (SAMPLE_SIZE=0) RETURN *").find("SAMPLE_SIZE"), std::string::npos);
    EXPECT_NE(err("LOAD FROM '" + path("z.csv") + "' (NOPE=0) RETURN *").find("NOPE"), std::string::npos);
    // Globs and lists of files.
    q("CREATE NODE TABLE G(id INT64, PRIMARY KEY(id))");
    for (const char* name : {"g1.csv", "g2.csv", "ga.csv", "gb.csv", "gc.csv", "g10.csv"}) {
        writeText(dir / name, "");
    }
    const std::vector<std::pair<const char*, std::string>> files = {{"g1.csv", "1\n"}, {"g2.csv", "2\n"},
        {"ga.csv", "3\n"}, {"gb.csv", "4\n"}, {"gc.csv", "5\n"}, {"g10.csv", "6\n"}};
    for (const auto& [name, text] : files) {
        writeText(dir / name, text);
    }
    auto gcount = [&](const std::string& source) {
        q("MATCH (g:G) DELETE g");
        q("COPY G FROM " + source);
        return q("MATCH (g:G) RETURN count(*)");
    };
    EXPECT_EQ(gcount("'" + path("g*.csv") + "'"), "6");
    EXPECT_EQ(gcount("'" + path("g?.csv") + "'"), "5");
    EXPECT_EQ(gcount("'" + path("g[ab].csv") + "'"), "2");
    EXPECT_EQ(gcount("'" + path("g[a-c].csv") + "'"), "3");
    EXPECT_EQ(gcount("['" + path("g1.csv") + "', '" + path("g[ab].csv") + "']"), "3");
    EXPECT_NE(err("COPY G FROM '" + path("nothing*.csv") + "'").find("nothing"), std::string::npos);
}

TEST_F(CypherTest, CopyFromParquetJsonNpy) {
    auto dir = tempDir("copy_other");
    auto path = [&](const char* name) { return (dir / name).string(); };
    q("CREATE NODE TABLE A(id INT64, name STRING, PRIMARY KEY(id))");
    q("CREATE REL TABLE R(FROM A TO A, w INT64)");
    q("CREATE (:A {id: 1, name: 'a'}), (:A {id: 2, name: 'b'})");
    q("MATCH (a:A {id: 1}), (b:A {id: 2}) CREATE (a)-[:R {w: 9}]->(b)");
    // Parquet, by extension and by FILE_FORMAT.
    q("COPY (MATCH (a:A) RETURN a.id + 10, a.name) TO '" + path("a.parquet") + "'");
    q("COPY A FROM '" + path("a.parquet") + "'");
    EXPECT_EQ(q("MATCH (a:A) WHERE a.id > 10 RETURN a.id, a.name ORDER BY a.id"), "11|a\n12|b");
    fs::copy(path("a.parquet"), path("noextension"));
    q("MATCH (a:A) WHERE a.id > 10 DELETE a");
    q("COPY A FROM '" + path("noextension") + "' (FILE_FORMAT='parquet')");
    EXPECT_EQ(q("MATCH (a:A) RETURN count(*)"), "4");
    // JSON files, nodes and rels.
    q("COPY (MATCH (a:A) WHERE a.id = 1 RETURN a.id + 20 AS id, a.name AS name) TO '" + path("a.json") + "'");
    EXPECT_NE(readText(path("a.json")).find("\"id\":21"), std::string::npos) << readText(path("a.json"));
    q("COPY A FROM '" + path("a.json") + "'");
    EXPECT_EQ(q("MATCH (a:A {id: 21}) RETURN a.name"), "a");
    EXPECT_EQ(q("LOAD FROM '" + path("a.json") + "' WHERE id > 1 RETURN id, name"), "21|a");
    writeText(dir / "r.jsonl", "{\"from\": 1, \"to\": 11, \"w\": 5}\n{\"from\": 2, \"to\": 12, \"w\": 6}\n");
    q("COPY R FROM '" + path("r.jsonl") + "'");
    EXPECT_EQ(q("MATCH (a:A)-[r:R]->(b:A) WHERE r.w < 9 RETURN a.id, r.w, b.id ORDER BY a.id"), "1|5|11\n2|6|12");
    // NPY: one file per column; 1-D scalars, N-D fixed-size arrays.
    writeNpy<int64_t>(dir / "id.npy", "<i8", "(3,)", {1, 2, 3});
    writeNpy<int32_t>(dir / "i.npy", "<i4", "(3,)", {10, 20, 30});
    writeNpy<double>(dir / "d.npy", "<f8", "(3,)", {0.5, 1.5, 2.5});
    writeNpy<float>(dir / "v.npy", "<f4", "(3, 2)", {1, 2, 3, 4, 5, 6});
    writeNpy<int16_t>(dir / "m.npy", "<i2", "(3, 2, 2)", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    q("CREATE NODE TABLE N(id INT64, i INT32, d DOUBLE, v FLOAT[2], m INT16[4], PRIMARY KEY(id))");
    q("COPY N FROM ('" + path("id.npy") + "', '" + path("i.npy") + "', '" + path("d.npy") + "', '" + path("v.npy") +
      "', '" + path("m.npy") + "') BY COLUMN");
    EXPECT_EQ(q("MATCH (n:N) RETURN n.id, n.i, n.d, n.v, n.m ORDER BY n.id"),
        "1|10|0.5|[1.0, 2.0]|[1, 2, 3, 4]\n2|20|1.5|[3.0, 4.0]|[5, 6, 7, 8]\n3|30|2.5|[5.0, 6.0]|[9, 10, 11, 12]");
    EXPECT_EQ(q("LOAD FROM '" + path("i.npy") + "' WHERE column0 > 10 RETURN column0"), "20\n30");
    EXPECT_EQ(q("LOAD FROM '" + path("v.npy") + "' RETURN column0 LIMIT 1"), "[1.0, 2.0]");
    fs::copy(path("i.npy"), path("i.other"));
    EXPECT_EQ(q("LOAD FROM '" + path("i.other") + "' (FILE_FORMAT='npy') RETURN sum(column0)"), "60");
    // NPY errors.
    writeNpy<int64_t>(dir / "short.npy", "<i8", "(2,)", {1, 2});
    writeNpy<int64_t>(dir / "fort.npy", "<i8", "(2,)", {1, 2}, true);
    q("CREATE NODE TABLE O(id INT64, x INT64, PRIMARY KEY(id))");
    EXPECT_NE(err("COPY O FROM ('" + path("id.npy") + "', '" + path("short.npy") + "') BY COLUMN").find("rows"),
        std::string::npos);
    EXPECT_NE(err("LOAD FROM '" + path("fort.npy") + "' RETURN *").find("Fortran"), std::string::npos);
    EXPECT_NE(err("COPY R FROM ('" + path("id.npy") + "') BY COLUMN").find("relationship"), std::string::npos);
    EXPECT_NE(err("COPY O FROM ('" + path("a.parquet") + "') BY COLUMN").find("Copy by column"), std::string::npos);
    EXPECT_NE(err("LOAD FROM '" + path("i.npy") + "' (FILE_FORMAT='nope') RETURN *").find("nope"), std::string::npos);
}

TEST_F(CypherTest, CopyRelsAndQueries) {
    auto dir = tempDir("copy_rels");
    auto path = [&](const char* name) { return (dir / name).string(); };
    q("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE B(id STRING, PRIMARY KEY(id))");
    q("CREATE REL TABLE R(FROM A TO A, FROM A TO B, w INT64)");
    q("COPY A FROM (UNWIND [1, 2, 3] AS i RETURN i)");
    q("COPY B FROM (UNWIND ['x', 'y'] AS i RETURN i)");
    writeText(dir / "aa.csv", "1,2,10\n2,3,20\n");
    writeText(dir / "ab.csv", "1,x,30\n");
    // Several FROM-TO pairs: from and to say which one.
    EXPECT_NE(err("COPY R FROM '" + path("aa.csv") + "'").find("multiple FROM and TO"), std::string::npos);
    q("COPY R FROM '" + path("aa.csv") + "' (from='A', to='A')");
    q("COPY R FROM '" + path("ab.csv") + "' (from='A', to='B')");
    EXPECT_EQ(q("MATCH (a:A)-[r:R]->(b:A) RETURN a.id, r.w ORDER BY r.w"), "1|10\n2|20");
    EXPECT_EQ(q("MATCH (a:A)-[r:R]->(b:B) RETURN b.id, r.w"), "x|30");
    EXPECT_NE(err("COPY R FROM '" + path("ab.csv") + "' (from='B', to='A')").find("connection"), std::string::npos);
    // COPY FROM a query, rels and nodes, with a column list.
    q("CREATE REL TABLE S(FROM A TO A, v INT64 DEFAULT 5, w INT64)");
    q("COPY S (w) FROM (MATCH (a:A)-[r:R]->(b:A) RETURN a.id, b.id, r.w + 1)");
    EXPECT_EQ(q("MATCH (a:A)-[s:S]->(b:A) RETURN a.id, s.v, s.w ORDER BY a.id"), "1|5|11\n2|5|21");
    q("CREATE NODE TABLE C(id INT64, x STRING DEFAULT 'd', PRIMARY KEY(id))");
    q("COPY C (id) FROM (MATCH (a:A) RETURN a.id * 100)");
    EXPECT_EQ(q("MATCH (c:C) RETURN c.id, c.x ORDER BY c.id"), "100|d\n200|d\n300|d");
    // A large rel file arrives through the same block-wise path: every row lands.
    std::string big;
    for (int i = 0; i < 20000; i++) {
        big += std::to_string(i % 3 + 1) + "," + std::to_string((i + 1) % 3 + 1) + "," + std::to_string(i) + "\n";
    }
    writeText(dir / "big.csv", big);
    q("CREATE REL TABLE L(FROM A TO A, w INT64)");
    q("COPY L FROM '" + path("big.csv") + "'");
    EXPECT_EQ(q("MATCH ()-[l:L]->() RETURN count(*), sum(l.w)"), "20000|199990000");
}

TEST_F(CypherTest, WarningsTable) {
    auto dir = tempDir("warnings");
    auto path = [&](const char* name) { return (dir / name).string(); };
    q("CREATE NODE TABLE W(id INT64, PRIMARY KEY(id))");
    writeText(dir / "bad.csv", "1\nx\n3\ny\n");
    q("COPY W FROM '" + path("bad.csv") + "' (IGNORE_ERRORS=true)");
    EXPECT_EQ(q("CALL show_warnings() RETURN count(*), min(line_number), max(line_number), max(query_id)"), "2|2|4|1");
    EXPECT_EQ(q("CALL show_warnings() RETURN DISTINCT file_path"), path("bad.csv"));
    // LOAD FROM reports its skipped rows the same way.
    EXPECT_EQ(q("LOAD WITH HEADERS (id INT64) FROM '" + path("bad.csv") + "' (IGNORE_ERRORS=true) RETURN count(*)"), "2");
    EXPECT_EQ(q("CALL show_warnings() RETURN count(*), max(query_id)"), "4|2");
    q("CALL clear_warnings()");
    EXPECT_EQ(q("CALL show_warnings() RETURN count(*)"), "0");
    // warning_limit: at most that many are kept.
    q("CALL warning_limit = 1");
    q("MATCH (w:W) DELETE w");
    q("COPY W FROM '" + path("bad.csv") + "' (IGNORE_ERRORS=true)");
    EXPECT_EQ(q("CALL show_warnings() RETURN count(*)"), "1");
}

TEST_F(CypherTest, CopyToOptions) {
    auto dir = tempDir("copy_to");
    auto path = [&](const char* name) { return (dir / name).string(); };
    q("CREATE NODE TABLE T(id INT64, s STRING, l INT64[], d DATE, PRIMARY KEY(id))");
    q("CREATE (:T {id: 1, s: 'a,b', l: [1, 2], d: date('2020-01-02')}), (:T {id: 2, s: 'q\"uo\\\\te'}), (:T {id: 3})");
    const std::string all = "MATCH (t:T) RETURN t.id AS id, t.s AS s ORDER BY t.id";
    q("COPY (" + all + ") TO '" + path("plain.csv") + "'");
    EXPECT_EQ(readText(path("plain.csv")), "1,\"a,b\"\n2,\"q\"\"uo\\te\"\n3,\n");
    q("COPY (" + all + ") TO '" + path("header.csv") + "' (HEADER=true, DELIM='|')");
    EXPECT_EQ(readText(path("header.csv")), "id|s\n1|a,b\n2|\"q\"\"uo\\te\"\n3|\n");
    // QUOTE and ESCAPE other than the doubled '"'.
    q("COPY (" + all + ") TO '" + path("esc.csv") + "' (ESCAPE='\\\\')");
    EXPECT_EQ(readText(path("esc.csv")), "1,\"a,b\"\n2,\"q\\\"uo\\\\te\"\n3,\n");
    q("COPY (" + all + ") TO '" + path("quote.csv") + "' (QUOTE=\"'\", HEADER=true)");
    EXPECT_EQ(readText(path("quote.csv")), "id,s\n1,'a,b'\n2,'q\"\"uo\\te'\n3,\n");
    // Round trip through the reader with the same options.
    q("CREATE NODE TABLE U(id INT64, s STRING, PRIMARY KEY(id))");
    q("COPY U FROM '" + path("esc.csv") + "' (ESCAPE='\\\\')");
    EXPECT_EQ(q("MATCH (u:U) RETURN u.s ORDER BY u.id LIMIT 2"), "a,b\nq\"uo\\te");
    // Other types as text; Parquet with each compression; JSON.
    q("COPY (MATCH (t:T) WHERE t.id = 1 RETURN t.l, t.d) TO '" + path("types.csv") + "'");
    EXPECT_EQ(readText(path("types.csv")), "\"[1, 2]\",2020-01-02\n");
    for (const char* codec : {"snappy", "zstd", "gzip", "uncompressed"}) {
        auto file = path(codec) + std::string(".parquet");
        q("COPY (" + all + ") TO '" + file + "' (COMPRESSION='" + codec + "')");
        EXPECT_EQ(q("LOAD FROM '" + file + "' RETURN count(*), max(id)"), "3|3") << codec;
    }
    EXPECT_NE(err("COPY (" + all + ") TO '" + path("x.parquet") + "' (COMPRESSION='nope')").find("nope"), std::string::npos);
    q("COPY (" + all + ") TO '" + path("all.json") + "'");
    EXPECT_EQ(q("LOAD FROM '" + path("all.json") + "' RETURN count(*)"), "3");
    q("COPY (" + all + ") TO '" + path("named") + "' (FILE_FORMAT='parquet')");
    EXPECT_EQ(q("LOAD FROM '" + path("named") + "' (FILE_FORMAT='parquet') RETURN count(*)"), "3");
    EXPECT_NE(err("COPY (" + all + ") TO '" + path("x.csv") + "' (NOPE=1)").find("NOPE"), std::string::npos);
}

TEST_F(CypherTest, FileTableFunctions) {
    auto dir = tempDir("file_functions");
    auto path = [&](const char* name) { return (dir / name).string(); };
    writeText(dir / "a.csv", "x,y\n1,p\n2,q\n");
    writeText(dir / "b.csv", "x,y\n3,r\n");
    for (const char* fn : {"READ_CSV_SERIAL", "READ_CSV_PARALLEL"}) {
        EXPECT_EQ(q(std::string("CALL ") + fn + "('" + path("a.csv") + "', header := true) RETURN x, y"), "1|p\n2|q");
        EXPECT_EQ(q(std::string("CALL ") + fn + "(['" + path("a.csv") + "', '" + path("b.csv") +
                    "'], header := true) RETURN sum(x)"),
            "6");
    }
    EXPECT_EQ(q("CALL READ_CSV_SERIAL('" + path("?.csv") + "', header := true) RETURN count(*)"), "3");
    EXPECT_EQ(q("LOAD FROM read_csv_parallel('" + path("a.csv") + "', header := true) WHERE x > 1 RETURN y"), "q");
    // COPY_CSV, COPY_PARQUET: a query, a file, COPY TO options.
    EXPECT_EQ(q("CALL COPY_CSV('UNWIND [1, 2] AS i RETURN i, i * 2 AS j', '" + path("out.csv") + "', delim := '|', header := true) RETURN *"), "2");
    EXPECT_EQ(readText(path("out.csv")), "i|j\n1|2\n2|4\n");
    EXPECT_EQ(q("CALL COPY_PARQUET('UNWIND [1, 2] AS i RETURN i', '" + path("out.parquet") + "', compression := 'zstd') RETURN *"), "2");
    EXPECT_EQ(q("CALL READ_PARQUET('" + path("out.parquet") + "') RETURN sum(i)"), "3");
    writeNpy<int32_t>(dir / "c0.npy", "<i4", "(2,)", {5, 6});
    writeNpy<double>(dir / "c1.npy", "<f8", "(2,)", {0.5, 1.5});
    EXPECT_EQ(q("CALL READ_NPY(['" + path("c0.npy") + "', '" + path("c1.npy") + "']) RETURN column0, column1"),
        "5|0.5\n6|1.5");
    q("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
    EXPECT_NE(err("CALL COPY_CSV('CREATE (:T {id: 1})', 'x.csv') RETURN *").find("read-only"), std::string::npos);
    EXPECT_NE(err("CALL READ_PARQUET('" + path("nothing.parquet") + "') RETURN *").find("nothing"), std::string::npos);
}

// ---- CY-53, CY-54, CY-57, CY-70, CY-71

TEST_F(CypherTest, CreateTableAs) {
    people();
    q("CREATE NODE TABLE N AS MATCH (p:P) RETURN p.id AS k, p.name AS v");
    EXPECT_EQ(q("CALL table_info('N') RETURN name, type"), "k|INT64\nv|STRING");
    EXPECT_EQ(q("MATCH (n:N) RETURN n.k, n.v ORDER BY n.k"), "1|a\n2|b\n3|c");
    EXPECT_NE(err("CREATE NODE TABLE N AS MATCH (p:P) RETURN p.id AS k").find("already exists"), std::string::npos);
    EXPECT_EQ(q("CREATE NODE TABLE IF NOT EXISTS N AS MATCH (p:P) RETURN p.id AS k"), "Table N already exists.");
    q("CREATE REL TABLE E(FROM N TO N) AS MATCH (a:P)-[r:Knows]->(b:P) RETURN a.id, b.id, r.since AS w");
    EXPECT_EQ(q("MATCH (a:N)-[e:E]->(b:N) RETURN a.k, e.w, b.k ORDER BY e.w"), "1|2000|2\n2|2010|3");
    q("CREATE REL TABLE IF NOT EXISTS E(FROM N TO N) AS RETURN 1, 2");
    EXPECT_EQ(q("MATCH ()-[e:E]->() RETURN count(*)"), "2");
    // A bad row fails the statement and leaves no table.
    EXPECT_NE(err("CREATE NODE TABLE Dup AS UNWIND [1, 1] AS x RETURN x").find("uplicate"), std::string::npos);
    EXPECT_NE(err("MATCH (d:Dup) RETURN d").find("Dup"), std::string::npos);
    EXPECT_NE(err("CREATE NODE TABLE Whole AS MATCH (p:P) RETURN p").find("Cannot store"), std::string::npos);
}

TEST_F(CypherTest, AlterTable) {
    people();
    q("ALTER TABLE P ADD c STRING DEFAULT 'zz'");
    q("ALTER TABLE P ADD d INT64[] DEFAULT [1]");
    q("ALTER TABLE P ADD e INT64");
    EXPECT_EQ(q("MATCH (p:P {id: 1}) RETURN p.c, p.d, p.e"), "zz|[1]|");
    q("ALTER TABLE P ADD IF NOT EXISTS c INT64");
    EXPECT_NE(err("ALTER TABLE P ADD c INT64").find("already has property"), std::string::npos);
    q("ALTER TABLE P DROP e");
    EXPECT_NE(err("MATCH (p:P) RETURN p.e").find("e"), std::string::npos);
    q("ALTER TABLE P DROP IF EXISTS e");
    EXPECT_NE(err("ALTER TABLE P DROP nope").find("nope"), std::string::npos);
    EXPECT_NE(err("ALTER TABLE P DROP id").find("primary key"), std::string::npos);
    q("ALTER TABLE P RENAME name TO nm");
    EXPECT_EQ(q("MATCH (p:P {id: 2}) RETURN p.nm"), "b");
    EXPECT_NE(err("ALTER TABLE P RENAME nm TO age").find("age"), std::string::npos);
    // FROM-TO pairs.
    q("CREATE NODE TABLE Q(k INT64, PRIMARY KEY(k))");
    q("CREATE (:Q {k: 9})");
    q("ALTER TABLE Knows ADD FROM P TO Q");
    q("ALTER TABLE Knows ADD IF NOT EXISTS FROM P TO Q");
    EXPECT_NE(err("ALTER TABLE Knows ADD FROM P TO Q").find("already"), std::string::npos);
    q("MATCH (a:P {id: 1}), (b:Q {k: 9}) CREATE (a)-[:Knows {since: 1}]->(b)");
    EXPECT_EQ(q("MATCH (a:P)-[r:Knows]->(b:Q) RETURN r.since, b.k"), "1|9");
    EXPECT_EQ(q("CALL show_connection('Knows') RETURN count(*)"), "2");
    q("ALTER TABLE Knows DROP FROM P TO Q");
    q("ALTER TABLE Knows DROP IF EXISTS FROM P TO Q");
    EXPECT_NE(err("ALTER TABLE Knows DROP FROM P TO Q").find("no connection"), std::string::npos);
    EXPECT_EQ(q("CALL show_connection('Knows') RETURN count(*)"), "1");
    EXPECT_EQ(q("MATCH ()-[r:Knows]->() RETURN count(*)"), "2");
    // Tables.
    EXPECT_NE(err("ALTER TABLE P RENAME TO Q").find("already exists"), std::string::npos);
    q("ALTER TABLE P RENAME TO PP");
    EXPECT_EQ(q("MATCH (p:PP)-[:Knows]->() RETURN count(*)"), "2");
    EXPECT_NE(err("MATCH (p:P) RETURN p").find("P"), std::string::npos);
}

TEST_F(CypherTest, Sequences) {
    q("CREATE SEQUENCE s1");
    EXPECT_EQ(q("RETURN nextval('s1')"), "1");
    EXPECT_EQ(q("RETURN currval('s1')"), "1");
    q("CREATE SEQUENCE s2 START 10 INCREMENT -3 MINVALUE 1 MAXVALUE 10");
    EXPECT_EQ(q("RETURN nextval('s2')"), "10");
    EXPECT_EQ(q("RETURN nextval('s2')"), "7");
    q("CREATE SEQUENCE s8 START WITH 3 INCREMENT BY 2 NO MINVALUE NO MAXVALUE NO CYCLE");
    EXPECT_EQ(q("RETURN nextval('s8')"), "3");
    EXPECT_EQ(q("RETURN nextval('s8')"), "5");
    // Past the limit: an error, or CYCLE.
    q("CREATE SEQUENCE s3 START 1 MINVALUE 1 MAXVALUE 2");
    q("RETURN nextval('s3')");
    q("RETURN nextval('s3')");
    EXPECT_NE(err("RETURN nextval('s3')").find("s3"), std::string::npos);
    q("CREATE SEQUENCE s4 START 1 MINVALUE 1 MAXVALUE 2 CYCLE");
    EXPECT_EQ(q("UNWIND [1, 2, 3, 4, 5] AS x RETURN nextval('s4')"), "1\n2\n1\n2\n1");
    // As defaults, per row, and from other statements in the same database.
    q("CREATE SEQUENCE s5 START 100");
    q("CREATE NODE TABLE T(id INT64 DEFAULT nextval('s5'), v INT64, PRIMARY KEY(id))");
    q("UNWIND [1, 2] AS x CREATE (:T {v: x})");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.id, t.v ORDER BY t.v"), "100|1\n101|2");
    EXPECT_EQ(q("CALL show_sequences() WHERE name = 's5' RETURN `start value`, increment, cycle"), "100|1|false");
    // Errors and IF NOT EXISTS.
    EXPECT_NE(err("RETURN currval('s8x')").find("s8x"), std::string::npos);
    q("CREATE SEQUENCE s6");
    EXPECT_NE(err("RETURN currval('s6')").find("nextval"), std::string::npos);
    EXPECT_NE(err("CREATE SEQUENCE s7 INCREMENT 0").find("non-zero"), std::string::npos);
    EXPECT_NE(err("CREATE SEQUENCE s7 START 100 MAXVALUE 10").find("START"), std::string::npos);
    EXPECT_NE(err("CREATE SEQUENCE s7 MINVALUE 5 MAXVALUE 1").find("MINVALUE"), std::string::npos);
    EXPECT_NE(err("CREATE SEQUENCE s1").find("already exists"), std::string::npos);
    q("CREATE SEQUENCE IF NOT EXISTS s1 START 77");
    EXPECT_EQ(q("RETURN nextval('s1')"), "2");
    q("DROP SEQUENCE s1");
    EXPECT_NE(err("RETURN nextval('s1')").find("s1"), std::string::npos);
}

TEST_F(CypherTest, TransactionStatements) {
    people();
    // Without BEGIN, each statement is a transaction.
    EXPECT_NE(err("COMMIT").find("No active transaction"), std::string::npos);
    EXPECT_NE(err("ROLLBACK").find("No active transaction"), std::string::npos);
    // COMMIT keeps, ROLLBACK undoes: data, schema, both.
    q("BEGIN TRANSACTION");
    q("CREATE (:P {id: 10, name: 'x', age: 1})");
    q("CREATE NODE TABLE Z(id INT64, PRIMARY KEY(id))");
    q("CREATE (:Z {id: 1})");
    EXPECT_EQ(q("MATCH (z:Z) RETURN count(*)"), "1");
    q("ROLLBACK");
    EXPECT_EQ(q("MATCH (p:P {id: 10}) RETURN count(*)"), "0");
    EXPECT_NE(err("MATCH (z:Z) RETURN z").find("Z"), std::string::npos);
    q("BEGIN TRANSACTION");
    q("CREATE (:P {id: 10, name: 'x', age: 1})");
    q("COMMIT");
    EXPECT_EQ(q("MATCH (p:P {id: 10}) RETURN count(*)"), "1");
    // READ ONLY: reads pass, writes fail and leave the transaction open.
    q("BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(q("MATCH (p:P) RETURN count(*)"), "4");
    EXPECT_NE(err("CREATE (:P {id: 11, name: 'y', age: 2})").find("read-only"), std::string::npos);
    EXPECT_EQ(q("RETURN 1"), "1");
    q("COMMIT");
    // An explicit transaction sees its snapshot; another connection does not see uncommitted rows.
    Connection other(db.get());
    q("BEGIN TRANSACTION");
    q("CREATE (:P {id: 12, name: 'z', age: 3})");
    EXPECT_EQ(other.query("MATCH (p:P) RETURN count(*)")->toString(), "4");
    EXPECT_FALSE(other.query("CREATE (:P {id: 13, name: 'w', age: 3})")->isSuccess());
    q("COMMIT");
    EXPECT_EQ(other.query("MATCH (p:P) RETURN count(*)")->toString(), "5");
    // Errors: a nested BEGIN fails and aborts, an error aborts.
    q("BEGIN TRANSACTION");
    q("CREATE (:P {id: 14, name: 'e', age: 4})");
    EXPECT_NE(err("BEGIN TRANSACTION").find("already has an active transaction"), std::string::npos);
    EXPECT_NE(err("COMMIT").find("No active transaction"), std::string::npos);
    EXPECT_EQ(q("MATCH (p:P {id: 14}) RETURN count(*)"), "0");
    q("BEGIN TRANSACTION");
    EXPECT_NE(err("CREATE (:P {id: 1, name: 'dup', age: 4})").find("uplicate"), std::string::npos);
    EXPECT_NE(err("ROLLBACK").find("No active transaction"), std::string::npos);
}

TEST(CypherConfigTest, CheckpointStatementAndPersistence) {
    auto dir = tempDir("checkpoint");
    auto path = (dir / "db").string();
    auto config = qtest::testConfig();
    {
        Database d(path, config);
        Connection c(&d);
        ASSERT_TRUE(c.query("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")->isSuccess());
        ASSERT_TRUE(c.query("CREATE (:T {id: 1})")->isSuccess());
        EXPECT_GT(fs::file_size(fs::path(path) / "wal"), EMPTY_WAL);
        ASSERT_TRUE(c.query("CHECKPOINT")->isSuccess());
        EXPECT_EQ(fs::file_size(fs::path(path) / "wal"), EMPTY_WAL);
        // Not inside an explicit transaction.
        ASSERT_TRUE(c.query("BEGIN TRANSACTION")->isSuccess());
        EXPECT_FALSE(c.query("CHECKPOINT")->isSuccess());
        EXPECT_FALSE(c.query("COMMIT")->isSuccess()); // the failed CHECKPOINT aborted the transaction
        ASSERT_TRUE(c.query("CREATE (:T {id: 2})")->isSuccess());
    }
    Database d(path, config);
    Connection c(&d);
    EXPECT_EQ(c.query("MATCH (t:T) RETURN t.id ORDER BY t.id")->toString(), "1\n2");
}

// ---- CFG-08, CFG-22

TEST(CypherConfigTest, CheckpointSettings) {
    auto dir = tempDir("checkpoint_settings");
    auto path = (dir / "db").string();
    auto config = qtest::testConfig();
    auto wal = fs::path(path) / "wal";
    {
        Database d(path, config);
        Connection c(&d);
        ASSERT_TRUE(c.query("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")->isSuccess());
        EXPECT_EQ(c.query("CALL current_setting('auto_checkpoint') RETURN *")->toString(), "true");
        // Threshold 1: every commit checkpoints.
        ASSERT_TRUE(c.query("CALL checkpoint_threshold = 1")->isSuccess());
        ASSERT_TRUE(c.query("CREATE (:T {id: 1})")->isSuccess());
        EXPECT_EQ(walSizeAfterAutoCheckpoint(wal), EMPTY_WAL);
        // auto_checkpoint off: the WAL grows.
        ASSERT_TRUE(c.query("CALL auto_checkpoint = false")->isSuccess());
        ASSERT_TRUE(c.query("CREATE (:T {id: 2})")->isSuccess());
        EXPECT_GT(fs::file_size(wal), EMPTY_WAL);
        // force_checkpoint_on_close off: closing leaves the WAL.
        ASSERT_TRUE(c.query("CALL force_checkpoint_on_close = false")->isSuccess());
    }
    EXPECT_GT(fs::file_size(wal), EMPTY_WAL);
    {
        Database d(path, config);
        Connection c(&d);
        EXPECT_EQ(c.query("MATCH (t:T) RETURN count(*)")->toString(), "2"); // replayed
    } // closing checkpoints by default
    EXPECT_EQ(fs::file_size(wal), EMPTY_WAL);
}

TEST(CypherConfigTest, DatabaseCheckpointAndWalConfig) {
    auto config = qtest::testConfig();
    auto dir = tempDir("db_config");
    auto path = (dir / "db").string();
    auto wal = fs::path(path) / "wal";
    // autoCheckpoint, checkpointThreshold, forceCheckpointOnClose at open.
    {
        auto c1 = config;
        c1.autoCheckpoint = true;
        c1.checkpointThreshold = 1;
        Database d(path, c1);
        Connection c(&d);
        EXPECT_EQ(c.query("CALL current_setting('checkpoint_threshold') RETURN *")->toString(), "1");
        ASSERT_TRUE(c.query("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")->isSuccess());
        EXPECT_EQ(walSizeAfterAutoCheckpoint(wal), EMPTY_WAL);
    }
    auto noCheckpoints = config;
    noCheckpoints.autoCheckpoint = false;
    noCheckpoints.forceCheckpointOnClose = false;
    {
        Database d(path, noCheckpoints);
        Connection c(&d);
        EXPECT_EQ(c.query("CALL current_setting('auto_checkpoint') RETURN *")->toString(), "false");
        ASSERT_TRUE(c.query("CREATE (:T {id: 1})")->isSuccess());
        ASSERT_TRUE(c.query("CREATE (:T {id: 2})")->isSuccess());
        ASSERT_TRUE(c.query("CREATE (:T {id: 3})")->isSuccess());
    }
    auto size = fs::file_size(wal);
    EXPECT_GT(size, EMPTY_WAL);
    // A record in the middle of the log corrupted: open fails or stops there.
    auto corrupted = (dir / "corrupted").string();
    fs::copy(path, corrupted, fs::copy_options::recursive);
    {
        std::fstream f(fs::path(corrupted) / "wal", std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(EMPTY_WAL + 32); // the first commit record's payload
        f.put('\x7f');
        f.put('\x7f');
    }
    EXPECT_ANY_THROW(Database(corrupted, noCheckpoints));
    {
        auto tolerant = noCheckpoints;
        tolerant.throwOnWalReplayFailure = false;
        Database d(corrupted, tolerant);
        Connection c(&d);
        EXPECT_EQ(c.query("MATCH (t:T) RETURN count(*)")->toString(), "0");
    }
    // enableChecksums off: records carry none, and damage goes unnoticed by the checksum.
    auto plain = (dir / "plain").string();
    {
        auto c2 = noCheckpoints;
        c2.enableChecksums = false;
        Database d(plain, c2);
        Connection c(&d);
        ASSERT_TRUE(c.query("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")->isSuccess());
        ASSERT_TRUE(c.query("CREATE (:T {id: 1})")->isSuccess());
    }
    {
        auto c2 = noCheckpoints;
        c2.enableChecksums = false;
        Database d(plain, c2);
        Connection c(&d);
        EXPECT_EQ(c.query("MATCH (t:T) RETURN count(*)")->toString(), "1");
    }
}

// ---- CY-36: Arrow client tables, TF-08

TEST_F(CypherTest, ArrowClientTable) {
    processor::Schema schema;
    schema.add("k", TypeID::INT64);
    schema.add("v", TypeID::STRING);
    auto frame = processor::chunkFromRows(schema, {{Value(int64_t{1}), Value("a")}, {Value(int64_t{2}), Value("b")}});
    std::vector<cudf::column_metadata> meta{cudf::column_metadata("k"), cudf::column_metadata("v")};
    auto arrowSchema = cudf::to_arrow_schema(frame.table->view(), meta);
    auto arrowArray = cudf::to_arrow_host(frame.table->view(), gpu::stream());
    conn->registerArrow("arrowTable", *arrowSchema, arrowArray->array);
    EXPECT_EQ(q("LOAD FROM arrowTable RETURN k, v"), "1|a\n2|b");
    q("CREATE NODE TABLE T(id INT64, name STRING, PRIMARY KEY(id))");
    q("COPY T FROM arrowTable");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.name ORDER BY t.id"), "a\nb");
}

TEST_F(CypherTest, CacheArrayColumn) {
    q("CREATE NODE TABLE V(id INT64, e FLOAT[2], PRIMARY KEY(id))");
    q("CREATE (:V {id: 1, e: [1.0, 2.0]}), (:V {id: 2, e: [3.0, 4.0]})");
    auto& buffers = db->impl().storage().bufferManager();
    buffers.shrinkTo(0);
    const auto before = buffers.stats().deviceBytes;
    EXPECT_EQ(q("CALL _CACHE_ARRAY_COLUMN_LOCALLY('V', 'e') RETURN *"), "2");
    EXPECT_GT(buffers.stats().deviceBytes, before);
    EXPECT_NE(err("CALL _CACHE_ARRAY_COLUMN_LOCALLY('V', 'id') RETURN *").find("ARRAY"), std::string::npos);
    EXPECT_NE(err("CALL _CACHE_ARRAY_COLUMN_LOCALLY('V', 'nope') RETURN *").find("nope"), std::string::npos);
}

// ---- CFG-10, CFG-34, CFG-35, CFG-36

TEST_F(CypherTest, RecursiveSettings) {
    people();
    q("MATCH (a:P {id: 3}), (b:P {id: 1}) CREATE (a)-[:Knows {since: 2015}]->(b)");
    // recursive_pattern_semantic is the default of * .
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[:Knows*1..4]->(b:P) RETURN count(*)"), "4");
    q("CALL recursive_pattern_semantic = 'trail'");
    EXPECT_EQ(setting("recursive_pattern_semantic"), "TRAIL");
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[:Knows*1..4]->(b:P) RETURN count(*)"), "3");
    q("CALL recursive_pattern_semantic = 'WALK'");
    EXPECT_NE(err("CALL recursive_pattern_semantic = 'x'").find("recursive_pattern_semantic"), std::string::npos);
    // recursive_pattern_factor scales what the planner expects of a recursive pattern.
    auto estimate = [&](const std::string& query) {
        auto r = conn->query("PROFILE " + query);
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        for (const auto& op : r->impl().profile) {
            if (op.name == "RecursiveExtend") {
                return op.estimatedRows;
            }
        }
        return -1.0;
    };
    const std::string path = "MATCH (a:P)-[:Knows*1..4]->(b:P) RETURN count(*)";
    auto base = estimate(path);
    EXPECT_GT(base, 0);
    q("CALL recursive_pattern_factor = 300");
    EXPECT_DOUBLE_EQ(estimate(path), 3 * base);
    q("CALL recursive_pattern_factor = 100");
    // sparse_frontier_threshold: below it hash tables, from it dense arrays; same answer.
    const std::string shortest = "MATCH (a:P {id: 1})-[e:Knows* SHORTEST 1..3]->(b:P) RETURN b.id, length(e) ORDER BY b.id";
    auto plan = [&] { return conn->query("PROFILE " + shortest)->impl().planText; };
    const auto answer = q(shortest);
    EXPECT_EQ(answer, "2|1\n3|2");
    q("CALL sparse_frontier_threshold = 0");
    EXPECT_NE(plan().find("dense state"), std::string::npos) << plan();
    EXPECT_EQ(q(shortest), answer);
    q("CALL sparse_frontier_threshold = 1000000");
    EXPECT_NE(plan().find("sparse state"), std::string::npos) << plan();
    EXPECT_EQ(q(shortest), answer);
}

TEST_F(CypherTest, GpuJit) {
    people();
    const std::string query = "MATCH (p:P) RETURN p.age * 2 + p.id - 1 AS x ORDER BY x";
    q("CALL gpu_jit = false");
    auto before = fusion::stats();
    const auto plain = q(query);
    EXPECT_EQ(fusion::stats().launches, before.launches);
    q("CALL gpu_jit = true");
    q("CALL gpu_jit_threshold = 0");
    before = fusion::stats();
    EXPECT_EQ(q(query), plain);
    EXPECT_GT(fusion::stats().launches, before.launches);
}

TEST_F(CypherTest, DeterministicAlgorithms) {
    q("CREATE NODE TABLE V(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE E(FROM V TO V, w DOUBLE)");
    q("UNWIND range(0, 299) AS i CREATE (:V {id: i})");
    q("MATCH (a:V), (b:V) WHERE (a.id * 7 + b.id * 13) % 41 = 0 AND a.id <> b.id CREATE (a)-[:E {w: 0.1 + a.id / 7.0}]->(b)");
    q("CALL PROJECT_GRAPH('G', ['V'], ['E'])");
    q("CALL gpu_deterministic = true");
    const std::string louvain = "CALL LOUVAIN('G') RETURN node.id, louvain_id ORDER BY node.id";
    const std::string pagerank = "CALL PAGE_RANK('G') RETURN node.id, rank ORDER BY node.id";
    auto a = q(louvain), b = q(pagerank);
    EXPECT_FALSE(a.empty());
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(q(louvain), a);
        EXPECT_EQ(q(pagerank), b);
    }
}

TEST_F(CypherTest, SessionValidTime) {
    q("CREATE NODE TABLE A(id INT64, x INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    q("CREATE REL TABLE K(FROM A TO A, vf INT64, vt INT64, VALID TIME (vf, vt))");
    q("CREATE (:A {id: 1, x: 10, vf: 0, vt: 100}), (:A {id: 2, x: 20, vf: 50, vt: 200}), (:A {id: 3, x: 30, vf: 0})");
    q("MATCH (a:A {id: 1}), (b:A {id: 3}) CREATE (a)-[:K {vf: 0, vt: 40}]->(b)");
    const std::string ids = "MATCH (a:A) RETURN a.id ORDER BY a.id";
    EXPECT_EQ(q(ids), "1\n2\n3");
    q("CALL valid_time = 75");
    EXPECT_EQ(q(ids), "1\n2\n3");
    q("CALL valid_time = 150");
    EXPECT_EQ(q(ids), "2\n3");
    EXPECT_EQ(setting("valid_time"), "150");
    q("CALL valid_time = 20");
    EXPECT_EQ(q(ids), "1\n3");
    EXPECT_EQ(q("MATCH (a:A)-[k:K]->(b:A) RETURN a.id, b.id"), "1|3");
    q("CALL valid_time = 60");
    EXPECT_EQ(q("MATCH (a:A)-[k:K]->(b:A) RETURN count(*)"), "0");
    // A qualifier in the query wins; FOR ALL VERSIONS sees everything.
    EXPECT_EQ(q("MATCH (a:A) AT VALID TIME 20 RETURN a.id ORDER BY a.id"), "1\n3");
    EXPECT_EQ(q("AT VALID TIME 150 MATCH (a:A) RETURN a.id ORDER BY a.id"), "2\n3");
    EXPECT_EQ(q("MATCH (a:A) FOR ALL VERSIONS RETURN count(*)"), "3");
    q("CALL valid_time = ''");
    EXPECT_EQ(q(ids), "1\n2\n3");
    // Timestamps given as text.
    q("CREATE NODE TABLE T(id INT64, vf TIMESTAMP, vt TIMESTAMP, PRIMARY KEY(id), VALID TIME (vf, vt))");
    q("CREATE (:T {id: 1, vf: timestamp('2020-01-01'), vt: timestamp('2021-01-01')})");
    q("CALL valid_time = '2020-06-01'");
    EXPECT_EQ(q("MATCH (t:T) RETURN count(*)"), "1");
    q("CALL valid_time = '2022-06-01'");
    EXPECT_EQ(q("MATCH (t:T) RETURN count(*)"), "0");
}

// ---- CFG-07

TEST_F(CypherTest, ProgressCallback) {
    people();
    std::vector<std::pair<uint64_t, uint64_t>> calls;
    conn->setProgressCallback([&](uint64_t finished, uint64_t total) { calls.emplace_back(finished, total); });
    const std::string query = "MATCH (a:P)-[:Knows]->(b:P) RETURN a.age, count(*) ORDER BY a.age";
    q(query);
    EXPECT_TRUE(calls.empty()); // off by default
    EXPECT_EQ(setting("progress_bar"), "false");
    q("CALL progress_bar = true");
    q(query);
    ASSERT_GE(calls.size(), 2u);
    for (size_t i = 1; i < calls.size(); i++) {
        EXPECT_EQ(calls[i].first, calls[i - 1].first + 1);
        EXPECT_EQ(calls[i].second, calls[0].second);
    }
    EXPECT_LE(calls.back().first, calls.back().second);
}

// ---- CY-25 of statements that are not queries

TEST_F(CypherTest, ExplainOtherStatements) {
    // EXPLAIN does not run them, PROFILE does.
    EXPECT_NE(q("EXPLAIN CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))").find("CREATE NODE TABLE T"), std::string::npos);
    EXPECT_NE(err("MATCH (t:T) RETURN t").find("T"), std::string::npos);
    q("EXPLAIN LOGICAL CALL threads = 1");
    EXPECT_NE(setting("threads"), "1");
    EXPECT_NE(q("PROFILE CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))").find("execution time"), std::string::npos);
    EXPECT_EQ(q("MATCH (t:T) RETURN count(*)"), "0");
    auto dir = tempDir("explain");
    writeText(dir / "t.csv", "1\n2\n");
    q("EXPLAIN COPY T FROM '" + (dir / "t.csv").string() + "'");
    EXPECT_EQ(q("MATCH (t:T) RETURN count(*)"), "0");
    q("PROFILE COPY T FROM '" + (dir / "t.csv").string() + "'");
    EXPECT_EQ(q("MATCH (t:T) RETURN count(*)"), "2");
    q("PROFILE EXPORT DATABASE '" + (dir / "exported").string() + "'");
    EXPECT_TRUE(fs::exists(dir / "exported" / "schema.cypher"));
}

// ---- what the targeted difftest found

TEST_F(CypherTest, MergeRowsRunInOrder) {
    q("CREATE NODE TABLE U(id INT64, s STRING, PRIMARY KEY(id))");
    // The first row with a key creates, later rows with that key match.
    EXPECT_EQ(q("UNWIND ['a', 'b', 'c'] AS x MERGE (u:U {id: 1}) ON CREATE SET u.s = 'create ' + x ON MATCH SET u.s = 'match ' + x "
                "RETURN x, u.s"),
        "a|create a\nb|match b\nc|match c");
    EXPECT_EQ(q("MATCH (u:U) RETURN u.s"), "match c");
    q("CREATE REL TABLE L(FROM U TO U, id INT64)");
    q("CREATE (:U {id: 2})");
    q("UNWIND [11, 20, 20, 11, 32] AS x MATCH (a:U {id: 1}), (b:U {id: 2}) MERGE (a)-[e:L {id: x}]->(b) ON MATCH SET e.id = x + 7");
    EXPECT_EQ(q("MATCH ()-[e:L]->() RETURN e.id ORDER BY e.id"), "18\n27\n32");
    q("CREATE NODE TABLE V(id INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE W(id INT64, a INT64, PRIMARY KEY(id))");
    q("UNWIND [5, 5, 6] AS x MERGE (v:V {id: x}), (w:W {id: x}) ON MATCH SET w.a = x + 100 ON CREATE SET w.a = x");
    EXPECT_EQ(q("MATCH (w:W) RETURN w.id, w.a ORDER BY w.id"), "5|105\n6|6");
}

TEST_F(CypherTest, ReadsAfterWritesWhateverTheJoinOrder) {
    people();
    // The side that deletes runs before any reader of the same statement fetches adjacency.
    EXPECT_EQ(q("MATCH (a:P {id: 1})-[e:Knows]->(b:P {id: 2}) DELETE e WITH e MATCH (x:P)-[f:Knows]->(y:P) RETURN x.id, y.id"), "2|3");
}

TEST_F(CypherTest, DeleteAndCreateEdgeCases) {
    people();
    EXPECT_NE(err("MATCH (a:P)-[e:Knows]-(b:P) DELETE e").find("undirected"), std::string::npos);
    EXPECT_NE(err("MATCH (a:P)-[e:Knows]->(b:P) DETACH DELETE e").find("Detach"), std::string::npos);
    // OPTIONAL MATCH ... CREATE: rows with a NULL end create nothing.
    EXPECT_EQ(q("OPTIONAL MATCH (a:P {id: 1}), (b:P {id: 100}) CREATE (a)-[e:Knows {since: 5}]->(b) RETURN e.since"), "");
    EXPECT_EQ(q("MATCH ()-[e:Knows]->() RETURN count(*)"), "2");
}

TEST_F(CypherTest, RelPropertiesAcrossPrunedTables) {
    q("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    q("CREATE NODE TABLE B(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE K(FROM A TO A, d INT64)");
    q("CREATE REL TABLE S(FROM A TO B, y INT64)");
    q("CREATE REL TABLE PL(FROM A TO A, d INT64, y INT64)");
    q("CREATE (:A {id: 1}), (:A {id: 2}), (:B {id: 3})");
    q("MATCH (a:A {id: 1}), (b:A {id: 2}) CREATE (a)-[:K {d: 1}]->(b), (a)-[:PL {d: 2, y: 3}]->(b)");
    // y is on a table the end nodes rule out: NULL, also after SET.
    EXPECT_EQ(q("MATCH (a:A)-[e:K|:S]->(b:A) RETURN e.d, e.y"), "1|");
    EXPECT_EQ(q("MATCH (a:A)-[e:K|:S]->(b:A) SET e.y = 9 RETURN e.d, e.y"), "1|");
    // Rows of a table without the property show NULL after SET; the others the new value.
    EXPECT_EQ(q("MATCH (a:A)-[e:K|:PL]->(b:A) SET e.d = 7, e.y = 8 RETURN e.d, e.y ORDER BY e.y"), "7|8\n7|");
    EXPECT_NE(err("MATCH (a:A)-[e:K]->(b:A) RETURN e.nope").find("nope"), std::string::npos);
}

TEST_F(CypherTest, FileTypesAndHeaders) {
    auto dir = tempDir("file_types");
    writeText(dir / "x.tsv", "1,a\n");
    writeText(dir / "noext", "1,a\n");
    writeText(dir / "typed.csv", "height:STRING,preference:INT64\n666,200\n");
    q("CREATE NODE TABLE N(id INT64, s STRING, PRIMARY KEY(id))");
    EXPECT_NE(err("LOAD FROM '" + (dir / "x.tsv").string() + "' RETURN *").find("file type tsv"), std::string::npos);
    EXPECT_NE(err("LOAD FROM '" + (dir / "noext").string() + "' RETURN *").find("infer"), std::string::npos);
    EXPECT_NE(err("COPY N FROM '" + (dir / "x.tsv").string() + "'").find("file type tsv"), std::string::npos);
    EXPECT_EQ(q("LOAD FROM '" + (dir / "x.tsv").string() + "' (file_format='csv') RETURN column1"), "a");
    q("COPY N FROM '" + (dir / "x.tsv").string() + "' (file_format='csv')");
    EXPECT_NE(err("COPY (RETURN 1) TO '" + (dir / "o.txt").string() + "'").find("txt"), std::string::npos);
    // Header cells name their type.
    EXPECT_EQ(q("LOAD FROM '" + (dir / "typed.csv").string() + "' (header=true) RETURN size(height), preference + 1"), "3|201");
    // A Parquet file's types are its own.
    q("COPY (RETURN 1 AS a, 'x' AS b) TO '" + (dir / "t.parquet").string() + "'");
    EXPECT_EQ(q("LOAD WITH HEADERS (a INT64, b STRING) FROM '" + (dir / "t.parquet").string() + "' RETURN a"), "1");
    EXPECT_NE(err("LOAD WITH HEADERS (a INT32, b STRING) FROM '" + (dir / "t.parquet").string() + "' RETURN a").find("data type"),
        std::string::npos);
}

TEST_F(CypherTest, SequenceRollbackAndLastConnection) {
    // TR-18: values handed out are not returned by a rollback (guide/08; SPEC_DECISIONS S22).
    q("CREATE SEQUENCE s");
    q("BEGIN TRANSACTION");
    EXPECT_EQ(q("RETURN nextval('s')"), "1");
    q("ROLLBACK");
    EXPECT_EQ(q("RETURN currval('s')"), "1");
    EXPECT_EQ(q("RETURN nextval('s')"), "2");
    // A rel table may lose its last FROM-TO pair: no rows, until one is added back.
    q("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE R(FROM A TO A)");
    q("CREATE (:A {id: 1})");
    q("MATCH (a:A) CREATE (a)-[:R]->(a)");
    q("ALTER TABLE R DROP FROM A TO A");
    EXPECT_EQ(q("MATCH (a)-[e:R]->(b) RETURN count(*)"), "0");
    EXPECT_EQ(q("MATCH ()-[e]->() RETURN count(*)"), "0");
    q("ALTER TABLE R ADD FROM A TO A");
    q("MATCH (a:A) CREATE (a)-[:R]->(a)");
    EXPECT_EQ(q("MATCH (a)-[e:R]->(b) RETURN count(*)"), "1");
    EXPECT_NE(err("CREATE REL TABLE Bad(FROM A TO A) WITH (storage_direction='nope')").find("nope"), std::string::npos);
    q("CREATE REL TABLE Ok(FROM A TO A) WITH (storage_direction='fwd')");
    EXPECT_EQ(q("CALL file_info() RETURN num_pages, directory"), "0|:memory:");
}

TEST_F(CypherTest, CsvSniffing) {
    auto dir = tempDir("sniff");
    auto types = [&](const char* file, const std::string& columns) {
        std::string list;
        size_t start = 0;
        while (start <= columns.size()) {
            auto comma = columns.find(',', start);
            auto c = columns.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            list += (list.empty() ? "typeof(" : ", typeof(") + c + ")";
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }
        return q("LOAD FROM '" + (dir / file).string() + "' RETURN " + list + " LIMIT 1");
    };
    writeText(dir / "scalars.csv", "i,b,d,dbl,dt,ts,iv,u,s\n"
                                   "1,True,1.5,1e3,2024-07-25,2024-07-25 23:59:00,15 s 12 us,1bece37b-4384-4fe2-9969-44d34e12ae37,x\n"
                                   "2,false,10.25,2.5e1,2000/01/01,2000/01/01 12:30:00,1 year 2 months,4e7d6f4f-85b0-4033-9aaa-d23948e65c13,y\n");
    EXPECT_EQ(types("scalars.csv", "i,b,d,dbl,dt,ts,iv,u,s"),
        "INT64|BOOL|DECIMAL(4, 2)|DOUBLE|DATE|TIMESTAMP|INTERVAL|UUID|STRING");
    writeText(dir / "nested.csv", "l,ll,e,m,st,un,no\n"
                                  "\"[1,2]\",\"[[1],[2,3]]\",[],\"{a=1,b=2}\",\"{a:1,b:x}\",\"{a:1}\",\"{a=1}\"\n"
                                  "\"[3]\",\"[[4]]\",[],\"{c=3}\",\"{a:2,b:y}\",\"{b:2}\",{}\n");
    EXPECT_EQ(types("nested.csv", "l,ll,e,m,st,un,no"),
        "INT64[]|INT64[][]|STRING[]|MAP(STRING, INT64)|STRUCT(a INT64, b STRING)|STRUCT(a INT64, b INT64)|MAP(STRING, INT64)");
    EXPECT_EQ(q("LOAD FROM '" + (dir / "nested.csv").string() + "' RETURN l, m, st ORDER BY l LIMIT 1"),
        "[1, 2]|{a=1, b=2}|{a: 1, b: x}");
    // Repeated header names, types in the header, sample_size.
    writeText(dir / "header.csv", "a:int64,a,a:int128,a_1,e\n0,True,-1,2001-10-10,\n");
    EXPECT_EQ(q("LOAD FROM '" + (dir / "header.csv").string() + "' (header=true) RETURN typeof(a), typeof(a_1), typeof(a_2), typeof(a_1_1), typeof(e) LIMIT 1"),
        "INT64|BOOL|INT128|DATE|STRING");
    // The text NULL in a column that is not text; 0 and 1 as BOOL.
    writeText(dir / "nulls.csv", "NULL,NULL,NULL\n1,x,1\n");
    EXPECT_EQ(q("LOAD WITH HEADERS (a INT64, b STRING, c BOOL) FROM '" + (dir / "nulls.csv").string() + "' RETURN a, b, c ORDER BY a"),
        "1|x|true\n|NULL|");
    // Search path: every directory with matches.
    auto one = tempDir("sniff_a");
    auto two = tempDir("sniff_b");
    writeText(one / "p1.csv", "1\n");
    writeText(two / "p2.csv", "2\n");
    q("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
    q("CALL file_search_path = '" + one.string() + "," + two.string() + "'");
    q("COPY T FROM 'p*.csv'");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.id ORDER BY t.id"), "1\n2");
    // Legacy names of FROM-TO pairs; options of copies from functions; options of NPY.
    q("CREATE REL TABLE GROUP G(FROM T TO T, w INT64)");
    writeText(two / "g.csv", "1,2,5\n");
    q("COPY G_T_T FROM '" + (two / "g.csv").string() + "'");
    EXPECT_EQ(q("MATCH ()-[g:G]->() RETURN g.w"), "5");
    EXPECT_NE(err("COPY T FROM current_setting('threads') (type = 'parquet')").find("No option"), std::string::npos);
    writeNpy<int64_t>(two / "n.npy", "<i8", "(2,)", {1, 3});
    EXPECT_NE(err("COPY T FROM '" + (two / "n.npy").string() + "' (nope=true)").find("IGNORE_ERRORS"), std::string::npos);
    q("COPY T FROM '" + (two / "n.npy").string() + "' (IGNORE_ERRORS=true)");
    EXPECT_EQ(q("MATCH (t:T) RETURN t.id ORDER BY t.id"), "1\n2\n3");
    EXPECT_EQ(q("CALL show_warnings() RETURN count(*) > 0"), "true");
    // SERIAL in a rel table; HEADER 1; a bad delimiter.
    q("CREATE REL TABLE S(FROM T TO T, n SERIAL, w INT64)");
    writeText(two / "s.csv", "from,to,w\n1,2,7\n2,3,8\n");
    q("COPY S (w) FROM '" + (two / "s.csv").string() + "' (header=1)");
    EXPECT_EQ(q("MATCH ()-[s:S]->() RETURN s.n, s.w ORDER BY s.n"), "0|7\n1|8");
    EXPECT_NE(err("COPY S (w) FROM '" + (two / "s.csv").string() + "' (DELIM=',,')").find("single character"), std::string::npos);
}

// A named path passes WITH as a value; the pattern's variables need not pass with it.
TEST_F(CypherTest, PathsThroughWith) {
    q("CREATE NODE TABLE A(id INT64, name STRING, PRIMARY KEY(id))");
    q("CREATE REL TABLE K(FROM A TO A, w DOUBLE)");
    q("CREATE (:A {id:1,name:'a'}), (:A {id:2,name:'b'}), (:A {id:3,name:'c'})");
    q("MATCH (x:A {id:1}), (y:A {id:2}) CREATE (x)-[:K {w:1.5}]->(y)");
    q("MATCH (x:A {id:2}), (y:A {id:3}) CREATE (x)-[:K {w:2.5}]->(y)");
    const std::string one = "MATCH p = (a:A)-[e:K]->(b:A) WHERE a.id = 1 ";
    const std::string two = "MATCH p = (a:A)-[e:K*1..2]->(b:A) WHERE a.id = 1 ";
    const std::string weighted = "MATCH p = (a:A)-[e:K* WSHORTEST(w) 1..2]->(b:A) WHERE a.id = 1 AND b.id = 3 ";
    EXPECT_EQ(q(one + "RETURN p"), q(one + "WITH p RETURN p"));
    EXPECT_EQ(q(one + "RETURN nodes(p), rels(p)"), q(one + "WITH p RETURN nodes(p), rels(p)"));
    EXPECT_EQ(q(one + "WITH p AS q RETURN properties(nodes(q), 'name')"), "[a, b]");
    EXPECT_EQ(q(one + "WITH p AS q WITH q AS r RETURN length(r), properties(rels(r), 'w')"), "1|[1.5]");
    EXPECT_EQ(q(one + "WITH p, a RETURN a.name, length(p)"), "a|1");
    EXPECT_EQ(q(two + "WITH p RETURN length(p), properties(nodes(p), 'name') ORDER BY length(p)"),
        "1|[a, b]\n2|[a, b, c]");
    EXPECT_EQ(q(one + "WITH p UNWIND nodes(p) AS n RETURN n.name ORDER BY n.name"), "a\nb");
    EXPECT_EQ(q("MATCH p = (a:A)-[e:K]->(b:A) WITH p, b MATCH (b)-[:K]->(c:A) RETURN length(p), c.id"), "1|3");
    EXPECT_EQ(q("MATCH p = (a:A)-[e:K]->(b:A) WITH p WHERE length(p) = 1 RETURN count(*)"), "2");
    EXPECT_EQ(q("MATCH p = (a:A)-[e:K]->(b:A) WITH p ORDER BY a.id DESC LIMIT 1 RETURN properties(nodes(p), 'name')"),
        "[b, c]");
    EXPECT_EQ(q("MATCH p = (a:A)-[e:K]->(b:A) WITH DISTINCT p AS q RETURN length(q)"), "1\n1");
    EXPECT_EQ(q(two + "WITH p AS q, count(*) AS c RETURN length(q), c ORDER BY length(q)"), "1|1\n2|1");
    // COST is not in the value: it passes beside it, under every later name.
    EXPECT_EQ(q(weighted + "WITH p RETURN cost(p)"), "4.0");
    EXPECT_EQ(q(weighted + "WITH p AS q WITH q AS r RETURN length(r), cost(r)"), "2|4.0");
    EXPECT_EQ(q(weighted + "WITH * RETURN cost(p), cost(e)"), "4.0|4.0");
    EXPECT_NE(err(one + "WITH p RETURN cost(p)").find("weighted"), std::string::npos);
    EXPECT_NE(err(one + "WITH p RETURN p.nope").find("nope"), std::string::npos);
}
