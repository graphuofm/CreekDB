// AP-01, AP-02, AP-03, AP-08 through include/creekdb/creekdb.h.
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <thread>

#include <cudf/interop.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>

#include "creekdb/creekdb.h"
#include "creekdb/creekdb_c.h"
#include "main/query_result_impl.h"
#include "test_util.h"

using namespace creekdb;
using apitest::config;
using apitest::contains;
using apitest::error;
using apitest::rows;
using apitest::TempDir;

namespace {

// The value in a named column of a one-row table function.
std::string infoColumn(Connection& c, const std::string& function, const std::string& column) {
    auto r = c.query("CALL " + function + "() RETURN *");
    EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
    const auto& names = r->getColumnNames();
    const auto it = std::find(names.begin(), names.end(), column);
    EXPECT_NE(it, names.end()) << column;
    return r->getValue(0, static_cast<uint64_t>(it - names.begin())).toString();
}

std::vector<int64_t> deviceInts(const void* data, size_t count) {
    std::vector<int64_t> host(count);
    EXPECT_EQ(cudaMemcpy(host.data(), data, count * sizeof(int64_t), cudaMemcpyDeviceToHost), cudaSuccess);
    return host;
}

std::string deviceChars(const cudf::column_view& strings) {
    cudf::strings_column_view view(strings);
    std::string host(static_cast<size_t>(view.chars_size(cudf::get_default_stream())), '\0');
    EXPECT_EQ(cudaMemcpy(host.data(), view.chars_begin(cudf::get_default_stream()), host.size(), cudaMemcpyDeviceToHost),
        cudaSuccess);
    return host;
}

} // namespace

// ---- AP-01

TEST(ApiCpp, DatabasesInMemoryAndOnDisk) {
    for (const char* path : {"", ":memory:"}) {
        Database db(path, config());
        Connection c(&db);
        EXPECT_EQ(infoColumn(c, "FILE_INFO", "directory"), ":memory:");
        rows(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY)");
        rows(c, "CREATE (:T {id: 7})");
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN t.id"), "7");
    }
    TempDir dir("database");
    const std::string path = dir.path + "/db";
    {
        Database db(path, config());
        Connection c(&db);
        rows(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY, name STRING)");
        rows(c, "CREATE (:T {id: 7, name: 'seven'})");
    }
    EXPECT_TRUE(std::filesystem::is_directory(path));
    {
        Database db(path, config());
        Connection c(&db);
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN t.id, t.name"), "7|seven");
    }
}

TEST(ApiCpp, SystemConfigTakesEffect) {
    TempDir dir("config");
    const std::string path = dir.path + "/db";
    auto settings = config();
    settings.hostMemoryLimit = uint64_t{1} << 28;
    settings.gpuDevice = 0;
    {
        Database db(path, settings);
        Connection c(&db);
        // Device memory belongs to the process: the first database opened in it sets the limit.
        EXPECT_EQ(infoColumn(c, "BM_INFO", "gpu memory limit"), std::to_string(uint64_t{1} << 30));
        EXPECT_EQ(infoColumn(c, "BM_INFO", "host cache limit"), std::to_string(uint64_t{1} << 28));
        EXPECT_EQ(rows(c, "CALL current_setting('gpu_devices') RETURN *"), "0");
        rows(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY)");
        rows(c, "CREATE (:T {id: 1})");
    }
    settings.readOnly = true;
    {
        Database db(path, settings);
        Connection c(&db);
        EXPECT_EQ(infoColumn(c, "FILE_INFO", "read only"), "true");
        EXPECT_EQ(rows(c, "MATCH (t:T) RETURN t.id"), "1");
        EXPECT_TRUE(contains(error(c, "CREATE (:T {id: 2})"), "read-only"));
    }
    settings = config();
    settings.gpuDevice = 99;
    try {
        Database db(path, settings);
        FAIL() << "opened a database on GPU 99";
    } catch (const Exception& e) {
        EXPECT_TRUE(contains(e.what(), "There is no GPU 99")) << e.what();
    }
}

TEST(ApiCpp, PreparedStatementsAndConnections) {
    Database db(":memory:", config());
    Connection a(&db), b(&db);
    rows(a, "CREATE NODE TABLE T(id INT64 PRIMARY KEY, name STRING)");
    rows(a, "CREATE (:T {id: 1, name: 'one'}); CREATE (:T {id: 2, name: 'two'})");
    // A statement that does not bind reports it, and executing it gives the same error.
    auto bad = a.prepare("MATCH (t:Nothing) RETURN t");
    EXPECT_FALSE(bad->isSuccess());
    EXPECT_TRUE(contains(bad->getErrorMessage(), "Nothing")) << bad->getErrorMessage();
    auto failed = a.execute(bad.get());
    EXPECT_FALSE(failed->isSuccess());
    EXPECT_EQ(failed->getErrorMessage(), bad->getErrorMessage());

    auto statement = a.prepare("MATCH (t:T) WHERE t.id = $id RETURN t.name");
    ASSERT_TRUE(statement->isSuccess()) << statement->getErrorMessage();
    EXPECT_EQ(a.execute(statement.get(), {{"id", Value(int64_t{2})}})->toString(), "two");
    EXPECT_EQ(a.execute(statement.get(), {{"id", Value(int64_t{1})}})->toString(), "one");
    // The same statement on another connection of the database.
    EXPECT_EQ(b.execute(statement.get(), {{"id", Value(int64_t{1})}})->toString(), "one");
    // A transaction belongs to its connection.
    rows(a, "BEGIN TRANSACTION");
    rows(a, "CREATE (:T {id: 3, name: 'three'})");
    EXPECT_EQ(rows(a, "MATCH (t:T) RETURN count(*)"), "3");
    EXPECT_EQ(rows(b, "MATCH (t:T) RETURN count(*)"), "2");
    rows(a, "COMMIT");
    EXPECT_EQ(rows(b, "MATCH (t:T) RETURN count(*)"), "3");
    // Failures are results, not exceptions.
    EXPECT_FALSE(a.query("RETURN nope")->isSuccess());
    EXPECT_FALSE(a.query("THIS IS NOT CYPHER")->isSuccess());
    EXPECT_FALSE(a.query("")->isSuccess());
}

// ---- AP-02

TEST(ApiCpp, ResultValuesNamesAndTypes) {
    Database db(":memory:", config());
    Connection c(&db);
    rows(c, "CREATE NODE TABLE P(id INT64 PRIMARY KEY, name STRING, score DECIMAL(10,2), born DATE, tags STRING[], "
            "info STRUCT(city STRING, zip INT32), ratio DOUBLE)");
    rows(c, "CREATE (:P {id: 1, name: 'Alice', score: 12.50, born: date('1990-01-02'), tags: ['a', 'b'], "
            "info: {city: 'Lyon', zip: 69000}, ratio: 0.5})");
    rows(c, "CREATE (:P {id: 2})");
    auto r = c.query("MATCH (p:P) RETURN p.id AS id, p.name AS name, p.score AS score, p.born AS born, p.tags AS tags, "
                     "p.info AS info, p.ratio AS ratio ORDER BY id");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->getNumRows(), 2u);
    EXPECT_EQ(r->getNumColumns(), 7u);
    EXPECT_EQ(r->getColumnNames(), (std::vector<std::string>{"id", "name", "score", "born", "tags", "info", "ratio"}));
    const auto& types = r->getColumnTypes();
    ASSERT_EQ(types.size(), 7u);
    EXPECT_EQ(types[0].id(), TypeID::INT64);
    EXPECT_EQ(types[1].id(), TypeID::STRING);
    EXPECT_EQ(types[2].toString(), "DECIMAL(10, 2)");
    EXPECT_EQ(types[3].id(), TypeID::DATE);
    EXPECT_EQ(types[4].id(), TypeID::LIST);
    EXPECT_EQ(types[4].childType().id(), TypeID::STRING);
    EXPECT_EQ(types[5].id(), TypeID::STRUCT);
    EXPECT_EQ(types[6].id(), TypeID::DOUBLE);

    EXPECT_EQ(r->getValue(0, 0).get<int64_t>(), 1);
    EXPECT_EQ(r->getValue(0, 1).str(), "Alice");
    EXPECT_EQ(r->getValue(0, 2).toString(), "12.50"); // exact, not through DOUBLE
    EXPECT_EQ(r->getValue(0, 3).toString(), "1990-01-02");
    EXPECT_EQ(r->getValue(0, 4).toString(), "[a, b]");
    EXPECT_EQ(r->getValue(0, 5).toString(), "{city: Lyon, zip: 69000}");
    EXPECT_EQ(r->getValue(0, 6).get<double>(), 0.5);
    for (uint64_t column = 1; column < 7; column++) {
        EXPECT_TRUE(r->getValue(1, column).isNull()) << column;
    }
    EXPECT_THROW(r->getValue(2, 0), Exception);
    EXPECT_THROW(r->getValue(0, 7), Exception);
    EXPECT_EQ(rows(c, "UNWIND [1, 2] AS x RETURN x, x * 2 AS y"), "1|2\n2|4");
}

TEST(ApiCpp, ResultChainOfSeveralStatements) {
    Database db(":memory:", config());
    Connection c(&db);
    auto r = c.query("RETURN 1 AS a; UNWIND [2, 3] AS b RETURN b; RETURN 'x' AS c");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "1");
    auto* second = r->getNextResult();
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->getColumnNames(), std::vector<std::string>{"b"});
    EXPECT_EQ(second->getNumRows(), 2u);
    auto* third = second->getNextResult();
    ASSERT_NE(third, nullptr);
    EXPECT_EQ(third->toString(), "x");
    EXPECT_EQ(third->getNextResult(), nullptr);
    // The chain stops at the first failure, which is in the chain.
    auto failing = c.query("RETURN 1; RETURN nope; RETURN 2");
    EXPECT_TRUE(failing->isSuccess());
    ASSERT_NE(failing->getNextResult(), nullptr);
    EXPECT_FALSE(failing->getNextResult()->isSuccess());
    EXPECT_EQ(failing->getNextResult()->getNextResult(), nullptr);
}

TEST(ApiCpp, CompileAndExecutionTimes) {
    Database db(":memory:", config());
    Connection c(&db);
    auto r = c.query("UNWIND range(1, 100000) AS x RETURN sum(x) AS s");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->getValue(0, 0).get<int64_t>(), int64_t{100000} * 100001 / 2);
    EXPECT_GT(r->getCompileTimeMs(), 0);
    EXPECT_GT(r->getExecutionTimeMs(), 0);
}

// Nothing comes back to the host before the first value is read, and then only the block asked for.
TEST(ApiCpp, ValuesAreCopiedToTheHostOnFirstUse) {
    Database db(":memory:", config());
    Connection c(&db);
    auto r = c.query("UNWIND range(1, 200000) AS x RETURN x AS a, x * 2 AS b");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->getNumRows(), 200000u);
    EXPECT_EQ(r->getNumColumns(), 2u);
    EXPECT_EQ(r->getColumnNames().size(), 2u);
    EXPECT_EQ(r->impl().hostBlocksCopied(), 0u);
    EXPECT_EQ(r->getValue(0, 0).get<int64_t>(), 1);
    EXPECT_EQ(r->impl().hostBlocksCopied(), 1u);
    EXPECT_EQ(r->getValue(1, 0).get<int64_t>(), 2);
    EXPECT_EQ(r->impl().hostBlocksCopied(), 1u); // same block of the same column
    EXPECT_EQ(r->getValue(100000, 0).get<int64_t>(), 100001);
    EXPECT_EQ(r->impl().hostBlocksCopied(), 2u);
    EXPECT_EQ(r->getValue(100000, 1).get<int64_t>(), 200002);
    EXPECT_EQ(r->impl().hostBlocksCopied(), 3u);
    // A result can be read on another thread than the one that ran the query.
    int64_t last = 0;
    std::thread reader([&] { last = r->getValue(199999, 1).get<int64_t>(); });
    reader.join();
    EXPECT_EQ(last, 400000);
}

// ---- AP-03

namespace {
struct DeviceColumns {
    const void* ids;
    const void* nullable;
    const void* chars;
    const void* nullMask;
};

// A small result with a fixed-width column, a nullable one and strings, and where they are.
std::unique_ptr<QueryResult> sampleResult(Connection& c, DeviceColumns& where) {
    rows(c, "CREATE NODE TABLE P(id INT64 PRIMARY KEY, age INT64, name STRING, tags STRING[], info STRUCT(city STRING))");
    rows(c, "CREATE (:P {id: 1, age: 30, name: 'Alice', tags: ['a', 'b'], info: {city: 'Lyon'}})");
    rows(c, "CREATE (:P {id: 2, name: 'Bob', tags: ['c'], info: {city: 'Oslo'}})");
    rows(c, "CREATE (:P {id: 3, age: 50, name: 'Carol', tags: [], info: {city: 'Rome'}})");
    auto r = c.query("MATCH (p:P) RETURN p.id AS id, p.age AS age, p.name AS name, p.tags AS tags, p.info AS info ORDER BY id");
    EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
    const auto view = r->impl().device->view();
    where.ids = view.column(0).head();
    where.nullable = view.column(1).head();
    where.nullMask = view.column(1).null_mask();
    where.chars = cudf::strings_column_view(view.column(2)).chars_begin(cudf::get_default_stream());
    return r;
}
} // namespace

TEST(ApiCpp, ReleaseDeviceTableKeepsTheMemory) {
    std::unique_ptr<cudf::table> table;
    DeviceColumns where{};
    {
        Database db(":memory:", config());
        Connection c(&db);
        auto r = sampleResult(c, where);
        table = r->releaseDeviceTable();
        ASSERT_NE(table, nullptr);
        // The same device memory: not one column moved.
        const auto view = table->view();
        EXPECT_EQ(view.column(0).head(), where.ids);
        EXPECT_EQ(view.column(1).head(), where.nullable);
        EXPECT_EQ(view.column(1).null_mask(), where.nullMask);
        EXPECT_EQ(cudf::strings_column_view(view.column(2)).chars_begin(cudf::get_default_stream()), where.chars);
        // The result is empty now.
        EXPECT_EQ(r->getNumRows(), 0u);
        EXPECT_THROW(r->getValue(0, 0), Exception);
        EXPECT_EQ(r->releaseDeviceTable(), nullptr);
    }
    // The result, the connection and the database are gone, the table is the caller's.
    const auto view = table->view();
    EXPECT_EQ(view.num_rows(), 3);
    EXPECT_EQ(view.column(0).head(), where.ids);
    EXPECT_EQ(deviceInts(view.column(0).head(), 3), (std::vector<int64_t>{1, 2, 3}));
    EXPECT_EQ(view.column(1).null_count(), 1);
    EXPECT_EQ(deviceChars(view.column(2)), "AliceBobCarol");
    table.reset();
}

TEST(ApiCpp, ArrowDeviceInterfaceKeepsTheMemory) {
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    DeviceColumns where{};
    {
        Database db(":memory:", config());
        Connection c(&db);
        auto r = sampleResult(c, where);
        r->releaseArrowDevice(&schema, &array);
        EXPECT_EQ(array.device_type, ARROW_DEVICE_CUDA);
        EXPECT_EQ(array.device_id, 0);
        EXPECT_EQ(array.array.length, 3);
        ASSERT_EQ(array.array.n_children, 5);
        ASSERT_EQ(schema.n_children, 5);
        EXPECT_STREQ(schema.format, "+s");
        EXPECT_STREQ(schema.children[0]->name, "id");
        EXPECT_STREQ(schema.children[0]->format, "l");
        EXPECT_STREQ(schema.children[1]->name, "age");
        EXPECT_STREQ(schema.children[2]->name, "name");
        EXPECT_STREQ(schema.children[3]->name, "tags");
        EXPECT_STREQ(schema.children[3]->format, "+l");
        EXPECT_STREQ(schema.children[4]->format, "+s");
        EXPECT_STREQ(schema.children[4]->children[0]->name, "city");
        // The same device memory: the arrays point at the columns of the query's result.
        EXPECT_EQ(array.array.children[0]->buffers[1], where.ids);
        EXPECT_EQ(array.array.children[1]->buffers[1], where.nullable);
        EXPECT_EQ(array.array.children[1]->buffers[0], where.nullMask);
        EXPECT_EQ(array.array.children[1]->null_count, 1);
        EXPECT_EQ(array.array.children[2]->buffers[2], where.chars);
        // Handed over once.
        EXPECT_EQ(r->getNumRows(), 0u);
        ArrowSchema again{};
        ArrowDeviceArray againArray{};
        EXPECT_THROW(r->releaseArrowDevice(&again, &againArray), Exception);
        // A consumer on the same database: back in as a client table.
        c.registerArrowDevice("back", schema, array);
        EXPECT_EQ(rows(c, "LOAD FROM back RETURN id, age, name, tags, info ORDER BY id"),
            "1|30|Alice|[a, b]|{city: Lyon}\n2||Bob|[c]|{city: Oslo}\n3|50|Carol|[]|{city: Rome}");
    }
    // Everything else is gone; the arrays are the caller's. cuDF reads them without a copy.
    auto view = cudf::from_arrow_device(&schema, &array);
    EXPECT_EQ(view->num_rows(), 3);
    EXPECT_EQ(view->column(0).head(), where.ids);
    EXPECT_EQ(deviceInts(view->column(0).head(), 3), (std::vector<int64_t>{1, 2, 3}));
    EXPECT_EQ(deviceChars(view->column(2)), "AliceBobCarol");
    view.reset();
    schema.release(&schema);
    array.array.release(&array.array);
    EXPECT_EQ(schema.release, nullptr);
    EXPECT_EQ(array.array.release, nullptr);
}

// Every logical type a result can have goes through the interface, without a copy of any.
TEST(ApiCpp, ArrowDeviceExportOfEveryType) {
    Database db(":memory:", config());
    Connection c(&db);
    rows(c, "CREATE NODE TABLE N(id INT64 PRIMARY KEY, s STRING, m MAP(STRING, INT64), a INT64[3], u UNION(i INT64, s STRING))");
    rows(c, "CREATE REL TABLE E(FROM N TO N, w DOUBLE)");
    rows(c, "CREATE (:N {id: 1, s: 'x', m: map(['k'], [1]), a: [1, 2, 3], u: union_value(i := 5)})");
    rows(c, "CREATE (:N {id: 2, s: 'y'})");
    rows(c, "MATCH (a:N {id: 1}), (b:N {id: 2}) CREATE (a)-[:E {w: 0.5}]->(b)");
    const std::vector<std::pair<std::string, const char*>> expressions{
        {"BOOL", "true"}, {"INT8", "CAST(1 AS INT8)"}, {"INT16", "CAST(1 AS INT16)"}, {"INT32", "CAST(1 AS INT32)"},
        {"UINT8", "CAST(1 AS UINT8)"}, {"UINT16", "CAST(1 AS UINT16)"}, {"UINT32", "CAST(1 AS UINT32)"},
        {"UINT64", "CAST(1 AS UINT64)"}, {"INT128", "CAST(1 AS INT128)"}, {"UINT128", "CAST(1 AS UINT128)"},
        {"FLOAT", "CAST(1 AS FLOAT)"}, {"DOUBLE", "0.5"}, {"DECIMAL", "CAST(1.5 AS DECIMAL(10, 2))"},
        {"DECIMAL38", "CAST(1.5 AS DECIMAL(38, 2))"}, {"BLOB", "CAST('a' AS BLOB)"},
        {"UUID", "uuid('A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11')"}, {"DATE", "date('2020-01-01')"},
        {"TIMESTAMP", "timestamp('2020-01-01 00:00:00')"}, {"INTERVAL", "interval('1 day')"},
        {"LIST", "[1, 2]"}, {"NESTED", "[{a: 1, b: ['x']}]"}, {"STRUCT", "{a: 1, b: 'x'}"},
        {"NULL", "NULL"}, {"TIMESTAMP_TZ", "CAST('2020-01-01 00:00:00' AS TIMESTAMP_TZ)"},
        {"TIMESTAMP_NS", "CAST('2020-01-01 00:00:00' AS TIMESTAMP_NS)"}};
    for (const auto& [name, expression] : expressions) {
        auto r = c.query(std::string("RETURN ") + expression + " AS v");
        ASSERT_TRUE(r->isSuccess()) << name << ": " << r->getErrorMessage();
        ArrowSchema schema{};
        ArrowDeviceArray array{};
        r->releaseArrowDevice(&schema, &array);
        EXPECT_EQ(array.array.length, 1) << name;
        EXPECT_EQ(array.device_type, ARROW_DEVICE_CUDA) << name;
        EXPECT_STREQ(schema.children[0]->name, "v") << name;
        schema.release(&schema);
        array.array.release(&array.array);
    }
    for (const auto& [name, query] : std::vector<std::pair<std::string, std::string>>{
             {"NODE", "MATCH (n:N) RETURN n ORDER BY n.id"},
             {"REL", "MATCH ()-[e:E]->() RETURN e"},
             {"PATH", "MATCH p = (a:N)-[:E*1..2]->(b:N) RETURN p"},
             {"MAP", "MATCH (n:N) RETURN n.m"},
             {"ARRAY", "MATCH (n:N) RETURN n.a"},
             {"UNION", "MATCH (n:N) RETURN n.u"},
             {"INTERNAL_ID", "MATCH (n:N) RETURN id(n)"}}) {
        auto r = c.query(query);
        ASSERT_TRUE(r->isSuccess()) << name << ": " << r->getErrorMessage();
        const auto expected = static_cast<int64_t>(r->getNumRows());
        ArrowSchema schema{};
        ArrowDeviceArray array{};
        r->releaseArrowDevice(&schema, &array);
        EXPECT_EQ(array.array.length, expected) << name;
        schema.release(&schema);
        array.array.release(&array.array);
    }
}

TEST(ApiCpp, ArrowDeviceExportOfAFailedResult) {
    Database db(":memory:", config());
    Connection c(&db);
    auto r = c.query("RETURN nope");
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    EXPECT_THROW(r->releaseArrowDevice(&schema, &array), Exception);
    EXPECT_EQ(schema.release, nullptr);
}

// ---- AP-08

namespace {
// Rows of a batch result, by the parameter set they belong to; "q" is not in the text.
std::map<int64_t, std::vector<std::string>> rowsBySet(QueryResult& r) {
    std::map<int64_t, std::vector<std::string>> out;
    for (uint64_t i = 0; i < r.getNumRows(); i++) {
        std::string row;
        for (uint64_t column = 1; column < r.getNumColumns(); column++) {
            row += (column > 1 ? "|" : "") + r.getValue(i, column).toString();
        }
        out[r.getValue(i, 0).get<int64_t>()].push_back(row);
    }
    for (auto& [q, list] : out) {
        std::sort(list.begin(), list.end());
    }
    return out;
}

std::vector<std::string> sortedRows(QueryResult& r) {
    std::vector<std::string> out;
    for (uint64_t i = 0; i < r.getNumRows(); i++) {
        std::string row;
        for (uint64_t column = 0; column < r.getNumColumns(); column++) {
            row += (column > 0 ? "|" : "") + r.getValue(i, column).toString();
        }
        out.push_back(row);
    }
    std::sort(out.begin(), out.end());
    return out;
}
} // namespace

class ApiBatch : public ::testing::Test {
protected:
    void SetUp() override {
        db = std::make_unique<Database>(":memory:", config());
        c = std::make_unique<Connection>(db.get());
        rows(*c, "CREATE NODE TABLE P(id INT64 PRIMARY KEY, name STRING, age INT64)");
        rows(*c, "CREATE REL TABLE K(FROM P TO P, w INT64)");
        for (int i = 0; i < 40; i++) {
            const auto id = std::to_string(i);
            rows(*c, "CREATE (:P {id: " + id + ", name: 'n" + id + "', age: " + std::to_string(20 + i % 7) + "})");
        }
        for (int i = 0; i < 80; i++) {
            rows(*c, "MATCH (a:P {id: " + std::to_string(i % 40) + "}), (b:P {id: " + std::to_string(i * 7 % 40) +
                         "}) CREATE (a)-[:K {w: " + std::to_string(i) + "}]->(b)");
        }
    }

    // The rows of each parameter set must be those of a single execution with that set.
    void expectEqualsOneByOne(const std::string& query, const std::vector<Parameters>& sets) {
        auto statement = c->prepare(query);
        ASSERT_TRUE(statement->isSuccess()) << query << ": " << statement->getErrorMessage();
        auto batch = c->executeBatch(statement.get(), sets);
        ASSERT_TRUE(batch->isSuccess()) << query << ": " << batch->getErrorMessage();
        EXPECT_EQ(batch->getColumnNames().front(), "q");
        EXPECT_EQ(batch->getColumnTypes().front().id(), TypeID::INT64);
        EXPECT_TRUE(batch->getBatchErrors().empty());
        auto bySet = rowsBySet(*batch);
        for (size_t q = 0; q < sets.size(); q++) {
            auto single = c->execute(statement.get(), sets[q]);
            ASSERT_TRUE(single->isSuccess()) << query << ": " << single->getErrorMessage();
            EXPECT_EQ(bySet[static_cast<int64_t>(q)], sortedRows(*single)) << query << " set " << q;
        }
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> c;
};

TEST_F(ApiBatch, EqualsExecutingOneByOne) {
    std::vector<Parameters> sets;
    for (int64_t id : {3, 0, 39, 3, 1000, 17}) {
        sets.push_back({{"id", Value(id)}});
    }
    expectEqualsOneByOne("MATCH (p:P) WHERE p.id = $id RETURN p.name, p.age", sets);
    expectEqualsOneByOne("MATCH (a:P)-[k:K]->(b:P) WHERE a.id = $id RETURN b.id, k.w", sets);
    expectEqualsOneByOne("MATCH (a:P)-[:K]->(b:P) WHERE a.id = $id RETURN b.age, count(*) AS n", sets);
    expectEqualsOneByOne("MATCH (a:P) WHERE a.id <= $id RETURN count(*) AS n, sum(a.age) AS s", sets);
    expectEqualsOneByOne("MATCH (a:P)-[:K]->(b:P) WHERE a.id = $id RETURN b.id ORDER BY b.id LIMIT 1", sets);
}

// One parameter set that fails does not fail the others; which one failed, and why, is in the result.
TEST_F(ApiBatch, ParameterSetThatFails) {
    auto statement = c->prepare("MATCH (a:P) WHERE a.id = $id RETURN a.id / $d AS x");
    ASSERT_TRUE(statement->isSuccess()) << statement->getErrorMessage();
    const std::vector<Parameters> mixed{{{"id", Value(int64_t{10})}, {"d", Value(int64_t{2})}},
        {{"id", Value(int64_t{11})}, {"d", Value(int64_t{0})}},
        {{"id", Value(int64_t{12})}, {"d", Value(int64_t{3})}},
        {{"id", Value(int64_t{13})}, {"d", Value(int64_t{0})}}};
    auto r = c->executeBatch(statement.get(), mixed);
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "0|5\n2|4");
    ASSERT_EQ(r->getBatchErrors().size(), 2u);
    EXPECT_EQ(r->getBatchErrors().begin()->first, 1);
    EXPECT_EQ(r->getBatchErrors().rbegin()->first, 3);
    const auto single = c->execute(statement.get(), mixed[1]);
    EXPECT_FALSE(single->isSuccess());
    EXPECT_EQ(r->getBatchErrors().at(1), single->getErrorMessage());

    // Every set fails: the batch fails with the first error and says which sets did.
    const std::vector<Parameters> allFail{mixed[1], mixed[3]};
    auto failed = c->executeBatch(statement.get(), allFail);
    EXPECT_FALSE(failed->isSuccess());
    EXPECT_EQ(failed->getErrorMessage(), single->getErrorMessage());
    EXPECT_EQ(failed->getBatchErrors().size(), 2u);
    const std::vector<Parameters> oneFails{mixed[1]};
    auto alone = c->executeBatch(statement.get(), oneFails);
    EXPECT_FALSE(alone->isSuccess());
    EXPECT_EQ(alone->getBatchErrors().size(), 1u);
}

TEST_F(ApiBatch, OnlyReadOnlyQueriesAndNoSets) {
    auto write = c->prepare("CREATE (:P {id: $id})");
    ASSERT_TRUE(write->isSuccess());
    const std::vector<Parameters> sets{{{"id", Value(int64_t{100})}}};
    auto r = c->executeBatch(write.get(), sets);
    EXPECT_FALSE(r->isSuccess());
    EXPECT_TRUE(contains(r->getErrorMessage(), "read-only")) << r->getErrorMessage();
    EXPECT_EQ(rows(*c, "MATCH (p:P) WHERE p.id = 100 RETURN count(*)"), "0");

    // No parameter sets is a mistake, in all the APIs.
    auto read = c->prepare("MATCH (p:P) WHERE p.id = $id RETURN p.name AS name");
    auto none = c->executeBatch(read.get(), {});
    EXPECT_FALSE(none->isSuccess());
    EXPECT_TRUE(contains(none->getErrorMessage(), "at least one parameter set")) << none->getErrorMessage();
}
