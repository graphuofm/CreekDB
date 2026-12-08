// RL-01..RL-03 beyond test/e2e/cases/subquery.e2e: how the forms are planned, and results larger than
// the device limit: 192 MiB for a table of 216 MB (ctest runs each test in its own process; the device
// limit is per process, so the table is written by a child process at 1 GiB).
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <string>

#include "db_util.h"
#include "parser/parser.h"
#include "parser/printer.h"

using namespace creekdb;
namespace fs = std::filesystem;

namespace {

// Big(id, v, k): v = id, k = id % 1000.
constexpr int64_t N = 9000000;

int64_t occurrences(const std::string& text, const std::string& what) {
    int64_t n = 0;
    for (auto at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) {
        n++;
    }
    return n;
}

class SubqueryTest : public ::testing::Test {
protected:
    void SetUp() override {
        open(":memory:");
    }
    void TearDown() override {
        conn.reset();
        db.reset();
        if (!directory.empty()) {
            fs::remove_all(directory);
        }
    }
    void open(const std::string& path) {
        conn.reset();
        db.reset();
        auto config = qtest::testConfig();
        config.gpuMemoryLimit = uint64_t{192} << 20;
        if (const char* bytes = std::getenv("CREEKDB_TEST_GPU_MEMORY")) {
            config.gpuMemoryLimit = std::strtoull(bytes, nullptr, 10);
        }
        db = std::make_unique<Database>(path, config);
        conn = std::make_unique<Connection>(db.get());
    }

    std::vector<std::string> rows(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        return r->isSuccess() ? qtest::resultRows(*r) : std::vector<std::string>{};
    }
    std::string planOf(const std::string& text) {
        std::string plan;
        for (const auto& row : rows("EXPLAIN " + text)) {
            plan += row + "\n";
        }
        return plan;
    }
    std::string one(const std::string& text) {
        auto r = rows(text);
        EXPECT_EQ(r.size(), 1u) << text;
        return r.empty() ? "" : r[0];
    }
    void smallTables() {
        rows("CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
        rows("CREATE NODE TABLE S(id INT64, v INT64, PRIMARY KEY(id))");
        rows("CREATE (:T {id: 1, v: 10}), (:T {id: 2, v: 20})");
        rows("CREATE (:S {id: 1, v: 10}), (:S {id: 2, v: 30})");
    }
    void bigTable() {
        directory = (fs::temp_directory_path() / ("creekdb_subquery_" + std::to_string(getpid()))).string();
        fs::remove_all(directory);
        fs::create_directories(directory);
        const auto path = (fs::path(directory) / "db").string();
        setenv("CREEKDB_SUBQUERY_DB", path.c_str(), 1);
        const auto self = fs::read_symlink("/proc/self/exe").string();
        ASSERT_EQ(std::system((self + " --gtest_also_run_disabled_tests "
                                      "--gtest_filter=SubqueryLoad.DISABLED_Big").c_str()), 0);
        open(path);
    }

    std::string directory;
    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

} // namespace

// Runs in the child process of bigTable.
TEST(SubqueryLoad, DISABLED_Big) {
    Database db(std::getenv("CREEKDB_SUBQUERY_DB"), qtest::testConfig());
    Connection conn(&db);
    auto run = [&](const std::string& text) {
        auto r = conn.query(text);
        ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    };
    run("CREATE NODE TABLE Big(id INT64, v INT64, k INT64, PRIMARY KEY(id))");
    run("COPY Big FROM (UNWIND range(0, " + std::to_string(N - 1) + ") AS i RETURN i AS a, i AS b, i % 1000 AS c)");
    run("CHECKPOINT");
}

// RL-02: a semi or anti join, no lists; three-valued logic needs a mark only outside WHERE.
TEST_F(SubqueryTest, InIsAJoinNotAList) {
    smallTables();
    auto semi = planOf("UNWIND [1] AS u MATCH (t:T) WHERE t.v IN COLLECT { MATCH (s:S) RETURN s.v } RETURN t.id");
    EXPECT_NE(semi.find("SEMI"), std::string::npos) << semi;
    EXPECT_EQ(semi.find("COLLECT"), std::string::npos) << semi;
    auto anti = planOf("MATCH (t:T) WHERE NOT t.v IN COLLECT { MATCH (s:S) RETURN s.v } RETURN t.id");
    EXPECT_NE(anti.find("ANTI"), std::string::npos) << anti;
    EXPECT_EQ(anti.find("COLLECT"), std::string::npos) << anti;
    auto mark = planOf("MATCH (t:T) RETURN t.v IN COLLECT { MATCH (s:S) RETURN s.v }");
    EXPECT_NE(mark.find("MARK"), std::string::npos) << mark;
    EXPECT_EQ(mark.find("COLLECT"), std::string::npos) << mark;
    // A first MATCH without rels starts from the distinct values and can use the primary key.
    auto input = planOf("MATCH (t:T) WHERE t.id IN COLLECT { MATCH (s:S) RETURN s.id } RETURN t.v");
    EXPECT_NE(input.find("PrimaryKeyLookup"), std::string::npos) << input;
}

// RL-01: a correlated body runs on the distinct outer values, once, joined back.
TEST_F(SubqueryTest, ValueIsDecorrelated) {
    smallTables();
    auto plan = planOf("MATCH (t:T) RETURN VALUE { MATCH (s:S) WHERE s.v = t.v RETURN count(*) }");
    EXPECT_NE(plan.find("LEFT"), std::string::npos) << plan;
    EXPECT_NE(plan.find("Distinct"), std::string::npos) << plan;
    EXPECT_NE(plan.find("keys: t._ID"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("CrossProduct"), std::string::npos) << plan;
    // Known to give one row per outer value: no check. Not known: a check.
    EXPECT_EQ(plan.find("SingleRowCheck"), std::string::npos) << plan;
    auto check = planOf("MATCH (t:T) RETURN VALUE { MATCH (s:S) WHERE s.v = t.v RETURN s.id }");
    EXPECT_NE(check.find("SingleRowCheck"), std::string::npos) << check;
    // Uncorrelated: once, for all rows.
    auto once = planOf("MATCH (t:T) WHERE t.v > VALUE { MATCH (s:S) RETURN avg(s.v) } RETURN t.id");
    EXPECT_NE(once.find("CrossProduct"), std::string::npos) << once;
    EXPECT_EQ(once.find("Distinct"), std::string::npos) << once;
}

// RL-03: one plan and one computation however many reads.
TEST_F(SubqueryTest, CteRunsOnce) {
    smallTables();
    const std::string query =
        "WITH c AS { MATCH (s:S) RETURN s.id AS id, sum(s.v) AS total } "
        "LOAD FROM c WITH id AS first, total AS t LOAD FROM c WHERE id = first "
        "RETURN first, VALUE { LOAD FROM c RETURN max(total) } AS top ORDER BY first";
    EXPECT_EQ(occurrences(planOf(query), "SUM("), 1);
    EXPECT_EQ(rows(query), (std::vector<std::string>{"1|30", "2|30"}));
    std::string profile;
    for (const auto& row : rows("PROFILE " + query)) {
        profile += row + "\n";
    }
    EXPECT_EQ(occurrences(profile, "SUM("), 1) << profile;
    EXPECT_NE(profile.find("rows=2"), std::string::npos) << profile;
    // A second execution on the same connection starts over.
    EXPECT_EQ(rows(query), (std::vector<std::string>{"1|30", "2|30"}));
}

TEST(SubqueryPrinter, WritesTheFormsBack) {
    for (const std::string text :
        {"RETURN VALUE { MATCH (s:S) RETURN s.v } AS x", "RETURN COLLECT { MATCH (s:S) RETURN s.v } AS x",
            "RETURN x IN COLLECT { MATCH (s:S) RETURN s.v UNION ALL RETURN 1 } AS x",
            "WITH a AS { RETURN 1 AS x }, b AS { LOAD FROM a RETURN x } LOAD FROM b RETURN x"}) {
        auto parsed = parser::parse(text);
        ASSERT_EQ(parsed.size(), 1u);
        auto printed = parser::toString(*parsed[0]);
        auto again = parser::parse(printed);
        ASSERT_EQ(again.size(), 1u) << printed;
        EXPECT_EQ(parser::toString(*again[0]), printed) << text;
        EXPECT_NE(printed.find(text.substr(0, 4)), std::string::npos) << printed;
    }
}

TEST_F(SubqueryTest, LargeInSetFitsThroughHostMemory) {
    bigTable();
    const std::string half = std::to_string(N / 2);
    const std::string evens = "COLLECT { MATCH (b:Big) WHERE b.v % 2 = 0 RETURN b.v }";
    EXPECT_EQ(one("MATCH (a:Big) WHERE a.v IN " + evens + " RETURN count(*)"), half);
    EXPECT_EQ(one("MATCH (a:Big) WHERE NOT a.v IN " + evens + " RETURN count(*)"), half);
    EXPECT_EQ(rows("MATCH (a:Big) WITH a.v IN " + evens + " AS m RETURN m, count(*) ORDER BY m"),
        (std::vector<std::string>{"false|" + half, "true|" + half}));
    // A set bigger than a blocking operator may hold: the join goes through host memory.
    std::string profile;
    for (const auto& row : rows("PROFILE MATCH (a:Big) WHERE NOT a.v IN COLLECT { MATCH (b:Big) RETURN b.v } RETURN count(*)")) {
        profile += row + "\n";
    }
    EXPECT_NE(profile.find("spilled"), std::string::npos) << profile;
    EXPECT_NE(profile.find("rows=0"), std::string::npos) << profile;
    // The whole table, correlated on every row of it.
    EXPECT_EQ(one("MATCH (a:Big) WHERE a.v IN COLLECT { MATCH (b:Big) WHERE b.k = a.k AND b.v = a.v RETURN b.v } "
                  "RETURN count(*)"),
        std::to_string(N));
}

TEST_F(SubqueryTest, LargeValueFitsThroughHostMemory) {
    bigTable();
    // One row per outer row, every one of them distinct: the domain is the whole table.
    EXPECT_EQ(one("MATCH (a:Big) RETURN sum(VALUE { MATCH (b:Big) WHERE b.v = a.v + 1 RETURN b.v })"),
        std::to_string(N * (N - 1) / 2));
    // 2000 outer values, N / 1000 rows each.
    EXPECT_EQ(one("MATCH (a:Big) WHERE a.v < 2000 RETURN sum(VALUE { MATCH (b:Big) WHERE b.k = a.k RETURN count(*) })"),
        std::to_string(2000 * N / 1000));
    // LIMIT per outer value over a sort that goes through host memory: the largest v of each k.
    EXPECT_EQ(one("MATCH (a:Big) WHERE a.v < 2000 "
                  "RETURN sum(VALUE { MATCH (b:Big) WHERE b.k = a.k RETURN b.v ORDER BY b.v DESC LIMIT 1 })"),
        std::to_string(2 * (1000 * (N - 1000) + 499500)));
    // A list keeps the body's order across chunks.
    EXPECT_EQ(one("WITH COLLECT { MATCH (b:Big) WHERE b.v < 1000000 RETURN b.v ORDER BY b.v DESC } AS l "
                  "RETURN size(l), list_element(l, 1), list_element(l, 1000000)"),
        "1000000|999999|0");
}

TEST_F(SubqueryTest, LargeCteFitsThroughHostMemory) {
    bigTable();
    const std::string total = std::to_string(N * (N - 1) / 2);
    const std::string cte = "WITH c AS { MATCH (b:Big) RETURN b.v AS v, b.k AS k } ";
    EXPECT_EQ(one(cte + "LOAD FROM c WITH count(*) AS n, sum(v) AS s LOAD FROM c RETURN n, s, count(*), sum(v)"),
        std::to_string(N) + "|" + total + "|" + std::to_string(N) + "|" + total);
    EXPECT_EQ(one(cte + "LOAD FROM c WITH v AS first LOAD FROM c WHERE v = first RETURN count(*)"), std::to_string(N));
    EXPECT_EQ(one(cte + "MATCH (a:Big) WHERE a.v IN COLLECT { LOAD FROM c WHERE k = 0 RETURN v } RETURN count(*)"),
        std::to_string(N / 1000));
}

// Not about subqueries, but what correlated ones run on: a read of more columns than fit, in equal pieces.
// Every piece asks room of the same size, and each is a new allocation (the handler in memory_governor.cpp
// used to count them as retries of one, and failed the eighth).
TEST_F(SubqueryTest, GatherOfMoreThanTheLimitInEqualPieces) {
    bigTable();
    EXPECT_EQ(one("MATCH (a:Big) WHERE a.id >= 0 RETURN sum(a.k) > 0, sum(a.v)"),
        "true|" + std::to_string(N * (N - 1) / 2));
}
