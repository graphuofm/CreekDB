// CY-97: primary keys of several columns through COPY, the key index and what is on disk. Answers by hand.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include <unistd.h>

#include "db_util.h"

using namespace creekdb;
using namespace creekdb::qtest;
namespace fs = std::filesystem;

namespace {

class CompositeKeyTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() / ("creekdb_composite_" + std::to_string(getpid()) + "_" +
                                               ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }
    std::string file(const std::string& name, const std::string& text) {
        const auto path = (dir_ / name).string();
        std::ofstream(path) << text;
        return path;
    }
    static void run(Connection& c, const std::string& text) {
        auto r = c.query(text);
        ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    }
    static std::string error(Connection& c, const std::string& text) {
        auto r = c.query(text);
        return r->isSuccess() ? "" : r->getErrorMessage();
    }
    static std::string rows(Connection& c, const std::string& text) {
        auto r = c.query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        std::string out;
        if (r->isSuccess()) {
            for (const auto& row : resultRows(*r)) {
                out += (out.empty() ? "" : "\n") + row;
            }
        }
        return out;
    }
    // Flight(code, no, day) -[Hop]-> Flight, Plain(id) -[Uses]-> Flight, from files.
    void load(Connection& c) {
        run(c, "CREATE NODE TABLE Flight(code STRING, no INT64, day DATE, seats INT64, PRIMARY KEY(code, no, day))");
        run(c, "CREATE NODE TABLE Plain(id INT64 PRIMARY KEY, s STRING)");
        run(c, "CREATE REL TABLE Hop(FROM Flight TO Flight, w INT64)");
        run(c, "CREATE REL TABLE Uses(FROM Plain TO Flight, FROM Flight TO Plain, n INT64)");
        run(c, "CREATE (:Plain {id: 7, s: 'x'})");
        run(c, "COPY Flight FROM '" + file("flight.csv", "AA,1,2026-01-01,100\nAA,2,2026-01-01,200\nBB,1,2026-01-01,300\nAA,1,2026-01-02,400\n") + "'");
        run(c, "COPY Hop FROM '" + file("hop.csv", "AA,1,2026-01-01,AA,2,2026-01-01,5\nAA,2,2026-01-01,BB,1,2026-01-01,6\n") + "'");
        run(c, "COPY Uses FROM '" + file("uses.csv", "7,AA,1,2026-01-02,8\n") + "' (from='Plain', to='Flight')");
        run(c, "COPY Uses FROM '" + file("uses2.csv", "BB,1,2026-01-01,7,9\n") + "' (from='Flight', to='Plain')");
    }
    static void expectLoaded(Connection& c) {
        EXPECT_EQ(rows(c, "MATCH (f:Flight) RETURN f.code, f.no, f.day, f.seats ORDER BY f.seats"),
            "AA|1|2026-01-01|100\nAA|2|2026-01-01|200\nBB|1|2026-01-01|300\nAA|1|2026-01-02|400");
        EXPECT_EQ(rows(c, "MATCH (a:Flight)-[h:Hop]->(b:Flight) RETURN a.no, b.code, h.w ORDER BY h.w"), "1|AA|5\n2|BB|6");
        EXPECT_EQ(rows(c, "MATCH (p:Plain)-[u:Uses]->(f:Flight) RETURN p.id, f.seats, u.n"), "7|400|8");
        EXPECT_EQ(rows(c, "MATCH (f:Flight)-[u:Uses]->(p:Plain) RETURN f.code, p.id, u.n"), "BB|7|9");
    }
    fs::path dir_;
};

TEST_F(CompositeKeyTest, CopyNodesAndRelsWithSeveralKeyColumnsPerEnd) {
    Database db(":memory:", testConfig());
    Connection c(&db);
    load(c);
    expectLoaded(c);
    EXPECT_NE(error(c, "COPY Hop FROM '" + file("bad.csv", "AA,9,2026-01-01,AA,2,2026-01-01,5\n") + "'").find("(AA, 9, 2026-01-01)"), std::string::npos);
    EXPECT_NE(error(c, "COPY Flight FROM '" + file("dup.csv", "AA,1,2026-01-01,500\n") + "'").find("duplicated primary key value (AA, 1, 2026-01-01)"), std::string::npos);
    EXPECT_NE(error(c, "COPY Flight FROM '" + file("null.csv", "CC,,2026-01-01,600\n") + "'").find("non-null"), std::string::npos);
    // IGNORE_ERRORS skips what the key forbids, and says so.
    run(c, "COPY Flight FROM '" + file("mixed.csv", "AA,1,2026-01-01,500\nCC,,2026-01-01,600\nDD,3,2026-01-01,800\nDD,3,2026-01-01,801\n") + "' (IGNORE_ERRORS=true)");
    EXPECT_EQ(rows(c, "MATCH (f:Flight) WHERE f.code IN ['CC', 'DD'] RETURN f.no, f.seats"), "3|800");
    EXPECT_EQ(rows(c, "CALL SHOW_WARNINGS() RETURN count(*)"), "3");
    run(c, "COPY Hop FROM '" + file("badrel.csv", "AA,9,2026-01-01,AA,2,2026-01-01,1\nAA,1,2026-01-02,AA,2,2026-01-01,2\n") + "' (IGNORE_ERRORS=true)");
    EXPECT_EQ(rows(c, "MATCH (a:Flight)-[h:Hop]->(b:Flight) WHERE h.w < 3 RETURN a.seats, h.w"), "400|2");
    // From a query and into a new rel table.
    run(c, "COPY Hop FROM (MATCH (a:Flight {seats: 100}), (b:Flight {seats: 300}) RETURN a.code, a.no, a.day, b.code, b.no, b.day, 42 AS w)");
    EXPECT_EQ(rows(c, "MATCH (a:Flight)-[h:Hop]->(b:Flight) WHERE h.w = 42 RETURN a.seats, b.seats"), "100|300");
    run(c, "CREATE REL TABLE Copied(FROM Flight TO Flight) AS MATCH (a:Flight {seats: 100}), (b:Flight {seats: 300}) RETURN a.code, a.no, a.day, b.code, b.no, b.day, 3 AS w");
    EXPECT_EQ(rows(c, "MATCH (a:Flight)-[h:Copied]->(b:Flight) RETURN a.seats, b.seats, h.w"), "100|300|3");
}

TEST_F(CompositeKeyTest, TheKeyIndexSurvivesLogCheckpointAndReopen) {
    const auto path = (dir_ / "db").string();
    {
        Database db(path, testConfig());
        Connection c(&db);
        load(c);
        expectLoaded(c);
        run(c, "CALL force_checkpoint_on_close = false");
        run(c, "CALL auto_checkpoint = false");
    }
    {
        // From the log.
        Database db(path, testConfig());
        Connection c(&db);
        expectLoaded(c);
        EXPECT_NE(error(c, "CREATE (:Flight {code: 'AA', no: 1, day: date('2026-01-01'), seats: 0})").find("duplicated"), std::string::npos);
        run(c, "CHECKPOINT");
    }
    {
        // From the data files, the key index from its pages.
        Database db(path, testConfig());
        Connection c(&db);
        expectLoaded(c);
        EXPECT_NE(error(c, "CREATE (:Flight {code: 'AA', no: 1, day: date('2026-01-01'), seats: 0})").find("duplicated"), std::string::npos);
        run(c, "CREATE (:Flight {code: 'AA', no: 3, day: date('2026-01-01'), seats: 1})");
        run(c, "MATCH (f:Flight {code: 'AA', no: 3}) DELETE f");
        run(c, "CREATE (:Flight {code: 'AA', no: 3, day: date('2026-01-01'), seats: 2})");
        run(c, "COPY Hop FROM '" + file("hop3.csv", "AA,3,2026-01-01,AA,1,2026-01-02,7\n") + "'");
        EXPECT_EQ(rows(c, "MATCH (a:Flight {seats: 2})-[h:Hop]->(b:Flight) RETURN b.seats, h.w"), "400|7");
    }
}

TEST_F(CompositeKeyTest, ExportAndImportKeepTheKey) {
    const auto exported = (dir_ / "export").string();
    {
        Database db(":memory:", testConfig());
        Connection c(&db);
        load(c);
        run(c, "EXPORT DATABASE '" + exported + "' (FORMAT = 'csv')");
    }
    Database db(":memory:", testConfig());
    Connection c(&db);
    run(c, "IMPORT DATABASE '" + exported + "'");
    expectLoaded(c);
    EXPECT_NE(error(c, "CREATE (:Flight {code: 'AA', no: 1, day: date('2026-01-01')})").find("duplicated"), std::string::npos);
    EXPECT_EQ(rows(c, "CALL TABLE_INFO('Flight') WHERE `primary key` RETURN name"), "code\nno\nday");
}

} // namespace
