#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

#include <vector>

#include "common/issue_ledger.h"

using namespace creekdb;

TEST(IssueLedgerTest, WritesOneJsonLinePerIssueWithQueryScope) {
    const std::string path = "/tmp/creekdb_ledger_test_" + std::to_string(getpid()) + ".jsonl";
    const char* saved = std::getenv("CREEKDB_ISSUE_LEDGER");
    const std::string savedPath = saved ? saved : "";
    setenv("CREEKDB_ISSUE_LEDGER", path.c_str(), 1);
    std::remove(path.c_str());
    {
        ledger::QueryScope scope("MATCH (n) WHERE n.s =~ \"a\\\\d\"\nRETURN n", "{\"x\": 1}",
            "/db/x");
        ledger::cpuFallback("regexp (expr.cu:10)", "no GPU kernel", {{"rows", "42"}});
    }
    ledger::record({ledger::IssueKind::CARDINALITY_ERROR, "Extend#2", "estimate 10, actual 500",
        "MATCH (a)-[]->(b) RETURN b", "", "tinysnb", {{"estimated", "10"}, {"actual", "500"}}});
    if (saved) {
        setenv("CREEKDB_ISSUE_LEDGER", savedPath.c_str(), 1);
    } else {
        unsetenv("CREEKDB_ISSUE_LEDGER");
    }
    std::ifstream in(path);
    std::string first, second, third;
    std::getline(in, first);
    std::getline(in, second);
    EXPECT_FALSE(std::getline(in, third));
    std::remove(path.c_str());
    EXPECT_NE(first.find("\"kind\":\"cpu_fallback\""), std::string::npos) << first;
    EXPECT_NE(first.find(R"("query":"MATCH (n) WHERE n.s =~ \"a\\\\d\"\nRETURN n")"),
        std::string::npos)
        << first;
    EXPECT_NE(first.find("\"data\":\"/db/x\""), std::string::npos) << first;
    EXPECT_NE(first.find("\"detail\":{\"rows\":\"42\"}"), std::string::npos) << first;
    EXPECT_NE(first.find("\"source\":\"IssueLedgerTest.WritesOneJsonLinePerIssueWithQueryScope\""),
        std::string::npos)
        << first;
    EXPECT_NE(second.find("\"kind\":\"cardinality_error\""), std::string::npos) << second;
    EXPECT_NE(second.find("\"query\":\"MATCH (a)-[]->(b) RETURN b\""), std::string::npos);
}

namespace {
// A private ledger for one test.
class LedgerFile {
public:
    LedgerFile() : path_("/tmp/creekdb_ledger_limits_" + std::to_string(getpid()) + ".jsonl") {
        const char* saved = std::getenv("CREEKDB_ISSUE_LEDGER");
        saved_ = saved ? saved : "";
        hadSaved_ = saved != nullptr;
        setenv("CREEKDB_ISSUE_LEDGER", path_.c_str(), 1);
        remove();
    }
    ~LedgerFile() {
        if (hadSaved_) {
            setenv("CREEKDB_ISSUE_LEDGER", saved_.c_str(), 1);
        } else {
            unsetenv("CREEKDB_ISSUE_LEDGER");
        }
        unsetenv("CREEKDB_LEDGER_MAX_MB");
        remove();
    }
    void remove() {
        std::remove(path_.c_str());
        std::remove((path_ + ".seen").c_str());
    }
    std::vector<std::string> lines() const {
        std::ifstream in(path_);
        std::vector<std::string> out;
        for (std::string line; std::getline(in, line);) {
            out.push_back(line);
        }
        return out;
    }

private:
    std::string path_, saved_;
    bool hadSaved_ = false;
};

ledger::Issue cardinality(const std::string& where, const std::string& query) {
    return {ledger::IssueKind::CARDINALITY_ERROR, where, "estimate 10, actual 50000", query, "", "", {}};
}

ledger::Issue mismatch(const std::string& query) {
    return {ledger::IssueKind::RESULT_MISMATCH, "a.test:1", "differ", query, "", "", {}};
}
} // namespace

TEST(IssueLedgerTest, OneEntryPerIssue) {
    LedgerFile file;
    // Same shape: other parameters, other operator number, other source line.
    ledger::record(cardinality("Extend#2 (extend.cpp:10)", "MATCH (a {id: 1, s: 'x'}) RETURN a"));
    ledger::record(cardinality("Extend#3 (extend.cpp:11)", "MATCH (a {id: 22, s: 'yy'}) RETURN a"));
    EXPECT_EQ(file.lines().size(), 1u);
    // Another shape, or another kind, is another issue. Mismatches count per statement.
    ledger::record(cardinality("Extend#2 (extend.cpp:10)", "MATCH (b) RETURN b"));
    ledger::record(mismatch("RETURN 1"));
    ledger::record(mismatch("RETURN 2"));
    ledger::record(mismatch("RETURN 2"));
    EXPECT_EQ(file.lines().size(), 4u);
    // Emptying the ledger starts over.
    std::remove((std::string("/tmp/creekdb_ledger_limits_") + std::to_string(getpid()) + ".jsonl").c_str());
    ledger::record(mismatch("RETURN 2"));
    EXPECT_EQ(file.lines().size(), 1u);
}

TEST(IssueLedgerTest, LongFieldsAreCut) {
    LedgerFile file;
    ledger::record({ledger::IssueKind::GPU_SLOWER, "x", "slow", std::string(100000, 'q'), "", "",
        {{"plan", std::string(100000, 'p')}}});
    auto lines = file.lines();
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_LT(lines[0].size(), 8000u);
    EXPECT_NE(lines[0].find("bytes cut]"), std::string::npos);
}

TEST(IssueLedgerTest, StopsGrowingAtTheLimit) {
    LedgerFile file;
    ledger::record({ledger::IssueKind::GPU_SLOWER, "x", "slow", "RETURN 1", "", "", {}});
    ASSERT_EQ(file.lines().size(), 1u);
    setenv("CREEKDB_LEDGER_MAX_MB", "0", 1); // the file is already past 0 MB
    ledger::record({ledger::IssueKind::GPU_SLOWER, "y", "slow", "RETURN 2", "", "", {}});
    EXPECT_EQ(file.lines().size(), 1u);
}
