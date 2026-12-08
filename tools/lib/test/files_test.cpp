#include <gtest/gtest.h>

#include <unistd.h>

#include "e2e_file.h"
#include "kuzu_test_file.h"
#include "process.h"
#include "ref_corpus.h"

using namespace creekdb;
using namespace creekdb::check;

namespace {

std::string tempFile(const std::string& content, const std::string& suffix) {
    std::string dir = "/tmp/creekdb_check_test_" + std::to_string(getpid());
    makeDirectories(dir);
    std::string path = uniquePath(dir, "f", suffix);
    writeFile(path, content);
    return path;
}

} // namespace

TEST(KuzuTestFile, Basic) {
    std::string path = tempFile(R"(-DATASET CSV tinysnb

--

-DEFINE_STATEMENT_BLOCK B [
-STATEMENT CREATE (:person {ID: 100})
---- ok
]

-CASE First
-LOG Count
-STATEMENT MATCH (a:person)
           RETURN COUNT(*)
---- 1
8

-STATEMENT MATCH (a:person) RETURN a.ID ORDER BY a.ID LIMIT 2
-PARALLELISM 2
-CHECK_ORDER
---- 2
0
-2

-INSERT_STATEMENT_BLOCK B
-RELOADDB
-STATEMENT MATCH (x:nope) RETURN x
---- error
Binder exception: Table nope does not exist.

-CASE Second
-SKIP
-STATEMENT RETURN 1
---- 1
1
)", ".test");
    KuzuTestFile f = parseKuzuTestFile(path);
    EXPECT_EQ(f.dataset, "tinysnb");
    EXPECT_EQ(f.datasetFormat, "CSV");
    ASSERT_EQ(f.cases.size(), 2u);
    const auto& c = f.cases[0];
    EXPECT_EQ(c.name, "First");
    ASSERT_EQ(c.steps.size(), 5u);
    EXPECT_EQ(c.steps[0].text, "MATCH (a:person)\n           RETURN COUNT(*)");
    EXPECT_EQ(c.steps[0].name, "Count");
    EXPECT_EQ(c.steps[0].expect, KuzuStep::Expect::ROWS);
    EXPECT_EQ(c.steps[0].expected, (std::vector<std::string>{"8"}));
    EXPECT_TRUE(c.steps[1].checkOrder);
    EXPECT_EQ(c.steps[1].expected, (std::vector<std::string>{"0", "-2"}));
    EXPECT_EQ(c.steps[2].text, "CREATE (:person {ID: 100})");
    EXPECT_EQ(c.steps[3].kind, KuzuStep::Kind::RELOAD);
    EXPECT_EQ(c.steps[4].expect, KuzuStep::Expect::ERROR);
    EXPECT_EQ(c.steps[4].expected.size(), 1u);
    EXPECT_TRUE(c.skip.empty());
    EXPECT_EQ(f.cases[1].skip, "-SKIP");
}

TEST(KuzuTestFile, CorpusParses) {
    // Every file of the real corpus parses and yields statements.
    std::string root = creekdb::refcorpus::ladybugRoot();
    std::string path = root + "/test/test_files/match/two_hop.test";
    if (!fileExists(path)) {
        GTEST_SKIP() << "no ladybug checkout";
    }
    KuzuTestFile f = parseKuzuTestFile(path);
    EXPECT_EQ(f.dataset, "tinysnb");
    ASSERT_FALSE(f.cases.empty());
    EXPECT_GT(f.cases[0].steps.size(), 5u);
    for (const auto& s : f.cases[0].steps) {
        EXPECT_EQ(s.expect, KuzuStep::Expect::ROWS) << s.text;
        EXPECT_EQ(static_cast<long>(s.expected.size()), s.expectedCount) << s.text;
    }
}

TEST(E2EFile, Format) {
    std::string path = tempFile(R"(# comment
dataset demo
setup
CREATE NODE TABLE T(id INT64, PRIMARY KEY(id));
end

case one
statement ok
CREATE (:T {id: 1})

statement error BINDER
MATCH (x:Nope) RETURN x

param a = 1
param s = 'it\'s'
query ordered tol=1e-3 repeat=3
MATCH (t:T) WHERE t.id = $a
RETURN t.id
----
1

case two
batch
params a=1, b=[1, 2]
params a=2, b=null
MATCH (t:T) WHERE t.id = $a RETURN t.id
----
0|1

reload
query
RETURN 1
)", ".e2e");
    E2EFile f = parseE2EFile(path, "/data", "/lb");
    EXPECT_EQ(f.datasetDirs, (std::vector<std::string>{"/data/demo"}));
    EXPECT_EQ(f.setup.size(), 1u);
    ASSERT_EQ(f.cases.size(), 2u);
    const auto& one = f.cases[0];
    ASSERT_EQ(one.steps.size(), 3u);
    EXPECT_EQ(one.steps[0].kind, E2EStep::Kind::STATEMENT);
    EXPECT_FALSE(one.steps[0].expectError);
    EXPECT_TRUE(one.steps[1].expectError);
    EXPECT_EQ(one.steps[1].errorKind, "BINDER");
    const auto& q = one.steps[2];
    EXPECT_EQ(q.kind, E2EStep::Kind::QUERY);
    EXPECT_TRUE(q.ordered);
    EXPECT_EQ(q.repeat, 3);
    EXPECT_DOUBLE_EQ(q.tolerance.absolute, 1e-3);
    EXPECT_EQ(q.text, "MATCH (t:T) WHERE t.id = $a\nRETURN t.id");
    EXPECT_EQ(q.parameters.at("a").get<int64_t>(), 1);
    EXPECT_EQ(q.expected, (std::vector<std::string>{"1"}));
    const auto& two = f.cases[1];
    EXPECT_TRUE(two.needsDisk);
    ASSERT_EQ(two.steps.size(), 3u);
    EXPECT_EQ(two.steps[0].kind, E2EStep::Kind::BATCH);
    ASSERT_EQ(two.steps[0].parameterSets.size(), 2u);
    EXPECT_EQ(two.steps[0].parameterSets[0].at("b").children().size(), 2u);
    EXPECT_TRUE(two.steps[0].parameterSets[1].at("b").isNull());
    EXPECT_EQ(two.steps[1].kind, E2EStep::Kind::RELOAD);
}

TEST(E2EFile, Literals) {
    EXPECT_EQ(parseLiteral("-2.5").get<double>(), -2.5);
    EXPECT_EQ(parseLiteral("'a\\'b'").str(), "a'b");
    EXPECT_EQ(parseLiteral("date('1970-01-03')").get<int32_t>(), 2);
    EXPECT_EQ(parseLiteral("timestamp('1970-01-01 00:00:01')").get<int64_t>(), 1'000'000);
    EXPECT_EQ(parseLiteral("[1, 2, 3]").children().size(), 3u);
    EXPECT_THROW(parseLiteral("1 2"), std::runtime_error);
}
