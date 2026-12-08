#include <gtest/gtest.h>

#include <unistd.h>

#include "kuzu_shell.h"
#include "process.h"
#include "ref_corpus.h"

using namespace creekdb::check;

TEST(KuzuShell, ShellLine) {
    EXPECT_EQ(KuzuShell::toShellLine("MATCH (a)\n  RETURN a;;  "), "MATCH (a)   RETURN a;");
    EXPECT_EQ(KuzuShell::toShellLine("RETURN 'a\nb'"), "RETURN 'a\nb';");
}

TEST(KuzuShell, Csv) {
    auto r = parseCsv("a,b\n1,\"x,\"\"y\"\"\"\n\"multi\nline\",\n");
    ASSERT_EQ(r.size(), 3u);
    EXPECT_EQ(r[1][1], "x,\"y\"");
    EXPECT_EQ(r[2][0], "multi\nline");
    EXPECT_EQ(r[2][1], "");
}

TEST(KuzuShell, ParseOutput) {
    std::string out = "Opening the database under in-memory mode.\n"
                      "__creekdbmark0\n0\n(1 tuple)\n(1 column)\nTime: 0.1ms (compiling), 0.1ms (executing)\n"
                      "x,s\n1,\"\"\n2,\"a,b\"\n(2 tuples)\n(2 columns)\nTime: 1.50ms (compiling), 2.25ms (executing)\n"
                      "__creekdbmark1\n0\n(1 tuple)\n(1 column)\nTime: 0.1ms (compiling), 0.1ms (executing)\n"
                      "Error: Binder exception: Table Nope does not exist.\n"
                      "__creekdbmark2\n0\n(1 tuple)\n(1 column)\nTime: 0.1ms (compiling), 0.1ms (executing)\n";
    ShellRun run = KuzuShell::parseOutput(out, 2);
    EXPECT_TRUE(run.problem.empty()) << run.problem;
    ASSERT_EQ(run.results.size(), 2u);
    EXPECT_TRUE(run.results[0].ok);
    EXPECT_EQ(run.results[0].columns, (std::vector<std::string>{"x", "s"}));
    ASSERT_EQ(run.results[0].rows.size(), 2u);
    EXPECT_EQ(run.results[0].rows[1][1].text, "a,b");
    EXPECT_DOUBLE_EQ(run.results[0].executeMs, 2.25);
    EXPECT_FALSE(run.results[1].ok);
    EXPECT_EQ(run.results[1].errorKind, "Binder");
}

// Against the real reference shell, when it is there.
TEST(KuzuShell, RealShell) {
    std::string binary = creekdb::refcorpus::kuzuShell();
    if (!fileExists(binary)) {
        GTEST_SKIP() << "no reference shell at " << binary;
    }
    std::string dir = "/tmp/creekdb_check_shell_" + std::to_string(getpid());
    KuzuShell shell(binary, dir);
    ShellRun run = shell.run("",
        {"CREATE NODE TABLE U(name STRING, age INT64, PRIMARY KEY(name))",
            "CREATE (:U {name: 'a', age: 1}), (:U {name: 'b,c', age: 2})",
            "MATCH (u:U) RETURN u.name, u.age, u ORDER BY u.age", "RETURN 1/0",
            "RETURN 'x\ny' AS s"},
        60);
    removeAll(dir);
    ASSERT_TRUE(run.problem.empty()) << run.problem << "\n" << run.rawOutput;
    ASSERT_EQ(run.results.size(), 5u);
    const auto& r = run.results[2];
    ASSERT_TRUE(r.ok);
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[1][0].text, "b,c");
    EXPECT_EQ(r.rows[1][2].kind, creekdb::check::Cell::Kind::NODE);
    EXPECT_FALSE(run.results[3].ok);
    EXPECT_EQ(run.results[4].rows.at(0).at(0).text, "x\ny");
}
