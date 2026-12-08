// The shell against a real (in-memory) database.
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <sstream>

#include "creekdb/creekdb.h"
#include "shell.h"

namespace creekdb::shell {
namespace {

class ShellTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        database_ = new Database("", config);
    }
    static void TearDownTestSuite() {
        delete database_;
        database_ = nullptr;
    }

    // A fresh shell writing to out_ / err_.
    Shell& shell(OutputMode mode = OutputMode::BOX, uint64_t maxRows = 0) {
        ShellSettings settings;
        settings.print.mode = mode;
        settings.print.maxRows = maxRows;
        settings.databaseName = "test";
        out_.str("");
        err_.str("");
        shell_ = std::make_unique<Shell>(*database_, out_, err_, settings);
        return *shell_;
    }

    static Database* database_;
    std::ostringstream out_;
    std::ostringstream err_;
    std::unique_ptr<Shell> shell_;
};

Database* ShellTest::database_ = nullptr;

TEST_F(ShellTest, ScriptWithStatementsAndCommands) {
    Shell& s = shell(OutputMode::CSV);
    const bool ok = s.runScript(
        "CREATE NODE TABLE City(name STRING PRIMARY KEY, population INT64);\n"
        "CREATE (:City {name: 'Paris', population: 2100000});\n"
        "CREATE (:City {name: 'Lyon',\n"
        "               population: 520000}); // a multi-line statement\n"
        ":mode jsonl\n"
        "MATCH (c:City) RETURN c.name AS name, c.population AS pop ORDER BY pop DESC;\n"
        ":mode csv\n"
        "MATCH (c:City) RETURN count(*) AS n");
    EXPECT_TRUE(ok) << err_.str();
    EXPECT_EQ(err_.str(), "");
    const std::string out = out_.str();
    EXPECT_NE(out.find("{\"name\": \"Paris\", \"pop\": 2100000}\n{\"name\": \"Lyon\", \"pop\": 520000}\n"),
              std::string::npos)
        << out;
    EXPECT_NE(out.find("n\n2\n"), std::string::npos) << out; // last statement without ';'
}

TEST_F(ShellTest, BoxOutputWithTypesAndRowLimit) {
    Shell& s = shell(OutputMode::BOX, 2);
    ASSERT_TRUE(s.runScript("UNWIND [1, 2, 3, 4] AS x RETURN x, x * 10 AS tens;")) << err_.str();
    EXPECT_EQ(out_.str(),
              "┌───────┬───────┐\n"
              "│ x     │ tens  │\n"
              "│ INT64 │ INT64 │\n"
              "├───────┼───────┤\n"
              "│     1 │    10 │\n"
              "│     2 │    20 │\n"
              "│ …     │ …     │\n"
              "└───────┴───────┘\n"
              "(4 rows, 2 columns; 2 more rows not shown)\n");
}

TEST_F(ShellTest, ErrorsGoToStderrAndTheScriptGoesOn) {
    Shell& s = shell(OutputMode::CSV);
    EXPECT_FALSE(s.runScript("RETURN nope;\nMATCH (a RETURN a;\nRETURN 1 AS one;"));
    const std::string err = err_.str();
    EXPECT_NE(err.find("Binder error"), std::string::npos) << err;
    // Parser errors keep their caret snippet.
    EXPECT_NE(err.find("Parser error: line 1:"), std::string::npos) << err;
    EXPECT_NE(err.find("\nMATCH (a RETURN a;\n"), std::string::npos) << err;
    EXPECT_NE(err.find("^"), std::string::npos) << err;
    EXPECT_EQ(out_.str(), "one\n1\n");
}

TEST_F(ShellTest, Commands) {
    Shell& s = shell();
    EXPECT_TRUE(s.runCommand(":help"));
    EXPECT_NE(out_.str().find(":max_rows"), std::string::npos);
    EXPECT_TRUE(s.runCommand(":mode markdown"));
    EXPECT_EQ(s.settings().print.mode, OutputMode::MARKDOWN);
    EXPECT_TRUE(s.runCommand(":MODE"));
    EXPECT_NE(out_.str().find("Output mode: markdown"), std::string::npos);
    EXPECT_FALSE(s.runCommand(":mode xml"));
    EXPECT_TRUE(s.runCommand(":max_rows 7"));
    EXPECT_EQ(s.settings().print.maxRows, 7u);
    EXPECT_FALSE(s.runCommand(":max_rows lots"));
    EXPECT_TRUE(s.runCommand(":max_width 12"));
    EXPECT_EQ(s.settings().print.maxColumnWidth, 12u);
    EXPECT_TRUE(s.runCommand(":timer on"));
    EXPECT_TRUE(s.settings().timer);
    EXPECT_TRUE(s.runCommand(":timer"));
    EXPECT_FALSE(s.settings().timer);
    EXPECT_FALSE(s.runCommand(":frobnicate"));
    EXPECT_NE(err_.str().find("Unknown command :frobnicate"), std::string::npos);
    EXPECT_FALSE(s.quitRequested());
    EXPECT_TRUE(s.runCommand(":quit"));
    EXPECT_TRUE(s.quitRequested());
}

TEST_F(ShellTest, CommandAfterAStatementOnTheSameLine) {
    Shell& s = shell(OutputMode::CSV);
    EXPECT_TRUE(s.runScript("RETURN 1 AS a; :mode jsonl\nRETURN 2 AS b;"));
    EXPECT_EQ(out_.str(), "a\n1\n{\"b\": 2}\n");
}

TEST_F(ShellTest, QuitStopsTheScript) {
    Shell& s = shell(OutputMode::CSV);
    EXPECT_TRUE(s.runScript("RETURN 1 AS a;\n:quit\nRETURN 2 AS b;"));
    EXPECT_EQ(out_.str(), "a\n1\n");
}

TEST_F(ShellTest, TimerAndMarkdown) {
    Shell& s = shell(OutputMode::MARKDOWN);
    ASSERT_TRUE(s.runCommand(":timer on"));
    ASSERT_TRUE(s.runScript("RETURN 1 AS a, 'x|y' AS b;"));
    const std::string out = out_.str();
    EXPECT_NE(out.find("| a | b |\n| ---: | --- |\n| 1 | x\\|y |\n"), std::string::npos) << out;
    EXPECT_NE(out.find("Compiled in "), std::string::npos) << out;
    EXPECT_NE(out.find(" ms, executed in "), std::string::npos) << out;
}

TEST_F(ShellTest, ReadFile) {
    const std::string path = ::testing::TempDir() + "creekdb_shell_read_test.cypher";
    {
        std::ofstream f(path);
        f << "// a script\nRETURN 40 + 2 AS answer;\n:mode jsonl\nRETURN 'x' AS s;\n";
    }
    Shell& s = shell(OutputMode::CSV);
    EXPECT_TRUE(s.runCommand(":read " + path));
    EXPECT_EQ(out_.str(), "answer\n42\n{\"s\": \"x\"}\n");
    EXPECT_FALSE(s.runCommand(":read /nonexistent/file.cypher"));
    EXPECT_NE(err_.str().find("Cannot read file"), std::string::npos);
    std::remove(path.c_str());
}

TEST_F(ShellTest, Schema) {
    Shell& s = shell(OutputMode::CSV);
    ASSERT_TRUE(s.runScript("CREATE NODE TABLE Movie(title STRING PRIMARY KEY, year INT64 DEFAULT 2000);\n"
                            "CREATE NODE TABLE Actor(name STRING PRIMARY KEY);\n"
                            "CREATE REL TABLE ActedIn(FROM Actor TO Movie, role STRING);"))
        << err_.str();
    out_.str("");
    ASSERT_TRUE(s.runCommand(":schema")) << err_.str();
    const std::string out = out_.str();
    EXPECT_NE(out.find("NODE TABLE Actor (name STRING PRIMARY KEY)\n"), std::string::npos) << out;
    EXPECT_NE(out.find("NODE TABLE Movie (title STRING PRIMARY KEY, year INT64 DEFAULT 2000)\n"), std::string::npos)
        << out;
    EXPECT_NE(out.find("REL TABLE ActedIn (FROM Actor TO Movie, role STRING)\n"), std::string::npos) << out;
    // Node tables come before rel tables.
    EXPECT_LT(out.find("NODE TABLE Movie"), out.find("REL TABLE ActedIn"));
    out_.str("");
    ASSERT_TRUE(s.runCommand(":schema actedin"));
    EXPECT_EQ(out_.str(), "REL TABLE ActedIn (FROM Actor TO Movie, role STRING)\n");
    EXPECT_FALSE(s.runCommand(":schema Nothing"));
}

TEST_F(ShellTest, TransactionsSpanStatements) {
    Shell& s = shell(OutputMode::CSV);
    ASSERT_TRUE(s.runScript("CREATE NODE TABLE Tx(id INT64 PRIMARY KEY);\n"
                            "BEGIN TRANSACTION; CREATE (:Tx {id: 1}); ROLLBACK;\n"
                            "MATCH (t:Tx) RETURN count(*) AS n;"))
        << err_.str();
    EXPECT_NE(out_.str().find("n\n0\n"), std::string::npos) << out_.str();
}

// CFG-07: CALL progress_bar = true shows a bar on the error stream.
TEST_F(ShellTest, ProgressBarSetting) {
    Shell& s = shell(OutputMode::CSV);
    s.executeStatements("UNWIND [1, 2] AS x RETURN x;");
    EXPECT_EQ(err_.str().find("operators"), std::string::npos);
    s.executeStatements("CALL progress_bar = true;");
    s.executeStatements("UNWIND [1, 2] AS x RETURN x;");
    EXPECT_NE(err_.str().find("operators"), std::string::npos) << err_.str();
    EXPECT_NE(out_.str().find("2"), std::string::npos);
    s.executeStatements("CALL progress_bar = false;");
    err_.str("");
    s.executeStatements("UNWIND [1, 2] AS x RETURN x;");
    EXPECT_EQ(err_.str().find("operators"), std::string::npos);
}

} // namespace
} // namespace creekdb::shell
