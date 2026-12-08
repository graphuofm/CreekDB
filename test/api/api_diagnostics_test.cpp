// AP-23 (log levels, the warning table, the issue ledger), AP-24 (one description of all configuration),
// AP-25 (what the documentation says about WebAssembly).
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>

#include "creekdb/diagnostics.h"
#include "creekdb/creekdb.h"
#include "creekdb/creekdb_c.h"
#include "main/settings.h"
#include "test_util.h"

using namespace creekdb;
using apitest::config;
using apitest::contains;
using apitest::error;
using apitest::rows;
using apitest::run;
using apitest::TempDir;
namespace fs = std::filesystem;

namespace {

std::string fileText(const fs::path& path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

struct Message {
    LogLevel level;
    std::string component, text;
};

// Collects the log for the length of a test.
class CapturedLog {
public:
    explicit CapturedLog(LogLevel level) : previous_(getLogLevel()) {
        setLogLevel(level);
        setLogSink([this](LogLevel l, const std::string& component, const std::string& text) {
            std::lock_guard lock(mutex_);
            messages_.push_back({l, component, text});
        });
    }
    ~CapturedLog() {
        setLogSink(nullptr);
        setLogLevel(previous_);
    }
    bool has(LogLevel level, const std::string& component, const std::string& part) {
        std::lock_guard lock(mutex_);
        for (const auto& m : messages_) {
            if (m.level == level && m.component == component && contains(m.text, part)) {
                return true;
            }
        }
        return false;
    }
    bool has(const std::string& part) {
        std::lock_guard lock(mutex_);
        for (const auto& m : messages_) {
            if (contains(m.text, part)) {
                return true;
            }
        }
        return false;
    }

private:
    LogLevel previous_;
    std::mutex mutex_;
    std::vector<Message> messages_;
};

} // namespace

// ---- AP-23

TEST(ApiLog, LevelsFilterWhatTheEngineLogs) {
    {
        CapturedLog log(LogLevel::Info);
        Database db(":memory:", config());
        EXPECT_TRUE(log.has(LogLevel::Info, "database", "opened :memory:"));
        EXPECT_TRUE(log.has("storage version"));
        Connection c(&db);
        rows(c, "RETURN 1 AS quiet");
        EXPECT_FALSE(log.has("quiet")); // statements are logged at debug
    }
    {
        CapturedLog log(LogLevel::Debug);
        Database db(":memory:", config());
        Connection c(&db);
        rows(c, "RETURN 1 AS loud");
        EXPECT_TRUE(log.has(LogLevel::Debug, "query", "RETURN 1 AS loud"));
    }
    {
        CapturedLog log(LogLevel::Warn);
        Database db(":memory:", config());
        EXPECT_FALSE(log.has("opened"));
    }
    for (LogLevel level : {LogLevel::Trace, LogLevel::Debug, LogLevel::Info, LogLevel::Warn, LogLevel::Error, LogLevel::Off}) {
        LogLevel parsed = LogLevel::Off == level ? LogLevel::Trace : LogLevel::Off;
        EXPECT_TRUE(parseLogLevel(logLevelName(level), parsed));
        EXPECT_EQ(parsed, level);
    }
    LogLevel parsed;
    EXPECT_TRUE(parseLogLevel("WARN", parsed));
    EXPECT_FALSE(parseLogLevel("loud", parsed));
}

TEST(ApiLog, LevelSettingOfAConnectionIsTheProcesss) {
    const LogLevel before = getLogLevel();
    Database db(":memory:", config());
    Connection a(&db), b(&db);
    rows(a, "CALL log_level = 'error'");
    EXPECT_EQ(getLogLevel(), LogLevel::Error);
    EXPECT_EQ(rows(b, "CALL current_setting('log_level') RETURN *"), "error");
    setLogLevel(LogLevel::Info);
    EXPECT_EQ(rows(a, "CALL current_setting('log_level') RETURN *"), "info");
    EXPECT_TRUE(contains(error(a, "CALL log_level = 'loud'"), "log_level"));
    EXPECT_EQ(getLogLevel(), LogLevel::Info);
    setLogLevel(before);
}

// The default sink, the environment variable and the shell option, in a program of their own.
TEST(ApiLog, EnvironmentVariableAndShellOption) {
    const std::string shell = CREEKDB_SHELL_PATH " --gpu-memory 1GiB --mode csv ";
    auto quiet = run(shell + "-c 'RETURN 1 AS x'");
    EXPECT_EQ(quiet.exitCode, 0) << quiet.output;
    EXPECT_FALSE(contains(quiet.output, "[creekdb ")) << quiet.output;

    auto fromVariable = run("CREEKDB_LOG_LEVEL=info " + shell + "-c 'RETURN 1 AS x'");
    EXPECT_EQ(fromVariable.exitCode, 0) << fromVariable.output;
    EXPECT_TRUE(contains(fromVariable.output, "[creekdb INFO database] opened :memory:")) << fromVariable.output;

    auto fromOption = run("CREEKDB_LOG_LEVEL=off " + shell + "--log-level debug -c 'RETURN 1 AS x'");
    EXPECT_EQ(fromOption.exitCode, 0) << fromOption.output;
    EXPECT_TRUE(contains(fromOption.output, "[creekdb DEBUG query] running: RETURN 1 AS x")) << fromOption.output;

    auto badVariable = run("CREEKDB_LOG_LEVEL=loud " + shell + "-c 'RETURN 1 AS x'");
    EXPECT_EQ(badVariable.exitCode, 0) << badVariable.output;
    EXPECT_TRUE(contains(badVariable.output, "CREEKDB_LOG_LEVEL=loud is not a log level")) << badVariable.output;

    auto badOption = run(shell + "--log-level loud -c 'RETURN 1'");
    EXPECT_EQ(badOption.exitCode, 2) << badOption.output;
}

TEST(ApiLog, CApi) {
    struct Seen {
        creekdb_log_level level = CREEKDB_LOG_OFF;
        std::string component, message;
    } seen;
    const creekdb_log_level before = creekdb_get_log_level();
    creekdb_set_log_level(CREEKDB_LOG_INFO);
    EXPECT_EQ(getLogLevel(), LogLevel::Info);
    EXPECT_EQ(creekdb_get_log_level(), CREEKDB_LOG_INFO);
    creekdb_set_log_callback(
        [](creekdb_log_level level, const char* component, const char* message, void* data) {
            auto* s = static_cast<Seen*>(data);
            s->level = level;
            s->component = component;
            s->message = message;
        },
        &seen);
    {
        Database db(":memory:", config());
    }
    EXPECT_EQ(seen.level, CREEKDB_LOG_INFO);
    EXPECT_EQ(seen.component, "database");
    EXPECT_TRUE(contains(seen.message, "opened")) << seen.message;
    creekdb_set_log_callback(nullptr, nullptr);
    creekdb_set_log_level(before);
}

TEST(ApiWarnings, TableOfASkippedRow) {
    TempDir dir("warnings");
    const std::string file = dir.path + "/w.csv";
    std::ofstream(file) << "1,a\nnot a number,b\n3,c\n";
    Database db(":memory:", config());
    Connection c(&db), other(&db);
    rows(c, "CREATE NODE TABLE W(id INT64 PRIMARY KEY, s STRING)");
    EXPECT_EQ(rows(c, "CALL SHOW_WARNINGS() RETURN *"), "");
    auto copied = rows(c, "COPY W FROM '" + file + "' (HEADER = false, IGNORE_ERRORS = true)");
    EXPECT_TRUE(contains(copied, "2 tuples")) << copied;
    auto r = c.query("CALL SHOW_WARNINGS() RETURN query_id, message, file_path, line_number, skipped_line_or_record");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    ASSERT_EQ(r->getNumRows(), 1u);
    EXPECT_TRUE(contains(r->getValue(0, 1).toString(), "not a number")) << r->toString();
    EXPECT_EQ(r->getValue(0, 2).toString(), file);
    EXPECT_EQ(r->getValue(0, 3).get<int64_t>(), 2);
    EXPECT_TRUE(contains(r->getValue(0, 4).toString(), "not a number")) << r->toString();
    // Warnings belong to the connection.
    EXPECT_EQ(rows(other, "CALL SHOW_WARNINGS() RETURN *"), "");
    rows(c, "CALL CLEAR_WARNINGS()");
    EXPECT_EQ(rows(c, "CALL SHOW_WARNINGS() RETURN *"), "");
}

class ApiIssues : public ::testing::Test {
protected:
    void SetUp() override {
        // Off the shared ledger of ctest while this test makes issues on purpose.
        setIssueLedgerPath(path = file.path + "/issues.jsonl");
        clearRecentIssues();
        db = std::make_unique<Database>(":memory:", config());
        c = std::make_unique<Connection>(db.get());
        c->createScalarFunction("host_function", {TypeID::INT64}, TypeID::INT64,
            [](const std::vector<Value>& args) { return args[0]; });
    }
    void TearDown() override {
        setIssueHandler(nullptr);
        setIssueLedgerPath("");
        clearRecentIssues();
    }

    TempDir file{"issues"};
    std::string path;
    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> c;
};

// A user function on the host is a CPU fallback: the engine records it.
TEST_F(ApiIssues, EngineRecordsAndClientsRead) {
    EXPECT_TRUE(recentIssues().empty());
    EXPECT_EQ(rows(*c, "CALL SHOW_ISSUES() RETURN *"), "");
    int handled = 0;
    std::string handledKind;
    setIssueHandler([&](const IssueRecord& issue) {
        handled++;
        handledKind = issue.kind;
    });
    const std::string query = "UNWIND [1, 2, 3] AS x RETURN host_function(x) AS y";
    EXPECT_EQ(rows(*c, query), "1\n2\n3");
    EXPECT_GE(handled, 1);
    EXPECT_EQ(handledKind, "cpu_fallback");

    auto issues = recentIssues();
    ASSERT_FALSE(issues.empty());
    EXPECT_EQ(issues[0].kind, "cpu_fallback");
    EXPECT_TRUE(contains(issues[0].where, "HOST_FUNCTION")) << issues[0].where;
    EXPECT_EQ(issues[0].query, query);
    EXPECT_EQ(issues[0].time.size(), 20u) << issues[0].time;

    // Through Cypher, from any API.
    auto r = c->query("CALL SHOW_ISSUES() RETURN kind, location, query");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    ASSERT_GE(r->getNumRows(), 1u);
    EXPECT_EQ(r->getValue(0, 0).toString(), "cpu_fallback");
    EXPECT_EQ(r->getValue(0, 2).toString(), query);

    // In the file, in the format scripts/issues.sh reads.
    EXPECT_EQ(getIssueLedgerPath(), path);
    const std::string written = fileText(path);
    EXPECT_TRUE(contains(written, "\"kind\":\"cpu_fallback\"")) << written;
    EXPECT_TRUE(contains(written, "HOST_FUNCTION")) << written;

    rows(*c, "CALL CLEAR_ISSUES()");
    EXPECT_TRUE(recentIssues().empty());
}

TEST_F(ApiIssues, CApiPath) {
    const std::string other = file.path + "/other.jsonl";
    creekdb_set_issue_ledger_path(other.c_str());
    rows(*c, "UNWIND [1] AS x RETURN host_function(x) AS y");
    EXPECT_TRUE(contains(fileText(other), "cpu_fallback"));
    creekdb_set_issue_ledger_path(nullptr);
    setIssueLedgerPath(path);
}

// ---- AP-24, AP-25

// Every way to configure the engine is in one document: this fails when something new is not.
TEST(ApiDocs, ConfigurationCoversEverything) {
    const fs::path source = CREEKDB_SOURCE_DIR;
    const std::string doc = fileText(source / "docs/configuration.md");
    ASSERT_FALSE(doc.empty());
    // Settings (CALL name = value).
    for (const auto& setting : main::settingDefinitions()) {
        EXPECT_TRUE(contains(doc, "`" + setting.name + "`")) << "setting " << setting.name;
    }
    // SystemConfig fields.
    const std::string header = fileText(source / "include/creekdb/creekdb.h");
    const auto begin = header.find("struct SystemConfig {");
    const auto end = header.find("\n};", begin);
    ASSERT_NE(begin, std::string::npos);
    std::regex field(R"(\n\s+[a-z_0-9A-Z]+\s+([a-zA-Z0-9]+)\s*(=[^;]*)?;)");
    const std::string block = header.substr(begin, end - begin);
    int fields = 0;
    for (auto it = std::sregex_iterator(block.begin(), block.end(), field); it != std::sregex_iterator(); ++it) {
        EXPECT_TRUE(contains(doc, "`" + (*it)[1].str() + "`")) << "SystemConfig::" << (*it)[1].str();
        fields++;
    }
    EXPECT_GE(fields, 10);
    // Options of the shell.
    const std::string shell = fileText(source / "tools/shell/main.cpp");
    std::regex option(R"(--([a-z][a-z-]+))");
    int options = 0;
    for (auto it = std::sregex_iterator(shell.begin(), shell.end(), option); it != std::sregex_iterator(); ++it) {
        EXPECT_TRUE(contains(doc, "--" + (*it)[1].str())) << "shell option --" << (*it)[1].str();
        options++;
    }
    EXPECT_GE(options, 10);
    // Environment variables the engine and the shell read.
    // (env("X") is how the extensions' helpers read them.)
    std::regex variable(R"re(\benv\("([A-Z_0-9]+)"|getenv\("([A-Z_0-9]+)"\))re");
    std::set<std::string> variables;
    for (const auto* directory : {"src", "tools/shell"}) {
        for (const auto& entry : fs::recursive_directory_iterator(source / directory)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            const std::string text = fileText(entry.path());
            for (auto it = std::sregex_iterator(text.begin(), text.end(), variable); it != std::sregex_iterator(); ++it) {
                variables.insert((*it)[1].matched ? (*it)[1].str() : (*it)[2].str());
            }
        }
    }
    EXPECT_GE(variables.size(), 5u);
    for (const auto& name : variables) {
        EXPECT_TRUE(contains(doc, "`" + name + "`")) << "environment variable " << name;
    }
}

TEST(ApiDocs, PlatformsSayWhatIsNotSupported) {
    const std::string doc = fileText(fs::path(CREEKDB_SOURCE_DIR) / "docs/platforms.md");
    EXPECT_TRUE(contains(doc, "WebAssembly")) << "AP-25";
    EXPECT_TRUE(contains(doc, "sm_70")) << "AP-26";
    EXPECT_TRUE(contains(doc, "no CPU mode")) << "AP-26";
    // A build for WebAssembly stops right away and says why.
    TempDir build("wasm");
    auto configure = run(std::string(CREEKDB_CMAKE_COMMAND) + " -S " CREEKDB_SOURCE_DIR " -B " + build.path +
                         " -DCMAKE_TOOLCHAIN_FILE=/nonexistent/Emscripten.cmake");
    EXPECT_NE(configure.exitCode, 0) << configure.output;
    EXPECT_TRUE(contains(configure.output, "WebAssembly is not supported")) << configure.output;
}
