// The extension framework (guide/09 XT-01..XT-05).
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>

#include "extension/extension_manager.h"
#include "creekdb/diagnostics.h"
#include "creekdb/creekdb.h"
#include "creekdb/version.h"
#include "parser/parser.h"
#include "test_http_server.h"

namespace creekdb::extension {
namespace {

namespace fs = std::filesystem;

std::string run(const std::string& statement) {
    auto parsed = parser::parse(statement);
    return runStatement(*parsed.at(0));
}

std::string runError(const std::string& statement) {
    try {
        run(statement);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "<no error>";
}

class ExtensionFrameworkTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        root_ = fs::temp_directory_path() / ("creekdb_extension_test_" + std::to_string(getpid()));
        fs::remove_all(root_);
        // A repository laid out as <repo>/v<version>/<platform>/<name>/lib<name>.creekdb_extension.
        repository_ = root_ / "repo";
        const fs::path dir = repository_ / ("v" + std::string(CREEKDB_VERSION)) / ExtensionManager::platform();
        fs::create_directories(dir / "sample");
        fs::copy_file(CREEKDB_SAMPLE_EXTENSION, dir / "sample" / "libsample.creekdb_extension");
        fs::create_directories(dir / "wrongversion");
        fs::copy_file(CREEKDB_WRONG_VERSION_EXTENSION, dir / "wrongversion" / "libwrongversion.creekdb_extension");
        setenv("CREEKDB_EXTENSION_DIR", (root_ / "installed").c_str(), 1);
        unsetenv("CREEKDB_EXTENSION_REPOSITORY");
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        database_ = new Database("", config);
        connection_ = new Connection(database_);
    }
    static void TearDownTestSuite() {
        delete connection_;
        delete database_;
        fs::remove_all(root_);
    }

    static std::vector<std::vector<std::string>> rows(const std::string& query) {
        auto r = connection_->query(query);
        EXPECT_TRUE(r->isSuccess()) << query << ": " << r->getErrorMessage();
        std::vector<std::vector<std::string>> out;
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); ++i) {
            std::vector<std::string> row;
            for (uint64_t c = 0; c < r->getNumColumns(); ++c) {
                row.push_back(r->getValue(i, c).toString());
            }
            out.push_back(row);
        }
        return out;
    }

    static fs::path root_;
    static fs::path repository_;
    static Database* database_;
    static Connection* connection_;
};

fs::path ExtensionFrameworkTest::root_;
fs::path ExtensionFrameworkTest::repository_;
Database* ExtensionFrameworkTest::database_ = nullptr;
Connection* ExtensionFrameworkTest::connection_ = nullptr;

// XT-03, XT-04
TEST_F(ExtensionFrameworkTest, PreinstalledAndOfficialExtensions) {
    auto official = rows("CALL SHOW_OFFICIAL_EXTENSIONS() RETURN *");
    std::map<std::string, std::string> preinstalled;
    for (const auto& r : official) {
        preinstalled[r[0]] = r[2];
    }
    for (const char* name : {"algo", "fts", "json", "vector"}) {
        ASSERT_TRUE(preinstalled.count(name)) << name;
        EXPECT_EQ(preinstalled[name], "true") << name;
    }
    EXPECT_EQ(run("INSTALL algo"),
              "Extension algo is built into CreekDB or ships with it as a plug-in. No need to INSTALL.");
    EXPECT_EQ(run("LOAD EXTENSION algo"), "Extension: algo is already loaded. You can use it now.");
    EXPECT_EQ(run("UPDATE algo"), "Extension algo is built into CreekDB or ships with it as a plug-in: it is updated with CreekDB.");
    EXPECT_NE(runError("UNINSTALL fts").find("cannot be uninstalled"), std::string::npos);
    auto loaded = rows("CALL SHOW_LOADED_EXTENSIONS() RETURN *");
    bool algo = false;
    for (const auto& r : loaded) {
        algo = algo || (r[0] == "algo" && r[1] == "OFFICIAL");
    }
    EXPECT_TRUE(algo);
}

// F-5 (review of 2026-11-17): an extension name is a plain name. A path-like one made INSTALL create directories
// anywhere and UNINSTALL delete a whole directory tree of the author's choice.
TEST_F(ExtensionFrameworkTest, PathLikeNamesAreNotExtensionNames) {
    const fs::path outside = root_ / "outside";
    const fs::path victim = root_ / "victim";
    // What UNINSTALL looked for before removing the directory: <dir>/lib<name>.creekdb_extension.
    fs::create_directories(fs::path(victim.string() + "/lib" + victim.string()).parent_path());
    std::ofstream(victim.string() + "/lib" + victim.string() + ".creekdb_extension") << "x";
    std::ofstream(victim / "keep.txt") << "important";
    for (const std::string name : {outside.string() + "/a/b", std::string("../../escaped"), victim.string(),
             std::string("a/b"), std::string(".."), std::string("sam ple")}) {
        const std::string quoted = "`" + name + "`";
        EXPECT_NE(runError("INSTALL " + quoted + " FROM '" + repository_.string() + "'").find("Invalid extension name"),
            std::string::npos) << name;
        EXPECT_NE(runError("UNINSTALL " + quoted).find("Invalid extension name"), std::string::npos) << name;
        EXPECT_NE(runError("UPDATE " + quoted).find("Invalid extension name"), std::string::npos) << name;
        EXPECT_NE(runError("LOAD " + quoted).find("Invalid extension name"), std::string::npos) << name;
    }
    EXPECT_FALSE(fs::exists(outside));
    EXPECT_FALSE(fs::exists(root_ / "escaped"));
    EXPECT_FALSE(fs::exists(root_ / "installed" / "a"));
    EXPECT_TRUE(fs::exists(victim / "keep.txt"));
    // Through a connection as well, and a plain name still gets as far as the repository.
    auto r = connection_->query("UNINSTALL `" + victim.string() + "`");
    EXPECT_FALSE(r->isSuccess());
    EXPECT_TRUE(fs::exists(victim / "keep.txt"));
    EXPECT_NE(runError("UNINSTALL not_there").find("is not installed"), std::string::npos);
}

// XT-01, XT-02 (repository in a directory), XT-05 (GPU and CPU versions agree)
TEST_F(ExtensionFrameworkTest, InstallLoadFromLocalRepository) {
    EXPECT_NE(runError("LOAD sample").find("not installed"), std::string::npos);
    EXPECT_NE(runError("INSTALL sample").find("no repository is configured"), std::string::npos);
    EXPECT_EQ(run("INSTALL sample FROM '" + repository_.string() + "'"),
              "Extension: sample has been installed from repo: " + repository_.string() + ".");
    EXPECT_TRUE(fs::exists(root_ / "installed" / "sample" / "libsample.creekdb_extension"));
    EXPECT_EQ(run("INSTALL sample FROM '" + repository_.string() + "'"),
              "Extension sample is already installed. Use FORCE INSTALL to install it again.");
    EXPECT_EQ(run("LOAD sample"), "Extension: sample has been loaded.");
    EXPECT_EQ(run("LOAD sample"), "Extension: sample is already loaded. You can use it now.");

    // The extension's functions run through the normal query path.
    auto gpu = rows("UNWIND [1, -2, NULL, 300000] AS x RETURN SAMPLE_SQUARE_GPU(x) AS y");
    // The host version records a CPU fallback on purpose: into a ledger of this test, not the
    // project's.
    const char* projectLedger = std::getenv("CREEKDB_ISSUE_LEDGER");
    const std::string savedLedger = projectLedger ? projectLedger : "";
    const fs::path ledger = root_ / "ledger.jsonl";
    setenv("CREEKDB_ISSUE_LEDGER", ledger.c_str(), 1);
    auto cpu = rows("UNWIND [1, -2, NULL, 300000] AS x RETURN SAMPLE_SQUARE_CPU(x) AS y");
    if (projectLedger) {
        setenv("CREEKDB_ISSUE_LEDGER", savedLedger.c_str(), 1);
    } else {
        unsetenv("CREEKDB_ISSUE_LEDGER");
    }
    std::ifstream recorded(ledger);
    const std::string entries((std::istreambuf_iterator<char>(recorded)), std::istreambuf_iterator<char>());
    EXPECT_NE(entries.find("SAMPLE_SQUARE_CPU"), std::string::npos) << entries;
    EXPECT_EQ(gpu, (std::vector<std::vector<std::string>>{{"2"}, {"5"}, {""}, {"90000000001"}}));
    EXPECT_EQ(gpu, cpu);

    bool listed = false;
    for (const auto& r : rows("CALL SHOW_LOADED_EXTENSIONS() RETURN *")) {
        if (r[0] == "sample") {
            listed = true;
            EXPECT_EQ(r[1], "USER");
            EXPECT_NE(r[2].find("libsample.creekdb_extension"), std::string::npos);
        }
    }
    EXPECT_TRUE(listed);

    EXPECT_NE(run("UPDATE sample").find("has been updated from repo: " + repository_.string()), std::string::npos);
    EXPECT_EQ(run("UNINSTALL sample"), "Extension: sample has been uninstalled");
    EXPECT_FALSE(fs::exists(root_ / "installed" / "sample"));
    EXPECT_NE(runError("UNINSTALL sample").find("not installed"), std::string::npos);
}

// XT-02: a self-hosted repository served over HTTP
TEST_F(ExtensionFrameworkTest, InstallFromHttpRepository) {
    test::TestHttpServer server(repository_.string());
    EXPECT_EQ(run("FORCE INSTALL sample FROM '" + server.url() + "/'"),
              "Extension: sample has been installed from repo: " + server.url() + ".");
    const auto requests = server.requests();
    ASSERT_FALSE(requests.empty());
    EXPECT_EQ(requests.back().path,
              "/v" + std::string(CREEKDB_VERSION) + "/" + ExtensionManager::platform() + "/sample/libsample.creekdb_extension");
    EXPECT_TRUE(fs::exists(root_ / "installed" / "sample" / "libsample.creekdb_extension"));
    // The default repository comes from the environment.
    setenv("CREEKDB_EXTENSION_REPOSITORY", server.url().c_str(), 1);
    EXPECT_NE(run("FORCE INSTALL sample").find(server.url()), std::string::npos);
    unsetenv("CREEKDB_EXTENSION_REPOSITORY");
    // Review S7: binaries come over https or from a local directory; http:// only for loopback hosts.
    EXPECT_NE(runError("INSTALL sample FROM 'http://repo.example/'").find("must be an https:// URL"), std::string::npos);
    EXPECT_NE(runError("INSTALL sample FROM 'http://user:pw@repo.example/x?sig=1'").find("http://repo.example/x:"),
              std::string::npos);
    EXPECT_EQ(runError("INSTALL sample FROM 'http://user:pw@repo.example/x?sig=1'").find(":pw@"), std::string::npos);
    // Missing on the server: HTTP 404, nothing left behind.
    EXPECT_NE(runError("INSTALL nosuch FROM '" + server.url() + "'").find("HTTP status 404"), std::string::npos);
    EXPECT_FALSE(fs::exists(root_ / "installed" / "nosuch" / "libnosuch.creekdb_extension"));
    run("UNINSTALL sample");
}

TEST_F(ExtensionFrameworkTest, LoadFromPathAndVersionCheck) {
    EXPECT_NE(runError(std::string("LOAD '") + CREEKDB_WRONG_VERSION_EXTENSION + "'").find("was built for CreekDB 0.0.0-other"),
              std::string::npos);
    EXPECT_NE(runError("LOAD '/nonexistent/libx.creekdb_extension'").find("does not exist"), std::string::npos);
    EXPECT_NE(run(std::string("LOAD EXTENSION '") + CREEKDB_SAMPLE_EXTENSION + "'").find("sample"), std::string::npos);
}

// CY-73: the same statements through Connection::query.
TEST_F(ExtensionFrameworkTest, StatementsThroughConnection) {
    auto message = [](const std::string& statement) {
        auto r = connection_->query(statement);
        EXPECT_TRUE(r->isSuccess()) << statement << ": " << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : std::string();
    };
    EXPECT_NE(message("FORCE INSTALL sample FROM '" + repository_.string() + "'").find("has been installed"),
        std::string::npos);
    EXPECT_NE(message("LOAD EXTENSION sample").find("loaded"), std::string::npos);
    EXPECT_NE(message("UPDATE sample").find("has been updated"), std::string::npos);
    EXPECT_EQ(rows("RETURN SAMPLE_SQUARE_GPU(2) AS y"), (std::vector<std::vector<std::string>>{{"5"}}));
    EXPECT_NE(message("UNINSTALL sample").find("uninstalled"), std::string::npos);
    EXPECT_FALSE(fs::exists(root_ / "installed" / "sample"));
    EXPECT_FALSE(connection_->query("UNINSTALL sample")->isSuccess());
}

TEST_F(ExtensionFrameworkTest, AttachNeedsALoadedHandler) {
    EXPECT_NE(runError("ATTACH 'x.db' AS x (dbtype nosuchdb)").find("No loaded extension can handle database type: nosuchdb"),
              std::string::npos);
    // Without a dbtype the path is another creekdb database; these need a connection (since bee28d7).
    EXPECT_NE(runError("ATTACH '/nonexistent/x' AS x").find("need a connection"), std::string::npos);
    const auto error = [](const std::string& query) {
        auto r = connection_->query(query);
        return r->isSuccess() ? std::string("<no error>") : r->getErrorMessage();
    };
    EXPECT_NE(error("ATTACH '/nonexistent/x' AS x").find("Cannot open database /nonexistent/x"), std::string::npos);
    EXPECT_NE(error("DETACH nothere").find("No database named nothere"), std::string::npos);
    EXPECT_NE(error("USE nothere").find("No database named nothere"), std::string::npos);
}

// Review S2: credentials in an ATTACH are not kept by the history, the slow-query log, EXPLAIN or
// the logs (dbtype postgres is not loaded here: the statement fails, and is recorded like any other).
TEST_F(ExtensionFrameworkTest, CredentialsAreRedactedWhereStatementsAreRecorded) {
    std::vector<std::string> logged;
    std::mutex logMutex;
    setLogSink([&](LogLevel, const std::string&, const std::string& message) {
        std::lock_guard lock(logMutex);
        logged.push_back(message);
    });
    const LogLevel before = getLogLevel();
    setLogLevel(LogLevel::Debug);
    const fs::path slowLog = root_ / "slow.jsonl";
    connection_->query("CALL slow_query_log = '" + slowLog.string() + "'");
    connection_->query("CALL slow_query_threshold_ms = 0");
    const std::string attach = "ATTACH 'host=h dbname=d user=u password=hunter2' AS p (dbtype postgres)";
    const std::string url = "ATTACH 'postgresql://alice:s3cret@h/d' AS q (dbtype postgres)";
    connection_->query(attach);
    connection_->query(url);
    connection_->query("CALL slow_query_threshold_ms = -1");
    setLogLevel(before);
    setLogSink(nullptr);

    const auto history = rows("CALL QUERY_HISTORY() WHERE query STARTS WITH 'ATTACH' RETURN query ORDER BY id");
    ASSERT_EQ(history.size(), 2u);
    EXPECT_EQ(history[0][0], "ATTACH 'host=h dbname=d user=u password=***' AS p (dbtype postgres)");
    EXPECT_EQ(history[1][0], "ATTACH 'postgresql://alice:***@h/d' AS q (dbtype postgres)");
    std::ifstream in(slowLog);
    const std::string slow((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_NE(slow.find("password=***"), std::string::npos) << slow;
    EXPECT_EQ(slow.find("hunter2"), std::string::npos) << slow;
    EXPECT_EQ(slow.find("s3cret"), std::string::npos) << slow;
    const auto explain = rows("EXPLAIN " + attach);
    std::string plan;
    for (const auto& r : explain) {
        for (const auto& c : r) {
            plan += c + "\n";
        }
    }
    EXPECT_NE(plan.find("password=***"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("hunter2"), std::string::npos) << plan;
    bool sawStatement = false;
    for (const auto& m : logged) {
        sawStatement = sawStatement || m.find("password=***") != std::string::npos;
        EXPECT_EQ(m.find("hunter2"), std::string::npos) << m;
        EXPECT_EQ(m.find("s3cret"), std::string::npos) << m;
    }
    EXPECT_TRUE(sawStatement);
}

} // namespace
} // namespace creekdb::extension
