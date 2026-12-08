// AP-20: versions and compatibility of what is on disk. test/compat/storage_v1 is a database an earlier
// build left behind (made by storage_v1_create.cypher; part of it only in the write-ahead log).
#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include "catalog/serializer.h"
#include "creekdb/creekdb.h"
#include "creekdb/creekdb_c.h"
#include "creekdb/version.h"
#include "test_util.h"

using namespace creekdb;
using apitest::config;
using apitest::contains;
using apitest::error;
using apitest::rows;
using apitest::TempDir;
namespace fs = std::filesystem;

namespace {

std::string fileInfo(Connection& c, const std::string& column) {
    auto r = c.query("CALL FILE_INFO() RETURN *");
    EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
    const auto& names = r->getColumnNames();
    const auto it = std::find(names.begin(), names.end(), column);
    EXPECT_NE(it, names.end()) << column;
    return r->getValue(0, static_cast<uint64_t>(it - names.begin())).toString();
}

std::string fixture(const TempDir& dir, const std::string& name = "storage_v1") {
    const std::string copy = dir.path + "/db";
    fs::copy(std::string(CREEKDB_COMPAT_DIR "/") + name, copy, fs::copy_options::recursive);
    return copy;
}

std::string fileBytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream bytes;
    bytes << in.rdbuf();
    return bytes.str();
}

// Everything in a directory but the lock file.
std::map<std::string, std::string> snapshot(const std::string& directory) {
    std::map<std::string, std::string> files;
    for (const auto& entry : fs::recursive_directory_iterator(directory)) {
        const auto name = fs::relative(entry.path(), directory).string();
        if (entry.is_regular_file() && name != "lock") {
            files[name] = fileBytes(entry.path());
        }
    }
    return files;
}

// Exactly what storage_v1_create.cypher left, whether in data files or only in the log.
void expectFixtureData(Connection& c) {
    EXPECT_EQ(rows(c, "MATCH (p:Person) RETURN p.id, p.name, p.score, p.born, p.seen, p.tags, p.info ORDER BY p.id"),
        "1|Alice|12.50|1990-01-02|2020-03-04 05:06:07|[a, b]|{city: Lyon, zip: 69000}\n"
        "2|Robert|-3.25|1985-12-31|2021-01-01 00:00:00|[]|{city: Oslo, zip: 150}\n"
        "3||||||\n"
        "4|Dora|99.99|2000-02-29|2022-02-02 02:02:02|[wal]|{city: Rome, zip: 118}");
    EXPECT_EQ(rows(c, "MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.id, b.id, k.since, k.note ORDER BY k.since"),
        "1|2|2010|work\n2|3|2015|\n4|1|2022|only in the log");
    EXPECT_EQ(rows(c, "MATCH (a:Person)-[:LivesIn]->(c:City) RETURN a.id, c.name, c.population"), "1|Lyon|500000");
    EXPECT_EQ(rows(c, "MATCH (a:Account) AT VALID TIME 6 RETURN a.id, a.balance ORDER BY a.id"), "1|100\n2|200");
    EXPECT_EQ(rows(c, "MATCH (a:Account) AT VALID TIME 20 RETURN a.id, a.balance ORDER BY a.id"), "1|100");
    EXPECT_EQ(rows(c, "MATCH (l:Ledger) RETURN l.id, l.amount"), "1|30");
    EXPECT_EQ(rows(c, "MATCH (a:Person)-[:Knows*1..2]->(b:Person) WHERE a.id = 4 RETURN b.id ORDER BY b.id"), "1\n2");
    EXPECT_EQ(rows(c, "MATCH (p:Person) WHERE p.name = 'Dora' RETURN p.id"), "4");
}

// The database's header with another storage version, its checksum fixed.
void setStorageVersion(const std::string& directory, uint32_t version) {
    const std::string path = directory + "/creekdb.header";
    std::string page = fileBytes(path);
    ASSERT_EQ(page.size(), 4096u);
    std::memcpy(page.data() + 8, &version, 4);
    const uint32_t crc = catalog::crc32c(page.data(), 4092);
    std::memcpy(page.data() + 4092, &crc, 4);
    std::ofstream(path, std::ios::binary | std::ios::trunc) << page;
}

std::string openError(const std::string& directory, bool readOnly) {
    auto settings = config();
    settings.readOnly = readOnly;
    try {
        Database db(directory, settings);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

} // namespace

TEST(ApiCompat, VersionHeaderAgreesEverywhere) {
    EXPECT_STREQ(libraryVersion(), CREEKDB_VERSION);
    EXPECT_STREQ(creekdb_get_version(), CREEKDB_VERSION);
    EXPECT_EQ(storageVersion(), static_cast<uint32_t>(CREEKDB_STORAGE_VERSION));
    EXPECT_EQ(minStorageVersion(), static_cast<uint32_t>(CREEKDB_MIN_STORAGE_VERSION));
    EXPECT_EQ(creekdb_get_storage_version(), storageVersion());
    EXPECT_EQ(creekdb_get_min_storage_version(), minStorageVersion());
    EXPECT_LE(minStorageVersion(), storageVersion());
    EXPECT_EQ(CREEKDB_VERSION_NUMBER, CREEKDB_MAKE_VERSION(CREEKDB_VERSION_MAJOR, CREEKDB_VERSION_MINOR, CREEKDB_VERSION_PATCH));
    std::ostringstream text;
    text << CREEKDB_VERSION_MAJOR << "." << CREEKDB_VERSION_MINOR << "." << CREEKDB_VERSION_PATCH;
    EXPECT_EQ(text.str(), CREEKDB_VERSION);
}

TEST(ApiCompat, ChangelogKnowsTheCurrentVersions) {
    const std::string changelog = fileBytes(CREEKDB_SOURCE_DIR "/CHANGELOG.md");
    EXPECT_TRUE(contains(changelog, "## " CREEKDB_VERSION)) << "CHANGELOG.md has no section for " CREEKDB_VERSION;
    EXPECT_TRUE(contains(changelog, "torage format " + std::to_string(CREEKDB_STORAGE_VERSION)))
        << "CHANGELOG.md does not mention the current storage format";
}

TEST(ApiCompat, OpensTheOldFormatReadOnlyWithoutTouchingIt) {
    TempDir dir("readonly");
    const std::string path = fixture(dir);
    const auto before = snapshot(path);
    {
        auto settings = config();
        settings.readOnly = true;
        Database db(path, settings);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), "1");
        EXPECT_EQ(fileInfo(c, "created by"), "");
        EXPECT_EQ(fileInfo(c, "written by"), "");
        expectFixtureData(c);
        EXPECT_TRUE(contains(error(c, "CREATE (:City {name: 'Rome', population: 1})"), "read-only"));
    }
    EXPECT_EQ(snapshot(path), before);
}

// Nothing changes on disk without being asked: the error says how to ask.
TEST(ApiCompat, OpeningTheOldFormatForWritingNamesTheOption) {
    TempDir dir("refused");
    const std::string path = fixture(dir);
    const auto before = snapshot(path);

    const auto message = openError(path, false);
    EXPECT_TRUE(contains(message, "storage version 1")) << message;
    EXPECT_TRUE(contains(message, "upgradeStorage")) << message;
    EXPECT_TRUE(contains(message, "upgrade_storage")) << message;
    EXPECT_TRUE(contains(message, "--upgrade-storage")) << message;
    EXPECT_TRUE(contains(message, "read-only")) << message;
    EXPECT_TRUE(contains(message, "cannot be undone")) << message;
    EXPECT_EQ(snapshot(path), before);

    // In C.
    creekdb_system_config settings = creekdb_default_system_config();
    settings.gpu_memory_limit = uint64_t{1} << 30;
    creekdb_database* database = nullptr;
    char* text = nullptr;
    ASSERT_EQ(creekdb_database_open(path.c_str(), &settings, &database, &text), CREEKDB_ERROR);
    EXPECT_TRUE(contains(text, "upgrade_storage")) << text;
    creekdb_free(text);
    EXPECT_EQ(snapshot(path), before);

    // In the shell; a script stops there too.
    auto shell = apitest::run(std::string(CREEKDB_SHELL_PATH) + " " + path + " --gpu-memory 1GiB --mode csv -c 'RETURN 1'");
    EXPECT_EQ(shell.exitCode, 2) << shell.output;
    EXPECT_TRUE(contains(shell.output, "--upgrade-storage")) << shell.output;
    EXPECT_EQ(snapshot(path), before);

    // Read-only still works.
    auto settingsReadOnly = config();
    settingsReadOnly.readOnly = true;
    Database db(path, settingsReadOnly);
    Connection c(&db);
    expectFixtureData(c);
}

TEST(ApiCompat, UpgradesTheOldFormatOnRequest) {
    TempDir dir("upgrade");
    const std::string path = fixture(dir);
    auto request = config();
    request.upgradeStorage = true;
    {
        Database db(path, request);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
        EXPECT_EQ(fileInfo(c, "created by"), ""); // that is not known
        EXPECT_EQ(fileInfo(c, "written by"), CREEKDB_VERSION);
        expectFixtureData(c);
        // Sequences, primary keys and system time carry on as they were.
        EXPECT_EQ(rows(c, "RETURN nextval('Seq')"), "20");
        EXPECT_TRUE(contains(error(c, "CREATE (:Person {id: 1})"), "1"));
        rows(c, "CREATE (:Person {id: 5, name: 'Eve', tags: ['new']})");
        rows(c, "MATCH (a:Person {id: 5}), (b:Person {id: 4}) CREATE (a)-[:Knows {since: 2026, note: 'new'}]->(b)");
        rows(c, "MATCH (l:Ledger {id: 1}) SET l.amount = 40");
        rows(c, "CHECKPOINT");
    }
    // The upgraded database opens again without asking, and read-only as well; its data is in the new
    // format's files.
    for (const bool readOnly : {false, true}) {
        auto settings = config();
        settings.readOnly = readOnly;
        Database db(path, settings);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
        EXPECT_EQ(rows(c, "MATCH (p:Person) RETURN count(*)"), "5");
        EXPECT_EQ(rows(c, "MATCH (p:Person {id: 5})-[k:Knows]->(b:Person) RETURN p.name, k.note, b.name"), "Eve|new|Dora");
        EXPECT_EQ(rows(c, "MATCH (l:Ledger) RETURN l.amount"), "40");
        EXPECT_EQ(rows(c, "MATCH (p:Person {id: 2}) RETURN p.name"), "Robert");
    }
}

// Format 2's log has checksums over the payload only: read as they are, and new records follow them.
TEST(ApiCompat, Format2LogIsReadAndContinued) {
    TempDir dir("format2");
    const std::string path = fixture(dir, "storage_v2");
    const auto before = snapshot(path);
    {
        auto settings = config();
        settings.readOnly = true;
        Database db(path, settings);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), "2");
        EXPECT_EQ(fileInfo(c, "created by"), CREEKDB_VERSION);
        expectFixtureData(c);
    }
    EXPECT_EQ(snapshot(path), before);
    const auto message = openError(path, false);
    EXPECT_TRUE(contains(message, "storage version 2")) << message;
    EXPECT_TRUE(contains(message, "upgradeStorage")) << message;
    EXPECT_EQ(snapshot(path), before);
    auto request = config();
    request.upgradeStorage = true;
    {
        Database db(path, request);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
        expectFixtureData(c);
        rows(c, "CALL force_checkpoint_on_close = false");
        rows(c, "CALL auto_checkpoint = false");
        rows(c, "CREATE (:City {name: 'Rome', population: 1})");
    }
    // The log now holds records of both kinds, read in one pass.
    Database db(path, config());
    Connection c(&db);
    EXPECT_EQ(rows(c, "MATCH (p:Person) RETURN count(*)"), "4");
    EXPECT_EQ(rows(c, "MATCH (c:City) RETURN c.name ORDER BY c.name"), "Lyon\nOslo\nRome");
}

// Format 3's catalog has no primary keys of several columns: it reads as it is, and after the upgrade such a
// table is written and read next to the old ones (CY-97).
TEST(ApiCompat, Format3CatalogReadsAndTakesCompositeKeys) {
    TempDir dir("format3");
    const std::string path = fixture(dir, "storage_v3");
    const auto before = snapshot(path);
    {
        auto settings = config();
        settings.readOnly = true;
        Database db(path, settings);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), "3");
        expectFixtureData(c);
    }
    EXPECT_EQ(snapshot(path), before);
    const auto message = openError(path, false);
    EXPECT_TRUE(contains(message, "storage version 3")) << message;
    EXPECT_TRUE(contains(message, "upgradeStorage")) << message;
    EXPECT_EQ(snapshot(path), before);
    auto request = config();
    request.upgradeStorage = true;
    {
        Database db(path, request);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
        expectFixtureData(c);
        rows(c, "CREATE NODE TABLE Pair(a INT64, b STRING, x INT64, PRIMARY KEY(a, b))");
        rows(c, "CREATE REL TABLE PairKnows(FROM Person TO Pair, w INT64)");
        rows(c, "CREATE (:Pair {a: 1, b: 'x', x: 10}), (:Pair {a: 1, b: 'y', x: 20})");
        rows(c, "MATCH (p:Person {id: 1}), (q:Pair {a: 1, b: 'y'}) CREATE (p)-[:PairKnows {w: 3}]->(q)");
    }
    {
        Database db(path, config());
        Connection c(&db);
        expectFixtureData(c);
        EXPECT_EQ(rows(c, "MATCH (:Person {id: 1})-[r:PairKnows]->(q:Pair) RETURN q.a, q.b, q.x, r.w"), "1|y|20|3");
        auto duplicate = c.query("CREATE (:Pair {a: 1, b: 'y', x: 0})");
        EXPECT_FALSE(duplicate->isSuccess());
        rows(c, "CHECKPOINT");
    }
    Database db(path, config());
    Connection c(&db);
    EXPECT_FALSE(c.query("CREATE (:Pair {a: 1, b: 'y', x: 0})")->isSuccess());
    rows(c, "CREATE (:Pair {a: 2, b: 'y', x: 0})");
    EXPECT_EQ(rows(c, "MATCH (q:Pair) RETURN count(*)"), "3");
}

// Format 4 has no constraints in its catalog nor sorted indexes in its manifest: it reads as it is, and after the
// upgrade both are written and read next to the old data (IX-10, CN-01).
TEST(ApiCompat, Format4ReadsAndTakesIndexesAndConstraints) {
    TempDir dir("format4");
    const std::string path = fixture(dir, "storage_v4");
    const auto before = snapshot(path);
    {
        auto settings = config();
        settings.readOnly = true;
        Database db(path, settings);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), "4");
        expectFixtureData(c);
    }
    EXPECT_EQ(snapshot(path), before);
    const auto message = openError(path, false);
    EXPECT_TRUE(contains(message, "storage version 4")) << message;
    auto request = config();
    request.upgradeStorage = true;
    {
        Database db(path, request);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
        expectFixtureData(c);
        rows(c, "CREATE INDEX FOR (c:City) ON (c.population)");
        rows(c, "CREATE CONSTRAINT FOR (p:Person) REQUIRE p.name IS UNIQUE");
        rows(c, "CHECKPOINT");
    }
    Database db(path, config());
    Connection c(&db);
    expectFixtureData(c);
    EXPECT_EQ(rows(c, "MATCH (c:City) WHERE c.population = 700000 RETURN c.name"), "Oslo");
    EXPECT_FALSE(c.query("CREATE (:Person {id: 9, name: 'Alice'})")->isSuccess());
}

// The other ways to ask, and that asking does nothing where there is nothing to do.
TEST(ApiCompat, UpgradeOptionInOtherApisAndWhereItHasNoEffect) {
    TempDir dir("option");
    {
        // In the shell.
        const std::string path = dir.path + "/shell";
        fs::copy(CREEKDB_COMPAT_DIR "/storage_v1", path, fs::copy_options::recursive);
        auto shell = apitest::run(std::string(CREEKDB_SHELL_PATH) + " " + path +
                                  " --upgrade-storage --gpu-memory 1GiB --mode csv -c 'MATCH (p:Person {id: 4}) RETURN p.name AS name'");
        EXPECT_EQ(shell.exitCode, 0) << shell.output;
        EXPECT_TRUE(contains(shell.output, "name\nDora\n")) << shell.output;
        EXPECT_EQ(openError(path, false), "");
    }
    {
        // In C.
        const std::string path = dir.path + "/c";
        fs::copy(CREEKDB_COMPAT_DIR "/storage_v1", path, fs::copy_options::recursive);
        creekdb_system_config settings = creekdb_default_system_config();
        EXPECT_FALSE(settings.upgrade_storage);
        settings.gpu_memory_limit = uint64_t{1} << 30;
        settings.upgrade_storage = true;
        creekdb_database* database = nullptr;
        ASSERT_EQ(creekdb_database_open(path.c_str(), &settings, &database, nullptr), CREEKDB_SUCCESS) << creekdb_get_last_error();
        creekdb_database_close(database);
        EXPECT_EQ(openError(path, false), "");
    }
    {
        // A program built before the field existed never asks for an upgrade.
        const std::string path = dir.path + "/smaller";
        fs::copy(CREEKDB_COMPAT_DIR "/storage_v1", path, fs::copy_options::recursive);
        creekdb_system_config settings = creekdb_default_system_config();
        settings.gpu_memory_limit = uint64_t{1} << 30;
        settings.struct_size = offsetof(creekdb_system_config, upgrade_storage);
        settings.upgrade_storage = true; // past its size: must not be read
        creekdb_database* database = nullptr;
        char* text = nullptr;
        EXPECT_EQ(creekdb_database_open(path.c_str(), &settings, &database, &text), CREEKDB_ERROR);
        creekdb_free(text);
    }
    {
        // Read-only wins: nothing on disk changes.
        const std::string path = dir.path + "/readonly";
        fs::copy(CREEKDB_COMPAT_DIR "/storage_v1", path, fs::copy_options::recursive);
        const auto before = snapshot(path);
        auto settings = config();
        settings.readOnly = true;
        settings.upgradeStorage = true;
        {
            Database db(path, settings);
            Connection c(&db);
            EXPECT_EQ(fileInfo(c, "storage version"), "1");
        }
        EXPECT_EQ(snapshot(path), before);
    }
    {
        // A new database, and one of the current format.
        const std::string path = dir.path + "/current";
        auto settings = config();
        settings.upgradeStorage = true;
        for (int i = 0; i < 2; i++) {
            Database db(path, settings);
            Connection c(&db);
            EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
            EXPECT_EQ(fileInfo(c, "created by"), CREEKDB_VERSION);
        }
    }
}

TEST(ApiCompat, NewDatabasesSayWhichVersionMadeThem) {
    TempDir dir("new");
    Database db(dir.path + "/db", config());
    Connection c(&db);
    EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
    EXPECT_EQ(fileInfo(c, "created by"), CREEKDB_VERSION);
    EXPECT_EQ(fileInfo(c, "written by"), CREEKDB_VERSION);
}

TEST(ApiCompat, RefusesFormatsItCannotRead) {
    TempDir dir("refuse");
    const std::string path = fixture(dir);
    const std::string original = fileBytes(path + "/creekdb.header");
    for (const bool readOnly : {false, true}) {
        setStorageVersion(path, CREEKDB_STORAGE_VERSION + 1);
        auto message = openError(path, readOnly);
        EXPECT_TRUE(contains(message, "storage version " + std::to_string(CREEKDB_STORAGE_VERSION + 1))) << message;
        EXPECT_TRUE(contains(message, "Use a newer CreekDB")) << message;

        setStorageVersion(path, CREEKDB_MIN_STORAGE_VERSION - 1);
        message = openError(path, readOnly);
        EXPECT_TRUE(contains(message, "storage version " + std::to_string(CREEKDB_MIN_STORAGE_VERSION - 1))) << message;
        EXPECT_TRUE(contains(message, "EXPORT DATABASE")) << message;
    }
    // Refusing changed nothing: put the version back and it opens.
    std::ofstream(path + "/creekdb.header", std::ios::binary | std::ios::trunc) << original;
    EXPECT_EQ(openError(path, true), "");
}

// A crash during an upgrade leaves the temporary file of the new header next to the old one.
TEST(ApiCompat, CrashDuringUpgrade) {
    TempDir dir("crash");
    const std::string path = fixture(dir);
    std::ofstream(path + "/creekdb.header.tmp", std::ios::binary) << "half a header";
    // The old header is still in place, so the database still asks.
    EXPECT_TRUE(contains(openError(path, false), "upgradeStorage"));
    auto request = config();
    request.upgradeStorage = true;
    Database db(path, request);
    Connection c(&db);
    EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
    expectFixtureData(c);
}
