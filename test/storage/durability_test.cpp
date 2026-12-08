// Regressions from the independent review of storage, transactions and durability. Each test states
// the failure it pins down: a reproduction first, kept once the fix went in.
#include <sys/resource.h>
#include <sys/stat.h>
#include <signal.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <atomic>
#include <chrono>
#include <condition_variable>

#include <gtest/gtest.h>

#include "busy_gpu.h"
#include "creekdb/diagnostics.h"
#include "graph/csr.h"
#include "storage/buffer_manager.h"
#include "storage/column_util.h"
#include "storage/db_header.h"
#include "storage/compression.h"
#include "storage/table_data.h"
#include "storage/wal.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

catalog::NodeTableDefinition twoColumns(const std::string& name) {
    catalog::NodeTableDefinition def;
    def.name = name;
    def.properties.emplace_back("id", TypeID::INT64);
    def.properties.emplace_back("v", TypeID::INT64);
    def.primaryKey = "id";
    return def;
}

std::unique_ptr<StorageManager> openDb(const std::string& path, uint32_t log2 = 20,
    uint64_t hostCache = 0) {
    initGpu();
    StorageConfig config;
    config.path = path;
    config.segmentSizeLog2 = log2;
    config.checkpointOnClose = false;
    config.autoCheckpoint = false;
    config.hostCacheBytes = hostCache;
    return StorageManager::open(config);
}

table_id_t createTable(StorageManager& sm, const std::string& name) {
    auto w = sm.beginWrite();
    auto t = w->createNodeTable(twoColumns(name));
    sm.commit(*w);
    return t;
}

void insertRange(StorageManager& sm, table_id_t t, int64_t first, int64_t count) {
    std::vector<int64_t> ids, vals;
    for (int64_t i = 0; i < count; i++) {
        ids.push_back(first + i);
        vals.push_back((first + i) * 10);
    }
    auto w = sm.beginWrite();
    auto a = int64Column(ids);
    auto b = int64Column(vals);
    auto layout = w->catalog().getTable(t).properties;
    w->insertNodes(t, {layout[0].id, layout[1].id}, cudf::table_view({a->view(), b->view()}));
    sm.commit(*w);
}

} // namespace

// A reader's snapshot of a dropped table outlives the checkpoint that collects the table's files.
TEST(DurabilityTest, ReaderKeepsFilesOfADroppedTable) {
    TempDir dir("dropped");
    table_id_t t;
    {
        auto sm = openDb(dir.path());
        t = createTable(*sm, "T");
        insertRange(*sm, t, 0, 100);
        sm->checkpoint();
    }
    auto sm = openDb(dir.path()); // chunks are in files, not yet loaded
    auto reader = sm->beginReadOnly();
    auto cols = reader->catalog().getTable(t).properties;
    {
        auto w = sm->beginWrite();
        w->dropTable(t);
        sm->commit(*w);
    }
    sm->checkpoint();
    auto rows = scanAll(*reader, t, {cols[0].id, cols[1].id});
    ASSERT_EQ(rows.size(), 100u);
    EXPECT_EQ(rows[42][1].get<int64_t>(), 420);
}

// file goes, while the host tier cannot keep what the reader needs.
TEST(DurabilityTest, ReaderKeepsFilesOfRewrittenSegment) {
    TempDir dir("tail");
    table_id_t t;
    {
        auto sm = openDb(dir.path());
        t = createTable(*sm, "T");
        insertRange(*sm, t, 0, 100);
        sm->checkpoint();
    }
    auto sm = openDb(dir.path(), 20, /*hostCache=*/1);
    auto reader = sm->beginReadOnly();
    auto cols = reader->catalog().getTable(t).properties;
    insertRange(*sm, t, 100, 1);
    sm->checkpoint();
    sm->bufferManager().shrinkTo(0);
    auto rows = scanAll(*reader, t, {cols[0].id, cols[1].id});
    ASSERT_EQ(rows.size(), 100u);
    EXPECT_EQ(rows[99][1].get<int64_t>(), 990);
}

// has not loaded it yet.
TEST(DurabilityTest, ReaderDoesNotReadReusedIndexPages) {
    TempDir dir("pkpages");
    table_id_t t;
    {
        auto sm = openDb(dir.path());
        t = createTable(*sm, "T");
        insertRange(*sm, t, 0, 1000);
        {
            auto r = sm->beginReadOnly();
            auto k = int64Column({1});
            r->lookupPrimaryKey(t, k->view()); // builds the index, so the checkpoint persists it
        }
        sm->checkpoint();
    }
    auto sm = openDb(dir.path());
    auto reader = sm->beginReadOnly();
    // A delete does not load the index: the table's next version has none, so this checkpoint frees
    // the pages of the persisted one.
    {
        auto w = sm->beginWrite();
        auto gone = int64Column({5});
        w->deleteNodes(t, gone->view(), false);
        sm->commit(*w);
    }
    sm->checkpoint();
    ASSERT_FALSE(sm->freePageRanges().empty());
    // The new index goes on those pages.
    insertRange(*sm, t, 5000, 1000);
    sm->checkpoint();
    ASSERT_TRUE(sm->freePageRanges().empty()); // they were reused
    auto keys = int64Column({0, 5, 6, 999, 5000});
    auto found = columnValues(reader->lookupPrimaryKey(t, keys->view())->view(), TypeID::INT64);
    EXPECT_EQ(found[0], i64(0));
    EXPECT_EQ(found[1], i64(5)); // deleted after the reader's snapshot
    EXPECT_EQ(found[2], i64(6));
    EXPECT_EQ(found[3], i64(999));
    EXPECT_TRUE(found[4].isNull()); // inserted after it
}

// commits acknowledged after it are lost at the next open.
TEST(DurabilityTest, FailedWalAppendDoesNotPoisonLaterCommits) {
    TempDir dir("walfail");
    table_id_t t;
    auto sm = openDb(dir.path());
    t = createTable(*sm, "T");
    insertRange(*sm, t, 0, 10);
    sm->checkpoint();
    auto walSize = std::filesystem::file_size(dir.path() + "/wal");
    // The next write can only put a part of its record on disk.
    ::signal(SIGXFSZ, SIG_IGN);
    rlimit old{};
    ::getrlimit(RLIMIT_FSIZE, &old);
    rlimit lim = old;
    lim.rlim_cur = walSize + 20;
    ::setrlimit(RLIMIT_FSIZE, &lim);
    EXPECT_THROW(insertRange(*sm, t, 10, 10), StorageException);
    ::setrlimit(RLIMIT_FSIZE, &old);
    // Later commits are acknowledged, so they must survive a crash.
    insertRange(*sm, t, 20, 10);
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    sm.reset(); // no checkpoint
    sm = openDb(dir.path());
    auto r = sm->beginReadOnly();
    auto rows = scanAll(*r, t, {cols[0].id});
    ASSERT_EQ(rows.size(), 20u);
    EXPECT_EQ(rows[10][0].get<int64_t>(), 20);
}

// DELTA codes are zigzag + 1 with 0 meaning NULL: a difference of exactly -2^63 wraps to the NULL code.
TEST(DurabilityTest, CompressionKeepsExtremeDifferences) {
    initGpu();
    std::vector<int64_t> values;
    for (int i = 0; i < 512; i++) {
        values.push_back(i % 2 ? std::numeric_limits<int64_t>::min() : 0);
    }
    auto col = int64Column(values);
    auto compressed = compressColumn(col->view());
    if (!compressed) {
        return; // not smaller: stays plain, nothing to lose
    }
    auto back = decompressColumn(*compressed);
    EXPECT_EQ(back->null_count(), 0);
    auto host = columnValues(back->view(), TypeID::INT64);
    for (int i = 0; i < 512; i++) {
        ASSERT_FALSE(host[i].isNull()) << i;
        EXPECT_EQ(host[i].get<int64_t>(), values[i]) << i;
    }
}

// the retry uses the same file names and must not overwrite them.
TEST(DurabilityTest, RetriedCheckpointKeepsEarlierFiles) {
    TempDir dir("retry");
    table_id_t t;
    auto sm = openDb(dir.path());
    t = createTable(*sm, "T");
    insertRange(*sm, t, 0, 100);
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    // The manifest of the first checkpoint cannot be written: its temporary name is taken.
    std::filesystem::create_directories(dir.path() + "/manifest-1.tmp");
    EXPECT_ANY_THROW(sm->checkpoint());
    std::filesystem::remove_all(dir.path() + "/manifest-1.tmp");
    // One more write to the same segment's `v`; the retry writes only that chunk.
    {
        auto w = sm->beginWrite();
        auto rows = int64Column({3});
        auto vals = int64Column({-3});
        w->updateProperty(t, rows->view(), cols[1].id, vals->view());
        sm->commit(*w);
    }
    sm->checkpoint();
    sm.reset();
    sm = openDb(dir.path());
    auto r = sm->beginReadOnly();
    auto rows = scanAll(*r, t, {cols[0].id, cols[1].id});
    ASSERT_EQ(rows.size(), 100u);
    EXPECT_EQ(rows[50][0].get<int64_t>(), 50);
    EXPECT_EQ(rows[3][1].get<int64_t>(), -3);
}

namespace {

std::unique_ptr<StorageManager> openHistoryDb(const std::string& path) {
    initGpu();
    StorageConfig config;
    config.path = path;
    config.segmentSizeLog2 = 20;
    config.checkpointOnClose = false;
    config.autoCheckpoint = false;
    config.keepHistory = true;
    return StorageManager::open(config);
}

} // namespace

// older manifest.
TEST(DurabilityTest, CrashBeforeWalArchiveKeepsHistory) {
    TempDir dir("archive");
    table_id_t t;
    int64_t third;
    std::vector<catalog::PropertyDefinition> cols;
    {
        auto sm = openHistoryDb(dir.path());
        t = createTable(*sm, "T");
        insertRange(*sm, t, 0, 1);
        sm->checkpoint(); // manifest-1, wal-1
        insertRange(*sm, t, 1, 1);
        third = sm->lastCommitTs();
        insertRange(*sm, t, 2, 1);
        sm->checkpoint(); // manifest-2, wal-2
        cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    }
    // On disk as if killed right after CURRENT named manifest-2.
    ASSERT_TRUE(std::filesystem::exists(dir.path() + "/wal-2"));
    std::filesystem::remove(dir.path() + "/wal");
    std::filesystem::rename(dir.path() + "/wal-2", dir.path() + "/wal");
    {
        auto sm = openHistoryDb(dir.path());
        insertRange(*sm, t, 3, 1);
        sm->checkpoint();
    }
    auto sm = openHistoryDb(dir.path());
    auto r = sm->beginReadOnlyAsOf(third);
    ASSERT_TRUE(r);
    EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 2u);
}

// commits. (Before, the log was closed first and every later commit was acknowledged unlogged.)
TEST(DurabilityTest, FailedWalArchiveKeepsLogging) {
    TempDir dir("archive2");
    auto sm = openHistoryDb(dir.path());
    auto t = createTable(*sm, "T");
    insertRange(*sm, t, 0, 1);
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    std::filesystem::create_directories(dir.path() + "/wal-1/in-the-way");
    sm->checkpoint();
    insertRange(*sm, t, 1, 1); // acknowledged
    sm.reset();                // "crash": no checkpoint
    std::filesystem::remove_all(dir.path() + "/wal-1");
    sm = openHistoryDb(dir.path());
    auto r = sm->beginReadOnly();
    EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 2u);
}

// than the last manifest, so the log written after it cannot be replayed on that manifest.
TEST(DurabilityTest, FailedCheckpointDoesNotPurgeHistory) {
    TempDir dir("purge");
    auto open = [&] {
        initGpu();
        StorageConfig config;
        config.path = dir.path();
        config.segmentSizeLog2 = 20;
        config.checkpointOnClose = false;
        config.autoCheckpoint = false;
        config.historyRetentionMicros = 1;
        return StorageManager::open(config);
    };
    auto sm = open();
    auto t = createTable(*sm, "T");
    {
        auto w = sm->beginWrite();
        w->addSystemVersioning(t);
        sm->commit(*w);
    }
    insertRange(*sm, t, 0, 20);
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    auto setAll = [&](int64_t value) {
        auto w = sm->beginWrite();
        std::vector<int64_t> rows, vals;
        for (int64_t i = 0; i < 20; i++) {
            rows.push_back(i);
            vals.push_back(value);
        }
        auto a = int64Column(rows);
        auto b = int64Column(vals);
        w->updateProperty(t, a->view(), cols[1].id, b->view());
        sm->commit(*w);
    };
    setAll(1);
    setAll(2);
    sm->checkpoint(); // manifest with history
    setAll(3);
    ::usleep(2000); // the versions above are past the retention
    std::filesystem::create_directories(dir.path() + "/manifest-2.tmp");
    EXPECT_ANY_THROW(sm->checkpoint());
    std::filesystem::remove_all(dir.path() + "/manifest-2.tmp");
    setAll(4); // appends to the history store at what the live state thinks is its end
    sm.reset();
    sm = open();
    auto r = sm->beginReadOnly();
    auto rows = scanAll(*r, t, {cols[1].id});
    ASSERT_EQ(rows.size(), 20u);
    EXPECT_EQ(rows[0][0].get<int64_t>(), 4);
}

// column; the next update of the table could not commit.
TEST(DurabilityTest, SequenceDefaultOnVersionedTable) {
    TempDir dir("seqhist");
    auto sm = openDb(dir.path());
    auto t = createTable(*sm, "T");
    {
        auto w = sm->beginWrite();
        w->addSystemVersioning(t);
        sm->commit(*w);
    }
    insertRange(*sm, t, 0, 5);
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    auto update = [&](property_id_t column, int64_t value) {
        auto w = sm->beginWrite();
        auto rows = int64Column({1});
        auto vals = int64Column({value});
        w->updateProperty(t, rows->view(), column, vals->view());
        sm->commit(*w);
    };
    update(cols[1].id, 100); // the history store has a row, so a tail segment later appends merge into
    {
        auto w = sm->beginWrite();
        catalog::SequenceDefinition seq;
        seq.name = "s";
        w->catalogForWrite().createSequence(seq);
        catalog::PropertyDefinition p("n", TypeID::INT64);
        p.defaultExpression = "nextval('s')";
        w->addProperty(t, p);
        sm->commit(*w);
    }
    update(cols[1].id, 200);
    sm.reset();
    sm = openDb(dir.path());
    auto r = sm->beginReadOnly();
    EXPECT_EQ(scanAll(*r, t, {cols[1].id})[1][0].get<int64_t>(), 200);
    auto id = r->catalog().getTable(t).findProperty("n")->id;
    EXPECT_EQ(scanAll(*r, t, {id})[4][0].get<int64_t>(), 5);
}

// Readers over consistent snapshots while a writer commits and checkpoints and the caches are emptied
// under them. Every snapshot has v + w == 0 on every row and the same value of v on all of them.
TEST(DurabilityTest, ReadersDuringCheckpointsAndEviction) {
    TempDir dir("stress");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 8;
    config.checkpointOnClose = false;
    config.autoCheckpoint = false;
    config.syncOnCommit = false;
    config.hostCacheBytes = 1 << 16;
    auto sm = StorageManager::open(config);
    catalog::NodeTableDefinition def;
    def.name = "T";
    def.properties.emplace_back("id", TypeID::INT64);
    def.properties.emplace_back("v", TypeID::INT64);
    def.properties.emplace_back("w", TypeID::INT64);
    def.primaryKey = "id";
    table_id_t t;
    std::vector<property_id_t> cols;
    const int64_t rows = 3000;
    std::vector<int64_t> ids;
    for (int64_t i = 0; i < rows; i++) {
        ids.push_back(i);
    }
    auto idColumn = int64Column(ids);
    {
        auto w = sm->beginWrite();
        t = w->createNodeTable(def);
        for (auto& p : w->catalog().getTable(t).properties) {
            cols.push_back(p.id);
        }
        auto zeros = int64Column(std::vector<int64_t>(rows, 0));
        w->insertNodes(t, cols, cudf::table_view({idColumn->view(), zeros->view(), zeros->view()}));
        sm->commit(*w);
    }
    std::atomic<bool> stop{false};
    std::atomic<int64_t> snapshots{0};
    std::atomic<int> failures{0};
    std::vector<std::thread> readers;
    for (int r = 0; r < 3; r++) {
        readers.emplace_back([&, r] {
            try {
                gpu::bindThread();
                while (!stop.load()) {
                    auto txn = sm->beginReadOnly();
                    int64_t expected = 0;
                    bool first = true;
                    for (int pass = 0; pass < 2 + r; pass++) {
                        auto all = scanAll(*txn, t, {cols[1], cols[2]});
                        if (all.size() != static_cast<size_t>(rows)) {
                            failures++;
                        }
                        for (auto& row : all) {
                            auto v = row[0].get<int64_t>();
                            if (first) {
                                expected = v;
                                first = false;
                            }
                            if (v != expected || row[1].get<int64_t>() != -v) {
                                failures++;
                            }
                        }
                    }
                    auto keys = int64Column({0, rows - 1, rows});
                    auto found = columnValues(txn->lookupPrimaryKey(t, keys->view())->view(), TypeID::INT64);
                    if (found[0] != i64(0) || found[1] != i64(rows - 1) || !found[2].isNull()) {
                        failures++;
                    }
                    snapshots++;
                }
            } catch (const std::exception& e) {
                ADD_FAILURE() << e.what();
                failures++;
            }
        });
    }
    auto start = std::chrono::steady_clock::now();
    int64_t value = 0;
    int64_t commits = 0;
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(8) && failures.load() == 0) {
        value++;
        {
            auto w = sm->beginWrite();
            auto v = int64Column(std::vector<int64_t>(rows, value));
            auto n = int64Column(std::vector<int64_t>(rows, -value));
            w->updateProperty(t, idColumn->view(), cols[1], v->view());
            w->updateProperty(t, idColumn->view(), cols[2], n->view());
            sm->commit(*w);
        }
        commits++;
        switch (commits % 4) {
        case 0: sm->checkpoint(); break;
        case 1: sm->bufferManager().shrinkTo(0); break;
        case 2: sm->releaseCachedMemory(); break;
        default: break;
        }
    }
    stop = true;
    for (auto& r : readers) {
        r.join();
    }
    EXPECT_EQ(failures.load(), 0);
    EXPECT_GT(snapshots.load(), 0);
    EXPECT_GT(commits, 0);
}

// Review W1 (2026-11-10): readers under eviction while a fourth thread keeps the GPU busy, so that a
// reader's kernels are still queued when it drops its pins and the main thread evicts the chunk and
// reuses the memory. Every scan must equal the unpressured one. (libcudf here runs on the legacy default
// stream, which orders the frees after the reads by itself; the test pins the protocol for builds with
// per-thread streams, where BufferManagerCache.EvictionWaitsForTheReadsOfADroppedPin shows the wait.)
TEST(DurabilityTest, ReadersUnderEvictionWithABusyGpu) {
    TempDir dir("busy");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 8;
    config.checkpointOnClose = false;
    config.autoCheckpoint = false;
    config.syncOnCommit = false;
    config.hostCacheBytes = 1024; // no chunk fits: eviction frees the GPU copy outright
    auto sm = StorageManager::open(config);
    catalog::NodeTableDefinition def;
    def.name = "T";
    def.properties.emplace_back("id", TypeID::INT64);
    def.properties.emplace_back("v", TypeID::INT64);
    def.properties.emplace_back("w", TypeID::INT64);
    def.primaryKey = "id";
    table_id_t t;
    std::vector<property_id_t> cols;
    const int64_t rows = 3000;
    {
        std::vector<int64_t> ids, vs, ws;
        for (int64_t i = 0; i < rows; i++) {
            ids.push_back(i);
            vs.push_back(i * 7);
            ws.push_back(-i * 7);
        }
        auto w = sm->beginWrite();
        t = w->createNodeTable(def);
        for (auto& p : w->catalog().getTable(t).properties) {
            cols.push_back(p.id);
        }
        auto id = int64Column(ids), v = int64Column(vs), x = int64Column(ws);
        w->insertNodes(t, cols, cudf::table_view({id->view(), v->view(), x->view()}));
        sm->commit(*w);
    }
    sm->checkpoint(); // the chunks are in files: evictable
    std::vector<std::vector<Value>> expected;
    {
        auto txn = sm->beginReadOnly();
        expected = scanAll(*txn, t, {cols[0], cols[1], cols[2]});
    }
    ASSERT_EQ(expected.size(), static_cast<size_t>(rows));
    std::atomic<bool> stop{false};
    std::atomic<int64_t> snapshots{0};
    std::atomic<int> failures{0};
    std::thread busy([&] {
        gpu::bindThread();
        while (!stop.load()) {
            keepGpuBusy(20);
            gpu::stream().sync();
        }
    });
    std::vector<std::thread> readers;
    for (int r = 0; r < 3; r++) {
        readers.emplace_back([&] {
            try {
                gpu::bindThread();
                while (!stop.load()) {
                    auto txn = sm->beginReadOnly();
                    auto all = scanAll(*txn, t, {cols[0], cols[1], cols[2]});
                    if (all.size() != expected.size()) {
                        failures++;
                    } else {
                        for (size_t i = 0; i < all.size(); i++) {
                            if (all[i][0] != expected[i][0] || all[i][1] != expected[i][1] || all[i][2] != expected[i][2]) {
                                failures++;
                                break;
                            }
                        }
                    }
                    snapshots++;
                }
            } catch (const std::exception& e) {
                ADD_FAILURE() << e.what();
                failures++;
            }
        });
    }
    gpu::bindThread();
    auto start = std::chrono::steady_clock::now();
    int rounds = 0;
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(3) && failures.load() == 0) {
        if (rounds++ % 2 == 0) {
            sm->bufferManager().shrinkTo(0);
        } else {
            sm->releaseCachedMemory();
        }
        // Takes the freed memory on this thread's stream and overwrites it.
        auto garbage = int64Column(std::vector<int64_t>(rows, 0x5A5A5A5A5A5A5A5A));
        gpu::stream().sync();
    }
    stop = true;
    busy.join();
    for (auto& r : readers) {
        r.join();
    }
    EXPECT_EQ(failures.load(), 0);
    EXPECT_GT(snapshots.load(), 0);
}

// Review M5 (2026-11-10): the header was upgraded before the manifest and the log were known to load, so
// a replay that failed (a corrupted record, by default an error) left a database no older build could
// open any more. The header is written once recovery succeeded.
TEST(DurabilityTest, HeaderIsUpgradedOnlyAfterRecovery) {
    TempDir dir("upgrade");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.autoCheckpoint = false;
    config.checkpointOnClose = false;
    config.syncOnCommit = false;
    std::vector<uint64_t> ends;
    table_id_t t;
    {
        auto sm = StorageManager::open(config);
        t = createTable(*sm, "T");
        for (int i = 0; i < 3; i++) {
            insertRange(*sm, t, i, 1);
            ends.push_back(std::filesystem::file_size(dir.path() + "/wal"));
        }
    }
    // The header of an older format on this database: the steps up to the current version rewrite no file.
    auto header = DatabaseHeader::read(dir.path());
    header.storageVersion = 4;
    header.write(dir.path());
    // A byte of the payload of the second insert, with a whole record after it: corruption, not a torn tail.
    const auto damage = [&](char value) {
        std::fstream wal(dir.path() + "/wal", std::ios::binary | std::ios::in | std::ios::out);
        wal.seekp(static_cast<std::streamoff>(ends[0] + 40));
        wal.write(&value, 1);
    };
    char original = 0;
    {
        std::ifstream wal(dir.path() + "/wal", std::ios::binary);
        wal.seekg(static_cast<std::streamoff>(ends[0] + 40));
        wal.read(&original, 1);
    }
    damage(static_cast<char>(original ^ 0x5A));
    config.upgradeStorage = true;
    EXPECT_THROW(StorageManager::open(config), StorageException);
    EXPECT_EQ(DatabaseHeader::read(dir.path()).storageVersion, 4u); // still the old build's
    damage(original);
    {
        auto sm = StorageManager::open(config);
        auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
        EXPECT_EQ(scanAll(*sm->beginReadOnly(), t, {cols[0].id}).size(), 3u);
    }
    EXPECT_EQ(DatabaseHeader::read(dir.path()).storageVersion, STORAGE_VERSION);
}

// A WAL larger than the caches spills during replay; recovery then wiped the spill directory, taking
// the only copy of chunks it had just rebuilt.
TEST(DurabilityTest, ChunksSpilledDuringReplaySurviveRecovery) {
    TempDir dir("replayspill");
    auto open = [&] {
        initGpu();
        StorageConfig config;
        config.path = dir.path();
        config.segmentSizeLog2 = 10;
        config.checkpointOnClose = false;
        config.autoCheckpoint = false;
        config.syncOnCommit = false;
        config.gpuCacheBytes = 32 << 10;
        config.hostCacheBytes = 64 << 10;
        return StorageManager::open(config);
    };
    table_id_t t;
    std::vector<catalog::PropertyDefinition> cols;
    {
        auto sm = open();
        t = createTable(*sm, "T");
        for (int64_t i = 0; i < 40; i++) {
            insertRange(*sm, t, i * 1024, 1024);
        }
        cols = sm->beginReadOnly()->catalog().getTable(t).properties;
        EXPECT_GT(sm->bufferManager().stats().spills, 0u);
    }
    auto sm = open();
    EXPECT_GT(sm->bufferManager().stats().spills, 0u);
    auto r = sm->beginReadOnly();
    auto rows = scanAll(*r, t, {cols[0].id, cols[1].id});
    ASSERT_EQ(rows.size(), 40u * 1024);
    EXPECT_EQ(rows[12345][1].get<int64_t>(), 123450);
}

// A commit is durable once its record is in the WAL; an automatic checkpoint failing right after it
// (here: the data directory is not writable) must not report the commit as failed.
TEST(DurabilityTest, FailedAutoCheckpointDoesNotFailTheCommit) {
    TempDir dir("autockpt");
    auto open = [&] {
        initGpu();
        StorageConfig config;
        config.path = dir.path();
        config.segmentSizeLog2 = 20;
        config.checkpointOnClose = false;
        config.autoCheckpoint = true;
        config.checkpointWalBytes = 1;
        return StorageManager::open(config);
    };
    auto sm = open();
    auto t = createTable(*sm, "T");
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    namespace fs = std::filesystem;
    fs::permissions(dir.path() + "/data", fs::perms::owner_read | fs::perms::owner_exec);
    // G-16: the failure is said in the log (the first and every 64th of the process), not swallowed.
    std::mutex logMutex;
    std::vector<std::string> warnings;
    setLogSink([&](LogLevel level, const std::string&, const std::string& message) {
        if (level == LogLevel::Warn) {
            std::lock_guard lock(logMutex);
            warnings.push_back(message);
        }
    });
    EXPECT_NO_THROW(insertRange(*sm, t, 0, 10));
    for (int64_t i = 0; i < 64; i++) {
        EXPECT_NO_THROW(insertRange(*sm, t, 100 + i, 1));
    }
    EXPECT_TRUE(sm->waitForAutoCheckpoint(std::chrono::seconds(60))); // KERN-B9: on a background thread
    setLogSink({});
    EXPECT_TRUE(std::any_of(warnings.begin(), warnings.end(), [](const std::string& m) {
        return m.find("Automatic checkpoint") != std::string::npos && m.find("failed") != std::string::npos;
    }));
    fs::permissions(dir.path() + "/data", fs::perms::owner_all);
    {
        auto r = sm->beginReadOnly();
        EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 74u);
    }
    sm.reset();
    sm = open();
    auto r = sm->beginReadOnly();
    EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 74u);
}

// Review KERN-B9 (2026-11-19): after a failed automatic checkpoint every later commit tried a full checkpoint
// again. Now the next attempt waits 2^(k-1) s or until the WAL has doubled: over 40 commits that each wait for
// the background thread, a few attempts, the rest skipped. CHECKPOINT still runs at once and resets the backoff.
TEST(DurabilityTest, FailedAutoCheckpointBacksOff) {
    TempDir dir("autockptBackoff");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 20;
    config.checkpointOnClose = false;
    config.autoCheckpoint = true;
    config.checkpointWalBytes = 1;
    auto sm = StorageManager::open(config);
    auto t = createTable(*sm, "T");
    ASSERT_TRUE(sm->waitForAutoCheckpoint(std::chrono::seconds(60)));
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    namespace fs = std::filesystem;
    fs::permissions(dir.path() + "/data", fs::perms::owner_read | fs::perms::owner_exec);
    std::atomic<int> warnings{0};
    setLogSink([&](LogLevel level, const std::string&, const std::string& message) {
        if (level == LogLevel::Warn && message.find("Automatic checkpoint") != std::string::npos) {
            warnings++;
        }
    });
    const auto before = sm->autoCheckpointStats();
    constexpr int N = 40;
    for (int64_t i = 0; i < N; i++) {
        EXPECT_NO_THROW(insertRange(*sm, t, 100 + i, 1));
        ASSERT_TRUE(sm->waitForAutoCheckpoint(std::chrono::seconds(60)));
    }
    setLogSink({});
    const auto after = sm->autoCheckpointStats();
    const auto failures = after.failures - before.failures;
    const auto skipped = after.backoffSkips - before.backoffSkips;
    // Without the backoff: N failures. With it: one per doubling of the WAL (~log2 N) plus one per expired delay.
    EXPECT_GE(failures, 1u);
    EXPECT_LE(failures, 12u) << "skipped " << skipped;
    EXPECT_GE(skipped, static_cast<uint64_t>(N) - failures - 1);
    EXPECT_EQ(static_cast<uint64_t>(warnings.load()), failures); // one line per backoff step
    EXPECT_EQ(after.failuresInARow, failures);
    // CHECKPOINT is not held back by the backoff, and its success resets it.
    fs::permissions(dir.path() + "/data", fs::perms::owner_all);
    EXPECT_NO_THROW(sm->checkpoint());
    EXPECT_EQ(sm->autoCheckpointStats().failuresInARow, 0u);
    insertRange(*sm, t, 1000, 1);
    ASSERT_TRUE(sm->waitForAutoCheckpoint(std::chrono::seconds(60)));
    EXPECT_EQ(sm->autoCheckpointStats().failures, after.failures);
    EXPECT_EQ(sm->autoCheckpointStats().runs, after.runs + 1);
    sm.reset();
    sm = StorageManager::open(config);
    EXPECT_EQ(scanAll(*sm->beginReadOnly(), t, {cols[0].id}).size(), static_cast<size_t>(N) + 1);
}

// Review KERN-B9: the commit that crossed the threshold ran the whole checkpoint on its client's thread. Now the
// checkpoint runs on the background thread and the commit returns first; closing during that checkpoint waits for
// it, and a reopen has every row.
TEST(DurabilityTest, AutoCheckpointRunsOffTheCommittingThread) {
    TempDir dir("autockptThread");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 20;
    config.checkpointOnClose = false;
    config.autoCheckpoint = true;
    config.checkpointWalBytes = 1;
    auto sm = StorageManager::open(config);
    std::mutex m;
    std::condition_variable cv;
    bool started = false, release = false;
    std::thread::id ranOn;
    sm->setAutoCheckpointHookForTests([&] {
        std::unique_lock lock(m);
        ranOn = std::this_thread::get_id();
        started = true;
        cv.notify_all();
        // Held until the commit below has returned (bounded, so a failure cannot hang the test).
        cv.wait_for(lock, std::chrono::seconds(30), [&] { return release; });
    });
    auto t = createTable(*sm, "T"); // returns while the checkpoint is held in the hook
    {
        std::unique_lock lock(m);
        ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(30), [&] { return started; }));
        EXPECT_NE(ranOn, std::this_thread::get_id());
        release = true;
        cv.notify_all();
    }
    ASSERT_TRUE(sm->waitForAutoCheckpoint(std::chrono::seconds(60)));
    EXPECT_GE(sm->autoCheckpointStats().runs, 1u);
    EXPECT_EQ(sm->autoCheckpointStats().failures, 0u);
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    // Close while a checkpoint is in the background: the hook sleeps, the destructor waits for it.
    {
        std::lock_guard lock(m);
        started = false;
        release = false;
    }
    sm->setAutoCheckpointHookForTests([&] {
        {
            std::lock_guard lock(m);
            started = true;
        }
        cv.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    });
    insertRange(*sm, t, 0, 1000);
    {
        std::unique_lock lock(m);
        ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(30), [&] { return started; }));
    }
    sm.reset();
    EXPECT_EQ(std::filesystem::file_size(std::filesystem::path(dir.path()) / "wal"), 24u); // the checkpoint finished before the close
    config.autoCheckpoint = false;
    sm = StorageManager::open(config);
    auto rows = scanAll(*sm->beginReadOnly(), t, {cols[0].id, cols[1].id});
    ASSERT_EQ(rows.size(), 1000u);
    EXPECT_EQ(rows[999][1].get<int64_t>(), 9990);
}

// KERN-B9 review P2: the background checkpoint tried the writer slot without waiting every 50 ms, while writers
// waiting in beginWrite took it the moment it was released, so under steady writer contention the checkpoint could
// starve and the WAL grow without bound. After a second of finding the slot taken, the checkpoint goes next.
TEST(DurabilityTest, AutoCheckpointIsNotStarvedByWriters) {
    TempDir dir("autockptStarve");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 20;
    config.checkpointOnClose = false;
    config.autoCheckpoint = true;
    config.checkpointWalBytes = 1;
    auto sm = StorageManager::open(config);
    auto t = createTable(*sm, "T");
    ASSERT_TRUE(sm->waitForAutoCheckpoint(std::chrono::seconds(60)));
    auto layout = sm->beginReadOnly()->catalog().getTable(t).properties;
    const auto before = sm->autoCheckpointStats();
    // The background thread reacts 30 ms late to each attempt, so it rarely catches the instant between one
    // writer's commit and the next waiting writer's start. (It still does now and then through wake-up latency:
    // run before the fix, this test got its two checkpoints in about 3.5 s; the last check below is what fails.)
    sm->setAutoCheckpointHookForTests([] { std::this_thread::sleep_for(std::chrono::milliseconds(30)); });
    std::atomic<bool> stop{false};
    std::atomic<int64_t> committed{0}, nextId{0};
    std::atomic<int> errors{0};
    auto writer = [&] {
        gpu::bindThread();
        while (!stop) {
            try {
                // Held a little while, like a statement, so the slot is nearly always taken.
                auto w = sm->beginWrite(std::chrono::milliseconds(5000));
                const int64_t id = nextId++;
                auto a = int64Column({id});
                auto b = int64Column({id * 10});
                w->insertNodes(t, {layout[0].id, layout[1].id}, cudf::table_view({a->view(), b->view()}));
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                sm->commit(*w);
                committed++;
            } catch (const TransactionException&) {
                // a wait timed out (the checkpoint went first): try again
            } catch (const std::exception&) {
                errors++;
                return;
            }
        }
    };
    std::thread w1(writer), w2(writer);
    // Writers keep the slot busy; the automatic checkpoint must still get through within a few seconds.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (sm->autoCheckpointStats().runs < before.runs + 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    stop = true;
    w1.join();
    w2.join();
    const auto after = sm->autoCheckpointStats();
    EXPECT_GE(after.runs, before.runs + 2) << "busy skips " << after.busySkips - before.busySkips << ", commits "
                                           << committed.load();
    EXPECT_EQ(after.failures, before.failures);
    EXPECT_EQ(errors.load(), 0);
    EXPECT_GE(after.wantedRuns, before.wantedRuns + 1); // at least one took the slot ahead of the writers
    ASSERT_TRUE(sm->waitForAutoCheckpoint(std::chrono::seconds(60)));
    sm.reset();
    config.autoCheckpoint = false;
    sm = StorageManager::open(config);
    EXPECT_EQ(scanAll(*sm->beginReadOnly(), t, {layout[0].id}).size(), static_cast<size_t>(committed.load()));
}

// Review KERN-A2/A3 (2026-11-19): on a full disk the manifest, CURRENT or a data file could be cut short
// without an error (std::ofstream lost the ENOSPC of its final flush; cuDF's sink is not known to report
// it), and the checkpoint then dropped the WAL. Each injected failure must fail the checkpoint, keep the
// old CURRENT and the log, and leave a database that reopens with every committed row.
TEST(DurabilityTest, FailedMetadataOrDataWriteKeepsTheOldCheckpoint) {
    namespace fs = std::filesystem;
    TempDir dir("fullDisk");
    auto sm = openDb(dir.path());
    auto t = createTable(*sm, "T");
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    insertRange(*sm, t, 0, 100);
    sm->checkpoint(); // manifest-1
    auto readCurrent = [&] {
        std::ifstream in(dir.path() + "/CURRENT");
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    const auto current = readCurrent();
    ASSERT_EQ(current, "manifest-1\n");
    int64_t rows = 100;
    for (const char* fault : {"parquet", "manifest-2", "CURRENT"}) {
        SCOPED_TRACE(fault);
        insertRange(*sm, t, rows, 50);
        rows += 50;
        storageFailWriteOf(fault);
        EXPECT_THROW(sm->checkpoint(), StorageException);
        storageFailWriteOf("");
        EXPECT_EQ(readCurrent(), current);
        EXPECT_GT(sm->walBytes(), 0u);
        for (auto& entry : fs::directory_iterator(dir.path())) {
            EXPECT_NE(entry.path().extension(), ".tmp") << entry.path();
        }
        sm.reset();
        sm = openDb(dir.path());
        auto r = sm->beginReadOnly();
        auto all = scanAll(*r, t, {cols[0].id, cols[1].id});
        ASSERT_EQ(all.size(), static_cast<size_t>(rows));
        EXPECT_EQ(all.back()[1].get<int64_t>(), (rows - 1) * 10);
    }
    sm->checkpoint();
    sm.reset();
    sm = openDb(dir.path());
    EXPECT_EQ(scanAll(*sm->beginReadOnly(), t, {cols[0].id}).size(), static_cast<size_t>(rows));
    // KERN-D1: the header goes through the same checked write; a failed one keeps the old header.
    sm.reset();
    auto header = DatabaseHeader::read(dir.path());
    auto changed = header;
    changed.writtenBy = "0.0.0-test";
    storageFailWriteOf(HEADER_FILE);
    EXPECT_THROW(changed.write(dir.path()), StorageException);
    storageFailWriteOf("");
    EXPECT_EQ(DatabaseHeader::read(dir.path()).writtenBy, header.writtenBy);
}

// Review of fix-ckpt: after a failed manifest or CURRENT write the chunks point at data files no manifest
// names; a second checkpoint in the same process (no reopen) must publish them, and a reopen read them.
TEST(DurabilityTest, CheckpointAfterAFailedOneInTheSameProcess) {
    TempDir dir("retryInProcess");
    auto sm = openDb(dir.path());
    auto t = createTable(*sm, "T");
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    insertRange(*sm, t, 0, 100);
    sm->checkpoint(); // manifest-1
    int64_t rows = 100;
    int number = 2;
    for (const char* fault : {"manifest", "CURRENT"}) {
        SCOPED_TRACE(fault);
        insertRange(*sm, t, rows, 50);
        rows += 50;
        storageFailWriteOf(std::string(fault) == "CURRENT" ? "CURRENT" : "manifest-" + std::to_string(number));
        EXPECT_THROW(sm->checkpoint(), StorageException);
        storageFailWriteOf("");
        insertRange(*sm, t, rows, 50);
        rows += 50;
        sm->checkpoint();
        number++;
        sm.reset();
        sm = openDb(dir.path());
        auto all = scanAll(*sm->beginReadOnly(), t, {cols[0].id, cols[1].id});
        ASSERT_EQ(all.size(), static_cast<size_t>(rows));
        EXPECT_EQ(all.back()[1].get<int64_t>(), (rows - 1) * 10);
    }
}

// Review of fix-ckpt: once CURRENT is renamed the checkpoint is what a reopen finds. A directory fsync
// failing after that rename used to fail the checkpoint, so a bulk commit was reported failed and undone
// in memory, yet came back after a reopen. Now the commit succeeds and the log is kept.
TEST(DurabilityTest, FailedDirectorySyncAfterCurrentDoesNotFailTheCommit) {
    TempDir dir("dirSync");
    auto open = [&](bool bulk) {
        initGpu();
        StorageConfig config;
        config.path = dir.path();
        config.segmentSizeLog2 = 20;
        config.checkpointOnClose = false;
        config.autoCheckpoint = false;
        if (bulk) {
            config.bulkCommitBytes = 200; // the inserts below commit by checkpoint
        }
        return StorageManager::open(config);
    };
    auto sm = open(true);
    auto t = createTable(*sm, "T");
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    insertRange(*sm, t, 0, 100);
    storageFailWriteOf("dir:CURRENT");
    EXPECT_NO_THROW(insertRange(*sm, t, 100, 100));
    storageFailWriteOf("");
    EXPECT_EQ(scanAll(*sm->beginReadOnly(), t, {cols[0].id}).size(), 200u);
    sm.reset();
    sm = open(false);
    EXPECT_EQ(scanAll(*sm->beginReadOnly(), t, {cols[0].id}).size(), 200u);
    // A plain checkpoint with the same failure: no error, the log stays.
    {
        auto w = sm->beginWrite();
        auto ids = int64Column({7});
        auto vals = int64Column({-7});
        w->updateProperty(t, ids->view(), cols[1].id, vals->view());
        sm->commit(*w);
    }
    storageFailWriteOf("dir:CURRENT");
    EXPECT_NO_THROW(sm->checkpoint());
    storageFailWriteOf("");
    EXPECT_GT(sm->walBytes(), 0u);
    sm.reset();
    sm = open(false);
    auto all = scanAll(*sm->beginReadOnly(), t, {cols[0].id, cols[1].id});
    ASSERT_EQ(all.size(), 200u);
    EXPECT_EQ(all[7][1].get<int64_t>(), -7);
    EXPECT_EQ(all[199][1].get<int64_t>(), 1990);
}

// A damaged record header in the middle of the WAL, with commits behind it, is corruption, not a torn
// tail: opening silently dropped every commit from there on.
TEST(DurabilityTest, DamagedWalHeaderIsNotATornTail) {
    for (bool damageLength : {false, true}) {
        TempDir dir("walheader");
        table_id_t t;
        std::vector<catalog::PropertyDefinition> cols;
        size_t firstRecords;
        {
            auto sm = openDb(dir.path());
            t = createTable(*sm, "T");
            insertRange(*sm, t, 0, 1);
            cols = sm->beginReadOnly()->catalog().getTable(t).properties;
            firstRecords = std::filesystem::file_size(dir.path() + "/wal");
            insertRange(*sm, t, 1, 1);
            insertRange(*sm, t, 2, 1);
        }
        {
            std::fstream wal(dir.path() + "/wal", std::ios::binary | std::ios::in | std::ios::out);
            // Record header: magic u32, payload length u64, ...
            wal.seekp(static_cast<std::streamoff>(firstRecords + (damageLength ? 11 : 0)));
            char byte = static_cast<char>(0x7F);
            wal.write(&byte, 1);
        }
        EXPECT_THROW(openDb(dir.path()), StorageException) << damageLength;
        // Asked to keep what is there: the commits before the damage.
        initGpu();
        StorageConfig config;
        config.path = dir.path();
        config.segmentSizeLog2 = 20;
        config.checkpointOnClose = false;
        config.autoCheckpoint = false;
        config.throwOnWalReplayFailure = false;
        auto sm = StorageManager::open(config);
        auto r = sm->beginReadOnly();
        EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 1u);
    }
}

// The last record of the log, with nothing behind it. A crash leaves a prefix of it, or zeros where the
// file system had not written yet; anything else is damage, and that commit may have been acknowledged.
// Decision S32. Record header: magic u32, payload length u64, crc u32, commit time i64.
TEST(DurabilityTest, DamagedLastWalRecordIsNotATornTail) {
    struct Shape {
        const char* name;
        std::function<void(const std::string& wal, uint64_t start, uint64_t end)> apply;
        bool damage;
    };
    const auto flip = [](uint64_t at) {
        return [at](const std::string& wal, uint64_t start, uint64_t) {
            std::fstream f(wal, std::ios::binary | std::ios::in | std::ios::out);
            f.seekg(static_cast<std::streamoff>(start + at));
            char value = 0;
            f.get(value);
            f.seekp(static_cast<std::streamoff>(start + at));
            value = static_cast<char>(value ^ 0x5A);
            f.write(&value, 1);
        };
    };
    const auto cut = [](uint64_t keep) {
        return [keep](const std::string& wal, uint64_t start, uint64_t) { std::filesystem::resize_file(wal, start + keep); };
    };
    // The tail from a sector boundary on reads as zeros, or the whole record does.
    const auto zeros = [](bool whole) {
        return [whole](const std::string& wal, uint64_t start, uint64_t end) {
            const uint64_t from = whole ? start : ((start + 600) / 512 + 1) * 512;
            ASSERT_LT(from, end);
            std::fstream f(wal, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(static_cast<std::streamoff>(from));
            const std::string nothing(end - from, '\0');
            f.write(nothing.data(), static_cast<std::streamsize>(nothing.size()));
        };
    };
    const std::vector<Shape> shapes = {
        {"magic number", flip(0), true},
        {"checksum", flip(12), true},
        {"commit time", flip(16), true},
        {"payload", flip(40), true},
        {"length, shorter", flip(4), true},
        {"torn inside the magic number", cut(2), false},
        {"torn inside the header", cut(10), false},
        {"torn after the header", cut(24), false},
        {"torn in the payload", cut(100), false},
        {"all zeros", zeros(true), false},
        {"zeros from a sector on", zeros(false), false},
        // The limit: a length past the end of the file is what a torn record looks like.
        {"length, longer (limit: reads as torn)", flip(10), false},
    };
    for (const auto& shape : shapes) {
        SCOPED_TRACE(shape.name);
        TempDir dir("wallast");
        table_id_t t;
        std::vector<catalog::PropertyDefinition> cols;
        uint64_t start, end;
        {
            auto sm = openDb(dir.path());
            t = createTable(*sm, "T");
            insertRange(*sm, t, 0, 1);
            cols = sm->beginReadOnly()->catalog().getTable(t).properties;
            start = std::filesystem::file_size(dir.path() + "/wal");
            insertRange(*sm, t, 1, 1000);
            end = std::filesystem::file_size(dir.path() + "/wal");
        }
        ASSERT_GT(end - start, 2048u);
        shape.apply(dir.path() + "/wal", start, end);
        if (shape.damage) {
            EXPECT_THROW(openDb(dir.path()), StorageException);
            continue;
        }
        auto sm = openDb(dir.path());
        auto r = sm->beginReadOnly();
        EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 1u);
    }
}

// Without history a checkpoint drops the log. History turned on later has manifests kept from before, with
// commits between them nobody can replay: AS OF in there is not available, not the older manifest's state.
TEST(DurabilityTest, HistoryTurnedOnLaterDoesNotAnswerFromAnOldManifest) {
    TempDir dir("historylater");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 20;
    config.autoCheckpoint = false;
    config.checkpointOnClose = false;
    config.manifestsToKeep = 3;
    table_id_t t;
    std::vector<catalog::PropertyDefinition> cols;
    std::vector<int64_t> commits;
    {
        auto sm = StorageManager::open(config);
        t = createTable(*sm, "T");
        cols = sm->beginReadOnly()->catalog().getTable(t).properties;
        insertRange(*sm, t, 0, 1);
        commits.push_back(sm->lastCommitTs());
        sm->checkpoint(); // manifest-1
        insertRange(*sm, t, 1, 1);
        commits.push_back(sm->lastCommitTs());
        insertRange(*sm, t, 2, 1);
        commits.push_back(sm->lastCommitTs());
        sm->checkpoint(); // manifest-2
    }
    EXPECT_TRUE(std::filesystem::exists(dir.path() + "/manifest-1"));
    config.keepHistory = true;
    auto sm = StorageManager::open(config);
    EXPECT_EQ(sm->beginReadOnlyAsOf(commits[1]), nullptr);
    // The present and what comes after go on as usual.
    auto now = sm->beginReadOnlyAsOf(commits[2]);
    ASSERT_NE(now, nullptr);
    EXPECT_EQ(scanAll(*now, t, {cols[0].id}).size(), 3u);
    insertRange(*sm, t, 3, 1);
    const auto later = sm->lastCommitTs();
    insertRange(*sm, t, 4, 1);
    sm->checkpoint(); // manifest-3, with its log archived
    now.reset();
    sm.reset();
    sm = StorageManager::open(config);
    auto r = sm->beginReadOnlyAsOf(later);
    ASSERT_NE(r, nullptr);
    EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 4u);
    EXPECT_EQ(sm->beginReadOnlyAsOf(commits[1]), nullptr);
}

// On, off and on again: the checkpoints in between kept no log either.
TEST(DurabilityTest, HistoryTurnedOffAndOnAgainDoesNotAnswerFromAnOldManifest) {
    TempDir dir("historyflip");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 20;
    config.autoCheckpoint = false;
    config.checkpointOnClose = false;
    config.manifestsToKeep = 4;
    config.keepHistory = true;
    table_id_t t;
    int64_t between;
    {
        auto sm = StorageManager::open(config);
        t = createTable(*sm, "T");
        insertRange(*sm, t, 0, 1);
        sm->checkpoint(); // manifest-1 and wal-1
    }
    config.keepHistory = false;
    {
        auto sm = StorageManager::open(config);
        insertRange(*sm, t, 1, 1);
        between = sm->lastCommitTs();
        insertRange(*sm, t, 2, 1);
        sm->checkpoint(); // manifest-2, its log dropped
    }
    config.keepHistory = true;
    auto sm = StorageManager::open(config);
    EXPECT_EQ(sm->beginReadOnlyAsOf(between), nullptr);
}

// The same with the crash this archiving is there for: no commit between two manifests leaves an empty
// log, which says so, and AS OF between them answers.
TEST(DurabilityTest, EmptyLogBetweenTwoManifestsIsArchived) {
    TempDir dir("emptylog");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 20;
    config.autoCheckpoint = false;
    config.checkpointOnClose = false;
    config.keepHistory = true;
    table_id_t t;
    std::vector<catalog::PropertyDefinition> cols;
    int64_t commit;
    {
        auto sm = StorageManager::open(config);
        t = createTable(*sm, "T");
        cols = sm->beginReadOnly()->catalog().getTable(t).properties;
        insertRange(*sm, t, 0, 1);
        commit = sm->lastCommitTs();
        sm->checkpoint();
        sm->checkpoint();
    }
    // As if the second checkpoint died before archiving its empty log.
    if (std::filesystem::exists(dir.path() + "/manifest-2")) {
        std::filesystem::remove(dir.path() + "/wal-2");
    }
    auto sm = StorageManager::open(config);
    auto r = sm->beginReadOnlyAsOf(commit);
    ASSERT_NE(r, nullptr);
    EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 1u);
}

// A commit time damaged on disk: recovery would skip the commit as already in the manifest, or apply it
// under a wrong time. The record's checksum covers it (storage format 3).
TEST(DurabilityTest, DamagedCommitTimeIsDetected) {
    // Record header: magic u32, payload length u64, crc u32, commit time i64.
    for (const int byte : {16, 23}) {
        TempDir dir("walcommitts");
        size_t firstRecords;
        {
            auto sm = openDb(dir.path());
            auto t = createTable(*sm, "T");
            insertRange(*sm, t, 0, 1);
            firstRecords = std::filesystem::file_size(dir.path() + "/wal");
            insertRange(*sm, t, 1, 1);
            insertRange(*sm, t, 2, 1);
        }
        {
            std::fstream wal(dir.path() + "/wal", std::ios::binary | std::ios::in | std::ios::out);
            wal.seekp(static_cast<std::streamoff>(firstRecords + byte));
            char value = static_cast<char>(0xFF);
            wal.write(&value, 1);
        }
        EXPECT_THROW(openDb(dir.path()), StorageException) << byte;
    }
}

// AS OF replays an archived log from the manifest before it. Damage there must not stop the replay
// quietly: the answer would be an older state.
// K-3: also the last record zeroed, as a file system that published the size before the data leaves it.
// The live log reads that as a torn write (secdisk S32); an archived log was whole, so it is damage.
TEST(DurabilityTest, DamagedArchivedLogFailsAsOf) {
    enum Damage { FLIP, TRUNCATE, ZEROED };
    for (const Damage damage : {FLIP, TRUNCATE, ZEROED}) {
        const bool truncate = damage != FLIP; // the last record is gone either way
        TempDir dir("asofdamage");
        initGpu();
        StorageConfig config;
        config.path = dir.path();
        config.segmentSizeLog2 = 20;
        config.autoCheckpoint = false;
        config.checkpointOnClose = false;
        config.keepHistory = true;
        table_id_t t;
        std::vector<catalog::PropertyDefinition> cols;
        std::vector<int64_t> commits;
        std::vector<uint64_t> ends; // of each commit's record in the log
        {
            auto sm = StorageManager::open(config);
            t = createTable(*sm, "T");
            cols = sm->beginReadOnly()->catalog().getTable(t).properties;
            for (int i = 0; i < 5; i++) {
                insertRange(*sm, t, i, 1);
                commits.push_back(sm->lastCommitTs());
                ends.push_back(std::filesystem::file_size(dir.path() + "/wal"));
            }
            sm->checkpoint();
            insertRange(*sm, t, 5, 1);
        }
        const auto archive = dir.path() + "/wal-1";
        ASSERT_TRUE(std::filesystem::exists(archive));
        const auto rowsAt = [&](StorageManager& sm, int64_t ts) {
            auto r = sm.beginReadOnlyAsOf(ts);
            return r ? scanAll(*r, t, {cols[0].id}).size() : size_t{9999};
        };
        {
            auto sm = StorageManager::open(config);
            EXPECT_EQ(rowsAt(*sm, commits[3]), 4u);
        }
        if (damage == TRUNCATE) {
            // The tail of the last record, as a copy cut short would leave it.
            std::filesystem::resize_file(archive, ends[4] - 3);
        } else if (damage == ZEROED) {
            std::fstream wal(archive, std::ios::binary | std::ios::in | std::ios::out);
            wal.seekp(static_cast<std::streamoff>(ends[3]));
            const std::vector<char> zeros(ends[4] - ends[3], 0);
            wal.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        } else {
            // A byte of the payload of the fourth insert.
            std::fstream wal(archive, std::ios::binary | std::ios::in | std::ios::out);
            wal.seekp(static_cast<std::streamoff>(ends[2] + 40));
            char value = static_cast<char>(0x5A);
            wal.write(&value, 1);
        }
        auto sm = StorageManager::open(config);
        // Before the damage, with a whole record after it to say where the state ends: still known.
        EXPECT_EQ(rowsAt(*sm, commits[truncate ? 2 : 1]), truncate ? 3u : 2u);
        // At or after the damage the log cannot say.
        EXPECT_THROW(rowsAt(*sm, commits[3]), StorageException) << damage;
        EXPECT_THROW(rowsAt(*sm, commits[truncate ? 3 : 2]), StorageException) << damage;
        // The last commit before the checkpoint is the manifest's own state.
        EXPECT_EQ(rowsAt(*sm, commits[4]), 5u);
    }
}

// Review M4 (2026-11-10): with throwOnWalReplayFailure = false the log is truncated after a corrupted
// record and later archived as if it were a complete delta, so AS OF inside the lost tail answered from
// the last good record. The truncation leaves a marker, and AS OF in the lost range is refused.
TEST(DurabilityTest, LostCommitsAfterCorruptionAreNotAnsweredByAsOf) {
    TempDir dir("lost");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.autoCheckpoint = false;
    config.checkpointOnClose = false;
    config.syncOnCommit = false;
    config.keepHistory = true;
    table_id_t t;
    std::vector<catalog::PropertyDefinition> cols;
    std::vector<int64_t> commits;
    std::vector<uint64_t> ends;
    {
        auto sm = StorageManager::open(config);
        t = createTable(*sm, "T");
        cols = sm->beginReadOnly()->catalog().getTable(t).properties;
        for (int i = 0; i < 5; i++) {
            insertRange(*sm, t, i, 1);
            commits.push_back(sm->lastCommitTs());
            ends.push_back(std::filesystem::file_size(dir.path() + "/wal"));
        }
    }
    {
        // A byte of the payload of the fourth insert, with a whole record after it: corruption.
        std::fstream wal(dir.path() + "/wal", std::ios::binary | std::ios::in | std::ios::out);
        wal.seekp(static_cast<std::streamoff>(ends[2] + 40));
        char value = static_cast<char>(0x5A);
        wal.write(&value, 1);
    }
    const auto rowsAt = [&](StorageManager& sm, int64_t ts) {
        auto r = sm.beginReadOnlyAsOf(ts);
        return r ? scanAll(*r, t, {cols[0].id}).size() : size_t{9999};
    };
    config.throwOnWalReplayFailure = false;
    {
        auto sm = StorageManager::open(config); // keeps the first three inserts, loses the last two
        EXPECT_EQ(scanAll(*sm->beginReadOnly(), t, {cols[0].id}).size(), 3u);
        EXPECT_TRUE(std::filesystem::exists(dir.path() + "/wal.lost"));
        insertRange(*sm, t, 5, 1);
        commits.push_back(sm->lastCommitTs());
        insertRange(*sm, t, 6, 1);
        commits.push_back(sm->lastCommitTs());
        sm->checkpoint(); // archives the log, marker included
        insertRange(*sm, t, 7, 1);
    }
    EXPECT_TRUE(std::filesystem::exists(dir.path() + "/wal-1"));
    EXPECT_TRUE(std::filesystem::exists(dir.path() + "/wal-1.lost"));
    EXPECT_FALSE(std::filesystem::exists(dir.path() + "/wal.lost"));
    auto sm = StorageManager::open(config);
    EXPECT_EQ(rowsAt(*sm, commits[2]), 3u); // the last good record: known
    EXPECT_THROW(rowsAt(*sm, commits[3]), StorageException); // in the lost range
    EXPECT_THROW(rowsAt(*sm, commits[4]), StorageException);
    EXPECT_EQ(rowsAt(*sm, commits[5]), 4u); // after the loss, from the log: known again
    EXPECT_EQ(rowsAt(*sm, commits[6]), 5u); // the manifest's own state
    EXPECT_EQ(scanAll(*sm->beginReadOnly(), t, {cols[0].id}).size(), 6u);
}

// AS OF on another thread while checkpoints move the WAL and manifests: the rebuild reads files a
// checkpoint is renaming. It must answer correctly, not from a log that has just been emptied.
TEST(DurabilityTest, AsOfDuringCheckpoints) {
    TempDir dir("asofrace");
    auto sm = openHistoryDb(dir.path());
    auto t = createTable(*sm, "T");
    auto cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    std::mutex mutex;
    std::vector<std::pair<int64_t, size_t>> commits; // commit time, rows then
    std::atomic<bool> stop{false};
    std::atomic<int> wrong{0}, checked{0};
    std::thread reader([&] {
        gpu::bindThread();
        std::mt19937_64 rng(7);
        while (!stop.load()) {
            std::pair<int64_t, size_t> pick{0, 0};
            {
                std::lock_guard lock(mutex);
                if (commits.empty()) {
                    continue;
                }
                pick = commits[rng() % commits.size()];
            }
            try {
                auto r = sm->beginReadOnlyAsOf(pick.first);
                if (!r || r->numRows(t) != pick.second) {
                    wrong++;
                }
                checked++;
            } catch (const std::exception&) {
                wrong++;
            }
        }
    });
    size_t rows = 0;
    for (int i = 0; i < 60 && wrong.load() == 0; i++) {
        insertRange(*sm, t, i, 1);
        rows++;
        {
            std::lock_guard lock(mutex);
            commits.emplace_back(sm->lastCommitTs(), rows);
        }
        if (i % 3 == 2) {
            sm->checkpoint();
        }
    }
    stop = true;
    reader.join();
    EXPECT_EQ(wrong.load(), 0);
    EXPECT_GT(checked.load(), 0);
}

// Table ids are never reused, and the bit above 2^15 marks a history store: after 32768 tables ever
// created, a new table was taken for one.
TEST(DurabilityTest, TableIdsDoNotRunIntoHistoryIds) {
    initGpu();
    StorageConfig config;
    config.path = ":memory:";
    auto sm = StorageManager::open(config);
    auto w = sm->beginWrite();
    bool refused = false;
    table_id_t t = 0;
    for (int i = 0; i < 40000 && !refused; i++) {
        try {
            t = w->createNodeTable(twoColumns("T" + std::to_string(i)));
            if (i % 1000 != 999) {
                w->dropTable(t);
            }
        } catch (const Exception&) {
            refused = true;
        }
    }
    EXPECT_TRUE(refused) << "last id " << t;
    EXPECT_LT(t, HISTORY_ID_BIT);
    sm->rollback(*w);
}

// A segment holds at most 2^30 offsets: cudf::size_type counts its rows.
TEST(DurabilityTest, SegmentSizeIsChecked) {
    initGpu();
    StorageConfig config;
    config.path = ":memory:";
    config.segmentSizeLog2 = 31;
    EXPECT_THROW(StorageManager::open(config), StorageException);
}

// D-14: behind a damaged record header the reader looks for a whole record, to tell damage from a
// torn tail. Every position that looked like a header cost a checksum to the end of the file: 2 MB of
// such positions did not open in a minute. Now the search has a budget and says "damage".
TEST(DurabilityTest, TornTailSearchIsBounded) {
    TempDir dir("walsearch");
    table_id_t t;
    std::vector<catalog::PropertyDefinition> cols;
    {
        auto sm = openDb(dir.path());
        t = createTable(*sm, "T");
        insertRange(*sm, t, 0, 1);
        cols = sm->beginReadOnly()->catalog().getTable(t).properties;
    }
    {
        const size_t start = std::filesystem::file_size(dir.path() + "/wal");
        constexpr size_t HEADERS = 100000, HEADER = 24; // magic u32, length u64, crc u32, commit time i64
        std::string tail(1 + HEADERS * HEADER, '\x7F');
        for (size_t i = 0; i < HEADERS; i++) {
            const size_t at = 1 + i * HEADER;
            const uint32_t magic = WAL_MAGIC_TIMED;
            const uint64_t length = tail.size() - at - HEADER; // to the end of the file
            std::memcpy(tail.data() + at, &magic, 4);
            std::memcpy(tail.data() + at + 4, &length, 8);
        }
        std::ofstream wal(dir.path() + "/wal", std::ios::binary | std::ios::app);
        wal.write(tail.data(), static_cast<std::streamsize>(tail.size()));
        ASSERT_TRUE(wal.good());
        wal.close();
        ASSERT_EQ(std::filesystem::file_size(dir.path() + "/wal"), start + tail.size());
    }
    const auto begin = std::chrono::steady_clock::now();
    EXPECT_THROW(openDb(dir.path()), StorageException);
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 20;
    config.checkpointOnClose = false;
    config.autoCheckpoint = false;
    config.throwOnWalReplayFailure = false;
    auto sm = StorageManager::open(config);
    EXPECT_LT(std::chrono::steady_clock::now() - begin, std::chrono::seconds(20));
    auto r = sm->beginReadOnly();
    EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 1u);
}

// D-17: the log was read whole, with copies: a log with 1 GiB of nothing behind its records (a hole,
// as an interrupted preallocation or a damaged size leaves) cost more than that in memory at open.
// Zeros behind the last record are a torn tail (S32): the open succeeds and cuts them off.
TEST(DurabilityTest, LogWithAHoleCostsNoMemoryAtOpen) {
    TempDir dir("walhole");
    table_id_t t;
    std::vector<catalog::PropertyDefinition> cols;
    size_t records;
    {
        auto sm = openDb(dir.path());
        t = createTable(*sm, "T");
        insertRange(*sm, t, 0, 3);
        cols = sm->beginReadOnly()->catalog().getTable(t).properties;
        records = std::filesystem::file_size(dir.path() + "/wal");
    }
    std::filesystem::resize_file(dir.path() + "/wal", records + (uint64_t{1} << 30)); // sparse
    const auto peakKb = [] {
        struct rusage usage{};
        ::getrusage(RUSAGE_SELF, &usage);
        return usage.ru_maxrss;
    };
    const long before = peakKb();
    {
        auto sm = openDb(dir.path());
        auto r = sm->beginReadOnly();
        EXPECT_EQ(scanAll(*r, t, {cols[0].id}).size(), 3u);
    }
    EXPECT_LT(peakKb() - before, 256 * 1024); // KiB
    EXPECT_EQ(std::filesystem::file_size(dir.path() + "/wal"), records);

    // CURRENT and the manifest have sizes they cannot honestly pass.
    {
        auto sm = openDb(dir.path());
        sm->checkpoint();
    }
    ASSERT_TRUE(std::filesystem::exists(dir.path() + "/CURRENT"));
    std::filesystem::resize_file(dir.path() + "/CURRENT", 1 << 20);
    EXPECT_THROW(openDb(dir.path()), StorageException);
}

// D-11: the header's segment size replaces the configured one, whose check had already run; shifts
// by it are all over the storage layer.
TEST(DurabilityTest, HeaderSegmentSizeIsChecked) {
    TempDir dir("hdrseg");
    {
        auto sm = openDb(dir.path());
        createTable(*sm, "T");
    }
    auto header = DatabaseHeader::read(dir.path());
    for (uint32_t bad : {31u, 32u, 64u, 0xFFFFFFFFu}) {
        header.segmentSizeLog2 = bad;
        header.write(dir.path()); // with a valid checksum
        EXPECT_THROW(openDb(dir.path()), StorageException) << bad;
    }
    header.segmentSizeLog2 = 20;
    header.write(dir.path());
    EXPECT_NO_THROW(openDb(dir.path()));
}

// D-23: under the usual umask a new database was readable by every local user, log and pages included.
TEST(DurabilityTest, NewDatabaseIsPrivate) {
    TempDir dir("modes");
    const mode_t old = ::umask(022);
    {
        auto sm = openDb(dir.path());
        auto t = createTable(*sm, "T");
        insertRange(*sm, t, 0, 3);
        sm->checkpoint();
    }
    ::umask(old);
    const auto mode = [&](const std::string& name) {
        struct stat st{};
        EXPECT_EQ(::stat((dir.path() + name).c_str(), &st), 0) << name;
        return st.st_mode & 0777;
    };
    EXPECT_EQ(mode(""), 0700u);
    EXPECT_EQ(mode("/data"), 0700u);
    for (const char* name : {"/lock", "/wal", "/pages", "/creekdb.header", "/CURRENT"}) {
        EXPECT_EQ(mode(name), 0600u) << name;
    }
    for (auto& entry : std::filesystem::directory_iterator(dir.path())) {
        const auto name = entry.path().filename().string();
        if (name.rfind("manifest-", 0) == 0) {
            EXPECT_EQ(mode("/" + name), 0600u) << name;
        }
    }
}
