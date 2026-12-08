#include <atomic>
#include <filesystem>
#include <fstream>
#include <thread>

#include <gtest/gtest.h>

#include "graph/csr.h"
#include "storage/buffer_manager.h"
#include "storage/column_util.h"
#include "storage/temporal_store.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

catalog::NodeTableDefinition nodeDef(const std::string& name) {
    catalog::NodeTableDefinition def;
    def.name = name;
    def.properties.emplace_back("id", TypeID::INT64);
    def.properties.emplace_back("name", TypeID::STRING);
    def.properties.emplace_back("tags", LogicalType::list(TypeID::STRING));
    def.properties.emplace_back("born", TypeID::DATE);
    def.properties.emplace_back("since", TypeID::INTERVAL);
    def.primaryKey = "id";
    return def;
}

struct Batch {
    std::unique_ptr<cudf::column> id, name, tags, born, since;
    cudf::table_view view() const {
        return cudf::table_view({id->view(), name->view(), tags->view(), born->view(), since->view()});
    }
};

Batch makeBatch(int64_t first, int count) {
    std::vector<Value> ids, names, tags, born, since;
    for (int i = 0; i < count; i++) {
        auto k = first + i;
        ids.emplace_back(k);
        names.push_back(k % 5 == 0 ? Value::null(TypeID::STRING) : Value("n" + std::to_string(k)));
        tags.push_back(Value::nested(LogicalType::list(TypeID::STRING),
            {Value("t" + std::to_string(k)), Value::null(TypeID::STRING)}));
        born.push_back(Value::fixed(LogicalType(TypeID::DATE), static_cast<int32_t>(k * 3)));
        since.push_back(Value::nested(LogicalType(TypeID::INTERVAL),
            {Value::fixed(LogicalType(TypeID::INT32), static_cast<int32_t>(k)),
                Value::fixed(LogicalType(TypeID::INT32), int32_t{2}),
                Value::fixed(LogicalType(TypeID::INT64), k * 1000)}));
    }
    Batch b;
    b.id = valuesToColumn(ids, TypeID::INT64);
    b.name = valuesToColumn(names, TypeID::STRING);
    b.tags = valuesToColumn(tags, LogicalType::list(TypeID::STRING));
    b.born = valuesToColumn(born, TypeID::DATE);
    b.since = valuesToColumn(since, TypeID::INTERVAL);
    return b;
}

std::vector<property_id_t> props(const Transaction& txn, table_id_t table) {
    std::vector<property_id_t> result;
    for (auto& p : txn.catalog().getTable(table).properties) {
        result.push_back(p.id);
    }
    return result;
}

std::unique_ptr<StorageManager> openDir(const std::string& path, bool checkpointOnClose = true,
    uint32_t log2 = 3) {
    initGpu();
    StorageConfig config;
    config.path = path;
    config.segmentSizeLog2 = log2;
    config.checkpointOnClose = checkpointOnClose;
    config.autoCheckpoint = false;
    config.syncOnCommit = false;
    return StorageManager::open(config);
}

// Full content of every table (all properties plus _ID), for comparing database states.
std::map<std::string, std::vector<std::vector<Value>>> dump(StorageManager& sm) {
    auto txn = sm.beginReadOnly();
    std::map<std::string, std::vector<std::vector<Value>>> result;
    for (auto t : txn->catalog().tables()) {
        std::vector<table_id_t> ids;
        if (t->isNode()) {
            ids.push_back(t->id);
        } else {
            for (auto& c : t->connections) {
                ids.push_back(c.id);
            }
        }
        for (auto id : ids) {
            std::vector<property_id_t> cols{ID_COLUMN};
            if (t->isRel()) {
                cols.push_back(SRC_COLUMN);
                cols.push_back(DST_COLUMN);
            }
            for (auto& p : t->properties) {
                cols.push_back(p.id);
            }
            result[t->name + "#" + std::to_string(id)] = scanAll(*txn, id, cols);
        }
    }
    return result;
}

} // namespace

TEST(TransactionTest, SnapshotIsolation) {
    initGpu();
    auto sm = StorageManager::open({});
    table_id_t table;
    {
        auto w = sm->beginWrite();
        table = w->createNodeTable(nodeDef("N"));
        sm->commit(*w);
    }
    auto before = sm->beginReadOnly();
    auto w = sm->beginWrite();
    auto b = makeBatch(0, 10);
    w->insertNodes(table, props(*w, table), b.view());
    // The writer sees its own rows; nobody else does yet (TR-11).
    EXPECT_EQ(w->numRows(table), 10u);
    EXPECT_EQ(before->numRows(table), 0u);
    auto during = sm->beginReadOnly();
    EXPECT_EQ(during->numRows(table), 0u);
    sm->commit(*w);
    EXPECT_EQ(before->numRows(table), 0u); // old snapshot stays (TR-12)
    EXPECT_EQ(scanAll(*before, table, {ID_COLUMN}).size(), 0u);
    auto after = sm->beginReadOnly();
    EXPECT_EQ(after->numRows(table), 10u);
    EXPECT_GT(after->snapshotTs(), before->snapshotTs());
    // Read-only transactions cannot write.
    EXPECT_THROW(after->insertNodes(table, props(*after, table), b.view()), TransactionException);
}

// A few rows of one segment take the fast gather; the positions are checked all the same.
TEST(TransactionTest, GatherFewRowsChecksRange) {
    initGpu();
    auto sm = StorageManager::open({});
    table_id_t table;
    {
        auto w = sm->beginWrite();
        table = w->createNodeTable(nodeDef("N"));
        auto b = makeBatch(0, 10);
        w->insertNodes(table, props(*w, table), b.view());
        sm->commit(*w);
    }
    auto txn = sm->beginReadOnly();
    const auto p = props(*txn, table);
    const std::vector<property_id_t> columns{p[0], p[1], p[3], ID_COLUMN};
    auto rows = int64Column({7, 0, 5, 7});
    auto chunk = txn->gather(table, rows->view(), columns);
    auto ids = columnToValues(chunk.table->view().column(0), TypeID::INT64);
    ASSERT_EQ(ids.size(), 4u);
    EXPECT_EQ(ids[0].get<int64_t>(), 7);
    EXPECT_EQ(ids[1].get<int64_t>(), 0);
    EXPECT_EQ(ids[2].get<int64_t>(), 5);
    auto names = columnToValues(chunk.table->view().column(1), TypeID::STRING);
    EXPECT_EQ(names[0].toString(), "n7");
    EXPECT_TRUE(names[1].isNull()); // multiples of 5 have no name
    EXPECT_TRUE(names[2].isNull());
    EXPECT_EQ(names[3].toString(), "n7");
    auto born = columnToValues(chunk.table->view().column(2), TypeID::DATE);
    EXPECT_EQ(born[0].get<int32_t>(), 21);
    auto internal = columnToValues(chunk.table->view().column(3), TypeID::INTERNAL_ID);
    EXPECT_EQ(internal[0].get<int64_t>(), makeInternalId(table, 7));
    // Internal IDs lose their table bits on the way in.
    auto byId = int64Column({makeInternalId(table, 3)});
    EXPECT_EQ(columnToValues(txn->gather(table, byId->view(), {p[0]}).table->view().column(0), TypeID::INT64)[0].get<int64_t>(), 3);
    for (int64_t bad : {int64_t{10}, int64_t{1} << 40, int64_t{-1}}) {
        auto out = int64Column({1, bad});
        EXPECT_THROW(txn->gather(table, out->view(), {p[0]}), RuntimeException) << bad;
        EXPECT_THROW(txn->gather(table, out->view(), {p[1]}), RuntimeException) << bad;
    }
    gpu::stream().sync();
    EXPECT_FALSE(gpu::checkContext());
}

TEST(TransactionTest, SingleWriter) {
    initGpu();
    auto sm = StorageManager::open({});
    auto w1 = sm->beginWrite();
    EXPECT_THROW(sm->beginWrite(std::chrono::milliseconds(20)), TransactionException);
    sm->rollback(*w1);
    auto w2 = sm->beginWrite(std::chrono::milliseconds(20));
    sm->commit(*w2);
}

TEST(TransactionTest, RollbackFreesDeviceMemory) {
    initGpu();
    auto sm = StorageManager::open({});
    table_id_t table;
    {
        auto w = sm->beginWrite();
        table = w->createNodeTable(nodeDef("N"));
        auto b = makeBatch(0, 1000);
        w->insertNodes(table, props(*w, table), b.view());
        sm->commit(*w);
    }
    gpu::stream().sync();
    auto baseline = gpu::memoryUsed();
    {
        auto w = sm->beginWrite();
        auto b = makeBatch(1000, 5000);
        w->insertNodes(table, props(*w, table), b.view());
        auto rows = int64Column({1, 2, 3});
        auto vals = stringColumn({"a", "b", "c"});
        w->updateProperty(table, rows->view(), w->catalog().getTable(table).findProperty("name")->id,
            vals->view());
        EXPECT_GT(gpu::memoryUsed(), baseline);
        sm->rollback(*w);
    }
    gpu::stream().sync();
    EXPECT_EQ(gpu::memoryUsed(), baseline); // TR-13
    auto r = sm->beginReadOnly();
    EXPECT_EQ(r->numRows(table), 1000u);
}

// A write transaction dropped on a thread that never used the GPU: the rollback used to throw (no
// current CUDA context, swallowed by the destructor) before it released the writer, and no other write
// transaction could start again.
TEST(TransactionTest, RollbackOnThreadWithoutGpuContext) {
    initGpu();
    auto sm = StorageManager::open({});
    auto w = sm->beginWrite();
    std::thread dropper([&] { w.reset(); });
    dropper.join();
    auto next = sm->beginWrite(std::chrono::milliseconds(2000));
    sm->commit(*next);
}

TEST(TransactionTest, ConcurrentReaderSeesWholeCommits) {
    initGpu();
    StorageConfig config;
    config.segmentSizeLog2 = 4;
    auto sm = StorageManager::open(config);
    table_id_t table;
    {
        auto w = sm->beginWrite();
        table = w->createNodeTable(nodeDef("N"));
        sm->commit(*w);
    }
    constexpr int BATCH = 7, BATCHES = 30;
    std::atomic<bool> done{false};
    std::atomic<int> bad{0}, reads{0};
    std::thread reader([&] {
        while (!done) {
            auto r = sm->beginReadOnly();
            auto rows = scanAll(*r, table, {ID_COLUMN});
            if (rows.size() % BATCH != 0 || rows.size() != r->numRows(table)) {
                bad++;
            }
            reads++;
        }
    });
    for (int i = 0; i < BATCHES; i++) {
        auto w = sm->beginWrite();
        auto b = makeBatch(i * BATCH, BATCH);
        w->insertNodes(table, props(*w, table), b.view());
        sm->commit(*w);
    }
    done = true;
    reader.join();
    EXPECT_EQ(bad, 0);
    EXPECT_GT(reads, 0);
    EXPECT_EQ(sm->beginReadOnly()->numRows(table), static_cast<uint64_t>(BATCH * BATCHES));
}

namespace {

// Builds a small graph through every kind of write; returns nothing, the state is checked by dump.
void populate(StorageManager& sm) {
    table_id_t n, m, rel;
    {
        auto w = sm.beginWrite();
        n = w->createNodeTable(nodeDef("N"));
        m = w->createNodeTable(nodeDef("M"));
        catalog::RelTableDefinition r;
        r.name = "R";
        r.properties.emplace_back("w", TypeID::DOUBLE);
        r.fromTo = {{"N", "M"}, {"N", "N"}};
        rel = w->createRelTable(r);
        auto b = makeBatch(0, 30);
        w->insertNodes(n, props(*w, n), b.view());
        auto c = makeBatch(100, 12);
        w->insertNodes(m, props(*w, m), c.view());
        sm.commit(*w);
    }
    {
        auto w = sm.beginWrite();
        auto& entry = w->catalog().getTable(rel);
        auto wP = entry.findProperty("w")->id;
        auto s = int64Column({0, 1, 2, 3, 4, 5, 29, 29});
        auto d = int64Column({0, 1, 2, 3, 4, 5, 11, 0});
        auto wv = valuesToColumn({Value(0.5), Value(1.5), Value(2.5), Value(3.5), Value(4.5),
                                     Value(5.5), Value(6.5), Value::null(TypeID::DOUBLE)},
            TypeID::DOUBLE);
        w->insertRels(entry.connections[0].id, s->view(), d->view(), {wP},
            cudf::table_view({wv->view()}));
        auto s2 = int64Column({7, 8});
        auto d2 = int64Column({8, 7});
        auto wv2 = valuesToColumn({Value(7.0), Value(8.0)}, TypeID::DOUBLE);
        w->insertRels(entry.connections[1].id, s2->view(), d2->view(), {wP},
            cudf::table_view({wv2->view()}));
        sm.commit(*w);
    }
    {
        // Rolled back: must not survive.
        auto w = sm.beginWrite();
        auto b = makeBatch(1000, 3);
        w->insertNodes(n, props(*w, n), b.view());
        sm.rollback(*w);
    }
    {
        auto w = sm.beginWrite();
        auto nameP = w->catalog().getTable(n).findProperty("name")->id;
        auto rows = int64Column({3, 17, 25});
        auto vals = stringColumn({"three", "seventeen", "twenty-five"});
        w->updateProperty(n, rows->view(), nameP, vals->view());
        auto del = int64Column({10, 11});
        w->deleteNodes(n, del->view(), false);
        auto detach = int64Column({2});
        w->deleteNodes(n, detach->view(), true);
        catalog::PropertyDefinition extra("extra", TypeID::INT32);
        extra.defaultValue = Value::fixed(LogicalType(TypeID::INT32), int32_t{42});
        w->addProperty(m, extra);
        catalog::SequenceDefinition seq;
        seq.name = "seq";
        auto sid = w->catalogForWrite().createSequence(seq);
        w->nextValues(sid, 5);
        sm.commit(*w);
    }
}

} // namespace

TEST(TransactionTest, CheckpointAndReopen) {
    TempDir dir("ckpt");
    std::map<std::string, std::vector<std::vector<Value>>> expected;
    {
        auto sm = openDir(dir.path());
        populate(*sm);
        expected = dump(*sm);
    } // checkpoint on close
    EXPECT_TRUE(std::filesystem::exists(dir.path() + "/CURRENT"));
    EXPECT_EQ(std::filesystem::file_size(dir.path() + "/wal"), 24u); // only the file header
    auto sm = openDir(dir.path());
    EXPECT_EQ(dump(*sm), expected);
    auto r = sm->beginReadOnly();
    auto n = r->catalog().getTable("N").id;
    auto keys = int64Column({29, 10, 3});
    auto found = columnValues(r->lookupPrimaryKey(n, keys->view())->view(), TypeID::INT64);
    EXPECT_EQ(found[0], i64(29));
    EXPECT_TRUE(found[1].isNull()); // deleted
    EXPECT_EQ(found[2], i64(3));
    auto rel = r->catalog().getTable("R");
    auto topo = r->topology(rel.connections[0].id);
    EXPECT_EQ(topo->forward.numEdges(), 7); // the rel of node 2 was detached
    EXPECT_EQ(r->currentValue(r->catalog().findSequence("seq")->id), 5);
    // Stats survive the round trip.
    auto st = r->columnStats(n, 0, r->catalog().getTable(n).primaryKey);
    EXPECT_EQ(st.min, i64(0));
    EXPECT_EQ(st.max, i64(7));
}

TEST(TransactionTest, WalReplayAfterCrash) {
    TempDir dir("wal");
    std::map<std::string, std::vector<std::vector<Value>>> expected;
    {
        auto sm = openDir(dir.path(), /*checkpointOnClose=*/false);
        populate(*sm);
        expected = dump(*sm);
        EXPECT_GT(sm->walBytes(), 0u);
    } // "crash": no checkpoint
    EXPECT_FALSE(std::filesystem::exists(dir.path() + "/CURRENT"));
    {
        auto sm = openDir(dir.path(), false);
        EXPECT_EQ(dump(*sm), expected);
        auto r = sm->beginReadOnly();
        EXPECT_EQ(r->currentValue(r->catalog().findSequence("seq")->id), 5);
        EXPECT_EQ(r->catalog().version(), 2u);
    }
    // A torn record at the tail is ignored.
    {
        std::ofstream wal(dir.path() + "/wal", std::ios::binary | std::ios::app);
        wal << "GWAL garbage of a half-written commit";
    }
    {
        auto sm = openDir(dir.path(), false);
        EXPECT_EQ(dump(*sm), expected);
        // New commits after the truncated tail replay too.
        auto w = sm->beginWrite();
        auto n = w->catalog().getTable("N").id;
        auto b = makeBatch(500, 4);
        w->insertNodes(n, props(*w, n), b.view());
        sm->commit(*w);
        expected = dump(*sm);
    }
    auto sm = openDir(dir.path(), false);
    EXPECT_EQ(dump(*sm), expected);
}

// Review C1 (2026-11-10): a host allocation fails while the commit builds the state it publishes. That
// used to happen after the log record was durable: the caller was told of a failure that reappeared after
// a restart, the delete marks were undone in memory, and the writer slot was never released. The state
// is built before the log is written now, so such a failure is an ordinary rollback.
TEST(TransactionTest, AllocationFailureInCommitRollsBackBeforeTheLog) {
    TempDir dir("alloc");
    auto sm = openDir(dir.path(), false);
    table_id_t t;
    {
        auto w = sm->beginWrite();
        t = w->createNodeTable(nodeDef("N"));
        auto b = makeBatch(0, 10);
        w->insertNodes(t, props(*w, t), b.view());
        sm->commit(*w);
    }
    const auto walBefore = sm->walBytes();
    {
        auto w = sm->beginWrite();
        auto del = int64Column({3, 4});
        w->deleteNodes(t, del->view(), false);
        storageFailAt("commit_build_state");
        EXPECT_THROW(sm->commit(*w), std::bad_alloc);
    }
    storageFailAt("");
    // Nothing was logged, nothing is visible, and the next writer gets the slot at once.
    EXPECT_EQ(sm->walBytes(), walBefore);
    EXPECT_EQ(sm->beginReadOnly()->numRows(t), 10u);
    {
        auto w = sm->beginWrite(std::chrono::milliseconds(0));
        auto del = int64Column({5});
        w->deleteNodes(t, del->view(), false);
        sm->commit(*w);
    }
    EXPECT_EQ(sm->beginReadOnly()->numRows(t), 9u);
    sm.reset();
    sm = openDir(dir.path(), false);
    EXPECT_EQ(sm->beginReadOnly()->numRows(t), 9u);
}

// Review M1 (2026-11-10): the WAL write and fsync of a commit used to run under the manager's mutex, so
// every reader opening a transaction waited for the disk. A commit held at the point after its log record
// must not keep beginReadOnly or catalog() from returning.
TEST(TransactionTest, ReadersDoNotWaitForTheCommitsLogWrite) {
    TempDir dir("nolock");
    auto sm = openDir(dir.path(), false);
    table_id_t t;
    {
        auto w = sm->beginWrite();
        t = w->createNodeTable(nodeDef("N"));
        sm->commit(*w);
    }
    storagePauseAt("commit_after_wal");
    std::thread writer([&] {
        gpu::bindThread();
        auto w = sm->beginWrite();
        auto b = makeBatch(0, 5);
        w->insertNodes(t, props(*w, t), b.view());
        sm->commit(*w);
    });
    ASSERT_TRUE(storagePaused(std::chrono::seconds(10)));
    std::atomic<bool> readerDone{false};
    uint64_t rowsSeen = 99;
    std::thread reader([&] {
        gpu::bindThread();
        rowsSeen = sm->beginReadOnly()->numRows(t);
        (void)sm->catalog();
        readerDone = true;
    });
    for (int i = 0; i < 200 && !readerDone; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const bool readerReturned = readerDone.load();
    storageResume();
    writer.join();
    reader.join();
    EXPECT_TRUE(readerReturned);
    EXPECT_EQ(rowsSeen, 0u); // the snapshot before the commit was published
    EXPECT_EQ(sm->beginReadOnly()->numRows(t), 5u);
}

TEST(TransactionTest, CheckpointThenWal) {
    TempDir dir("mixed");
    std::map<std::string, std::vector<std::vector<Value>>> expected;
    {
        auto sm = openDir(dir.path(), false);
        populate(*sm);
        sm->checkpoint();
        EXPECT_EQ(std::filesystem::file_size(dir.path() + "/wal"), 24u); // only the file header
        auto w = sm->beginWrite();
        auto n = w->catalog().getTable("N").id;
        auto nameP = w->catalog().getTable(n).findProperty("name")->id;
        auto rows = int64Column({0, 29});
        auto vals = stringColumn({"zero", "last"});
        w->updateProperty(n, rows->view(), nameP, vals->view());
        auto b = makeBatch(40, 9);
        w->insertNodes(n, props(*w, n), b.view());
        sm->commit(*w);
        expected = dump(*sm);
    }
    auto sm = openDir(dir.path(), false);
    EXPECT_EQ(dump(*sm), expected);
}

TEST(TransactionTest, FileLock) {
    TempDir dir("lock");
    auto sm = openDir(dir.path());
    EXPECT_THROW(openDir(dir.path()), TransactionException); // TR-06
}

TEST(TransactionTest, OutOfCoreScan) {
    TempDir dir("ooc");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 10; // 1024 rows per segment
    config.gpuCacheBytes = 64 << 10; // room for about one segment of one column
    config.compression = false; // observes eviction alone
    config.autoCheckpoint = false;
    config.syncOnCommit = false;
    int64_t expectedSum = 0;
    {
        auto sm = StorageManager::open(config);
        auto w = sm->beginWrite();
        auto t = w->createNodeTable(nodeDef("N"));
        for (int b = 0; b < 8; b++) {
            auto batch = makeBatch(b * 1000, 1000);
            w->insertNodes(t, props(*w, t), batch.view());
        }
        sm->commit(*w);
        for (int64_t k = 0; k < 8000; k++) {
            expectedSum += k;
        }
        // Not yet in files: evicted chunks live in the host tier.
        auto r = sm->beginReadOnly();
        int64_t sum = 0;
        for (auto& row : scanAll(*r, t, {r->catalog().getTable(t).primaryKey})) {
            sum += row[0].get<int64_t>();
        }
        EXPECT_EQ(sum, expectedSum);
        auto stats = sm->bufferManager().stats();
        EXPECT_GT(stats.evictions, 0u);
        EXPECT_GT(stats.hostBytes, 0u);
        EXPECT_LE(stats.deviceBytes, stats.deviceLimit + (64 << 10));
    }
    auto sm = StorageManager::open(config);
    auto r = sm->beginReadOnly();
    auto t = r->catalog().getTable("N").id;
    EXPECT_EQ(r->numSegments(t), 8u);
    int64_t sum = 0;
    for (auto& row : scanAll(*r, t, props(*r, t))) {
        sum += row[0].get<int64_t>();
    }
    EXPECT_EQ(sum, expectedSum);
    auto stats = sm->bufferManager().stats();
    EXPECT_GT(stats.fileLoads, 0u);
    EXPECT_GT(stats.evictions, 0u);
    // The PK index and a gather still work with the small cache.
    auto keys = int64Column({7999, 0, 4242});
    auto found = columnValues(r->lookupPrimaryKey(t, keys->view())->view(), TypeID::INT64);
    EXPECT_EQ(found[0], i64(7999));
    EXPECT_EQ(found[2], i64(4242));
}

TEST(TransactionTest, CheckpointWhileReading) {
    TempDir dir("ckptread");
    auto sm = openDir(dir.path(), false, 4);
    table_id_t table;
    {
        auto w = sm->beginWrite();
        table = w->createNodeTable(nodeDef("N"));
        auto b = makeBatch(0, 100);
        w->insertNodes(table, props(*w, table), b.view());
        sm->commit(*w);
    }
    // A long reader holds its snapshot (and the chunks it pins) across checkpoints and writes.
    auto reader = sm->beginReadOnly();
    auto before = scanAll(*reader, table, props(*reader, table));
    std::atomic<bool> done{false};
    std::atomic<int> bad{0};
    std::thread t([&] {
        while (!done) {
            if (scanAll(*reader, table, props(*reader, table)) != before) {
                bad++;
            }
        }
    });
    for (int i = 0; i < 3; i++) {
        auto w = sm->beginWrite();
        auto rows = int64Column({i, 50 + i});
        auto vals = stringColumn({"changed", "changed"});
        w->updateProperty(table, rows->view(), w->catalog().getTable(table).findProperty("name")->id,
            vals->view());
        sm->commit(*w);
        sm->checkpoint(); // TR-14
    }
    done = true;
    t.join();
    EXPECT_EQ(bad, 0);
    EXPECT_EQ(scanAll(*reader, table, props(*reader, table)), before);
}

TEST(TransactionTest, ReadOnlyOpen) {
    TempDir dir("ro");
    {
        auto sm = openDir(dir.path());
        auto w = sm->beginWrite();
        auto t = w->createNodeTable(nodeDef("N"));
        auto b = makeBatch(0, 5);
        w->insertNodes(t, props(*w, t), b.view());
        sm->commit(*w);
    }
    initGpu();
    StorageConfig ro;
    ro.path = dir.path();
    ro.readOnly = true;
    auto a = StorageManager::open(ro);
    auto b = StorageManager::open(ro); // several read-only openers share the lock (TR-06)
    EXPECT_EQ(b->beginReadOnly()->numRows(b->catalog()->getTable("N").id), 5u);
    EXPECT_THROW(a->beginWrite(), TransactionException);
    EXPECT_THROW(openDir(dir.path()), TransactionException); // no writer while readers hold it
    StorageConfig missing;
    missing.path = dir.path() + "/nothing";
    missing.readOnly = true;
    EXPECT_THROW(StorageManager::open(missing), StorageException);
}

TEST(TransactionTest, AsOfSystemTimeFromHistory) {
    TempDir dir("history");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 3;
    config.autoCheckpoint = false;
    config.syncOnCommit = false;
    config.checkpointOnClose = false;
    config.keepHistory = true;
    std::vector<std::pair<int64_t, std::map<std::string, std::vector<std::vector<Value>>>>> states;
    {
        auto sm = StorageManager::open(config);
        table_id_t t;
        {
            auto w = sm->beginWrite();
            t = w->createNodeTable(nodeDef("N"));
            auto b = makeBatch(0, 10);
            w->insertNodes(t, props(*w, t), b.view());
            sm->commit(*w);
            states.emplace_back(sm->lastCommitTs(), dump(*sm));
        }
        for (int step = 0; step < 6; step++) {
            auto w = sm->beginWrite();
            auto nameP = w->catalog().getTable(t).findProperty("name")->id;
            auto rows = int64Column({step});
            auto vals = stringColumn({"v" + std::to_string(step)});
            w->updateProperty(t, rows->view(), nameP, vals->view());
            if (step % 2 == 0) {
                auto b = makeBatch(100 + step * 10, 3);
                w->insertNodes(t, props(*w, t), b.view());
            } else {
                auto del = int64Column({9 - step});
                w->deleteNodes(t, del->view(), false);
            }
            sm->commit(*w);
            states.emplace_back(sm->lastCommitTs(), dump(*sm));
            if (step == 1 || step == 4) {
                sm->checkpoint(); // anchors in the middle of the history
            }
        }
        EXPECT_TRUE(std::filesystem::exists(dir.path() + "/wal-1"));
        EXPECT_TRUE(std::filesystem::exists(dir.path() + "/wal-2"));
        for (size_t i = 0; i < states.size(); i++) {
            auto r = sm->beginReadOnlyAsOf(states[i].first);
            ASSERT_NE(r, nullptr);
            EXPECT_EQ(r->snapshotTs(), states[i].first);
            // Between two commits the earlier state holds.
            if (i + 1 < states.size() && states[i + 1].first > states[i].first + 1) {
                auto mid = sm->beginReadOnlyAsOf(states[i].first + 1);
                EXPECT_EQ(mid->snapshotTs(), states[i].first);
            }
        }
        auto before = sm->beginReadOnlyAsOf(states[0].first - 1);
        ASSERT_NE(before, nullptr);
        EXPECT_TRUE(before->catalog().tables().empty());
    }
    // The history is on disk: rebuild every past state after reopening.
    auto sm = StorageManager::open(config);
    for (auto& [ts, expected] : states) {
        auto r = sm->beginReadOnlyAsOf(ts);
        ASSERT_NE(r, nullptr);
        std::map<std::string, std::vector<std::vector<Value>>> got;
        for (auto table : r->catalog().tables()) {
            std::vector<property_id_t> cols{ID_COLUMN};
            for (auto& p : table->properties) {
                cols.push_back(p.id);
            }
            got[table->name + "#" + std::to_string(table->id)] = scanAll(*r, table->id, cols);
        }
        EXPECT_EQ(got, expected) << "as of " << ts;
    }
}

// Runs inside a child process (see KillAtCrashPoints): commits batches into CREEKDB_CRASH_DIR until
// the crash point named by CREEKDB_STORAGE_CRASH_AT kills it.
TEST(CrashHelper, Run) {
    auto dir = std::getenv("CREEKDB_CRASH_DIR");
    if (!dir) {
        GTEST_SKIP() << "only run by TransactionTest.KillAtCrashPoints";
    }
    auto sm = openDir(dir, false, 3);
    table_id_t t;
    {
        auto w = sm->beginWrite();
        t = w->catalog().findTable("N") ? w->catalog().getTable("N").id
                                         : w->createNodeTable(nodeDef("N"));
        sm->commit(*w);
    }
    int64_t next = static_cast<int64_t>(sm->beginReadOnly()->numRows(t)) * 10;
    for (int i = 0; i < 4; i++) {
        auto w = sm->beginWrite();
        auto b = makeBatch(next, 10);
        w->insertNodes(t, props(*w, t), b.view());
        sm->commit(*w);
        next += 10;
        // Tell the parent which batches are durable (commit returned).
        std::ofstream(std::string(dir) + "/committed", std::ios::app) << next << "\n";
        if (i == 2) {
            sm->checkpoint();
        }
    }
}

TEST(TransactionTest, KillAtCrashPoints) {
    auto self = std::filesystem::read_symlink("/proc/self/exe").string();
    // (point, times the point passes before the kill): commits 0..4 are CREATE TABLE and four
    // batches; the checkpoint runs after the third batch.
    std::vector<std::pair<std::string, int>> cases{{"commit_before_wal", 0},
        {"commit_before_wal", 3}, {"commit_after_wal", 0}, {"commit_after_wal", 2},
        {"checkpoint_after_data", 0}, {"checkpoint_after_index", 0}, {"checkpoint_after_manifest", 0},
        {"checkpoint_after_current", 0}};
    for (auto& [pointName, skip] : cases) {
        auto point = pointName + "_" + std::to_string(skip);
        TempDir dir("crash_" + point);
        std::filesystem::create_directories(dir.path());
        auto cmd = "CREEKDB_ISSUE_LEDGER= CREEKDB_CRASH_DIR=" + dir.path() + " CREEKDB_STORAGE_CRASH_AT=" +
                   pointName + " CREEKDB_STORAGE_CRASH_SKIP=" + std::to_string(skip) + " " + self +
                   " --gtest_filter=CrashHelper.Run > /dev/null 2>&1";
        auto status = std::system(cmd.c_str());
        EXPECT_NE(status, 0) << point; // killed
        // Every batch whose commit returned must be there; nothing half-written may appear.
        int64_t durable = 0;
        std::ifstream in(dir.path() + "/committed");
        for (std::string line; std::getline(in, line);) {
            durable = std::stoll(line);
        }
        auto sm = openDir(dir.path(), false, 3);
        auto r = sm->beginReadOnly();
        auto n = r->catalog().findTable("N");
        if (!n) {
            // Killed in the very first commit (CREATE TABLE): nothing may survive.
            EXPECT_EQ(durable, 0) << point;
            auto w = sm->beginWrite();
            w->createNodeTable(nodeDef("N"));
            sm->commit(*w);
            continue;
        }
        auto rows = r->numRows(n->id);
        EXPECT_GE(static_cast<int64_t>(rows), durable) << point;
        EXPECT_EQ(rows % 10, 0u) << point;            // whole batches only
        EXPECT_LE(static_cast<int64_t>(rows), durable + 10) << point; // at most the one in flight
        auto all = scanAll(*r, n->id, props(*r, n->id));
        for (size_t i = 0; i < all.size(); i++) {
            EXPECT_EQ(all[i][0], i64(static_cast<int64_t>(i))) << point;
        }
        // The database keeps working after recovery.
        auto w = sm->beginWrite();
        auto b = makeBatch(static_cast<int64_t>(rows), 10);
        w->insertNodes(n->id, props(*w, n->id), b.view());
        sm->commit(*w);
    }
}

TEST(TransactionTest, GpuFailureLeavesDatabaseConsistent) {
    initGpu();
    auto sm = StorageManager::open({});
    table_id_t t;
    {
        auto w = sm->beginWrite();
        t = w->createNodeTable(nodeDef("N"));
        auto b = makeBatch(0, 50);
        w->insertNodes(t, props(*w, t), b.view());
        sm->commit(*w);
    }
    auto before = dump(*sm);
    {
        // A write that cannot fit in device memory (TR-16): the statement fails ...
        auto w = sm->beginWrite();
        auto sp = w->savepoint();
        auto nameP = w->catalog().getTable(t).findProperty("name")->id;
        EXPECT_ANY_THROW({
            auto huge = constantColumn(Value("x"), TypeID::STRING, 1 << 30);
            auto rows = sequenceColumn(0, 1 << 30);
            w->updateProperty(t, rows->view(), nameP, huge->view());
        });
        // ... the transaction is still usable from its savepoint, and rolling back restores all.
        w->rollbackTo(sp);
        auto b = makeBatch(50, 5);
        w->insertNodes(t, props(*w, t), b.view());
        sm->rollback(*w);
    }
    EXPECT_EQ(dump(*sm), before);
    auto w = sm->beginWrite();
    auto b = makeBatch(50, 5);
    w->insertNodes(t, props(*w, t), b.view());
    sm->commit(*w);
    EXPECT_EQ(sm->beginReadOnly()->numRows(t), 55u);
}

TEST(TransactionTest, HistoryRetention) {
    TempDir dir("retention");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 3;
    config.autoCheckpoint = false;
    config.syncOnCommit = false;
    config.checkpointOnClose = false;
    config.keepHistory = true;
    std::vector<std::pair<int64_t, std::map<std::string, std::vector<std::vector<Value>>>>> states;
    {
        auto sm = StorageManager::open(config);
        table_id_t t;
        {
            auto w = sm->beginWrite();
            t = w->createNodeTable(nodeDef("N"));
            sm->commit(*w);
        }
        for (int round = 0; round < 4; round++) {
            auto w = sm->beginWrite();
            auto b = makeBatch(round * 10, 10);
            w->insertNodes(t, props(*w, t), b.view());
            sm->commit(*w);
            states.emplace_back(sm->lastCommitTs(), dump(*sm));
            sm->checkpoint();
        }
    }
    auto dataFiles = [&] {
        size_t n = 0;
        for (auto& e : std::filesystem::directory_iterator(dir.path() + "/data")) {
            (void)e;
            n++;
        }
        return n;
    };
    auto filesBefore = dataFiles();
    config.historyRetentionMicros = 1; // keep only what serves the newest anchor's time onward
    auto sm = StorageManager::open(config);
    {
        auto w = sm->beginWrite();
        auto t = w->catalog().getTable("N").id;
        auto b = makeBatch(100, 1);
        w->insertNodes(t, props(*w, t), b.view());
        sm->commit(*w);
    }
    sm->checkpoint();
    EXPECT_FALSE(std::filesystem::exists(dir.path() + "/manifest-1"));
    EXPECT_FALSE(std::filesystem::exists(dir.path() + "/wal-1"));
    EXPECT_LE(dataFiles(), filesBefore + 1);
    // Times before the retained anchor are gone; the last recorded state is still served.
    EXPECT_EQ(sm->beginReadOnlyAsOf(states[0].first), nullptr);
    auto r = sm->beginReadOnlyAsOf(states.back().first);
    ASSERT_NE(r, nullptr);
    auto t = r->catalog().getTable("N").id;
    EXPECT_EQ(r->numRows(t), 40u);
}

TEST(TransactionTest, PrefetchLoadsInBackground) {
    TempDir dir("prefetch");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 10;
    config.autoCheckpoint = false;
    config.syncOnCommit = false;
    {
        auto sm = StorageManager::open(config);
        auto w = sm->beginWrite();
        auto t = w->createNodeTable(nodeDef("N"));
        auto b = makeBatch(0, 4000);
        w->insertNodes(t, props(*w, t), b.view());
        sm->commit(*w);
    }
    auto sm = StorageManager::open(config); // everything in files, nothing resident
    auto r = sm->beginReadOnly();
    auto t = r->catalog().getTable("N").id;
    auto nameP = r->catalog().getTable(t).findProperty("name")->id;
    r->prefetch(t, {nameP});
    sm->waitForPrefetch();
    auto before = sm->bufferManager().stats();
    EXPECT_EQ(before.fileLoads, 4u);
    for (auto& info : r->storageInfo(t)) {
        if (info.column == nameP) {
            EXPECT_TRUE(info.onGpu);
        }
    }
    EXPECT_EQ(scanAll(*r, t, {nameP}).size(), 4000u);
    EXPECT_EQ(sm->bufferManager().stats().fileLoads, before.fileLoads); // all hits
}

TEST(TransactionTest, BulkCommitByCheckpoint) {
    TempDir dir("bulk");
    initGpu();
    StorageConfig config;
    config.path = dir.path();
    config.segmentSizeLog2 = 12;
    config.autoCheckpoint = false;
    config.syncOnCommit = false;
    config.checkpointOnClose = false;
    config.bulkCommitBytes = 64 << 10;
    std::map<std::string, std::vector<std::vector<Value>>> expected;
    {
        auto sm = StorageManager::open(config);
        {
            auto w = sm->beginWrite();
            auto t = w->createNodeTable(nodeDef("N"));
            auto small = makeBatch(0, 5);
            w->insertNodes(t, props(*w, t), small.view());
            sm->commit(*w); // small: through the WAL
        }
        EXPECT_GT(sm->walBytes(), 0u);
        {
            auto w = sm->beginWrite();
            auto t = w->catalog().getTable("N").id;
            for (int i = 0; i < 4; i++) {
                auto b = makeBatch(10 + i * 2000, 2000);
                w->insertNodes(t, props(*w, t), b.view());
            }
            auto rows = int64Column({0, 3});
            auto vals = stringColumn({"zero", "three"});
            w->updateProperty(t, rows->view(), w->catalog().getTable(t).findProperty("name")->id,
                vals->view());
            sm->commit(*w); // large: written as a checkpoint, the WAL emptied
        }
        EXPECT_EQ(std::filesystem::file_size(dir.path() + "/wal"), 24u); // only the file header
        EXPECT_TRUE(std::filesystem::exists(dir.path() + "/CURRENT"));
        {
            auto w = sm->beginWrite();
            auto t = w->catalog().getTable("N").id;
            auto b = makeBatch(9000, 3);
            w->insertNodes(t, props(*w, t), b.view());
            sm->commit(*w);
        }
        expected = dump(*sm);
    } // no checkpoint on close: the last commit is only in the WAL
    auto sm = StorageManager::open(config);
    EXPECT_EQ(dump(*sm), expected);
    EXPECT_EQ(sm->beginReadOnly()->numRows(sm->catalog()->getTable("N").id), 8008u);
}

// Indexes ask what changed since the version they were built on, instead of rebuilding.
TEST(TransactionTest, ChangesSinceAVersion) {
    initGpu();
    auto sm = StorageManager::open({});
    table_id_t t;
    uint64_t base;
    {
        auto w = sm->beginWrite();
        t = w->createNodeTable(nodeDef("N"));
        auto b = makeBatch(0, 50);
        w->insertNodes(t, props(*w, t), b.view());
        sm->commit(*w);
    }
    {
        auto r = sm->beginReadOnly();
        base = r->tableVersion(t);
        auto none = r->changesSince(t, base);
        ASSERT_TRUE(none.has_value());
        EXPECT_TRUE(none->inserted.empty() && none->deleted.empty() && none->updated.empty());
    }
    auto offsets = [](const std::vector<int64_t>& v) {
        std::vector<Value> values;
        for (auto x : v) {
            values.emplace_back(x);
        }
        return valuesToColumn(values, TypeID::INT64);
    };
    property_id_t nameP;
    {
        auto w = sm->beginWrite();
        nameP = w->catalog().getTable(t).findProperty("name")->id;
        auto b = makeBatch(50, 5);
        w->insertNodes(t, props(*w, t), b.view());
        auto rows = offsets({3, 7});
        auto names = valuesToColumn({Value("x"), Value("y")}, TypeID::STRING);
        w->updateProperty(t, rows->view(), nameP, names->view());
        sm->commit(*w);
    }
    {
        auto w = sm->beginWrite();
        auto rows = offsets({4, 51});
        w->deleteNodes(t, rows->view(), false);
        // An uncommitted change is the transaction's own.
        auto mine = w->changesSince(t, base);
        ASSERT_TRUE(mine.has_value());
        EXPECT_EQ(mine->deleted.size(), 1u);
        auto other = sm->beginReadOnly();
        EXPECT_TRUE(other->changesSince(t, base)->deleted.empty());
        sm->commit(*w);
    }
    auto r = sm->beginReadOnly();
    auto changes = r->changesSince(t, base);
    ASSERT_TRUE(changes.has_value());
    ASSERT_EQ(changes->inserted.size(), 1u);
    EXPECT_EQ(changes->inserted[0].first, 50u);
    EXPECT_EQ(changes->inserted[0].second, 55u);
    ASSERT_EQ(changes->updated.size(), 1u);
    EXPECT_EQ(changes->updated[0].first, nameP);
    EXPECT_EQ(columnToValues(changes->updated[0].second->view(), TypeID::INT64),
        (std::vector<Value>{Value(int64_t{3}), Value(int64_t{7})}));
    ASSERT_EQ(changes->deleted.size(), 1u);
    EXPECT_EQ(columnToValues(changes->deleted[0]->view(), TypeID::INT64),
        (std::vector<Value>{Value(int64_t{4}), Value(int64_t{51})}));
    // From the latest version nothing; from an unknown one, or across DDL, rebuild.
    EXPECT_TRUE(r->changesSince(t, r->tableVersion(t))->inserted.empty());
    EXPECT_FALSE(r->changesSince(t, UINT64_MAX).has_value());
    auto latest = r->tableVersion(t);
    r.reset();
    {
        auto w = sm->beginWrite();
        catalog::PropertyDefinition p;
        p.name = "extra";
        p.type = TypeID::INT64;
        w->addProperty(t, p);
        EXPECT_FALSE(w->changesSince(t, latest).has_value());
        sm->rollback(*w);
    }
    EXPECT_EQ(segmentDevice(1, 0, 1), 0);
    EXPECT_EQ(segmentDevice(1, 0, 4), 1);
    EXPECT_EQ(segmentDevice(1, 3, 4), 0);
}
