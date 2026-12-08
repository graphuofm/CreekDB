#include <algorithm>
#include <map>
#include <set>

#include <gtest/gtest.h>

#include "graph/csr.h"
#include "temporal/tcsr.h"
#include "storage/column_util.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

catalog::NodeTableDefinition personDef() {
    catalog::NodeTableDefinition def;
    def.name = "Person";
    def.properties.emplace_back("id", TypeID::INT64);
    def.properties.emplace_back("name", TypeID::STRING);
    def.properties.emplace_back("scores", LogicalType::list(TypeID::INT64));
    def.properties.emplace_back("age", TypeID::INT32);
    def.properties.back().defaultValue = Value::fixed(LogicalType(TypeID::INT32), int32_t{18});
    def.primaryKey = "id";
    return def;
}

std::unique_ptr<StorageManager> openMemory(uint32_t log2 = 2) {
    initGpu();
    StorageConfig config;
    config.segmentSizeLog2 = log2;
    return StorageManager::open(config);
}

struct People {
    std::unique_ptr<cudf::column> ids, names, scores;
};

People people(const std::vector<int64_t>& ids) {
    People p;
    std::vector<Value> names, scores;
    for (auto id : ids) {
        names.emplace_back("p" + std::to_string(id));
        scores.push_back(Value::nested(LogicalType::list(TypeID::INT64), {i64(id), i64(id * 10)}));
    }
    p.ids = int64Column(ids);
    p.names = valuesToColumn(names, TypeID::STRING);
    p.scores = valuesToColumn(scores, LogicalType::list(TypeID::INT64));
    return p;
}

} // namespace

// A cache that other connections share hands out device data on their streams, so nothing of it may
// still be in flight on the stream of whoever built it (DEV: sync before handing data to another thread).
TEST(TableTest, TopologyIsPublishedOnlyAfterItsKernels) {
    auto sm = openMemory(20);
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto idP = txn->catalog().getTable(person).primaryKey;
    const int nodes = 2000, edges = 500000;
    std::vector<int64_t> ids(nodes);
    for (int i = 0; i < nodes; i++) {
        ids[i] = 1000 + i;
    }
    auto idCol = int64Column(ids);
    txn->insertNodes(person, {idP}, cudf::table_view({idCol->view()}));
    catalog::RelTableDefinition knows;
    knows.name = "knows";
    knows.properties.emplace_back("w", TypeID::DOUBLE);
    knows.fromTo = {{"Person", "Person"}};
    auto rel = txn->createRelTable(knows);
    auto wP = txn->catalog().getTable(rel).findProperty("w")->id;
    std::mt19937 rng(11);
    std::vector<int64_t> src, dst;
    std::vector<Value> w;
    for (int e = 0; e < edges; e++) {
        src.push_back(rng() % nodes);
        dst.push_back(rng() % nodes);
        w.emplace_back(static_cast<double>(e));
    }
    auto s = int64Column(src), d = int64Column(dst);
    auto wc = valuesToColumn(w, TypeID::DOUBLE);
    txn->insertRels(rel, s->view(), d->view(), {wP}, cudf::table_view({wc->view()}));
    gpu::stream().sync();
    auto topology = txn->topology(rel);
    EXPECT_TRUE(gpu::stream().ready());
    EXPECT_EQ(topology->forward.view().numEdges, edges);
    sm->rollback(*txn);
}

TEST(TableTest, InsertScanAcrossSegments) {
    auto sm = openMemory(2); // 4 rows per segment
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto& entry = txn->catalog().getTable(person);
    auto idP = entry.findProperty("id")->id, nameP = entry.findProperty("name")->id,
         scoresP = entry.findProperty("scores")->id, ageP = entry.findProperty("age")->id;
    auto p = people({10, 11, 12, 13, 14, 15});
    auto offs = txn->insertNodes(person, {idP, nameP, scoresP},
        cudf::table_view({p.ids->view(), p.names->view(), p.scores->view()}));
    EXPECT_EQ(columnValues(offs->view(), TypeID::INT64),
        (std::vector<Value>{i64(0), i64(1), i64(2), i64(3), i64(4), i64(5)}));
    // Fill the tail segment across a boundary.
    auto q = people({16, 17, 18});
    txn->insertNodes(person, {idP, nameP, scoresP},
        cudf::table_view({q.ids->view(), q.names->view(), q.scores->view()}));
    EXPECT_EQ(txn->numSegments(person), 3u);
    EXPECT_EQ(txn->numRows(person), 9u);
    EXPECT_EQ(txn->segmentInfo(person, 1).startOffset, 4u);
    EXPECT_EQ(txn->segmentInfo(person, 2).numOffsets, 1u);
    auto rows = scanAll(*txn, person, {ID_COLUMN, idP, nameP, scoresP, ageP});
    ASSERT_EQ(rows.size(), 9u);
    for (int i = 0; i < 9; i++) {
        EXPECT_EQ(rows[i][0].get<int64_t>(), makeInternalId(person, i));
        EXPECT_EQ(rows[i][1], i64(10 + i));
        EXPECT_EQ(rows[i][2], str("p" + std::to_string(10 + i)));
        EXPECT_EQ(rows[i][3].children().at(1), i64((10 + i) * 10));
        EXPECT_EQ(rows[i][4], Value::fixed(LogicalType(TypeID::INT32), int32_t{18}));
    }
    // Zone maps.
    auto st = txn->columnStats(person, 1, idP);
    EXPECT_EQ(st.min, i64(14));
    EXPECT_EQ(st.max, i64(17));
    EXPECT_EQ(st.distinctCount, 4u);
    auto stats = txn->statistics(person);
    EXPECT_EQ(stats.numRows, 9u);
    sm->commit(*txn);
}

TEST(TableTest, PrimaryKeyLookupAndUniqueness) {
    auto sm = openMemory(3);
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto& entry = txn->catalog().getTable(person);
    auto idP = entry.findProperty("id")->id;
    std::vector<int64_t> ids;
    for (int i = 0; i < 50; i++) {
        ids.push_back(i * 7 % 50 + 100);
    }
    auto idCol = int64Column(ids);
    txn->insertNodes(person, {idP}, cudf::table_view({idCol->view()}));
    auto probe = int64Column({100, 149, 7, 135});
    auto found = txn->lookupPrimaryKey(person, probe->view());
    auto values = columnValues(found->view(), TypeID::INT64);
    auto offsetOfKey = [&](int64_t k) {
        return static_cast<int64_t>(std::find(ids.begin(), ids.end(), k) - ids.begin());
    };
    EXPECT_EQ(values[0], i64(offsetOfKey(100)));
    EXPECT_EQ(values[1], i64(offsetOfKey(149)));
    EXPECT_TRUE(values[2].isNull());
    EXPECT_EQ(values[3], i64(offsetOfKey(135)));
    // Duplicates: within the batch and against existing keys.
    auto dupBatch = int64Column({1, 2, 1});
    EXPECT_THROW(txn->insertNodes(person, {idP}, cudf::table_view({dupBatch->view()})),
        RuntimeException);
    auto dupExisting = int64Column({5, 120});
    try {
        txn->insertNodes(person, {idP}, cudf::table_view({dupExisting->view()}));
        FAIL();
    } catch (RuntimeException& e) {
        EXPECT_NE(std::string(e.what()).find("120"), std::string::npos);
    }
    EXPECT_EQ(txn->numRows(person), 50u);
    // A deleted key can be inserted again.
    auto del = int64Column({offsetOfKey(120)});
    EXPECT_EQ(txn->deleteNodes(person, del->view(), false), 1u);
    auto again = int64Column({120});
    auto off = txn->insertNodes(person, {idP}, cudf::table_view({again->view()}));
    auto look = txn->lookupPrimaryKey(person, again->view());
    EXPECT_EQ(columnValues(look->view(), TypeID::INT64)[0], i64(50));
    sm->commit(*txn);
}

// What holds a whole table in one column stops at cuDF's 2^31 - 1 rows, with an error that says why and
// before any segment is read. Faked: the numbers are what is checked. Adjacency lists have no such limit:
// past it they are built in batches (CsrTest.BatchesCountPastAColumnsLimit), here over what the segments hold.
TEST(TableTest, OneColumnLimitIsACleanError) {
    EXPECT_EQ(rowsInOneColumn(uint64_t{2147483647}, "x"), 2147483647);
    for (const uint64_t rows : {uint64_t{1} << 31, uint64_t{1} << 32, (uint64_t{1} << 32) + 5}) {
        auto sm = openMemory(3);
        auto w = sm->beginWrite();
        const auto person = w->createNodeTable(personDef());
        const auto& entry = w->catalog().getTable(person);
        TableData huge;
        huge.numRows = rows;
        huge.numOffsets = rows;
        try {
            primaryKeyIndex(entry, huge);
            FAIL() << rows;
        } catch (const RuntimeException& e) {
            EXPECT_NE(std::string(e.what()).find("primary key index of Person"), std::string::npos) << e.what();
            EXPECT_NE(std::string(e.what()).find(std::to_string(rows)), std::string::npos) << e.what();
        }
        const auto topology = topologyOf(entry, huge, 10, 10);
        EXPECT_EQ(topology->forward.numEdges(), 0);
        EXPECT_EQ(topology->forward.numSources(), 10);
    }
}

TEST(TableTest, StringKeys) {
    auto sm = openMemory(2);
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "City";
    def.properties.emplace_back("name", TypeID::STRING);
    def.primaryKey = "name";
    auto city = txn->createNodeTable(def);
    auto pk = txn->catalog().getTable(city).primaryKey;
    auto names = stringColumn({"toronto", "waterloo", "montreal", "", "vancouver"});
    txn->insertNodes(city, {pk}, cudf::table_view({names->view()}));
    auto probe = stringColumn({"vancouver", "paris", "", "toronto"});
    auto found = columnValues(txn->lookupPrimaryKey(city, probe->view())->view(), TypeID::INT64);
    EXPECT_EQ(found[0], i64(4));
    EXPECT_TRUE(found[1].isNull());
    EXPECT_EQ(found[2], i64(3));
    EXPECT_EQ(found[3], i64(0));
}

TEST(TableTest, GatherUpdateDelete) {
    auto sm = openMemory(2);
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto& entry = txn->catalog().getTable(person);
    auto idP = entry.findProperty("id")->id, nameP = entry.findProperty("name")->id;
    auto p = people({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    txn->insertNodes(person, {idP, nameP}, cudf::table_view({p.ids->view(), p.names->view()}));
    // Gather in arbitrary order across segments, with a NULL position and internal IDs.
    std::vector<Value> pos{i64(9), Value::null(TypeID::INT64), i64(0), i64(5),
        i64(makeInternalId(person, 5)), i64(2)};
    auto posCol = valuesToColumn(pos, TypeID::INT64);
    auto g = txn->gather(person, posCol->view(), {nameP, ID_COLUMN});
    auto names = columnValues(g.table->view().column(0), TypeID::STRING);
    EXPECT_EQ(names[0], str("p9"));
    EXPECT_TRUE(names[1].isNull());
    EXPECT_EQ(names[2], str("p0"));
    EXPECT_EQ(names[3], str("p5"));
    EXPECT_EQ(names[4], str("p5"));
    EXPECT_EQ(names[5], str("p2"));
    EXPECT_EQ(g.names[1], "_ID");
    auto bad = int64Column({10});
    EXPECT_THROW(txn->gather(person, bad->view(), {nameP}), RuntimeException);

    // Update: duplicates keep the last value; NULL positions are skipped.
    auto savepoint = txn->savepoint();
    auto rows = valuesToColumn({i64(1), i64(8), Value::null(TypeID::INT64), i64(1)}, TypeID::INT64);
    auto vals = stringColumn({"x", "y", "z", "w"});
    txn->updateProperty(person, rows->view(), nameP, vals->view());
    auto all = scanAll(*txn, person, {nameP});
    EXPECT_EQ(all[1][0], str("w"));
    EXPECT_EQ(all[8][0], str("y"));
    EXPECT_EQ(all[2][0], str("p2"));
    EXPECT_THROW(txn->updateProperty(person, rows->view(), idP, int64Column({1, 2, 3, 4})->view()),
        RuntimeException);

    // Delete: rows vanish from scans, offsets stay.
    auto dels = int64Column({3, 4, 4, 9});
    EXPECT_EQ(txn->deleteNodes(person, dels->view(), false), 3u);
    EXPECT_EQ(txn->deleteNodes(person, dels->view(), false), 0u); // already deleted
    EXPECT_EQ(txn->numRows(person), 7u);
    EXPECT_EQ(txn->numOffsets(person), 10u);
    auto ids = scanAll(*txn, person, {idP});
    std::vector<int64_t> got;
    for (auto& r : ids) {
        got.push_back(r[0].get<int64_t>());
    }
    EXPECT_EQ(got, (std::vector<int64_t>{0, 1, 2, 5, 6, 7, 8}));

    // Statement-level rollback.
    txn->rollbackTo(savepoint);
    EXPECT_EQ(txn->numRows(person), 10u);
    EXPECT_EQ(scanAll(*txn, person, {nameP})[1][0], str("p1"));
    sm->rollback(*txn);
}

TEST(TableTest, RelsCsrAgainstHostReference) {
    auto sm = openMemory(4); // 16 rows per segment
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto idP = txn->catalog().getTable(person).primaryKey;
    std::vector<int64_t> ids(40);
    for (int i = 0; i < 40; i++) {
        ids[i] = 1000 + i;
    }
    auto idCol = int64Column(ids);
    txn->insertNodes(person, {idP}, cudf::table_view({idCol->view()}));
    catalog::RelTableDefinition knows;
    knows.name = "knows";
    knows.properties.emplace_back("w", TypeID::DOUBLE);
    knows.fromTo = {{"Person", "Person"}};
    auto rel = txn->createRelTable(knows);
    auto wP = txn->catalog().getTable(rel).findProperty("w")->id;
    std::mt19937 rng(7);
    std::vector<int64_t> src, dst;
    std::vector<Value> w;
    for (int e = 0; e < 300; e++) {
        src.push_back(rng() % 40);
        dst.push_back(rng() % 40);
        w.emplace_back(static_cast<double>(e));
    }
    auto s = int64Column(src), d = int64Column(dst);
    auto wc = valuesToColumn(w, TypeID::DOUBLE);
    auto relOffs = txn->insertRels(rel, s->view(), d->view(), {wP}, cudf::table_view({wc->view()}));
    EXPECT_EQ(relOffs->size(), 300);
    // Delete some rels.
    std::set<int64_t> deleted{0, 17, 18, 299, 150};
    auto delCol = int64Column(std::vector<int64_t>(deleted.begin(), deleted.end()));
    EXPECT_EQ(txn->deleteRels(rel, delCol->view()), deleted.size());

    auto topo = txn->topology(rel);
    auto fwd = topo->forward.view();
    EXPECT_EQ(fwd.numSources, 40);
    EXPECT_EQ(fwd.numEdges, 295);
    std::vector<int64_t> offsets(41), indices(fwd.numEdges), edgeIds(fwd.numEdges);
    cudaMemcpy(offsets.data(), fwd.offsets, 41 * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(indices.data(), fwd.indices, indices.size() * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(edgeIds.data(), fwd.edgeIds, edgeIds.size() * 8, cudaMemcpyDeviceToHost);
    std::map<int64_t, std::multiset<std::pair<int64_t, int64_t>>> expected, actual;
    for (int e = 0; e < 300; e++) {
        if (!deleted.count(e)) {
            expected[src[e]].insert({dst[e], e});
        }
    }
    for (int v = 0; v < 40; v++) {
        for (auto i = offsets[v]; i < offsets[v + 1]; i++) {
            actual[v].insert({indices[i], edgeIds[i]});
        }
    }
    EXPECT_EQ(actual, expected);
    // Rel properties by rel offset; _SRC / _DST are internal IDs.
    auto pos = int64Column({5, 200});
    auto props = txn->gather(rel, pos->view(), {SRC_COLUMN, DST_COLUMN, wP});
    EXPECT_EQ(columnValues(props.table->view().column(0), TypeID::INTERNAL_ID)[1].get<int64_t>(),
        makeInternalId(person, src[200]));
    EXPECT_EQ(columnValues(props.table->view().column(2), TypeID::DOUBLE)[0], Value(5.0));

    // Deleting a node with rels needs DETACH.
    auto victim = int64Column({src[1]});
    EXPECT_THROW(txn->deleteNodes(person, victim->view(), false), RuntimeException);
    auto before = txn->numRows(rel);
    txn->deleteNodes(person, victim->view(), true);
    size_t touching = 0;
    for (int e = 0; e < 300; e++) {
        if (!deleted.count(e) && (src[e] == src[1] || dst[e] == src[1])) {
            touching++;
        }
    }
    EXPECT_EQ(txn->numRows(rel), before - touching);
    // Rels to a deleted node are rejected.
    auto one = int64Column({src[1]});
    auto other = int64Column({0});
    auto wv = valuesToColumn({Value(1.0)}, TypeID::DOUBLE);
    EXPECT_THROW(txn->insertRels(rel, one->view(), other->view(), {wP}, cudf::table_view({wv->view()})),
        RuntimeException);
    sm->commit(*txn);
}

TEST(TableTest, Multiplicity) {
    auto sm = openMemory(4);
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto idP = txn->catalog().getTable(person).primaryKey;
    auto idCol = int64Column({1, 2, 3});
    txn->insertNodes(person, {idP}, cudf::table_view({idCol->view()}));
    catalog::RelTableDefinition marries;
    marries.name = "marries";
    marries.fromTo = {{"Person", "Person"}};
    marries.srcMultiplicity = catalog::Multiplicity::ONE;
    marries.dstMultiplicity = catalog::Multiplicity::ONE;
    auto rel = txn->createRelTable(marries);
    auto s = int64Column({0}), d = int64Column({1});
    txn->insertRels(rel, s->view(), d->view(), {}, cudf::table_view(std::vector<cudf::column_view>{}));
    auto s2 = int64Column({0}), d2 = int64Column({2});
    EXPECT_THROW(txn->insertRels(rel, s2->view(), d2->view(), {},
                     cudf::table_view(std::vector<cudf::column_view>{})),
        RuntimeException);
    auto s3 = int64Column({2}), d3 = int64Column({1});
    EXPECT_THROW(txn->insertRels(rel, s3->view(), d3->view(), {},
                     cudf::table_view(std::vector<cudf::column_view>{})),
        RuntimeException);
}

TEST(TableTest, SerialAndSequences) {
    auto sm = openMemory(2);
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "S";
    def.properties.emplace_back("id", TypeID::INT64);
    def.properties.back().serial = true;
    def.properties.emplace_back("name", TypeID::STRING);
    def.primaryKey = "id";
    auto table = txn->createNodeTable(def);
    auto nameP = txn->catalog().getTable(table).findProperty("name")->id;
    auto idP = txn->catalog().getTable(table).primaryKey;
    auto names = stringColumn({"a", "b", "c"});
    txn->insertNodes(table, {nameP}, cudf::table_view({names->view()}));
    txn->insertNodes(table, {nameP}, cudf::table_view({names->view()}));
    auto ids = scanAll(*txn, table, {idP});
    for (int i = 0; i < 6; i++) {
        EXPECT_EQ(ids[i][0], i64(i));
    }
    catalog::SequenceDefinition seq;
    seq.name = "seq";
    seq.startValue = 3;
    seq.minValue = 1;
    seq.maxValue = 5;
    seq.increment = 1;
    seq.cycle = true;
    auto sid = txn->catalogForWrite().createSequence(seq);
    auto v = columnValues(txn->nextValues(sid, 5)->view(), TypeID::INT64);
    EXPECT_EQ(v, (std::vector<Value>{i64(3), i64(4), i64(5), i64(1), i64(2)}));
    EXPECT_EQ(txn->currentValue(sid), 2);
    sm->commit(*txn);
}

TEST(TableTest, AlterColumns) {
    auto sm = openMemory(2);
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto idP = txn->catalog().getTable(person).primaryKey;
    auto idCol = int64Column({1, 2, 3, 4, 5});
    txn->insertNodes(person, {idP}, cudf::table_view({idCol->view()}));
    catalog::PropertyDefinition flag("flag", TypeID::BOOL);
    flag.defaultValue = Value(true);
    auto flagP = txn->addProperty(person, flag);
    auto rows = scanAll(*txn, person, {flagP});
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[4][0], Value(true));
    auto nameP = txn->catalog().getTable(person).findProperty("name")->id;
    txn->dropProperty(person, nameP);
    EXPECT_EQ(txn->catalog().getTable(person).findProperty("name"), nullptr);
    EXPECT_EQ(scanAll(*txn, person, {idP, flagP}).size(), 5u);
    sm->commit(*txn);
    EXPECT_EQ(sm->catalog()->version(), 1u);
}

TEST(TableTest, DistinctPruningStorageInfo) {
    auto sm = openMemory(4); // 16 rows per segment
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto& entry = txn->catalog().getTable(person);
    auto idP = entry.primaryKey, ageP = entry.findProperty("age")->id;
    std::vector<int64_t> ids;
    std::vector<Value> ages;
    for (int i = 0; i < 100; i++) {
        ids.push_back(i);
        ages.push_back(Value::fixed(LogicalType(TypeID::INT32), static_cast<int32_t>(i / 10)));
    }
    auto idCol = int64Column(ids);
    auto ageCol = valuesToColumn(ages, TypeID::INT32);
    txn->insertNodes(person, {idP, ageP}, cudf::table_view({idCol->view(), ageCol->view()}));
    // HyperLogLog estimate across 7 segments, within a few percent.
    auto d = txn->distinctCount(person, idP);
    EXPECT_GE(d, 95u);
    EXPECT_LE(d, 105u);
    EXPECT_EQ(txn->distinctCount(person, ageP), 10u);
    // Zone maps: ids 32..47 live in segment 2 only.
    EXPECT_EQ(txn->segmentsMatching(person, idP, CompareOp::EQ, i64(40)),
        (std::vector<uint32_t>{2}));
    EXPECT_EQ(txn->segmentsMatching(person, idP, CompareOp::GE, i64(90)).size(), 2u); // 80..95, 96..99
    EXPECT_EQ(txn->segmentsMatching(person, idP, CompareOp::LT, i64(0)).size(), 0u);
    EXPECT_EQ(txn->segmentsMatching(person, ageP, CompareOp::IS_NULL).size(), 0u);
    EXPECT_EQ(txn->segmentsMatching(person, entry.findProperty("name")->id, CompareOp::IS_NULL).size(),
        7u);
    auto info = txn->storageInfo(person);
    EXPECT_EQ(info.size(), 7u * 4); // 4 properties per segment, no deletions yet
    EXPECT_TRUE(info[0].onGpu);
    EXPECT_TRUE(info[0].file.empty());
}

TEST(TableTest, MergeNodesOnPrimaryKey) {
    auto sm = openMemory(3);
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto& entry = txn->catalog().getTable(person);
    auto idP = entry.primaryKey, nameP = entry.findProperty("name")->id;
    auto ids = int64Column({1, 2});
    auto names = stringColumn({"a", "b"});
    txn->insertNodes(person, {idP, nameP}, cudf::table_view({ids->view(), names->view()}));
    auto mIds = int64Column({2, 3, 3, 4, 1});
    auto mNames = stringColumn({"x", "c", "c2", "d", "y"});
    auto r = txn->mergeNodes(person, {idP, nameP}, cudf::table_view({mIds->view(), mNames->view()}));
    auto offs = columnValues(r.offsets->view(), TypeID::INT64);
    auto created = columnValues(r.created->view(), TypeID::BOOL);
    EXPECT_EQ(offs, (std::vector<Value>{i64(1), i64(2), i64(2), i64(3), i64(0)}));
    EXPECT_EQ(created, (std::vector<Value>{Value(false), Value(true), Value(false), Value(true),
                           Value(false)}));
    auto all = scanAll(*txn, person, {idP, nameP});
    ASSERT_EQ(all.size(), 4u);
    EXPECT_EQ(all[2][1], str("c")); // the first row of key 3 created it
    EXPECT_EQ(all[0][1], str("a")); // matched rows are unchanged
}

TEST(TableTest, TemporalGraphFollowsSnapshot) {
    auto sm = openMemory(4);
    table_id_t transfer, account;
    {
        auto w = sm->beginWrite();
        catalog::NodeTableDefinition a;
        a.name = "Account";
        a.properties.emplace_back("id", TypeID::INT64);
        a.primaryKey = "id";
        account = w->createNodeTable(a);
        catalog::RelTableDefinition t;
        t.name = "Transfer";
        t.fromTo = {{"Account", "Account"}};
        t.properties.emplace_back("ts", TypeID::TIMESTAMP);
        t.eventTimeColumn = "ts";
        transfer = w->createRelTable(t);
        auto ids = int64Column({0, 1, 2, 3, 4});
        w->insertNodes(account, {w->catalog().getTable(account).primaryKey},
            cudf::table_view({ids->view()}));
        auto tsP = w->catalog().getTable(transfer).findProperty("ts")->id;
        auto s = int64Column({0, 0, 1, 2, 3, 0});
        auto d = int64Column({1, 2, 2, 3, 4, 3});
        std::vector<Value> ts;
        for (int64_t t : {30, 10, 20, 40, 50, 20}) {
            ts.push_back(Value::fixed(LogicalType(TypeID::TIMESTAMP), t));
        }
        auto tsCol = valuesToColumn(ts, TypeID::TIMESTAMP);
        w->insertRels(transfer, s->view(), d->view(), {tsP}, cudf::table_view({tsCol->view()}));
        sm->commit(*w);
    }
    auto r = sm->beginReadOnly();
    auto g = r->temporalGraph(transfer);
    EXPECT_EQ(g->numVertices(), 5);
    EXPECT_EQ(g->out.hostRowPtr(), (std::vector<int64_t>{0, 3, 4, 5, 6, 6}));
    // Vertex 0's out-edges sorted by time: rel 1 (10), rel 5 (20), rel 0 (30).
    auto ts = g->out.hostTs();
    auto eid = g->out.hostEid();
    EXPECT_EQ(std::vector<int64_t>(ts.begin(), ts.begin() + 3), (std::vector<int64_t>{10, 20, 30}));
    EXPECT_EQ(std::vector<int64_t>(eid.begin(), eid.begin() + 3),
        (std::vector<int64_t>{makeInternalId(transfer, 1), makeInternalId(transfer, 5), makeInternalId(transfer, 0)}));
    EXPECT_EQ(r->temporalGraph(transfer).get(), g.get()); // cached
    {
        auto w = sm->beginWrite();
        auto del = int64Column({1});
        w->deleteRels(transfer, del->view());
        EXPECT_EQ(w->temporalGraph(transfer)->numEdges(), 5);
        sm->commit(*w);
    }
    EXPECT_EQ(r->temporalGraph(transfer)->numEdges(), 6); // old snapshot keeps its T-CSR
    EXPECT_EQ(sm->beginReadOnly()->temporalGraph(transfer)->numEdges(), 5);
}

// Audit C-1: a reader holds views of a topology's arrays for as long as it holds its pin, so a pinned topology stays
// where it is. Two topologies that do not both fit the device share (three quarters of the limit): the second is
// built on the host while the first is pinned; once the first is released, a second reader of the host-resident one
// must not bring it to the device under the first reader.
TEST(TableTest, PinnedTopologyDoesNotMove) {
    auto sm = openMemory(21);
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto idP = txn->catalog().getTable(person).primaryKey;
    const int nodes = 2000, edges = 1300000; // 4 arrays of 8 bytes an edge: 40 MiB a topology
    std::vector<int64_t> ids(nodes);
    for (int i = 0; i < nodes; i++) {
        ids[i] = i;
    }
    auto idCol = int64Column(ids);
    txn->insertNodes(person, {idP}, cudf::table_view({idCol->view()}));
    std::mt19937 rng(7);
    std::vector<int64_t> src(edges), dst(edges);
    for (int e = 0; e < edges; e++) {
        src[e] = rng() % nodes;
        dst[e] = rng() % nodes;
    }
    auto s = int64Column(src), d = int64Column(dst);
    table_id_t rels[2];
    for (int t = 0; t < 2; t++) {
        catalog::RelTableDefinition def;
        def.name = t == 0 ? "knows" : "likes";
        def.fromTo = {{"Person", "Person"}};
        rels[t] = txn->createRelTable(def);
        txn->insertRels(rels[t], s->view(), d->view(), {}, cudf::table_view(std::vector<cudf::column_view>{}));
    }
    s.reset();
    d.reset();
    gpu::stream().sync();
    struct Limit {
        Limit() { gpu::initialize(0, uint64_t{96} << 20); }
        ~Limit() { gpu::initialize(0, uint64_t{1} << 30); }
    } limit;
    auto first = txn->topology(rels[0]);
    ASSERT_FALSE(gpu::isHostMemory(first->forward.indices().data())) << "the first topology fits the device share";
    auto held = txn->topology(rels[1]);
    const void* before = held->forward.indices().data();
    ASSERT_TRUE(gpu::isHostMemory(before)) << "the second is built on the host while the first is pinned";
    first.reset();
    auto again = txn->topology(rels[1]); // a second reader, the first reader's views are still in use
    EXPECT_EQ(again.get(), held.get());
    EXPECT_EQ(held->forward.indices().data(), before) << "a pinned topology moved: its readers' views are dangling";
    EXPECT_TRUE(gpu::isHostMemory(held->forward.indices().data()));
    // With no reader left it comes to the device at the next pin, as before.
    held.reset();
    again.reset();
    auto later = txn->topology(rels[1]);
    EXPECT_FALSE(gpu::isHostMemory(later->forward.indices().data()));
    EXPECT_EQ(later->forward.numEdges(), edges);
    later.reset();
    sm->rollback(*txn);
}

TEST(TableTest, TopologyExtendsWhenNodesGrow) {
    auto sm = openMemory(3);
    auto txn = sm->beginWrite();
    auto person = txn->createNodeTable(personDef());
    auto idP = txn->catalog().getTable(person).primaryKey;
    auto ids = int64Column({0, 1, 2, 3});
    txn->insertNodes(person, {idP}, cudf::table_view({ids->view()}));
    catalog::RelTableDefinition knows;
    knows.name = "knows";
    knows.fromTo = {{"Person", "Person"}};
    auto rel = txn->createRelTable(knows);
    auto s = int64Column({0, 3, 1, 0});
    auto d = int64Column({1, 2, 3, 3});
    txn->insertRels(rel, s->view(), d->view(), {}, cudf::table_view(std::vector<cudf::column_view>{}));
    auto before = txn->topology(rel);
    auto more = int64Column({4, 5, 6});
    txn->insertNodes(person, {idP}, cudf::table_view({more->view()}));
    auto after = txn->topology(rel);
    EXPECT_NE(before.get(), after.get());
    EXPECT_EQ(after->forward.numSources(), 7);
    EXPECT_EQ(after->backward.numSources(), 7);
    auto host = [](const rmm::device_uvector<int64_t>& v) {
        std::vector<int64_t> h(v.size());
        cudaMemcpy(h.data(), v.data(), h.size() * 8, cudaMemcpyDeviceToHost);
        return h;
    };
    EXPECT_EQ(host(after->forward.offsets()), (std::vector<int64_t>{0, 2, 3, 3, 4, 4, 4, 4}));
    EXPECT_EQ(host(after->forward.indices()), host(before->forward.indices()));
    EXPECT_EQ(host(after->backward.offsets()), (std::vector<int64_t>{0, 0, 1, 2, 4, 4, 4, 4}));
    // The old node count is still served (from the cache) for snapshots that see it.
    EXPECT_EQ(host(before->forward.offsets()).size(), 5u);
}
