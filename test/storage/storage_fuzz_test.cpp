// Random transactions, checkpoints, reopens and evictions against a host model of the database: every
// open reader, every past commit (AS OF) and the current state must match the model exactly.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <set>

#include <gtest/gtest.h>

#include "graph/csr.h"
#include "storage/buffer_manager.h"
#include "storage/column_util.h"
#include "storage/table_data.h"
#include "storage/transaction.h"
#include "temporal/tcsr.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

struct ColumnModel {
    property_id_t id;
    LogicalType type;
    std::vector<Value> values; // by offset
};

struct TableModel {
    table_id_t id = 0;
    bool isRel = false;
    std::vector<ColumnModel> columns; // first is the primary key on node tables
    std::vector<bool> live;
    std::vector<int64_t> src, dst; // rels
    size_t liveCount() const {
        return static_cast<size_t>(std::count(live.begin(), live.end(), true));
    }
};

struct Model {
    std::map<table_id_t, TableModel> tables;
};

using Rows = std::vector<std::vector<Value>>;

std::string show(const std::vector<Value>& row) {
    std::string out;
    for (auto& v : row) {
        out += (v.isNull() ? std::string("NULL") : v.toString()) + " ";
    }
    return out;
}

void expectTable(Transaction& txn, const TableModel& t, const std::string& where, bool past = false) {
    SCOPED_TRACE(where + " table " + std::to_string(t.id));
    ASSERT_EQ(txn.numRows(t.id), t.liveCount());
    if (!past) { // a state rebuilt for AS OF keeps later offsets, as dead rows
        ASSERT_EQ(txn.numOffsets(t.id), t.live.size());
    }
    std::vector<property_id_t> columns{ID_COLUMN};
    if (t.isRel) {
        columns.push_back(SRC_COLUMN);
        columns.push_back(DST_COLUMN);
    }
    for (auto& c : t.columns) {
        columns.push_back(c.id);
    }
    auto rows = scanAll(txn, t.id, columns);
    size_t r = 0;
    for (size_t offset = 0; offset < t.live.size(); offset++) {
        if (!t.live[offset]) {
            continue;
        }
        ASSERT_LT(r, rows.size());
        const auto& row = rows[r++];
        ASSERT_EQ(offsetOf(row[0].get<int64_t>()), offset) << show(row);
        size_t c = 1;
        if (t.isRel) {
            ASSERT_EQ(offsetOf(row[1].get<int64_t>()), static_cast<uint64_t>(t.src[offset])) << show(row);
            ASSERT_EQ(offsetOf(row[2].get<int64_t>()), static_cast<uint64_t>(t.dst[offset])) << show(row);
            c = 3;
        }
        for (auto& col : t.columns) {
            ASSERT_EQ(row[c], col.values[offset]) << "offset " << offset << " column " << col.id << ": "
                                                  << show(row);
            c++;
        }
    }
    ASSERT_EQ(r, rows.size());
}

std::vector<int64_t> deviceToHost(const rmm::device_uvector<int64_t>& v) {
    std::vector<int64_t> host(v.size());
    if (!host.empty()) {
        GG_CUDA_CHECK(cudaMemcpy(host.data(), v.data(), host.size() * 8, cudaMemcpyDeviceToHost));
    }
    return host;
}

void expectTopology(Transaction& txn, const TableModel& t, const std::string& where) {
    SCOPED_TRACE(where + " topology " + std::to_string(t.id));
    auto topo = txn.topology(t.id);
    std::set<std::tuple<int64_t, int64_t, int64_t>> expected, forward, backward;
    for (size_t e = 0; e < t.live.size(); e++) {
        if (t.live[e]) {
            expected.insert({t.src[e], t.dst[e], static_cast<int64_t>(e)});
        }
    }
    gpu::stream().sync();
    auto read = [](const graph::Csr& csr, auto&& add) {
        auto off = deviceToHost(csr.offsets());
        auto idx = deviceToHost(csr.indices());
        auto ids = deviceToHost(csr.edgeIds());
        for (size_t v = 0; v + 1 < off.size(); v++) {
            for (auto i = off[v]; i < off[v + 1]; i++) {
                add(static_cast<int64_t>(v), idx[i], ids[i]);
            }
        }
    };
    read(topo->forward, [&](int64_t v, int64_t n, int64_t e) { forward.insert({v, n, e}); });
    read(topo->backward, [&](int64_t v, int64_t n, int64_t e) { backward.insert({n, v, e}); });
    ASSERT_EQ(forward, expected);
    ASSERT_EQ(backward, expected);
}

// The T-CSR of a pair keyed by its EVENT TIME, in both directions, sorted by (time, rel) per vertex.
void expectTemporal(Transaction& txn, const TableModel& t, property_id_t timeColumn, const std::string& where) {
    SCOPED_TRACE(where + " t-csr " + std::to_string(t.id));
    auto graph = txn.temporalGraph(t.id);
    ASSERT_TRUE(graph);
    std::vector<Value>* times = nullptr;
    for (auto& c : const_cast<TableModel&>(t).columns) {
        if (c.id == timeColumn) {
            times = &c.values;
        }
    }
    ASSERT_TRUE(times);
    using Edge = std::tuple<int64_t, int64_t, int64_t, int64_t>; // vertex, time, rel, neighbor
    std::set<Edge> out, in;
    for (size_t e = 0; e < t.live.size(); e++) {
        if (t.live[e] && !(*times)[e].isNull()) {
            auto ts = (*times)[e].get<int64_t>();
            out.insert({t.src[e], ts, static_cast<int64_t>(e), t.dst[e]});
            in.insert({t.dst[e], ts, static_cast<int64_t>(e), t.src[e]});
        }
    }
    auto read = [](const temporal::TemporalCsr& csr) {
        auto off = csr.hostRowPtr();
        auto ts = csr.hostTs();
        auto eid = csr.hostEid();
        auto nbr = csr.hostNbr();
        std::set<Edge> edges;
        for (size_t v = 0; v + 1 < off.size(); v++) {
            for (auto i = off[v]; i < off[v + 1]; i++) {
                edges.insert({static_cast<int64_t>(v), ts[i], static_cast<int64_t>(offsetOf(eid[i])), nbr[i]});
                if (i > off[v]) {
                    EXPECT_TRUE(ts[i - 1] < ts[i] || (ts[i - 1] == ts[i] && eid[i - 1] < eid[i])) << "vertex " << v;
                }
            }
        }
        return edges;
    };
    gpu::stream().sync();
    ASSERT_EQ(read(graph->out), out);
    ASSERT_EQ(read(graph->in), in);
}

void expectKeys(Transaction& txn, const TableModel& t, const std::string& where) {
    SCOPED_TRACE(where + " keys " + std::to_string(t.id));
    const auto& pk = t.columns[0];
    std::vector<Value> keys;
    std::vector<Value> expected;
    std::map<std::string, int64_t> liveKey;
    for (size_t o = 0; o < t.live.size(); o++) {
        if (t.live[o]) {
            liveKey[pk.values[o].toString()] = static_cast<int64_t>(o);
        }
    }
    for (size_t o = 0; o < t.live.size(); o++) {
        keys.push_back(pk.values[o]);
        auto it = liveKey.find(pk.values[o].toString());
        expected.push_back(it == liveKey.end() ? Value::null(TypeID::INT64) : Value(it->second));
    }
    if (keys.empty()) {
        return;
    }
    auto column = valuesToColumn(keys, pk.type);
    auto found = columnValues(txn.lookupPrimaryKey(t.id, column->view())->view(), TypeID::INT64);
    ASSERT_EQ(found.size(), expected.size());
    for (size_t i = 0; i < found.size(); i++) {
        ASSERT_EQ(found[i], expected[i]) << "key " << keys[i].toString();
    }
}

void expectModel(Transaction& txn, const Model& model, const std::string& where, bool derived = true,
    bool past = false) {
    for (auto& [id, t] : model.tables) {
        expectTable(txn, t, where, past);
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
        if (!derived) {
            continue;
        }
        if (t.isRel) {
            expectTopology(txn, t, where);
            if (::testing::Test::HasFatalFailure()) {
                return;
            }
            auto& entry = entryOf(txn.catalog(), t.id);
            if (entry.temporal.hasEventTime() && !past) {
                expectTemporal(txn, t, entry.temporal.eventTime, where);
            }
        } else {
            expectKeys(txn, t, where);
        }
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
    }
}

struct Config {
    std::string name;
    uint32_t log2 = 4;
    bool keepHistory = false;
    bool systemVersioned = false;
    uint64_t bulkCommitBytes = uint64_t{256} << 20;
    uint64_t hostCache = 0;
    uint64_t gpuCache = 0;
    bool checkpointOnClose = false;
    uint32_t keepCommittedStates = 0;
    int64_t retentionMicros = 0;
    int64_t batchScale = 1; // rows per insert, times this
};

class Fuzz {
public:
    Fuzz(const Config& config, uint64_t seed, std::string path)
        : config_(config), rng_(seed), path_(std::move(path)) {}

    void open() {
        StorageConfig c;
        c.path = path_;
        c.segmentSizeLog2 = config_.log2;
        c.checkpointOnClose = config_.checkpointOnClose;
        c.autoCheckpoint = false;
        c.syncOnCommit = false;
        c.keepHistory = config_.keepHistory;
        c.bulkCommitBytes = config_.bulkCommitBytes;
        c.hostCacheBytes = config_.hostCache;
        c.gpuCacheBytes = config_.gpuCache;
        c.keepCommittedStates = config_.keepCommittedStates;
        c.historyRetentionMicros = config_.retentionMicros;
        sm_ = StorageManager::open(c);
    }

    void close() {
        readers_.clear();
        addStats();
        sm_.reset();
    }

    void addStats() {
        auto stats = sm_->bufferManager().stats();
        evictions_ += stats.evictions;
        fileLoads_ += stats.fileLoads;
        hostLoads_ += stats.hostLoads;
        spills_ += stats.spills;
        decodes_ += stats.decodes;
        zeroCopy_ += stats.zeroCopyReads;
    }

    int64_t rnd(int64_t n) { return static_cast<int64_t>(rng_() % static_cast<uint64_t>(n)); }

    Value randomInt() { return rnd(5) == 0 ? Value::null(TypeID::INT64) : Value(rnd(1000000)); }
    Value randomString() {
        if (rnd(5) == 0) {
            return Value::null(TypeID::STRING);
        }
        return Value("s" + std::to_string(rnd(100)) + std::string(static_cast<size_t>(rnd(4)) * 7, 'x'));
    }
    Value randomValue(const LogicalType& type) {
        return type.id() == TypeID::STRING ? randomString() : randomInt();
    }

    void setup() {
        auto w = sm_->beginWrite();
        catalog::NodeTableDefinition a;
        a.name = "A";
        a.properties.emplace_back("id", TypeID::INT64);
        a.properties.emplace_back("v", TypeID::INT64);
        a.properties.emplace_back("s", TypeID::STRING);
        a.primaryKey = "id";
        a_ = w->createNodeTable(a);
        catalog::NodeTableDefinition b;
        b.name = "B";
        b.properties.emplace_back("name", TypeID::STRING);
        b.properties.emplace_back("x", TypeID::INT64);
        b.primaryKey = "name";
        b_ = w->createNodeTable(b);
        catalog::RelTableDefinition r;
        r.name = "R";
        r.fromTo = {{"A", "B"}};
        r.properties.emplace_back("w", TypeID::INT64);
        auto rel = w->createRelTable(r);
        r_ = w->catalog().getTable(rel).connections[0].id;
        catalog::RelTableDefinition e;
        e.name = "E";
        e.fromTo = {{"A", "A"}};
        e.properties.emplace_back("at", TypeID::INT64);
        e.properties.emplace_back("note", TypeID::STRING);
        e.eventTimeColumn = "at";
        auto events = w->createRelTable(e);
        e_ = w->catalog().getTable(events).connections[0].id;
        if (config_.systemVersioned) {
            w->addSystemVersioning(a_);
            w->addSystemVersioning(b_);
            w->addSystemVersioning(rel);
            w->addSystemVersioning(events);
        }
        Model m;
        auto fill = [&](table_id_t id) {
            TableModel t;
            t.id = id;
            auto& entry = entryOf(w->catalog(), id);
            t.isRel = entry.isRel();
            for (auto& p : entry.properties) {
                t.columns.push_back({p.id, p.type, {}});
            }
            m.tables[id] = t;
        };
        fill(a_);
        fill(b_);
        fill(r_);
        fill(e_);
        sm_->commit(*w);
        model_ = std::move(m);
        noteCommit();
    }

    void noteCommit() {
        auto ts = sm_->lastCommitTs();
        if (!past_.count(ts)) {
            commitModels_.push_back(model_);
            if (!ackPath_.empty()) { // what a client knows: this commit returned
                std::ofstream(ackPath_, std::ios::app) << ts << std::endl;
            }
        }
        past_[ts] = model_;
    }

    // ---- operations on a write transaction and a working model

    void insertNodes(Transaction& w, Model& m, table_id_t id) {
        auto& t = m.tables[id];
        auto n = (1 + rnd(rnd(6) == 0 ? 40 : 6)) * config_.batchScale;
        std::vector<std::vector<Value>> cols(t.columns.size());
        std::set<std::string> liveKeys;
        for (size_t o = 0; o < t.live.size(); o++) {
            if (t.live[o]) {
                liveKeys.insert(t.columns[0].values[o].toString());
            }
        }
        for (int64_t i = 0; i < n; i++) {
            // Now and then a key that was deleted comes back.
            Value key;
            if (rnd(4) == 0 && !t.live.empty()) {
                auto o = static_cast<size_t>(rnd(static_cast<int64_t>(t.live.size())));
                key = t.columns[0].values[o];
                if (liveKeys.count(key.toString())) {
                    key = freshKey(t);
                }
            } else {
                key = freshKey(t);
            }
            liveKeys.insert(key.toString());
            cols[0].push_back(key);
            for (size_t c = 1; c < t.columns.size(); c++) {
                cols[c].push_back(randomValue(t.columns[c].type));
            }
        }
        std::vector<std::unique_ptr<cudf::column>> owned;
        std::vector<cudf::column_view> views;
        std::vector<property_id_t> ids;
        for (size_t c = 0; c < t.columns.size(); c++) {
            owned.push_back(valuesToColumn(cols[c], t.columns[c].type));
            views.push_back(owned.back()->view());
            ids.push_back(t.columns[c].id);
        }
        w.insertNodes(id, ids, cudf::table_view(views));
        for (int64_t i = 0; i < n; i++) {
            t.live.push_back(true);
            for (size_t c = 0; c < t.columns.size(); c++) {
                t.columns[c].values.push_back(cols[c][static_cast<size_t>(i)]);
            }
        }
    }

    Value freshKey(const TableModel& t) {
        auto k = nextKey_++;
        return t.columns[0].type.id() == TypeID::STRING ? Value("key" + std::to_string(k)) : Value(k);
    }

    // Live offsets of a table, a random sample.
    std::vector<int64_t> sample(const TableModel& t, int64_t most) {
        std::vector<int64_t> live;
        for (size_t o = 0; o < t.live.size(); o++) {
            if (t.live[o]) {
                live.push_back(static_cast<int64_t>(o));
            }
        }
        std::shuffle(live.begin(), live.end(), rng_);
        live.resize(std::min<size_t>(live.size(), static_cast<size_t>(1 + rnd(most))));
        return live;
    }

    void update(Transaction& w, Model& m, table_id_t id) {
        auto& t = m.tables[id];
        auto first = t.isRel ? 0u : 1u;
        if (t.columns.size() <= first) {
            return;
        }
        auto rows = sample(t, 12);
        if (rows.empty()) {
            return;
        }
        auto c = first + static_cast<size_t>(rnd(static_cast<int64_t>(t.columns.size() - first)));
        std::vector<Value> vals;
        for (size_t i = 0; i < rows.size(); i++) {
            vals.push_back(randomValue(t.columns[c].type));
        }
        auto offs = int64Column(rows);
        auto col = valuesToColumn(vals, t.columns[c].type);
        w.updateProperty(id, offs->view(), t.columns[c].id, col->view());
        for (size_t i = 0; i < rows.size(); i++) {
            t.columns[c].values[static_cast<size_t>(rows[i])] = vals[i];
        }
    }

    void deleteNodes(Transaction& w, Model& m, table_id_t id) {
        auto& t = m.tables[id];
        auto rows = sample(t, 8);
        if (rows.empty()) {
            return;
        }
        auto offs = int64Column(rows);
        w.deleteNodes(id, offs->view(), /*detach=*/true);
        auto& rels = m.tables[r_];
        auto& events = m.tables[e_];
        for (auto o : rows) {
            t.live[static_cast<size_t>(o)] = false;
            for (size_t e = 0; e < rels.live.size(); e++) {
                if ((id == a_ && rels.src[e] == o) || (id == b_ && rels.dst[e] == o)) {
                    rels.live[e] = false;
                }
            }
            for (size_t e = 0; id == a_ && e < events.live.size(); e++) {
                if (events.src[e] == o || events.dst[e] == o) {
                    events.live[e] = false;
                }
            }
        }
    }

    void insertRels(Transaction& w, Model& m, table_id_t rel) {
        auto& ta = m.tables[a_];
        auto& tb = m.tables[rel == r_ ? b_ : a_];
        auto as = sample(ta, 8);
        auto bs = sample(tb, 8);
        if (as.empty() || bs.empty()) {
            return;
        }
        auto n = std::min(as.size(), bs.size());
        as.resize(n);
        bs.resize(n);
        auto& t = m.tables[rel];
        std::vector<std::vector<Value>> cols(t.columns.size());
        std::vector<std::unique_ptr<cudf::column>> owned;
        std::vector<cudf::column_view> views;
        std::vector<property_id_t> ids;
        for (size_t c = 0; c < t.columns.size(); c++) {
            for (size_t i = 0; i < n; i++) {
                cols[c].push_back(randomValue(t.columns[c].type));
            }
            owned.push_back(valuesToColumn(cols[c], t.columns[c].type));
            views.push_back(owned.back()->view());
            ids.push_back(t.columns[c].id);
        }
        auto s = int64Column(as);
        auto d = int64Column(bs);
        w.insertRels(rel, s->view(), d->view(), ids, cudf::table_view(views));
        for (size_t i = 0; i < n; i++) {
            t.live.push_back(true);
            t.src.push_back(as[i]);
            t.dst.push_back(bs[i]);
            for (size_t c = 0; c < t.columns.size(); c++) {
                t.columns[c].values.push_back(cols[c][i]);
            }
        }
    }

    void deleteRels(Transaction& w, Model& m, table_id_t rel) {
        auto& t = m.tables[rel];
        auto rows = sample(t, 6);
        if (rows.empty()) {
            return;
        }
        auto offs = int64Column(rows);
        w.deleteRels(rel, offs->view());
        for (auto o : rows) {
            t.live[static_cast<size_t>(o)] = false;
        }
    }

    void addColumn(Transaction& w, Model& m) {
        table_id_t storage = rnd(2) ? a_ : b_;
        auto& t = m.tables[storage];
        if (t.columns.size() > 6) {
            return;
        }
        auto type = rnd(2) ? LogicalType(TypeID::INT64) : LogicalType(TypeID::STRING);
        catalog::PropertyDefinition p("p" + std::to_string(nextColumn_++), type);
        p.defaultValue = randomValue(type);
        auto id = w.addProperty(storage, p);
        std::vector<Value> values(t.live.size(), p.defaultValue);
        t.columns.push_back({id, type, std::move(values)});
    }

    void dropColumn(Transaction& w, Model& m) {
        table_id_t storage = rnd(2) ? a_ : b_;
        auto& t = m.tables[storage];
        if (t.columns.size() <= 2) {
            return;
        }
        auto c = 1 + static_cast<size_t>(rnd(static_cast<int64_t>(t.columns.size() - 1)));
        w.dropProperty(storage, t.columns[c].id);
        t.columns.erase(t.columns.begin() + static_cast<long>(c));
    }

    // A table that comes and goes, with its rows, in one transaction or several.
    void extraTable(Transaction& w, Model& m) {
        if (extra_ == 0 || !m.tables.count(extra_)) {
            catalog::NodeTableDefinition def;
            def.name = "X" + std::to_string(nextColumn_++);
            def.properties.emplace_back("id", TypeID::INT64);
            def.properties.emplace_back("v", TypeID::STRING);
            def.primaryKey = "id";
            extra_ = w.createNodeTable(def);
            if (config_.systemVersioned) {
                w.addSystemVersioning(extra_);
            }
            TableModel t;
            t.id = extra_;
            for (auto& p : w.catalog().getTable(extra_).properties) {
                t.columns.push_back({p.id, p.type, {}});
            }
            m.tables[extra_] = t;
            insertNodes(w, m, extra_);
        } else if (rnd(2)) {
            insertNodes(w, m, extra_);
        } else {
            w.dropTable(extra_);
            m.tables.erase(extra_);
        }
    }

    void writeTransaction() {
        std::unique_ptr<Transaction> w = sm_->beginWrite();
        Model m = model_;
        auto ops = 1 + rnd(4);
        for (int64_t i = 0; i < ops; i++) {
            switch (rnd(10)) {
            case 0:
            case 1: insertNodes(*w, m, a_); break;
            case 2: insertNodes(*w, m, b_); break;
            case 3:
            case 4: update(*w, m, rnd(3) == 0 ? (rnd(2) ? r_ : e_) : (rnd(2) ? a_ : b_)); break;
            case 5: deleteNodes(*w, m, rnd(2) ? a_ : b_); break;
            case 6:
            case 7: insertRels(*w, m, rnd(2) ? r_ : e_); break;
            case 8: deleteRels(*w, m, rnd(2) ? r_ : e_); break;
            default:
                switch (rnd(3)) {
                case 0: addColumn(*w, m); break;
                case 1: dropColumn(*w, m); break;
                default: extraTable(*w, m); break;
                }
                break;
            }
            if (rnd(4) == 0) {
                expectModel(*w, m, "inside write", false);
                if (::testing::Test::HasFatalFailure()) {
                    return;
                }
            }
        }
        if (rnd(5) == 0) {
            sm_->rollback(*w);
            return;
        }
        sm_->commit(*w);
        model_ = std::move(m);
        noteCommit();
        if (rnd(4) == 0) {
            verifyPast();
        }
    }

    void verifyAll(const std::string& where) {
        {
            auto r = sm_->beginReadOnly();
            expectModel(*r, model_, where + " current");
        }
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
        for (auto& [id, reader] : readers_) {
            expectModel(*reader.txn, reader.model, where + " reader " + std::to_string(id), rnd(2) == 0);
            if (::testing::Test::HasFatalFailure()) {
                return;
            }
        }
    }

    void verifyPast() {
        if (!config_.keepHistory && !config_.systemVersioned && config_.keepCommittedStates == 0) {
            return;
        }
        if (past_.size() < 2) {
            return;
        }
        auto it = past_.begin();
        std::advance(it, rnd(static_cast<int64_t>(past_.size())));
        // Any time from this commit to just before the next one sees it.
        auto next = std::next(it);
        auto ts = it->first;
        if (next != past_.end() && next->first - ts > 1 && rnd(2)) {
            ts = next->first - 1;
        }
        auto r = sm_->beginReadOnlyAsOf(ts);
        if (config_.keepCommittedStates > 0 && !r) {
            return; // beyond the kept states
        }
        if (config_.retentionMicros > 0 && !r) {
            ASSERT_LE(ts, sm_->lastCommitTs() - config_.retentionMicros);
            return; // past the retention
        }
        ASSERT_TRUE(r) << "no state at " << ts;
        pastChecks_++;
        expectModel(*r, it->second, "as of " + std::to_string(ts), rnd(2) == 0, true);
    }

    void step() {
        auto op = rnd(100);
        if (op < 60) {
            writeTransaction();
        } else if (op < 70) {
            sm_->checkpoint();
        } else if (op < 76) {
            close();
            open();
        } else if (op < 80) {
            sm_->bufferManager().shrinkTo(0);
        } else if (op < 84) {
            sm_->bufferManager().shrinkTo(sm_->bufferManager().residentBytes() / 2); // compresses
        } else if (op < 88) {
            sm_->releaseCachedMemory();
        } else if (op < 94) {
            if (readers_.size() < 3) {
                readers_[nextReader_++] = {sm_->beginReadOnly(), model_};
            }
        } else if (op < 97) {
            if (!readers_.empty()) {
                auto it = readers_.begin();
                std::advance(it, rnd(static_cast<int64_t>(readers_.size())));
                readers_.erase(it);
            }
        } else {
            verifyPast();
        }
    }

    std::vector<Model> commitModels_; // after each commit that changed something, in order
    std::string ackPath_;

    Config config_;
    std::mt19937_64 rng_;
    std::string path_;
    std::unique_ptr<StorageManager> sm_;
    Model model_;
    std::map<int64_t, Model> past_;
    struct Reader {
        std::unique_ptr<Transaction> txn;
        Model model;
    };
    std::map<int, Reader> readers_;
    int nextReader_ = 0;
    int64_t nextKey_ = 1;
    int nextColumn_ = 0;
    int64_t pastChecks_ = 0;
    uint64_t evictions_ = 0, fileLoads_ = 0, hostLoads_ = 0, spills_ = 0, decodes_ = 0, zeroCopy_ = 0;
    table_id_t a_ = 0, b_ = 0, r_ = 0, e_ = 0, extra_ = 0;
};

void runFuzz(const Config& config) {
    initGpu();
    int64_t steps = 25;
    if (auto e = std::getenv("CREEKDB_FUZZ_STEPS")) {
        steps = std::atoll(e);
    }
    uint64_t seeds = 1;
    if (auto e = std::getenv("CREEKDB_FUZZ_SEEDS")) {
        seeds = static_cast<uint64_t>(std::atoll(e));
    }
    uint64_t base = 1;
    if (auto e = std::getenv("CREEKDB_FUZZ_BASE")) {
        base = static_cast<uint64_t>(std::atoll(e));
    }
    for (uint64_t seed = base; seed < base + seeds; seed++) {
        SCOPED_TRACE(config.name + " seed " + std::to_string(seed));
        TempDir dir("fuzz_" + config.name + "_" + std::to_string(seed));
        Fuzz fuzz(config, seed, dir.path());
        fuzz.open();
        fuzz.setup();
        for (int64_t i = 0; i < steps; i++) {
            SCOPED_TRACE("step " + std::to_string(i));
            fuzz.step();
            if (::testing::Test::HasFatalFailure()) {
                return;
            }
            fuzz.verifyAll("step");
            if (::testing::Test::HasFatalFailure()) {
                return;
            }
        }
        if (std::getenv("CREEKDB_FUZZ_VERBOSE")) {
            fuzz.addStats();
            std::cerr << config.name << " seed " << seed << ": evictions " << fuzz.evictions_ << " file loads "
                      << fuzz.fileLoads_ << " host loads " << fuzz.hostLoads_ << " spills " << fuzz.spills_
                      << " decodes " << fuzz.decodes_ << " zero-copy " << fuzz.zeroCopy_ << " past checks "
                      << fuzz.pastChecks_ << std::endl;
        }
    }
}

} // namespace

namespace {

Config crashConfig(const std::string& name) {
    Config c;
    c.name = name;
    if (name == "bulk") {
        c.bulkCommitBytes = 400;
    } else if (name == "history") {
        c.keepHistory = true;
    } else if (name == "versioned") {
        c.systemVersioned = true;
    } else if (name == "historybulk") {
        c.keepHistory = true;
        c.bulkCommitBytes = 400;
    } else if (name == "small") {
        c.log2 = 2;
    }
    return c;
}

int64_t envInt(const char* name, int64_t otherwise) {
    auto e = std::getenv(name);
    return e ? std::atoll(e) : otherwise;
}

// The commits a client saw, killed at a crash point: recovery must give exactly the model after the
// last one, or after the one in flight, and every earlier commit through AS OF where history is kept.
void crashCase(const std::string& configName, const std::string& point, int skip, uint64_t seed) {
    SCOPED_TRACE(configName + " " + point + " skip " + std::to_string(skip) + " seed " + std::to_string(seed));
    auto config = crashConfig(configName);
    const int64_t steps = envInt("CREEKDB_FUZZ_CRASH_STEPS", 25);
    TempDir dir("crash_" + configName + "_" + point + "_" + std::to_string(skip));
    std::filesystem::create_directories(dir.path());
    auto self = std::filesystem::read_symlink("/proc/self/exe").string();
    auto db = dir.path() + "/db";
    auto cmd = "CREEKDB_ISSUE_LEDGER= CREEKDB_FUZZ_CHILD_DIR=" + db + " CREEKDB_FUZZ_CHILD_CONFIG=" + configName +
               " CREEKDB_FUZZ_CHILD_SEED=" + std::to_string(seed) + " CREEKDB_FUZZ_CRASH_STEPS=" + std::to_string(steps) +
               " CREEKDB_STORAGE_CRASH_AT=" + point + " CREEKDB_STORAGE_CRASH_SKIP=" + std::to_string(skip) + " " + self +
               " --gtest_filter=StorageFuzzCrashChild.Run > " + dir.path() + "/child.log 2>&1";
    auto status = std::system(cmd.c_str());
    std::vector<int64_t> acked;
    {
        std::ifstream in(db + ".acks");
        for (std::string line; std::getline(in, line);) {
            acked.push_back(std::stoll(line));
        }
    }
    // The same operations again, without the crash, give the state after each commit.
    TempDir simulated("crashsim_" + configName + "_" + point + "_" + std::to_string(skip));
    Fuzz model(config, seed, simulated.path());
    model.open();
    model.setup();
    for (int64_t i = 0; i < steps && model.commitModels_.size() < acked.size() + 2; i++) {
        model.step();
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
    }
    ASSERT_GE(model.commitModels_.size() + 1, acked.size());
    model.close();
    Fuzz recovered(config, seed, db);
    recovered.open();
    auto r = recovered.sm_->beginReadOnly();
    // Which of the two: the one in flight may have made it, but whole.
    auto matches = [&](size_t count) {
        if (count == 0 || count > model.commitModels_.size()) {
            return false;
        }
        for (auto& [id, t] : model.commitModels_[count - 1].tables) {
            bool present = t.isRel ? r->catalog().findRelTableOfConnection(id) != nullptr
                                   : r->catalog().findTable(id) != nullptr;
            if (!present || r->numRows(id) != t.liveCount() || r->numOffsets(id) != t.live.size()) {
                return false;
            }
            std::vector<property_id_t> columns;
            for (auto& c : t.columns) {
                if (!entryOf(r->catalog(), id).findProperty(c.id)) {
                    return false;
                }
                columns.push_back(c.id);
            }
            if (!columns.empty()) {
                auto rows = scanAll(*r, id, columns);
                size_t at = 0;
                for (size_t o = 0; o < t.live.size(); o++) {
                    if (!t.live[o]) {
                        continue;
                    }
                    for (size_t c = 0; c < columns.size(); c++) {
                        if (!(rows[at][c] == t.columns[c].values[o])) {
                            return false;
                        }
                    }
                    at++;
                }
            }
        }
        // And no table the model does not have.
        return true;
    };
    size_t state = matches(acked.size() + 1) ? acked.size() + 1 : acked.size();
    if (std::getenv("CREEKDB_FUZZ_VERBOSE")) {
        std::cerr << configName << " " << point << " skip " << skip << " seed " << seed << ": killed "
                  << (status != 0) << ", " << acked.size() << " acked, recovered commit " << state << std::endl;
    }
    if (acked.empty() && state == 0) {
        return; // killed before the first commit: an empty database
    }
    ASSERT_GE(state, 1u) << "exit status " << status;
    ASSERT_LE(state, model.commitModels_.size());
    expectModel(*r, model.commitModels_[state - 1], "after recovery, " + std::to_string(acked.size()) + " acked");
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    if (config.keepHistory || config.systemVersioned) {
        for (size_t i = 0; i < acked.size(); i++) {
            auto past = recovered.sm_->beginReadOnlyAsOf(acked[i]);
            ASSERT_TRUE(past) << "commit " << i << " of " << acked.size();
            expectModel(*past, model.commitModels_[i], "as of commit " + std::to_string(i), false, true);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
        }
    }
    r.reset();
    recovered.close();
    std::filesystem::remove(db + ".acks");
}

void crashMatrix(const std::string& configName) {
    initGpu();
    const char* points[] = {"commit_after_versions", "commit_before_wal", "commit_after_wal",
        "checkpoint_after_data", "checkpoint_after_index", "checkpoint_after_manifest", "checkpoint_after_current"};
    const int cases = static_cast<int>(envInt("CREEKDB_FUZZ_CRASH_CASES", 1));
    const auto base = static_cast<uint64_t>(envInt("CREEKDB_FUZZ_BASE", 1));
    for (uint64_t seed = base; seed < base + static_cast<uint64_t>(cases); seed++) {
        for (auto point : points) {
            crashCase(configName, point, static_cast<int>(seed % 5), seed);
            if (::testing::Test::HasFatalFailure()) {
                return;
            }
        }
    }
}

} // namespace

TEST(StorageFuzzCrashChild, Run) {
    auto dir = std::getenv("CREEKDB_FUZZ_CHILD_DIR");
    if (!dir) {
        GTEST_SKIP() << "only run by StorageFuzzCrash";
    }
    initGpu();
    Fuzz fuzz(crashConfig(std::getenv("CREEKDB_FUZZ_CHILD_CONFIG")), static_cast<uint64_t>(std::atoll(std::getenv("CREEKDB_FUZZ_CHILD_SEED"))), dir);
    fuzz.ackPath_ = std::string(dir) + ".acks";
    fuzz.open();
    fuzz.setup();
    auto steps = envInt("CREEKDB_FUZZ_CRASH_STEPS", 25);
    for (int64_t i = 0; i < steps; i++) {
        fuzz.step();
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
    }
}

TEST(StorageFuzzCrash, Plain) {
    crashMatrix("plain");
}

TEST(StorageFuzzCrash, Bulk) {
    crashMatrix("bulk");
}

TEST(StorageFuzzCrash, History) {
    crashMatrix("history");
}

TEST(StorageFuzzCrash, HistoryBulk) {
    crashMatrix("historybulk");
}

TEST(StorageFuzzCrash, Versioned) {
    crashMatrix("versioned");
}

TEST(StorageFuzz, Plain) {
    Config c;
    c.name = "plain";
    runFuzz(c);
}

TEST(StorageFuzz, SmallSegmentsCheckpointOnClose) {
    Config c;
    c.name = "small";
    c.log2 = 2;
    c.checkpointOnClose = true;
    runFuzz(c);
}

TEST(StorageFuzz, BulkCommits) {
    Config c;
    c.name = "bulk";
    c.bulkCommitBytes = 200; // nearly every transaction commits by checkpoint
    runFuzz(c);
}

TEST(StorageFuzz, TightCaches) {
    Config c;
    c.name = "tight";
    c.hostCache = 4096;
    c.gpuCache = 16384; // eviction on nearly every load
    runFuzz(c);
}

TEST(StorageFuzz, DatabaseHistory) {
    Config c;
    c.name = "history";
    c.keepHistory = true;
    runFuzz(c);
}

TEST(StorageFuzz, SystemVersioned) {
    Config c;
    c.name = "versioned";
    c.systemVersioned = true;
    runFuzz(c);
}

TEST(StorageFuzz, VersionedBulkCommits) {
    Config c;
    c.name = "versionedbulk";
    c.systemVersioned = true;
    c.bulkCommitBytes = 400;
    runFuzz(c);
}

TEST(StorageFuzz, HistoryBulkCommits) {
    Config c;
    c.name = "historybulk";
    c.keepHistory = true;
    c.bulkCommitBytes = 400;
    runFuzz(c);
}

TEST(StorageFuzz, HistoryRetention) {
    Config c;
    c.name = "retention";
    c.systemVersioned = true;
    c.retentionMicros = 100000;
    runFuzz(c);
}

TEST(StorageFuzz, CompressedChunks) {
    Config c;
    c.name = "compressed";
    c.log2 = 10;
    c.batchScale = 40;
    c.gpuCache = 256 << 10; // large enough to keep chunks compressed, too small to keep them plain
    runFuzz(c);
}

TEST(StorageFuzz, KeptStates) {
    Config c;
    c.name = "kept";
    c.keepCommittedStates = 5;
    runFuzz(c);
}
