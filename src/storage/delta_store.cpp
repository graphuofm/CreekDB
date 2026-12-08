// CW-01..CW-05: the host delta of CPU write transactions (see delta_store.h).
#include "storage/delta_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "catalog/serializer.h"
#include "common/gpu.h"
#include "common/log.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"
#include "storage/host_pack.h"
#include "storage/internal_id.h"
#include "storage/secondary_index.h"
#include "storage/storage_manager.h"
#include "storage/table_ops.h"
#include "storage/wal.h"

namespace creekdb::storage {

namespace {

int64_t nowMicros() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch())
        .count();
}

bool isText(TypeID id) {
    return id == TypeID::STRING || id == TypeID::BLOB || id == TypeID::JSON || id == TypeID::UUID;
}

constexpr auto GATE_WAIT = std::chrono::seconds(60);
// How long a small write waits for a GPU writer to open the gate before it takes the GPU path (CW11).
constexpr auto WRITER_GATE_WAIT = std::chrono::milliseconds(100);

// The version a snapshot reads; nullptr when the row did not exist then.
const RowVersion* visibleAt(const std::vector<RowVersion>& chain, int64_t at) {
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        if (it->ts <= at) {
            return &*it;
        }
    }
    return nullptr;
}

std::vector<catalog::ConstraintDefinition> uniqueConstraints(const catalog::Catalog& catalog, table_id_t table) {
    std::vector<catalog::ConstraintDefinition> out;
    for (const auto* c : catalog.constraints()) {
        if (c->kind == catalog::ConstraintKind::UNIQUE && c->table == table) {
            out.push_back(*c);
        }
    }
    return out;
}

std::string lowerName(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// The values of `columns` in a row of `layout`.
std::vector<Value> keyValues(const RowImage& row, const std::vector<StoredColumn>& layout,
    const std::vector<property_id_t>& columns) {
    std::vector<Value> out;
    for (auto c : columns) {
        for (size_t i = 0; i < layout.size(); i++) {
            if (layout[i].id == c) {
                out.push_back(row[i]);
                break;
            }
        }
    }
    return out;
}

size_t layoutIndex(const std::vector<StoredColumn>& layout, property_id_t id) {
    for (size_t i = 0; i < layout.size(); i++) {
        if (layout[i].id == id) {
            return i;
        }
    }
    throw InternalException("CPU write: column " + std::to_string(id) + " is not stored");
}

[[noreturn]] void conflict(const catalog::Catalog& catalog, table_id_t table, const std::string& what) {
    throw TransactionException("Write conflict on " + entryOf(catalog, table).name + " (" + what +
                               "): another transaction committed a change to it after this one began. "
                               "Retry the transaction.");
}

} // namespace

// ---------------------------------------------------------------- keys

std::optional<std::string> encodeKey(const std::vector<Value>& values) {
    std::string out;
    for (const auto& v : values) {
        if (v.isNull()) {
            return std::nullopt;
        }
        const auto id = v.type().id();
        out.push_back(static_cast<char>(id));
        if (isText(id)) {
            const auto n = static_cast<uint32_t>(v.str().size());
            out.append(reinterpret_cast<const char*>(&n), sizeof(n));
            out.append(v.str());
        } else if (id == TypeID::DOUBLE) {
            double d = v.get<double>();
            d = d == 0.0 ? 0.0 : std::isnan(d) ? std::nan("") : d; // -0 = 0; one NaN
            out.append(reinterpret_cast<const char*>(&d), sizeof(d));
        } else if (id == TypeID::FLOAT) {
            float f = v.get<float>();
            f = f == 0.0f ? 0.0f : std::isnan(f) ? std::nanf("") : f;
            out.append(reinterpret_cast<const char*>(&f), sizeof(f));
        } else {
            const auto raw = v.get<std::array<uint8_t, 16>>();
            out.append(reinterpret_cast<const char*>(raw.data()), raw.size());
        }
    }
    return out;
}

std::optional<uint64_t> HostKeyIndex::find(const std::string& key, int64_t at) const {
    auto it = map_.find(key);
    if (it == map_.end()) {
        return std::nullopt;
    }
    for (const auto& e : it->second) {
        if (e.from <= at && at < e.to) {
            return e.offset;
        }
    }
    return std::nullopt;
}

const HostKeyIndex::Entry* HostKeyIndex::liveNow(const std::string& key, uint64_t except) const {
    auto it = map_.find(key);
    if (it == map_.end()) {
        return nullptr;
    }
    for (const auto& e : it->second) {
        if (e.to == FOREVER && e.offset != except) {
            return &e;
        }
    }
    return nullptr;
}

void HostKeyIndex::add(const std::string& key, uint64_t offset, int64_t from) {
    map_[key].push_back({offset, from, FOREVER});
}

void HostKeyIndex::end(const std::string& key, uint64_t offset, int64_t to) {
    auto it = map_.find(key);
    if (it == map_.end()) {
        return;
    }
    for (auto& e : it->second) {
        if (e.offset == offset && e.to == FOREVER) {
            e.to = to;
        }
    }
}

void HostKeyIndex::undoAfter(int64_t ts) {
    for (auto it = map_.begin(); it != map_.end();) {
        auto& entries = it->second;
        entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.from > ts; }),
            entries.end());
        for (auto& e : entries) {
            if (e.to != FOREVER && e.to > ts) {
                e.to = FOREVER;
            }
        }
        it = entries.empty() ? map_.erase(it) : std::next(it);
    }
}

void HostKeyIndex::eraseOffsets(const std::unordered_set<uint64_t>& offsets) {
    for (auto it = map_.begin(); it != map_.end();) {
        auto& entries = it->second;
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                          [&](const Entry& e) { return e.to != FOREVER || offsets.count(e.offset) > 0; }),
            entries.end());
        it = entries.empty() ? map_.erase(it) : std::next(it);
    }
}

void HostKeyIndex::prune(int64_t ts) {
    for (auto it = map_.begin(); it != map_.end();) {
        auto& entries = it->second;
        entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.to <= ts; }),
            entries.end());
        it = entries.empty() ? map_.erase(it) : std::next(it);
    }
}

std::vector<std::pair<std::string, uint64_t>> HostKeyIndex::live() const {
    std::vector<std::pair<std::string, uint64_t>> out;
    for (const auto& [key, entries] : map_) {
        for (const auto& e : entries) {
            if (e.to == FOREVER) {
                out.emplace_back(key, e.offset);
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------- the store

DeltaStore::DeltaStore(StorageManager& manager, int64_t lastCommitTs)
    : manager_(manager), durableTs_(lastCommitTs), mergedTs_(lastCommitTs), lastTs_(lastCommitTs) {}

DeltaStore::~DeltaStore() = default;

int64_t DeltaStore::nextTs() {
    std::lock_guard lock(clockMutex_);
    lastTs_ = std::max(nowMicros(), lastTs_ + 1);
    return lastTs_;
}

void DeltaStore::noteGpuCommit(int64_t ts) {
    int64_t d = durableTs_.load();
    while (d < ts && !durableTs_.compare_exchange_weak(d, ts)) {
    }
}

std::unique_ptr<CpuTransaction> DeltaStore::begin(std::shared_ptr<const catalog::Catalog> catalog,
    std::function<void()> interruptCheck) {
    // A-L3: the delta is bounded. At the limit a statement takes the GPU path, whose gate merges the delta first
    // (and reports why, when it cannot be merged); StorageManager::beginCpuWrite has tried a merge before.
    if (atUnmergedLimit()) {
        return nullptr;
    }
    {
        std::unique_lock gate(gateMutex_);
        // A checkpoint is waited for; a GPU writer for WRITER_GATE_WAIT (A-M2): most GPU writes are one statement
        // of some tens of milliseconds, and a small write that gave up at once failed on the GPU path ("only one
        // write transaction") or became a GPU writer itself and closed the gate for the next. Past the wait (an
        // explicit transaction holds the writer) the statement takes the GPU path as before. In slices: the
        // statement's interrupt and timeout count here too (A-M4), and on a lost context the holder may never end.
        const auto writerDeadline = std::chrono::steady_clock::now() + WRITER_GATE_WAIT;
        while (checkpointClosed_ != 0 || writerClosed_ != 0) {
            if (gpu::contextLost()) {
                throw RuntimeException(gpu::contextLostReason());
            }
            if (checkpointClosed_ == 0 && std::chrono::steady_clock::now() >= writerDeadline) {
                return nullptr;
            }
            if (interruptCheck) {
                gate.unlock();
                interruptCheck();
                gate.lock();
                if (checkpointClosed_ == 0 && writerClosed_ == 0) {
                    break;
                }
            }
            gateCv_.wait_for(gate, std::chrono::milliseconds(10));
        }
        running_++;
    }
    std::lock_guard lock(mutex_);
    const int64_t snapshot = durableTs_.load();
    snapshots_.insert(snapshot);
    return std::unique_ptr<CpuTransaction>(
        new CpuTransaction(*this, snapshot, std::move(catalog), std::move(interruptCheck)));
}

void DeltaStore::closeGate(bool checkpoint) {
    std::unique_lock gate(gateMutex_);
    (checkpoint ? checkpointClosed_ : writerClosed_)++;
    // CPU transactions take microseconds plus one WAL sync. A deadline all the same: the caller (a GPU writer,
    // a checkpoint, the database closing) must not wait forever on one that is stuck; it opens the gate again.
    if (!gateCv_.wait_for(gate, GATE_WAIT, [&] { return running_ == 0; })) {
        throw TransactionException("Timeout waiting for " + std::to_string(running_) +
                                   " running CPU write transaction(s) to end.");
    }
}

void DeltaStore::openGate(bool checkpoint) {
    {
        std::lock_guard gate(gateMutex_);
        auto& n = checkpoint ? checkpointClosed_ : writerClosed_;
        n = std::max(0, n - 1);
    }
    gateCv_.notify_all();
}

void DeltaStore::end(CpuTransaction& txn) {
    {
        std::lock_guard lock(mutex_);
        auto it = snapshots_.find(txn.snapshot_);
        if (it != snapshots_.end()) {
            snapshots_.erase(it);
        }
    }
    {
        std::lock_guard gate(gateMutex_);
        running_--;
    }
    gateCv_.notify_all();
}

int64_t DeltaStore::oldestSnapshot() const {
    return snapshots_.empty() ? INT64_MAX : *snapshots_.begin();
}

DeltaStore::HostTable& DeltaStore::host(table_id_t table, const catalog::Catalog& catalog) {
    auto state = manager_.currentState();
    auto it = state->tables.find(table);
    if (it == state->tables.end()) {
        throw RuntimeException("Table id " + std::to_string(table) + " has no data.");
    }
    const auto& data = *it->second;
    auto& t = tables_[table];
    if (t.id == catalog::INVALID_TABLE_ID || t.syncedVersion != data.version) {
        if (t.id != catalog::INVALID_TABLE_ID && !t.dirty.empty()) {
            throw InternalException("CPU write: the GPU state of table " + std::to_string(table) +
                                    " changed while the delta had unmerged rows");
        }
        stats_.cachedRows -= t.chains.size();
        // The row cache goes; the key indexes stay as of the version they describe (indexVersion), for
        // ensureIndexes to bring up to date from the table's change log (A-L2). A load in progress stays one.
        auto pk = std::move(t.pk);
        auto unique = std::move(t.unique);
        const auto indexVersion = t.indexVersion;
        const bool loading = t.loading;
        t = HostTable{};
        t.pk = std::move(pk);
        t.unique = std::move(unique);
        t.indexVersion = indexVersion;
        t.loading = loading;
        t.id = table;
        t.syncedVersion = data.version;
        t.isRel = data.isRel;
        t.layout = storedColumns(catalog, table);
        t.nextOffset = data.numOffsets;
        t.gpuNumOffsets = data.numOffsets;
    }
    return t;
}

// ---------------------------------------------------------------- key indexes (CW-05; review 3: A-H1, A-L2)

namespace {

constexpr size_t INDEX_BATCH = size_t{1} << 20;

// What a table's change log says happened to it since `version` (TableChange); nullopt: the chain does not reach
// back that far (DDL, a rewrite, a chain grown too long) or it is not worth following: the index is loaded again.
struct ChangedRows {
    std::vector<uint64_t> inserted;
    std::unordered_set<uint64_t> deleted;
    std::map<property_id_t, std::vector<uint64_t>> updated;
};

std::optional<ChangedRows> changedSince(const TableData& data, uint64_t version) {
    auto changes = rowChangesSince(data, version); // the walk the secondary indexes use (I2)
    if (!changes) {
        return std::nullopt;
    }
    // Most of the table changed: loading it again is the cheaper way.
    const uint64_t limit = data.numRows / 2 + 1024;
    uint64_t rows = 0;
    for (const auto& [first, last] : changes->inserted) {
        rows += last - first;
    }
    for (const auto& c : changes->deleted) {
        rows += static_cast<uint64_t>(c->size());
    }
    for (const auto& [property, c] : changes->updated) {
        rows += static_cast<uint64_t>(c->size());
    }
    if (rows > limit) {
        return std::nullopt;
    }
    ChangedRows out;
    const auto offsetsOf = [&](const cudf::column& column, auto&& add) {
        for (const auto& v : toValues(column.view(), TypeID::INT64)) {
            if (!v.isNull()) {
                add(static_cast<uint64_t>(v.get<int64_t>()));
            }
        }
    };
    for (const auto& [first, last] : changes->inserted) {
        for (uint64_t o = first; o < last; o++) {
            out.inserted.push_back(o);
        }
    }
    for (const auto& c : changes->deleted) {
        offsetsOf(*c, [&](uint64_t o) { out.deleted.insert(o); });
    }
    for (const auto& [property, c] : changes->updated) {
        auto& list = out.updated[property];
        offsetsOf(*c, [&](uint64_t o) { list.push_back(o); });
    }
    return out;
}

// Adds the live rows among `offsets` (in range) to an index over `columns`.
void addRows(HostKeyIndex& index, const catalog::TableEntry& entry, const TableData& data, std::vector<uint64_t> offsets,
    const std::vector<property_id_t>& columns, uint32_t log2) {
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
    std::vector<LogicalType> types;
    for (auto c : columns) {
        types.push_back(entry.findProperty(c)->type);
    }
    for (size_t first = 0; first < offsets.size(); first += INDEX_BATCH) {
        const size_t last = std::min(offsets.size(), first + INDEX_BATCH);
        std::vector<Value> boxed;
        boxed.reserve(last - first);
        for (size_t i = first; i < last; i++) {
            boxed.emplace_back(static_cast<int64_t>(offsets[i]));
        }
        auto positions = toColumn(boxed, TypeID::INT64);
        auto rows = gatherRows(entry, data, positions->view(), columns, log2);
        auto alive = toValues(liveAt(data, positions->view(), log2)->view(), TypeID::BOOL);
        std::vector<std::vector<Value>> values;
        for (size_t i = 0; i < columns.size(); i++) {
            values.push_back(toValues(rows->view().column(static_cast<int>(i)), types[i]));
        }
        for (size_t r = 0; r < last - first; r++) {
            if (alive[r].isNull() || alive[r].get<uint8_t>() == 0) {
                continue;
            }
            std::vector<Value> tuple;
            for (size_t i = 0; i < columns.size(); i++) {
                tuple.push_back(std::move(values[i][r]));
            }
            if (auto k = encodeKey(tuple)) {
                index.add(*k, offsets[first + r], 0);
            }
        }
    }
}

} // namespace

struct DeltaStore::IndexWork {
    table_id_t table = catalog::INVALID_TABLE_ID;
    uint64_t version = 0; // the table version to describe
    uint64_t from = 0;    // the version pk and unique describe now
    std::unique_ptr<HostKeyIndex> pk;
    UniqueIndexes unique;
    uint64_t loads = 0, catchUps = 0;
};

HostKeyIndex& DeltaStore::uniqueOf(HostTable& t, const catalog::ConstraintDefinition& c) {
    return *t.unique.at(std::make_pair(lowerName(c.name), c.properties));
}

bool DeltaStore::indexesCurrent(const HostTable& t, const catalog::Catalog& catalog) const {
    if (!t.pk || t.loading || t.indexVersion != t.syncedVersion) {
        return false;
    }
    for (const auto& c : uniqueConstraints(catalog, t.id)) {
        if (!t.unique.count(std::make_pair(lowerName(c.name), c.properties))) {
            return false;
        }
    }
    return true;
}

void DeltaStore::ensureIndexes(table_id_t table, const catalog::Catalog& catalog,
    const std::function<void()>& interruptCheck) {
    if (!entryOf(catalog, table).isNode()) {
        return;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(indexWaitMs_.load());
    std::unique_lock lock(mutex_);
    for (;;) {
        auto state = manager_.currentState();
        auto& t = host(table, catalog);
        if (indexesCurrent(t, catalog)) {
            return;
        }
        if (t.loading) {
            // Another transaction reads this table's keys from the GPU. Waited for in slices: a call on a dying
            // context may never return, and this statement has an interrupt and a timeout of its own.
            if (gpu::contextLost()) {
                throw RuntimeException(gpu::contextLostReason());
            }
            if (std::chrono::steady_clock::now() > deadline) {
                throw TransactionException("Timeout waiting for the host key index of table " + entryOf(catalog, table).name +
                                           ", which another transaction is loading from the GPU.");
            }
            if (interruptCheck) {
                lock.unlock();
                interruptCheck();
                lock.lock();
            }
            indexCv_.wait_for(lock, std::chrono::milliseconds(20));
            continue;
        }
        auto data = state->tables.find(table);
        if (data == state->tables.end() || data->second->version != t.syncedVersion) {
            continue; // the committed state moved between the two reads: host() follows it next time round
        }
        if (!t.dirty.empty() && !t.pk) {
            throw InternalException("CPU write: table " + std::to_string(table) + " has unmerged rows and no key index");
        }
        IndexWork work;
        work.table = table;
        work.version = t.syncedVersion;
        work.from = t.indexVersion;
        work.pk = std::move(t.pk);
        work.unique = std::move(t.unique);
        t.unique.clear();
        t.loading = true;
        auto hook = indexLoadHook_;
        lock.unlock();
        // Outside the lock (A-H1): begin(), reads, commits and merges of other tables go on meanwhile. No commit
        // can change this table's keys before the indexes are back: a commit needs them.
        std::exception_ptr error;
        bool unavailable = false;
        CpuPathUnavailable why;
        try {
            if (hook) {
                hook(table);
            }
            buildIndexes(work, *state, catalog);
        } catch (const CpuPathUnavailable& e) {
            unavailable = true;
            why = e;
        } catch (...) {
            error = std::current_exception();
        }
        lock.lock();
        auto it = tables_.find(table);
        if (it != tables_.end()) {
            auto& now = it->second;
            now.loading = false;
            if (!error && !unavailable) {
                // Also when the GPU state moved on meanwhile: the indexes are then the base of the next catch-up.
                now.pk = std::move(work.pk);
                now.unique = std::move(work.unique);
                now.indexVersion = work.version;
                stats_.indexLoads += work.loads;
                stats_.indexCatchUps += work.catchUps;
            }
        }
        indexCv_.notify_all();
        if (unavailable) {
            throw why;
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }
}

void DeltaStore::buildIndexes(IndexWork& work, const DatabaseState& state, const catalog::Catalog& catalog) {
    const auto& data = *state.tables.at(work.table);
    const auto& entry = entryOf(catalog, work.table);
    if (data.numRows > indexMaxRows_.load()) {
        // A-L2: about 150 bytes of host memory a key. Such a table keeps no host index; its writes run on the GPU.
        throw CpuPathUnavailable{"table " + entry.name + " has " + std::to_string(data.numRows) +
                                 " rows, more than cpu_write_index_rows"};
    }
    const auto log2 = manager_.config().segmentSizeLog2;
    const bool stale = work.from != work.version;
    std::optional<ChangedRows> changes;
    if (stale && (work.pk || !work.unique.empty())) {
        changes = changedSince(data, work.from);
    }
    // Brings an index of version work.from up to date: the entries of deleted rows and of rows whose key columns
    // were set go, the rows inserted or set since come in with the values they have now.
    const auto catchUp = [&](HostKeyIndex& index, const std::vector<property_id_t>& columns) {
        auto removed = changes->deleted;
        auto candidates = changes->inserted;
        for (const auto& [property, offsets] : changes->updated) {
            if (std::find(columns.begin(), columns.end(), property) != columns.end()) {
                removed.insert(offsets.begin(), offsets.end());
                candidates.insert(candidates.end(), offsets.begin(), offsets.end());
            }
        }
        if (!removed.empty()) {
            index.eraseOffsets(removed); // one pass over the index, no read from the GPU
        }
        addRows(index, entry, data, std::move(candidates), columns, log2);
        work.catchUps++;
    };
    if (work.pk && stale && changes) {
        catchUp(*work.pk, {entry.primaryKey});
    } else if (!work.pk || stale) {
        // The whole index, from the GPU's (one copy).
        work.pk.reset();
        auto index = primaryKeyIndex(entry, data);
        auto keys = toValues(index->keys->view(), entry.primaryKeyProperty().type);
        auto offsets = toValues(index->offsets->view(), TypeID::INT64);
        auto pk = std::make_unique<HostKeyIndex>();
        for (size_t i = 0; i < keys.size(); i++) {
            if (auto k = encodeKey({keys[i]})) {
                pk->add(*k, static_cast<uint64_t>(offsets[i].get<int64_t>()), 0);
            }
        }
        work.pk = std::move(pk);
        work.loads++;
    }
    UniqueIndexes unique;
    for (const auto& c : uniqueConstraints(catalog, work.table)) {
        auto key = std::make_pair(lowerName(c.name), c.properties);
        auto old = work.unique.find(key);
        if (old != work.unique.end() && (!stale || changes)) {
            if (stale) {
                catchUp(*old->second, c.properties);
            }
            unique[key] = std::move(old->second);
            continue;
        }
        if (old != work.unique.end()) {
            old->second.reset(); // not two copies at once
        }
        std::vector<property_id_t> columns{ID_COLUMN};
        columns.insert(columns.end(), c.properties.begin(), c.properties.end());
        auto index = std::make_unique<HostKeyIndex>();
        for (uint32_t s = 0; s < data.segments.size(); s++) {
            auto chunk = readSegmentRows(entry, data, s, columns);
            if (chunk.numRows() == 0) {
                continue;
            }
            std::vector<std::vector<Value>> values;
            for (size_t i = 0; i < columns.size(); i++) {
                values.push_back(toValues(chunk.table->view().column(static_cast<int>(i)), chunk.types[i]));
            }
            for (size_t r = 0; r < values[0].size(); r++) {
                std::vector<Value> tuple;
                for (size_t i = 1; i < columns.size(); i++) {
                    tuple.push_back(values[i][r]);
                }
                if (auto k = encodeKey(tuple)) {
                    index->add(*k, offsetOf(values[0][r].get<int64_t>()), 0);
                }
            }
        }
        unique[key] = std::move(index);
        work.loads++;
    }
    work.unique = std::move(unique); // indexes of constraints that were dropped go
    work.from = work.version;
}

std::vector<RowPtr> DeltaStore::fetchBase(table_id_t table, const catalog::Catalog& catalog,
    const std::vector<uint64_t>& offsets, uint64_t& version) {
    auto state = manager_.currentState();
    const auto& data = *state->tables.at(table);
    version = data.version;
    const auto& entry = entryOf(catalog, table);
    auto layout = storedColumns(catalog, table);
    std::vector<Value> boxed;
    for (auto o : offsets) {
        boxed.emplace_back(static_cast<int64_t>(o));
    }
    auto positions = toColumn(boxed, TypeID::INT64);
    std::vector<property_id_t> columns;
    for (const auto& c : layout) {
        columns.push_back(c.id);
    }
    const auto log2 = manager_.config().segmentSizeLog2;
    auto rows = gatherRows(entry, data, positions->view(), columns, log2);
    auto live = liveAt(data, positions->view(), log2);
    std::vector<std::vector<Value>> values;
    for (size_t i = 0; i < layout.size(); i++) {
        values.push_back(toValues(rows->view().column(static_cast<int>(i)), layout[i].type));
    }
    auto alive = toValues(live->view(), TypeID::BOOL);
    std::vector<RowPtr> out(offsets.size());
    for (size_t r = 0; r < offsets.size(); r++) {
        if (alive[r].isNull() || alive[r].get<uint8_t>() == 0) {
            continue;
        }
        auto row = std::make_shared<RowImage>();
        row->reserve(layout.size());
        for (size_t i = 0; i < layout.size(); i++) {
            row->push_back(std::move(values[i][r]));
        }
        out[r] = std::move(row);
    }
    {
        std::lock_guard lock(mutex_);
        stats_.baseFetches++;
    }
    return out;
}

// ---------------------------------------------------------------- commit

bool DeltaStore::commit(CpuTransaction& txn) {
    const auto& catalog = *txn.catalog_;
    for (;;) {
        // The key indexes of every table written, loaded outside the lock (A-H1). They cannot go stale again
        // before the lock is taken (this transaction keeps GPU writers and checkpoints at the gate); asked again
        // all the same.
        for (auto& [table, rows] : txn.writes_) {
            ensureIndexes(table, catalog, txn.interruptCheck_);
        }
        std::unique_lock lock(mutex_);
        bool ready = true;
        for (auto& [table, rows] : txn.writes_) {
            ready &= !entryOf(catalog, table).isNode() || indexesCurrent(host(table, catalog), catalog);
        }
        if (ready) {
            return commitLocked(txn, lock);
        }
    }
}

bool DeltaStore::commitLocked(CpuTransaction& txn, std::unique_lock<std::mutex>& lock) {
    const auto& catalog = *txn.catalog_;
    const int64_t snapshot = txn.snapshot_;
    // 0. Rows the transaction read and did not write (A-M1): had one changed since the snapshot, what the
    // statement computed from it would not hold at its commit time (write skew). With this check a commit is
    // what running the statement alone at its commit time would have done.
    for (auto& [table, offsets] : txn.reads_) {
        auto it = tables_.find(table);
        if (it == tables_.end()) {
            continue;
        }
        auto written = txn.writes_.find(table);
        for (auto offset : offsets) {
            if (written != txn.writes_.end() && written->second.count(offset)) {
                continue; // checked below
            }
            auto chain = it->second.chains.find(offset);
            if (chain != it->second.chains.end() && chain->second.back().ts > snapshot) {
                stats_.conflicts++;
                conflict(catalog, table, "row offset " + std::to_string(offset) + ", read by this transaction");
            }
        }
    }
    // 1. Conflicts: a row this transaction changes, or a key it takes, changed after its snapshot.
    for (auto& [table, rows] : txn.writes_) {
        auto& t = host(table, catalog);
        const auto& entry = entryOf(catalog, table);
        for (auto& [offset, local] : rows) {
            if (local.inserted) {
                continue;
            }
            auto chain = t.chains.find(offset);
            if (chain != t.chains.end() && chain->second.back().ts > snapshot) {
                stats_.conflicts++;
                conflict(catalog, table, "row offset " + std::to_string(offset));
            }
        }
        if (entry.isNode()) {
            auto& pk = *t.pk;
            const auto pkAt = layoutIndex(t.layout, entry.primaryKey);
            std::set<uint64_t> deleted;
            for (auto& [offset, local] : rows) {
                if (!local.inserted && !local.after) {
                    deleted.insert(offset);
                }
            }
            for (auto& [offset, local] : rows) {
                if (local.inserted && local.after) {
                    auto k = encodeKey({(*local.after)[pkAt]});
                    const auto* e = k ? pk.liveNow(*k) : nullptr;
                    if (e && !deleted.count(e->offset)) {
                        stats_.conflicts++;
                        conflict(catalog, table, "primary key " + (*local.after)[pkAt].toString());
                    }
                }
            }
        }
        for (const auto& c : uniqueConstraints(catalog, table)) {
            if (!entry.isNode()) {
                break;
            }
            auto& index = uniqueOf(t, c);
            // Keys this transaction gives up (deleted rows, values changed away) may be taken again.
            std::set<uint64_t> freed;
            for (auto& [offset, local] : rows) {
                if (!local.inserted && local.before &&
                    (!local.after || encodeKey(keyValues(*local.before, t.layout, c.properties)) !=
                                         encodeKey(keyValues(*local.after, t.layout, c.properties)))) {
                    freed.insert(offset);
                }
            }
            for (auto& [offset, local] : rows) {
                if (!local.after) {
                    continue;
                }
                auto values = keyValues(*local.after, t.layout, c.properties);
                auto k = encodeKey(values);
                if (!k || (!local.inserted && encodeKey(keyValues(*local.before, t.layout, c.properties)) == k)) {
                    continue;
                }
                const auto* e = index.liveNow(*k, local.inserted ? UINT64_MAX : offset);
                if (e && !freed.count(e->offset)) {
                    stats_.conflicts++;
                    conflict(catalog, table, "UNIQUE constraint " + c.name);
                }
            }
        }
    }
    // 2. The commit time, then offsets for the new rows in commit order.
    const int64_t ts = nextTs();
    txn.commitTs_ = ts;
    for (auto& [table, rows] : txn.writes_) {
        auto& t = host(table, catalog);
        uint64_t count = 0;
        for (auto& [offset, local] : rows) {
            count += local.inserted ? 1 : 0;
        }
        txn.firstOffset_[table] = t.nextOffset;
        t.nextOffset += count;
    }
    // Rels to new nodes name them by provisional offset: give them the real one.
    auto finalId = [&](const Value& v) -> Value {
        if (v.isNull()) {
            return v;
        }
        const auto id = v.get<int64_t>();
        if (!isProvisional(offsetOf(id))) {
            return v;
        }
        return Value::fixed(v.type(), makeInternalId(tableIdOf(id), txn.finalOffset(tableIdOf(id), offsetOf(id))));
    };
    // 3. Install the versions and key entries; the WAL record in the format GPU writes use. Whatever fails in
    // here (memory, a record over packHost's limit) takes back what was installed (A-M6): versions with a commit
    // time and no WAL record would become visible with the next durable commit.
    catalog::BinaryWriter wal;
    try {
    for (auto seq : txn.sequences_) {
        wal.write(WalOp::SEQUENCE);
        wal.write(seq);
        wal.write(manager_.sequenceCurrent(seq));
    }
    for (auto& [table, rows] : txn.writes_) {
        auto& t = host(table, catalog);
        const auto& entry = entryOf(catalog, table);
        HostKeyIndex* pk = entry.isNode() ? t.pk.get() : nullptr;
        const size_t pkAt = entry.isNode() ? layoutIndex(t.layout, entry.primaryKey) : 0;
        std::vector<std::pair<catalog::ConstraintDefinition, HostKeyIndex*>> uniques;
        for (const auto& c : uniqueConstraints(catalog, table)) {
            if (entry.isNode()) {
                uniques.emplace_back(c, &uniqueOf(t, c));
            }
        }
        auto touch = [&](uint64_t offset, RowVersion v, const RowPtr& before) {
            auto& chain = t.chains[offset];
            if (chain.empty()) {
                stats_.cachedRows++;
                if (before) {
                    chain.push_back({0, false, before});
                }
            }
            chain.push_back(std::move(v));
            if (t.dirty.insert(offset).second) {
                unmergedRows_++;
            }
            if (chain.size() > 1) {
                t.multi.insert(offset);
            }
        };
        std::vector<std::vector<Value>> appended(t.layout.size());
        std::vector<uint64_t> deleted;
        std::map<size_t, std::pair<std::vector<Value>, std::vector<Value>>> updated; // column -> (offsets, values)
        for (auto& [offset, local] : rows) {
            if (local.inserted) {
                auto row = std::make_shared<RowImage>(*local.after);
                if (t.isRel) {
                    (*row)[0] = finalId((*row)[0]);
                    (*row)[1] = finalId((*row)[1]);
                }
                const uint64_t at = txn.finalOffset(table, offset);
                touch(at, {ts, false, row}, nullptr);
                if (pk) {
                    if (auto k = encodeKey({(*row)[pkAt]})) {
                        pk->add(*k, at, ts);
                    }
                }
                for (auto& [c, index] : uniques) {
                    if (auto k = encodeKey(keyValues(*row, t.layout, c.properties))) {
                        index->add(*k, at, ts);
                    }
                }
                for (size_t i = 0; i < row->size(); i++) {
                    appended[i].push_back((*row)[i]);
                }
                continue;
            }
            if (!local.after) {
                touch(offset, {ts, true, local.before}, local.before);
                if (pk) {
                    if (auto k = encodeKey({(*local.before)[pkAt]})) {
                        pk->end(*k, offset, ts);
                    }
                }
                for (auto& [c, index] : uniques) {
                    if (auto k = encodeKey(keyValues(*local.before, t.layout, c.properties))) {
                        index->end(*k, offset, ts);
                    }
                }
                deleted.push_back(offset);
                continue;
            }
            touch(offset, {ts, false, local.after}, local.before);
            for (auto& [c, index] : uniques) {
                auto old = encodeKey(keyValues(*local.before, t.layout, c.properties));
                auto now = encodeKey(keyValues(*local.after, t.layout, c.properties));
                if (old != now) {
                    if (old) {
                        index->end(*old, offset, ts);
                    }
                    if (now) {
                        index->add(*now, offset, ts);
                    }
                }
            }
            for (size_t i = 0; i < t.layout.size(); i++) {
                if (!((*local.after)[i] == (*local.before)[i])) {
                    updated[i].first.emplace_back(static_cast<int64_t>(offset));
                    updated[i].second.push_back((*local.after)[i]);
                }
            }
        }
        if (!appended[0].empty()) {
            std::vector<LogicalType> types;
            for (const auto& c : t.layout) {
                types.push_back(c.type);
            }
            wal.write(WalOp::APPEND);
            wal.write(table);
            wal.write(txn.firstOffset_[table]);
            packHost(types, appended).write(wal);
        }
        for (auto& [i, change] : updated) {
            wal.write(WalOp::UPDATE);
            wal.write(table);
            wal.write(t.layout[i].id);
            packHost({LogicalType(TypeID::INT64), t.layout[i].type}, {change.first, change.second}).write(wal);
        }
        if (!deleted.empty()) {
            std::vector<Value> offsets;
            for (auto o : deleted) {
                offsets.emplace_back(static_cast<int64_t>(o));
            }
            wal.write(WalOp::DELETE);
            wal.write(table);
            packHost({LogicalType(TypeID::INT64)}, {offsets}).write(wal);
        }
        if (commitHook_) {
            commitHook_(table);
        }
    }
    } catch (...) {
        undoPending(ts - 1); // commit times are unique: exactly this transaction's versions and key entries
        throw;
    }
    stats_.commits++;
    if (manager_.inMemory()) {
        noteGpuCommit(ts); // nothing to write: durable at once
        return false;
    }
    queue_.push_back({ts, std::move(wal.buffer())});
    return waitDurable(lock, ts);
}

bool DeltaStore::waitDurable(std::unique_lock<std::mutex>& lock, int64_t ts) {
    bool checkpoint = false;
    while (durableTs_.load() < ts) {
        if (ts <= failedUpTo_) {
            throw StorageException("The commit could not be written to the WAL: it was rolled back with the "
                                   "transactions committing beside it.");
        }
        if (leader_) {
            durableCv_.wait(lock);
            continue;
        }
        leader_ = true;
        auto batch = std::move(queue_);
        queue_.clear();
        lock.unlock();
        std::exception_ptr error;
        try {
            std::vector<std::pair<int64_t, const std::vector<char>*>> records;
            for (const auto& q : batch) {
                records.emplace_back(q.ts, &q.payload);
            }
            manager_.appendWalRecords(records);
        } catch (...) {
            error = std::current_exception();
        }
        lock.lock();
        leader_ = false;
        if (error) {
            // What was queued after this group built on it: all of it goes.
            failedUpTo_ = std::max({failedUpTo_, batch.back().ts, queue_.empty() ? 0 : queue_.back().ts});
            queue_.clear();
            undoPending(durableTs_.load());
            durableCv_.notify_all();
            std::rethrow_exception(error);
        }
        noteGpuCommit(batch.back().ts);
        stats_.walBatches++;
        checkpoint = manager_.walPastCheckpointThreshold();
        durableCv_.notify_all();
    }
    return checkpoint;
}

void DeltaStore::undoPending(int64_t after) {
    for (auto& [id, t] : tables_) {
        uint64_t next = t.gpuNumOffsets;
        for (auto it = t.dirty.begin(); it != t.dirty.end();) {
            auto chain = t.chains.find(*it);
            auto& versions = chain->second;
            while (!versions.empty() && versions.back().ts > after) {
                versions.pop_back();
            }
            const bool pending = !versions.empty() && versions.back().ts > mergedTs_;
            if (versions.empty() || (versions.size() == 1 && versions[0].ts == 0)) {
                if (versions.empty()) {
                    t.chains.erase(chain);
                    stats_.cachedRows--;
                }
            } else if (*it >= t.gpuNumOffsets) {
                next = std::max(next, *it + 1);
            }
            if (pending) {
                ++it;
            } else {
                it = t.dirty.erase(it);
                unmergedRows_--;
            }
        }
        t.nextOffset = next;
        if (t.pk) {
            t.pk->undoAfter(after);
        }
        for (auto& [k, index] : t.unique) {
            index->undoAfter(after);
        }
    }
}

// ---------------------------------------------------------------- merge

DeltaBatch DeltaStore::collect(int64_t from, int64_t to) {
    std::lock_guard lock(mutex_);
    DeltaBatch batch;
    batch.from = from;
    batch.to = to;
    for (auto& [id, t] : tables_) {
        if (t.dirty.empty()) {
            continue;
        }
        DeltaTableBatch b;
        b.table = id;
        b.layout = t.layout;
        b.firstInsert = t.gpuNumOffsets;
        std::vector<uint64_t> rows(t.dirty.begin(), t.dirty.end());
        std::sort(rows.begin(), rows.end());
        for (auto offset : rows) {
            const auto& chain = t.chains.at(offset);
            const RowVersion* now = visibleAt(chain, to);
            if (!now || now->ts <= from) {
                continue;
            }
            const RowVersion* before = visibleAt(chain, from);
            if (!before) {
                if (offset != b.firstInsert + b.inserts.size()) {
                    throw InternalException("delta merge: inserted rows of table " + std::to_string(id) +
                                            " are not contiguous at offset " + std::to_string(offset));
                }
                b.inserts.push_back(now->row);
                if (now->deleted) {
                    b.deletes.push_back(offset);
                }
            } else if (before->deleted) {
                continue;
            } else if (now->deleted) {
                b.deletes.push_back(offset);
            } else {
                for (size_t i = 0; i < t.layout.size(); i++) {
                    if (!((*now->row)[i] == (*before->row)[i])) {
                        auto& u = b.updates[t.layout[i].id];
                        u.first.push_back(offset);
                        u.second.push_back((*now->row)[i]);
                    }
                }
            }
            batch.rows++;
        }
        if (!b.inserts.empty() || !b.deletes.empty() || !b.updates.empty()) {
            batch.tables.push_back(std::move(b));
        }
    }
    return batch;
}

void DeltaStore::finishMerge(const DeltaBatch& batch, const std::function<bool()>& publish,
    const std::map<table_id_t, uint64_t>& versions) {
    std::lock_guard lock(mutex_);
    if (!publish()) {
        return;
    }
    mergedTs_ = std::max(mergedTs_, batch.to);
    for (const auto& b : batch.tables) {
        auto it = tables_.find(b.table);
        if (it == tables_.end()) {
            continue;
        }
        auto v = versions.find(b.table);
        if (v != versions.end()) {
            // The key indexes hold the delta's commits already: they describe the merged version too.
            if (it->second.indexVersion == it->second.syncedVersion) {
                it->second.indexVersion = v->second;
            }
            it->second.syncedVersion = v->second;
        }
        it->second.gpuNumOffsets = b.firstInsert + b.inserts.size();
    }
    for (auto& [id, t] : tables_) {
        for (auto it = t.dirty.begin(); it != t.dirty.end();) {
            if (t.chains.at(*it).back().ts <= mergedTs_) {
                it = t.dirty.erase(it);
                unmergedRows_--;
            } else {
                ++it;
            }
        }
    }
    stats_.merges++;
    stats_.mergedRows += batch.rows;
    collectGarbage();
}

void DeltaStore::collectGarbage() {
    // Versions older than the newest one every running snapshot and the GPU columns see are not read again.
    const int64_t keep = std::min(mergedTs_, oldestSnapshot());
    for (auto& [id, t] : tables_) {
        for (auto it = t.multi.begin(); it != t.multi.end();) {
            auto chain = t.chains.find(*it);
            auto& versions = chain->second;
            size_t newest = versions.size();
            for (size_t i = versions.size(); i-- > 0;) {
                if (versions[i].ts <= keep) {
                    newest = i;
                    break;
                }
            }
            if (newest != versions.size() && newest > 0) {
                versions.erase(versions.begin(), versions.begin() + static_cast<long>(newest));
            }
            if (versions.size() > 1) {
                ++it;
                continue;
            }
            it = t.multi.erase(it);
            // A delete the GPU columns hold: nothing left to know on the host.
            if (versions[0].deleted && versions[0].ts <= mergedTs_ && !t.dirty.count(chain->first)) {
                t.chains.erase(chain);
                stats_.cachedRows--;
            }
        }
        if (t.pk && ++t.sincePrune > 1024) {
            t.pk->prune(keep);
            for (auto& [k, index] : t.unique) {
                index->prune(keep);
            }
            t.sincePrune = 0;
        }
    }
    if (stats_.cachedRows <= cacheLimit_) {
        return;
    }
    // Over the cache limit: drop rows the GPU columns hold as they are.
    for (auto& [id, t] : tables_) {
        for (auto it = t.chains.begin(); it != t.chains.end() && stats_.cachedRows > cacheLimit_ / 2;) {
            if (it->second.size() == 1 && it->second[0].ts <= keep && !t.dirty.count(it->first)) {
                it = t.chains.erase(it);
                stats_.cachedRows--;
            } else {
                ++it;
            }
        }
    }
}

DeltaStats DeltaStore::stats() const {
    std::lock_guard lock(mutex_);
    auto s = stats_;
    s.durableTs = durableTs_.load();
    s.mergedTs = mergedTs_;
    s.unmergedRows = unmergedRows_.load();
    s.hostTables = tables_.size();
    return s;
}

std::vector<std::pair<std::string, uint64_t>> DeltaStore::hostPrimaryKeys(table_id_t table) {
    auto catalog = manager_.catalog();
    for (;;) {
        ensureIndexes(table, *catalog, {});
        std::lock_guard lock(mutex_);
        auto& t = host(table, *catalog);
        if (indexesCurrent(t, *catalog)) {
            return t.pk->live();
        }
    }
}

std::vector<std::pair<std::string, uint64_t>> DeltaStore::hostUniqueKeys(table_id_t table, const std::string& constraint) {
    auto catalog = manager_.catalog();
    for (;;) {
        ensureIndexes(table, *catalog, {});
        std::lock_guard lock(mutex_);
        auto& t = host(table, *catalog);
        if (!indexesCurrent(t, *catalog)) {
            continue;
        }
        for (const auto& c : uniqueConstraints(*catalog, table)) {
            if (lowerName(c.name) == lowerName(constraint)) {
                return uniqueOf(t, c).live();
            }
        }
        throw RuntimeException("No UNIQUE constraint " + constraint + ".");
    }
}

void DeltaStore::dropIndexesForTests(table_id_t table) {
    std::lock_guard lock(mutex_);
    auto it = tables_.find(table);
    if (it != tables_.end() && !it->second.loading && it->second.dirty.empty()) {
        it->second.pk.reset();
        it->second.unique.clear();
    }
}

void DeltaStore::forgetDroppedTables() {
    auto state = manager_.currentState();
    std::lock_guard lock(mutex_);
    for (auto it = tables_.begin(); it != tables_.end();) {
        auto& t = it->second;
        // A table with unmerged rows cannot have been dropped (the DDL's gate merged them); one whose index is
        // loading is left to the loader.
        if (state->tables.count(it->first) || !t.dirty.empty() || t.loading) {
            ++it;
            continue;
        }
        stats_.cachedRows -= t.chains.size();
        it = tables_.erase(it);
    }
}

void DeltaStore::setIndexLoadHookForTests(std::function<void(table_id_t)> hook) {
    std::lock_guard lock(mutex_);
    indexLoadHook_ = std::move(hook);
}

void DeltaStore::setCommitHookForTests(std::function<void(table_id_t)> hook) {
    std::lock_guard lock(mutex_);
    commitHook_ = std::move(hook);
}

// ---------------------------------------------------------------- CpuTransaction

CpuTransaction::CpuTransaction(DeltaStore& store, int64_t snapshot, std::shared_ptr<const catalog::Catalog> catalog,
    std::function<void()> interruptCheck)
    : store_(store), snapshot_(snapshot), catalog_(std::move(catalog)), interruptCheck_(std::move(interruptCheck)) {}

CpuTransaction::~CpuTransaction() {
    if (active_) {
        rollback();
    }
}

StorageManager& CpuTransaction::manager() const {
    return store_.manager_;
}

void CpuTransaction::rollback() {
    if (!active_) {
        return;
    }
    active_ = false;
    writes_.clear();
    reads_.clear();
    store_.end(*this);
}

void CpuTransaction::commit() {
    if (!active_) {
        throw TransactionException("The transaction has already ended.");
    }
    bool checkpoint = false;
    try {
        if (!writes_.empty() || !sequences_.empty()) {
            checkpoint = store_.commit(*this);
        }
    } catch (...) {
        active_ = false;
        store_.end(*this);
        throw;
    }
    active_ = false;
    store_.end(*this); // out of the gate first: the checkpoint waits for running CPU transactions
    if (checkpoint) {
        // As after a GPU commit: on the background thread (KERN-B9), never a failure of this durable commit.
        store_.manager_.requestAutoCheckpoint();
    }
}

uint64_t CpuTransaction::finalOffset(table_id_t table, uint64_t offset) const {
    if (!isProvisional(offset)) {
        return offset;
    }
    auto first = firstOffset_.find(table);
    auto rows = writes_.find(table);
    if (first == firstOffset_.end() || rows == writes_.end()) {
        throw InternalException("CPU write: provisional offset of a table without inserts");
    }
    // Inserted rows keep their order: the rank among the table's inserts that remain.
    uint64_t rank = 0;
    for (const auto& [o, local] : rows->second) {
        if (o == offset) {
            return first->second + rank;
        }
        rank += local.inserted ? 1 : 0;
    }
    throw InternalException("CPU write: unknown provisional offset");
}

const RowImage* CpuTransaction::localRow(table_id_t table, uint64_t offset, bool& deleted) const {
    deleted = false;
    auto t = writes_.find(table);
    if (t == writes_.end()) {
        return nullptr;
    }
    auto r = t->second.find(offset);
    if (r == t->second.end()) {
        return nullptr;
    }
    deleted = !r->second.after;
    return r->second.after.get();
}

uint64_t CpuTransaction::numOffsets(table_id_t table) {
    std::lock_guard lock(store_.mutex_);
    return store_.host(table, *catalog_).nextOffset;
}

std::vector<RowPtr> CpuTransaction::readRows(table_id_t table, const std::vector<uint64_t>& offsets) {
    std::vector<RowPtr> out(offsets.size());
    std::vector<size_t> missing;
    std::vector<uint64_t> missingOffsets;
    uint64_t synced = 0;
    {
        std::lock_guard lock(store_.mutex_);
        auto& t = store_.host(table, *catalog_);
        synced = t.syncedVersion;
        for (size_t i = 0; i < offsets.size(); i++) {
            const auto o = offsets[i];
            auto w = writes_.find(table);
            if (w != writes_.end()) {
                auto r = w->second.find(o);
                if (r != w->second.end()) {
                    out[i] = r->second.after;
                    continue;
                }
            }
            if (isProvisional(o)) {
                continue;
            }
            reads_[table].insert(o); // A-M1: validated at commit
            auto chain = t.chains.find(o);
            if (chain != t.chains.end()) {
                const auto* v = visibleAt(chain->second, snapshot_);
                if (v && !v->deleted) {
                    out[i] = v->row;
                }
                continue;
            }
            if (o < t.gpuNumOffsets) {
                missing.push_back(i);
                missingOffsets.push_back(o);
            }
        }
    }
    if (missing.empty()) {
        return out;
    }
    uint64_t version = 0;
    auto rows = store_.fetchBase(table, *catalog_, missingOffsets, version);
    std::lock_guard lock(store_.mutex_);
    auto& t = store_.host(table, *catalog_);
    for (size_t k = 0; k < missing.size(); k++) {
        auto chain = t.chains.find(missingOffsets[k]);
        if (chain != t.chains.end()) {
            // Someone wrote the row meanwhile (after this snapshot): the chain still holds what it read.
            const auto* v = visibleAt(chain->second, snapshot_);
            out[missing[k]] = v && !v->deleted ? v->row : nullptr;
            continue;
        }
        out[missing[k]] = rows[k];
        // Cached for the next reader when the GPU state it came from is still the one the host follows.
        if (rows[k] && version == synced && version == t.syncedVersion && store_.stats_.cachedRows < store_.cacheLimit_) {
            t.chains[missingOffsets[k]].push_back({0, false, rows[k]});
            store_.stats_.cachedRows++;
        }
    }
    return out;
}

std::optional<uint64_t> CpuTransaction::lookupKey(table_id_t table, const Value& key) {
    auto k = encodeKey({key});
    if (!k) {
        return std::nullopt;
    }
    const auto& entry = catalog_->getTable(table);
    std::optional<uint64_t> found;
    size_t pkAt = 0;
    for (;;) {
        store_.ensureIndexes(table, *catalog_, interruptCheck_); // outside the lock (A-H1)
        std::lock_guard lock(store_.mutex_);
        auto& t = store_.host(table, *catalog_);
        if (!store_.indexesCurrent(t, *catalog_)) {
            continue;
        }
        pkAt = layoutIndex(t.layout, entry.primaryKey);
        found = t.pk->find(*k, snapshot_);
        break;
    }
    auto w = writes_.find(table);
    if (w == writes_.end()) {
        return found;
    }
    if (found) {
        auto r = w->second.find(*found);
        if (r != w->second.end() && !r->second.after) {
            found.reset(); // deleted by this transaction
        }
    }
    if (!found) {
        for (const auto& [o, local] : w->second) {
            if (local.inserted && local.after && encodeKey({(*local.after)[pkAt]}) == k) {
                return o;
            }
        }
    }
    return found;
}

std::optional<uint64_t> CpuTransaction::lookupUnique(table_id_t table, const catalog::ConstraintDefinition& c,
    const std::vector<Value>& values, uint64_t self) {
    auto k = encodeKey(values);
    if (!k) {
        return std::nullopt;
    }
    std::optional<uint64_t> found;
    std::vector<StoredColumn> layout;
    for (;;) {
        store_.ensureIndexes(table, *catalog_, interruptCheck_);
        std::lock_guard lock(store_.mutex_);
        auto& t = store_.host(table, *catalog_);
        if (!store_.indexesCurrent(t, *catalog_)) {
            continue;
        }
        layout = t.layout;
        found = DeltaStore::uniqueOf(t, c).find(*k, snapshot_);
        break;
    }
    auto w = writes_.find(table);
    if (w != writes_.end()) {
        if (found) {
            // This transaction deleted that row or moved its value away.
            auto r = w->second.find(*found);
            if (r != w->second.end() &&
                (!r->second.after || encodeKey(keyValues(*r->second.after, layout, c.properties)) != k)) {
                found.reset();
            }
        }
        if (!found || *found == self) {
            for (const auto& [o, local] : w->second) {
                if (o != self && local.after && encodeKey(keyValues(*local.after, layout, c.properties)) == k) {
                    return o;
                }
            }
        }
    }
    if (found && *found == self) {
        return std::nullopt;
    }
    return found;
}

uint64_t CpuTransaction::insert(table_id_t table, RowImage row) {
    const uint64_t offset = PROVISIONAL_OFFSET | inserted_[table]++;
    auto& local = writes_[table][offset];
    local.inserted = true;
    local.after = std::make_shared<RowImage>(std::move(row));
    return offset;
}

void CpuTransaction::update(table_id_t table, uint64_t offset, RowImage row) {
    auto& rows = writes_[table];
    auto it = rows.find(offset);
    if (it != rows.end()) {
        if (!it->second.after) {
            throw InternalException("CPU write: update of a deleted row");
        }
        it->second.after = std::make_shared<RowImage>(std::move(row));
        return;
    }
    auto before = readRows(table, {offset})[0];
    if (!before) {
        throw InternalException("CPU write: update of a row that does not exist");
    }
    auto& local = writes_[table][offset];
    local.before = std::move(before);
    local.after = std::make_shared<RowImage>(std::move(row));
}

void CpuTransaction::remove(table_id_t table, uint64_t offset) {
    auto& rows = writes_[table];
    auto it = rows.find(offset);
    if (it != rows.end()) {
        if (it->second.inserted) {
            rows.erase(it);
            if (rows.empty()) {
                writes_.erase(table);
            }
            return;
        }
        it->second.after.reset();
        return;
    }
    auto before = readRows(table, {offset})[0];
    if (!before) {
        return; // already gone
    }
    auto& local = writes_[table][offset];
    local.before = std::move(before);
}

} // namespace creekdb::storage
