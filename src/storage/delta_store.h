#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "catalog/catalog.h"
#include "creekdb/value.h"
#include "storage/table_data.h"

// CW-01..CW-05 (guide/14): small write transactions run on the CPU against a host delta; the GPU columns
// catch up in batches. The pieces:
//   - commit timestamps come from one clock shared with GPU commits (StorageManager::nextCommitTs), the
//     microsecond commit times DatabaseState::commitTs already uses (TV-01);
//   - every row a CPU transaction changed has a chain of versions (RowVersion) by commit timestamp, so a
//     transaction reads its snapshot and a commit sees whether someone changed its rows since
//     (snapshot isolation, first committer wins, CW-02);
//   - the primary key and UNIQUE constraints have host indexes with the same versions (CW-05);
//   - a commit appends its WAL record to a queue; whoever finds no sync running writes the whole queue in
//     one write and one sync (group commit, CW-03). A commit becomes visible, and is acknowledged, once
//     it is durable (durableTs);
//   - StorageManager::mergeDelta folds committed versions into the GPU columns in one batch per table
//     (CW-04); GPU readers begin on a state merged up to durableTs.
// GPU write transactions and checkpoints close the gate: CPU transactions drain first, the delta is merged,
// and none start until the gate opens again (a statement then takes the GPU path, as before).
namespace creekdb::storage {

class StorageManager;
class CpuTransaction;

// The stored columns of a row, in storedColumns() order (rels: _SRC, _DST as INTERNAL_IDs first).
using RowImage = std::vector<Value>;
using RowPtr = std::shared_ptr<const RowImage>;

// One version of a row. ts 0: the row as the GPU columns held it before a CPU write (a base image, also
// what a read caches). A delete keeps the values the row had.
struct RowVersion {
    int64_t ts = 0;
    bool deleted = false;
    RowPtr row;
};

// Host copy of a key index (CW-05): the primary key of a node table or the columns of a UNIQUE
// constraint, encoded by encodeKey. An entry is visible at snapshot s when from <= s < to.
class HostKeyIndex {
public:
    struct Entry {
        uint64_t offset;
        int64_t from;
        int64_t to;
    };
    static constexpr int64_t FOREVER = INT64_MAX;
    // The row holding `key` at snapshot `at`.
    std::optional<uint64_t> find(const std::string& key, int64_t at) const;
    // An entry live now (committed, durable or not) for a row other than `except`.
    const Entry* liveNow(const std::string& key, uint64_t except = UINT64_MAX) const;
    void add(const std::string& key, uint64_t offset, int64_t from);
    void end(const std::string& key, uint64_t offset, int64_t to);
    // Takes back what commits after `ts` did (a failed group commit).
    void undoAfter(int64_t ts);
    // Catch-up from the table's change log (review 3, A-L2): drops every entry of these rows, and the entries
    // that ended (nobody reads that far back once the GPU state moved on: the gate was closed for it).
    void eraseOffsets(const std::unordered_set<uint64_t>& offsets);
    // Drops entries that ended at or before `ts` (nobody reads that far back).
    void prune(int64_t ts);
    size_t size() const { return map_.size(); }
    // (key, offset) of every entry live now.
    std::vector<std::pair<std::string, uint64_t>> live() const;

private:
    std::unordered_map<std::string, std::vector<Entry>> map_;
};

// A key of one or more values; nullopt when one is NULL (NULLs are never equal: such rows are not indexed).
std::optional<std::string> encodeKey(const std::vector<Value>& values);

// An inserted row of a CPU transaction is addressed by a provisional offset until commit gives it its own.
// The CPU path cannot take the statement now (a table past cpu_write_index_rows): nothing was written; the
// caller runs it on the GPU path. Not a creekdb::Exception on purpose: no handler in between turns it into an error.
struct CpuPathUnavailable {
    std::string why;
};

constexpr uint64_t PROVISIONAL_OFFSET = uint64_t{1} << 46;
inline bool isProvisional(uint64_t offset) {
    return (offset & PROVISIONAL_OFFSET) != 0;
}

// What the merge folds into one table: changes committed in (from, to], against the GPU's version.
struct DeltaTableBatch {
    table_id_t table = catalog::INVALID_TABLE_ID;
    std::vector<StoredColumn> layout;
    uint64_t firstInsert = 0;                           // = the GPU table's numOffsets
    std::vector<RowPtr> inserts;                        // offsets firstInsert, firstInsert + 1, ...
    std::vector<uint64_t> deletes;                      // ascending; may include inserted rows
    std::map<property_id_t, std::pair<std::vector<uint64_t>, std::vector<Value>>> updates; // ascending
};
struct DeltaBatch {
    int64_t from = 0, to = 0;
    std::vector<DeltaTableBatch> tables;
    uint64_t rows = 0;
};

struct DeltaStats {
    uint64_t commits = 0;        // CPU transactions committed
    uint64_t conflicts = 0;      // failed with a write-write conflict
    uint64_t walBatches = 0;     // group commits: one write and one sync each
    uint64_t merges = 0;
    uint64_t mergedRows = 0;
    uint64_t baseFetches = 0;    // batches of rows read from the GPU columns
    uint64_t indexLoads = 0;     // host key indexes built from the GPU (the whole table)
    uint64_t indexCatchUps = 0;  // host key indexes brought up to date from a table's change log
    uint64_t cachedRows = 0;     // row chains kept on the host
    uint64_t unmergedRows = 0;   // rows with versions the GPU columns lack (bounded: delta_max_unmerged_rows)
    uint64_t hostTables = 0;     // tables with host state
    int64_t durableTs = 0;
    int64_t mergedTs = 0;
};

class DeltaStore {
public:
    explicit DeltaStore(StorageManager& manager, int64_t lastCommitTs);
    ~DeltaStore();

    // ---- the gate (GPU writers and checkpoints)
    // A CPU transaction, or nullptr while a GPU write transaction holds the gate or the unmerged delta is at its
    // limit (the statement takes the GPU path then, whose gate merges first). Waits while a checkpoint holds the
    // gate; `interruptCheck` (the statement's interrupt and timeout: it throws) is asked while waiting, here and
    // while the transaction waits for a key index another one is loading (A-M4).
    std::unique_ptr<CpuTransaction> begin(std::shared_ptr<const catalog::Catalog> catalog,
        std::function<void()> interruptCheck = {});
    // Closes the gate and waits for the running CPU transactions. `checkpoint`: CPU transactions wait
    // instead of falling back.
    void closeGate(bool checkpoint);
    void openGate(bool checkpoint);

    // ---- time
    int64_t nextTs();
    int64_t durableTs() const { return durableTs_.load(); }
    // A GPU commit at `ts` is durable and published (the gate is closed: nothing else is pending).
    void noteGpuCommit(int64_t ts);

    // ---- merge (StorageManager::mergeDelta)
    // Changes committed in (from, to] for the GPU state with commit time `from`.
    DeltaBatch collect(int64_t from, int64_t to);
    // The merged state is published by `publish` (run under the delta's lock, so no CPU transaction sees
    // the GPU state and the host state disagree); `versions`: the new TableData version of each merged table.
    // Nothing changes when publish returns false (the GPU state moved on: the merge is thrown away).
    void finishMerge(const DeltaBatch& batch, const std::function<bool()>& publish,
        const std::map<table_id_t, uint64_t>& versions);

    DeltaStats stats() const;
    // CW-05 tests: (encoded key, offset) of every live entry of a node table's host primary-key index,
    // loading it if needed; the same for a UNIQUE constraint's index (by name).
    std::vector<std::pair<std::string, uint64_t>> hostPrimaryKeys(table_id_t table);
    std::vector<std::pair<std::string, uint64_t>> hostUniqueKeys(table_id_t table, const std::string& constraint);
    // Tests: forgets the table's host key indexes, so the next use loads them whole (what a catch-up must equal).
    void dropIndexesForTests(table_id_t table);
    // Rows a host table may cache before reads stop caching (and merges evict).
    void setCacheLimit(uint64_t rows) { cacheLimit_ = rows; }
    // A-L3: rows the delta may hold unmerged before begin() sends statements to the GPU path (at least 1).
    void setMaxUnmergedRows(uint64_t rows) { maxUnmergedRows_ = std::max<uint64_t>(rows, 1); }
    bool atUnmergedLimit() const { return unmergedRows_.load() >= maxUnmergedRows_.load(); }
    // A-L2: node tables with more rows get no host key index (CpuPathUnavailable: their writes run on the GPU).
    void setIndexMaxRows(uint64_t rows) { indexMaxRows_ = rows; }
    // A-L1: drops the host state of tables the committed state no longer has (after a GPU commit; not under
    // the manager's lock).
    void forgetDroppedTables();
    // Tests: called outside the lock before a key index is built from the GPU (A-H1); how long a transaction
    // waits for an index another one is loading; called in commit after each table's versions are installed
    // (A-M6: it may throw).
    void setIndexLoadHookForTests(std::function<void(table_id_t)> hook);
    void setIndexWaitForTests(std::chrono::milliseconds wait) { indexWaitMs_ = wait.count(); }
    void setCommitHookForTests(std::function<void(table_id_t)> hook);

private:
    friend class CpuTransaction;

    using UniqueIndexes = std::map<std::pair<std::string, std::vector<property_id_t>>, std::unique_ptr<HostKeyIndex>>;
    struct HostTable {
        table_id_t id = catalog::INVALID_TABLE_ID;
        uint64_t syncedVersion = 0; // TableData::version of the GPU state reads fall back to
        bool isRel = false;
        std::vector<StoredColumn> layout;
        uint64_t nextOffset = 0;    // the next insert's offset
        uint64_t gpuNumOffsets = 0; // offsets of the GPU state (rows past it are the delta's inserts)
        std::unordered_map<uint64_t, std::vector<RowVersion>> chains;
        std::unordered_set<uint64_t> dirty; // rows with versions the GPU columns lack
        std::unordered_set<uint64_t> multi; // rows with more than one version (what garbage collection visits)
        uint32_t sincePrune = 0;
        // The key indexes describe the GPU state of version indexVersion plus the delta's own commits. They are
        // usable when indexVersion == syncedVersion (indexesCurrent); after the GPU state moved on they stay, and
        // ensureIndexes brings them up to date from the table's change log (A-L2) or loads them again.
        std::unique_ptr<HostKeyIndex> pk;
        // UNIQUE constraints by lower-case name + columns.
        UniqueIndexes unique;
        uint64_t indexVersion = 0;
        bool loading = false; // a transaction is building the indexes outside the lock (A-H1): one at a time
    };
    struct IndexWork;
    struct Queued {
        int64_t ts;
        std::vector<char> payload;
    };

    // Under mutex_: the host state of a table, reset when the GPU state moved on without it (a GPU write,
    // DDL, a checkpoint) and nothing of it waits for a merge.
    HostTable& host(table_id_t table, const catalog::Catalog& catalog);
    // A-H1: makes the key indexes of a node table usable. Called WITHOUT mutex_: what has to be read from the GPU
    // is read outside the lock (writers of other tables go on; those of this table wait, with a deadline and a
    // look at the context). The caller then takes mutex_ and asks indexesCurrent again.
    void ensureIndexes(table_id_t table, const catalog::Catalog& catalog, const std::function<void()>& interruptCheck);
    // Under mutex_: the primary index and one index per UNIQUE constraint exist and describe the synced version.
    bool indexesCurrent(const HostTable& t, const catalog::Catalog& catalog) const;
    static HostKeyIndex& uniqueOf(HostTable& t, const catalog::ConstraintDefinition& c);
    void buildIndexes(IndexWork& work, const DatabaseState& state, const catalog::Catalog& catalog);
    // Rows of the GPU state (live or not: nullptr for deleted), fetched in one batch.
    std::vector<RowPtr> fetchBase(table_id_t table, const catalog::Catalog& catalog,
        const std::vector<uint64_t>& offsets, uint64_t& version);
    // True: the WAL passed the checkpoint threshold with this group.
    bool commit(CpuTransaction& txn);
    bool commitLocked(CpuTransaction& txn, std::unique_lock<std::mutex>& lock);
    void end(CpuTransaction& txn);
    // Waits until `ts` is durable, writing the queue when no one else does. True: see commit.
    bool waitDurable(std::unique_lock<std::mutex>& lock, int64_t ts);
    void undoPending(int64_t after);
    void collectGarbage();
    int64_t oldestSnapshot() const;

    StorageManager& manager_;
    mutable std::mutex mutex_;
    std::condition_variable durableCv_;
    std::map<table_id_t, HostTable> tables_;
    std::multiset<int64_t> snapshots_; // of running CPU transactions
    std::vector<Queued> queue_;
    bool leader_ = false;
    int64_t failedUpTo_ = 0; // commits up to here failed with their group
    std::atomic<int64_t> durableTs_{0};
    int64_t mergedTs_ = 0;
    uint64_t cacheLimit_ = 1 << 16;
    DeltaStats stats_;
    std::condition_variable indexCv_; // with mutex_: a key index load ended
    std::atomic<uint64_t> unmergedRows_{0}; // the sum of the tables' dirty rows
    std::atomic<uint64_t> maxUnmergedRows_{uint64_t{1} << 20};
    std::atomic<uint64_t> indexMaxRows_{uint64_t{1} << 25};
    std::atomic<int64_t> indexWaitMs_{60000};
    std::function<void(table_id_t)> indexLoadHook_, commitHook_; // tests, under mutex_

    std::mutex clockMutex_;
    int64_t lastTs_ = 0;

    std::mutex gateMutex_;
    std::condition_variable gateCv_;
    int writerClosed_ = 0, checkpointClosed_ = 0, running_ = 0;
};

// A CPU write transaction (CW-01): reads its snapshot (the delta over the GPU columns) and its own writes;
// writes stay local until commit. Not thread-safe: one statement on one thread.
class CpuTransaction {
public:
    ~CpuTransaction();
    CpuTransaction(const CpuTransaction&) = delete;
    CpuTransaction& operator=(const CpuTransaction&) = delete;

    int64_t snapshotTs() const { return snapshot_; }
    const catalog::Catalog& catalog() const { return *catalog_; }
    const std::shared_ptr<const catalog::Catalog>& catalogPtr() const { return catalog_; }
    StorageManager& manager() const;

    // The live node with this primary key (of the key's type), own writes included.
    std::optional<uint64_t> lookupKey(table_id_t table, const Value& key);
    // The live row (other than `self`) holding these values of a UNIQUE constraint's columns.
    std::optional<uint64_t> lookupUnique(table_id_t table, const catalog::ConstraintDefinition& c,
        const std::vector<Value>& values, uint64_t self);
    // Rows at this snapshot plus own writes; nullptr for rows that do not exist or were deleted. Rows not
    // on the host yet come from the GPU columns in one batch.
    std::vector<RowPtr> readRows(table_id_t table, const std::vector<uint64_t>& offsets);
    uint64_t numOffsets(table_id_t table);

    // Writes. insert returns a provisional offset; update takes the whole new row.
    uint64_t insert(table_id_t table, RowImage row);
    void update(table_id_t table, uint64_t offset, RowImage row);
    void remove(table_id_t table, uint64_t offset);
    // Sequence values were drawn (SERIAL): the commit logs their position.
    void noteSequence(catalog::sequence_id_t sequence) { sequences_.insert(sequence); }

    // Throws TransactionException on a write-write conflict (retryable), StorageException when the log
    // could not be written. Returns once the commit is durable and visible; like a GPU commit it then
    // checkpoints when the WAL passed the threshold under the policy in force at that moment (TR-08).
    void commit();
    void rollback();
    bool active() const { return active_; }
    int64_t commitTs() const { return commitTs_; }
    // After commit: the offset a provisional one became.
    uint64_t finalOffset(table_id_t table, uint64_t offset) const;
    // Every write's (table, final offset), for tests and the result.
    bool wrote() const { return !writes_.empty(); }

private:
    friend class DeltaStore;
    CpuTransaction(DeltaStore& store, int64_t snapshot, std::shared_ptr<const catalog::Catalog> catalog,
        std::function<void()> interruptCheck);
    struct Local {
        RowPtr before; // the row at the snapshot (null for an insert)
        RowPtr after;  // null: deleted
        bool inserted = false;
    };
    const RowImage* localRow(table_id_t table, uint64_t offset, bool& deleted) const;

    DeltaStore& store_;
    int64_t snapshot_;
    std::shared_ptr<const catalog::Catalog> catalog_;
    bool active_ = true;
    int64_t commitTs_ = 0;
    std::map<table_id_t, std::map<uint64_t, Local>> writes_;
    // Rows read and not written (A-M1): a commit also fails when one of them changed after the snapshot, so the
    // statements of the CPU path are serializable, not only snapshot-isolated (no write skew).
    std::map<table_id_t, std::set<uint64_t>> reads_;
    std::function<void()> interruptCheck_;
    std::map<table_id_t, uint64_t> inserted_; // provisional rows per table
    std::map<table_id_t, uint64_t> firstOffset_; // after commit
    std::set<catalog::sequence_id_t> sequences_;
};

} // namespace creekdb::storage
