#pragma once

#include <atomic>
#include <unistd.h>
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
#include <thread>
#include <unordered_map>
#include <vector>

#include "catalog/catalog.h"
#include "common/gpu_thread.h"
#include "storage/db_header.h"
#include "storage/page_file.h"
#include "storage/transaction.h"

// One per database: owns the committed state, the transactions, the WAL, checkpoints and the
// device / host caches. ARCHITECTURE §3:
//   disk   <dir>/creekdb.header    magic, storage version, database id (ST-01)
//          <dir>/manifest-<n>   catalog + per table the segment files and their statistics
//          <dir>/CURRENT        name of the current manifest (replaced atomically)
//          <dir>/data/*.parquet one immutable Parquet file per table segment version (ZSTD)
//          <dir>/wal            committed transactions since the last checkpoint
//   host   catalog, manifest, WAL buffers, segments evicted from the GPU (host tier)
//   GPU    cached segment columns, keyed by (table, segment, column, version); CSR / CSC; indexes
// Data on disk is the only "true" copy; host and GPU memory are caches, so a GPU failure loses
// nothing that was committed (TR-15, TR-16).
namespace creekdb::storage {

class BufferManager;
class ColumnChunk;
class CpuTransaction;
class DeltaStore;
struct DeltaBatch;
class WalFile;
struct DatabaseState;
struct Segment;
struct PersistedPkIndex;
struct PersistedSecondaryIndex;
// IX-10: the sorted indexes on pages, by table (node table or rel FROM-TO pair) and key columns.
using PersistedSecondaryIndexes =
    std::map<std::pair<table_id_t, std::vector<property_id_t>>, std::shared_ptr<const PersistedSecondaryIndex>>;

struct StorageConfig {
    // Database directory; empty or ":memory:" for an in-memory database (nothing on disk).
    std::string path;
    bool readOnly = false;
    // AP-20: opening an older storage format for writing upgrades it; otherwise that fails.
    bool upgradeStorage = false;
    // Device bytes the segment cache may hold (GM-01); 0 = half of gpu::memoryLimit().
    uint64_t gpuCacheBytes = 0;
    // Host bytes for segments evicted from the GPU (host tier); 0 = 4 GiB.
    uint64_t hostCacheBytes = 0;
    // log2 of the rows per segment (2^20 by default). Tests use small segments.
    uint32_t segmentSizeLog2 = 20;
    // Checkpoint automatically after a commit once the WAL is larger than this (TR-08), on a background
    // thread (KERN-B9). Opening a database reads its whole log into host memory (WalFile::readAll, about
    // twice the log's size while it is parsed). The log is not strictly bounded by this threshold: commits
    // go on while the background checkpoint runs or waits for the writer slot, and after failed automatic
    // checkpoints the next attempt is backed off (until the WAL doubles or 2^(k-1) s pass). With
    // autoCheckpoint off, failing checkpoints, or a bulkCommitBytes-sized transaction on top, that much RAM
    // is needed at open (review M6).
    uint64_t checkpointWalBytes = uint64_t{64} << 20;
    bool autoCheckpoint = true;
    bool checkpointOnClose = true;
    // Manifests kept by checkpoints when there is no transaction-time history; the data files
    // only older ones use are deleted. 0 keeps all.
    uint32_t manifestsToKeep = 1;
    // Committed states kept in memory for beginReadOnlyAsOf (TV); 0 keeps none.
    uint32_t keepCommittedStates = 0;
    // Transaction-time history on disk (TV, TK-03): checkpoints keep every manifest (the anchors)
    // and archive the WAL as wal-<n> (the deltas between anchors) instead of truncating it, so the
    // state at any past commit time can be rebuilt. Also on whenever a table is WITH SYSTEM
    // VERSIONING.
    bool keepHistory = false;
    // ST-T4: T-CSRs get a time-bucket index for vertices with at least this many edges; 0 = none.
    int64_t temporalBucketMinDegree = 4096;
    int32_t temporalBuckets = 64;
    // Every n-th version of a row in a system-versioned table's history store is complete (an anchor);
    // the others hold only the columns that differ from the next newer version (TK-03).
    uint32_t historyAnchorInterval = 8;
    // History older than this is removed at checkpoints (TD-09, TK-09); 0 keeps everything.
    // Tables' HISTORY RETENTION settings override it (the longest one wins).
    int64_t historyRetentionMicros = 0;
    // A transaction whose WAL records would exceed this commits by checkpoint instead: its new
    // segments go straight to Parquet files and a new manifest, so bulk loads are written once and
    // never held in host memory.
    uint64_t bulkCommitBytes = uint64_t{256} << 20;
    // fsync the WAL on commit (TR-07). Tests may turn it off for speed.
    bool syncOnCommit = true;
    // CFG-21: ZSTD (true) or uncompressed data segments; bytes on disk a commit may reach, 0 = no
    // limit (on-disk databases only).
    bool compression = true;
    uint64_t maxDbBytes = 0;
    // CFG-22: fail to open on a corrupted WAL record (else replay stops there); WAL checksums.
    bool throwOnWalReplayFailure = true;
    bool walChecksums = true;
    // CW-04: a background thread folds the CPU write path's delta into the GPU columns this often
    // (milliseconds); 0: only when a GPU reader, writer or checkpoint needs it.
    uint32_t deltaMergeIntervalMs = 5;
};

class StorageManager {
public:
    // Opens (creating if needed) a database directory or an in-memory database, and recovers it:
    // loads the current manifest, then replays committed transactions from the WAL (TR-07).
    // Takes an exclusive file lock on a read-write database (shared on read-only), TR-06.
    static std::unique_ptr<StorageManager> open(const StorageConfig& config);
    // Checkpoints (if configured) and releases the lock. Transactions must be finished.
    ~StorageManager();
    StorageManager(const StorageManager&) = delete;
    StorageManager& operator=(const StorageManager&) = delete;

    const StorageConfig& config() const { return config_; }
    // CFG-08: `CALL auto_checkpoint = ...` and friends. Thread-safe.
    void setCheckpointPolicy(bool autoCheckpoint, uint64_t walBytes, bool onClose);
    // Bytes of the database's files on disk (data files, WAL); 0 for in-memory databases.
    uint64_t bytesOnDisk() const;
    bool inMemory() const { return inMemory_; }
    // ST-01: identifies this database in its WAL and manifests and among attached ones (ST-18).
    const DatabaseId& databaseId() const { return databaseId_; }
    // The format of this database's files: older than STORAGE_VERSION only when an older database
    // was opened read-only. AP-20.
    uint32_t storageVersion() const { return storageVersion_; }
    // Library versions that created the database and last wrote it; empty if it does not say.
    const std::string& createdBy() const { return createdBy_; }
    const std::string& writtenBy() const { return writtenBy_; }
    // Bytes of the database directory at the last check.
    uint64_t diskBytes() const;

    // A read-only transaction sees the state committed at this moment.
    std::unique_ptr<Transaction> beginReadOnly();
    // A write transaction: there is at most one at a time. While another is active this throws
    // TransactionException after waiting `wait` (default: at once, as Kuzu does); a running
    // checkpoint is always waited for.
    std::unique_ptr<Transaction> beginWrite(
        std::chrono::milliseconds wait = std::chrono::milliseconds::zero());
    // Commit: assigns the commit time, writes the transaction's WAL records and fsyncs them, then
    // publishes the new state to transactions that begin afterwards (TR-07, TR-12). A read-only
    // transaction just ends. May checkpoint afterwards (autoCheckpoint).
    void commit(Transaction& transaction);
    // Drops everything the transaction did (TR-13).
    void rollback(Transaction& transaction);

    // KERN-B8 / G-8: idle_in_transaction_timeout. An explicit write transaction watched here that runs no
    // statement for longer than the timeout is rolled back by the next writer or checkpoint that waits for
    // it, or by its own connection's next statement; claimIdle then throws TransactionException.
    // 0 = never. Thread-safe.
    void setIdleTransactionTimeout(int64_t ms) { idleTimeoutMs_ = ms; }
    // Right after beginWrite, for BEGIN TRANSACTION.
    void watchIdle(Transaction& transaction);
    // Around each statement of the transaction's connection (no-ops for unwatched transactions).
    void claimIdle(Transaction& transaction);
    void releaseIdle(Transaction& transaction);

    // CW-01..CW-05 (guide/14, delta_store.h): a CPU write transaction bound against `catalog`, or nullptr
    // when the CPU path cannot take it now: a GPU write transaction is running, the database is read-only
    // or keeps transaction-time history (AS OF needs every commit's state), or the catalog changed since
    // the statement was bound. Waits while a checkpoint runs.
    // `interruptCheck` throws when the statement was interrupted or timed out; asked while waiting.
    std::unique_ptr<CpuTransaction> beginCpuWrite(std::shared_ptr<const catalog::Catalog> catalog,
        std::function<void()> interruptCheck = {});
    // Folds every durable CPU commit into the GPU columns now (one batch per table). GPU readers, writers
    // and checkpoints call it when they need it; a background thread every deltaMergeIntervalMs.
    void mergeDelta();
    DeltaStore* delta() { return delta_.get(); }
    void setDeltaMergeInterval(uint32_t ms);
    // Shared clock of CPU and GPU commits: max(now, last + 1).
    int64_t nextCommitTs();
    // The committed state the GPU reads (merged up to its commitTs).
    std::shared_ptr<const DatabaseState> currentState() const { return state(); }
    // CW-03: commit records in one write and one sync (the group commit of the CPU path).
    void appendWalRecords(const std::vector<std::pair<int64_t, const std::vector<char>*>>& records);
    bool walPastCheckpointThreshold() const;
    // Syncs of the WAL file so far (0 in memory).
    uint64_t walSyncs() const;
    // Tests: called at the start of every merge of CPU writes, on the merging thread (block or throw in it
    // to stand for a CUDA call that hangs or fails).
    void setMergeHookForTests(std::function<void()> hook);

    // CHECKPOINT (TR-08): writes every segment changed since the last checkpoint to Parquet, then
    // a new manifest, then switches CURRENT and truncates the WAL. Waits for the active write
    // transaction to finish. Readers are not blocked (TR-14). No-op for in-memory databases.
    void checkpoint();
    // Waits at most `waitForWriter` for the active write transaction; returns false (with zero
    // wait) or throws TransactionException when it does not end in time.
    bool checkpoint(std::chrono::milliseconds waitForWriter);
    // KERN-B9: commits that leave the WAL past checkpointWalBytes call this; the checkpoint runs on a background
    // thread ("creek-ckpt", one at a time) and the commit returns at once. After a failed automatic checkpoint the
    // next attempt waits until 2^(k-1) s have passed (capped at 256 s) or the WAL has doubled, k = failures in a
    // row; a successful checkpoint (automatic or CHECKPOINT) resets k. CHECKPOINT itself never waits for this.
    // Failures of automatic checkpoints are reported only in the log (Warn, one line per backoff step); a
    // manual CHECKPOINT reports its own error to the statement. While the automatic checkpoint has found the
    // writer slot taken for over a second, it takes the slot before new writers that wait for it (within their
    // own wait timeouts); a writer with wait 0 still takes a free slot.
    void requestAutoCheckpoint();
    struct AutoCheckpointStats {
        uint64_t runs = 0;         // automatic checkpoints started
        uint64_t failures = 0;     // of those, failed
        uint64_t backoffSkips = 0; // requests ignored while backing off
        uint64_t busySkips = 0;    // attempts that found a writer or checkpoint holding the slot (retried)
        uint64_t wantedRuns = 0;   // of the runs, those that took the slot ahead of new writers (review P2)
        uint64_t failuresInARow = 0;
    };
    AutoCheckpointStats autoCheckpointStats() const;
    // Tests: waits until no automatic checkpoint is requested or running; false after `timeout`.
    bool waitForAutoCheckpoint(std::chrono::milliseconds timeout);
    // Tests: run on the background thread just before each automatic checkpoint.
    void setAutoCheckpointHookForTests(std::function<void()> hook);

    // The latest committed catalog and commit time.
    std::shared_ptr<const catalog::Catalog> catalog() const;
    int64_t lastCommitTs() const;
    // Committed states kept for AS OF SYSTEM TIME reads (TV): the state current at time `ts`.
    // Returns nullptr when that state is no longer available.
    std::unique_ptr<Transaction> beginReadOnlyAsOf(int64_t ts);

    BufferManager& bufferManager() { return *bufferManager_; }
    // GM-12: gives back all cached GPU memory that can be rebuilt: unpinned column chunks, and the
    // primary-key indexes and topologies of the current state.
    void releaseCachedMemory();
    // GM-08: loads chunks into the device cache on a background thread (disk reads and Parquet
    // decoding overlap the caller's work). Transaction::prefetch feeds it.
    void prefetch(std::vector<std::shared_ptr<const ColumnChunk>> chunks);
    // Blocks until every queued prefetch has been loaded (tests); throws on a lost GPU context (EE-35).
    void waitForPrefetch();
    uint64_t walBytes() const;
    // TC-05: called after every commit that changed something, on the committing thread, with the
    // previous and the new commit time. Exceptions are dropped: a commit has already happened.
    using CommitListener = std::function<void(int64_t previous, int64_t committed)>;
    uint64_t addCommitListener(CommitListener listener);
    void removeCommitListener(uint64_t id);
    // T-CSRs built from scratch and extended by appends (TK-08), for tests and diagnostics.
    void noteTemporalGraph(bool fullBuild) { (fullBuild ? temporalGraphBuilds_ : temporalGraphAppends_)++; }
    uint64_t temporalGraphBuilds() const { return temporalGraphBuilds_.load(); }
    uint64_t temporalGraphAppends() const { return temporalGraphAppends_.load(); }
    // IX-T1, IX-T2: shortcut tables built from scratch, and extended.
    void noteShortcuts(bool fullBuild) { (fullBuild ? shortcutBuilds_ : shortcutExtends_)++; }
    uint64_t shortcutBuilds() const { return shortcutBuilds_.load(); }
    uint64_t shortcutExtends() const { return shortcutExtends_.load(); }
    // TO-02: how states for AS OF SYSTEM TIME were made: tables and segments read from the current store
    // as they are, those rebuilt, and entities whose version came from the history store.
    struct AsOfStats {
        uint64_t tablesCurrent = 0, tablesRebuilt = 0, segmentsShared = 0, segmentsRebuilt = 0, entitiesFromHistory = 0;
    };
    void noteAsOf(const AsOfStats& s);
    AsOfStats asOfStats() const;
    // TK-07: snapshot CSRs built (a repeated time finds its own in the cache).
    void noteSnapshotTopology() { snapshotTopologyBuilds_++; }
    uint64_t snapshotTopologyBuilds() const { return snapshotTopologyBuilds_.load(); }
    // Pages (4 KiB) of storage freed by checkpoints over the database's life: data of dropped
    // tables and columns and superseded chunk versions that no longer exist after a checkpoint
    // (FSM_INFO).
    uint64_t freedPages() const { return freedPages_.load(); }
    // ST-02: the free ranges of the page file, its size in pages (0 in memory).
    std::vector<PageRange> freePageRanges() const;
    uint64_t numPages() const;
    // Primary-key indexes loaded from pages instead of rebuilt from segments (IX-01).
    uint64_t pkIndexPagesInUse() const;
    // IX-10: sorted property indexes the current manifest has on pages.
    uint64_t secondaryIndexesOnPages() const;
    // Called for every chunk created, so a checkpoint can tell what was freed.
    void noteChunk(uint64_t version, table_id_t table, property_id_t column, uint64_t bytes);

    // Internal.
    uint64_t allocateChunkVersion();
    // Reserves `count` values; returns the first. When the sequence cycles inside the batch,
    // `values` receives all of them.
    int64_t sequenceNext(catalog::sequence_id_t id, const catalog::SequenceDefinition& def,
        uint64_t count, std::vector<int64_t>& values);
    void sequenceRestore(catalog::sequence_id_t id, int64_t current);
    int64_t sequenceCurrent(catalog::sequence_id_t id) const;

private:
    explicit StorageManager(const StorageConfig& config);
    void recover();
    // `live`: also restores the manager's counters (manifest number, sequences, chunk versions);
    // false when loading an old manifest for time travel.
    void loadManifest(const std::string& name, DatabaseState& state, bool live = true);
    void writeManifest(const DatabaseState& state, uint64_t number, const FreeSpaceMap& freeSpace,
        const std::map<table_id_t, std::shared_ptr<const PersistedPkIndex>>& pkIndexes,
        const PersistedSecondaryIndexes& secondaryIndexes);
    // `only`: when given, records for other tables are skipped (time travel of some tables).
    void applyWal(DatabaseState& state, const std::vector<char>& payload, bool live = true,
        const std::set<table_id_t>* only = nullptr);
    bool keepsHistory() const;
    // Records the catalog `state` took effect with, for AS OF reads, in databases with history.
    void noteCatalog(DatabaseState& state, const DatabaseState* previous);
    // Retention in microseconds over the whole database (0 = keep all).
    int64_t historyRetention() const;
    void collectGarbage(uint64_t oldestManifest, uint64_t newestManifest);
    std::shared_ptr<const DatabaseState> reconstructAsOf(int64_t ts);
    // From the manifests and the archived WAL: the whole database, or just the tables in `only`.
    std::shared_ptr<const DatabaseState> replayAsOf(int64_t ts, const std::set<table_id_t>* only);
    // The state without the history past the retention (TK-09), nullptr when nothing is to be removed;
    // the writer slot is held.
    std::shared_ptr<const DatabaseState> purgeHistory();
    // TK-06: for tables with a time column, the segments holding the newest times up to half of the
    // GPU cache stay in the normal LRU; the older ones are marked cold, so they leave first.
    void retierTimePartitions(const DatabaseState& state);
public:
    // The GPU cache limit (CFG-31), and with it which time partitions count as recent.
    void setDeviceCacheLimit(uint64_t bytes);
    // TC-03: the event stream's GPU window. Evicts the segments of `table` whose latest event time is
    // before `time` and remembers the floor, so a later checkpoint that has to bring such a segment
    // back to write it evicts it again (NEW-7).
    void evictEventsOlderThan(const DatabaseState& state, table_id_t table, int64_t time);
    // Internal: the exit handler's entry (see stopMergeThread).
    void stopMergeThreadForExit();
private:
    std::shared_ptr<const DatabaseState> state() const;
    // ST-T7: T-CSRs nobody is using go compressed until the next query needs them.
    void compressIdleTemporalGraphs();
    void checkpointHoldingWriter();
    void checkpointState(std::shared_ptr<const DatabaseState> state);
    void checkpointStateImpl(std::shared_ptr<const DatabaseState> state);
    // `falseOnTimeout`: returns false instead of throwing when the writer slot is not free in time.
    bool checkpointImpl(std::chrono::milliseconds waitForWriter, bool falseOnTimeout);
    // After the commit is durable: publishes `next`, ends `txn`, releases the writer; cannot fail.
    void publishLocked(Transaction& txn, std::shared_ptr<DatabaseState> next, int64_t ts) noexcept;
    void endWriter();
    void rollbackImpl(Transaction& txn);
    // Waits, as waitForStatement does, until `free` holds; rolls back an expired idle writer on the way.
    bool waitForWriterSlot(std::unique_lock<std::mutex>& lock, std::chrono::milliseconds wait,
        const std::function<bool()>& free);
    bool idleWriterExpiredLocked() const;
    void reapIdleWriter();
    void openDirectory();
    // `holdingWriter`: the caller holds the writer slot (a GPU writer or checkpoint whose gate is closed);
    // otherwise nothing is merged while a writer runs.
    struct MergeControl;
    void mergeDeltaImpl(bool holdingWriter);
    void mergeLoop(std::shared_ptr<MergeControl> control);
    // Stops the merge thread (idempotent). Also run from an atexit handler: a process that exits with a
    // Database still open must not have this thread on the GPU while the CUDA runtime unloads.
    void stopMergeThread();
    struct CheckpointControl;
    void checkpointLoop(std::shared_ptr<CheckpointControl> control);
    void stopCheckpointThread();
    void noteCheckpointSucceeded();

    StorageConfig config_;
    bool inMemory_ = true;
    DatabaseId databaseId_;
    uint32_t storageVersion_ = STORAGE_VERSION;
    std::string createdBy_ = CREEKDB_VERSION;
    std::string writtenBy_ = CREEKDB_VERSION;
    // Bytes of the directory without the WAL records, refreshed by checkpoints (ST-01).
    std::atomic<uint64_t> dataBytes_{0};
    std::unique_ptr<BufferManager> bufferManager_;
    mutable std::mutex pageMutex_; // the page file's free-space map and pkIndexes_
    std::shared_ptr<PageFile> pageFile_;
    // The primary-key indexes the current manifest has on pages, by node table.
    std::map<table_id_t, std::shared_ptr<const PersistedPkIndex>> pkIndexes_;
    PersistedSecondaryIndexes secondaryIndexes_; // IX-10, under pageMutex_ too

    mutable std::mutex mutex_;
    std::condition_variable writerDone_;
    bool writerActive_ = false;
    bool checkpointing_ = false;
    // KERN-B9 review P2: the automatic checkpoint has found the slot taken for over a second; beginWrite lets it
    // go next (new writers wait, within their own wait timeouts). Under mutex_.
    bool checkpointWanted_ = false;
    std::shared_ptr<IdleWatch> writerIdle_; // the active writer's, when it is a watched explicit transaction
    std::atomic<int64_t> idleTimeoutMs_{60000};
    // CW-04 (review 3, A-W2): the writer or checkpoint holding the slot has closed the gate and merged the delta
    // itself, so there is nothing left for a reader to merge until it ends. Before that moment (while it still waits
    // for running CPU transactions) acknowledged commits are unmerged and a reader must merge them.
    bool gateDrained_ = false;
    uint64_t nextTransactionId_ = 1;
    std::shared_ptr<const DatabaseState> committed_;
    // Committed states by commit time, for AS OF reads (the last keepCommittedStates, plus states
    // rebuilt from history).
    std::map<int64_t, std::shared_ptr<const DatabaseState>> history_;
    // Rebuilt past states: commit time -> (first later commit time, state).
    std::map<int64_t, std::pair<int64_t, std::shared_ptr<const DatabaseState>>> asOfCache_;

    struct SequenceCounter {
        bool used = false;
        int64_t current = 0; // last value handed out
    };
    mutable std::mutex sequenceMutex_;
    std::map<catalog::sequence_id_t, SequenceCounter> sequences_;
    std::atomic<uint64_t> nextChunkVersion_{1};
    std::mutex windowMutex_;
    std::map<table_id_t, int64_t> eventWindowFloor_; // TC-03, under windowMutex_
    // Evicts the segments of `table` in `state` older than `time` (of them only those in `only` when given).
    void evictSegmentsOlderThan(const DatabaseState& state, table_id_t table, int64_t time,
        const std::set<const Segment*>* only = nullptr);
    // Chunks created since the last checkpoint plus those of the last checkpointed state
    // (version -> bytes); those absent from the next checkpointed state were freed.
    std::mutex chunkMutex_;
    struct ChunkOwner {
        table_id_t table;
        property_id_t column;
        uint64_t bytes;
    };
    std::unordered_map<uint64_t, ChunkOwner> candidateChunks_;
    std::atomic<uint64_t> freedPages_{0};
    void notifyCommit(int64_t previous, int64_t committed);
    // What follows a commit that has happened; nothing here can fail it.
    void afterCommit(int64_t previous, int64_t committed);
    std::mutex listenerMutex_;
    std::map<uint64_t, std::shared_ptr<CommitListener>> commitListeners_;
    uint64_t nextListener_ = 1;
    std::atomic<uint64_t> snapshotTopologyBuilds_{0};
    mutable std::mutex asOfStatsMutex_;
    AsOfStats asOfStats_;
    std::atomic<uint64_t> shortcutBuilds_{0};
    std::atomic<uint64_t> shortcutExtends_{0};
    std::atomic<uint64_t> temporalGraphBuilds_{0};
    std::atomic<uint64_t> temporalGraphAppends_{0};

    // The upgraded header, written at the end of recover() once the database is known to load (M5).
    std::optional<DatabaseHeader> headerToWrite_;
    std::unique_ptr<WalFile> wal_;
    std::mutex walMutex_; // appends to wal_ (GPU commits, the CPU path's group commits) and its reset
    // CW-01..CW-05: the CPU write path (null on read-only databases), its merge thread.
    std::unique_ptr<DeltaStore> delta_;
    // The merge thread's state, owned together with the thread: on a lost GPU context a CUDA call of the thread
    // may never return, and the manager is then destroyed without it (stopMergeThread). What the thread touches
    // when that call fails after all lives here, not in the manager.
    struct MergeControl {
        std::mutex mutex; // stop, hook
        std::condition_variable cv;
        bool stop = false;
        std::atomic<uint32_t> intervalMs{5};
        // One merge at a time. Timed: a reader, writer or checkpoint waiting for another thread's merge gives up
        // when the context is lost or after a deadline (EE-35).
        std::timed_mutex merging;
        std::function<void()> hook; // tests: run at the start of each merge, holding `merging`
    };
    std::shared_ptr<MergeControl> merge_ = std::make_shared<MergeControl>();
    gpu::Thread mergeThread_;
    // KERN-B9: the automatic checkpoint thread's state (requests, backoff, counters), owned with the thread.
    struct CheckpointControl {
        mutable std::mutex mutex;
        std::condition_variable cv;     // requests and stop, to the thread
        std::condition_variable idleCv; // the thread went idle, to waitForAutoCheckpoint
        bool started = false; // the thread was started (on-disk read-write databases)
        bool stop = false;
        bool pending = false;
        bool running = false;
        bool retryBusy = false; // the slot was taken: try again shortly
        std::chrono::steady_clock::time_point retryAt{};
        uint64_t retryWalBytes = 0;
        std::chrono::steady_clock::time_point busySince{}; // first attempt in a row that found the slot taken
        AutoCheckpointStats stats;
        std::function<void()> hook;
    };
    std::shared_ptr<CheckpointControl> ckpt_ = std::make_shared<CheckpointControl>();
    gpu::Thread checkpointThread_;
    bool checkpointThreadAbandoned_ = false; // its join gave up on a lost context: no checkpoint at close
    const pid_t process_ = ::getpid(); // the process that opened the database: a forked child has only a copy
    std::mutex prefetchMutex_;
    std::condition_variable prefetchCv_;
    std::vector<std::shared_ptr<const ColumnChunk>> prefetchQueue_;
    size_t prefetchBusy_ = 0;
    bool prefetchStop_ = false;
    gpu::Thread prefetchThread_;
    int lockFd_ = -1;
    std::atomic<uint64_t> manifestNumber_{0};
    // Held while a checkpoint moves the log and removes manifests, and while AS OF reads them.
    std::mutex logFilesMutex_;
};

} // namespace creekdb::storage
