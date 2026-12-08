#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cuda_runtime_api.h>
#include <cudf/column/column.hpp>
#include <rmm/device_buffer.hpp>

#include "creekdb/types.h"
#include "storage/compression.h"
#include "storage/host_pool.h"
#include "storage/temp_files.h"
#include "storage/transaction.h"

// Device and host tiers of segment columns (GM-01, GM-03, GM-07, GM-09, GM-13, ST-06, ST-14).
//
// A ColumnChunk is one column of one segment version: immutable data whose bytes live in one or
// more of: GPU memory, plain (cuDF column) or compressed (guide D3); host memory (a packed copy in
// the host pool); a spill file; a Parquet file of the database. device() returns the plain column,
// decoding or loading it if needed; the returned shared_ptr pins it (the manager never evicts a
// plain chunk while a reader holds it). Under pressure the manager first compresses unpinned plain
// chunks, oldest first (they stay resident, smaller); then evicts by reload cost per byte among the
// oldest chunks. A chunk that is in no file is first copied to the host tier, so nothing is lost;
// the host tier in turn drops its oldest copies, or spills those of chunks in no file to disk.
// Cache keys are (table, segment, column, version): the chunk version is unique, and writes create
// new chunks instead of changing old ones, so a committed or checkpointed write can never be
// served stale (GM-07).
//
// Pins and streams (review W1, 2026-11-10): a reader drops its pin as soon as it has enqueued its
// kernels, which may still be queued. In this build that is safe by itself: librmm frees on the
// legacy default stream, which orders the free after every kernel queued on any thread (gpu.h,
// stream(); measured in the audit of 2026-11-10). In a build where libcudf and librmm use per-thread
// default streams, another thread's eviction would free the device copy on its own stream and the
// pool could hand the memory out before those kernels read it. The protocol below is for that
// build and costs an event per dropped pin in this one: dropping a pin records a CUDA event on the dropping thread's stream, and
// whatever frees the copy (eviction, compression, the chunk's destructor, the last pin of a decoded
// copy) first makes its own stream wait for the recorded events: the stream-ordered free, and the
// pool's reuse, come after the reads. Nothing waits on the host. A pin must be dropped on the thread
// that enqueued the reads (operators do: a MorselDriver worker drops its pins itself and syncs its
// stream before handing chunks over).
namespace creekdb::storage {

class BufferManager;

// Column `column` of Parquet file `path` (relative to the database directory).
// A mutex whose try_lock says no to the thread that holds it. On std::mutex that call is undefined
// behaviour, and it happens here: an allocation that fails while a thread holds a chunk's or the
// manager's lock comes back through the memory resource's pressure handler (releaseCacheMemory).
class TryLockableMutex {
public:
    void lock() {
        mutex_.lock();
        owner_.store(std::this_thread::get_id(), std::memory_order_relaxed);
    }
    bool try_lock() {
        if (owner_.load(std::memory_order_relaxed) == std::this_thread::get_id() || !mutex_.try_lock()) {
            return false;
        }
        owner_.store(std::this_thread::get_id(), std::memory_order_relaxed);
        return true;
    }
    void unlock() {
        owner_.store(std::thread::id{}, std::memory_order_relaxed);
        mutex_.unlock();
    }

private:
    std::mutex mutex_;
    std::atomic<std::thread::id> owner_{std::thread::id{}};
};

struct FileRef {
    std::string path;
    std::string column;
    bool empty() const { return path.empty(); }
};

// A column to read rows from, with whatever keeps its memory valid.
struct PinnedView {
    std::shared_ptr<const void> pin;
    cudf::column_view view;
};

// KERN-B1: what turns the column of the chunk that took over a chunk's buffers (ColumnChunk::handOver) back into
// that chunk's column, besides cutting it to the chunk's rows.
struct ChunkUndo {
    std::unique_ptr<cudf::column> positions; // INT32, ascending; null when rows were only appended
    std::unique_ptr<cudf::column> values;    // the older chunk's values at those positions
    // Recorded after the write that filled the buffers: they are freed only after it (the destructor waits).
    cudaEvent_t written = nullptr;
    size_t bytes() const {
        return (positions ? positions->alloc_size() : 0) + (values ? values->alloc_size() : 0);
    }
    ChunkUndo() = default;
    ChunkUndo(const ChunkUndo&) = delete;
    ChunkUndo& operator=(const ChunkUndo&) = delete;
    ~ChunkUndo() {
        if (written) {
            cudaEventSynchronize(written);
            cudaEventDestroy(written);
        }
    }
};
// KERN-B1: at most this many hand-overs in a row; past it a write copies. Bounds what an older chunk keeps alive
// (the newer chunks and their undos), the undos a rebuild applies, and the depth of a chain's destruction.
constexpr int MAX_HANDOVER_CHAIN = 8;

class ColumnChunk {
public:
    // A chunk created on the GPU (by COPY, a write or a merge). Statistics are computed on first
    // use (zone maps, planner, checkpoint), so writes do not pay for them.
    ColumnChunk(BufferManager& manager, uint64_t version, LogicalType type,
        std::unique_ptr<cudf::column> data);
    // KERN-B1 (handOver): buffers that were already resident; nothing is evicted for them. Takes `data` only on
    // success: if the constructor throws, the caller still owns it.
    struct Adopt {};
    ColumnChunk(BufferManager& manager, uint64_t version, LogicalType type, std::unique_ptr<cudf::column>& data, Adopt);
    // A chunk in a file, loaded on first use.
    ColumnChunk(BufferManager& manager, uint64_t version, LogicalType type,
        cudf::size_type numRows, ColumnStats stats, FileRef file);
    ~ColumnChunk();
    ColumnChunk(const ColumnChunk&) = delete;
    ColumnChunk& operator=(const ColumnChunk&) = delete;

    uint64_t version() const { return version_; }
    const LogicalType& type() const { return type_; }
    cudf::size_type numRows() const { return numRows_; }
    // Zone maps and estimates: exact when computed from the data; after writes folded them in
    // (seedStats, seedAppendBase) min / max may be wider, the null count higher and the distinct count an
    // estimate than the data's (a superset, which is what zone maps need).
    ColumnStats stats() const;
    // The statistics of the data, recomputed when stats() holds folded ones (CALL functions, checkpoints,
    // the planner's periodic recompute).
    ColumnStats exactStats() const;
    // KERN-O11 / GPU-A4: statistics without computing them; nullopt when not known yet.
    std::optional<ColumnStats> knownStats() const;
    // Set by the write that made the chunk, before anyone reads it: the statistics of its rows (a
    // host fold of the written values merged into the statistics of the chunk it replaced)...
    void seedStats(ColumnStats stats, bool exact = false) const;
    // ...or, for rows appended to a chunk whose statistics were known: those statistics and its row
    // count. stats() then reads only the appended rows.
    void seedAppendBase(ColumnStats base, cudf::size_type baseRows) const;

    // The data on the GPU as a plain column; pinned while the pointer is held.
    std::shared_ptr<const cudf::column> device() const;
    // For reading `rows` rows at scattered positions: the plain column, or, when the chunk is only
    // in the host tier and uploading all of it would not pay off, a view of the host copy that the
    // GPU reads in place (GM-09). Dropping the pin waits for the GPU's reads.
    PinnedView viewForRows(cudf::size_type rows) const;
    // KERN-B1: a write of a few rows without copying the chunk. When the plain GPU column is resident and no reader
    // holds it, `write` changes it in place into the column of the next version (or returns false and leaves it as
    // it was), filling `undo`. The new chunk, returned, owns the buffers from then on; this chunk reads its own
    // (unchanged) data through it: the first numRows() rows with the undo applied, rebuilt into a column of its
    // own on its next read. Null when the column was not available or `write` declined: the caller copies.
    // Safe for readers of this chunk: none holds a pin (use count), reads still queued are ordered before the
    // writes (pins and streams, above), and every later read of this chunk gets the rebuilt data.
    using InPlaceWrite = std::function<bool(std::unique_ptr<cudf::column>& column, ChunkUndo& undo)>;
    std::shared_ptr<const ColumnChunk> handOver(uint64_t newVersion, const InPlaceWrite& write) const;
    // Makes the chunk resident (compressed or plain) without keeping anything pinned (GM-08).
    void prefetch() const;
    bool isResident() const;
    // Name of the encoding of the resident copy ("UNCOMPRESSED" when plain or not resident).
    std::string encoding() const;
    FileRef file() const;
    // Set by the checkpoint once the chunk is in a file.
    void setFile(FileRef file) const;

    // TK-06: the chunk belongs to an old time partition: it goes first when the GPU cache is full.
    void setColdTier(bool cold) const;
    bool isColdTier() const { return coldTier_.load(std::memory_order_relaxed); }

    // Buffer manager side; none of these block on the chunk's mutex.
    size_t tryCompress() const;  // compresses a plain unpinned chunk; returns bytes freed
    size_t tryEvict() const;     // drops the GPU copy unless pinned; returns bytes freed
    size_t tryDropHost() const;  // drops or spills the host copy; returns bytes freed
    // Estimated microseconds to bring the chunk back per byte it occupies; nullopt when pinned or
    // busy (GM-01).
    std::optional<double> tryEvictionScore() const;
    size_t deviceBytes() const;
    size_t hostBytes() const;
    // Pins dropped whose reads the GPU has not finished yet (see the note on pins and streams above).
    size_t pendingReads() const;

private:
    struct HostCopy;
    struct Reads;
    // The pin a reader gets: holds `column` and, when dropped, records the reads on this thread's stream.
    std::shared_ptr<const cudf::column> pin(std::shared_ptr<const cudf::column> column) const;
    std::shared_ptr<const cudf::column> load() const;
    // KERN-B1: whether the data is only reachable through base_ (with mutex_ held), and rebuilding it from there.
    bool onlyInBase() const;
    std::shared_ptr<const cudf::column> rebuild() const;
    // A hand-over whose new chunk could not be made and whose revert failed too: tries the revert again.
    std::shared_ptr<const cudf::column> unstrand() const;
    // Drops base_ and undo_; the chain behind them goes link by link, not recursively.
    void dropBase() const;
    // This thread's stream waits for the in-place write that made device_ (written_), if any.
    void waitForWrite() const;
    std::unique_ptr<cudf::column> loadFromHostOrFile(bool& fromFile, bool& fromHost) const;
    bool copyToHost(const cudf::column_view& data) const;

    BufferManager& manager_;
    const uint64_t version_;
    const LogicalType type_;
    const cudf::size_type numRows_;

    mutable std::atomic<bool> coldTier_{false};
    mutable TryLockableMutex mutex_;
    mutable std::shared_ptr<const cudf::column> device_;
    mutable std::shared_ptr<const CompressedColumn> compressed_;
    mutable std::weak_ptr<const cudf::column> decoded_; // shared by concurrent readers
    mutable bool incompressible_ = false;
    mutable size_t deviceBytes_ = 0;
    mutable size_t plainBytes_ = 0;
    mutable uint64_t loadMicros_ = 0; // the last load, measured
    mutable std::shared_ptr<HostCopy> host_;
    std::shared_ptr<Reads> reads_; // shared with the pins, which may outlive the chunk
    mutable std::vector<uint8_t> spillMetadata_; // cuDF pack metadata of the spill file
    mutable std::string spillFile_;
    mutable uint64_t spillBytes_ = 0;
    mutable FileRef file_;
    mutable std::mutex statsMutex_;
    mutable std::optional<ColumnStats> stats_;
    mutable std::optional<std::pair<ColumnStats, cudf::size_type>> appendBase_;
    mutable bool statsExact_ = false; // stats_ computed from the data (or read from a checkpoint)
    // KERN-B1: set by handOver, cleared once the data is rebuilt.
    mutable std::shared_ptr<const ColumnChunk> base_;
    mutable std::shared_ptr<const ChunkUndo> undo_;
    mutable uint64_t undoBytes_ = 0;      // counted in the buffer manager while undo_ is held
    // Written buffers and their undo when a failed hand-over could not be reverted at once (unstrand()).
    mutable std::unique_ptr<cudf::column> stranded_;
    mutable std::shared_ptr<ChunkUndo> strandedUndo_;
    mutable cudf::size_type strandedNulls_ = 0;
    int handOvers_ = 0;                   // hand-overs that led to this chunk (MAX_HANDOVER_CHAIN)
    mutable cudaEvent_t written_ = nullptr; // recorded after the in-place write that made device_
};

// GM-12: over every buffer manager of the process.
bool releaseCacheMemory(uint64_t bytes);
uint64_t totalCacheBytes();

struct BufferManagerStats {
    uint64_t deviceBytes = 0; // resident chunk bytes on the GPU
    uint64_t deviceLimit = 0;
    uint64_t hostBytes = 0;
    uint64_t hostLimit = 0;
    uint64_t hits = 0;      // device() found the chunk resident
    uint64_t misses = 0;    // device() had to load it
    uint64_t evictions = 0; // chunks evicted from the GPU
    uint64_t bytesLoaded = 0;
    uint64_t fileLoads = 0; // loads that read a Parquet file
    uint64_t hostLoads = 0; // loads from the host tier or a spill file
    uint64_t compressedChunks = 0; // chunks now resident in compressed form
    uint64_t compressedBytes = 0;  // their bytes
    uint64_t compressedPlainBytes = 0; // the same chunks' plain bytes
    uint64_t decodes = 0;          // decodes of compressed chunks for a reader
    uint64_t spills = 0;           // host copies written to spill files
    uint64_t zeroCopyReads = 0;    // reads served from host memory in place (GM-09)
    uint64_t rowVersionBytes = 0;  // version arrays of this database: not evictable, taken off deviceLimit
    uint64_t undoBytes = 0;        // KERN-B1: undos of handed-over chunks; taken off deviceLimit too
};

class BufferManager {
public:
    BufferManager(std::string directory, uint64_t deviceLimit, uint64_t hostLimit,
        bool compression = true);
    ~BufferManager();

    const std::string& directory() const { return directory_; }
    // Where a read-only database's Parquet files are (it spills to a temporary directory).
    void setDataDirectory(std::string directory) { directory_ = std::move(directory); }
    BufferManagerStats stats() const;
    uint64_t residentBytes() const;
    // Evicts unpinned chunks until at most `bytes` are resident (0: evict everything possible).
    void shrinkTo(uint64_t bytes);
    // Memory-pressure handler (GM-12): frees cache memory without blocking; false if nothing could.
    bool tryRelease(uint64_t bytes);
    void setDeviceLimit(uint64_t bytes);
    // GM-06: a segment's row version array lives until a checkpoint. It is not in the cache, but shares the
    // device with it, so the cache makes room for it.
    void rowVersionsAdded(uint64_t bytes);
    void rowVersionsRemoved(uint64_t bytes);
    // KERN-B1: undo buffers of handed-over chunks (ColumnChunk::handOver), counted like the version arrays.
    void undoAdded(uint64_t bytes) { undoBytes_ += bytes; }
    void undoRemoved(uint64_t bytes) { undoBytes_ -= bytes; }
    // TC-03, TK-06: this chunk leaves GPU memory now, unless pinned.
    void evictChunk(const ColumnChunk* chunk);
    void setHostLimit(uint64_t bytes);
    void setSpillToDisk(bool enabled) { spillEnabled_ = enabled; }
    // F-18, D-20, G-14: bytes in spill files at most (0 = no limit); past it a spill fails with an error.
    static constexpr uint64_t DEFAULT_SPILL_LIMIT = uint64_t{64} << 30;
    static constexpr const char* SPILL_DIRECTORY_PREFIX = "creekdb-spill";
    void setSpillLimit(uint64_t bytes) { spillLimit_ = bytes; }
    uint64_t spillDiskBytes() const { return spillDiskBytes_; }
    uint64_t spillsDeclined() const { return spillsDeclined_; }
    // Where a database without a directory of its own makes its spill directory; default temporaryRoot().
    // Takes effect before the first spill (tests).
    void setSpillRoot(std::string root) { spillRoot_ = std::move(root); }
    const std::string& spillDirectory() const { return spillDirectory_; }
    // Compressing is a choice of the cache; tests turn it off to observe eviction alone.
    bool compression() const { return compression_; }
    // GM-11: on machines where the GPU addresses host memory coherently (or when forced), host-tier
    // chunks are read in place by every reader.
    void setDirectHostAccess(bool enabled) { directHost_ = enabled; }
    bool directHostAccess() const { return directHost_; }
    HostPool& hostPool() { return hostPool_; }
    // A device buffer evictions pack through; only used with mutex_ held.
    rmm::device_buffer& evictionScratch();

    // ColumnChunk side.
    void admit(const ColumnChunk* chunk, size_t bytes); // became resident
    void touch(const ColumnChunk* chunk, bool hit);
    void tierChanged(const ColumnChunk* chunk); // TK-06: goes to the place of its new tier
    void forget(const ColumnChunk* chunk);
    // KERN-B1: the chunk's GPU copy (`bytes`) went to another chunk (ColumnChunk::handOver).
    void handedOver(const ColumnChunk* chunk, size_t bytes);
    void loaded(size_t bytes, bool fromFile, bool fromHost);
    void decoded() { decodes_++; }
    void zeroCopyRead() { zeroCopyReads_++; }
    void compressedChange(int64_t chunks, int64_t bytes, int64_t plainBytes);
    // Makes room for `bytes` more resident bytes, skipping `self` (being loaded).
    void reserve(size_t bytes, const ColumnChunk* self);
    // Host tier: makes room for `bytes`; false when the tier is full and nothing can leave it.
    bool reserveHost(uint64_t bytes, const ColumnChunk* self);
    // Whether a copy of `bytes` fits without pushing anything out.
    bool hostHasRoom(uint64_t bytes) const;
    void hostAdmit(const ColumnChunk* chunk, uint64_t bytes);
    // The chunk is going away: its copy leaves the accounts, under the lock reserveHost drops copies with.
    void hostRemoved(const ColumnChunk* chunk);
    // A new spill file's path, or empty when spilling is off.
    std::string spillPath(uint64_t version);
    // Data files by their path relative to the database directory. A chunk holds a reference to its
    // file for as long as it exists, in whatever snapshot; a file that no retained manifest needs
    // goes when its last chunk does, so that an older reader can still load from it (TR-14).
    void fileReferenced(const std::string& path);
    void fileReleased(const std::string& path);
    void removeFileWhenUnused(const std::string& path);
    void spilled() { spills_++; }
    // A spill file of `bytes` is about to be written (false past spill_max_bytes: do not spill) / was removed.
    bool tryReserveSpill(uint64_t bytes);
    void spillReleased(uint64_t bytes) { spillDiskBytes_ -= bytes; }

private:
    void evictLocked(uint64_t target, const ColumnChunk* self);
    uint64_t cacheLimit() const; // the limit less the row version arrays

    std::string directory_;
    std::string spillDirectory_;
    bool spillDirectoryIsTemporary_ = false;
    std::string spillRoot_;
    std::unique_ptr<PrivateDirectoryLock> spillLock_;
    std::atomic<uint64_t> spillLimit_{DEFAULT_SPILL_LIMIT};
    std::atomic<uint64_t> spillDiskBytes_{0};
    std::atomic<uint64_t> spillsDeclined_{0}; // spills refused by spill_max_bytes
    static void removeStaleSpillDirectories(const std::string& root);
    std::mutex spillMutex_;
    mutable TryLockableMutex mutex_;
    uint64_t deviceLimit_;
    std::atomic<uint64_t> rowVersionBytes_{0};
    std::atomic<uint64_t> undoBytes_{0};
    std::atomic<uint64_t> deviceBytes_{0}; // changed under mutex_
    const bool compression_;
    std::atomic<bool> spillEnabled_{true};
    std::atomic<bool> directHost_{false};
    // Front = most recently used. tstorage hook (TK-06): old time partitions wait behind coldStart_,
    // at the eviction end, whatever else was read; least recently used first among themselves too.
    std::list<const ColumnChunk*> lru_;
    std::list<const ColumnChunk*>::iterator coldStart_ = lru_.end();
    void moveToRecent(const ColumnChunk* chunk, std::list<const ColumnChunk*>::iterator it); // holds mutex_
    std::unordered_map<const ColumnChunk*, std::list<const ColumnChunk*>::iterator> where_;
    // Host tier.
    HostPool hostPool_;
    mutable std::mutex hostMutex_;
    std::atomic<uint64_t> hostLimit_;
    std::atomic<uint64_t> hostBytes_{0};
    std::list<const ColumnChunk*> hostLru_; // front = most recently added
    std::unordered_map<const ColumnChunk*, std::list<const ColumnChunk*>::iterator> hostWhere_;
    std::atomic<uint64_t> hits_{0}, misses_{0}, evictions_{0}, bytesLoaded_{0}, fileLoads_{0},
        hostLoads_{0}, decodes_{0}, spills_{0}, zeroCopyReads_{0};
    std::atomic<int64_t> compressedChunks_{0}, compressedBytes_{0}, compressedPlainBytes_{0};
    rmm::device_buffer evictionScratch_;
    std::mutex fileMutex_;
    std::unordered_map<std::string, uint64_t> fileReferences_;
    std::unordered_set<std::string> filesToRemove_;
};

} // namespace creekdb::storage
