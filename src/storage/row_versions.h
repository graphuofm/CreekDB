#pragma once

#include <atomic>
#include <climits>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/device_uvector.hpp>

// Row versions on the GPU (GM-06, TR-10). A segment in which rows were deleted records for each
// deleted offset the version of its delete (an offset not recorded lives). Deleting writes the record
// in place, so a delete costs what it touches and copies no column. All segment versions (snapshots)
// of a segment share the record; each knows the version it sees, and a scan kernel turns (record,
// version) into the mask of the rows visible to that snapshot. So a reader's snapshot decides row by
// row on the GPU, and other transactions' deletes, committed later or not committed at all, simply
// have larger versions than it looks at. Rollback puts the rows it marked back. A checkpoint folds
// the record into a live column in the segment's file, and the record goes away with the last reader
// of an older snapshot.
//
// KERN-B6, K-5: the record is sized by what it holds. While few offsets are recorded it is sparse:
// sorted unique (offset, version) pairs, 8 bytes per deleted row. Past a quarter of the segment's
// capacity it becomes dense: one 32-bit version per offset (0 = lives), as it was before. Both forms
// answer every snapshot identically, given what the callers keep to: an offset is not marked again
// while it is marked (a writer deletes only rows it sees, and writers take turns), so each recorded
// offset has one version, or none after its mark was taken back. Taking marks back allocates nothing (it runs in rollbacks, also after running out
// of memory): the sparse form rewrites them to NEVER in place, and the next mark drops those pairs.
//
// Inserts need no version: a snapshot's segment says how many offsets it has. Updates write new
// column-chunk versions (keyed by version, GM-07).
namespace creekdb::storage {

class BufferManager;

class RowVersions {
public:
    // With a cache: the record is not evictable, so the cache's limit shrinks by its bytes while it lives.
    // `capacity`: the segment's offsets. Nothing is allocated until something is recorded.
    explicit RowVersions(cudf::size_type capacity, BufferManager* cache = nullptr);
    ~RowVersions();
    RowVersions(const RowVersions&) = delete;
    RowVersions& operator=(const RowVersions&) = delete;

    // Every false row of `live` (BOOL8) deleted as of version 1, which all later versions see.
    void initFromLive(const cudf::column_view& live);
    // Marks offsets within the segment (INT64) with a new version; returns it.
    int32_t mark(const cudf::column_view& offsets);
    // Takes back every mark newer than `keep`.
    void undo(int32_t keep);
    int32_t version() const { return version_.load(); }
    // BOOL8 over the first numOffsets offsets: true when the row is visible at `visible`.
    std::unique_ptr<cudf::column> visibleMask(cudf::size_type numOffsets, int32_t visible) const;

    // Device bytes held now, and whether the record is in its dense form.
    uint64_t bytes() const;
    bool dense() const;
    // Recorded offsets past which the sparse form becomes dense.
    cudf::size_type denseFrom() const { return capacity_ / 4 > 0 ? capacity_ / 4 : 1; }

    // Sparse form: the version a taken-back mark leaves, which no snapshot sees (a mark is never this).
    static constexpr int32_t NEVER = INT32_MAX;

private:
    void makeDenseLocked(const int32_t* offsets, const int32_t* versions, cudf::size_type count);
    void account() const;
    // Ordering between threads (each may issue on its own stream, gpu.h "Streams"): every change ends
    // with writeEvent_ recorded, and readers wait for it on their stream before they launch; every
    // reader records its thread's event. A replaced buffer is not freed at once: it is retired with
    // the reader events of that moment and an event of the writer's stream, and freed once they have
    // all completed (polled, never waited for, at the next mark, undo or read; the destructor waits).
    // So writers never block on readers, and no reader kernel reads a freed buffer.
    struct Retired {
        std::vector<rmm::device_uvector<int32_t>> buffers;
        std::vector<cudaEvent_t> events;
    };
    void wroteLocked();
    void noteReadLocked() const;
    void retireLocked(std::vector<rmm::device_uvector<int32_t>> buffers) noexcept;
    void collectLocked() const noexcept;

    cudf::size_type capacity_;
    mutable std::mutex mutex_; // the buffers change size (sparse form): readers take it to launch
    bool dense_ = false;
    rmm::device_uvector<int32_t> deleted_;  // dense: one version per offset
    rmm::device_uvector<int32_t> offsets_;  // sparse: sorted unique offsets
    rmm::device_uvector<int32_t> versions_; // sparse: their versions
    mutable uint64_t accounted_ = 0;
    cudaEvent_t writeEvent_ = nullptr;
    mutable std::unordered_map<std::thread::id, cudaEvent_t> readEvents_;
    mutable std::vector<Retired> retired_;
    std::atomic<int32_t> version_{0};
    BufferManager* cache_ = nullptr;
};

// One mark of a transaction, for rollback.
struct VersionMark {
    std::shared_ptr<RowVersions> versions;
    int32_t before = 0;
};

// Device bytes held by row version records in this process.
uint64_t rowVersionBytes();

} // namespace creekdb::storage
