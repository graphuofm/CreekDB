#include "storage/buffer_manager.h"

#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <set>

#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/table.hpp>

#include "common/cudf_types.h"
#include "common/gpu.h"
#include "storage/column_util.h"
#include "storage/host_accounting.h"
#include "storage/inplace_write.h"
#include "storage/temp_files.h"
#include "storage/transfer.h"

namespace fs = std::filesystem;

namespace creekdb::storage {

namespace {

// Reload rates for chunks not measured yet (bytes per microsecond), and how much slower scattered
// reads over the bus are than a bulk upload (GM-01, GM-09). Rough on purpose: only the order of
// magnitude between the tiers matters.
constexpr double HOST_BYTES_PER_MICRO = 6000;
constexpr double FILE_BYTES_PER_MICRO = 300;
constexpr cudf::size_type SPARSE_FRACTION = 64;

std::atomic<uint64_t> intermediateBytes{0};
std::atomic<uint64_t> intermediatePeak{0};
std::mutex managersMutex;
std::vector<BufferManager*> managers;

} // namespace

IntermediateHostBytes::IntermediateHostBytes(uint64_t bytes) : bytes_(bytes) {
    auto now = intermediateBytes += bytes;
    auto peak = intermediatePeak.load();
    while (now > peak && !intermediatePeak.compare_exchange_weak(peak, now)) {
    }
    std::lock_guard lock(managersMutex);
    try {
        for (auto m : managers) {
            m->reserveHost(0, nullptr);
        }
    } catch (...) {
        intermediateBytes -= bytes; // the destructor does not run
        throw;
    }
}

IntermediateHostBytes::~IntermediateHostBytes() {
    intermediateBytes -= bytes_;
}

uint64_t intermediateHostBytes() {
    return intermediateBytes;
}

uint64_t intermediateHostPeak() {
    return intermediatePeak;
}

bool releaseCacheMemory(uint64_t bytes) {
    std::lock_guard lock(managersMutex);
    bool freed = false;
    for (auto m : managers) {
        freed |= m->tryRelease(bytes);
    }
    return freed;
}

uint64_t totalCacheBytes() {
    std::lock_guard lock(managersMutex);
    uint64_t total = 0;
    for (auto m : managers) {
        total += m->residentBytes();
    }
    return total;
}

// A packed copy in the host pool. Kept alive by readers that read it in place.
struct ColumnChunk::HostCopy {
    HostPool& pool;
    HostPool::Extent extent;
    std::vector<uint8_t> metadata;
    uint64_t bytes = 0;
    explicit HostCopy(HostPool& p) : pool(p) {}
    ~HostCopy() { pool.release(extent); }
    uint64_t size() const { return bytes + metadata.size(); }
};

namespace {

// Holds a host copy while the GPU reads it; the GPU must be done before it can go.
struct InPlaceRead {
    std::shared_ptr<const void> copy;
    ~InPlaceRead() { gpu::stream().sync(); }
};

// Reads behind more than this many dropped pins wait on the host for the oldest: the GPU is far behind.
constexpr size_t MAX_PENDING_READS = 64;

} // namespace

// The reads of a chunk's GPU copy whose kernels may still be queued (see buffer_manager.h, pins and
// streams). Every method is called with `mutex` held; none allocates device memory, so none can come
// back through the memory resource's pressure handler.
struct ColumnChunk::Reads {
    std::mutex mutex;
    std::vector<cudaEvent_t> events; // recorded on the dropping threads' streams, maybe not complete

    ~Reads() {
        for (auto e : events) {
            cudaEventDestroy(e);
        }
    }
    // Drops the events whose reads are done.
    void prune() {
        std::erase_if(events, [](cudaEvent_t e) {
            if (cudaEventQuery(e) != cudaSuccess) {
                return false;
            }
            cudaEventDestroy(e);
            return true;
        });
        (void)cudaGetLastError(); // cudaErrorNotReady is not an error
    }
    // The reads this thread enqueued so far: an event on its stream.
    void record() {
        prune();
        if (events.size() >= MAX_PENDING_READS) {
            cudaEventSynchronize(events.front());
            cudaEventDestroy(events.front());
            events.erase(events.begin());
        }
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(event, gpu::stream().get()) != cudaSuccess) {
            // No event: the reads are waited for here instead, as InPlaceRead does.
            (void)cudaGetLastError();
            if (event) {
                cudaEventDestroy(event);
            }
            cudaStreamSynchronize(gpu::stream().get());
            return;
        }
        events.push_back(event);
    }
    // This thread's stream waits for every recorded read before anything it enqueues next (a free).
    void orderAfter() {
        for (auto e : events) {
            if (cudaStreamWaitEvent(gpu::stream().get(), e, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                cudaEventSynchronize(e);
            }
            cudaEventDestroy(e);
        }
        events.clear();
    }
};

std::shared_ptr<const cudf::column> ColumnChunk::pin(std::shared_ptr<const cudf::column> column) const {
    const cudf::column* raw = column.get();
    return std::shared_ptr<const cudf::column>(raw,
        [reads = reads_, keep = std::move(column)](const cudf::column*) mutable {
            std::lock_guard lock(reads->mutex);
            reads->record();
            if (keep.use_count() == 1) {
                // The last owner (a decoded copy, or the chunk is gone): this thread's stream frees it.
                reads->orderAfter();
            }
            keep.reset();
        });
}

size_t ColumnChunk::pendingReads() const {
    std::lock_guard lock(reads_->mutex);
    reads_->prune();
    return reads_->events.size();
}

// ---------------------------------------------------------------- ColumnChunk

ColumnChunk::ColumnChunk(BufferManager& manager, uint64_t version, LogicalType type,
    std::unique_ptr<cudf::column> data)
    : manager_(manager), version_(version), type_(std::move(type)), numRows_(data->size()),
      reads_(std::make_shared<Reads>()) {
    deviceBytes_ = data->alloc_size();
    plainBytes_ = deviceBytes_;
    manager_.reserve(deviceBytes_, this);
    device_ = std::shared_ptr<const cudf::column>(std::move(data));
    manager_.admit(this, deviceBytes_);
}

ColumnChunk::ColumnChunk(BufferManager& manager, uint64_t version, LogicalType type,
    std::unique_ptr<cudf::column>& data, Adopt)
    : manager_(manager), version_(version), type_(std::move(type)), numRows_(data->size()),
      reads_(std::make_shared<Reads>()) {
    deviceBytes_ = data->alloc_size();
    plainBytes_ = deviceBytes_;
    manager_.admit(this, deviceBytes_);
    try {
        device_ = std::shared_ptr<const cudf::column>(std::move(data)); // leaves `data` as it was if it throws
    } catch (...) {
        manager_.forget(this);
        throw;
    }
}

ColumnChunk::ColumnChunk(BufferManager& manager, uint64_t version, LogicalType type,
    cudf::size_type numRows, ColumnStats stats, FileRef file)
    : manager_(manager), version_(version), type_(std::move(type)), numRows_(numRows),
      reads_(std::make_shared<Reads>()), file_(std::move(file)), stats_(std::move(stats)), statsExact_(true) {
    if (!file_.empty()) {
        manager_.fileReferenced(file_.path);
    }
}

ColumnStats ColumnChunk::stats() const {
    std::lock_guard lock(statsMutex_);
    if (!stats_) {
        auto data = viewForRows(numRows_);
        if (appendBase_ && appendBase_->second <= numRows_) {
            const auto& [base, baseRows] = *appendBase_;
            auto tail = cudf::slice(data.view, {baseRows, numRows_}, gpu::stream())[0];
            stats_ = appendedStats(base, static_cast<uint64_t>(baseRows), computeStats(tail, type_),
                static_cast<uint64_t>(numRows_ - baseRows), type_);
            statsExact_ = false;
        } else {
            stats_ = computeStats(data.view, type_);
            statsExact_ = true;
        }
        appendBase_.reset();
    }
    return *stats_;
}

ColumnStats ColumnChunk::exactStats() const {
    std::lock_guard lock(statsMutex_);
    if (!stats_ || !statsExact_) {
        auto data = viewForRows(numRows_);
        stats_ = computeStats(data.view, type_);
        statsExact_ = true;
        appendBase_.reset();
    }
    return *stats_;
}

std::optional<ColumnStats> ColumnChunk::knownStats() const {
    std::lock_guard lock(statsMutex_);
    return stats_;
}

void ColumnChunk::seedStats(ColumnStats stats, bool exact) const {
    std::lock_guard lock(statsMutex_);
    stats_ = std::move(stats);
    statsExact_ = exact;
    appendBase_.reset();
}

void ColumnChunk::seedAppendBase(ColumnStats base, cudf::size_type baseRows) const {
    std::lock_guard lock(statsMutex_);
    if (!stats_) {
        appendBase_.emplace(std::move(base), baseRows);
    }
}

ColumnChunk::~ColumnChunk() {
    manager_.forget(this);
    dropBase();
    waitForWrite(); // the GPU copy goes after the in-place write that made it...
    if (written_) {
        cudaEventDestroy(written_);
    }
    {
        // ...and after the reads other threads enqueued, with this thread's stream.
        std::lock_guard lock(reads_->mutex);
        reads_->orderAfter();
    }
    if (compressed_) {
        manager_.compressedChange(-1, -static_cast<int64_t>(compressed_->bytes()),
            -static_cast<int64_t>(plainBytes_));
    }
    // Before this, reserveHost may be dropping or spilling the host copy on another thread: it decides
    // and does so with hostMutex_ held, and with the chunk out of its list it cannot start again.
    manager_.hostRemoved(this);
    if (!spillFile_.empty()) {
        std::error_code ec;
        fs::remove(spillFile_, ec);
        manager_.spillReleased(spillBytes_);
    }
    if (!file_.empty()) {
        manager_.fileReleased(file_.path);
    }
}

std::shared_ptr<const cudf::column> ColumnChunk::device() const {
    std::lock_guard lock(mutex_);
    gpu::QueryMemoryScope cache(nullptr); // OPS-06: the cache's memory, not the statement's
    if (device_) {
        waitForWrite();
        manager_.touch(this, true);
        return pin(device_);
    }
    if (compressed_) {
        // On-the-fly decode: the plain copy lives while readers pin it (guide D3).
        auto pinned = decoded_.lock();
        if (!pinned) {
            pinned = std::shared_ptr<const cudf::column>(decompressColumn(*compressed_));
            decoded_ = pinned;
            manager_.decoded();
            // The decode reads the compressed copy: eviction frees that after it too.
            std::lock_guard reads(reads_->mutex);
            reads_->record();
        }
        manager_.touch(this, true);
        return pin(std::move(pinned));
    }
    return pin(stranded_ ? unstrand() : onlyInBase() ? rebuild() : load());
}

// ---------------------------------------------------------------- KERN-B1: in-place writes

std::shared_ptr<const ColumnChunk> ColumnChunk::handOver(uint64_t newVersion, const InPlaceWrite& write) const {
    std::lock_guard lock(mutex_);
    gpu::QueryMemoryScope cache(nullptr); // OPS-06: the cache's memory, not the statement's
    // Only the chunk's own reference: no reader holds the column (pins copy device_ under mutex_). A long chain of
    // hand-overs copies instead (MAX_HANDOVER_CHAIN).
    if (!device_ || compressed_ || device_.use_count() > 1 || handOvers_ >= MAX_HANDOVER_CHAIN) {
        return nullptr;
    }
    // Allocated before anything changes.
    auto undo = std::make_shared<ChunkUndo>();
    waitForWrite(); // after the in-place write that made this column, if that was one
    {
        // Reads already queued on other streams come before the writes this thread enqueues.
        std::lock_guard reads(reads_->mutex);
        reads_->orderAfter();
    }
    const auto oldNulls = device_->null_count();
    // Not created const (the constructor takes a unique_ptr), and nobody else can see it while mutex_ is held.
    auto data = std::make_unique<cudf::column>(std::move(const_cast<cudf::column&>(*device_)));
    device_.reset();
    // A write that fails or declines leaves the chunk's rows in `data` (inplace_write.h).
    auto putBack = [&]() {
        if (!data || data->size() != numRows_) {
            throw InternalException("ColumnChunk::handOver: a failed in-place write lost chunk " +
                                    std::to_string(version_));
        }
        device_ = std::shared_ptr<const cudf::column>(std::move(data));
    };
    bool written = false;
    try {
        written = write(data, *undo);
    } catch (...) {
        putBack();
        throw;
    }
    if (!written) {
        putBack();
        return nullptr;
    }
    // The undo's buffers are freed only after the write that fills them (~ChunkUndo).
    if (cudaEventCreateWithFlags(&undo->written, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventRecord(undo->written, gpu::stream().get()) != cudaSuccess) {
        (void)cudaGetLastError();
        if (undo->written) {
            cudaEventDestroy(undo->written);
            undo->written = nullptr;
        }
        gpu::stream().sync();
    }
    // The new chunk, before this one gives anything up. Nothing is evicted for it (the bytes were resident), so
    // only host allocations can fail; then the write is undone and this chunk keeps its data. If even that fails,
    // the buffers stay here and the next read reverts them (unstrand): committed rows are never dropped.
    std::shared_ptr<ColumnChunk> next;
    try {
        next = std::make_shared<ColumnChunk>(manager_, newVersion, type_, data, Adopt{});
    } catch (...) {
        try {
            revertInPlace(data, numRows_, oldNulls, undo->positions.get(), undo->values.get());
            device_ = std::shared_ptr<const cudf::column>(std::move(data));
        } catch (...) {
            if (data) {
                stranded_ = std::move(data);
                strandedUndo_ = undo;
                strandedNulls_ = oldNulls;
            }
        }
        throw;
    }
    next->handOvers_ = handOvers_ + 1;
    // Readers of the new chunk (and rebuilds of this one, which read it) wait for the write (pins and streams).
    if (cudaEventCreateWithFlags(&next->written_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventRecord(next->written_, gpu::stream().get()) != cudaSuccess) {
        (void)cudaGetLastError();
        if (next->written_) {
            cudaEventDestroy(next->written_);
            next->written_ = nullptr;
        }
        gpu::stream().sync();
    }
    // Nothing below allocates.
    manager_.handedOver(this, deviceBytes_);
    deviceBytes_ = 0;
    base_ = next;
    undoBytes_ = undo->bytes();
    undo_ = std::move(undo);
    manager_.undoAdded(undoBytes_);
    return next;
}

// Called with mutex_ held.
std::shared_ptr<const cudf::column> ColumnChunk::unstrand() const {
    revertInPlace(stranded_, numRows_, strandedNulls_, strandedUndo_->positions.get(), strandedUndo_->values.get());
    device_ = std::shared_ptr<const cudf::column>(std::move(stranded_));
    strandedUndo_.reset();
    return device_;
}

// Called with mutex_ held (or from the destructor).
void ColumnChunk::waitForWrite() const {
    if (!written_) {
        return;
    }
    if (cudaStreamWaitEvent(gpu::stream().get(), written_, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaEventSynchronize(written_);
    }
    if (cudaEventQuery(written_) == cudaSuccess) {
        cudaEventDestroy(written_);
        written_ = nullptr;
    }
    (void)cudaGetLastError(); // cudaErrorNotReady is not an error
}

// Called with mutex_ held (or from the destructor). A newer chunk only this one holds goes here, and the chain
// behind it in this loop: destroying it must not recurse through the chain.
void ColumnChunk::dropBase() const {
    if (undo_) {
        manager_.undoRemoved(undoBytes_);
        undoBytes_ = 0;
        undo_.reset();
    }
    auto link = std::move(base_);
    while (link && link.use_count() == 1) {
        auto further = std::move(link->base_); // the last owner: nobody else reads it
        link.reset();
        link = std::move(further);
    }
}

// Called with mutex_ held. A copy on the host tier or in a spill file is cheaper to load than a rebuild.
bool ColumnChunk::onlyInBase() const {
    return base_ && !device_ && !compressed_ && !host_ && spillFile_.empty();
}

// Called with mutex_ held. Newer chunks are locked after older ones, never the other way round.
std::shared_ptr<const cudf::column> ColumnChunk::rebuild() const {
    gpu::QueryMemoryScope cache(nullptr);
    // The chain of hand-overs up to the first chunk with data of its own; its undos, this chunk's first.
    std::vector<std::shared_ptr<const ChunkUndo>> undos{undo_};
    auto next = base_;
    for (;;) {
        std::unique_lock l(next->mutex_);
        next->waitForWrite(); // the write that made its undo (or its data)
        if (!next->onlyInBase()) {
            break;
        }
        undos.push_back(next->undo_);
        auto further = next->base_;
        l.unlock();
        next = std::move(further);
    }
    // If `next` hands over meanwhile, its device() rebuilds it: still its data.
    auto source = next->device();
    auto prefix = cudf::slice(source->view(), {0, numRows_}, gpu::stream())[0];
    auto column = std::make_unique<cudf::column>(prefix, gpu::stream(), gpu::memoryResource());
    source.reset();
    for (auto it = undos.rbegin(); it != undos.rend(); ++it) {
        if ((*it)->positions) {
            applyUndo(*column, (*it)->positions->view(), (*it)->values->view(), false);
        }
    }
    if (undos.size() > 1 || undos[0]->positions) {
        if (column->nullable()) {
            column->set_null_count(cudf::null_count(column->view().null_mask(), 0, numRows_, gpu::stream()));
        }
    }
    auto bytes = column->alloc_size();
    manager_.reserve(bytes, this);
    deviceBytes_ = bytes;
    plainBytes_ = bytes;
    gpu::stream().sync(); // other connections read it on their own streams
    device_ = std::shared_ptr<const cudf::column>(std::move(column));
    dropBase();
    manager_.admit(this, bytes);
    noteChunkRebuild();
    return device_;
}

PinnedView ColumnChunk::viewForRows(cudf::size_type rows) const {
    {
        std::lock_guard lock(mutex_);
        bool direct = manager_.directHostAccess();
        if (!device_ && !compressed_ && host_ && numRows_ > 0 &&
            (direct || static_cast<int64_t>(rows) * SPARSE_FRACTION < numRows_)) {
            auto mapped = manager_.hostPool().mapForDevice(host_->extent);
            auto view = cudf::unpack(host_->metadata.data(), static_cast<const uint8_t*>(mapped));
            manager_.zeroCopyRead();
            manager_.touch(this, true);
            auto pin = std::make_shared<InPlaceRead>();
            pin->copy = host_;
            return {pin, view.column(0)};
        }
    }
    auto data = device();
    auto view = data->view();
    return {std::move(data), view};
}

void ColumnChunk::prefetch() const {
    std::lock_guard lock(mutex_);
    if (!device_ && !compressed_ && !(host_ && manager_.directHostAccess())) {
        stranded_ ? unstrand() : onlyInBase() ? rebuild() : load();
    }
}

bool ColumnChunk::isResident() const {
    std::lock_guard lock(mutex_);
    return device_ != nullptr || compressed_ != nullptr;
}

std::string ColumnChunk::encoding() const {
    std::lock_guard lock(mutex_);
    return compressed_ ? compressed_->name() : "UNCOMPRESSED";
}

FileRef ColumnChunk::file() const {
    std::lock_guard lock(mutex_);
    return file_;
}

void ColumnChunk::setFile(FileRef file) const {
    std::lock_guard lock(mutex_);
    if (!file.empty()) {
        manager_.fileReferenced(file.path);
    }
    if (!file_.empty()) {
        manager_.fileReleased(file_.path);
    }
    file_ = std::move(file);
}

size_t ColumnChunk::deviceBytes() const {
    return deviceBytes_;
}

size_t ColumnChunk::hostBytes() const {
    return host_ ? host_->size() : 0;
}

// Called with mutex_ held.
std::unique_ptr<cudf::column> ColumnChunk::loadFromHostOrFile(bool& fromFile, bool& fromHost) const {
    auto fromPacked = [&](const std::vector<uint8_t>& metadata, uint64_t bytes, auto&& fill) {
        rmm::device_buffer buffer(bytes, gpu::stream(), gpu::memoryResource());
        fill(buffer.data());
        auto view = cudf::unpack(metadata.data(), static_cast<const uint8_t*>(buffer.data()));
        auto column = std::make_unique<cudf::column>(view.column(0), gpu::stream(),
            gpu::memoryResource());
        return column; // the buffer's release is ordered after the copy on the stream
    };
    if (host_) {
        fromHost = true;
        return fromPacked(host_->metadata, host_->bytes, [&](void* out) {
            TransferEngine::instance().upload(manager_.hostPool().address(host_->extent), host_->bytes, out);
        });
    }
    if (!spillFile_.empty()) {
        fromHost = true;
        return fromPacked(spillMetadata_, spillBytes_, [&](void* out) {
            TransferEngine::instance().uploadFromFile(spillFile_, 0, spillBytes_, out);
        });
    }
    if (!file_.empty()) {
        fromFile = true;
        auto path = manager_.directory() + "/" + file_.path;
        auto options = cudf::io::parquet_reader_options::builder(cudf::io::source_info{path})
                           .columns({file_.column})
                           .build();
        auto result = cudf::io::read_parquet(options, gpu::stream(), gpu::memoryResource());
        if (result.tbl->num_columns() != 1 || result.tbl->num_rows() != numRows_) {
            throw StorageException("Corrupted segment file " + file_.path + ": column " +
                                   file_.column + " is missing or has the wrong length.");
        }
        return conformToType(std::move(result.tbl->release()[0]), type_);
    }
    throw InternalException("ColumnChunk " + std::to_string(version_) + " has no data on any tier.");
}

// Called with mutex_ held.
std::shared_ptr<const cudf::column> ColumnChunk::load() const {
    gpu::QueryMemoryScope cache(nullptr); // OPS-06: the cache's memory, not the statement's
    auto start = std::chrono::steady_clock::now();
    bool fromFile = false, fromHost = false;
    auto column = loadFromHostOrFile(fromFile, fromHost);
    auto bytes = column->alloc_size();
    manager_.reserve(bytes, this);
    deviceBytes_ = bytes;
    plainBytes_ = bytes;
    gpu::stream().sync(); // other connections read it on their own streams
    device_ = std::shared_ptr<const cudf::column>(std::move(column));
    dropBase(); // KERN-B1: loaded from the host tier or a spill file: the newer chunk is not needed any more
    loadMicros_ = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count());
    manager_.loaded(bytes, fromFile, fromHost);
    manager_.admit(this, bytes);
    manager_.touch(this, false);
    return device_;
}

size_t ColumnChunk::tryCompress() const {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !device_ || device_.use_count() > 1 || incompressible_) {
        return 0;
    }
    std::shared_ptr<const CompressedColumn> compressed;
    waitForWrite();
    try {
        compressed = compressColumn(device_->view());
    } catch (const std::bad_alloc&) {
        return 0; // no memory to compress with: eviction will free some
    } catch (const std::exception&) {
        // Compressing is an optimization of the cache: it must not fail the read that made room.
        incompressible_ = true;
        return 0;
    }
    if (!compressed) {
        incompressible_ = true;
        return 0;
    }
    auto before = deviceBytes_;
    plainBytes_ = before;
    deviceBytes_ = compressed->bytes();
    manager_.compressedChange(1, static_cast<int64_t>(deviceBytes_), static_cast<int64_t>(plainBytes_));
    compressed_ = std::move(compressed);
    {
        std::lock_guard reads(reads_->mutex);
        reads_->orderAfter(); // the plain copy goes after the reads still queued on other streams
    }
    device_.reset();
    return before - deviceBytes_;
}

// Called with mutex_ held.
bool ColumnChunk::copyToHost(const cudf::column_view& data) const {
    // Piece by piece through a small device buffer: evicting must work when memory is short.
    auto table = cudf::table_view({data});
    auto& scratch = manager_.evictionScratch();
    auto packer = cudf::chunked_pack::create(table, scratch.size(), gpu::stream(), gpu::memoryResource());
    auto copy = std::make_shared<HostCopy>(manager_.hostPool());
    copy->metadata = std::move(*packer->build_metadata());
    copy->bytes = packer->get_total_contiguous_size();
    if (!manager_.reserveHost(copy->size(), this)) {
        return false;
    }
    copy->extent = manager_.hostPool().allocate(copy->bytes);
    auto out = manager_.hostPool().address(copy->extent);
    while (packer->has_next()) {
        auto n = packer->next(cudf::device_span<uint8_t>(static_cast<uint8_t*>(scratch.data()), scratch.size()));
        TransferEngine::instance().download(scratch.data(), n, out);
        out += n;
    }
    manager_.hostAdmit(this, copy->size());
    host_ = std::move(copy);
    return true;
}

// Called with the buffer manager's mutex held; must not block on mutex_.
size_t ColumnChunk::tryEvict() const {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || (!device_ && !compressed_) || (device_ && device_.use_count() > 1)) {
        return 0;
    }
    bool safe = host_ || !spillFile_.empty() || !file_.empty();
    waitForWrite();
    try {
        // A chunk in no other tier must get a host copy. One in a Parquet file gets one when it
        // fits (reloading from host memory is much cheaper than reading the file again).
        if (!safe || (!host_ && spillFile_.empty() && device_ && manager_.hostHasRoom(deviceBytes_))) {
            std::shared_ptr<const cudf::column> plain = device_ ? device_ : decoded_.lock();
            if (!plain) {
                plain = std::shared_ptr<const cudf::column>(decompressColumn(*compressed_));
            }
            if (!copyToHost(plain->view()) && !safe) {
                return 0;
            }
        }
    } catch (const std::bad_alloc&) {
        if (!safe) {
            return 0; // keep it: there is no other copy
        }
    }
    if (compressed_) {
        manager_.compressedChange(-1, -static_cast<int64_t>(compressed_->bytes()),
            -static_cast<int64_t>(plainBytes_));
    }
    {
        std::lock_guard reads(reads_->mutex);
        reads_->orderAfter(); // the copies go after the reads still queued on other streams
    }
    device_.reset();
    compressed_.reset();
    auto freed = deviceBytes_;
    deviceBytes_ = 0;
    return freed;
}

size_t ColumnChunk::tryDropHost() const {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !host_) {
        return 0;
    }
    if (file_.empty() && spillFile_.empty()) {
        // Only copy: to a spill file (ST-14), unless a resident copy makes that unnecessary now.
        auto path = manager_.spillPath(version_);
        if (path.empty()) {
            return 0;
        }
        // F-18, D-20, G-14: a new file only, never one or a symlink already there; spill bytes are capped.
        // Past spill_max_bytes the copy stays (as with spill_to_disk = false): reserveHost goes on to the next
        // chunk, and reserve() reports the limit if the cache then cannot make room.
        if (!manager_.tryReserveSpill(host_->bytes)) {
            return 0;
        }
        int fd = createPrivateFile(path);
        if (fd < 0 && errno == EEXIST) {
            // A file a crashed run left in the directory (ours: 0700, or the database's own): replace it.
            ::unlink(path.c_str());
            fd = createPrivateFile(path);
        }
        if (fd < 0) {
            auto error = std::string(std::strerror(errno));
            manager_.spillReleased(host_->bytes);
            throw StorageException("Cannot create spill file " + path + ": " + error + ".");
        }
        auto p = reinterpret_cast<const char*>(manager_.hostPool().address(host_->extent));
        auto left = host_->bytes;
        while (left > 0) {
            auto n = ::write(fd, p, left);
            if (n < 0) {
                auto error = std::string(std::strerror(errno));
                ::close(fd);
                ::unlink(path.c_str());
                manager_.spillReleased(host_->bytes);
                throw StorageException("Cannot write spill file " + path + ": " + error + ".");
            }
            p += n;
            left -= static_cast<uint64_t>(n);
        }
        ::close(fd);
        spillFile_ = std::move(path);
        spillMetadata_ = host_->metadata;
        spillBytes_ = host_->bytes;
        manager_.spilled();
    }
    auto bytes = host_->size();
    host_.reset();
    return bytes;
}

std::optional<double> ColumnChunk::tryEvictionScore() const {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || (!device_ && !compressed_) || (device_ && device_.use_count() > 1)) {
        return std::nullopt;
    }
    auto plain = static_cast<double>(std::max(plainBytes_, size_t{1}));
    double micros;
    if (host_ || !spillFile_.empty()) {
        micros = plain / HOST_BYTES_PER_MICRO;
    } else if (!file_.empty() && !manager_.hostHasRoom(deviceBytes_)) {
        micros = loadMicros_ ? static_cast<double>(loadMicros_) : plain / FILE_BYTES_PER_MICRO;
    } else {
        micros = 2 * plain / HOST_BYTES_PER_MICRO; // written to the host tier now, read back later
    }
    return micros / static_cast<double>(std::max(deviceBytes_, size_t{1}));
}

// ---------------------------------------------------------------- BufferManager

rmm::device_buffer& BufferManager::evictionScratch() {
    // Pinned host memory: it must not take device memory from the queries, it holds nothing but bytes on their way to
    // the host tier. Not part of any limit: eviction must work when memory is short.
    static rmm::mr::pinned_host_memory_resource pinned;
    if (evictionScratch_.size() == 0) {
        evictionScratch_ = rmm::device_buffer(size_t{4} << 20, gpu::stream(), pinned);
    }
    return evictionScratch_;
}

BufferManager::BufferManager(std::string directory, uint64_t deviceLimit, uint64_t hostLimit,
    bool compression)
    : directory_(std::move(directory)), deviceLimit_(deviceLimit), compression_(compression),
      hostLimit_(hostLimit) {
    // Without a directory of its own (in memory, read-only): a temporary one, on first spill.
    if (!directory_.empty()) {
        spillDirectory_ = directory_ + "/spill";
    }
    // Taken now, while there is memory, so eviction can always run. (No memory now: on first use.)
    try {
        evictionScratch();
    } catch (const std::bad_alloc&) {
    }
    std::lock_guard lock(managersMutex);
    managers.push_back(this);
}

BufferManager::~BufferManager() {
    {
        std::lock_guard lock(managersMutex);
        managers.erase(std::remove(managers.begin(), managers.end(), this), managers.end());
    }
    std::error_code ec;
    if (spillDirectoryIsTemporary_) {
        spillLock_.reset();
        fs::remove_all(spillDirectory_, ec);
    }
}

BufferManagerStats BufferManager::stats() const {
    std::lock_guard lock(mutex_);
    BufferManagerStats s;
    s.deviceBytes = deviceBytes_;
    s.deviceLimit = deviceLimit_;
    s.hostBytes = hostBytes_;
    s.hostLimit = hostLimit_;
    s.hits = hits_;
    s.misses = misses_;
    s.evictions = evictions_;
    s.bytesLoaded = bytesLoaded_;
    s.fileLoads = fileLoads_;
    s.hostLoads = hostLoads_;
    s.compressedChunks = static_cast<uint64_t>(std::max<int64_t>(0, compressedChunks_));
    s.compressedBytes = static_cast<uint64_t>(std::max<int64_t>(0, compressedBytes_));
    s.compressedPlainBytes = static_cast<uint64_t>(std::max<int64_t>(0, compressedPlainBytes_));
    s.decodes = decodes_;
    s.spills = spills_;
    s.zeroCopyReads = zeroCopyReads_;
    s.rowVersionBytes = rowVersionBytes_;
    s.undoBytes = undoBytes_;
    return s;
}

void BufferManager::setDeviceLimit(uint64_t bytes) {
    std::lock_guard lock(mutex_);
    deviceLimit_ = bytes;
    evictLocked(cacheLimit(), nullptr);
}

uint64_t BufferManager::cacheLimit() const {
    const uint64_t pinned = rowVersionBytes_ + undoBytes_;
    return deviceLimit_ > pinned ? deviceLimit_ - pinned : 0;
}

void BufferManager::rowVersionsAdded(uint64_t bytes) {
    std::lock_guard lock(mutex_);
    rowVersionBytes_ += bytes;
    if (deviceBytes_ > cacheLimit()) {
        evictLocked(cacheLimit(), nullptr);
    }
}

void BufferManager::rowVersionsRemoved(uint64_t bytes) {
    rowVersionBytes_ -= bytes;
}

void BufferManager::evictChunk(const ColumnChunk* chunk) {
    std::lock_guard lock(mutex_);
    auto it = where_.find(chunk);
    if (it == where_.end()) {
        return;
    }
    auto freed = chunk->tryEvict();
    if (freed) {
        if (it->second == coldStart_) {
            ++coldStart_;
        }
        lru_.erase(it->second);
        where_.erase(it);
        deviceBytes_ -= freed;
        evictions_++;
    }
}

void BufferManager::setHostLimit(uint64_t bytes) {
    hostLimit_ = bytes;
    reserveHost(0, nullptr);
}

void BufferManager::shrinkTo(uint64_t bytes) {
    std::lock_guard lock(mutex_);
    evictLocked(bytes, nullptr);
}

uint64_t BufferManager::residentBytes() const {
    return deviceBytes_;
}

bool BufferManager::tryRelease(uint64_t bytes) {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return false;
    }
    uint64_t before = deviceBytes_;
    evictLocked(before > bytes ? before - bytes : 0, nullptr);
    return deviceBytes_ < before;
}

void BufferManager::admit(const ColumnChunk* chunk, size_t bytes) {
    std::lock_guard lock(mutex_);
    auto it = where_.find(chunk);
    if (it == where_.end()) {
        // tstorage hook (TK-06): old time partitions wait at the eviction end of the list.
        if (chunk->isColdTier()) {
            coldStart_ = lru_.insert(coldStart_, chunk);
            where_[chunk] = coldStart_;
        } else {
            where_[chunk] = lru_.insert(lru_.begin(), chunk);
        }
        deviceBytes_ += bytes;
    }
}

void BufferManager::touch(const ColumnChunk* chunk, bool hit) {
    (hit ? hits_ : misses_)++;
    std::lock_guard lock(mutex_);
    auto it = where_.find(chunk);
    if (it != where_.end()) {
        moveToRecent(chunk, it->second);
    }
}

// tstorage hook (TK-06): a read makes an old time partition recent among the old ones only.
void BufferManager::moveToRecent(const ColumnChunk* chunk, std::list<const ColumnChunk*>::iterator it) {
    if (it == coldStart_) {
        ++coldStart_;
    }
    if (chunk->isColdTier()) {
        lru_.splice(coldStart_, lru_, it);
        coldStart_ = it;
    } else {
        lru_.splice(lru_.begin(), lru_, it);
    }
}

void BufferManager::tierChanged(const ColumnChunk* chunk) {
    std::lock_guard lock(mutex_);
    auto it = where_.find(chunk);
    if (it != where_.end()) {
        moveToRecent(chunk, it->second);
    }
}

void ColumnChunk::setColdTier(bool cold) const {
    if (coldTier_.exchange(cold, std::memory_order_relaxed) != cold) {
        manager_.tierChanged(this);
    }
}

void BufferManager::forget(const ColumnChunk* chunk) {
    std::lock_guard lock(mutex_);
    auto it = where_.find(chunk);
    if (it != where_.end()) {
        deviceBytes_ -= chunk->deviceBytes();
        if (it->second == coldStart_) {
            ++coldStart_;
        }
        lru_.erase(it->second);
        where_.erase(it);
    }
}

void BufferManager::handedOver(const ColumnChunk* chunk, size_t bytes) {
    std::lock_guard lock(mutex_);
    auto it = where_.find(chunk);
    if (it != where_.end()) {
        deviceBytes_ -= bytes;
        if (it->second == coldStart_) {
            ++coldStart_;
        }
        lru_.erase(it->second);
        where_.erase(it);
    }
}

void BufferManager::loaded(size_t bytes, bool fromFile, bool fromHost) {
    bytesLoaded_ += bytes;
    gpu::transferCounters().toDevice += bytes; // OP-32
    if (fromFile) {
        fileLoads_++;
    }
    if (fromHost) {
        hostLoads_++;
    }
}

void BufferManager::compressedChange(int64_t chunks, int64_t bytes, int64_t plainBytes) {
    compressedChunks_ += chunks;
    compressedBytes_ += bytes;
    compressedPlainBytes_ += plainBytes;
}

void BufferManager::reserve(size_t bytes, const ColumnChunk* self) {
    std::lock_guard lock(mutex_);
    const auto limit = cacheLimit();
    if (deviceBytes_ + bytes > limit) {
        const auto declined = spillsDeclined_.load();
        evictLocked(limit > bytes ? limit - bytes : 0, self);
        // F-18, D-20, G-14: the cache could not make room because a chunk with no other copy had to go to disk
        // and spill_max_bytes was reached. Only here, on the load path: eviction under memory pressure and the
        // host tier's trimming never throw for it.
        if (deviceBytes_ + bytes > limit && spillsDeclined_.load() != declined) {
            throw StorageException("Spill limit reached: the device cache needs " + std::to_string(bytes) +
                                   " more bytes, and making room would spill past spill_max_bytes (" +
                                   std::to_string(spillLimit_.load()) + " bytes, " +
                                   std::to_string(spillDiskBytes_.load()) +
                                   " in spill files). Raise it with CALL spill_max_bytes = <bytes>.");
        }
    }
}

void BufferManager::evictLocked(uint64_t target, const ColumnChunk* self) {
    // Compressing makes room only if the result fits on the device; packing for the host tier goes through its scratch.
    gpu::DeviceOnlyScope deviceOnly;
    // Pass 1: oldest first, plain unpinned chunks go compressed and stay resident (guide D3).
    if (compression_) {
        for (auto it = lru_.rbegin(); it != lru_.rend() && deviceBytes_ > target; ++it) {
            if (*it != self) {
                deviceBytes_ -= (*it)->tryCompress();
            }
        }
    }
    // Pass 2 (GM-01): among the oldest chunks, the cheapest to bring back per byte goes first.
    constexpr size_t CANDIDATES = 32;
    while (deviceBytes_ > target) {
        std::vector<std::pair<double, std::list<const ColumnChunk*>::iterator>> candidates;
        for (auto it = lru_.end(); it != lru_.begin() && candidates.size() < CANDIDATES;) {
            --it;
            if (*it == self) {
                continue;
            }
            if (auto score = (*it)->tryEvictionScore()) {
                candidates.emplace_back(*score, it);
            }
        }
        if (candidates.empty()) {
            break;
        }
        // tstorage hook (TK-06): old time partitions go before anything else.
        std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            bool coldA = (*a.second)->isColdTier(), coldB = (*b.second)->isColdTier();
            return coldA != coldB ? coldA : a.first < b.first;
        });
        bool progress = false;
        for (auto& [score, it] : candidates) {
            if (deviceBytes_ <= target) {
                break;
            }
            auto chunk = *it;
            auto freed = chunk->tryEvict();
            if (freed) {
                where_.erase(chunk);
                if (it == coldStart_) {
                    ++coldStart_;
                }
                lru_.erase(it);
                deviceBytes_ -= freed;
                evictions_++;
                progress = true;
            }
        }
        if (!progress) {
            break;
        }
    }
}

bool BufferManager::hostHasRoom(uint64_t bytes) const {
    return hostBytes_ + intermediateBytes + gpu::hostOverflowBytes() + bytes <= hostLimit_;
}

bool BufferManager::reserveHost(uint64_t bytes, const ColumnChunk* self) {
    std::lock_guard lock(hostMutex_);
    bytes += intermediateBytes + gpu::hostOverflowBytes(); // one budget: cached copies make room for what is working
    if (hostBytes_ + bytes <= hostLimit_) {
        return true;
    }
    // Oldest copies leave first.
    for (auto it = hostLru_.end(); it != hostLru_.begin() && hostBytes_ + bytes > hostLimit_;) {
        --it;
        auto chunk = *it;
        if (chunk == self) {
            continue;
        }
        auto freed = chunk->tryDropHost();
        if (freed) {
            hostBytes_ -= freed;
            hostWhere_.erase(chunk);
            it = hostLru_.erase(it);
        }
    }
    return hostBytes_ + bytes <= hostLimit_;
}

void BufferManager::hostAdmit(const ColumnChunk* chunk, uint64_t bytes) {
    std::lock_guard lock(hostMutex_);
    hostBytes_ += bytes;
    hostLru_.push_front(chunk);
    hostWhere_[chunk] = hostLru_.begin();
}

void BufferManager::hostRemoved(const ColumnChunk* chunk) {
    std::lock_guard lock(hostMutex_);
    auto it = hostWhere_.find(chunk);
    if (it != hostWhere_.end()) {
        hostBytes_ -= chunk->hostBytes();
        hostLru_.erase(it->second);
        hostWhere_.erase(it);
    }
}

void BufferManager::fileReferenced(const std::string& path) {
    std::lock_guard lock(fileMutex_);
    fileReferences_[path]++;
}

void BufferManager::fileReleased(const std::string& path) {
    std::lock_guard lock(fileMutex_);
    auto it = fileReferences_.find(path);
    if (it == fileReferences_.end() || --it->second > 0) {
        return;
    }
    fileReferences_.erase(it);
    if (filesToRemove_.erase(path) > 0) {
        std::error_code ec;
        fs::remove(directory_ + "/" + path, ec);
    }
}

void BufferManager::removeFileWhenUnused(const std::string& path) {
    std::lock_guard lock(fileMutex_);
    if (fileReferences_.count(path) > 0) {
        filesToRemove_.insert(path);
        return;
    }
    std::error_code ec;
    fs::remove(directory_ + "/" + path, ec);
}

std::string BufferManager::spillPath(uint64_t version) {
    if (!spillEnabled_) {
        return {};
    }
    std::lock_guard lock(spillMutex_);
    if (spillDirectory_.empty()) {
        // F-18, D-20, G-14: an unpredictable 0700 directory of this process (mkdtemp), held with flock; first,
        // the ones dead processes of this user left behind.
        auto root = spillRoot_.empty() ? temporaryRoot() : spillRoot_;
        removeStaleSpillDirectories(root);
        spillDirectory_ = makePrivateDirectory(root, SPILL_DIRECTORY_PREFIX);
        spillLock_ = std::make_unique<PrivateDirectoryLock>(spillDirectory_);
        spillDirectoryIsTemporary_ = true;
    } else if (!spillDirectoryIsTemporary_) {
        fs::create_directories(spillDirectory_);
    }
    return spillDirectory_ + "/c" + std::to_string(version);
}

void BufferManager::removeStaleSpillDirectories(const std::string& root) {
    static std::mutex mutex;
    static std::set<std::string> done; // once per directory and process
    std::lock_guard lock(mutex);
    if (done.insert(root).second) {
        removeStaleDirectories(root, SPILL_DIRECTORY_PREFIX);
    }
}

bool BufferManager::tryReserveSpill(uint64_t bytes) {
    auto limit = spillLimit_.load();
    auto now = spillDiskBytes_ += bytes;
    if (limit > 0 && now > limit) {
        spillDiskBytes_ -= bytes;
        spillsDeclined_++;
        return false;
    }
    return true;
}

} // namespace creekdb::storage
