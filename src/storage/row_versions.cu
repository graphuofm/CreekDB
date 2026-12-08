#include "storage/row_versions.h"

#include <stdexcept>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/merge.h>
#include <thrust/remove.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>
#include <thrust/unique.h>

#include <cudf/column/column_factories.hpp>
#include <rmm/exec_policy.hpp>

#include "common/gpu.h"
#include "storage/buffer_manager.h"

namespace creekdb::storage {

namespace {

using cudf::size_type;

constexpr int BLOCK = 256;

int gridFor(int64_t n) {
    return static_cast<int>((n + BLOCK - 1) / BLOCK);
}

std::atomic<uint64_t> versionBytes{0};

__global__ void markKernel(const int64_t* offsets, size_type n, int32_t version, int32_t* deleted) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        deleted[offsets[i]] = version;
    }
}

__global__ void undoKernel(int32_t* deleted, size_type n, int32_t keep) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n && deleted[i] > keep) {
        deleted[i] = 0;
    }
}

__global__ void visibleKernel(const int32_t* deleted, size_type n, int32_t visible, bool* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = deleted[i] == 0 || deleted[i] > visible;
    }
}

__global__ void fromLiveKernel(const bool* live, size_type n, int32_t* deleted) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        deleted[i] = live[i] ? 0 : 1;
    }
}

// Sparse form: offsets recorded with a version the snapshot sees are not visible.
__global__ void sparseHideKernel(const int32_t* offsets, const int32_t* versions, size_type count,
    size_type numOffsets, int32_t visible, bool* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count && offsets[i] < numOffsets && versions[i] <= visible) {
        out[offsets[i]] = false;
    }
}

// Sparse form: a taken-back mark becomes NEVER, which no snapshot sees.
__global__ void sparseUndoKernel(int32_t* versions, size_type n, int32_t keep) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n && versions[i] > keep) {
        versions[i] = RowVersions::NEVER;
    }
}

// Pairs into the dense form; NEVER pairs leave their offset alive (0).
__global__ void scatterPairsKernel(const int32_t* offsets, const int32_t* versions, size_type n, int32_t* deleted) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n && versions[i] != RowVersions::NEVER) {
        deleted[offsets[i]] = versions[i];
    }
}

auto policy() {
    return rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource());
}

} // namespace

uint64_t rowVersionBytes() {
    return versionBytes;
}

RowVersions::RowVersions(size_type capacity, BufferManager* cache)
    : capacity_(capacity), deleted_(0, gpu::stream(), gpu::memoryResource()),
      offsets_(0, gpu::stream(), gpu::memoryResource()), versions_(0, gpu::stream(), gpu::memoryResource()),
      cache_(cache) {}

RowVersions::~RowVersions() {
    for (auto& r : retired_) {
        for (auto event : r.events) {
            cudaEventSynchronize(event);
            cudaEventDestroy(event);
        }
    }
    retired_.clear();
    if (writeEvent_) {
        cudaEventDestroy(writeEvent_);
    }
    for (auto& [thread, event] : readEvents_) {
        cudaEventDestroy(event);
    }
    versionBytes -= accounted_;
    if (cache_) {
        cache_->rowVersionsRemoved(accounted_);
    }
}

uint64_t RowVersions::bytes() const {
    std::lock_guard lock(mutex_);
    return (deleted_.size() + offsets_.size() + versions_.size()) * sizeof(int32_t);
}

bool RowVersions::dense() const {
    std::lock_guard lock(mutex_);
    return dense_;
}

// With mutex_ held: brings the process total and the cache to the bytes published now. Retired
// buffers are not counted: at most the previous generation, gone once its readers are done.
void RowVersions::account() const {
    const uint64_t now = (deleted_.size() + offsets_.size() + versions_.size()) * sizeof(int32_t);
    if (now > accounted_) {
        versionBytes += now - accounted_;
        if (cache_) {
            cache_->rowVersionsAdded(now - accounted_);
        }
    } else if (now < accounted_) {
        versionBytes -= accounted_ - now;
        if (cache_) {
            cache_->rowVersionsRemoved(accounted_ - now);
        }
    }
    accounted_ = now;
}

void RowVersions::wroteLocked() {
    if (!writeEvent_) {
        GG_CUDA_CHECK(cudaEventCreateWithFlags(&writeEvent_, cudaEventDisableTiming));
    }
    GG_CUDA_CHECK(cudaEventRecord(writeEvent_, gpu::stream().get()));
}

void RowVersions::noteReadLocked() const {
    if (readEvents_.size() >= 32) { // threads come and go: drop the events whose reads are done
        for (auto it = readEvents_.begin(); it != readEvents_.end();) {
            if (cudaEventQuery(it->second) == cudaSuccess) {
                cudaEventDestroy(it->second);
                it = readEvents_.erase(it);
            } else {
                ++it;
            }
        }
    }
    auto& event = readEvents_[std::this_thread::get_id()];
    if (!event) {
        GG_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    GG_CUDA_CHECK(cudaEventRecord(event, gpu::stream().get()));
}

// With mutex_ held: `buffers` are no longer published; they go once every reader that may still read
// them and the writer's own work on them are done. The reader events move to the retired entry.
void RowVersions::retireLocked(std::vector<rmm::device_uvector<int32_t>> buffers) noexcept {
    bool any = false;
    for (const auto& b : buffers) {
        any = any || !b.is_empty();
    }
    if (!any) {
        return;
    }
    cudaEvent_t mine = nullptr;
    if (cudaEventCreateWithFlags(&mine, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventRecord(mine, gpu::stream().get()) != cudaSuccess) {
        // No event to poll (the buffers are already replaced): wait here instead, then free.
        (void)cudaGetLastError();
        if (mine) {
            cudaEventDestroy(mine);
        }
        for (auto& [thread, event] : readEvents_) {
            cudaEventSynchronize(event);
        }
        cudaStreamSynchronize(gpu::stream().get());
        return;
    }
    Retired r;
    r.buffers = std::move(buffers);
    r.events.push_back(mine);
    for (auto& [thread, event] : readEvents_) {
        r.events.push_back(event);
    }
    readEvents_.clear();
    retired_.push_back(std::move(r));
}

// With mutex_ held: frees the retired buffers whose events have all completed. Never waits, never throws.
void RowVersions::collectLocked() const noexcept {
    for (auto it = retired_.begin(); it != retired_.end();) {
        bool done = true;
        for (auto event : it->events) {
            if (cudaEventQuery(event) != cudaSuccess) {
                done = false;
                break;
            }
        }
        if (done) {
            for (auto event : it->events) {
                cudaEventDestroy(event);
            }
            it = retired_.erase(it);
        } else {
            ++it;
        }
    }
}

// With mutex_ held: the dense form from (offset, version) pairs (NEVER pairs skipped, later pairs of
// an offset win); the sparse form goes, after the readers that may still read it.
void RowVersions::makeDenseLocked(const int32_t* offsets, const int32_t* versions, size_type count) {
    rmm::device_uvector<int32_t> dense(static_cast<size_t>(capacity_), gpu::stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemsetAsync(dense.data(), 0, dense.size() * sizeof(int32_t), gpu::stream().get()));
    if (count > 0) {
        scatterPairsKernel<<<gridFor(count), BLOCK, 0, gpu::stream().get()>>>(offsets, versions, count, dense.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    std::vector<rmm::device_uvector<int32_t>> old;
    old.push_back(std::move(offsets_));
    old.push_back(std::move(versions_));
    offsets_ = rmm::device_uvector<int32_t>(0, gpu::stream(), gpu::memoryResource());
    versions_ = rmm::device_uvector<int32_t>(0, gpu::stream(), gpu::memoryResource());
    deleted_ = std::move(dense);
    dense_ = true;
    retireLocked(std::move(old));
}

void RowVersions::initFromLive(const cudf::column_view& live) {
    std::lock_guard lock(mutex_);
    const bool* flags = live.head<bool>() + live.offset();
    const size_type n = live.size();
    const auto dead = static_cast<size_type>(
        thrust::count(policy(), flags, flags + n, false));
    if (dead >= denseFrom()) {
        makeDenseLocked(nullptr, nullptr, 0);
        fromLiveKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(flags, n, deleted_.data());
        GG_CUDA_CHECK(cudaGetLastError());
    } else if (dead > 0) {
        rmm::device_uvector<int32_t> offs(static_cast<size_t>(dead), gpu::stream(), gpu::memoryResource());
        rmm::device_uvector<int32_t> vers(static_cast<size_t>(dead), gpu::stream(), gpu::memoryResource());
        thrust::copy_if(policy(), thrust::counting_iterator<int32_t>(0), thrust::counting_iterator<int32_t>(n), flags,
            offs.begin(), thrust::logical_not<bool>());
        thrust::fill(policy(), vers.begin(), vers.end(), 1);
        offsets_ = std::move(offs); // the record is new: nothing to retire
        versions_ = std::move(vers);
    }
    version_ = 1;
    wroteLocked();
    account();
}

int32_t RowVersions::mark(const cudf::column_view& offsets) {
    std::lock_guard lock(mutex_);
    collectLocked();
    if (version_.load() >= NEVER - 1) {
        throw std::overflow_error("Row versions of a segment are exhausted (2^31 deletes since its last checkpoint): "
                                  "run CHECKPOINT.");
    }
    auto version = ++version_;
    const size_type n = offsets.size();
    if (n == 0) {
        return version;
    }
    const int64_t* in = offsets.head<int64_t>() + offsets.offset();
    const auto had = static_cast<size_type>(offsets_.size());
    if (!dense_ && static_cast<int64_t>(had) + n >= denseFrom()) {
        // Straight to dense: no merged copy next to the dense array. Pairs are sorted unique, so the
        // scatter order does not matter; the new mark overwrites after them.
        makeDenseLocked(offsets_.data(), versions_.data(), had);
    }
    if (dense_) {
        markKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in, n, version, deleted_.data());
        GG_CUDA_CHECK(cudaGetLastError());
        wroteLocked();
        account();
        return version;
    }
    // Sparse: merge the new offsets into new arrays (the published ones are never changed in place
    // here); a new mark of a recorded offset replaces its version, as the dense form overwrites it,
    // and NEVER pairs (taken back) are dropped. A failed allocation leaves the record as it was.
    rmm::device_uvector<int32_t> fresh(static_cast<size_t>(n), gpu::stream(), gpu::memoryResource());
    thrust::transform(policy(), in, in + n, fresh.begin(),
        [] __device__(int64_t o) { return static_cast<int32_t>(o); });
    thrust::sort(policy(), fresh.begin(), fresh.end());
    const size_t total = static_cast<size_t>(had) + static_cast<size_t>(n);
    rmm::device_uvector<int32_t> offs(total, gpu::stream(), gpu::memoryResource());
    rmm::device_uvector<int32_t> vers(total, gpu::stream(), gpu::memoryResource());
    // Stable: of equal offsets the new one (first range) comes first, and unique keeps the first.
    thrust::merge_by_key(policy(), fresh.begin(), fresh.end(), offsets_.begin(), offsets_.end(),
        thrust::constant_iterator<int32_t>(version), versions_.begin(), offs.begin(), vers.begin());
    auto end = thrust::unique_by_key(policy(), offs.begin(), offs.end(), vers.begin());
    auto pairs = thrust::make_zip_iterator(thrust::make_tuple(offs.begin(), vers.begin()));
    auto kept = thrust::remove_if(policy(), pairs, pairs + (end.first - offs.begin()),
        [] __device__(thrust::tuple<int32_t, int32_t> p) { return thrust::get<1>(p) == RowVersions::NEVER; });
    const auto count = static_cast<size_t>(kept - pairs);
    offs.resize(count, gpu::stream());
    vers.resize(count, gpu::stream());
    offs.shrink_to_fit(gpu::stream());
    vers.shrink_to_fit(gpu::stream());
    wroteLocked();
    std::vector<rmm::device_uvector<int32_t>> old;
    old.push_back(std::move(offsets_));
    old.push_back(std::move(versions_));
    offsets_ = std::move(offs);
    versions_ = std::move(vers);
    retireLocked(std::move(old));
    account();
    return version;
}

void RowVersions::undo(int32_t keep) {
    // Allocates nothing, so a rollback after running out of memory cannot fail here.
    std::lock_guard lock(mutex_);
    collectLocked();
    // An earlier unchecked error of this thread is not this rollback's: only the launch's own counts.
    (void)cudaGetLastError();
    if (dense_) {
        auto n = static_cast<size_type>(deleted_.size());
        undoKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(deleted_.data(), n, keep);
    } else if (!versions_.is_empty()) {
        auto n = static_cast<size_type>(versions_.size());
        sparseUndoKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(versions_.data(), n, keep);
    } else {
        return;
    }
    GG_CUDA_CHECK(cudaGetLastError());
    wroteLocked();
}

std::unique_ptr<cudf::column> RowVersions::visibleMask(size_type numOffsets, int32_t visible) const {
    auto mask = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::BOOL8}, numOffsets,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    bool* out = mask->mutable_view().head<bool>();
    std::lock_guard lock(mutex_);
    collectLocked();
    if (writeEvent_) {
        GG_CUDA_CHECK(cudaStreamWaitEvent(gpu::stream().get(), writeEvent_, 0));
    }
    if (dense_) {
        visibleKernel<<<gridFor(numOffsets), BLOCK, 0, gpu::stream().get()>>>(deleted_.data(), numOffsets,
            visible, out);
        GG_CUDA_CHECK(cudaGetLastError());
        noteReadLocked();
        return mask;
    }
    if (numOffsets > 0) {
        GG_CUDA_CHECK(cudaMemsetAsync(out, 1, static_cast<size_t>(numOffsets), gpu::stream().get()));
    }
    const auto count = static_cast<size_type>(offsets_.size());
    if (count > 0) {
        sparseHideKernel<<<gridFor(count), BLOCK, 0, gpu::stream().get()>>>(offsets_.data(), versions_.data(),
            count, numOffsets, visible, out);
        GG_CUDA_CHECK(cudaGetLastError());
        noteReadLocked();
    }
    return mask;
}

} // namespace creekdb::storage
