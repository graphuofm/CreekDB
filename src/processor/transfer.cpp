#include "processor/transfer.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "common/gpu.h"

namespace creekdb::processor {

namespace {

double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Pinned blocks by power-of-two size class, kept for reuse; pinned memory is costly to allocate.
class PinnedPool {
public:
    static constexpr size_t MIN_BYTES = size_t{1} << 16;
    static constexpr size_t LIMIT = size_t{4} << 30;

    uint8_t* allocate(size_t bytes, int& sizeClass) {
        sizeClass = classOf(bytes);
        const size_t block = MIN_BYTES << sizeClass;
        std::lock_guard lock(mutex_);
        if (static_cast<size_t>(sizeClass) < free_.size() && !free_[static_cast<size_t>(sizeClass)].empty()) {
            auto* p = free_[static_cast<size_t>(sizeClass)].back();
            free_[static_cast<size_t>(sizeClass)].pop_back();
            return p;
        }
        if (total_ + block > LIMIT) {
            sizeClass = -1;
            return nullptr;
        }
        void* p = nullptr;
        if (cudaHostAlloc(&p, block, cudaHostAllocDefault) != cudaSuccess) {
            sizeClass = -1;
            return nullptr;
        }
        total_ += block;
        return static_cast<uint8_t*>(p);
    }

    void release(uint8_t* p, int sizeClass) {
        std::lock_guard lock(mutex_);
        if (static_cast<size_t>(sizeClass) >= free_.size()) {
            free_.resize(static_cast<size_t>(sizeClass) + 1);
        }
        free_[static_cast<size_t>(sizeClass)].push_back(p);
    }

private:
    static int classOf(size_t bytes) {
        int c = 0;
        while ((MIN_BYTES << c) < bytes) {
            c++;
        }
        return c;
    }
    std::mutex mutex_;
    std::vector<std::vector<uint8_t*>> free_;
    size_t total_ = 0;
};

PinnedPool& pinnedPool() {
    static auto* pool = new PinnedPool(); // lives as long as the process, as the GPU context
    return *pool;
}

std::mutex statsMutex;
TransferStats stats;

} // namespace

TransferStats transferStats() {
    std::lock_guard lock(statsMutex);
    return stats;
}

void resetTransferStats() {
    std::lock_guard lock(statsMutex);
    stats = TransferStats{};
}

HostBuffer::HostBuffer(size_t bytes) : size_(bytes) {
    if (bytes == 0) {
        return;
    }
    data_ = pinnedPool().allocate(bytes, pinnedClass_);
    if (!data_) {
        pinnedClass_ = -1;
        data_ = new uint8_t[bytes];
    }
}

HostBuffer::~HostBuffer() {
    if (!data_) {
        return;
    }
    if (pinnedClass_ >= 0) {
        pinnedPool().release(data_, pinnedClass_);
    } else {
        delete[] data_;
    }
}

HostBuffer::HostBuffer(HostBuffer&& other) noexcept
    : data_(other.data_), size_(other.size_), pinnedClass_(other.pinnedClass_) {
    other.data_ = nullptr;
    other.size_ = 0;
}

HostBuffer& HostBuffer::operator=(HostBuffer&& other) noexcept {
    if (this != &other) {
        this->~HostBuffer();
        new (this) HostBuffer(std::move(other));
    }
    return *this;
}

cudaStream_t copyStream() {
    static std::mutex mutex;
    static std::map<int, cudaStream_t> streams; // one per device
    int device = 0;
    GG_CUDA_CHECK(cudaGetDevice(&device));
    std::lock_guard lock(mutex);
    auto& stream = streams[device];
    if (!stream) {
        // GPU-B5: non-blocking, so it never waits for (or holds up) work on the legacy default stream; what a
        // copy depends on is ordered by events (AsyncCopy), and readers wait for its event.
        GG_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    return stream;
}

AsyncCopy::AsyncCopy(void* destination, const void* source, size_t bytes, cudaMemcpyKind kind, bool pinned)
    : issuedMs_(nowMs()) {
    // The compute work so far produces what is copied: the copy starts after it, without blocking
    // whoever runs the next kernels.
    cudaEvent_t computed = nullptr;
    GG_CUDA_CHECK(cudaEventCreate(&computed));
    GG_CUDA_CHECK(cudaEventRecord(computed, gpu::stream().get()));
    GG_CUDA_CHECK(cudaStreamWaitEvent(copyStream(), computed, 0));
    GG_CUDA_CHECK(cudaEventDestroy(computed));
    GG_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, kind, copyStream()));
    GG_CUDA_CHECK(cudaEventCreate(&event_));
    GG_CUDA_CHECK(cudaEventRecord(event_, copyStream()));
    std::lock_guard lock(statsMutex);
    stats.copies++;
    (kind == cudaMemcpyDeviceToHost ? stats.bytesToHost : stats.bytesToDevice) += bytes;
    if (pinned) {
        stats.pinnedBytes += bytes;
    }
    auto& counters = gpu::transferCounters();
    (kind == cudaMemcpyDeviceToHost ? counters.toHost : counters.toDevice) += bytes;
}

AsyncCopy::~AsyncCopy() {
    if (event_) {
        try {
            wait();
        } catch (...) {
        }
    }
}

AsyncCopy::AsyncCopy(AsyncCopy&& other) noexcept : event_(other.event_), issuedMs_(other.issuedMs_) {
    other.event_ = nullptr;
}

AsyncCopy& AsyncCopy::operator=(AsyncCopy&& other) noexcept {
    if (this != &other) {
        this->~AsyncCopy();
        new (this) AsyncCopy(std::move(other));
    }
    return *this;
}

bool AsyncCopy::done() const {
    if (!event_) {
        return true;
    }
    return cudaEventQuery(event_) != cudaErrorNotReady;
}

void AsyncCopy::wait() {
    if (!event_) {
        return;
    }
    auto event = event_;
    event_ = nullptr;
    const double waitStart = nowMs();
    const bool alreadyDone = cudaEventQuery(event) == cudaSuccess;
    if (!alreadyDone) {
        auto error = cudaEventSynchronize(event);
        cudaEventDestroy(event);
        if (error != cudaSuccess) {
            gpu::throwCudaError(error, "copy to or from the device", __FILE__, __LINE__);
        }
    } else {
        cudaEventDestroy(event);
    }
    const double end = nowMs();
    std::lock_guard lock(statsMutex);
    stats.inFlightMs += end - issuedMs_;
    if (!alreadyDone) {
        stats.blockedMs += end - waitStart;
    }
}

void copyToHost(void* destination, const void* source, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    constexpr size_t PINNED_FROM = size_t{1} << 20;
    if (bytes < PINNED_FROM) {
        gpu::transferCounters().toHost += bytes;
        GG_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToHost, gpu::stream().get()));
        gpu::stream().sync();
        return;
    }
    HostBuffer staging(bytes);
    AsyncCopy copy(staging.data(), source, bytes, cudaMemcpyDeviceToHost, staging.pinned());
    copy.wait();
    std::memcpy(destination, staging.data(), bytes);
}

} // namespace creekdb::processor
