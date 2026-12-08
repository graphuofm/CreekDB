#pragma once

// EE-05: host <-> device copies. Host buffers come from a pool of pinned memory (pageable once the
// pool is full), copies run on their own CUDA stream with the copy engines, ordered after the
// compute work they depend on through events, so the next kernels start without waiting for them.

#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_runtime_api.h>

namespace creekdb::processor {

struct TransferStats {
    uint64_t copies = 0;
    uint64_t bytesToHost = 0;
    uint64_t bytesToDevice = 0;
    uint64_t pinnedBytes = 0;   // of those, through pinned buffers
    double inFlightMs = 0;      // issued until found complete, summed over copies
    double blockedMs = 0;       // the engine actually waited for a copy
    // Share of the time copies were in flight during which the engine kept computing.
    double overlap() const { return inFlightMs > 0 ? 1.0 - std::min(blockedMs / inFlightMs, 1.0) : 0.0; }
};
TransferStats transferStats();
void resetTransferStats();

// A host buffer, pinned while the pool has room.
class HostBuffer {
public:
    HostBuffer() = default;
    explicit HostBuffer(size_t bytes);
    ~HostBuffer();
    HostBuffer(HostBuffer&& other) noexcept;
    HostBuffer& operator=(HostBuffer&& other) noexcept;
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    bool pinned() const { return pinnedClass_ >= 0; }

private:
    uint8_t* data_ = nullptr;
    size_t size_ = 0;
    int pinnedClass_ = -1;
};

// A copy in flight. Completion is known from an event; whatever the copy reads or writes must stay
// alive until wait() has returned (the destructor waits too).
class AsyncCopy {
public:
    AsyncCopy() = default;
    AsyncCopy(void* destination, const void* source, size_t bytes, cudaMemcpyKind kind, bool pinned);
    ~AsyncCopy();
    AsyncCopy(AsyncCopy&& other) noexcept;
    AsyncCopy& operator=(AsyncCopy&& other) noexcept;
    AsyncCopy(const AsyncCopy&) = delete;
    AsyncCopy& operator=(const AsyncCopy&) = delete;

    bool valid() const { return event_ != nullptr; }
    bool done() const;
    void wait();

private:
    cudaEvent_t event_ = nullptr;
    double issuedMs_ = 0;
};

// The stream copies run on.
cudaStream_t copyStream();

// Blocking device -> host copy of a contiguous range through a pinned staging buffer when it is big
// enough for that to pay.
void copyToHost(void* destination, const void* source, size_t bytes);

} // namespace creekdb::processor
