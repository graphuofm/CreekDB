#pragma once

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

// Host <-> GPU copies (GM-02): pinned staging buffers, asynchronous DMA on a stream of its own and
// double buffering. An upload returns as soon as its last block is on its way: the disk read or
// memcpy of the next block overlaps the DMA of the previous one, and the caller can go on issuing
// GPU work, which is ordered after the copy by an event (never a host wait).
namespace creekdb::storage {

struct TransferStats {
    uint64_t uploadBytes = 0;
    uint64_t downloadBytes = 0;
    uint64_t directBytes = 0;   // read through cuFile
    uint64_t dmaMicros = 0;     // time the copies took on the GPU's copy engine
    uint64_t blockedMicros = 0; // of it, time a host thread waited for a copy
    // Share of the DMA time the host was free to do other work: 1 - blocked / dma.
    double overlap() const;
};

class TransferEngine {
public:
    static TransferEngine& instance();

    // dst: device memory allocated on gpu::stream(). src may be freed on return. Later work on
    // gpu::stream() runs after the copy.
    void upload(const void* src, size_t bytes, void* dst);
    // The same, reading the bytes straight from a file: into the pinned buffers, or, with direct
    // storage on (GM-10), with cuFile from the drive to GPU memory. Blocks until then in that case.
    void uploadFromFile(const std::string& path, uint64_t position, size_t bytes, void* dst);
    // GM-10: whether uploadFromFile goes through cuFile. Where the driver or the file system lack
    // GPUDirect Storage, cuFile's compatibility mode reads through host buffers.
    void setDirectStorage(bool enabled) { directStorage_ = enabled; }
    bool directStorage() const { return directStorage_; }
    // "off", "compatibility" (cuFile without GPUDirect) or "active".
    std::string directStorageStatus() const;
    // Blocks until `bytes` at dst are valid: earlier work on gpu::stream() is finished first.
    void download(const void* src, size_t bytes, void* dst);
    TransferStats stats();

private:
    TransferEngine();
    ~TransferEngine();
    struct Slot {
        char* staging = nullptr;
        cudaEvent_t started = nullptr;
        cudaEvent_t finished = nullptr;
        bool inFlight = false;
    };
    bool prepare();
    // Waits for the slot's copy (counted as blocked) and accounts its DMA time.
    void settle(Slot& slot);
    void orderAfterStream();
    void orderStreamAfter(Slot& slot);
    template<typename Fill>
    void uploadBlocks(size_t bytes, void* dst, Fill&& fill);

    static constexpr size_t BLOCK_BYTES = size_t{16} << 20;
    std::mutex mutex_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t streamEvent_ = nullptr; // marks gpu::stream() for this engine's stream
    Slot slots_[2];
    int next_ = 0;
    std::once_flag prepared_;
    bool ready_ = false;
    std::atomic<bool> directStorage_{false};
    TransferStats stats_;
    double dmaMs_ = 0;
    double blockedMs_ = 0;
};

} // namespace creekdb::storage
