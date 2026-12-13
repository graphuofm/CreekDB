#include "storage/transfer.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <vector>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

double TransferStats::overlap() const {
    if (dmaMicros == 0) {
        return 0;
    }
    return 1.0 - std::min(1.0, static_cast<double>(blockedMicros) / static_cast<double>(dmaMicros));
}

TransferEngine& TransferEngine::instance() {
    static TransferEngine engine;
    return engine;
}

TransferEngine::TransferEngine() = default;

// Pinning the staging buffers takes tens of milliseconds: not before the first copy that needs them.
bool TransferEngine::prepare() {
    std::call_once(prepared_, [this] {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreate(&streamEvent_) != cudaSuccess) {
            return;
        }
        for (auto& s : slots_) {
            if (cudaMallocHost(reinterpret_cast<void**>(&s.staging), BLOCK_BYTES) != cudaSuccess ||
                cudaEventCreate(&s.started) != cudaSuccess || cudaEventCreate(&s.finished) != cudaSuccess) {
                return; // no pinned memory: plain copies on the main stream
            }
        }
        ready_ = true;
    });
    return ready_;
}

// The process is exiting: the CUDA context may be gone, so nothing is released here.
TransferEngine::~TransferEngine() = default;

void TransferEngine::settle(Slot& slot) {
    if (!slot.inFlight) {
        return;
    }
    double waitedMs = 0;
    if (cudaEventQuery(slot.finished) == cudaErrorNotReady) {
        auto start = std::chrono::steady_clock::now();
        GG_CUDA_CHECK(cudaEventSynchronize(slot.finished));
        waitedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    float ms = 0;
    if (cudaEventElapsedTime(&ms, slot.started, slot.finished) == cudaSuccess) {
        dmaMs_ += ms;
        // The wait may include earlier compute the copy is ordered after; only as much of it as
        // the copy itself took counts against the overlap.
        blockedMs_ += std::min<double>(waitedMs, ms);
    }
    stats_.dmaMicros = static_cast<uint64_t>(dmaMs_ * 1000);
    stats_.blockedMicros = static_cast<uint64_t>(blockedMs_ * 1000);
    slot.inFlight = false;
}

// This engine's next copies wait for everything issued on gpu::stream() so far (destination
// buffers are allocated there, source data computed there).
void TransferEngine::orderAfterStream() {
    GG_CUDA_CHECK(cudaEventRecord(streamEvent_, gpu::stream().get()));
    GG_CUDA_CHECK(cudaStreamWaitEvent(stream_, streamEvent_, 0));
}

void TransferEngine::orderStreamAfter(Slot& slot) {
    GG_CUDA_CHECK(cudaStreamWaitEvent(gpu::stream().get(), slot.finished, 0));
}

template<typename Fill>
void TransferEngine::uploadBlocks(size_t bytes, void* dst, Fill&& fill) {
    orderAfterStream();
    size_t done = 0;
    Slot* last = nullptr;
    while (done < bytes) {
        auto& slot = slots_[next_];
        next_ = 1 - next_;
        settle(slot);
        auto take = std::min(bytes - done, BLOCK_BYTES);
        try {
            fill(slot.staging, done, take);
        } catch (...) {
            // Earlier blocks may still be copying into dst: work the caller issues next on
            // gpu::stream() (freeing dst) must wait for them.
            if (last) {
                orderStreamAfter(*last);
            }
            throw;
        }
        GG_CUDA_CHECK(cudaEventRecord(slot.started, stream_));
        GG_CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(dst) + done, slot.staging, take,
            cudaMemcpyHostToDevice, stream_));
        GG_CUDA_CHECK(cudaEventRecord(slot.finished, stream_));
        slot.inFlight = true;
        done += take;
        last = &slot;
    }
    if (last) {
        orderStreamAfter(*last);
    }
    stats_.uploadBytes += bytes;
}

void TransferEngine::upload(const void* src, size_t bytes, void* dst) {
    if (bytes == 0) {
        return;
    }
    if (!prepare()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, gpu::stream().get()));
        gpu::stream().sync();
        return;
    }
    std::lock_guard lock(mutex_);
    uploadBlocks(bytes, dst, [&](char* staging, size_t offset, size_t take) {
        std::memcpy(staging, static_cast<const char*>(src) + offset, take);
    });
}

// cuFile is no longer used: with direct storage on, files are read the way cuFile's compatibility
// mode did, with pread into pinned buffers and DMA from there (the pipeline below).
std::string TransferEngine::directStorageStatus() const {
    return directStorage_ ? "compatibility" : "off";
}

void TransferEngine::uploadFromFile(const std::string& path, uint64_t position, size_t bytes, void* dst) {
    if (bytes == 0) {
        return;
    }
    const bool direct = directStorage_;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw StorageException("Cannot open " + path + ": " + std::strerror(errno));
    }
    struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } closer{fd};
    auto readInto = [&](char* out, size_t offset, size_t take) {
        auto at = static_cast<off_t>(position + offset);
        while (take > 0) {
            auto n = ::pread(fd, out, take, at);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                if (direct && n == 0) {
                    throw StorageException("Cannot read " + path + ": unexpected end of file.");
                }
                throw StorageException(std::string("Cannot read a file: ") +
                                       (n == 0 ? "unexpected end of file" : std::strerror(errno)));
            }
            out += n;
            at += n;
            take -= static_cast<size_t>(n);
        }
    };
    if (!prepare()) {
        std::vector<char> host(bytes);
        readInto(host.data(), 0, bytes);
        GG_CUDA_CHECK(cudaMemcpyAsync(dst, host.data(), bytes, cudaMemcpyHostToDevice, gpu::stream().get()));
        gpu::stream().sync();
    } else {
        std::lock_guard lock(mutex_);
        uploadBlocks(bytes, dst, readInto);
    }
    if (direct) {
        std::lock_guard lock(mutex_);
        stats_.directBytes += bytes;
    }
}

void TransferEngine::download(const void* src, size_t bytes, void* dst) {
    if (bytes == 0) {
        return;
    }
    if (!prepare()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, gpu::stream().get()));
        gpu::stream().sync();
        return;
    }
    std::lock_guard lock(mutex_);
    orderAfterStream();
    // Blocks alternate between the two buffers: the DMA of one overlaps the memcpy of the other.
    size_t posted = 0, copied = 0;
    Slot* first = &slots_[0];
    Slot* second = &slots_[1];
    settle(*first);
    settle(*second);
    size_t firstBytes = 0, secondBytes = 0;
    auto post = [&](Slot& slot, size_t& slotBytes) {
        slotBytes = std::min(bytes - posted, BLOCK_BYTES);
        if (slotBytes == 0) {
            return;
        }
        GG_CUDA_CHECK(cudaEventRecord(slot.started, stream_));
        GG_CUDA_CHECK(cudaMemcpyAsync(slot.staging, static_cast<const char*>(src) + posted, slotBytes,
            cudaMemcpyDeviceToHost, stream_));
        GG_CUDA_CHECK(cudaEventRecord(slot.finished, stream_));
        slot.inFlight = true;
        posted += slotBytes;
    };
    post(*first, firstBytes);
    post(*second, secondBytes);
    while (copied < bytes) {
        settle(*first);
        std::memcpy(static_cast<char*>(dst) + copied, first->staging, firstBytes);
        copied += firstBytes;
        post(*first, firstBytes);
        std::swap(first, second);
        std::swap(firstBytes, secondBytes);
    }
    stats_.downloadBytes += bytes;
}

TransferStats TransferEngine::stats() {
    std::lock_guard lock(mutex_);
    if (ready_) {
        for (auto& s : slots_) {
            // Not counted as blocked: this is reporting, not the data path.
            auto blocked = blockedMs_;
            settle(s);
            blockedMs_ = blocked;
            stats_.blockedMicros = static_cast<uint64_t>(blockedMs_ * 1000);
        }
    }
    return stats_;
}

} // namespace creekdb::storage
