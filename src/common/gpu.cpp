#include "common/gpu.h"
#include <dlfcn.h>
#include <execinfo.h>
#include <sys/syscall.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <set>
#include <string>
#include <unordered_map>

#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/aligned.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/failure_callback_resource_adaptor.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <unistd.h>

#include "common/log.h"
#include "common/thread_name.h"
#include "creekdb/exception.h"

namespace creekdb::gpu {

// OPS-06: per-statement device memory accounts (gpu.h, QueryMemoryAccount). Allocations made under an
// account are remembered until they are freed, whichever thread frees them.
struct QuotaTracking {
    static inline thread_local std::shared_ptr<QueryMemoryAccount> current;
    // Only allocations of statements with a quota are in the map (GPU-B7: accounts without one track nothing).
    static inline std::mutex mutex;
    static inline std::unordered_map<void*, std::pair<std::shared_ptr<QueryMemoryAccount>, std::size_t>> live;
    static inline std::atomic<std::size_t> count{0};

    // Before an allocation of `size` bytes: the account charged (null: none), or QuotaExceededError.
    static QueryMemoryAccount* charge(std::size_t size) {
        auto* a = current.get();
        if (!a || !a->limited()) {
            return nullptr;
        }
        const auto used = a->used_.fetch_add(size) + size;
        if (used > a->quota_) {
            a->used_ -= size;
            throw QuotaExceededError("The query needs more device memory than its quota: " + std::to_string(size) +
                                     " more bytes with " + std::to_string(used - size) +
                                     " in use, and query_memory_quota is " + std::to_string(a->quota_) + " bytes.");
        }
        auto peak = a->peak_.load(std::memory_order_relaxed);
        while (used > peak && !a->peak_.compare_exchange_weak(peak, used)) {
        }
        return a;
    }
    static void undo(QueryMemoryAccount* a, std::size_t size) {
        if (a) {
            a->used_ -= size;
        }
    }
    static void track(void* p, std::size_t size) {
        std::lock_guard lock(mutex);
        live[p] = {current, size};
        count++;
    }
    // Before the memory goes back: right after, another thread may get the same address.
    static void release(void* p) noexcept {
        if (count.load(std::memory_order_relaxed) == 0) {
            return;
        }
        std::lock_guard lock(mutex);
        auto it = live.find(p);
        if (it != live.end()) {
            it->second.first->used_ -= it->second.second;
            live.erase(it);
            count--;
        }
    }
    // GPU-B7, after a device allocation of this thread returned with `allocated` bytes allocated in the process.
    static void noteHigh(std::size_t allocated) {
        auto* a = current.get();
        if (!a) {
            return;
        }
        auto high = a->high_.load(std::memory_order_relaxed);
        while (allocated > high && !a->high_.compare_exchange_weak(high, allocated, std::memory_order_relaxed)) {
        }
    }
    static void noteFailure(std::size_t bytes) {
        auto* a = current.get();
        if (!a) {
            return;
        }
        auto failed = a->failed_.load(std::memory_order_relaxed);
        while (bytes > failed && !a->failed_.compare_exchange_weak(failed, bytes, std::memory_order_relaxed)) {
        }
    }
};

QueryMemoryScope::QueryMemoryScope(std::shared_ptr<QueryMemoryAccount> account)
    : previous_(std::move(QuotaTracking::current)) {
    QuotaTracking::current = std::move(account);
}

QueryMemoryScope::~QueryMemoryScope() {
    QuotaTracking::current = std::move(previous_);
}

std::shared_ptr<QueryMemoryAccount> currentQueryMemoryAccount() {
    return QuotaTracking::current;
}

namespace {
std::once_flag initFlag;
std::atomic<bool> initialized{false};
int deviceIndex = 0;
std::atomic<uint64_t> limitBytes{0};
cudaMemPool_t poolHandle = nullptr;
std::atomic<bool> lost{false};
std::mutex lostMutex;
std::string lostReason;
TransferCounters transfers;

std::atomic<int64_t> injectedAllocationFailures{0};
std::atomic<int64_t> injectedAllocationSkip{0};

void maybeFailAllocation(std::size_t bytes) {
    if (injectedAllocationFailures.load(std::memory_order_relaxed) == 0) {
        return;
    }
    if (injectedAllocationSkip.fetch_sub(1) > 0) {
        return;
    }
    injectedAllocationSkip.store(0);
    if (injectedAllocationFailures.fetch_sub(1) > 0) {
        throw rmm::out_of_memory("injected allocation failure of " + std::to_string(bytes) + " bytes");
    }
    injectedAllocationFailures.store(0);
}

// TS-G06: on top of everything, so an injected failure reaches the engine: what the query sees when the
// device is full and the host overflow too.
class FaultInjectingResource {
public:
    using Upstream = cuda::mr::any_resource<cuda::mr::device_accessible>;
    explicit FaultInjectingResource(Upstream upstream) : upstream_(std::make_shared<Upstream>(std::move(upstream))) {}
    void* allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
        maybeFailAllocation(bytes);
        return upstream_->allocate(stream, bytes, alignment);
    }
    void deallocate(cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
        upstream_->deallocate(stream, ptr, bytes, alignment);
    }
    void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
        maybeFailAllocation(bytes);
        return upstream_->allocate_sync(bytes, alignment);
    }
    void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
        upstream_->deallocate_sync(ptr, bytes, alignment);
    }
    bool operator==(const FaultInjectingResource& other) const noexcept { return upstream_ == other.upstream_; }
    bool operator!=(const FaultInjectingResource& other) const noexcept { return upstream_ != other.upstream_; }
    friend void get_property(const FaultInjectingResource&, cuda::mr::device_accessible) noexcept {}

private:
    std::shared_ptr<Upstream> upstream_;
};

// The device limit. Unlike rmm's adaptor it can change: a process has one device pool, and a later Database can
// ask for another limit (see initialize).
class LimitResource {
public:
    using Upstream = cuda::mr::any_resource<cuda::mr::device_accessible>;
    explicit LimitResource(Upstream upstream) : upstream_(std::make_shared<Upstream>(std::move(upstream))) {}
    void* allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
        return counted(bytes, alignment, [&] { return upstream_->allocate(stream, bytes, alignment); });
    }
    void deallocate(cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
        QuotaTracking::release(ptr);
        upstream_->deallocate(stream, ptr, bytes, alignment);
        allocated_ -= rmm::align_up(bytes, alignment);
    }
    void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
        return counted(bytes, alignment, [&] { return upstream_->allocate_sync(bytes, alignment); });
    }
    void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
        QuotaTracking::release(ptr);
        upstream_->deallocate_sync(ptr, bytes, alignment);
        allocated_ -= rmm::align_up(bytes, alignment);
    }
    bool operator==(const LimitResource& other) const noexcept { return upstream_ == other.upstream_; }
    bool operator!=(const LimitResource& other) const noexcept { return upstream_ != other.upstream_; }
    friend void get_property(const LimitResource&, cuda::mr::device_accessible) noexcept {}

private:
    // The statement's quota first (OPS-06: past it nothing else helps), then the device limit.
    template <typename Allocate>
    void* counted(std::size_t bytes, std::size_t alignment, Allocate allocate) {
        const auto aligned = rmm::align_up(bytes, alignment);
        auto* account = QuotaTracking::charge(aligned);
        std::size_t size = 0;
        void* p = nullptr;
        try {
            size = reserve(bytes, alignment);
            p = allocate();
        } catch (...) {
            allocated_ -= size;
            QuotaTracking::undo(account, aligned);
            QuotaTracking::noteFailure(aligned);
            throw;
        }
        QuotaTracking::noteHigh(allocated_.load(std::memory_order_relaxed));
        if (account) {
            QuotaTracking::track(p, aligned);
        }
        return p;
    }
    std::size_t reserve(std::size_t bytes, std::size_t alignment) {
        const auto size = rmm::align_up(bytes, alignment);
        if (allocated_.fetch_add(size) + size > limitBytes.load(std::memory_order_relaxed)) {
            allocated_ -= size;
            throw rmm::out_of_memory("the device limit");
        }
        return size;
    }
    std::shared_ptr<Upstream> upstream_;
public:
    static std::size_t allocatedBytes() { return allocated_.load(std::memory_order_relaxed); }

private:
    // Shared with the copies an any_resource makes.
    static inline std::atomic<std::size_t> allocated_{0};
};

} // namespace

QueryMemoryAccount::QueryMemoryAccount(uint64_t quota) : quota_(quota) {
    base_ = LimitResource::allocatedBytes();
    high_ = base_;
}

uint64_t QueryMemoryAccount::footprint() const {
    const auto high = high_.load(std::memory_order_relaxed);
    return std::max<uint64_t>(peak(), high > base_ ? high - base_ : 0);
}

namespace {

std::mutex failureMutex;
std::function<bool(size_t)> failureHandler;
// While the handler evicts, allocations stay on the device or fail: an eviction that gives up is cheaper
// than one that compresses over the bus to free device memory.
thread_local bool deviceOnly = false;
// Runs at most a few rounds: each must have freed something, and the limit stays exceeded only
// when the rest of the memory is in use by queries.
bool onAllocationFailure(std::size_t bytes, void*) {
    std::function<bool(size_t)> handler;
    {
        std::lock_guard lock(failureMutex);
        handler = failureHandler;
    }
    if (!handler) {
        return false;
    }
    DeviceOnlyScope scope;
    return handler(bytes);
}

// The host side, also used directly for what is placed on the host from the start.
struct HostOverflowState {
    // Small requests come from a pool: pinning and unpinning take system calls.
    static constexpr std::size_t POOLED_BELOW = std::size_t{1} << 20;
    std::mutex mutex;
    std::unordered_map<void*, bool> live; // the pointer, and whether it is from the pool
    std::atomic<int64_t> liveCount{0};
    std::atomic<uint64_t> bytes{0}, peak{0}, allocations{0}, limit{0};
    std::unique_ptr<rmm::mr::pool_memory_resource> pool;

    static HostOverflowState& instance() {
        static auto* state = new HostOverflowState; // outlives the device resource
        return *state;
    }
};

std::string mib(uint64_t bytes) {
    return std::to_string((bytes + (1 << 19)) >> 20) + " MiB";
}

uint64_t defaultOverflowLimit() {
    // As the host tier's default: a quarter of physical memory.
    return static_cast<uint64_t>(::sysconf(_SC_PHYS_PAGES)) * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE)) / 4;
}

void* hostAllocateImpl(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment, const char* what) {
    auto& s = HostOverflowState::instance();
    const auto limit = s.limit.load(std::memory_order_relaxed);
    const auto cap = limit ? limit : defaultOverflowLimit();
    const auto now = s.bytes.fetch_add(bytes) + bytes;
    if (now > cap) {
        s.bytes -= bytes;
        throw OutOfMemoryError(std::string("Out of memory: ") + what + " of " + mib(bytes) + " does not fit. The device limit of " +
                               mib(limitBytes.load()) + " is full and host memory holds " + mib(now - bytes) + " of its limit of " + mib(cap) +
                               ". Raise gpuMemoryLimit or hostMemoryLimit, or make the query's intermediate results smaller.");
    }
    auto peak = s.peak.load(std::memory_order_relaxed);
    while (now > peak && !s.peak.compare_exchange_weak(peak, now)) {
    }
    void* p = nullptr;
    bool pooled = false;
    try {
        if (bytes < HostOverflowState::POOLED_BELOW && alignment <= rmm::CUDA_ALLOCATION_ALIGNMENT) {
            std::unique_lock lock(s.mutex);
            if (!s.pool) {
                s.pool = std::make_unique<rmm::mr::pool_memory_resource>(cuda::mr::any_resource<cuda::mr::device_accessible>{rmm::mr::pinned_host_memory_resource{}},
                    std::size_t{1} << 22, std::size_t{1} << 28);
            }
            lock.unlock();
            try {
                p = s.pool->allocate(stream, bytes, alignment);
                pooled = true;
            } catch (const rmm::bad_alloc&) {
            }
        }
        if (!p) {
            p = rmm::mr::pinned_host_memory_resource{}.allocate_sync(std::max<std::size_t>(bytes, 1), alignment);
        }
    } catch (const std::bad_alloc&) {
        s.bytes -= bytes;
        throw OutOfMemoryError(std::string("Out of memory: ") + what + " of " + mib(bytes) + " does not fit. The device limit of " +
                               mib(limitBytes.load()) + " is full and the system cannot pin more host memory (" + mib(now - bytes) + " held).");
    }
    std::lock_guard lock(s.mutex);
    s.live.emplace(p, pooled);
    s.liveCount.fetch_add(1, std::memory_order_relaxed);
    s.allocations.fetch_add(1, std::memory_order_relaxed);
    return p;
}

bool hostDeallocateImpl(cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment) noexcept {
    auto& s = HostOverflowState::instance();
    if (s.liveCount.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    bool pooled = false;
    {
        std::lock_guard lock(s.mutex);
        auto it = s.live.find(ptr);
        if (it == s.live.end()) {
            return false;
        }
        pooled = it->second;
        s.live.erase(it);
    }
    s.liveCount.fetch_sub(1, std::memory_order_relaxed);
    s.bytes -= bytes;
    // Kernels may still read the block, on any thread's stream: whoever frees it need not be who read it (a cached
    // chunk evicted by another connection, a topology dropped by a writer). The device frees itself in order
    // (cudaFreeAsync); host memory does not. The pool orders reuse against the freeing thread's stream only and
    // hands the block to the next allocation at once (audit W-2: a 512 KiB block freed by another thread was
    // written by its new owner while the reader's kernel was still summing it), and unpinning under a kernel is an
    // illegal address. So every host free first waits for all the work queued on the device. Host frees are the
    // slow path already (the device is full, or the structure was placed on the host).
    cudaDeviceSynchronize();
    if (pooled) {
        s.pool->deallocate(stream, ptr, bytes, alignment);
    } else {
        rmm::mr::pinned_host_memory_resource{}.deallocate_sync(ptr, std::max<std::size_t>(bytes, 1), alignment);
    }
    return true;
}

// Device allocations that find no room under the limit, after eviction, come from pinned host memory, which the
// GPU's kernels read and write in place over the bus. The same kernels run, the answers are the same; only slower
// (see hostOverflow() in gpu.h). Costs nothing until the first overflow: a try block, and one atomic per free.
class HostOverflowResource {
public:
    using Upstream = cuda::mr::any_resource<cuda::mr::device_accessible>;
    explicit HostOverflowResource(Upstream upstream) : upstream_(std::make_shared<Upstream>(std::move(upstream))) {}
    void* allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
        try {
            return upstream_->allocate(stream, bytes, alignment);
        } catch (const rmm::bad_alloc&) {
            if (deviceOnly) {
                throw;
            }
        }
        return hostAllocateImpl(stream, bytes, alignment, "an allocation");
    }
    void deallocate(cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
        if (!hostDeallocateImpl(stream, ptr, bytes, alignment)) {
            upstream_->deallocate(stream, ptr, bytes, alignment);
        }
    }
    void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
        try {
            return upstream_->allocate_sync(bytes, alignment);
        } catch (const rmm::bad_alloc&) {
            if (deviceOnly) {
                throw;
            }
        }
        return hostAllocateImpl(cudf::get_default_stream(), bytes, alignment, "an allocation");
    }
    void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
        if (!hostDeallocateImpl(cudf::get_default_stream(), ptr, bytes, alignment)) {
            upstream_->deallocate_sync(ptr, bytes, alignment);
        }
    }
    bool operator==(const HostOverflowResource& other) const noexcept { return upstream_ == other.upstream_; }
    bool operator!=(const HostOverflowResource& other) const noexcept { return upstream_ != other.upstream_; }
    friend void get_property(const HostOverflowResource&, cuda::mr::device_accessible) noexcept {}

private:
    std::shared_ptr<Upstream> upstream_;
};

// What is placed on the host from the start (see hostResource() in gpu.h).
class HostPlacedResource {
public:
    void* allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
        return hostAllocateImpl(stream, bytes, alignment, "a host placement");
    }
    void deallocate(cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
        hostDeallocateImpl(stream, ptr, bytes, alignment);
    }
    void* allocate_sync(std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) {
        return hostAllocateImpl(cudf::get_default_stream(), bytes, alignment, "a host placement");
    }
    void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept {
        hostDeallocateImpl(cudf::get_default_stream(), ptr, bytes, alignment);
    }
    bool operator==(const HostPlacedResource&) const noexcept { return true; }
    bool operator!=(const HostPlacedResource&) const noexcept { return false; }
    friend void get_property(const HostPlacedResource&, cuda::mr::device_accessible) noexcept {}
};

std::atomic<int> injectedSkip{0};
} // namespace

std::atomic<int> injectedErrors{0};

void injectAllocationFailures(int64_t count, int64_t skip) {
    injectedAllocationSkip = skip;
    injectedAllocationFailures = count;
}

void injectCudaErrors(int count, int skip) {
    injectedSkip = skip;
    injectedErrors = count;
}

void injectedErrorCheck(const char* expression, const char* file, int line) {
    if (injectedErrors.load() == 0) {
        return;
    }
    if (injectedSkip.fetch_sub(1) > 0) {
        return;
    }
    if (injectedErrors.fetch_sub(1) > 0) {
        throwCudaError(cudaErrorLaunchFailure, expression, file, line);
    }
    injectedErrors = 0;
}

void setAllocationFailureHandler(std::function<bool(size_t)> handler) {
    std::lock_guard lock(failureMutex);
    failureHandler = std::move(handler);
}


TransferCounters& transferCounters() {
    return transfers;
}

bool contextLost() {
    return lost.load(std::memory_order_acquire);
}

std::string contextLostReason() {
    std::lock_guard lock(lostMutex);
    return lostReason;
}

bool checkContext() {
    if (contextLost()) {
        return true;
    }
    if (!initialized) {
        return false;
    }
    auto error = cudaGetLastError();
    if (error == cudaSuccess) {
        error = cudaDeviceSynchronize();
    }
    switch (error) {
    case cudaErrorIllegalAddress:
    case cudaErrorLaunchFailure:
    case cudaErrorLaunchTimeout:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorContextIsDestroyed:
    case cudaErrorDeviceUninitialized:
    case cudaErrorDevicesUnavailable:
    case cudaErrorECCUncorrectable:
    case cudaErrorAssert:
    case cudaErrorUnknown: {
        std::lock_guard lock(lostMutex);
        lostReason = std::string("The GPU context of this process was lost (") + cudaGetErrorName(error) +
                     "). Committed data is safe; open the database in a new process.";
        // Published before the neighbour report, which waits 200 ms: other threads (the CPU write path's merge
        // thread) stop issuing CUDA calls at once instead of failing on the dead context all that time. Whoever
        // asks for the reason waits for the lock and gets the complete text.
        lost.store(true, std::memory_order_release);
        if (const auto neighbours = gpuNeighbours(); !neighbours.empty()) {
            lostReason += " " + neighbours;
        }
        CREEKDB_LOG(Error, "gpu", lostReason);
        return true;
    }
    default: return false;
    }
}

} // namespace creekdb::gpu

namespace creekdb {
// creekdb/diagnostics.h
bool gpuContextLost() {
    return gpu::contextLost();
}
std::string gpuContextLostReason() {
    return gpu::contextLostReason();
}
} // namespace creekdb

namespace creekdb::gpu {

void injectContextLoss(bool isLost) {
    std::lock_guard lock(lostMutex);
    lostReason = isLost ? "The GPU context of this process was lost (injected by a test). Committed data is safe; "
                          "open the database in a new process."
                        : "";
    lost.store(isLost, std::memory_order_release);
}

void throwCudaError(cudaError_t error, const char* expression, const char* file, int line) {
    throw RuntimeException(std::string("CUDA error ") + cudaGetErrorName(error) + " (" +
                           cudaGetErrorString(error) + ") in " + expression + " at " + file +
                           ":" + std::to_string(line));
}

namespace {

std::atomic<uint64_t> parkedCount{0};
std::atomic<uint64_t> endedWithoutCleanupCount{0};
thread_local bool threadBound = false;

// The destructor below also runs when exit() is called on this thread (exit() runs the calling thread's
// thread_local destructors first). Then the process is leaving and the thread does not end on its own: nothing of
// the per-thread clean-up follows. Told apart by the call stack: a frame of exit() (glibc exports it; the address
// before the return address, because the call in exit() never returns and may be its last instruction).
bool insideExit() {
    void* frames[32];
    const int n = ::backtrace(frames, 32);
    for (int i = 0; i < n; i++) {
        Dl_info info{};
        if (::dladdr(static_cast<char*>(frames[i]) - 1, &info) != 0 && info.dli_sname != nullptr &&
            std::strcmp(info.dli_sname, "exit") == 0) {
            return true;
        }
    }
    return false;
}

// Runs when a thread that called bindThread() ends, before the CUDA runtime's own per-thread clean-up (destructors
// of thread_local objects come first). See drainThreadStream in gpu.h.
struct ThreadExitSync {
    ~ThreadExitSync() {
        if (static_cast<pid_t>(::syscall(SYS_gettid)) == ::getpid()) {
            // The main thread, i.e. the process is leaving main: drained when that is possible, never parked.
            if (initialized && !lost.load(std::memory_order_relaxed)) {
                (void)cudaStreamSynchronize(cudaStreamPerThread);
            }
            return;
        }
        if (drainThreadStream()) {
            return;
        }
        // The context is lost and this is a thread the engine does not own (a client's thread that ran statements).
        if (insideExit()) {
            return; // exit() on this thread: the process ends, the thread never runs the per-thread clean-up
        }
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            CREEKDB_LOG(Error, "gpu", "A thread that used the GPU ends after the GPU context was lost. It ends at once, "
                                   "without the CUDA runtime's per-thread clean-up (which would never finish) and "
                                   "without the thread_local destructors that were still to run; joining it "
                                   "returns. Restart the process.");
        }
        endThreadWithoutCleanup();
    }
};

} // namespace

void bindThread() {
    if (!threadBound && initialized) {
        GG_CUDA_CHECK(cudaSetDevice(deviceIndex));
        threadBound = true;
        thread_local ThreadExitSync exitSync;
        (void)&exitSync;
    }
}

bool drainThreadStream() {
    if (!initialized || !threadBound) {
        return true;
    }
    if (lost.load(std::memory_order_acquire)) {
        return false;
    }
    if (cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess) {
        return true;
    }
    try {
        return !checkContext(); // some other failure: nothing says the stream cannot drain
    } catch (...) {
        return false;
    }
}

void parkThread() {
    parkedCount++;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::hours(24));
    }
}

void endThreadWithoutCleanup() {
    endedWithoutCleanupCount++;
    // The thread's exit system call, not pthread_exit: nothing in user space runs after it (no destructor of a
    // thread_local object or of thread-specific data, so not the CUDA runtime's either). The kernel clears the
    // thread's id and wakes whoever waits in pthread_join, which then frees the stack as for any thread.
    ::syscall(SYS_exit, 0);
    for (;;) {
        ::pause();
    }
}

uint64_t threadsEndedWithoutCleanup() {
    return endedWithoutCleanupCount.load();
}

uint64_t parkedThreads() {
    return parkedCount.load();
}

int primaryDevice() {
    return deviceIndex;
}

int deviceCount() {
    int count = 0;
    GG_CUDA_CHECK(cudaGetDeviceCount(&count));
    return count;
}

void useDevice(int device) {
    static std::mutex mutex;
    static std::set<int> pooled;
    GG_CUDA_CHECK(cudaSetDevice(device));
    std::lock_guard lock(mutex);
    if (device != deviceIndex && pooled.insert(device).second) {
        rmm::mr::cuda_async_memory_resource pool{std::nullopt, limitBytes.load()};
        using AnyResource = cuda::mr::any_resource<cuda::mr::device_accessible>;
        rmm::mr::set_current_device_resource(
            AnyResource{rmm::mr::limiting_resource_adaptor{AnyResource{pool}, limitBytes.load()}});
    }
}

std::string noGpuMessage(cudaError_t error, const char* visibleDevices) {
    std::string cause;
    switch (error) {
    case cudaSuccess:
    case cudaErrorNoDevice:
        cause = visibleDevices != nullptr
                    ? "No CUDA device is visible with CUDA_VISIBLE_DEVICES=\"" + std::string(visibleDevices) + "\"."
                    : "No CUDA device was found on this machine.";
        break;
    case cudaErrorInsufficientDriver:
        cause = "The NVIDIA driver is missing or too old: CreekDB needs driver 525 or newer (CUDA 12). "
                "nvidia-smi prints the installed version; install or update the driver of your Linux distribution.";
        break;
    default:
        cause = std::string("CUDA cannot use the GPU: ") + cudaGetErrorName(error) + " (" +
                cudaGetErrorString(error) + ").";
    }
    return "No usable NVIDIA GPU. CreekDB runs on the GPU and has no CPU mode: it needs an NVIDIA GPU of "
           "architecture sm_" +
           std::to_string(CREEKDB_BUILD_MIN_SM) + " or newer with the NVIDIA driver. " + cause;
}

std::string unsupportedDeviceMessage(int device, const std::string& name, int major, int minor, int buildMinSm) {
    const int sm = major * 10 + minor;
    const std::string which = "GPU " + std::to_string(device) + " (" + name + ") has architecture sm_" +
                              std::to_string(major) + std::to_string(minor);
    if (sm < kMinimumSm) {
        return which + ", but CreekDB needs Volta (sm_70) or newer; RAPIDS does not support Pascal or older GPUs.";
    }
    // Code built for sm_XY (with its PTX) runs on sm_XY and anything newer.
    if (sm >= buildMinSm) {
        return "";
    }
    return which + ", but this build of CreekDB needs sm_" + std::to_string(buildMinSm) +
           " or newer. A build with the default architectures (CMAKE_CUDA_ARCHITECTURES unset, or "
           "scripts/build.sh with CUDA_ARCH=release) runs on sm_70 and newer.";
}

std::string unsupportedDeviceMessage(int device, const std::string& name, int major, int minor) {
    return unsupportedDeviceMessage(device, name, major, minor, CREEKDB_BUILD_MIN_SM);
}

namespace {
void startIdleTrim();

void requireGpu(int device) {
    int count = 0;
    const cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess || count == 0) {
        throw RuntimeException(noGpuMessage(error, std::getenv("CUDA_VISIBLE_DEVICES")));
    }
    if (device < 0 || device >= count) {
        throw RuntimeException("There is no GPU " + std::to_string(device) + ": this machine has " +
                               std::to_string(count) + (count == 1 ? " GPU" : " GPUs") + " visible to CUDA.");
    }
    cudaDeviceProp properties{};
    GG_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    const std::string unsupported =
        unsupportedDeviceMessage(device, properties.name, properties.major, properties.minor);
    if (!unsupported.empty()) {
        throw RuntimeException(unsupported);
    }
}
} // namespace

void initialize(int device, uint64_t memoryLimit) {
    requireGpu(device);
    bool firstTime = false;
    std::call_once(initFlag, [&] {
        firstTime = true;
        deviceIndex = device;
        GG_CUDA_CHECK(cudaSetDevice(device));
        size_t freeBytes = 0, totalBytes = 0;
        GG_CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
        limitBytes = memoryLimit ? memoryLimit : defaultMemoryLimit(freeBytes);
        // cuDF's pinned pool serves its small host buffers; bigger requests pass through. By default
        // it pins up to 100 MB when first used, tens of milliseconds at startup.
        cudf::config_default_pinned_memory_resource(cudf::pinned_mr_options{size_t{4} << 20});
        // Copies of the async resource share one CUDA memory pool. By default the pool keeps what is
        // freed, up to the size of the device, so a process could hold gigabytes over its limit (seen:
        // 11 GB at a limit of 8 GiB) beside other people's work. With the limit as release threshold
        // it gives the excess back at the next synchronization.
        rmm::mr::cuda_async_memory_resource pool{std::nullopt, limitBytes.load()};
        poolHandle = pool.pool_handle();
        using AnyResource = cuda::mr::any_resource<cuda::mr::device_accessible>;
        // From the top: injected faults, host memory when the device has no room, eviction, the limit, the pool.
        rmm::mr::set_current_device_resource(AnyResource{FaultInjectingResource{AnyResource{HostOverflowResource{
            AnyResource{rmm::mr::failure_callback_resource_adaptor<>{AnyResource{LimitResource{AnyResource{pool}}}, onAllocationFailure, nullptr}}}}}});
        initialized = true;
        startGpuWatch(device);
        startIdleTrim();
    });
    // One pool per process: a later Database with a limit of its own changes the process's limit, for every
    // Database in it. What is above the new limit leaves as it is freed; eviction and overflow see the new limit.
    if (!firstTime && memoryLimit != 0 && memoryLimit != limitBytes.load()) {
        CREEKDB_LOG(Info, "gpu", "the device memory limit of this process changes from " + mib(limitBytes.load()) + " to " + mib(memoryLimit));
        limitBytes = memoryLimit;
        cuuint64_t threshold = memoryLimit;
        GG_CUDA_CHECK(cudaMemPoolSetAttribute(poolHandle, cudaMemPoolAttrReleaseThreshold, &threshold));
    }
}

void setHostOverflowLimit(uint64_t bytes) {
    HostOverflowState::instance().limit = bytes;
}

HostOverflowStats hostOverflow() {
    auto& s = HostOverflowState::instance();
    HostOverflowStats out;
    out.bytes = s.bytes;
    out.peakBytes = s.peak;
    out.allocations = s.allocations;
    const auto limit = s.limit.load();
    out.limit = limit ? limit : defaultOverflowLimit();
    return out;
}

uint64_t hostOverflowBytes() {
    return HostOverflowState::instance().bytes.load(std::memory_order_relaxed);
}

bool isHostMemory(const void* pointer) {
    auto& s = HostOverflowState::instance();
    if (s.liveCount.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard lock(s.mutex);
    return s.live.count(const_cast<void*>(pointer)) != 0;
}

rmm::device_async_resource_ref hostResource() {
    static HostPlacedResource resource;
    return resource;
}

DeviceOnlyScope::DeviceOnlyScope() : previous_(deviceOnly) {
    deviceOnly = true;
}

DeviceOnlyScope::~DeviceOnlyScope() {
    deviceOnly = previous_;
}

bool isInitialized() {
    return initialized;
}

uint64_t memoryLimit() {
    return limitBytes.load();
}

uint64_t memoryUsed() {
    if (!poolHandle) {
        return 0;
    }
    cuuint64_t used = 0;
    GG_CUDA_CHECK(cudaMemPoolGetAttribute(poolHandle, cudaMemPoolAttrUsedMemCurrent, &used));
    return used;
}

uint64_t memoryPeak() {
    if (!poolHandle) {
        return 0;
    }
    cuuint64_t peak = 0;
    GG_CUDA_CHECK(cudaMemPoolGetAttribute(poolHandle, cudaMemPoolAttrUsedMemHigh, &peak));
    return peak;
}

void resetMemoryPeak() {
    if (!poolHandle) {
        return;
    }
    cuuint64_t zero = 0;
    GG_CUDA_CHECK(cudaMemPoolSetAttribute(poolHandle, cudaMemPoolAttrUsedMemHigh, &zero));
    auto& s = HostOverflowState::instance();
    s.peak = s.bytes.load();
}

uint64_t memoryReserved() {
    if (!poolHandle) {
        return 0;
    }
    cuuint64_t reserved = 0;
    GG_CUDA_CHECK(cudaMemPoolGetAttribute(poolHandle, cudaMemPoolAttrReservedMemCurrent, &reserved));
    return reserved;
}

uint64_t defaultMemoryLimit(uint64_t freeBytes) {
    // 80% of what is free, less what the process holds outside the pool. On a card with next to nothing free the
    // allowance is not taken twice: half of the budget is still a limit.
    const uint64_t budget = freeBytes / 10 * 8;
    return budget > 2 * CONTEXT_ALLOWANCE ? budget - CONTEXT_ALLOWANCE : budget / 2;
}

uint64_t trimMemoryPool(uint64_t keep) noexcept {
    if (!poolHandle || contextLost()) {
        return 0;
    }
    const auto attribute = [](cudaMemPoolAttr which, cuuint64_t& value) {
        if (cudaMemPoolGetAttribute(poolHandle, which, &value) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    };
    try {
        bindThread(); // a database may be closed on a thread that has not used the device yet
    } catch (...) {
        return 0;
    }
    cuuint64_t used = 0, before = 0, after = 0;
    if (!attribute(cudaMemPoolAttrUsedMemCurrent, used) || !attribute(cudaMemPoolAttrReservedMemCurrent, before) || before <= used + keep) {
        return 0;
    }
    // What queued kernels still use is freed in stream order: it counts as in use until they are done.
    if (cudaDeviceSynchronize() != cudaSuccess || !attribute(cudaMemPoolAttrUsedMemCurrent, used) ||
        cudaMemPoolTrimTo(poolHandle, used + keep) != cudaSuccess || !attribute(cudaMemPoolAttrReservedMemCurrent, after)) {
        (void)cudaGetLastError();
        return 0;
    }
    return before > after ? before - after : 0;
}

namespace {

// The thread that trims the pool once no statement has run for the idle delay (trimMemoryPool in gpu.h).
struct IdleTrim {
    std::mutex mutex;
    std::condition_variable wake;
    bool running = false;     // statements are running
    bool pending = false;     // something may have been freed since the last trim
    uint64_t generation = 0;  // counts the changes of `running`
    int64_t delayMs = 1000;
    bool stop = false, stopped = false;
    bool parked = false;      // ended on a lost context: it never returns, nobody joins it (drainThreadStream)
    bool sleeping = false;    // waiting for something to do: the one wait that statementsRunning ends
    std::thread thread;
    pid_t process = 0;

    static IdleTrim& instance() {
        static auto* trim = new IdleTrim; // the thread may outlive main
        return *trim;
    }

    void loop() {
        nameThisThread("creek-trim");
        try {
            bindThread();
        } catch (...) {
        }
        std::unique_lock lock(mutex);
        while (!stop) {
            sleeping = true;
            wake.wait(lock, [&] { return stop || (pending && delayMs > 0); });
            sleeping = false;
            if (stop) {
                break;
            }
            // Nobody wakes it during the delay (statements start and end thousands of times a second): what happened
            // meanwhile is looked at afterwards, and anything at all means the process was not idle for the delay.
            const auto seen = generation;
            wake.wait_for(lock, std::chrono::milliseconds(delayMs), [&] { return stop || delayMs <= 0; });
            if (stop || running || generation != seen || delayMs <= 0) {
                continue;
            }
            pending = false;
            lock.unlock();
            const auto released = trimMemoryPool(0);
            if (released > 0) {
                CREEKDB_LOG(Debug, "gpu", "idle: gave " + mib(released) + " of unused device memory back to the driver");
            }
            lock.lock();
        }
        lock.unlock();
        const bool park = !drainThreadStream();
        lock.lock();
        parked = park;
        stopped = true;
        wake.notify_all();
        lock.unlock();
        if (park) {
            parkThread();
        }
    }
};

// At exit, before the CUDA runtime's own teardown (registered after it initialized): the thread makes no CUDA call
// after this. It is waited for briefly; one stuck in a driver call is left behind.
void stopIdleTrim() {
    auto& t = IdleTrim::instance();
    if (::getpid() != t.process) {
        return; // a forked child has no such thread
    }
    std::unique_lock lock(t.mutex);
    t.stop = true;
    t.wake.notify_all();
    if (t.wake.wait_for(lock, std::chrono::seconds(2), [&] { return t.stopped; }) && !t.parked) {
        lock.unlock();
        t.thread.join();
    } else {
        t.thread.detach();
    }
}

void startIdleTrim() {
    auto& t = IdleTrim::instance();
    if (const char* text = std::getenv("CREEKDB_GPU_IDLE_TRIM_MS")) {
        t.delayMs = std::atoll(text);
    }
    t.process = ::getpid();
    t.thread = std::thread([&t] { t.loop(); });
    std::atexit(stopIdleTrim);
}

} // namespace

void statementsRunning(bool running) {
    auto& t = IdleTrim::instance();
    bool wake = false;
    {
        std::lock_guard lock(t.mutex);
        t.running = running;
        t.pending = true;
        t.generation++;
        wake = t.sleeping && t.delayMs > 0;
    }
    if (wake) {
        t.wake.notify_all();
    }
}

void setIdleTrimDelay(int64_t milliseconds) {
    auto& t = IdleTrim::instance();
    {
        std::lock_guard lock(t.mutex);
        t.delayMs = milliseconds;
        t.generation++;
    }
    t.wake.notify_all();
}

uint64_t memoryReservedPeak() {
    if (!poolHandle) {
        return 0;
    }
    cuuint64_t peak = 0;
    GG_CUDA_CHECK(cudaMemPoolGetAttribute(poolHandle, cudaMemPoolAttrReservedMemHigh, &peak));
    return peak;
}

} // namespace creekdb::gpu
