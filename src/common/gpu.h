#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <string>

#include <cuda_runtime_api.h>

#include <cudf/utilities/default_stream.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

namespace creekdb::gpu {

// Process-wide GPU setup. The first database opened in the process selects the device and caps
// device memory with an RMM resource (stream-ordered CUDA pool behind a limiting adaptor). Later
// calls keep the device; one with a limit other than 0 changes the process's limit, for every
// database in it (K-22; docs/configuration.md). All cuDF calls and our own kernels then allocate through
// rmm::mr::get_current_device_resource_ref().
// The limit (0: defaultMemoryLimit of what is free) bounds the bytes allocated through that resource. The process
// holds more than that on the device: its CUDA context and kernel modules, and what the pool has taken from the
// driver beyond what is in use (docs/configuration.md, "What the device memory limit covers").
// AP-26: throws RuntimeException saying what is missing when the machine has no usable GPU.
void initialize(int device, uint64_t memoryLimit);
// The message for a device of architecture sm_<major><minor>, empty when this build can run on it.
std::string unsupportedDeviceMessage(int device, const std::string& name, int major, int minor);
// The same for a build whose oldest architecture is sm_<buildMinSm> (D10: never below kMinimumSm).
std::string unsupportedDeviceMessage(int device, const std::string& name, int major, int minor, int buildMinSm);
// Guide D10: Volta. RAPIDS runs on sm_70 and newer only.
inline constexpr int kMinimumSm = 70;
// The message for the outcome of cudaGetDeviceCount when no device can be used.
std::string noGpuMessage(cudaError_t error, const char* visibleDevices);
bool isInitialized();
// Makes the database's device current on this host thread; cheap after the first call per thread.
// Needed before gpu::stream().sync() if nothing else touched CUDA on the thread yet.
void bindThread();
// EE-24: makes another device current on this host thread, with a memory pool of the same limit.
void useDevice(int device);
int primaryDevice();
int deviceCount();
// Bytes of device memory the database may use.
uint64_t memoryLimit();
// Bytes currently allocated through the database's device resource.
uint64_t memoryUsed();
// High watermark of memoryUsed() since the last resetMemoryPeak().
uint64_t memoryPeak();
void resetMemoryPeak();
// The most the device pool held from the driver since the process started: at least the peak of what was in use,
// because the driver hands out memory in pages.
uint64_t memoryReservedPeak();
// What the device pool holds from the driver now: what is in use and what was freed and kept for the next allocation.
uint64_t memoryReserved();
// Audit L-2: the pool keeps what it took (the driver takes back only what is above the limit), so a process that did
// one large statement would hold that much of a shared card for good. trimMemoryPool gives back what is not in use,
// keeping `keep` bytes of it; never throws; returns the bytes given back. It costs about 26 ms per GiB released, so
// it does not run after every statement: the engine reports when statements run (MemoryGovernor does), and once
// none has run for the idle delay (1 s; CREEKDB_GPU_IDLE_TRIM_MS, 0 = never) a thread of its own (creek-trim) trims
// the pool to what is in use. Closing a database trims at once.
uint64_t trimMemoryPool(uint64_t keep = 0) noexcept;
void statementsRunning(bool running);
// Tests: the idle delay, in milliseconds (0 = never).
void setIdleTrimDelay(int64_t milliseconds);
// What the default limit leaves beside 20% of the free memory: what this process holds outside its pool (the CUDA
// context, 202 MiB on an RTX A5000, and up to 50 MiB of kernel modules loaded on first use).
constexpr uint64_t CONTEXT_ALLOWANCE = uint64_t{256} << 20;
// The limit for `freeBytes` of free device memory when none is configured.
uint64_t defaultMemoryLimit(uint64_t freeBytes);

// Device memory that runs out. Under the limit, a failed allocation first evicts cached column chunks; what still
// does not fit comes from pinned host memory, which the GPU reads and writes in place over the bus: the same kernels,
// slower, and device memory stays under the limit. The host holds the data, the GPU still does all the work.
// Only past the host limit does a statement run out of memory, with OutOfMemoryError (a std::bad_alloc).
class OutOfMemoryError : public std::bad_alloc {
public:
    explicit OutOfMemoryError(std::string message) : message_(std::move(message)) {}
    const char* what() const noexcept override { return message_.c_str(); }

private:
    std::string message_;
};
struct HostOverflowStats {
    uint64_t bytes = 0;       // held now, overflow and host placements
    uint64_t peakBytes = 0;   // the most held since the process started or resetMemoryPeak()
    uint64_t allocations = 0; // how many went to the host
    uint64_t limit = 0;
};
HostOverflowStats hostOverflow();
uint64_t hostOverflowBytes();
// 0: a quarter of physical memory.
void setHostOverflowLimit(uint64_t bytes);
// Allocates in pinned host memory from the start, for read-mostly structures that would crowd working memory off the
// device (a topology larger than its share). Kernels read it through the same pointers.
rmm::device_async_resource_ref hostResource();
// Whether a live allocation of this resource (or an overflow) starts at this pointer.
bool isHostMemory(const void* pointer);
// Device memory or nothing, on this thread: for what only helps if it stays on the device (eviction compressing
// chunks), which should give up instead of working over the bus.
class DeviceOnlyScope {
public:
    DeviceOnlyScope();
    ~DeviceOnlyScope();
    DeviceOnlyScope(const DeviceOnlyScope&) = delete;
    DeviceOnlyScope& operator=(const DeviceOnlyScope&) = delete;

private:
    bool previous_;
};

// OPS-06: device memory one statement may hold (setting query_memory_quota). While a QueryMemoryScope with
// an account is alive on a thread, the device allocations of that thread count against it until they are
// freed (on any thread, also after the statement: a result's columns count until released). One that
// would pass the quota fails with QuotaExceededError, which is not a std::bad_alloc: the statement fails,
// it is not run again alone and does not overflow to host memory. Cached column chunks loaded on the way
// are the cache's, not the statement's (storage loads them under a scope without an account).
//
// GPU-B7: every governed statement has an account, also without a quota (NO_QUOTA), to size its retry after running
// out of memory. Without a quota nothing is tracked per allocation (no map, nothing on frees): an allocation only
// raises `high`, the most the process had allocated when one of the statement's allocations returned, and a failed
// one raises `failed`. footprint() is then high - base: what the process grew by while the statement allocated, an
// upper bound of the statement's own peak (others' growth and cache loads count too).
class QueryMemoryAccount {
public:
    static constexpr uint64_t NO_QUOTA = UINT64_MAX;
    explicit QueryMemoryAccount(uint64_t quota);
    uint64_t quota() const { return quota_; }
    bool limited() const { return quota_ != NO_QUOTA; }
    // With a quota: what the statement holds now and its peak; 0 without one.
    uint64_t used() const { return used_.load(std::memory_order_relaxed); }
    uint64_t peak() const { return peak_.load(std::memory_order_relaxed); }
    // The device bytes the statement is thought to need: its peak (with a quota), or the process's growth while it
    // allocated, whichever is more.
    uint64_t footprint() const;
    // The largest allocation of the statement that found no room under the device limit (0: none).
    uint64_t failed() const { return failed_.load(std::memory_order_relaxed); }

private:
    friend struct QuotaTracking;
    uint64_t quota_;
    uint64_t base_ = 0;
    std::atomic<uint64_t> used_{0};
    std::atomic<uint64_t> peak_{0};
    std::atomic<uint64_t> high_{0};
    std::atomic<uint64_t> failed_{0};
};
class QuotaExceededError : public std::exception {
public:
    explicit QuotaExceededError(std::string message) : message_(std::move(message)) {}
    const char* what() const noexcept override { return message_.c_str(); }

private:
    std::string message_;
};
// Counts this thread's allocations against `account` (none when null) for its lifetime.
class QueryMemoryScope {
public:
    explicit QueryMemoryScope(std::shared_ptr<QueryMemoryAccount> account);
    ~QueryMemoryScope();
    QueryMemoryScope(const QueryMemoryScope&) = delete;
    QueryMemoryScope& operator=(const QueryMemoryScope&) = delete;

private:
    std::shared_ptr<QueryMemoryAccount> previous_;
};
// The account of this thread's statement, or null.
std::shared_ptr<QueryMemoryAccount> currentQueryMemoryAccount();

// All work, cuDF calls and our kernels alike, is issued on stream 0. Host code that reads device results synchronizes
// it first. What stream 0 is depends on who makes the call (measured, issues/REVIEW_2026-11-10_gpumem.md "Streams"):
// - libcudf and librmm are built without per-thread default streams (cudf::is_ptds_enabled() is false): their stream 0
//   is the legacy default stream of the process, which synchronizes implicitly with every other blocking stream.
//   gpu::stream().sync() synchronizes that stream: it waits for the work of every host thread, not only the caller's.
// - Our own kernels, libcugraph and libcuvs are compiled with CUDA_API_PER_THREAD_DEFAULT_STREAM (it comes with
//   cugraph's CMake target, we do not define it): their stream 0 is the calling host thread's own stream.
// What follows in this build:
// - Hand-overs between host threads are ordered by the legacy stream's implicit synchronization: a thread syncs before
//   it hands device data to another, and a device free (librmm, legacy stream) comes after every kernel already
//   queued on any thread. Host memory has no such order: gpu.cpp waits for the device before it frees any.
// - Kernels of different host threads do not overlap to any effect: every libcudf call, every sync and every free is
//   an ordering point for the whole process. gpu_streams above 1 and several connections give the same answers and
//   no speed-up (gpu_streams 2 and 4: 3 to 15% slower than 1; four connections: 1.28 times the throughput of one).
// This is a property of the build, not of the code. With a libcudf built for per-thread streams, or with explicit
// streams, frees and hand-overs are no longer ordered for free; the pin protocol of buffer_manager.h (ST6) is written
// for that case, topologies and indexes have none yet.
inline cuda::stream_ref stream() {
    return cudf::get_default_stream();
}
inline rmm::device_async_resource_ref memoryResource() {
    return rmm::mr::get_current_device_resource_ref();
}

[[noreturn]] void throwCudaError(cudaError_t error, const char* expression, const char* file,
    int line);

// EE-35: CUDA failures. An ordinary one surfaces as an exception and fails the query. Some poison
// the process's context for good (a kernel's illegal address, a lost device): every later call
// fails with the same error. After a failure the engine calls checkContext(); once the context is
// lost every statement fails at once with contextLostReason(), the process keeps running and the
// data stays safe on the host and on disk (D7). A new process opens the database again.
bool checkContext();
bool contextLost();
std::string contextLostReason();

// gpu_neighbours.cpp. A context can also be ended by another process's faults on the same GPU, and its error then
// says nothing about our kernels, so a lost context reports what else was going on: Xid events of the last minute and
// the other processes on the GPU. Without NVML it says nothing. Waits 200 ms for late events: failure path only.
void startGpuWatch(int device);
std::string gpuNeighbours();

// OP-32: bytes copied between host and device by the engine.
struct TransferCounters {
    std::atomic<uint64_t> toDevice{0};
    std::atomic<uint64_t> toHost{0};
};
TransferCounters& transferCounters();

// A kernel that accesses address 0 and poisons the context (tests).
void injectIllegalAccess();
// How a thread that made CUDA calls may end (EE-35). Measured (test/memaudit/threadexit on branch streams-proto, and
// the lost-context death test): a host thread that returns while its per-thread default stream still has work
// queued never finishes exiting: the CUDA runtime's per-thread clean-up spins, mostly in system calls, and whoever
// joins the thread waits forever. On a lost context that work can never drain.
//   drainThreadStream(): waits for the calling thread's stream. False when the context is lost: the thread must
//     not return. True for a thread that never called bindThread().
//   parkThread(): never returns; the thread sleeps until the process ends (exit and _Exit do not wait for it).
// Engine threads end through gpu::Thread (common/gpu_thread.h), which does both and tells its joiner. bindThread()
// arranges the end of threads the engine does not own (a client's thread that ran statements): at its end the
// stream is drained. On a lost context such a thread cannot be parked (its owner joins it, and would wait for
// ever: review 3, C-H1) and cannot return into the runtime's clean-up either: it ends with
// endThreadWithoutCleanup(). The main thread is neither parked nor ended that way (a process must be able to
// leave main), nor is a thread on which exit() is running.
//   endThreadWithoutCleanup(): ends the calling thread with the exit system call. Nothing in user space runs
//     afterwards: not the CUDA runtime's per-thread clean-up, and not the thread_local and thread-specific-data
//     destructors that were still to run (the client's own included; what they would have freed stays until the
//     process ends). pthread_join / std::thread::join of the thread return. Measured on a healthy context with a
//     stream-ordered free pending on the thread's stream (the case that otherwise never finishes exiting): join
//     returns at once, the queued kernel completes with the right result, the process goes on and exits with 0.
//     On a context that is really lost it is not measured (tests may not fault the shared GPU).
bool drainThreadStream();
[[noreturn]] void parkThread();
uint64_t parkedThreads();
[[noreturn]] void endThreadWithoutCleanup();
uint64_t threadsEndedWithoutCleanup();

// Tests: marks the context lost (or not lost again) without touching the GPU, so what the engine does on a
// lost context can be tested in a process that goes on, and without Xid errors on a shared card.
void injectContextLoss(bool lost);

// Called when a device allocation fails, with the requested size: frees what it can (cached column
// chunks); true makes the allocation try again (GM-12).
void setAllocationFailureHandler(std::function<bool(size_t)> handler);

// TR-16: fault injection for tests. After `skip` more GG_CUDA_CHECKs pass, the next `count` fail as
// if the kernel or copy had failed.
void injectCudaErrors(int count, int skip = 0);
// TS-G06: after `skip` more device allocations pass, the next `count` fail as if the device limit and the host limit had
// both been reached: neither eviction nor host memory answers them, the query sees them.
void injectAllocationFailures(int64_t count, int64_t skip = 0);
extern std::atomic<int> injectedErrors;
void injectedErrorCheck(const char* expression, const char* file, int line);

} // namespace creekdb::gpu

#define GG_CUDA_CHECK(expression)                                                                  \
    do {                                                                                           \
        cudaError_t ggCudaError = (expression);                                                    \
        if (ggCudaError != cudaSuccess) {                                                          \
            ::creekdb::gpu::throwCudaError(ggCudaError, #expression, __FILE__, __LINE__);             \
        }                                                                                          \
        if (::creekdb::gpu::injectedErrors.load(std::memory_order_relaxed) != 0) {                    \
            ::creekdb::gpu::injectedErrorCheck(#expression, __FILE__, __LINE__);                      \
        }                                                                                          \
    } while (0)

// Functions marked GG_HD are compiled for both host and device.
#ifdef __CUDACC__
#define GG_HD __host__ __device__ inline
#else
#define GG_HD inline
#endif
