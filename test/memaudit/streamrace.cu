// memaudit: does a device buffer freed while a kernel on another host thread's stream still reads it get
// handed out again at once? (guide/15 section 4.5, "stream-ordered frees"; storage review W1.)
//
// This build mixes two kinds of "stream 0": libcudf and librmm are compiled without
// CUDA_API_PER_THREAD_DEFAULT_STREAM (their stream 0 is the legacy, process-wide default stream), libcreekdb,
// libcugraph and libcuvs with it (their stream 0 is the calling thread's own stream). So rmm's
// cudaFreeAsync / cudaMallocFromPoolAsync are on the legacy stream while our kernels are on per-thread ones.
//
//   streamrace [--mib 64 | --kib 512 --memory host] [--reps 200] [--blocks 8] [--prealloc 0|1] [--streams default|own] [--write fill|transfer|cudf] [--host-free 0|1] [--barrier none|cudf|sync] [--free-on reader|other|never]
//
// Thread T fills buffer B with 1 and launches a slow kernel K1 that sums B `reps` times, then B is freed
// without a sync. Thread U then allocates the same size, fills it with 2 (our kernel, U's stream) and
// waits. Prints whether U got B's address, whether U's fill finished before K1, and K1's sum against n * reps.
// No memory is unmapped (the pool keeps what is freed below the limit), so a race only shows as a wrong sum.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <rmm/device_buffer.hpp>

#include "common/gpu.h"
#include "storage/transfer.h"

using namespace creekdb;

namespace {

__global__ void fillKernel(int* data, size_t n, int value) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] = value;
    }
}

// Every thread sums its stride of the buffer `reps` times.
__global__ void slowSum(const int* data, size_t n, int reps, unsigned long long* out) {
    const size_t threads = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long sum = 0;
    for (int r = 0; r < reps; r++) {
        for (size_t i = t; i < n; i += threads) {
            sum += static_cast<unsigned long long>(data[i]);
        }
    }
    atomicAdd(out, sum);
}

std::string arg(int argc, char** argv, const char* name, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], name) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

double ms(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}

} // namespace

int main(int argc, char** argv) {
    // --memory host: both buffers from gpu::hostResource() (pinned host memory, as when the device is full). With
    // --kib below 1024 they come from its pool, which is not unmapped on free; larger ones are not tried here.
    const bool hostMemory = arg(argc, argv, "--memory", "device") == "host";
    const size_t kib = std::stoull(arg(argc, argv, "--kib", "0"));
    const size_t bytes = kib ? kib << 10 : std::stoull(arg(argc, argv, "--mib", "64")) << 20;
    if (hostMemory && bytes >= (size_t{1} << 20)) {
        std::cerr << "--memory host needs --kib below 1024 (pooled blocks only)\n";
        return 2;
    }
    const int reps = std::stoi(arg(argc, argv, "--reps", "200"));
    const std::string barrier = arg(argc, argv, "--barrier", "none");
    const std::string freeOn = arg(argc, argv, "--free-on", "reader");
    const unsigned blocks = static_cast<unsigned>(std::stoi(arg(argc, argv, "--blocks", "8"))); // K1's grid: small, the GPU stays free
    // own: each thread's kernels on a stream it created (non-blocking), instead of stream 0. A control for whether
    // kernels of two streams overlap on this GPU at all.
    const bool own = arg(argc, argv, "--streams", "default") == "own";
    // How the other thread writes its buffer: fill (our kernel, its stream), transfer (storage::TransferEngine, a
    // non-blocking stream ordered by an event, as a column chunk is loaded), cudf (a libcudf kernel, legacy stream).
    const std::string write = arg(argc, argv, "--write", "fill");
    const bool hostFree = arg(argc, argv, "--host-free", "0") == "1";
    const bool prealloc = arg(argc, argv, "--prealloc", "0") == "1"; // the other thread's buffer exists before K1 starts
    const size_t n = bytes / sizeof(int);
    gpu::initialize(0, uint64_t{1} << 30);

    std::mutex mutex;
    std::condition_variable wake;
    int stage = 0; // 1: K1 launched (and B freed when free-on reader); 2: U done
    std::unique_ptr<rmm::device_buffer> handed;
    void* first = nullptr;
    void* second = nullptr;
    double k1Ms = 0, fillDoneMs = 0, launchedMs = 0, allocMs = 0;
    unsigned long long sum = 0;
    const auto start = std::chrono::steady_clock::now();

    std::unique_ptr<rmm::device_buffer> hostBuffer;
    double hostFreeMs = -1;
    if (hostFree) {
        hostBuffer = std::make_unique<rmm::device_buffer>(size_t{2} << 20, gpu::stream(), gpu::hostResource());
    }
    std::unique_ptr<rmm::device_buffer> early;
    if (prealloc) {
        early = std::make_unique<rmm::device_buffer>(bytes, gpu::stream(), gpu::memoryResource());
        cudaDeviceSynchronize();
    }
    std::thread reader([&] {
        gpu::bindThread();
        cudaStream_t mine = gpu::stream().get();
        if (own) {
            GG_CUDA_CHECK(cudaStreamCreateWithFlags(&mine, cudaStreamNonBlocking));
        }
        auto b = std::make_unique<rmm::device_buffer>(bytes, gpu::stream(), hostMemory ? gpu::hostResource() : gpu::memoryResource());
        rmm::device_buffer out(sizeof(unsigned long long), gpu::stream(), gpu::memoryResource());
        first = b->data();
        GG_CUDA_CHECK(cudaMemsetAsync(out.data(), 0, out.size(), mine));
        fillKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, mine>>>(static_cast<int*>(b->data()), n, 1);
        slowSum<<<blocks, 64, 0, mine>>>(static_cast<const int*>(b->data()), n, reps,
            static_cast<unsigned long long*>(out.data()));
        launchedMs = ms(start);
        if (freeOn == "reader") {
            b.reset(); // no sync: the kernel is still queued or running
        } else if (freeOn == "never") {
            // Control: nothing is freed, the other thread's buffer is new memory.
        } else {
            handed = std::move(b);
        }
        {
            std::lock_guard lock(mutex);
            stage = 1;
        }
        wake.notify_all();
        {
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return stage == 2; });
        }
        GG_CUDA_CHECK(cudaStreamSynchronize(mine));
        k1Ms = ms(start);
        b.reset();
        GG_CUDA_CHECK(cudaMemcpy(&sum, out.data(), sizeof(sum), cudaMemcpyDeviceToHost));
    });
    std::thread other([&] {
        gpu::bindThread();
        {
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return stage == 1; });
        }
        handed.reset(); // free-on other: freed by a thread that never used it
        if (hostFree) {
            // A host-overflow style buffer (pinned host memory, gpu.cpp hostDeallocateImpl) freed by this thread while the
            // reader's kernel runs on a device buffer: how long does the free wait? (Nothing reads the host buffer.)
            const auto t = std::chrono::steady_clock::now();
            hostBuffer.reset();
            hostFreeMs = ms(t);
        }
        if (barrier == "cudf") {
            // Any libcudf kernel runs on the legacy stream, which waits for every other stream.
            auto c = cudf::sequence(1024, *cudf::make_fixed_width_scalar<int32_t>(0), cudf::get_default_stream(),
                gpu::memoryResource());
        } else if (barrier == "sync") {
            cudaDeviceSynchronize();
        }
        rmm::device_buffer b2 = prealloc ? std::move(*early)
                                         : rmm::device_buffer(bytes, gpu::stream(), hostMemory ? gpu::hostResource() : gpu::memoryResource());
        second = b2.data();
        allocMs = ms(start);
        cudaStream_t mine = gpu::stream().get();
        if (own) {
            GG_CUDA_CHECK(cudaStreamCreateWithFlags(&mine, cudaStreamNonBlocking));
        }
        if (write == "transfer") {
            std::vector<int> twos(n, 2);
            storage::TransferEngine::instance().upload(twos.data(), bytes, b2.data());
        } else if (write == "cudf") {
            GG_CUDA_CHECK(cudaMemsetAsync(b2.data(), 2, 1, mine)); // nothing: only to keep `mine` used
            auto view = cudf::mutable_column_view(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(n), b2.data(), nullptr, 0);
            cudf::fill_in_place(view, 0, static_cast<cudf::size_type>(n), *cudf::make_fixed_width_scalar<int32_t>(2));
        } else {
            fillKernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, mine>>>(static_cast<int*>(b2.data()), n, 2);
        }
        GG_CUDA_CHECK(cudaStreamSynchronize(mine));
        fillDoneMs = ms(start);
        {
            std::lock_guard lock(mutex);
            stage = 2;
        }
        wake.notify_all();
    });
    reader.join();
    other.join();
    const unsigned long long expected = static_cast<unsigned long long>(n) * static_cast<unsigned long long>(reps);
    std::cout << "write=" << write << " streams=" << (own ? "own" : "default") << " barrier=" << barrier << " free_on=" << freeOn << " same_address=" << (first == second)
              << " k1_launched_ms=" << launchedMs << " other_alloc_ms=" << allocMs << " other_fill_done_ms=" << fillDoneMs
              << " k1_done_ms=" << k1Ms << " sum=" << sum << " expected=" << expected
              << (hostFree ? " host_free_ms=" + std::to_string(hostFreeMs) : std::string())
              << (sum == expected ? " OK" : " WRONG (the reader's kernel read the other thread's data)") << "\n";
    return sum == expected ? 0 : 1;
}
