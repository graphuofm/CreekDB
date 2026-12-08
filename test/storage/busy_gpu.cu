// A kernel that keeps this thread's stream busy for a while, for tests of what happens to GPU
// memory while kernels are still queued (review W1). One block: it occupies the stream, not the GPU.
#include "busy_gpu.h"

#include <cuda_runtime.h>

#include "common/gpu.h"

namespace creekdb::storage::test {

namespace {

__global__ void spin(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {
        __nanosleep(1000);
    }
}

} // namespace

void keepGpuBusy(int millis) {
    int device = 0;
    GG_CUDA_CHECK(cudaGetDevice(&device));
    int khz = 0;
    GG_CUDA_CHECK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, device));
    const long long cycles = static_cast<long long>(khz) * millis;
    spin<<<1, 32, 0, gpu::stream().get()>>>(cycles);
    GG_CUDA_CHECK(cudaGetLastError());
}

} // namespace creekdb::storage::test
