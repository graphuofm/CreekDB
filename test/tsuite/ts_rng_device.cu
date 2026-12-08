// TS-T06: the random number vectors of guide/01 §9, computed on the device.
#include "ts_rng_device.h"

#include <vector>

#include <rmm/device_uvector.hpp>

#include "common/gpu.h"
#include "temporal/counter_rng.h"

namespace creekdb::tsuite {

namespace {
__global__ void vectorsKernel(uint64_t* out) {
    using namespace creekdb::temporal;
    out[0] = splitmix64(0);
    out[1] = counterHash(0, 0);
    out[2] = counterHash(42, 0, 0, 0, 0, 0);
    out[3] = counterHash(1, 2, 3, 4, 5, 6);
    out[4] = counterHash(7, 0, 0, 3, INT64_MIN, 0);
    out[5] = pick(0xffffffffffffffffull, 10);
    out[6] = pick(0, 10);
    out[7] = sampleKey(42, 0, 0, 0, 0, 0);
    out[8] = sampleKey(42, 0, 1, 1, 1, 0);
    out[9] = sampleKey(42, 0, 2, 2, 2, 0);
    out[10] = pick(sampleKey(42, 0, 0, 0, 0, 0), 2);
    out[11] = pick(sampleKey(42, 0, 1, 1, 1, 0), 2);
    out[12] = pick(sampleKey(42, 0, 2, 2, 2, 0), 2);
}
} // namespace

std::vector<uint64_t> rngVectorsOnDevice() {
    constexpr size_t N = 13;
    rmm::device_uvector<uint64_t> device(N, gpu::stream(), gpu::memoryResource());
    vectorsKernel<<<1, 1, 0, gpu::stream().get()>>>(device.data());
    GG_CUDA_CHECK(cudaGetLastError());
    gpu::stream().sync();
    std::vector<uint64_t> host(N);
    GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), device.data(), N * sizeof(uint64_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    return host;
}

} // namespace creekdb::tsuite
