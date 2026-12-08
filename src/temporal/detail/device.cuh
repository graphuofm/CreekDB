#pragma once

// Helpers shared by the temporal module's CUDA sources. Not part of the public interface.

#include <cstdint>

#include <cub/device/device_radix_sort.cuh>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/iterator/counting_iterator.h>

#include "common/gpu.h"

namespace creekdb::temporal::detail {

constexpr int kBlock = 256;

// TM-14: device memory traffic of the kernels run while a scope is open, in bytes the kernels read and
// write by construction: rows times their width. Not hardware counters: caches are not seen, and a sort
// counts as one read and one write of keys and payload per 8 bits of key.
struct Traffic {
    int64_t read = 0;
    int64_t written = 0;
};
Traffic* trafficSink();
class TrafficScope {
public:
    explicit TrafficScope(Traffic* sink);
    ~TrafficScope();
    TrafficScope(const TrafficScope&) = delete;
    TrafficScope& operator=(const TrafficScope&) = delete;

private:
    Traffic* previous_;
};
inline void charge(int64_t read, int64_t written) {
    if (auto* t = trafficSink()) {
        t->read += read;
        t->written += written;
    }
}

inline cudaStream_t rawStream() {
    return gpu::stream().get();
}

inline auto policy() {
    return rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource());
}

template<typename T>
rmm::device_uvector<T> deviceVector(size_t n) {
    return rmm::device_uvector<T>(n, gpu::stream(), gpu::memoryResource());
}

inline unsigned gridFor(int64_t n, int block = kBlock) {
    int64_t blocks = (n + block - 1) / block;
    if (blocks < 1) {
        blocks = 1;
    }
    return static_cast<unsigned>(blocks > (int64_t{1} << 20) ? (int64_t{1} << 20) : blocks);
}

#define GG_TEMPORAL_GRID_STRIDE(i, n)                                                              \
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (n);         \
         i += static_cast<int64_t>(blockDim.x) * gridDim.x)

inline void checkLaunch() {
    GG_CUDA_CHECK(cudaGetLastError());
}

template<typename T>
T readValue(const T* devicePtr) {
    T value{};
    GG_CUDA_CHECK(
        cudaMemcpyAsync(&value, devicePtr, sizeof(T), cudaMemcpyDeviceToHost, rawStream()));
    gpu::stream().sync();
    return value;
}

template<typename T>
rmm::device_uvector<T> toDevice(const T* host, size_t n) {
    auto v = deviceVector<T>(n);
    if (n) {
        GG_CUDA_CHECK(cudaMemcpyAsync(v.data(), host, n * sizeof(T), cudaMemcpyHostToDevice,
            rawStream()));
    }
    return v;
}

// Number of key bits needed to sort values in [0, n).
inline int bitsFor(int64_t n) {
    if (n <= 1) {
        return 1;
    }
    return 64 - __builtin_clzll(static_cast<unsigned long long>(n - 1));
}

// One stable LSD radix pass: reorders perm (a permutation of row indices) by keys[perm[i]],
// keeping the current order among equal keys. Key is int32_t / int64_t / uint64_t; signed keys sort
// in signed order. Sorting by several columns = one pass per column, least significant first.
template<typename Key>
__global__ void gatherKeysKernel(const Key* keys, const int64_t* perm, Key* out, int64_t n) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        out[i] = keys[perm[i]];
    }
}

template<typename Key>
void stableSortPass(const Key* keys, rmm::device_uvector<int64_t>& perm, int beginBit = 0,
    int endBit = sizeof(Key) * 8) {
    const int64_t n = static_cast<int64_t>(perm.size());
    if (n <= 1) {
        return;
    }
    charge(n * (8 + static_cast<int64_t>(sizeof(Key))), n * static_cast<int64_t>(sizeof(Key)));
    {
        const int64_t passes = (endBit - beginBit + 7) / 8;
        charge(passes * n * (8 + static_cast<int64_t>(sizeof(Key))), passes * n * (8 + static_cast<int64_t>(sizeof(Key))));
    }
    auto keyIn = deviceVector<Key>(n);
    auto keyOut = deviceVector<Key>(n);
    auto permOut = deviceVector<int64_t>(n);
    gatherKeysKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(keys, perm.data(), keyIn.data(), n);
    checkLaunch();
    size_t tempBytes = 0;
    GG_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tempBytes, keyIn.data(), keyOut.data(),
        perm.data(), permOut.data(), n, beginBit, endBit, rawStream()));
    rmm::device_buffer temp(tempBytes, gpu::stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp.data(), tempBytes, keyIn.data(),
        keyOut.data(), perm.data(), permOut.data(), n, beginBit, endBit, rawStream()));
    perm = std::move(permOut);
}

template<typename T>
__global__ void gatherKernel(const T* in, const int64_t* perm, T* out, int64_t n) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        out[i] = in[perm[i]];
    }
}

template<typename T>
rmm::device_uvector<T> gather(const T* in, const rmm::device_uvector<int64_t>& perm) {
    const int64_t n = static_cast<int64_t>(perm.size());
    auto out = deviceVector<T>(n);
    if (n) {
        charge(n * (8 + static_cast<int64_t>(sizeof(T))), n * static_cast<int64_t>(sizeof(T)));
        gatherKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(in, perm.data(), out.data(), n);
        checkLaunch();
    }
    return out;
}

// Exclusive prefix sum of counts[0, n) into offsets[0, n]; returns offsets[n] (synchronizes).
int64_t exclusiveScan(const int64_t* counts, int64_t* offsets, int64_t n);

} // namespace creekdb::temporal::detail

namespace creekdb::temporal {
class Frontier;
struct OpContext;
} // namespace creekdb::temporal

namespace creekdb::temporal::detail {

// Positions i with keep[i] != 0, ascending.
rmm::device_uvector<int64_t> keptPositions(const rmm::device_uvector<uint8_t>& keep);

// The numbers whose bit is set in `bits` (bit b of word w: w * 32 + b), ascending; clears the array.
rmm::device_uvector<int64_t> takeDirtyBits(rmm::device_uvector<uint32_t>& bits);

// Merge keys (q[, v]) packed into one unsigned key, q in the high bits.
struct KeyPacking {
    int qBits;
    int vBits;
};
KeyPacking packingFor(const OpContext& ctx);
rmm::device_uvector<uint64_t> packKeys(const Frontier& f, uint8_t keys, const KeyPacking& p);

} // namespace creekdb::temporal::detail
