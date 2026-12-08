#pragma once

// Small helpers shared by the graph module's CUDA sources. Not part of the public interface.

#include <cstdint>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <rmm/device_buffer.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include "common/gpu.h"

namespace creekdb::graph::detail {

constexpr int kBlock = 256;

inline cuda::stream_ref stream() {
    return gpu::stream();
}

inline auto policy() {
    return rmm::exec_policy_nosync(stream(), gpu::memoryResource());
}

template <typename T>
rmm::device_uvector<T> deviceVector(size_t n) {
    return rmm::device_uvector<T>(n, stream(), gpu::memoryResource());
}

inline unsigned gridFor(int64_t n, int block = kBlock) {
    int64_t blocks = (n + block - 1) / block;
    if (blocks < 1) {
        blocks = 1;
    }
    // Grid-stride loops cover the rest.
    return static_cast<unsigned>(blocks > (int64_t{1} << 20) ? (int64_t{1} << 20) : blocks);
}

#define GG_GRID_STRIDE(i, n)                                                                       \
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (n);         \
         i += static_cast<int64_t>(blockDim.x) * gridDim.x)

// Number of key bits needed to sort values in [0, n).
inline int bitsFor(int64_t n) {
    if (n <= 1) {
        return 1;
    }
    return 64 - __builtin_clzll(static_cast<unsigned long long>(n - 1));
}

// atomicAdd on doubles for every architecture (native from sm_60; the build may target sm_52).
__device__ __forceinline__ double atomicAddDouble(double* address, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
    return atomicAdd(address, value);
#else
    auto* p = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        old = atomicCAS(p, assumed,
            static_cast<unsigned long long>(__double_as_longlong(value +
                __longlong_as_double(static_cast<long long>(assumed)))));
    } while (assumed != old);
    return __longlong_as_double(static_cast<long long>(old));
#endif
}

inline void checkLaunch() {
    GG_CUDA_CHECK(cudaGetLastError());
}

// Copies one device value to the host (synchronizes the stream).
template <typename T>
T readValue(const T* devicePtr) {
    T value{};
    GG_CUDA_CHECK(cudaMemcpyAsync(&value, devicePtr, sizeof(T), cudaMemcpyDeviceToHost,
        stream().get()));
    stream().sync();
    return value;
}

template <typename T>
void writeValue(T* devicePtr, T value) {
    GG_CUDA_CHECK(cudaMemcpyAsync(devicePtr, &value, sizeof(T), cudaMemcpyHostToDevice,
        stream().get()));
    stream().sync();
}

// Exclusive prefix sum of in[0, n) into out[0, n]; out[n] = total. Accumulates in OutT. Returns
// the total (synchronizes the stream).
template <typename InT, typename OutT>
OutT exclusiveScanWithTotal(const InT* in, OutT* out, int64_t n) {
    auto counting = thrust::make_counting_iterator<int64_t>(0);
    auto extended = thrust::make_transform_iterator(counting,
        [in, n] __host__ __device__(int64_t i) -> OutT {
            return i < n ? static_cast<OutT>(in[i]) : OutT{0};
        });
    size_t tempBytes = 0;
    GG_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tempBytes, extended, out, n + 1,
        stream().get()));
    rmm::device_buffer temp(tempBytes, stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp.data(), tempBytes, extended, out, n + 1,
        stream().get()));
    return readValue(out + n);
}

// Stable radix sort of (keys, values) by the low endBit bits of keys. keys / values are swapped
// with their alternates as cub requires; on return they hold the sorted data.
template <typename K, typename V>
void stableSortPairs(rmm::device_uvector<K>& keys, rmm::device_uvector<K>& keysAlt,
    rmm::device_uvector<V>& values, rmm::device_uvector<V>& valuesAlt, int64_t n, int endBit) {
    if (n <= 1) {
        return;
    }
    cub::DoubleBuffer<K> keyBuffer(keys.data(), keysAlt.data());
    cub::DoubleBuffer<V> valueBuffer(values.data(), valuesAlt.data());
    size_t tempBytes = 0;
    GG_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tempBytes, keyBuffer, valueBuffer, n,
        0, endBit, stream().get()));
    rmm::device_buffer temp(tempBytes, stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp.data(), tempBytes, keyBuffer, valueBuffer,
        n, 0, endBit, stream().get()));
    if (keyBuffer.Current() != keys.data()) {
        std::swap(keys, keysAlt);
    }
    if (valueBuffer.Current() != values.data()) {
        std::swap(values, valuesAlt);
    }
}

} // namespace creekdb::graph::detail
