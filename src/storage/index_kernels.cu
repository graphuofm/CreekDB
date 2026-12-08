// Fast paths for primary-key lookups and range checks: one kernel and one host readback each,
// instead of a chain of cuDF calls that each count nulls.
#include "storage/index_kernels.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_uvector.hpp>

#include "common/gpu.h"

namespace creekdb::storage {

namespace {

constexpr int BLOCK = 256;

template<typename T>
__global__ void lookupKernel(const T* sorted, const int64_t* offsets, int64_t n, const T* probe,
    const cudf::bitmask_type* probeMask, cudf::size_type probeOffset, cudf::size_type m,
    int64_t* out, cudf::bitmask_type* outMask, unsigned long long* nulls) {
    auto i = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    bool found = false;
    if (i < m) {
        bool valid = !probeMask || cudf::bit_is_set(probeMask, i + probeOffset);
        if (valid) {
            auto key = probe[i];
            int64_t lo = 0, hi = n;
            while (lo < hi) {
                auto mid = lo + (hi - lo) / 2;
                if (sorted[mid] < key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (lo < n && sorted[lo] == key) {
                out[i] = offsets[lo];
                found = true;
            }
        }
        if (!found) {
            out[i] = 0;
        }
    }
    // Validity bits, one warp per 32 rows.
    auto bits = __ballot_sync(0xffffffff, found);
    if (threadIdx.x % 32 == 0 && i < m) {
        outMask[i / 32] = bits;
        auto missing = min(32, m - i) - __popc(bits);
        if (missing) {
            atomicAdd(nulls, static_cast<unsigned long long>(missing));
        }
    }
}

template<typename T>
std::unique_ptr<cudf::column> lookupTyped(const cudf::column_view& sorted,
    const cudf::column_view& offsets, const cudf::column_view& probe) {
    auto m = probe.size();
    rmm::device_uvector<int64_t> out(m, gpu::stream(), gpu::memoryResource());
    rmm::device_buffer mask(cudf::bitmask_allocation_size_bytes(m), gpu::stream(),
        gpu::memoryResource());
    rmm::device_uvector<unsigned long long> nulls(1, gpu::stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemsetAsync(nulls.data(), 0, sizeof(unsigned long long), gpu::stream().get()));
    if (m > 0) {
        auto grid = static_cast<int>((m + BLOCK - 1) / BLOCK);
        lookupKernel<T><<<grid, BLOCK, 0, gpu::stream().get()>>>(sorted.data<T>(),
            offsets.data<int64_t>(), sorted.size(), probe.data<T>(), probe.null_mask(),
            probe.offset(), m, out.data(), static_cast<cudf::bitmask_type*>(mask.data()),
            nulls.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    unsigned long long nullCount = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&nullCount, nulls.data(), sizeof(nullCount),
        cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    if (nullCount == 0) {
        mask = rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()};
    }
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, m, out.release(),
        std::move(mask), static_cast<cudf::size_type>(nullCount));
}

__global__ void rangeKernel(const int64_t* values, const cudf::bitmask_type* mask,
    cudf::size_type offset, cudf::size_type n, uint64_t limit, int64_t mask48,
    unsigned long long* bad) {
    auto i = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || (mask && !cudf::bit_is_set(mask, i + offset))) {
        return;
    }
    const auto raw = values[i + offset];
    auto v = raw & mask48;
    if (v < 0 || static_cast<uint64_t>(v) >= limit) {
        atomicMin(bad, static_cast<unsigned long long>(i));
    }
    if (raw != v) {
        bad[1] = 1; // every thread that writes writes the same value
    }
}

} // namespace

bool fastLookupSupported(cudf::data_type type) {
    switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT8:
    case cudf::type_id::UINT16:
    case cudf::type_id::UINT32:
    case cudf::type_id::UINT64:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
        return true;
    default:
        return false;
    }
}

std::unique_ptr<cudf::column> fastLookup(const cudf::column_view& sortedKeys,
    const cudf::column_view& offsets, const cudf::column_view& probe) {
    switch (probe.type().id()) {
    case cudf::type_id::INT8: return lookupTyped<int8_t>(sortedKeys, offsets, probe);
    case cudf::type_id::INT16: return lookupTyped<int16_t>(sortedKeys, offsets, probe);
    case cudf::type_id::INT32:
    case cudf::type_id::TIMESTAMP_DAYS: return lookupTyped<int32_t>(sortedKeys, offsets, probe);
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
        return lookupTyped<int64_t>(sortedKeys, offsets, probe);
    case cudf::type_id::UINT8: return lookupTyped<uint8_t>(sortedKeys, offsets, probe);
    case cudf::type_id::UINT16: return lookupTyped<uint16_t>(sortedKeys, offsets, probe);
    case cudf::type_id::UINT32: return lookupTyped<uint32_t>(sortedKeys, offsets, probe);
    case cudf::type_id::UINT64: return lookupTyped<uint64_t>(sortedKeys, offsets, probe);
    default: return nullptr;
    }
}

// [0]: first row out of range, [1]: some value has bits outside the offset.
RangeCheck::RangeCheck(const cudf::column_view& offsets, uint64_t limit)
    : bad_(2, gpu::stream(), gpu::memoryResource()) {
    const unsigned long long initial[2] = {~0ull, 0ull};
    GG_CUDA_CHECK(cudaMemcpyAsync(bad_.data(), initial, sizeof(initial), cudaMemcpyHostToDevice,
        gpu::stream().get()));
    auto n = offsets.size();
    auto grid = static_cast<int>((n + BLOCK - 1) / BLOCK);
    // The internal-ID table bits are ignored; plain offsets are below 2^48 anyway.
    rangeKernel<<<grid, BLOCK, 0, gpu::stream().get()>>>(offsets.head<int64_t>(),
        offsets.null_mask(), offsets.offset(), n, limit, (int64_t{1} << 48) - 1, bad_.data());
    GG_CUDA_CHECK(cudaGetLastError());
}

int64_t RangeCheck::finish(bool* allPlain) {
    unsigned long long result[2] = {0, 0};
    GG_CUDA_CHECK(cudaMemcpyAsync(result, bad_.data(), sizeof(result), cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    if (allPlain) {
        *allPlain = result[0] == ~0ull && result[1] == 0;
    }
    return result[0] == ~0ull ? -1 : static_cast<int64_t>(result[0]);
}

int64_t firstOutOfRange(const cudf::column_view& offsets, uint64_t limit, bool* allPlain) {
    if (allPlain) {
        *allPlain = true;
    }
    if (offsets.size() == 0) {
        return -1;
    }
    return RangeCheck(offsets, limit).finish(allPlain);
}

} // namespace creekdb::storage
