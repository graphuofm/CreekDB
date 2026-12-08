#pragma once

// Warp cooperation for kernels whose threads take consecutive work numbers (TE-10, TM-14): the first lane
// of a warp searches the offsets, the others read the answer. Block sizes must be multiples of 32.

#include <cstdint>

namespace creekdb::temporal::detail {

// The last index in [lo, hi] with offset[index] <= j.
__device__ inline int64_t lastAtOrBelow(const int64_t* offset, int64_t lo, int64_t hi, int64_t j) {
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (offset[mid] <= j) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// The items of the warp's first and last work number base and min(base + 31, total - 1): each lane then
// searches just that span (usually one item). keyAt maps a work number to a value of `offset`.
struct WarpSpan {
    int64_t first, last;
};
template<typename Key>
__device__ inline WarpSpan warpSpan(const int64_t* offset, int64_t maxIndex, int64_t base, int64_t total, Key keyAt) {
    int64_t first = 0, last = 0;
    if ((threadIdx.x & 31) == 0) {
        const int64_t top = base + 31 < total ? base + 31 : total - 1;
        first = lastAtOrBelow(offset, 0, maxIndex, keyAt(base));
        last = lastAtOrBelow(offset, first, maxIndex, keyAt(top));
    }
    return WarpSpan{__shfl_sync(0xffffffffu, first, 0), __shfl_sync(0xffffffffu, last, 0)};
}

} // namespace creekdb::temporal::detail

// The whole warp steps through `total` in stride.
#define GG_TEMPORAL_WARP_STRIDE(base, total)                                                                 \
    for (int64_t base = static_cast<int64_t>(blockIdx.x) * blockDim.x + (threadIdx.x & ~31u); base < (total); \
         base += static_cast<int64_t>(blockDim.x) * gridDim.x)
