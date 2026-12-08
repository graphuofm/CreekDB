#pragma once

// Load-balanced iteration over the items of many variable-sized segments (the edges of many
// frontier vertices, the elements of many lists). Segment s owns items [prefix[s], prefix[s+1]).
// Work is assigned by item, so a segment with a million items is spread over many blocks while
// empty segments cost nothing: each block takes a tile of consecutive items, finds the range of
// segments the tile overlaps with one binary search, then each thread finds its item's segment by
// a binary search inside that (small) range.

#include <cstdint>

#include "graph/detail/device_utils.cuh"

namespace creekdb::graph::detail {

// First index i in [first, last) with prefix[i] > x, or last.
__device__ __forceinline__ int64_t upperBound(const int64_t* prefix, int64_t first, int64_t last,
    int64_t x) {
    while (first < last) {
        int64_t mid = first + (last - first) / 2;
        if (prefix[mid] <= x) {
            first = mid + 1;
        } else {
            last = mid;
        }
    }
    return first;
}

constexpr int kItemsPerThread = 4;

template <typename F>
__global__ void segmentItemsKernel(const int64_t* prefix, int64_t numSegments, int64_t begin,
    int64_t end, F f) {
    __shared__ int64_t range[2];
    const int64_t tile = static_cast<int64_t>(blockDim.x) * kItemsPerThread;
    for (int64_t tileStart = begin + static_cast<int64_t>(blockIdx.x) * tile; tileStart < end;
         tileStart += static_cast<int64_t>(gridDim.x) * tile) {
        int64_t tileEnd = tileStart + tile < end ? tileStart + tile : end;
        if (threadIdx.x == 0) {
            int64_t lo = upperBound(prefix, 0, numSegments + 1, tileStart) - 1;
            range[0] = lo;
            range[1] = upperBound(prefix, lo, numSegments + 1, tileEnd - 1) - 1;
        }
        __syncthreads();
        int64_t lo = range[0];
        int64_t hi = range[1];
        for (int64_t item = tileStart + threadIdx.x; item < tileEnd; item += blockDim.x) {
            int64_t segment = upperBound(prefix, lo, hi + 1, item) - 1;
            f(item, segment, item - prefix[segment]);
        }
        __syncthreads();
    }
}

// Calls f(item, segment, rankInSegment) for every item in [begin, end), where prefix (size
// numSegments + 1, non-decreasing, prefix[0] = 0) delimits the segments. Asynchronous.
template <typename F>
void forEachSegmentItem(const int64_t* prefix, int64_t numSegments, int64_t begin, int64_t end,
    F f) {
    if (end <= begin) {
        return;
    }
    int64_t tile = int64_t{kBlock} * kItemsPerThread;
    int64_t tiles = (end - begin + tile - 1) / tile;
    unsigned grid = static_cast<unsigned>(tiles < (int64_t{1} << 20) ? tiles : (int64_t{1} << 20));
    segmentItemsKernel<<<grid, kBlock, 0, stream().get()>>>(prefix, numSegments, begin, end, f);
    checkLaunch();
}

} // namespace creekdb::graph::detail
