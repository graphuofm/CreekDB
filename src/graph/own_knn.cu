#include "graph/own_knn.h"

#include <algorithm>
#include <limits>

#include <cub/block/block_scan.cuh>
#include <thrust/fill.h>
#include <thrust/for_each.h>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"

namespace creekdb::graph {

using namespace detail;

namespace {

// Distances become unsigned keys that sort like the floats: a NaN after every number, an excluded row last.
constexpr uint32_t kExcluded = 0xFFFFFFFFu;
constexpr uint32_t kNaN = 0xFFFFFFFEu;

__device__ __forceinline__ uint32_t orderedKey(float f) {
    if (isnan(f)) return kNaN;
    f += 0.0f; // -0 as +0
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u); // +inf: 0xFF800000, below kNaN
}

__global__ void normsKernel(const float* __restrict__ data, int64_t n, int64_t dim, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int64_t warps = static_cast<int64_t>(gridDim.x) * blockDim.x / 32;
    for (int64_t row = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32; row < n; row += warps) {
        float s = 0;
        for (int64_t j = lane; j < dim; j += 32) {
            float x = data[row * dim + j];
            s = fmaf(x, x, s);
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, o);
        if (lane == 0) out[row] = s;
    }
}

// keys[q * ld + x] for queries q of the batch and rows x of the chunk [rowBase, rowBase + numRows): register-
// tiled, BM queries x BN rows per block, each thread TM x TN of them (strided, so that shared-memory reads and
// global writes are consecutive across a warp), the metric and the filter in the epilogue. Every pair is summed
// over the dimensions in order with one fmaf per dimension (L2: of the difference squared), the same in every
// tile shape (padding adds zeros at the end), so the keys do not depend on which shape the batch got.
// blockIdx.x walks the query tiles: the blocks that share a tile of rows run together and read it once.
template <int BM, int BN, int BK, int TM, int TN, bool SQUARED_DIFFERENCE>
__global__ void __launch_bounds__((BM / TM) * (BN / TN)) distanceKernel(const float* __restrict__ queries,
    const float* __restrict__ qNorms, int64_t numQ, const float* __restrict__ data, const float* __restrict__ norms,
    int64_t rowBase, int64_t numRows, int64_t dim, KnnMetric metric, const uint32_t* __restrict__ filter,
    uint32_t* __restrict__ keys, int64_t ld) {
    constexpr int TX = BN / TN, TY = BM / TM, THREADS = TX * TY;
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];
    const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    const int64_t q0 = static_cast<int64_t>(blockIdx.x) * BM;
    const int64_t tiles = (numRows + BN - 1) / BN;
    for (int64_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
        const int64_t r0 = tile * BN;
        float acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
            for (int j = 0; j < TN; j++) acc[i][j] = 0.f;
        for (int64_t d0 = 0; d0 < dim; d0 += BK) {
#pragma unroll
            for (int e = tid; e < BM * BK; e += THREADS) {
                const int r = e / BK, c = e % BK;
                const int64_t q = q0 + r, d = d0 + c;
                As[c][r] = (q < numQ && d < dim) ? queries[q * dim + d] : 0.f;
            }
#pragma unroll
            for (int e = tid; e < BN * BK; e += THREADS) {
                const int r = e / BK, c = e % BK;
                const int64_t x = r0 + r, d = d0 + c;
                Bs[c][r] = (x < numRows && d < dim) ? data[(rowBase + x) * dim + d] : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < BK; c++) {
                float a[TM], b[TN];
#pragma unroll
                for (int i = 0; i < TM; i++) a[i] = As[c][ty + i * TY];
#pragma unroll
                for (int j = 0; j < TN; j++) b[j] = Bs[c][tx + j * TX];
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < TN; j++) {
                        if constexpr (SQUARED_DIFFERENCE) {
                            const float diff = a[i] - b[j];
                            acc[i][j] = fmaf(diff, diff, acc[i][j]);
                        } else {
                            acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                        }
                    }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < TM; i++) {
            const int64_t q = q0 + ty + i * TY;
            if (q >= numQ) continue;
#pragma unroll
            for (int j = 0; j < TN; j++) {
                const int64_t x = r0 + tx + j * TX;
                if (x >= numRows) continue;
                const int64_t g = rowBase + x;
                uint32_t key;
                if (filter != nullptr && !((filter[g >> 5] >> (g & 31)) & 1u)) {
                    key = kExcluded;
                } else if (SQUARED_DIFFERENCE) {
                    key = orderedKey(acc[i][j]);
                } else if (metric == KnnMetric::INNER_PRODUCT) {
                    key = orderedKey(-acc[i][j]);
                } else {
                    // COSINE. A zero vector has similarity 0 (Kuzu; a NaN norm takes this branch too, as the exact
                    // re-score in vector_index.cu does).
                    const float denom = sqrtf(qNorms[q]) * sqrtf(norms[g]);
                    key = orderedKey(denom > 0.f ? 1.f - acc[i][j] / denom : 1.f);
                }
                keys[q * ld + x] = key;
            }
        }
    }
}

constexpr int kSelectThreads = 256;
constexpr int64_t kStage = 4096; // keys a block selects from shared memory (16 KiB)

// The k smallest keys of each segment [seg * segLen, + segLen) of each row (blockIdx.y) of keysIn, into the
// row's slots [(outSeg0 + seg) * k, + k) of keysOut / idxOut: a radix select (four 8-bit histogram passes find
// the k-th key T), then one ordered pass that keeps every key below T and the first keys equal to T. Equal keys
// keep their order, and the caller lays rows out in index order, so ties go to the lower row. A segment of k or
// fewer keys is copied and padded with excluded slots. idxIn null: the index of position i is idxBase + i.
template <bool STAGED>
__global__ void __launch_bounds__(kSelectThreads) selectKernel(const uint32_t* __restrict__ keysIn,
    const int32_t* __restrict__ idxIn, int64_t ldIn, int64_t rowLen, int64_t segLen, int64_t k, int64_t idxBase,
    uint32_t* __restrict__ keysOut, int32_t* __restrict__ idxOut, int64_t ldOut, int64_t outSeg0) {
    using Scan = cub::BlockScan<uint32_t, kSelectThreads>;
    using Scan64 = cub::BlockScan<unsigned long long, kSelectThreads>;
    __shared__ union {
        typename Scan::TempStorage scan;
        typename Scan64::TempStorage scan64;
    } temp;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t stage[STAGED ? kStage : 1];
    __shared__ uint32_t chosenBin;
    __shared__ int64_t chosenWant;
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.y, seg = blockIdx.x;
    const int64_t start = seg * segLen;
    const int64_t len = min(segLen, rowLen - start);
    const uint32_t* kin = keysIn + row * ldIn + start;
    const int32_t* iin = idxIn != nullptr ? idxIn + row * ldIn + start : nullptr;
    uint32_t* kout = keysOut + row * ldOut + (outSeg0 + seg) * k;
    int32_t* iout = idxOut + row * ldOut + (outSeg0 + seg) * k;
    auto idxAt = [&](int64_t i, uint32_t key) -> int32_t {
        if (key == kExcluded) return -1;
        return iin != nullptr ? iin[i] : static_cast<int32_t>(idxBase + start + i);
    };
    if (len <= k) {
        for (int64_t i = tid; i < k; i += kSelectThreads) {
            if (i < len) {
                const uint32_t key = kin[i];
                kout[i] = key;
                iout[i] = idxAt(i, key);
            } else {
                kout[i] = kExcluded;
                iout[i] = -1;
            }
        }
        return;
    }
    if constexpr (STAGED) {
        for (int64_t i = tid; i < len; i += kSelectThreads) stage[i] = kin[i];
        __syncthreads();
    }
    auto keyAt = [&](int64_t i) -> uint32_t {
        if constexpr (STAGED) {
            return stage[i];
        } else {
            return kin[i];
        }
    };
    uint32_t prefix = 0, mask = 0;
    int64_t want = k; // still to take among the keys that match prefix under mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int64_t i = tid; i < len; i += kSelectThreads) {
            const uint32_t key = keyAt(i);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        const uint32_t count = hist[tid];
        uint32_t inclusive;
        Scan(temp.scan).InclusiveSum(count, inclusive);
        const int64_t below = static_cast<int64_t>(inclusive) - count;
        if (below < want && static_cast<int64_t>(inclusive) >= want) {
            chosenBin = static_cast<uint32_t>(tid);
            chosenWant = want - below;
        }
        __syncthreads();
        prefix |= chosenBin << shift;
        mask |= 0xFFu << shift;
        want = chosenWant;
        __syncthreads();
    }
    const uint32_t threshold = prefix;
    const int64_t takeEqual = want, less = k - want;
    int64_t lessDone = 0, equalDone = 0;
    for (int64_t b = 0; b < len; b += kSelectThreads) {
        const int64_t i = b + tid;
        const uint32_t key = i < len ? keyAt(i) : kExcluded;
        const bool isLess = i < len && key < threshold;
        const bool isEqual = i < len && key == threshold;
        const unsigned long long v = (static_cast<unsigned long long>(isLess) << 32) | (isEqual ? 1ull : 0ull);
        unsigned long long before, total;
        Scan64(temp.scan64).ExclusiveSum(v, before, total);
        if (isLess) {
            const int64_t p = lessDone + static_cast<int64_t>(before >> 32);
            kout[p] = key;
            iout[p] = idxAt(i, key);
        }
        if (isEqual) {
            const int64_t p = equalDone + static_cast<int64_t>(before & 0xFFFFFFFFull);
            if (p < takeEqual) {
                kout[less + p] = key;
                iout[less + p] = idxAt(i, key);
            }
        }
        lessDone += static_cast<int64_t>(total >> 32);
        equalDone += static_cast<int64_t>(total & 0xFFFFFFFFull);
        __syncthreads(); // temp is reused
        if (lessDone >= less && equalDone >= takeEqual) break; // the same in every thread
    }
}

void select(bool staged, const uint32_t* keysIn, const int32_t* idxIn, int64_t ldIn, int64_t rows, int64_t rowLen,
    int64_t segLen, int64_t k, int64_t idxBase, uint32_t* keysOut, int32_t* idxOut, int64_t ldOut, int64_t outSeg0) {
    const int64_t segs = (rowLen + segLen - 1) / segLen;
    dim3 grid(static_cast<unsigned>(segs), static_cast<unsigned>(rows));
    if (staged) {
        selectKernel<true><<<grid, kSelectThreads, 0, stream().get()>>>(
            keysIn, idxIn, ldIn, rowLen, segLen, k, idxBase, keysOut, idxOut, ldOut, outSeg0);
    } else {
        selectKernel<false><<<grid, kSelectThreads, 0, stream().get()>>>(
            keysIn, idxIn, ldIn, rowLen, segLen, k, idxBase, keysOut, idxOut, ldOut, outSeg0);
    }
    checkLaunch();
}

template <int BM, int BN, int BK, int TM, int TN>
void distances(const float* queries, const float* qNorms, int64_t numQ, const float* data, const float* norms,
    int64_t rowBase, int64_t numRows, int64_t dim, KnnMetric metric, const uint32_t* filter, uint32_t* keys,
    int64_t ld) {
    const int64_t tiles = (numRows + BN - 1) / BN;
    dim3 grid(static_cast<unsigned>((numQ + BM - 1) / BM), static_cast<unsigned>(std::min<int64_t>(tiles, 65535)));
    constexpr int threads = (BM / TM) * (BN / TN);
    if (metric == KnnMetric::L2) {
        distanceKernel<BM, BN, BK, TM, TN, true><<<grid, threads, 0, stream().get()>>>(
            queries, qNorms, numQ, data, norms, rowBase, numRows, dim, metric, filter, keys, ld);
    } else {
        distanceKernel<BM, BN, BK, TM, TN, false><<<grid, threads, 0, stream().get()>>>(
            queries, qNorms, numQ, data, norms, rowBase, numRows, dim, metric, filter, keys, ld);
    }
    checkLaunch();
}

int64_t ceilDiv(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

// Segment length: 4096 keys selected from shared memory while k is at most half of it; otherwise a power of two
// of at least 2k, so that every merge round halves the candidates at least.
int64_t segmentLength(int64_t k) {
    int64_t segLen = kStage;
    while (segLen < 2 * k) segLen *= 2;
    return segLen;
}

// Per query, while a chunk of `chunk` rows is merged: its keys, the row of winners (the k kept so far, then k
// per segment of the chunk) and the buffer of the first merge round.
struct Sizes {
    int64_t winners, merge, bytes;
};
Sizes sizesOf(int64_t batch, int64_t chunk, int64_t segLen, int64_t k) {
    Sizes z{};
    z.winners = k * (1 + ceilDiv(chunk, segLen));
    z.merge = ceilDiv(z.winners, segLen) * k;
    z.bytes = batch * (4 * chunk + 8 * z.winners + 8 * z.merge);
    return z;
}

int64_t roundsFor(int64_t length, int64_t segLen, int64_t k) {
    int64_t rounds = 0;
    while (length > k) {
        length = ceilDiv(length, segLen) * k;
        rounds++;
    }
    return rounds;
}

} // namespace

KnnPlan knnPlan(int64_t n, int64_t numQueries, int64_t k, int64_t workspaceBytes) {
    KnnPlan p;
    p.segLen = segmentLength(std::max<int64_t>(k, 1));
    const int64_t segs = std::max<int64_t>(ceilDiv(n, p.segLen), 1);
    // As many queries at once as fit with one segment each (the distance kernel is faster on more queries), then
    // the longest chunk (whole segments) that fits; at least one query and one segment.
    p.batch = std::clamp<int64_t>(workspaceBytes / sizesOf(1, p.segLen, p.segLen, k).bytes, 1,
        std::clamp<int64_t>(numQueries, 1, 65535));
    int64_t lo = 1, hi = segs;
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) / 2;
        if (sizesOf(p.batch, mid * p.segLen, p.segLen, k).bytes <= workspaceBytes) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    p.chunk = lo * p.segLen;
    const Sizes z = sizesOf(p.batch, p.chunk, p.segLen, k);
    p.bytes = z.bytes;
    p.rounds = roundsFor(z.winners, p.segLen, k);
    return p;
}

rmm::device_uvector<float> knnSquaredNorms(const float* data, int64_t n, int64_t dim) {
    auto out = deviceVector<float>(static_cast<size_t>(std::max<int64_t>(n, 0)));
    if (n > 0) {
        normsKernel<<<gridFor(n * 32), kBlock, 0, stream().get()>>>(data, n, dim, out.data());
        checkLaunch();
    }
    return out;
}

void bruteForceKnn(const float* data, const float* norms, int64_t n, int64_t dim, KnnMetric metric,
    const float* queries, int64_t numQueries, int64_t k, const uint32_t* filter, int64_t* neighbors,
    int64_t workspaceBytes) {
    if (numQueries <= 0 || k <= 0) return;
    if (n >= std::numeric_limits<int32_t>::max()) {
        throw RuntimeException("vector search: more than 2^31 - 1 indexed vectors");
    }
    if (n <= 0 || dim <= 0) {
        thrust::fill(policy(), neighbors, neighbors + numQueries * k, int64_t{-1});
        return;
    }
    auto qNorms = metric == KnnMetric::COSINE ? knnSquaredNorms(queries, numQueries, dim) : deviceVector<float>(0);
    const KnnPlan plan = knnPlan(n, numQueries, k, workspaceBytes);
    const int64_t segLen = plan.segLen, batch = plan.batch, chunk = plan.chunk;
    const bool staged = segLen == kStage;
    const Sizes z = sizesOf(batch, chunk, segLen, k);
    auto keys = deviceVector<uint32_t>(static_cast<size_t>(batch * chunk));
    auto winKeys = deviceVector<uint32_t>(static_cast<size_t>(batch * z.winners));
    auto winIdx = deviceVector<int32_t>(static_cast<size_t>(batch * z.winners));
    auto mergeKeys = deviceVector<uint32_t>(static_cast<size_t>(batch * z.merge));
    auto mergeIdx = deviceVector<int32_t>(static_cast<size_t>(batch * z.merge));
    for (int64_t q0 = 0; q0 < numQueries; q0 += batch) {
        const int64_t qb = std::min(batch, numQueries - q0);
        const float* qp = queries + q0 * dim;
        const float* qn = metric == KnnMetric::COSINE ? qNorms.data() + q0 : nullptr;
        // Slots [0, k) of each query's row of winners: the k kept so far (none yet). The chunks come in row order
        // and the kept ones stay in front, so equal keys keep row order through every merge.
        {
            uint32_t* wk = winKeys.data();
            int32_t* wi = winIdx.data();
            const int64_t width = z.winners;
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(qb * k), [=] __device__(int64_t i) {
                    const int64_t at = (i / k) * width + i % k;
                    wk[at] = kExcluded;
                    wi[at] = -1;
                });
        }
        for (int64_t r0 = 0; r0 < n; r0 += chunk) {
            const int64_t rows = std::min(chunk, n - r0);
            // One tile shape per batch size; all sum each pair in the same order (distanceKernel).
            if (qb <= 8) {
                distances<8, 256, 16, 8, 1>(qp, qn, qb, data, norms, r0, rows, dim, metric, filter, keys.data(), chunk);
            } else if (qb <= 32) {
                distances<32, 256, 8, 4, 8>(qp, qn, qb, data, norms, r0, rows, dim, metric, filter, keys.data(), chunk);
            } else {
                distances<128, 128, 8, 8, 8>(qp, qn, qb, data, norms, r0, rows, dim, metric, filter, keys.data(), chunk);
            }
            // The chunk's segments' winners after the kept k, then merge rounds until k remain.
            select(staged, keys.data(), nullptr, chunk, qb, rows, segLen, k, r0, winKeys.data(), winIdx.data(),
                z.winners, 1);
            uint32_t* kIn = winKeys.data();
            int32_t* iIn = winIdx.data();
            uint32_t* kOut = mergeKeys.data();
            int32_t* iOut = mergeIdx.data();
            int64_t length = k * (1 + ceilDiv(rows, segLen)), ld = z.winners, ldOther = z.merge;
            while (length > k) {
                const int64_t next = ceilDiv(length, segLen) * k;
                select(staged, kIn, iIn, ld, qb, length, segLen, k, 0, kOut, iOut, ldOther, 0);
                std::swap(kIn, kOut);
                std::swap(iIn, iOut);
                std::swap(ld, ldOther);
                length = next;
            }
            if (kIn != winKeys.data()) {
                GG_CUDA_CHECK(cudaMemcpy2DAsync(winKeys.data(), z.winners * sizeof(uint32_t), kIn, ld * sizeof(uint32_t),
                    k * sizeof(uint32_t), qb, cudaMemcpyDeviceToDevice, stream().get()));
                GG_CUDA_CHECK(cudaMemcpy2DAsync(winIdx.data(), z.winners * sizeof(int32_t), iIn, ld * sizeof(int32_t),
                    k * sizeof(int32_t), qb, cudaMemcpyDeviceToDevice, stream().get()));
            }
        }
        int64_t* out = neighbors + q0 * k;
        const int32_t* wi = winIdx.data();
        const int64_t width = z.winners;
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(qb * k), [=] __device__(int64_t i) {
                out[i] = static_cast<int64_t>(wi[(i / k) * width + i % k]);
            });
    }
}

} // namespace creekdb::graph
