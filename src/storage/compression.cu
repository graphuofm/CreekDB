#include "storage/temporal_codec.h"
#include "storage/compression.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "storage/column_util.h"

namespace creekdb::storage {

namespace {

using cudf::size_type;
using uint128 = unsigned __int128;
using int128 = __int128;

constexpr int BLOCK = 256;
constexpr size_type MIN_ROWS = 256;

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

int gridFor(int64_t n) {
    return static_cast<int>((n + BLOCK - 1) / BLOCK);
}

// The integer type of the same width holding a fixed-width column's bits, and whether it is signed.
// DECIMAL128 (and INT128) stays as it is: there is no cuDF integer type that wide.
bool integerView(cudf::data_type t, cudf::data_type& as, bool& isSigned) {
    using cudf::type_id;
    isSigned = true;
    switch (t.id()) {
    case type_id::INT8:
    case type_id::INT16:
    case type_id::INT32:
    case type_id::INT64: as = t; return true;
    case type_id::UINT8:
    case type_id::UINT16:
    case type_id::UINT32:
    case type_id::UINT64: as = t; isSigned = false; return true;
    case type_id::BOOL8: as = cudf::data_type{type_id::UINT8}; isSigned = false; return true;
    case type_id::TIMESTAMP_DAYS:
    case type_id::DECIMAL32: as = cudf::data_type{type_id::INT32}; return true;
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
    case type_id::DECIMAL64: as = cudf::data_type{type_id::INT64}; return true;
    case type_id::DECIMAL128: as = t; return true;
    default: return false;
    }
}

template<typename T>
__device__ uint64_t asBits(T v, bool isSigned) {
    return isSigned ? static_cast<uint64_t>(static_cast<int64_t>(v)) : static_cast<uint64_t>(v);
}

// ------------------------------------------------------------ bit packing

// Packs (value - base) of every row into `width` bits at position row * width; rows that are not
// valid in `mask` store 0.
template<typename T>
__global__ void packKernel(const T* values, const cudf::bitmask_type* mask, size_type maskOffset,
    size_type n, bool isSigned, uint64_t base, int width, unsigned long long* words) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || width == 0) {
        return;
    }
    uint64_t delta = 0;
    if (!mask || cudf::bit_is_set(mask, i + maskOffset)) {
        delta = asBits(values[i], isSigned) - base;
    }
    auto bit = static_cast<uint64_t>(i) * width;
    auto word = bit / 64;
    auto shift = static_cast<int>(bit % 64);
    atomicOr(&words[word], static_cast<unsigned long long>(delta << shift));
    if (shift + width > 64) {
        atomicOr(&words[word + 1], static_cast<unsigned long long>(delta >> (64 - shift)));
    }
}

__device__ uint64_t unpack(const unsigned long long* words, size_type i, int width) {
    if (width == 0) {
        return 0;
    }
    auto bit = static_cast<uint64_t>(i) * width;
    auto word = bit / 64;
    auto shift = static_cast<int>(bit % 64);
    uint64_t v = words[word] >> shift;
    if (shift + width > 64) {
        v |= static_cast<uint64_t>(words[word + 1]) << (64 - shift);
    }
    return width == 64 ? v : v & ((uint64_t{1} << width) - 1);
}

template<typename T>
__global__ void unpackKernel(const unsigned long long* words, size_type n, uint64_t base, int width,
    T* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = static_cast<T>(unpack(words, i, width) + base);
    }
}

// 128-bit values (INT128): the same, with up to 128 bits per value (three words at most).
__global__ void pack128Kernel(const int128* values, const cudf::bitmask_type* mask,
    size_type maskOffset, size_type n, uint64_t baseLo, uint64_t baseHi, int width,
    unsigned long long* words) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || width == 0) {
        return;
    }
    uint128 delta = 0;
    if (!mask || cudf::bit_is_set(mask, i + maskOffset)) {
        delta = static_cast<uint128>(values[i]) - ((static_cast<uint128>(baseHi) << 64) | baseLo);
    }
    auto bit = static_cast<uint64_t>(i) * width;
    auto word = bit / 64;
    auto shift = static_cast<int>(bit % 64);
    atomicOr(&words[word], static_cast<unsigned long long>(delta << shift));
    if (shift + width > 64) {
        atomicOr(&words[word + 1], static_cast<unsigned long long>(delta >> (64 - shift)));
    }
    if (shift + width > 128) {
        atomicOr(&words[word + 2], static_cast<unsigned long long>(delta >> (128 - shift)));
    }
}

__global__ void unpack128Kernel(const unsigned long long* words, size_type n, uint64_t baseLo,
    uint64_t baseHi, int width, int128* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    auto bit = static_cast<uint64_t>(i) * width;
    auto word = bit / 64;
    auto shift = static_cast<int>(bit % 64);
    uint128 v = static_cast<uint128>(words[word]) >> shift;
    if (shift + width > 64) {
        v |= static_cast<uint128>(words[word + 1]) << (64 - shift);
    }
    if (shift + width > 128) {
        v |= static_cast<uint128>(words[word + 2]) << (128 - shift);
    }
    if (width < 128) {
        v &= (static_cast<uint128>(1) << width) - 1;
    }
    out[i] = static_cast<int128>(v + ((static_cast<uint128>(baseHi) << 64) | baseLo));
}

template<typename T>
__global__ void fillKernel(size_type n, T value, T* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = value;
    }
}

__global__ void fill128Kernel(size_type n, uint64_t lo, uint64_t hi, int128* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = static_cast<int128>((static_cast<uint128>(hi) << 64) | lo);
    }
}

int bitWidth(uint128 range) {
    int w = 0;
    while (range) {
        w++;
        range >>= 1;
    }
    return w;
}

size_t packedBytes(size_type n, int width) {
    // Spare words so that unpack may read words[word + 1] and [word + 2] safely.
    return ((static_cast<size_t>(n) * width + 63) / 64 + 2) * 8;
}

rmm::device_buffer zeroed(size_t bytes) {
    rmm::device_buffer b(bytes, gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemsetAsync(b.data(), 0, b.size(), gpu::stream().get()));
    return b;
}

// Packs `n` values at `values` (already past the view's offset); `mask` is indexed from maskOffset.
template<typename T>
void launchPack(const void* values, const cudf::bitmask_type* mask, size_type maskOffset,
    size_type n, bool isSigned, uint64_t base, int width, rmm::device_buffer& packed) {
    packKernel<T><<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(static_cast<const T*>(values), mask,
        maskOffset, n, isSigned, base, width, static_cast<unsigned long long*>(packed.data()));
    GG_CUDA_CHECK(cudaGetLastError());
}

void packBySize(int size, const void* values, const cudf::bitmask_type* mask, size_type maskOffset,
    size_type n, bool isSigned, uint64_t base, int width, rmm::device_buffer& packed) {
    switch (size) {
    case 1:
        isSigned ? launchPack<int8_t>(values, mask, maskOffset, n, true, base, width, packed)
                 : launchPack<uint8_t>(values, mask, maskOffset, n, false, base, width, packed);
        break;
    case 2:
        isSigned ? launchPack<int16_t>(values, mask, maskOffset, n, true, base, width, packed)
                 : launchPack<uint16_t>(values, mask, maskOffset, n, false, base, width, packed);
        break;
    case 4:
        isSigned ? launchPack<int32_t>(values, mask, maskOffset, n, true, base, width, packed)
                 : launchPack<uint32_t>(values, mask, maskOffset, n, false, base, width, packed);
        break;
    default:
        isSigned ? launchPack<int64_t>(values, mask, maskOffset, n, true, base, width, packed)
                 : launchPack<uint64_t>(values, mask, maskOffset, n, false, base, width, packed);
        break;
    }
}

template<typename T>
void launchUnpack(const CompressedColumn& c, void* out) {
    unpackKernel<T><<<gridFor(c.size), BLOCK, 0, gpu::stream().get()>>>(
        static_cast<const unsigned long long*>(c.packed.data()), c.size,
        static_cast<uint64_t>(c.base), c.width, static_cast<T*>(out));
    GG_CUDA_CHECK(cudaGetLastError());
}

template<typename T>
uint128 scalarBits(const cudf::scalar& s, bool isSigned) {
    auto v = static_cast<const cudf::numeric_scalar<T>&>(s).value(gpu::stream());
    return isSigned ? static_cast<uint128>(static_cast<int128>(v)) : static_cast<uint128>(v);
}

uint128 scalarBits(const cudf::scalar& s, bool isSigned) {
    using cudf::type_id;
    switch (s.type().id()) {
    case type_id::INT8: return scalarBits<int8_t>(s, isSigned);
    case type_id::INT16: return scalarBits<int16_t>(s, isSigned);
    case type_id::INT32: return scalarBits<int32_t>(s, isSigned);
    case type_id::INT64: return scalarBits<int64_t>(s, isSigned);
    case type_id::UINT8: return scalarBits<uint8_t>(s, isSigned);
    case type_id::UINT16: return scalarBits<uint16_t>(s, isSigned);
    case type_id::UINT32: return scalarBits<uint32_t>(s, isSigned);
    case type_id::UINT64: return scalarBits<uint64_t>(s, isSigned);
    case type_id::DECIMAL128:
        return static_cast<uint128>(
            static_cast<const cudf::fixed_point_scalar<numeric::decimal128>&>(s).value(gpu::stream()));
    default: throw InternalException("compression: unexpected scalar type");
    }
}

// ------------------------------------------------------------ ALP

template<typename T>
__device__ T pow10Pos(int i) {
    switch (i) {
    case 0: return T(1e0); case 1: return T(1e1); case 2: return T(1e2); case 3: return T(1e3);
    case 4: return T(1e4); case 5: return T(1e5); case 6: return T(1e6); case 7: return T(1e7);
    case 8: return T(1e8); case 9: return T(1e9); case 10: return T(1e10); case 11: return T(1e11);
    case 12: return T(1e12); case 13: return T(1e13); case 14: return T(1e14); case 15: return T(1e15);
    case 16: return T(1e16); case 17: return T(1e17); default: return T(1e18);
    }
}

template<typename T>
__device__ T pow10Neg(int i) {
    switch (i) {
    case 0: return T(1e0); case 1: return T(1e-1); case 2: return T(1e-2); case 3: return T(1e-3);
    case 4: return T(1e-4); case 5: return T(1e-5); case 6: return T(1e-6); case 7: return T(1e-7);
    case 8: return T(1e-8); case 9: return T(1e-9); case 10: return T(1e-10); case 11: return T(1e-11);
    case 12: return T(1e-12); case 13: return T(1e-13); case 14: return T(1e-14); case 15: return T(1e-15);
    case 16: return T(1e-16); case 17: return T(1e-17); default: return T(1e-18);
    }
}

template<typename T>
struct BitsOf;
template<>
struct BitsOf<double> { using type = uint64_t; };
template<>
struct BitsOf<float> { using type = uint32_t; };

template<typename T>
__device__ typename BitsOf<T>::type bitsOf(T v) {
    union {
        T value;
        typename BitsOf<T>::type bits;
    } u;
    u.value = v;
    return u.bits;
}

template<typename T>
__device__ T alpDecode(int64_t n, int e, int f) {
    return static_cast<T>(n) * pow10Pos<T>(f) * pow10Neg<T>(e);
}

// The integer for v under (e, f); false when v does not come back bit-identical.
template<typename T>
__device__ bool alpEncode(T v, int e, int f, int64_t& n) {
    T d = v * pow10Pos<T>(e) * pow10Neg<T>(f);
    const T limit = sizeof(T) == 8 ? T(9007199254740992.0) : T(16777216.0);
    if (!(d >= -limit && d <= limit)) {
        return false; // too large, infinite or NaN
    }
    n = static_cast<int64_t>(d + (d >= T(0) ? T(0.5) : T(-0.5)));
    return bitsOf(alpDecode<T>(n, e, f)) == bitsOf(v);
}

// For every (e, f) with f <= e: exceptions and range of the integers over the sampled rows.
template<typename T>
__global__ void alpSampleKernel(const T* values, const cudf::bitmask_type* mask, size_type maskOffset,
    size_type n, size_type stride, int numCombos, const int8_t* es, const int8_t* fs, int* exceptions,
    int64_t* minima, int64_t* maxima) {
    auto combo = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (combo >= numCombos) {
        return;
    }
    int bad = 0;
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    for (size_type i = 0; i < n; i += stride) {
        if (mask && !cudf::bit_is_set(mask, i + maskOffset)) {
            continue;
        }
        int64_t x;
        if (alpEncode<T>(values[i], es[combo], fs[combo], x)) {
            lo = x < lo ? x : lo;
            hi = x > hi ? x : hi;
        } else {
            bad++;
        }
    }
    exceptions[combo] = bad;
    minima[combo] = lo;
    maxima[combo] = hi;
}

// out[i] = the integer, ok[i] = valid and encodable, exception[i] = valid and not encodable.
template<typename T>
__global__ void alpEncodeKernel(const T* values, const cudf::bitmask_type* mask, size_type maskOffset,
    size_type n, int e, int f, int64_t* out, bool* ok, bool* exception) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    bool valid = !mask || cudf::bit_is_set(mask, i + maskOffset);
    int64_t x = 0;
    bool encoded = valid && alpEncode<T>(values[i], e, f, x);
    out[i] = encoded ? x : 0;
    ok[i] = encoded;
    exception[i] = valid && !encoded;
}

template<typename T>
__global__ void alpDecodeKernel(const unsigned long long* words, size_type n, uint64_t base,
    int width, int e, int f, T* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = alpDecode<T>(static_cast<int64_t>(unpack(words, i, width) + base), e, f);
    }
}

template<typename T>
__global__ void patchKernel(const size_type* positions, const T* values, size_type n, T* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[positions[i]] = values[i];
    }
}

template<typename T>
std::unique_ptr<CompressedColumn> compressAlp(const cudf::column_view& column) {
    auto n = column.size();
    const T* values = column.head<T>() + column.offset();
    const int maxE = sizeof(T) == 8 ? 18 : 10;
    std::vector<int8_t> es, fs;
    for (int e = 0; e <= maxE; e++) {
        for (int f = 0; f <= e; f++) {
            es.push_back(static_cast<int8_t>(e));
            fs.push_back(static_cast<int8_t>(f));
        }
    }
    auto numCombos = static_cast<int>(es.size());
    auto stride = std::max<size_type>(1, n / 1024);
    rmm::device_uvector<int8_t> dE(es.size(), gpu::stream(), mr()), dF(fs.size(), gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemcpyAsync(dE.data(), es.data(), es.size(), cudaMemcpyHostToDevice, gpu::stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(dF.data(), fs.data(), fs.size(), cudaMemcpyHostToDevice, gpu::stream().get()));
    rmm::device_uvector<int> dBad(es.size(), gpu::stream(), mr());
    rmm::device_uvector<int64_t> dLo(es.size(), gpu::stream(), mr()), dHi(es.size(), gpu::stream(), mr());
    alpSampleKernel<T><<<gridFor(numCombos), BLOCK, 0, gpu::stream().get()>>>(values,
        column.null_mask(), column.offset(), n, stride, numCombos, dE.data(), dF.data(), dBad.data(),
        dLo.data(), dHi.data());
    GG_CUDA_CHECK(cudaGetLastError());
    std::vector<int> bad(es.size());
    std::vector<int64_t> lo(es.size()), hi(es.size());
    GG_CUDA_CHECK(cudaMemcpyAsync(bad.data(), dBad.data(), bad.size() * sizeof(int), cudaMemcpyDeviceToHost, gpu::stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(lo.data(), dLo.data(), lo.size() * 8, cudaMemcpyDeviceToHost, gpu::stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(hi.data(), dHi.data(), hi.size() * 8, cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    // The exponents with the smallest estimated size over the sample.
    int best = -1;
    uint64_t bestBits = UINT64_MAX;
    for (int c = 0; c < numCombos; c++) {
        auto width = hi[c] >= lo[c] ? bitWidth(static_cast<uint128>(static_cast<uint64_t>(hi[c]) -
                                                                    static_cast<uint64_t>(lo[c])))
                                    : 0;
        auto rows = static_cast<uint64_t>((n + stride - 1) / stride);
        auto cost = rows * static_cast<uint64_t>(width) + static_cast<uint64_t>(bad[c]) * (sizeof(T) * 8 + 32);
        if (cost < bestBits) {
            bestBits = cost;
            best = c;
        }
    }
    int e = es[best], f = fs[best];
    rmm::device_uvector<int64_t> encoded(n, gpu::stream(), mr());
    rmm::device_uvector<bool> ok(n, gpu::stream(), mr()), isException(n, gpu::stream(), mr());
    alpEncodeKernel<T><<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(values, column.null_mask(),
        column.offset(), n, e, f, encoded.data(), ok.data(), isException.data());
    GG_CUDA_CHECK(cudaGetLastError());
    cudf::column_view okView(cudf::data_type{cudf::type_id::BOOL8}, n, ok.data(), nullptr, 0);
    auto [okMask, okNulls] = cudf::bools_to_mask(okView, gpu::stream(), mr());
    if (okNulls == n) {
        return nullptr; // nothing encodes
    }
    cudf::column_view encodedView(cudf::data_type{cudf::type_id::INT64}, n, encoded.data(),
        static_cast<const cudf::bitmask_type*>(okMask->data()), okNulls);
    auto [mn, mx] = cudf::minmax(encodedView, gpu::stream(), mr());
    auto base = static_cast<uint64_t>(static_cast<const cudf::numeric_scalar<int64_t>&>(*mn).value(gpu::stream()));
    auto top = static_cast<uint64_t>(static_cast<const cudf::numeric_scalar<int64_t>&>(*mx).value(gpu::stream()));
    int width = bitWidth(static_cast<uint128>(top - base));

    auto out = std::make_unique<CompressedColumn>();
    out->kind = CompressedColumn::Kind::ALP;
    out->type = column.type();
    out->size = n;
    out->nullCount = column.null_count();
    out->base = base;
    out->width = static_cast<uint8_t>(width);
    out->alpE = static_cast<int8_t>(e);
    out->alpF = static_cast<int8_t>(f);
    out->packed = zeroed(packedBytes(n, width));
    launchPack<int64_t>(encoded.data(), static_cast<const cudf::bitmask_type*>(okMask->data()), 0, n,
        true, base, width, out->packed);
    // The exception block.
    cudf::column_view exceptionView(cudf::data_type{cudf::type_id::BOOL8}, n, isException.data(), nullptr, 0);
    auto iota = sequenceColumn(0, n);
    auto positions32 = cudf::cast(iota->view(), cudf::data_type{cudf::type_id::INT32}, gpu::stream(), mr());
    cudf::column_view raw(column.type(), n, values, nullptr, 0);
    auto hits = cudf::apply_boolean_mask(cudf::table_view({positions32->view(), raw}), exceptionView,
        gpu::stream(), mr());
    auto cols = hits->release();
    out->exceptionPositions = std::move(cols[0]);
    out->exceptionValues = std::move(cols[1]);
    return out;
}

// ------------------------------------------------------------ strings and fixed width

// lengths[i] = offsets[i + 1] - offsets[i]
template<typename O>
__global__ void lengthsKernel(const O* offsets, size_type n, int32_t* lengths) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        lengths[i] = static_cast<int32_t>(offsets[i + 1] - offsets[i]);
    }
}

// Packs row lengths; returns the buffer, sets `width`.
rmm::device_buffer packLengths(const int32_t* offsets, size_type n, uint8_t& widthOut) {
    rmm::device_uvector<int32_t> lengths(n, gpu::stream(), mr());
    lengthsKernel<int32_t><<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(offsets, n, lengths.data());
    GG_CUDA_CHECK(cudaGetLastError());
    cudf::column_view lengthView(cudf::data_type{cudf::type_id::INT32}, n, lengths.data(), nullptr, 0);
    auto [mn, mx] = cudf::minmax(lengthView, gpu::stream(), mr());
    (void)mn;
    int width = bitWidth(static_cast<uint128>(static_cast<uint32_t>(
        static_cast<const cudf::numeric_scalar<int32_t>&>(*mx).value(gpu::stream()))));
    widthOut = static_cast<uint8_t>(width);
    auto packed = zeroed(packedBytes(n, width));
    launchPack<int32_t>(lengths.data(), nullptr, 0, n, false, 0, width, packed);
    return packed;
}

__global__ void offsetsKernel(const unsigned long long* words, size_type n, int width, int32_t* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = static_cast<int32_t>(unpack(words, i, width));
    }
}

// The inverse of packLengths: n + 1 offsets starting at `first`, by a parallel prefix sum.
std::unique_ptr<cudf::column> rebuildOffsets(const rmm::device_buffer& packed, size_type n, int width,
    int32_t first) {
    rmm::device_uvector<int32_t> lengths(n + 1, gpu::stream(), mr());
    if (n > 0) {
        offsetsKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(
            static_cast<const unsigned long long*>(packed.data()), n, width, lengths.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    lengths.set_element_to_zero_async(n, gpu::stream());
    cudf::column_view view(cudf::data_type{cudf::type_id::INT32}, n + 1, lengths.data(), nullptr, 0);
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream(), mr());
    auto scan = cudf::scan(view, *cudf::make_sum_aggregation<cudf::scan_aggregation>(),
        cudf::scan_type::INCLUSIVE, cudf::null_policy::INCLUDE, gpu::stream(), mr());
    // offsets[0] = first, offsets[i] = first + sum of lengths[0 .. i - 1]
    auto shifted = cudf::shift(scan->view(), 1, zero, gpu::stream(), mr());
    if (first != 0) {
        cudf::numeric_scalar<int32_t> add(first, true, gpu::stream(), mr());
        return cudf::binary_operation(shifted->view(), add, cudf::binary_operator::ADD,
            cudf::data_type{cudf::type_id::INT32}, gpu::stream(), mr());
    }
    return shifted;
}

size_t maskBytes(const cudf::column_view& column) {
    return column.null_count() > 0 ? cudf::bitmask_allocation_size_bytes(column.size()) : 0;
}

// Compresses a fixed-width or string column; PLAIN (a copy) when no encoding is smaller.
std::unique_ptr<CompressedColumn> compressAny(const cudf::column_view& column);

std::unique_ptr<CompressedColumn> finish(std::unique_ptr<CompressedColumn> out,
    const cudf::column_view& column) {
    if (column.null_count() > 0) {
        out->nullMask = cudf::copy_bitmask(column, gpu::stream(), mr());
    }
    return out;
}

template<typename T>
__global__ void bitsDifferKernel(const T* values, const cudf::bitmask_type* mask, size_type maskOffset,
    size_type n, T reference, int* differs) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || (mask && !cudf::bit_is_set(mask, i + maskOffset))) {
        return;
    }
    if (bitsOf(values[i]) != bitsOf(reference)) {
        atomicExch(differs, 1);
    }
}

// CONSTANT for a floating column whose valid rows all have the same bits.
template<typename T>
std::unique_ptr<CompressedColumn> compressConstantFloat(const cudf::column_view& column) {
    auto [mn, mx] = cudf::minmax(column, gpu::stream(), mr());
    auto& lo = static_cast<const cudf::numeric_scalar<T>&>(*mn);
    auto& hi = static_cast<const cudf::numeric_scalar<T>&>(*mx);
    if (!lo.is_valid(gpu::stream()) || !hi.is_valid(gpu::stream()) ||
        lo.value(gpu::stream()) != hi.value(gpu::stream())) {
        return nullptr;
    }
    T reference = lo.value(gpu::stream());
    rmm::device_scalar<int> differs(gpu::stream(), mr());
    differs.set_value_to_zero_async(gpu::stream());
    bitsDifferKernel<T><<<gridFor(column.size()), BLOCK, 0, gpu::stream().get()>>>(
        column.head<T>() + column.offset(), column.null_mask(), column.offset(), column.size(),
        reference, differs.data());
    GG_CUDA_CHECK(cudaGetLastError());
    if (differs.value(gpu::stream())) {
        return nullptr;
    }
    auto out = std::make_unique<CompressedColumn>();
    out->kind = CompressedColumn::Kind::CONSTANT;
    out->type = column.type();
    out->size = column.size();
    out->nullCount = column.null_count();
    typename BitsOf<T>::type bits;
    std::memcpy(&bits, &reference, sizeof(T));
    out->base = bits;
    return out;
}

std::unique_ptr<CompressedColumn> compressFixed(const cudf::column_view& column,
    cudf::data_type as, bool isSigned) {
    auto n = column.size();
    auto typeWidth = cudf::size_of(column.type());
    auto view = cudf::column_view(as, n, column.head(), column.null_mask(), column.null_count(),
        column.offset());
    auto [mn, mx] = cudf::minmax(view, gpu::stream(), mr());
    auto lo = scalarBits(*mn, isSigned);
    auto hi = scalarBits(*mx, isSigned);
    auto out = std::make_unique<CompressedColumn>();
    out->type = column.type();
    out->size = n;
    out->nullCount = column.null_count();
    out->base = lo;
    int width = bitWidth(hi - lo);
    if (width == 0) {
        out->kind = CompressedColumn::Kind::CONSTANT;
        return out;
    }
    out->kind = CompressedColumn::Kind::BITPACK;
    out->width = static_cast<uint8_t>(width);
    out->packed = zeroed(packedBytes(n, width));
    auto values = column.head<char>() + static_cast<size_t>(column.offset()) * typeWidth;
    if (typeWidth == 16) {
        pack128Kernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(
            reinterpret_cast<const int128*>(values), column.null_mask(), column.offset(), n,
            static_cast<uint64_t>(lo), static_cast<uint64_t>(lo >> 64), width,
            static_cast<unsigned long long*>(out->packed.data()));
        GG_CUDA_CHECK(cudaGetLastError());
    } else {
        packBySize(typeWidth, values, column.null_mask(), column.offset(), n, isSigned,
            static_cast<uint64_t>(lo), width, out->packed);
    }
    return out;
}

std::unique_ptr<CompressedColumn> compressStrings(const cudf::column_view& column) {
    auto n = column.size();
    cudf::strings_column_view strings(column);
    auto plainBytes = strings.chars_size(gpu::stream()) +
                      (static_cast<size_t>(n) + 1) * cudf::size_of(strings.offsets().type());
    std::unique_ptr<CompressedColumn> best;
    auto distinct = cudf::distinct_count(column, cudf::null_policy::EXCLUDE,
        cudf::nan_policy::NAN_IS_VALID, gpu::stream());
    if (static_cast<int64_t>(distinct) * 4 <= n) {
        auto keys = cudf::distinct(cudf::table_view({column}), {0},
            cudf::duplicate_keep_option::KEEP_ANY, cudf::null_equality::EQUAL,
            cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
        auto nonNull = cudf::drop_nulls(keys->view(), {0}, gpu::stream(), mr());
        auto sorted = cudf::sort(nonNull->view(), {}, {}, gpu::stream(), mr());
        auto codes = cudf::lower_bound(sorted->view(), cudf::table_view({column}),
            {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
        int width = bitWidth(static_cast<uint128>(std::max<int64_t>(distinct, 1) - 1));
        auto dict = std::move(sorted->release()[0]);
        auto size = packedBytes(n, width) + dict->alloc_size();
        if (size < plainBytes) {
            best = std::make_unique<CompressedColumn>();
            best->kind = CompressedColumn::Kind::DICT;
            best->width = static_cast<uint8_t>(width);
            best->packed = zeroed(packedBytes(n, width));
            // Codes of NULL rows pack as 0 (the mask hides them).
            launchPack<int32_t>(codes->view().head(), column.null_mask(), column.offset(), n, false, 0,
                width, best->packed);
            best->dictionary = std::move(dict);
        }
    }
    if (!best && strings.offsets().type().id() == cudf::type_id::INT32 && column.offset() == 0) {
        uint8_t width = 0;
        auto packed = packLengths(strings.offsets().data<int32_t>(), n, width);
        auto charBytes = static_cast<size_t>(strings.chars_size(gpu::stream()));
        if (packed.size() + charBytes < plainBytes) {
            best = std::make_unique<CompressedColumn>();
            best->kind = CompressedColumn::Kind::STRING_LENGTHS;
            best->width = width;
            best->packed = std::move(packed);
            best->chars = rmm::device_buffer(strings.chars_begin(gpu::stream()), charBytes, gpu::stream(), mr());
        }
    }
    if (!best) {
        return nullptr;
    }
    best->type = column.type();
    best->size = n;
    best->nullCount = column.null_count();
    return best;
}

std::unique_ptr<CompressedColumn> plainCopy(const cudf::column_view& column) {
    auto out = std::make_unique<CompressedColumn>();
    out->kind = CompressedColumn::Kind::PLAIN;
    out->type = column.type();
    out->size = column.size();
    out->nullCount = column.null_count();
    out->plain = std::make_unique<cudf::column>(column, gpu::stream(), mr());
    return out;
}

std::unique_ptr<CompressedColumn> compressNested(const cudf::column_view& column) {
    auto out = std::make_unique<CompressedColumn>();
    out->type = column.type();
    out->size = column.size();
    out->nullCount = column.null_count();
    if (column.type().id() == cudf::type_id::STRUCT) {
        out->kind = CompressedColumn::Kind::STRUCT;
        for (int i = 0; i < column.num_children(); i++) {
            out->children.push_back(compressAny(column.child(i)));
        }
    } else {
        cudf::lists_column_view lists(column);
        out->kind = CompressedColumn::Kind::LIST;
        if (column.size() > 0) {
            auto offsets = lists.offsets();
            int32_t first = 0;
            GG_CUDA_CHECK(cudaMemcpyAsync(&first, offsets.data<int32_t>(), 4, cudaMemcpyDeviceToHost, gpu::stream().get()));
            gpu::stream().sync();
            out->firstOffset = first;
            out->packed = packLengths(offsets.data<int32_t>(), column.size(), out->width);
        }
        out->children.push_back(compressAny(lists.child()));
    }
    return out;
}

std::unique_ptr<CompressedColumn> tryCompressFlat(const cudf::column_view& column) {
    auto n = column.size();
    if (n == 0 || column.null_count() == n) {
        // Every row NULL (or none): only the mask is needed. Nested columns keep their children.
        if (column.type().id() == cudf::type_id::LIST || column.type().id() == cudf::type_id::STRUCT) {
            return nullptr;
        }
        auto out = std::make_unique<CompressedColumn>();
        out->kind = CompressedColumn::Kind::CONSTANT;
        out->type = column.type();
        out->size = n;
        out->nullCount = column.null_count();
        return out;
    }
    cudf::data_type as;
    bool isSigned = false;
    if (integerView(column.type(), as, isSigned)) {
        auto fixed = compressFixed(column, as, isSigned);
        // tstorage hook (TK-05): differences beat a frame of reference on ordered times.
        if (fixed->kind == CompressedColumn::Kind::BITPACK) {
            if (auto delta = encodeTimeDelta(column); delta && delta->bytes() + column.null_count() / 8 < fixed->bytes()) {
                auto out = std::make_unique<CompressedColumn>();
                out->kind = CompressedColumn::Kind::DELTA;
                out->type = column.type();
                out->size = column.size();
                out->width = delta->width;
                out->base = static_cast<uint64_t>(delta->first);
                out->packed = std::move(delta->packed);
                return out;
            }
        }
        return fixed;
    }
    switch (column.type().id()) {
    case cudf::type_id::FLOAT64:
        if (auto c = compressConstantFloat<double>(column)) {
            return c;
        }
        return compressAlp<double>(column);
    case cudf::type_id::FLOAT32:
        if (auto c = compressConstantFloat<float>(column)) {
            return c;
        }
        return compressAlp<float>(column);
    case cudf::type_id::STRING: return compressStrings(column);
    default: return nullptr;
    }
}

std::unique_ptr<CompressedColumn> compressAny(const cudf::column_view& column) {
    auto id = column.type().id();
    std::unique_ptr<CompressedColumn> out;
    if ((id == cudf::type_id::LIST || id == cudf::type_id::STRUCT) && column.offset() == 0 &&
        column.size() > 0) {
        out = compressNested(column);
    } else {
        out = tryCompressFlat(column);
    }
    if (!out) {
        return plainCopy(column);
    }
    return finish(std::move(out), column);
}

size_t plainBytesOf(const cudf::column_view& column) {
    auto id = column.type().id();
    size_t own = maskBytes(column);
    if (column.size() == 0) {
        return own; // an empty column may have no children: the empty list child of a nested column
    }
    if (id == cudf::type_id::STRING) {
        cudf::strings_column_view strings(column);
        return own + static_cast<size_t>(strings.chars_size(gpu::stream())) +
               (static_cast<size_t>(column.size()) + 1) * cudf::size_of(strings.offsets().type());
    }
    if (id == cudf::type_id::LIST || id == cudf::type_id::STRUCT) {
        for (int i = 0; i < column.num_children(); i++) {
            own += plainBytesOf(column.child(i));
        }
        return own;
    }
    return own + static_cast<size_t>(column.size()) * cudf::size_of(column.type());
}

template<typename T>
void launchFill(size_type n, T value, void* out) {
    fillKernel<T><<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(n, value, static_cast<T*>(out));
    GG_CUDA_CHECK(cudaGetLastError());
}

} // namespace

size_t CompressedColumn::bytes() const {
    auto total = nullMask.size() + packed.size() + chars.size();
    if (dictionary) {
        total += dictionary->alloc_size();
    }
    if (exceptionPositions) {
        total += exceptionPositions->alloc_size() + exceptionValues->alloc_size();
    }
    if (plain) {
        total += plain->alloc_size();
    }
    for (auto& c : children) {
        total += c->bytes();
    }
    return total;
}

const char* CompressedColumn::name() const {
    switch (kind) {
    case Kind::CONSTANT: return "CONSTANT";
    case Kind::BITPACK: return "BITPACK";
    case Kind::ALP: return "ALP";
    case Kind::DICT: return "DICT";
    case Kind::STRING_LENGTHS: return "STRING_LENGTHS";
    case Kind::STRUCT: return "STRUCT";
    case Kind::LIST: return "LIST";
    case Kind::PLAIN: return "UNCOMPRESSED";
    case Kind::DELTA: return "DELTA";
    }
    return "UNCOMPRESSED";
}

std::unique_ptr<CompressedColumn> compressColumn(const cudf::column_view& column) {
    if (column.size() < MIN_ROWS) {
        return nullptr;
    }
    auto out = compressAny(column);
    gpu::stream().sync();
    if (out->kind == CompressedColumn::Kind::PLAIN || out->bytes() * 10 > plainBytesOf(column) * 9) {
        return nullptr;
    }
    return out;
}

std::unique_ptr<cudf::column> decompressColumn(const CompressedColumn& c) {
    auto mask = [&] {
        return c.nullCount > 0
                   ? rmm::device_buffer(c.nullMask.data(), c.nullMask.size(), gpu::stream(), mr())
                   : rmm::device_buffer{0, gpu::stream(), mr()};
    };
    using Kind = CompressedColumn::Kind;
    switch (c.kind) {
    case Kind::PLAIN: return std::make_unique<cudf::column>(c.plain->view(), gpu::stream(), mr());
    case Kind::DELTA: return decodeTimeDelta(c.type, c.size, c.width, static_cast<int64_t>(static_cast<uint64_t>(c.base)), c.packed.data());
    case Kind::CONSTANT: {
        if (c.type.id() == cudf::type_id::STRING) {
            // Only a column of NULLs (or no rows) is a string constant.
            cudf::string_scalar null("", false, gpu::stream(), mr());
            return cudf::make_column_from_scalar(null, c.size, gpu::stream(), mr());
        }
        rmm::device_buffer data(static_cast<size_t>(c.size) * cudf::size_of(c.type), gpu::stream(), mr());
        if (c.size > 0) {
            switch (cudf::size_of(c.type)) {
            case 1: launchFill<uint8_t>(c.size, static_cast<uint8_t>(c.base), data.data()); break;
            case 2: launchFill<uint16_t>(c.size, static_cast<uint16_t>(c.base), data.data()); break;
            case 4: launchFill<uint32_t>(c.size, static_cast<uint32_t>(c.base), data.data()); break;
            case 8: launchFill<uint64_t>(c.size, static_cast<uint64_t>(c.base), data.data()); break;
            default:
                fill128Kernel<<<gridFor(c.size), BLOCK, 0, gpu::stream().get()>>>(c.size,
                    static_cast<uint64_t>(c.base), static_cast<uint64_t>(c.base >> 64),
                    static_cast<int128*>(data.data()));
                GG_CUDA_CHECK(cudaGetLastError());
                break;
            }
        }
        return std::make_unique<cudf::column>(c.type, c.size, std::move(data), mask(), c.nullCount);
    }
    case Kind::BITPACK: {
        auto width = cudf::size_of(c.type);
        rmm::device_buffer data(static_cast<size_t>(c.size) * width, gpu::stream(), mr());
        switch (width) {
        case 1: launchUnpack<uint8_t>(c, data.data()); break;
        case 2: launchUnpack<uint16_t>(c, data.data()); break;
        case 4: launchUnpack<uint32_t>(c, data.data()); break;
        case 8: launchUnpack<uint64_t>(c, data.data()); break;
        default:
            unpack128Kernel<<<gridFor(c.size), BLOCK, 0, gpu::stream().get()>>>(
                static_cast<const unsigned long long*>(c.packed.data()), c.size,
                static_cast<uint64_t>(c.base), static_cast<uint64_t>(c.base >> 64), c.width,
                static_cast<int128*>(data.data()));
            GG_CUDA_CHECK(cudaGetLastError());
            break;
        }
        return std::make_unique<cudf::column>(c.type, c.size, std::move(data), mask(), c.nullCount);
    }
    case Kind::ALP: {
        auto width = cudf::size_of(c.type);
        rmm::device_buffer data(static_cast<size_t>(c.size) * width, gpu::stream(), mr());
        auto words = static_cast<const unsigned long long*>(c.packed.data());
        auto numExceptions = c.exceptionPositions->size();
        auto positions = c.exceptionPositions->view().data<size_type>();
        if (width == 8) {
            alpDecodeKernel<double><<<gridFor(c.size), BLOCK, 0, gpu::stream().get()>>>(words, c.size,
                static_cast<uint64_t>(c.base), c.width, c.alpE, c.alpF, static_cast<double*>(data.data()));
            GG_CUDA_CHECK(cudaGetLastError());
            if (numExceptions > 0) {
                patchKernel<double><<<gridFor(numExceptions), BLOCK, 0, gpu::stream().get()>>>(positions,
                    c.exceptionValues->view().data<double>(), numExceptions, static_cast<double*>(data.data()));
                GG_CUDA_CHECK(cudaGetLastError());
            }
        } else {
            alpDecodeKernel<float><<<gridFor(c.size), BLOCK, 0, gpu::stream().get()>>>(words, c.size,
                static_cast<uint64_t>(c.base), c.width, c.alpE, c.alpF, static_cast<float*>(data.data()));
            GG_CUDA_CHECK(cudaGetLastError());
            if (numExceptions > 0) {
                patchKernel<float><<<gridFor(numExceptions), BLOCK, 0, gpu::stream().get()>>>(positions,
                    c.exceptionValues->view().data<float>(), numExceptions, static_cast<float*>(data.data()));
                GG_CUDA_CHECK(cudaGetLastError());
            }
        }
        return std::make_unique<cudf::column>(c.type, c.size, std::move(data), mask(), c.nullCount);
    }
    case Kind::DICT: {
        // Codes, then a gather from the dictionary.
        rmm::device_uvector<int32_t> codes(c.size, gpu::stream(), mr());
        if (c.size > 0) {
            unpackKernel<int32_t><<<gridFor(c.size), BLOCK, 0, gpu::stream().get()>>>(
                static_cast<const unsigned long long*>(c.packed.data()), c.size, 0, c.width, codes.data());
            GG_CUDA_CHECK(cudaGetLastError());
        }
        cudf::column_view codeView(cudf::data_type{cudf::type_id::INT32}, c.size, codes.data(), nullptr, 0);
        auto gathered = cudf::gather(cudf::table_view({c.dictionary->view()}), codeView,
            cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
        auto col = std::move(gathered->release()[0]);
        if (c.nullCount > 0) {
            col->set_null_mask(mask(), c.nullCount);
            col = cudf::purge_nonempty_nulls(col->view(), gpu::stream(), mr());
        }
        return col;
    }
    case Kind::STRING_LENGTHS: {
        auto offsets = rebuildOffsets(c.packed, c.size, c.width, 0);
        rmm::device_buffer chars(c.chars.data(), c.chars.size(), gpu::stream(), mr());
        return cudf::make_strings_column(c.size, std::move(offsets), std::move(chars), c.nullCount, mask());
    }
    case Kind::STRUCT: {
        std::vector<std::unique_ptr<cudf::column>> children;
        for (auto& child : c.children) {
            children.push_back(decompressColumn(*child));
        }
        return std::make_unique<cudf::column>(c.type, c.size, rmm::device_buffer{}, mask(), c.nullCount,
            std::move(children));
    }
    case Kind::LIST: {
        std::vector<std::unique_ptr<cudf::column>> children;
        if (c.size > 0) {
            children.push_back(rebuildOffsets(c.packed, c.size, c.width, static_cast<int32_t>(c.firstOffset)));
        } else {
            children.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32}));
        }
        children.push_back(decompressColumn(*c.children.at(0)));
        return std::make_unique<cudf::column>(c.type, c.size, rmm::device_buffer{}, mask(), c.nullCount,
            std::move(children));
    }
    }
    throw InternalException("decompressColumn: unknown encoding");
}

} // namespace creekdb::storage
