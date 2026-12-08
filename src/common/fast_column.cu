#include "common/fast_column.h"

#include <algorithm>
#include <limits>

#include <vector>

#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>
#include <cub/device/device_radix_sort.cuh>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/transform_reduce.h>
#include <thrust/binary_search.h>
#include <thrust/sequence.h>
#include <thrust/iterator/counting_iterator.h>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::gpu {

namespace {

constexpr int BLOCK = 256;

unsigned gridFor(int64_t n) {
    return static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>((n + BLOCK - 1) / BLOCK, 1), int64_t{1} << 20));
}

#define GG_FAST_STRIDE(i, n)                                                                       \
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (n);         \
         i += static_cast<int64_t>(blockDim.x) * gridDim.x)

enum class Op : int { ADD, SUB, AND, OR };

__global__ void int64ConstantKernel(const int64_t* in, int64_t* out, int64_t n, int64_t value, Op op) {
    GG_FAST_STRIDE(i, n) {
        const int64_t v = in[i];
        switch (op) {
        // Two's complement, like cuDF's: no undefined overflow on the device either.
        case Op::ADD: out[i] = static_cast<int64_t>(static_cast<uint64_t>(v) + static_cast<uint64_t>(value)); break;
        case Op::SUB: out[i] = static_cast<int64_t>(static_cast<uint64_t>(v) - static_cast<uint64_t>(value)); break;
        case Op::AND: out[i] = v & value; break;
        case Op::OR: out[i] = v | value; break;
        }
    }
}

__global__ void int64SequenceKernel(int64_t* out, int64_t n, int64_t start, int64_t step) {
    GG_FAST_STRIDE(i, n) {
        out[i] = static_cast<int64_t>(static_cast<uint64_t>(start) + static_cast<uint64_t>(i) * static_cast<uint64_t>(step));
    }
}

// stats[0]: sum, stats[1]: maximum. Values are not negative in the columns this is for, but compare
// them as signed all the same.
__global__ void int64StatsKernel(const int64_t* values, int64_t n, long long* stats) {
    GG_FAST_STRIDE(i, n) {
        const auto v = static_cast<long long>(values[i]);
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[0]), static_cast<unsigned long long>(v));
        atomicMax(&stats[1], v);
    }
}

// acc[0]: the total, at most SATURATED; acc[1]: nonzero once the total reached SATURATED.
constexpr unsigned long long SATURATED = 1ULL << 63; // INT64_MAX + 1
__device__ unsigned long long saturatingAdd(unsigned long long a, unsigned long long b) {
    return a >= SATURATED || b >= SATURATED || a > SATURATED - b ? SATURATED : a + b;
}
__global__ void accumulateTotalKernel(const int64_t* values, int64_t n, unsigned long long* acc) {
    unsigned long long local = 0;
    GG_FAST_STRIDE(i, n) {
        local = saturatingAdd(local, static_cast<unsigned long long>(values[i] < 0 ? 0 : values[i]));
    }
    if (local == 0) {
        return;
    }
    const unsigned long long before = atomicAdd(&acc[0], local);
    if (local >= SATURATED || before + local < before || before + local >= SATURATED) {
        atomicOr(&acc[1], 1ULL);
    }
}

template<typename T>
__global__ void repeatKernel(const T* one, T* out, int64_t n) {
    const T value = *one;
    GG_FAST_STRIDE(i, n) {
        out[i] = value;
    }
}

template<typename T>
void launchRepeat(const void* one, void* out, int64_t n) {
    repeatKernel<T><<<gridFor(n), BLOCK, 0, stream().get()>>>(static_cast<const T*>(one), static_cast<T*>(out), n);
    GG_CUDA_CHECK(cudaGetLastError());
}

rmm::device_buffer deviceBuffer(size_t bytes) {
    return rmm::device_buffer(bytes, stream(), memoryResource());
}

// ---- gatherFast ----------------------------------------------------------------------------

constexpr cudf::size_type GATHER_FAST_ROWS = 4096;

struct RowMap {
    const void* data;
    bool wide; // INT64, else INT32
    int64_t bound;
    __device__ int64_t operator[](int64_t i) const {
        const int64_t v = wide ? static_cast<const int64_t*>(data)[i] : static_cast<int64_t>(static_cast<const int32_t*>(data)[i]);
        if (bound > 0) {
            return v < 0 ? 0 : v >= bound ? bound - 1 : v;
        }
        return v;
    }
};

template<typename T>
__device__ __forceinline__ void copyRows(const void* source, void* out, RowMap map, int64_t i) {
    static_cast<T*>(out)[i] = static_cast<const T*>(source)[map[i]];
}

__global__ void gatherFixedKernel(const void* source, RowMap map, void* out, int64_t n, int width) {
    GG_FAST_STRIDE(i, n) {
        switch (width) {
        case 1: copyRows<uint8_t>(source, out, map, i); break;
        case 2: copyRows<uint16_t>(source, out, map, i); break;
        case 4: copyRows<uint32_t>(source, out, map, i); break;
        case 8: copyRows<uint64_t>(source, out, map, i); break;
        default: copyRows<unsigned __int128>(source, out, map, i); break;
        }
    }
}

// `out` starts zeroed. Counts the NULLs in *nulls.
__global__ void gatherMaskKernel(const cudf::bitmask_type* source, cudf::size_type offset, RowMap map,
    cudf::bitmask_type* out, int64_t n, unsigned long long* nulls) {
    GG_FAST_STRIDE(i, n) {
        if (cudf::bit_is_set(source, static_cast<cudf::size_type>(map[i]) + offset)) {
            atomicOr(&out[i / 32], cudf::bitmask_type{1} << (i % 32));
        } else {
            atomicAdd(nulls, 1ull);
        }
    }
}

struct StringOffsets {
    const void* data;
    bool wide;
    __device__ int64_t operator[](int64_t i) const {
        return wide ? static_cast<const int64_t*>(data)[i] : static_cast<int64_t>(static_cast<const int32_t*>(data)[i]);
    }
};

// Offsets of the output, in one thread: this is for few rows. NULL rows have no characters.
__global__ void gatherStringSizesKernel(StringOffsets offsets, const cudf::bitmask_type* mask, cudf::size_type offset,
    RowMap map, int32_t* out, int64_t n, unsigned long long* total) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int64_t at = 0;
    for (int64_t i = 0; i < n; i++) {
        out[i] = static_cast<int32_t>(at);
        const int64_t row = map[i] + offset;
        if (mask == nullptr || cudf::bit_is_set(mask, static_cast<cudf::size_type>(row))) {
            at += offsets[row + 1] - offsets[row];
        }
    }
    out[n] = static_cast<int32_t>(at); // only used when the total fits
    *total = static_cast<unsigned long long>(at);
}

__global__ void gatherCharsKernel(StringOffsets offsets, const char* chars, cudf::size_type offset, RowMap map,
    const int32_t* outOffsets, char* out, int64_t n) {
    GG_FAST_STRIDE(i, n) {
        const int32_t size = outOffsets[i + 1] - outOffsets[i];
        if (size > 0) {
            const char* from = chars + offsets[map[i] + offset];
            char* to = out + outOffsets[i];
            for (int32_t b = 0; b < size; b++) {
                to[b] = from[b];
            }
        }
    }
}

bool gatherableFast(const cudf::column_view& c) {
    return c.type().id() == cudf::type_id::STRING || canRepeatFirstRow(c.type());
}

} // namespace

std::unique_ptr<cudf::column> int64WithConstant(const cudf::column_view& column, int64_t value,
    cudf::binary_operator op) {
    if (column.type().id() != cudf::type_id::INT64) {
        throw InternalException("int64WithConstant of a non-INT64 column");
    }
    Op kernelOp;
    switch (op) {
    case cudf::binary_operator::ADD: kernelOp = Op::ADD; break;
    case cudf::binary_operator::SUB: kernelOp = Op::SUB; break;
    case cudf::binary_operator::BITWISE_AND: kernelOp = Op::AND; break;
    case cudf::binary_operator::BITWISE_OR: kernelOp = Op::OR; break;
    default: throw InternalException("int64WithConstant: unsupported operator");
    }
    const int64_t n = column.size();
    auto data = deviceBuffer(static_cast<size_t>(n) * sizeof(int64_t));
    if (n > 0) {
        int64ConstantKernel<<<gridFor(n), BLOCK, 0, stream().get()>>>(column.data<int64_t>(),
            static_cast<int64_t*>(data.data()), n, value, kernelOp);
        GG_CUDA_CHECK(cudaGetLastError());
    }
    const auto nulls = column.null_count();
    auto mask = nulls > 0 ? cudf::copy_bitmask(column, stream(), memoryResource()) : rmm::device_buffer{};
    return std::make_unique<cudf::column>(column.type(), column.size(), std::move(data), std::move(mask), nulls);
}

std::unique_ptr<cudf::column> int64Sequence(int64_t start, cudf::size_type count, int64_t step) {
    if (count < 0) {
        throw InternalException("int64Sequence of a negative size");
    }
    auto data = deviceBuffer(static_cast<size_t>(count) * sizeof(int64_t));
    if (count > 0) {
        int64SequenceKernel<<<gridFor(count), BLOCK, 0, stream().get()>>>(static_cast<int64_t*>(data.data()),
            count, start, step);
        GG_CUDA_CHECK(cudaGetLastError());
    }
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, count, std::move(data),
        rmm::device_buffer{}, 0);
}

std::unique_ptr<cudf::column> boolConstant(bool value, cudf::size_type count) {
    auto data = deviceBuffer(static_cast<size_t>(count));
    if (count > 0) {
        GG_CUDA_CHECK(cudaMemsetAsync(data.data(), value ? 1 : 0, static_cast<size_t>(count), stream().get()));
    }
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, count, std::move(data),
        rmm::device_buffer{}, 0);
}

std::unique_ptr<cudf::column> zeroColumn(cudf::data_type type, cudf::size_type count) {
    const auto bytes = static_cast<size_t>(count) * cudf::size_of(type);
    auto data = deviceBuffer(bytes);
    if (bytes > 0) {
        GG_CUDA_CHECK(cudaMemsetAsync(data.data(), 0, bytes, stream().get()));
    }
    return std::make_unique<cudf::column>(type, count, std::move(data), rmm::device_buffer{}, 0);
}

Int64Stats int64Stats(const cudf::column_view& column) {
    if (column.type().id() != cudf::type_id::INT64 || column.null_count() != 0) {
        throw InternalException("int64Stats needs an INT64 column without NULLs");
    }
    const int64_t n = column.size();
    if (n == 0) {
        return {};
    }
    rmm::device_buffer stats(2 * sizeof(long long), stream(), memoryResource());
    const long long initial[2] = {0, std::numeric_limits<long long>::min()};
    GG_CUDA_CHECK(cudaMemcpyAsync(stats.data(), initial, sizeof(initial), cudaMemcpyHostToDevice, stream().get()));
    int64StatsKernel<<<gridFor(n), BLOCK, 0, stream().get()>>>(column.data<int64_t>(), n,
        static_cast<long long*>(stats.data()));
    GG_CUDA_CHECK(cudaGetLastError());
    long long host[2] = {0, 0};
    GG_CUDA_CHECK(cudaMemcpyAsync(host, stats.data(), sizeof(host), cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
    return {host[0], host[1]};
}

std::optional<int64_t> countTotal(const cudf::column_view& column) {
    if (column.size() == 0) {
        return 0;
    }
    constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
    const auto stats = int64Stats(column);
    if (stats.max == MAX) {
        return std::nullopt;
    }
    if (stats.max <= MAX / column.size()) {
        return stats.sum;
    }
    const int64_t* w = column.data<int64_t>();
    const double approximate = thrust::transform_reduce(rmm::exec_policy(stream(), memoryResource()),
        thrust::counting_iterator<cudf::size_type>(0), thrust::counting_iterator<cudf::size_type>(column.size()),
        [=] __device__(cudf::size_type i) -> double { return static_cast<double>(w[i]); }, 0.0, thrust::plus<double>());
    // Below 2^64 a wrapped sum of non-negative values is negative; above, the double shows it.
    if (stats.sum < 0 || stats.sum == MAX || approximate >= 9.3e18) {
        return std::nullopt;
    }
    return stats.sum;
}

struct DeferredTotal::State {
    rmm::device_buffer counter;
};

DeferredTotal::DeferredTotal() = default;
DeferredTotal::~DeferredTotal() = default;

void DeferredTotal::add(const cudf::column_view& column) {
    if (column.type().id() != cudf::type_id::INT64 || column.null_count() != 0) {
        throw InternalException("DeferredTotal needs an INT64 column without NULLs");
    }
    const int64_t n = column.size();
    if (n == 0) {
        return;
    }
    if (!state_) {
        auto state = std::make_unique<State>();
        state->counter = rmm::device_buffer(2 * sizeof(unsigned long long), stream(), memoryResource());
        GG_CUDA_CHECK(cudaMemsetAsync(state->counter.data(), 0, 2 * sizeof(unsigned long long), stream().get()));
        state_ = std::move(state);
    }
    accumulateTotalKernel<<<gridFor(n), BLOCK, 0, stream().get()>>>(column.data<int64_t>(), n,
        static_cast<unsigned long long*>(state_->counter.data()));
    GG_CUDA_CHECK(cudaGetLastError());
    dirty_ = true;
}

int64_t DeferredTotal::take() {
    if (!dirty_) {
        return 0;
    }
    dirty_ = false;
    unsigned long long host[2] = {0, 0};
    GG_CUDA_CHECK(cudaMemcpyAsync(host, state_->counter.data(), sizeof(host), cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
    const int64_t total =
        host[1] != 0 || host[0] >= SATURATED ? std::numeric_limits<int64_t>::max() : static_cast<int64_t>(host[0]);
    const int64_t added = total - taken_;
    taken_ = total;
    return added;
}

std::unique_ptr<cudf::column> saturatingProduct(const cudf::column_view& a, const cudf::column_view& b) {
    if (a.type().id() != cudf::type_id::INT64 || b.type().id() != cudf::type_id::INT64 || a.size() != b.size()) {
        throw InternalException("saturatingProduct needs two INT64 columns of one length");
    }
    const auto n = a.size();
    auto [mask, nulls] = cudf::bitmask_and(cudf::table_view({a, b}), stream(), memoryResource());
    auto out = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, n,
        rmm::device_buffer(static_cast<size_t>(n) * sizeof(int64_t), stream(), memoryResource()),
        nulls > 0 ? std::move(mask) : rmm::device_buffer{}, nulls);
    if (n > 0) {
        const int64_t* x = a.data<int64_t>();
        const int64_t* y = b.data<int64_t>();
        int64_t* z = out->mutable_view().data<int64_t>();
        thrust::for_each_n(rmm::exec_policy_nosync(stream(), memoryResource()), thrust::make_counting_iterator<int64_t>(0),
            n, [=] __device__(int64_t i) {
                constexpr __int128 MAX = std::numeric_limits<int64_t>::max();
                constexpr __int128 MIN = std::numeric_limits<int64_t>::min();
                const __int128 p = static_cast<__int128>(x[i]) * y[i];
                z[i] = static_cast<int64_t>(p > MAX ? MAX : (p < MIN ? MIN : p));
            });
    }
    return out;
}

std::unique_ptr<cudf::column> positiveRows(const cudf::column_view& column) {
    if (column.type().id() != cudf::type_id::INT64 || column.null_count() != 0) {
        throw InternalException("positiveRows needs an INT64 column without NULLs");
    }
    const auto n = column.size();
    rmm::device_uvector<int32_t> rows(static_cast<size_t>(n), stream(), memoryResource());
    const auto* values = column.data<int64_t>();
    auto first = thrust::make_counting_iterator<int32_t>(0);
    auto end = thrust::copy_if(rmm::exec_policy_nosync(stream(), memoryResource()), first, first + n, rows.begin(),
        [=] __device__(int32_t i) -> bool { return values[i] > 0; });
    rows.resize(static_cast<size_t>(end - rows.begin()), stream());
    const auto kept = static_cast<cudf::size_type>(rows.size());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, kept, rows.release(),
        rmm::device_buffer{}, 0);
}

bool canGatherFast(const cudf::table_view& source, const cudf::column_view& map) {
    if (map.size() == 0 || map.size() > GATHER_FAST_ROWS || map.has_nulls() ||
        (map.type().id() != cudf::type_id::INT32 && map.type().id() != cudf::type_id::INT64)) {
        return false;
    }
    return source.num_columns() > 0 && std::all_of(source.begin(), source.end(), gatherableFast);
}

std::unique_ptr<cudf::table> gatherFast(const cudf::table_view& source, const cudf::column_view& map, int64_t bound) {
    const int64_t n = map.size();
    const auto grid = gridFor(n);
    const RowMap rows{map.type().id() == cudf::type_id::INT64 ? static_cast<const void*>(map.data<int64_t>())
                                                              : static_cast<const void*>(map.data<int32_t>()),
        map.type().id() == cudf::type_id::INT64, bound};
    const auto numColumns = static_cast<size_t>(source.num_columns());
    struct Output {
        rmm::device_buffer data;
        rmm::device_buffer mask;
    };
    std::vector<Output> outputs(numColumns);
    // Device words the host reads once: NULLs per column, then characters per column.
    rmm::device_buffer counts(2 * numColumns * sizeof(unsigned long long), stream(), memoryResource());
    GG_CUDA_CHECK(cudaMemsetAsync(counts.data(), 0, counts.size(), stream().get()));
    auto* nullCounts = static_cast<unsigned long long*>(counts.data());
    auto* charCounts = nullCounts + numColumns;
    bool mustRead = false;
    for (size_t c = 0; c < numColumns; c++) {
        const auto& column = source.column(static_cast<cudf::size_type>(c));
        auto& output = outputs[c];
        const bool isString = column.type().id() == cudf::type_id::STRING;
        const bool hasNulls = column.null_count() > 0;
        if (isString) {
            const auto offsets = column.child(0);
            const StringOffsets from{offsets.head(), offsets.type().id() == cudf::type_id::INT64};
            output.data = deviceBuffer(static_cast<size_t>(n + 1) * sizeof(int32_t));
            gatherStringSizesKernel<<<1, 1, 0, stream().get()>>>(from, hasNulls ? column.null_mask() : nullptr,
                column.offset(), rows, static_cast<int32_t*>(output.data.data()), n, charCounts + c);
            GG_CUDA_CHECK(cudaGetLastError());
            mustRead = true;
        } else {
            const auto width = cudf::size_of(column.type());
            output.data = deviceBuffer(static_cast<size_t>(n) * width);
            gatherFixedKernel<<<grid, BLOCK, 0, stream().get()>>>(column.head<uint8_t>() + static_cast<size_t>(column.offset()) * width,
                rows, output.data.data(), n, static_cast<int>(width));
            GG_CUDA_CHECK(cudaGetLastError());
        }
        if (hasNulls) {
            output.mask = deviceBuffer(cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(n)));
            GG_CUDA_CHECK(cudaMemsetAsync(output.mask.data(), 0, output.mask.size(), stream().get()));
            gatherMaskKernel<<<grid, BLOCK, 0, stream().get()>>>(column.null_mask(), column.offset(), rows,
                static_cast<cudf::bitmask_type*>(output.mask.data()), n, nullCounts + c);
            GG_CUDA_CHECK(cudaGetLastError());
            mustRead = true;
        }
    }
    std::vector<unsigned long long> host(2 * numColumns, 0);
    if (mustRead) {
        GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), counts.data(), counts.size(), cudaMemcpyDeviceToHost, stream().get()));
        stream().sync();
    }
    // Too many characters for INT32 offsets: rare with so few rows, and cuDF knows large strings.
    for (size_t c = 0; c < numColumns; c++) {
        if (host[numColumns + c] > static_cast<unsigned long long>(std::numeric_limits<int32_t>::max())) {
            return nullptr;
        }
    }
    std::vector<std::unique_ptr<cudf::column>> out;
    out.reserve(numColumns);
    for (size_t c = 0; c < numColumns; c++) {
        const auto& column = source.column(static_cast<cudf::size_type>(c));
        auto& output = outputs[c];
        const auto nulls = static_cast<cudf::size_type>(host[c]);
        auto mask = nulls > 0 ? std::move(output.mask) : rmm::device_buffer{};
        if (column.type().id() != cudf::type_id::STRING) {
            out.push_back(std::make_unique<cudf::column>(column.type(), static_cast<cudf::size_type>(n),
                std::move(output.data), std::move(mask), nulls));
            continue;
        }
        const auto offsets = column.child(0);
        const StringOffsets from{offsets.head(), offsets.type().id() == cudf::type_id::INT64};
        const auto chars = static_cast<size_t>(host[numColumns + c]);
        auto characters = deviceBuffer(chars);
        if (chars > 0) {
            gatherCharsKernel<<<grid, BLOCK, 0, stream().get()>>>(from, column.head<char>(), column.offset(), rows,
                static_cast<const int32_t*>(output.data.data()), static_cast<char*>(characters.data()), n);
            GG_CUDA_CHECK(cudaGetLastError());
        }
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
            static_cast<cudf::size_type>(n + 1), std::move(output.data), rmm::device_buffer{}, 0));
        out.push_back(std::make_unique<cudf::column>(column.type(), static_cast<cudf::size_type>(n),
            std::move(characters), std::move(mask), nulls, std::move(children)));
    }
    return std::make_unique<cudf::table>(std::move(out));
}

bool canRepeatFirstRow(cudf::data_type type) {
    if (!cudf::is_fixed_width(type)) {
        return false;
    }
    const auto width = cudf::size_of(type);
    return width == 1 || width == 2 || width == 4 || width == 8 || width == 16;
}

std::unique_ptr<cudf::column> repeatFirstRow(const cudf::column_view& one, cudf::size_type count) {
    if (one.size() != 1 || one.null_count() != 0 || !canRepeatFirstRow(one.type())) {
        throw InternalException("repeatFirstRow needs one fixed-width row that is not NULL");
    }
    const auto width = cudf::size_of(one.type());
    auto data = deviceBuffer(static_cast<size_t>(count) * width);
    if (count > 0) {
        const void* first = one.head<uint8_t>() + static_cast<size_t>(one.offset()) * width;
        switch (width) {
        case 1: launchRepeat<uint8_t>(first, data.data(), count); break;
        case 2: launchRepeat<uint16_t>(first, data.data(), count); break;
        case 4: launchRepeat<uint32_t>(first, data.data(), count); break;
        case 8: launchRepeat<uint64_t>(first, data.data(), count); break;
        default: launchRepeat<unsigned __int128>(first, data.data(), count); break;
        }
    }
    return std::make_unique<cudf::column>(one.type(), count, std::move(data), rmm::device_buffer{}, 0);
}

namespace {

constexpr int MAX_NULL_MASKS = 8;
struct NullMasks {
    const cudf::bitmask_type* mask[MAX_NULL_MASKS];
    int count = 0;
};

__global__ void zeroUnderNullsKernel(uint8_t* data, int64_t n, int width, NullMasks masks) {
    GG_FAST_STRIDE(i, n) {
        bool valid = true;
        for (int m = 0; m < masks.count; m++) {
            valid = valid && cudf::bit_is_set(masks.mask[m], static_cast<cudf::size_type>(i));
        }
        if (!valid) {
            for (int b = 0; b < width; b++) {
                data[i * width + b] = 0;
            }
        }
    }
}

std::unique_ptr<cudf::column> zeroUnder(std::unique_ptr<cudf::column> c, NullMasks masks) {
    const auto type = c->type();
    const auto size = c->size();
    if (size == 0 || c->view().offset() != 0) {
        return c;
    }
    const auto nulls = c->null_count();
    const auto id = type.id();
    if (id == cudf::type_id::STRING || id == cudf::type_id::LIST) {
        if (nulls > 0 && cudf::has_nonempty_nulls(c->view())) {
            c = cudf::purge_nonempty_nulls(c->view(), gpu::stream(), gpu::memoryResource());
        }
        if (id == cudf::type_id::LIST) {
            // Elements do not line up with rows: the element column starts without masks.
            auto contents = c->release();
            const auto last = contents.children.size() - 1;
            contents.children[last] = zeroUnder(std::move(contents.children[last]), NullMasks{});
            c = std::make_unique<cudf::column>(type, size, std::move(*contents.data), std::move(*contents.null_mask),
                nulls, std::move(contents.children));
        }
        return c;
    }
    // Deeper than MAX_NULL_MASKS nullable STRUCT levels: the outermost masks are the ones applied.
    if (nulls > 0 && masks.count < MAX_NULL_MASKS) {
        masks.mask[masks.count++] = c->view().null_mask();
    }
    if (id == cudf::type_id::STRUCT) {
        // The children's buffers do not move, so the mask pointers above stay valid.
        auto contents = c->release();
        for (auto& child : contents.children) {
            child = zeroUnder(std::move(child), masks);
        }
        return std::make_unique<cudf::column>(type, size, std::move(*contents.data), std::move(*contents.null_mask),
            nulls, std::move(contents.children));
    }
    if (masks.count > 0 && cudf::is_fixed_width(type)) {
        // head() of the column we own; mutable_view() would forget the null count (a wait later).
        auto* data = const_cast<uint8_t*>(c->view().head<uint8_t>());
        zeroUnderNullsKernel<<<gridFor(size), BLOCK, 0, gpu::stream().get()>>>(data, size,
            static_cast<int>(cudf::size_of(type)), masks);
        GG_CUDA_CHECK(cudaGetLastError());
    }
    return c;
}

} // namespace

std::unique_ptr<cudf::column> zeroUnderNulls(std::unique_ptr<cudf::column> column) {
    return zeroUnder(std::move(column), NullMasks{});
}

std::unique_ptr<cudf::column> stablePartitionOrder(const cudf::column_view& partitionOf, int partitions,
    std::vector<int32_t>& offsets) {
    if (partitionOf.type().id() != cudf::type_id::INT32 || partitionOf.null_count() != 0 || partitions < 1) {
        throw InternalException("stablePartitionOrder needs an INT32 column without NULLs");
    }
    const cudf::size_type n = partitionOf.size();
    offsets.assign(static_cast<size_t>(partitions) + 1, 0);
    auto order = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n,
        deviceBuffer(static_cast<size_t>(n) * sizeof(int32_t)), rmm::device_buffer{}, 0);
    if (n == 0) {
        return order;
    }
    int bits = 1;
    while (bits < 31 && (int64_t{1} << bits) < partitions) {
        bits++;
    }
    // The values are never negative: sorted as unsigned, a radix sort is stable.
    const auto* keysIn = reinterpret_cast<const uint32_t*>(partitionOf.data<int32_t>());
    rmm::device_uvector<uint32_t> keysOut(static_cast<size_t>(n), stream(), memoryResource());
    rmm::device_uvector<int32_t> rows(static_cast<size_t>(n), stream(), memoryResource());
    thrust::sequence(rmm::exec_policy_nosync(stream(), memoryResource()), rows.begin(), rows.end(), 0);
    int32_t* orderOut = order->mutable_view().data<int32_t>();
    size_t tempBytes = 0;
    GG_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tempBytes, keysIn, keysOut.data(), rows.data(), orderOut,
        n, 0, bits, stream().get()));
    rmm::device_buffer temp(tempBytes, stream(), memoryResource());
    GG_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp.data(), tempBytes, keysIn, keysOut.data(), rows.data(),
        orderOut, n, 0, bits, stream().get()));
    rmm::device_uvector<int32_t> starts(static_cast<size_t>(partitions) + 1, stream(), memoryResource());
    thrust::lower_bound(rmm::exec_policy_nosync(stream(), memoryResource()), keysOut.begin(), keysOut.end(),
        thrust::counting_iterator<uint32_t>(0), thrust::counting_iterator<uint32_t>(static_cast<uint32_t>(partitions) + 1),
        starts.begin());
    GG_CUDA_CHECK(cudaMemcpyAsync(offsets.data(), starts.data(), offsets.size() * sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
    return order;
}

} // namespace creekdb::gpu
