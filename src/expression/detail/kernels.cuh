#pragma once

// Building blocks for the expression module's own CUDA kernels: operand accessors that hide
// whether an argument is a column or a constant, an element-wise map that writes values and the
// validity mask in one pass, and an error flag that kernels raise for the first failing row.

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>

#include "common/gpu.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"

namespace creekdb::kernels {

constexpr int BLOCK = 256;

// Blocks for a grid-stride loop over n items: enough to fill the GPU, few enough that per-block
// reductions (null counts, error flags) stay cheap.
inline int gridFor(int64_t n, int perThread = 1) {
    int64_t blocks = (n + int64_t{BLOCK} * perThread - 1) / (int64_t{BLOCK} * perThread);
    if (blocks < 1) {
        blocks = 1;
    }
    constexpr int64_t maxBlocks = 2048;
    return static_cast<int>(blocks > maxBlocks ? maxBlocks : blocks);
}

// A fixed-width argument: column (data already offset) or constant.
template<typename T>
struct In {
    const T* data = nullptr;
    const cudf::bitmask_type* mask = nullptr;
    cudf::size_type offset = 0;
    bool constant = false;
    bool constantValid = false;
    T value{};

    __device__ bool valid(cudf::size_type i) const {
        if (constant) {
            return constantValid;
        }
        return mask == nullptr || cudf::bit_is_set(mask, offset + i);
    }
    __device__ T operator[](cudf::size_type i) const { return constant ? value : data[i]; }
};

template<typename T>
In<T> inColumn(cudf::column_view v) {
    In<T> in;
    in.data = v.data<T>();
    in.mask = v.nullable() && v.null_count() > 0 ? v.null_mask() : nullptr;
    in.offset = v.offset();
    return in;
}

template<typename T>
In<T> inConstant(bool valid, T value) {
    In<T> in;
    in.constant = true;
    in.constantValid = valid;
    in.value = value;
    return in;
}

// Host Value -> device representation T of its type (DECIMAL32 is stored as int64 in Values).
template<typename T>
T valueAs(const Value& v) {
    if constexpr (sizeof(T) == 4) {
        if (v.type().id() == TypeID::DECIMAL) {
            return static_cast<T>(v.get<int64_t>());
        }
    }
    return v.get<T>();
}

template<typename T>
In<T> in(const Operand& op) {
    if (op.isConstant()) {
        return op.value().isNull() ? inConstant<T>(false, T{}) : inConstant<T>(true, valueAs<T>(op.value()));
    }
    return inColumn<T>(op.view());
}

// First failing row (and an error code) raised by a kernel. Row and code are packed into one
// 64-bit word so that atomicMin keeps the lowest row.
struct ErrorRef {
    unsigned long long* word;
    __device__ void raise(int64_t row, int code = 0) const {
        atomicMin(word, (static_cast<unsigned long long>(row) << 8) |
                            static_cast<unsigned long long>(code & 0xff));
    }
};

class ErrorFlag {
public:
    ErrorFlag() : word_(gpu::stream(), gpu::memoryResource()) {
        const unsigned long long none = std::numeric_limits<unsigned long long>::max();
        word_.set_value_async(none, gpu::stream());
    }
    ErrorRef ref() { return ErrorRef{word_.data()}; }
    struct Error {
        int64_t row;
        int code;
    };
    // Synchronizes.
    std::optional<Error> check() {
        auto w = word_.value(gpu::stream());
        if (w == std::numeric_limits<unsigned long long>::max()) {
            return std::nullopt;
        }
        return Error{static_cast<int64_t>(w >> 8), static_cast<int>(w & 0xff)};
    }

private:
    rmm::device_scalar<unsigned long long> word_;
};

// out[i] / validity of row i come from f(i, out[i]) -> bool valid. One warp handles 32 rows at a
// time so validity words are written whole.
template<typename Out, typename F>
__global__ void mapKernel(cudf::size_type n, Out* out, cudf::bitmask_type* mask,
    cudf::size_type* nullCount, F f) {
    const int lane = threadIdx.x % 32;
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int64_t warps = static_cast<int64_t>(gridDim.x) * blockDim.x / 32;
    cudf::size_type nulls = 0;
    for (int64_t w = warp; w * 32 < n; w += warps) {
        const int64_t i = w * 32 + lane;
        bool valid = false;
        if (i < n) {
            valid = f(static_cast<cudf::size_type>(i), out[i]);
        }
        const unsigned ballot = __ballot_sync(0xffffffffu, valid);
        if (lane == 0) {
            mask[w] = ballot;
            const int64_t rows = n - w * 32 < 32 ? n - w * 32 : 32;
            nulls += static_cast<cudf::size_type>(rows) - __popc(ballot);
        }
    }
    if (lane == 0 && nulls) {
        atomicAdd(nullCount, nulls);
    }
}

// Element-wise map producing a fixed-width column of `type` with physical element type Out.
template<typename Out, typename F>
std::unique_ptr<cudf::column> map(cudf::data_type type, cudf::size_type n, F f) {
    auto result = cudf::make_fixed_width_column(type, n, cudf::mask_state::UNINITIALIZED,
        gpu::stream(), gpu::memoryResource());
    if (n == 0) {
        return result;
    }
    const cudf::size_type zero = 0;
    rmm::device_scalar<cudf::size_type> nulls(zero, gpu::stream(), gpu::memoryResource());
    auto view = result->mutable_view();
    mapKernel<Out><<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(n, view.data<Out>(),
        view.null_mask(), nulls.data(), f);
    GG_CUDA_CHECK(cudaGetLastError());
    result->set_null_count(nulls.value(gpu::stream()));
    return result;
}

// Validity-only variant for kernels writing their own outputs: f(i) -> bool valid.
template<typename F>
__global__ void validityKernel(cudf::size_type n, cudf::bitmask_type* mask,
    cudf::size_type* nullCount, F f) {
    const int lane = threadIdx.x % 32;
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int64_t warps = static_cast<int64_t>(gridDim.x) * blockDim.x / 32;
    cudf::size_type nulls = 0;
    for (int64_t w = warp; w * 32 < n; w += warps) {
        const int64_t i = w * 32 + lane;
        const bool valid = i < n && f(static_cast<cudf::size_type>(i));
        const unsigned ballot = __ballot_sync(0xffffffffu, valid);
        if (lane == 0) {
            mask[w] = ballot;
            const int64_t rows = n - w * 32 < 32 ? n - w * 32 : 32;
            nulls += static_cast<cudf::size_type>(rows) - __popc(ballot);
        }
    }
    if (lane == 0 && nulls) {
        atomicAdd(nullCount, nulls);
    }
}

// Null mask from a device predicate; empty buffer when every row is valid.
template<typename F>
std::pair<rmm::device_buffer, cudf::size_type> makeValidity(cudf::size_type n, F f) {
    rmm::device_buffer mask(cudf::bitmask_allocation_size_bytes(n), gpu::stream(),
        gpu::memoryResource());
    if (n == 0) {
        return {std::move(mask), 0};
    }
    const cudf::size_type zero = 0;
    rmm::device_scalar<cudf::size_type> nulls(zero, gpu::stream(), gpu::memoryResource());
    validityKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(n,
        static_cast<cudf::bitmask_type*>(mask.data()), nulls.data(), f);
    GG_CUDA_CHECK(cudaGetLastError());
    auto count = nulls.value(gpu::stream());
    if (count == 0) {
        return {rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()}, 0};
    }
    return {std::move(mask), count};
}

template<typename F>
__global__ void forEachKernel(int64_t n, F f) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        f(i);
    }
}

template<typename F>
void forEach(int64_t n, F f) {
    if (n == 0) {
        return;
    }
    forEachKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(n, f);
    GG_CUDA_CHECK(cudaGetLastError());
}

} // namespace creekdb::kernels
