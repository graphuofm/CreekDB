#pragma once

// Two-pass construction of a strings column from a device functor:
//   struct F {
//     __device__ int64_t length(cudf::size_type i) const;   // bytes of row i, or -1 for NULL
//     __device__ void write(cudf::size_type i, char* out) const;
//   };
// Pass 1 sizes every row, an exclusive scan gives the offsets, pass 2 writes the bytes.
//
// length() is taken as 64 bits (security review M-1, M-5): a functor whose output can be larger
// than its input (padding, escaping, repetition) must compute the length in int64_t and return it
// unreduced. A row above MAX_STRING_ROW_BYTES, or a column above 2^31-1 bytes, is an error raised
// here before the character buffer is allocated and before write() runs. A functor may return int
// only when its result is bounded by the size of one input row or by a constant.

#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/strings/string_view.cuh>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/scan.h>

#include "expression/detail/kernels.cuh"

namespace creekdb::kernels {

// libcudf's limit for one strings column with 32-bit offsets, which is also the limit of one row.
inline constexpr int64_t MAX_STRING_ROW_BYTES = std::numeric_limits<int32_t>::max();

template<typename F>
std::unique_ptr<cudf::column> makeStrings(cudf::size_type n, F f) {
    rmm::device_uvector<int64_t> sizes(static_cast<size_t>(n) + 1, gpu::stream(),
        gpu::memoryResource());
    int64_t* d = sizes.data();
    auto [mask, nulls] = makeValidity(n, [=] __device__(cudf::size_type i) {
        const int64_t len = f.length(i);
        // Clamped so that the sum over 2^31 rows cannot wrap; the total check below reports it.
        d[i] = len < 0 ? 0 : (len > MAX_STRING_ROW_BYTES ? MAX_STRING_ROW_BYTES + 1 : len);
        return len >= 0;
    });
    if (n == 0) {
        return cudf::make_empty_column(cudf::type_id::STRING);
    }
    GG_CUDA_CHECK(cudaMemsetAsync(d + n, 0, sizeof(int64_t), gpu::stream().get()));
    thrust::exclusive_scan(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), d,
        d + n + 1, d);
    int64_t total = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&total, d + n, sizeof(int64_t), cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    if (total > std::numeric_limits<int32_t>::max()) {
        throw RuntimeException("String column larger than 2 GiB.");
    }
    auto offsets = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, n + 1,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    int32_t* o = offsets->mutable_view().data<int32_t>();
    rmm::device_buffer chars(static_cast<size_t>(total), gpu::stream(), gpu::memoryResource());
    char* c = static_cast<char*>(chars.data());
    forEach(static_cast<int64_t>(n) + 1, [=] __device__(int64_t i) {
        o[i] = static_cast<int32_t>(d[i]);
        if (i < n && d[i + 1] > d[i]) {
            f.write(static_cast<cudf::size_type>(i), c + d[i]);
        }
    });
    return cudf::make_strings_column(n, std::move(offsets), std::move(chars), nulls,
        std::move(mask));
}

// Device view of a column that stays alive for the duration of the host scope.
using DeviceView = std::unique_ptr<cudf::column_device_view,
    std::function<void(cudf::column_device_view*)>>;

inline DeviceView deviceView(cudf::column_view v) {
    return cudf::column_device_view::create(v, gpu::stream());
}

__device__ inline bool isSpace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

// [begin, end) without surrounding white space.
__device__ inline void trim(const char*& begin, const char*& end) {
    while (begin < end && isSpace(*begin)) {
        begin++;
    }
    while (end > begin && isSpace(end[-1])) {
        end--;
    }
}

__device__ inline char lower(char c) {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

// Case-insensitive comparison of [begin, end) with a lower-case literal.
__device__ inline bool equalsLower(const char* begin, const char* end, const char* lit) {
    for (; begin < end; begin++, lit++) {
        if (*lit == 0 || lower(*begin) != *lit) {
            return false;
        }
    }
    return *lit == 0;
}

// Writes the decimal digits of v (no sign) ending at `end`; returns the start.
__device__ inline char* writeDigitsBackward(char* end, uint64_t v) {
    do {
        *--end = static_cast<char>('0' + v % 10);
        v /= 10;
    } while (v);
    return end;
}

__device__ inline int digitCount(uint64_t v) {
    int n = 1;
    while (v >= 10) {
        v /= 10;
        n++;
    }
    return n;
}

} // namespace creekdb::kernels

// ---------------------------------------------------------------------------------------------
// String operands (column or constant) for our own kernels.

#include <cudf/strings/strings_column_view.hpp>

namespace creekdb::kernels {

struct StrIn {
    const char* chars = nullptr;
    const int32_t* offsets32 = nullptr;
    const int64_t* offsets64 = nullptr;
    const cudf::bitmask_type* mask = nullptr;
    cudf::size_type offset = 0;
    bool constant = false;
    bool constantValid = false;
    const char* constData = nullptr;
    cudf::size_type constLen = 0;

    __device__ bool valid(cudf::size_type i) const {
        if (constant) {
            return constantValid;
        }
        return mask == nullptr || cudf::bit_is_set(mask, offset + i);
    }
    __device__ cudf::string_view operator[](cudf::size_type i) const {
        if (constant) {
            return cudf::string_view(constData, constLen);
        }
        const int64_t b = offsets32 ? offsets32[offset + i] : offsets64[offset + i];
        const int64_t e = offsets32 ? offsets32[offset + i + 1] : offsets64[offset + i + 1];
        return cudf::string_view(chars + b, static_cast<cudf::size_type>(e - b));
    }
};

struct StrArg {
    StrIn in;
    std::shared_ptr<rmm::device_buffer> holder; // bytes of a constant
};

inline StrIn strColumn(cudf::column_view v) {
    StrIn in;
    in.mask = v.nullable() && v.null_count() > 0 ? v.null_mask() : nullptr;
    in.offset = v.offset();
    if (v.size() == 0) {
        return in;
    }
    cudf::strings_column_view s(v);
    auto offsets = s.offsets();
    if (offsets.type().id() == cudf::type_id::INT64) {
        in.offsets64 = offsets.data<int64_t>();
    } else {
        in.offsets32 = offsets.data<int32_t>();
    }
    in.chars = v.head<char>();
    return in;
}

inline StrArg strArg(const Operand& op) {
    StrArg a;
    if (!op.isConstant()) {
        a.in = strColumn(op.view());
        return a;
    }
    a.in.constant = true;
    a.in.constantValid = !op.value().isNull();
    if (a.in.constantValid) {
        const auto& s = op.value().str();
        a.holder = std::make_shared<rmm::device_buffer>(s.data(), s.size(), gpu::stream(),
            gpu::memoryResource());
        a.in.constData = static_cast<const char*>(a.holder->data());
        a.in.constLen = static_cast<cudf::size_type>(s.size());
    }
    return a;
}

} // namespace creekdb::kernels
