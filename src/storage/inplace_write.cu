// KERN-B1: appends into spare capacity and in-place overwrites of column buffers (see inplace_write.h).
#include "storage/inplace_write.h"

#include <algorithm>
#include <atomic>
#include <climits>

#include <cudf/concatenate.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <rmm/device_buffer.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

namespace {

constexpr int BLOCK = 256;

std::atomic<uint64_t> inPlaceCount{0}, copiedCount{0}, copiedBytesCount{0}, rebuildCount{0};

struct alignas(16) Bytes16 {
    uint64_t lo, hi;
};

int grid(int64_t n) {
    return static_cast<int>((n + BLOCK - 1) / BLOCK);
}

cudaStream_t raw() {
    return gpu::stream().get();
}

void copyDevice(void* dst, const void* src, size_t bytes) {
    if (bytes > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, raw()));
    }
}

rmm::device_buffer buffer(size_t bytes) {
    return rmm::device_buffer(bytes, gpu::stream(), gpu::memoryResource());
}

// Bytes per element of a type handled in place, 0 for others.
int widthOf(cudf::data_type type) {
    if (!cudf::is_fixed_width(type)) {
        return 0;
    }
    auto w = static_cast<int>(cudf::size_of(type));
    return (w == 1 || w == 2 || w == 4 || w == 8 || w == 16) ? w : 0;
}

// dst bits [dstBit, dstBit + k) := src bits [srcBit, srcBit + k) (all valid when src is null). Atomic per bit:
// the other bits of the edge words belong to rows other versions read.
__global__ void setBitsKernel(cudf::bitmask_type* dst, cudf::size_type dstBit, const cudf::bitmask_type* src,
    cudf::size_type srcBit, cudf::size_type k) {
    auto i = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= k) {
        return;
    }
    bool valid = !src || cudf::bit_is_set(src, srcBit + i);
    auto bit = dstBit + i;
    auto word = dst + cudf::word_index(bit);
    auto m = cudf::bitmask_type{1} << cudf::intra_word_index(bit);
    if (valid) {
        atomicOr(word, m);
    } else {
        atomicAnd(word, ~m);
    }
}

void setBits(cudf::bitmask_type* dst, cudf::size_type dstBit, const cudf::bitmask_type* src,
    cudf::size_type srcBit, cudf::size_type k) {
    if (k > 0) {
        setBitsKernel<<<grid(k), BLOCK, 0, raw()>>>(dst, dstBit, src, srcBit, k);
        GG_CUDA_CHECK(cudaGetLastError());
    }
}

template <typename T>
__global__ void scatterKernel(T* data, cudf::bitmask_type* mask, const int64_t* offsets, int64_t start,
    const T* values, const cudf::bitmask_type* valuesMask, cudf::size_type valuesOffset, cudf::size_type k,
    int32_t* undoPositions, T* undoValues, cudf::bitmask_type* undoMask, unsigned long long* counts) {
    auto i = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= k) {
        return;
    }
    // Offsets are ascending. Of equal ones only the last writes (the last value wins, as in cudf::scatter) and
    // keeps the original value for the undo; the others leave an entry the undo skips (position -1, valid).
    if (i + 1 < k && offsets[i + 1] == offsets[i]) {
        undoPositions[i] = -1;
        if (undoMask) {
            atomicOr(undoMask + cudf::word_index(i), cudf::bitmask_type{1} << cudf::intra_word_index(i));
        }
        return;
    }
    auto pos = static_cast<cudf::size_type>(offsets[i] - start);
    undoPositions[i] = pos;
    undoValues[i] = data[pos];
    bool oldValid = !mask || cudf::bit_is_set(mask, pos);
    if (undoMask && oldValid) {
        atomicOr(undoMask + cudf::word_index(i), cudf::bitmask_type{1} << cudf::intra_word_index(i));
    }
    bool newValid = !valuesMask || cudf::bit_is_set(valuesMask, valuesOffset + i);
    data[pos] = values[valuesOffset + i];
    if (mask) {
        auto m = cudf::bitmask_type{1} << cudf::intra_word_index(pos);
        if (newValid) {
            atomicOr(mask + cudf::word_index(pos), m);
        } else {
            atomicAnd(mask + cudf::word_index(pos), ~m);
        }
    }
    if (counts) {
        if (!oldValid) {
            atomicAdd(counts, 1ull);
        }
        if (!newValid) {
            atomicAdd(counts + 1, 1ull);
        }
    }
}

template <typename T>
__global__ void undoKernel(T* data, cudf::bitmask_type* mask, cudf::size_type size, const int32_t* positions,
    const T* values, const cudf::bitmask_type* valuesMask, cudf::size_type valuesOffset, cudf::size_type k) {
    auto i = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= k) {
        return;
    }
    auto pos = positions[i];
    if (pos < 0 || pos >= size) {
        return;
    }
    data[pos] = values[valuesOffset + i];
    if (mask) {
        bool valid = !valuesMask || cudf::bit_is_set(valuesMask, valuesOffset + i);
        auto m = cudf::bitmask_type{1} << cudf::intra_word_index(pos);
        if (valid) {
            atomicOr(mask + cudf::word_index(pos), m);
        } else {
            atomicAnd(mask + cudf::word_index(pos), ~m);
        }
    }
}

// Calls f with the element type of width w.
template <typename F>
void byWidth(int w, F&& f) {
    switch (w) {
    case 1: f(uint8_t{}); break;
    case 2: f(uint16_t{}); break;
    case 4: f(uint32_t{}); break;
    case 8: f(uint64_t{}); break;
    default: f(Bytes16{}); break;
    }
}

// out[j] = offsets[index[j]] for up to four INT32 string offsets, read back with one copy.
__global__ void fetchKernel(const int32_t* a, cudf::size_type ia, const int32_t* b, cudf::size_type ib,
    const int32_t* c, cudf::size_type ic, const int32_t* d, cudf::size_type id, int64_t* out) {
    out[0] = a ? a[ia] : 0;
    out[1] = b ? b[ib] : 0;
    out[2] = c ? c[ic] : 0;
    out[3] = d ? d[id] : 0;
}

void fetch(const int32_t* a, cudf::size_type ia, const int32_t* b, cudf::size_type ib, const int32_t* c,
    cudf::size_type ic, const int32_t* d, cudf::size_type id, int64_t out[4]) {
    rmm::device_buffer dev = buffer(4 * sizeof(int64_t));
    fetchKernel<<<1, 1, 0, raw()>>>(a, ia, b, ib, c, ic, d, id, static_cast<int64_t*>(dev.data()));
    GG_CUDA_CHECK(cudaGetLastError());
    GG_CUDA_CHECK(cudaMemcpyAsync(out, dev.data(), 4 * sizeof(int64_t), cudaMemcpyDeviceToHost, raw()));
    gpu::stream().sync();
}

// dst[base + i] = add + src[srcOffset + i] - srcFirst for i in [0, k).
__global__ void shiftOffsetsKernel(int32_t* dst, cudf::size_type base, const int32_t* src, cudf::size_type srcOffset,
    int64_t srcFirst, int64_t add, cudf::size_type k) {
    auto i = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < k) {
        dst[base + i] = static_cast<int32_t>(add + src[srcOffset + i] - srcFirst);
    }
}

void shiftOffsets(int32_t* dst, cudf::size_type base, const int32_t* src, cudf::size_type srcOffset,
    int64_t srcFirst, int64_t add, cudf::size_type k) {
    if (k > 0) {
        shiftOffsetsKernel<<<grid(k), BLOCK, 0, raw()>>>(dst, base, src, srcOffset, srcFirst, add, k);
        GG_CUDA_CHECK(cudaGetLastError());
    }
}

const int32_t* stringOffsets(const cudf::column_view& strings) {
    if (strings.num_children() == 0) {
        return nullptr;
    }
    return strings.child(0).head<int32_t>(); // offset applied by the callers
}

bool int32Offsets(const cudf::column_view& strings) {
    return strings.num_children() > 0 && strings.child(0).type().id() == cudf::type_id::INT32;
}

const cudf::bitmask_type* maskOrNull(const cudf::column_view& v) {
    return v.null_count() > 0 ? v.null_mask() : nullptr;
}

} // namespace

bool appendInPlace(std::unique_ptr<cudf::column>& owned, const cudf::column_view& rows) {
    auto& column = *owned;
    const auto type = column.type();
    if (rows.type() != type) {
        return false;
    }
    const auto n = column.size();
    const auto k = rows.size();
    const auto nulls = column.null_count();
    const int w = widthOf(type);
    const bool strings = type.id() == cudf::type_id::STRING;
    if (!w && !(strings && column.num_children() == 1 && int32Offsets(rows) &&
                  column.child(0).type().id() == cudf::type_id::INT32)) {
        return false;
    }
    if (k == 0) {
        return true;
    }
    auto contents = column.release();
    auto& data = *contents.data;
    auto& mask = *contents.null_mask;
    std::unique_ptr<cudf::column> offsetsChild;
    cudf::column::contents offsetsContents;
    if (strings) {
        offsetsChild = std::move(contents.children[0]);
        offsetsContents = offsetsChild->release();
    }
    auto offsetsData = [&]() { return static_cast<int32_t*>(offsetsContents.data->data()); };
    auto restore = [&]() {
        std::vector<std::unique_ptr<cudf::column>> children;
        if (strings) {
            children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n + 1,
                std::move(*offsetsContents.data), rmm::device_buffer{}, 0));
        }
        owned = std::make_unique<cudf::column>(type, n, std::move(data), std::move(mask), nulls, std::move(children));
    };
    const bool needMask = mask.size() > 0 || rows.null_count() > 0;
    const size_t total = static_cast<size_t>(n) + static_cast<size_t>(k);
    try {
        int64_t bounds[4] = {0, 0, 0, 0};
        size_t capRows = 0;
        if (strings) {
            capRows = offsetsContents.data->size() / sizeof(int32_t);
            capRows = capRows > 0 ? capRows - 1 : 0;
            const auto rowsOffsets = stringOffsets(rows);
            fetch(offsetsData(), n, rowsOffsets, rows.offset(), rowsOffsets, rows.offset() + k, nullptr, 0, bounds);
            const int64_t chars = bounds[0] + (bounds[2] - bounds[1]);
            if (chars > INT_MAX || static_cast<size_t>(chars) > data.size()) {
                restore();
                return false;
            }
        } else {
            capRows = data.size() / static_cast<size_t>(w);
        }
        if (total > capRows || (mask.size() > 0 && mask.size() * 8 < total)) {
            restore();
            return false;
        }
        if (needMask && mask.size() == 0) {
            mask = buffer(cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(capRows)));
            GG_CUDA_CHECK(cudaMemsetAsync(mask.data(), 0xFF, mask.size(), raw()));
        }
        // From here on nothing allocates: the writes cannot be left half done by an exception.
        if (strings) {
            const auto added = bounds[2] - bounds[1];
            const auto* chars = rows.head<char>() + bounds[1];
            copyDevice(static_cast<char*>(data.data()) + bounds[0], chars, static_cast<size_t>(added));
            shiftOffsets(offsetsData(), n + 1, stringOffsets(rows), rows.offset() + 1, bounds[1], bounds[0], k);
        } else {
            copyDevice(static_cast<char*>(data.data()) + static_cast<size_t>(n) * w,
                rows.head<char>() + static_cast<size_t>(rows.offset()) * w, static_cast<size_t>(k) * w);
        }
        if (mask.size() > 0) {
            setBits(static_cast<cudf::bitmask_type*>(mask.data()), n, maskOrNull(rows), rows.offset(), k);
        }
    } catch (...) {
        restore();
        throw;
    }
    std::vector<std::unique_ptr<cudf::column>> children;
    if (strings) {
        children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n + k + 1,
            std::move(*offsetsContents.data), rmm::device_buffer{}, 0));
    }
    owned = std::make_unique<cudf::column>(type, n + k, std::move(data), std::move(mask), nulls + rows.null_count(),
        std::move(children));
    return true;
}

std::unique_ptr<cudf::column> appendWithCapacity(const cudf::column_view& column, const cudf::column_view& rows,
    cudf::size_type capacity) {
    const auto type = column.type();
    const auto n = column.size();
    const auto k = rows.size();
    const int w = widthOf(type);
    const bool strings = type.id() == cudf::type_id::STRING && (column.size() == 0 || int32Offsets(column)) &&
                         rows.size() > 0 && int32Offsets(rows);
    if (rows.type() != type || (!w && !strings)) {
        return cudf::concatenate(std::vector<cudf::column_view>{column, rows}, gpu::stream(), gpu::memoryResource());
    }
    const auto total = n + k;
    capacity = std::max(capacity, total);
    const auto nulls = column.null_count() + rows.null_count();
    rmm::device_buffer mask;
    if (nulls > 0) {
        mask = buffer(cudf::bitmask_allocation_size_bytes(capacity));
    }
    rmm::device_buffer data;
    std::vector<std::unique_ptr<cudf::column>> children;
    if (strings) {
        int64_t b[4];
        const auto co = column.size() > 0 ? stringOffsets(column) : nullptr;
        const auto ro = stringOffsets(rows);
        fetch(co, column.offset(), co, column.offset() + n, ro, rows.offset(), ro, rows.offset() + k, b);
        const int64_t oldChars = b[1] - b[0];
        const int64_t added = b[3] - b[2];
        const int64_t chars = oldChars + added;
        if (chars > INT_MAX) {
            return cudf::concatenate(std::vector<cudf::column_view>{column, rows}, gpu::stream(),
                gpu::memoryResource());
        }
        // Room for the characters of `capacity` rows of the same mean length.
        // At least 8 bytes per spare row, so that rows of empty or very short strings still leave room.
        int64_t capChars = std::max<int64_t>(chars * capacity / std::max(total, 1),
            chars + 8 * static_cast<int64_t>(capacity - total));
        capChars = std::min<int64_t>(capChars, INT_MAX);
        data = buffer(static_cast<size_t>(capChars));
        rmm::device_buffer offsets = buffer((static_cast<size_t>(capacity) + 1) * sizeof(int32_t));
        copyDevice(data.data(), column.head<char>() + b[0], static_cast<size_t>(oldChars));
        copyDevice(static_cast<char*>(data.data()) + oldChars, rows.head<char>() + b[2], static_cast<size_t>(added));
        auto* out = static_cast<int32_t*>(offsets.data());
        if (co) {
            shiftOffsets(out, 0, co, column.offset(), b[0], 0, n + 1);
        } else {
            GG_CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(int32_t), raw()));
        }
        shiftOffsets(out, n + 1, ro, rows.offset() + 1, b[2], oldChars, k);
        children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, total + 1,
            std::move(offsets), rmm::device_buffer{}, 0));
    } else {
        data = buffer(static_cast<size_t>(capacity) * w);
        copyDevice(data.data(), column.head<char>() + static_cast<size_t>(column.offset()) * w,
            static_cast<size_t>(n) * w);
        copyDevice(static_cast<char*>(data.data()) + static_cast<size_t>(n) * w,
            rows.head<char>() + static_cast<size_t>(rows.offset()) * w, static_cast<size_t>(k) * w);
    }
    if (nulls > 0) {
        auto* m = static_cast<cudf::bitmask_type*>(mask.data());
        GG_CUDA_CHECK(cudaMemsetAsync(mask.data(), 0, mask.size(), raw()));
        setBits(m, 0, maskOrNull(column), column.offset(), n);
        setBits(m, n, maskOrNull(rows), rows.offset(), k);
    }
    return std::make_unique<cudf::column>(type, total, std::move(data), std::move(mask), nulls, std::move(children));
}

bool scatterInPlace(std::unique_ptr<cudf::column>& owned, const cudf::column_view& offsets, int64_t start,
    const cudf::column_view& values, std::unique_ptr<cudf::column>& undoPositions,
    std::unique_ptr<cudf::column>& undoValues) {
    auto& column = *owned;
    const auto type = column.type();
    const int w = widthOf(type);
    if (!w || values.type() != type || offsets.type().id() != cudf::type_id::INT64 || offsets.null_count() > 0 ||
        offsets.size() != values.size()) {
        return false;
    }
    const auto n = column.size();
    const auto k = values.size();
    const auto nulls = column.null_count();
    auto contents = column.release();
    auto& data = *contents.data;
    auto& mask = *contents.null_mask;
    const bool hadMask = mask.size() > 0;
    rmm::device_buffer posBuffer, valBuffer, undoMask, counts;
    try {
        if (!hadMask && values.null_count() > 0) {
            auto capRows = static_cast<cudf::size_type>(data.size() / static_cast<size_t>(w));
            mask = buffer(cudf::bitmask_allocation_size_bytes(std::max(capRows, n)));
            GG_CUDA_CHECK(cudaMemsetAsync(mask.data(), 0xFF, mask.size(), raw()));
        }
        posBuffer = buffer(static_cast<size_t>(k) * sizeof(int32_t));
        valBuffer = buffer(static_cast<size_t>(k) * w);
        if (hadMask) {
            undoMask = buffer(cudf::bitmask_allocation_size_bytes(k));
            GG_CUDA_CHECK(cudaMemsetAsync(undoMask.data(), 0, undoMask.size(), raw()));
        }
        if (mask.size() > 0) {
            counts = buffer(2 * sizeof(unsigned long long));
            GG_CUDA_CHECK(cudaMemsetAsync(counts.data(), 0, counts.size(), raw()));
        }
    } catch (...) {
        owned = std::make_unique<cudf::column>(type, n, std::move(data), std::move(mask), nulls);
        throw;
    }
    if (k > 0) {
        byWidth(w, [&](auto t) {
            using T = decltype(t);
            scatterKernel<T><<<grid(k), BLOCK, 0, raw()>>>(static_cast<T*>(data.data()),
                mask.size() ? static_cast<cudf::bitmask_type*>(mask.data()) : nullptr, offsets.data<int64_t>(), start,
                static_cast<const T*>(values.head()), maskOrNull(values), values.offset(), k, static_cast<int32_t*>(posBuffer.data()),
                static_cast<T*>(valBuffer.data()),
                hadMask ? static_cast<cudf::bitmask_type*>(undoMask.data()) : nullptr,
                counts.size() ? static_cast<unsigned long long*>(counts.data()) : nullptr);
        });
        if (auto error = cudaGetLastError(); error != cudaSuccess) {
            owned = std::make_unique<cudf::column>(type, n, std::move(data), std::move(mask), nulls); // not launched
            GG_CUDA_CHECK(error);
        }
    }
    cudf::size_type newNulls = 0, undoNulls = 0;
    if (counts.size() > 0) {
        unsigned long long c[2] = {0, 0};
        try {
            GG_CUDA_CHECK(cudaMemcpyAsync(c, counts.data(), sizeof(c), cudaMemcpyDeviceToHost, raw()));
            gpu::stream().sync();
        } catch (...) {
            // Put the old values back before the column goes back to its chunk (best effort: the GPU failed).
            if (k > 0) {
                byWidth(w, [&](auto t) {
                    using T = decltype(t);
                    undoKernel<T><<<grid(k), BLOCK, 0, raw()>>>(static_cast<T*>(data.data()),
                        static_cast<cudf::bitmask_type*>(mask.data()), n, static_cast<const int32_t*>(posBuffer.data()),
                        static_cast<const T*>(valBuffer.data()),
                        hadMask ? static_cast<const cudf::bitmask_type*>(undoMask.data()) : nullptr, 0, k);
                });
                (void)cudaGetLastError();
            }
            owned = std::make_unique<cudf::column>(type, n, std::move(data), std::move(mask), nulls);
            throw;
        }
        undoNulls = static_cast<cudf::size_type>(c[0]);
        newNulls = nulls - undoNulls + static_cast<cudf::size_type>(c[1]);
    } else {
        newNulls = values.null_count();
    }
    owned = std::make_unique<cudf::column>(type, n, std::move(data), std::move(mask), newNulls);
    undoPositions = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, k, std::move(posBuffer),
        rmm::device_buffer{}, 0);
    if (!hadMask) {
        undoMask = rmm::device_buffer{};
    }
    undoValues = std::make_unique<cudf::column>(type, k, std::move(valBuffer), std::move(undoMask), undoNulls);
    return true;
}

void applyUndo(cudf::column& column, const cudf::column_view& positions, const cudf::column_view& values,
    bool recount) {
    const auto type = column.type();
    const int w = widthOf(type);
    if (!w || values.type() != type) {
        throw InternalException("applyUndo: undo of a type not written in place");
    }
    const auto n = column.size();
    if (values.null_count() > 0 && !column.nullable()) {
        column.set_null_mask(cudf::create_null_mask(n, cudf::mask_state::ALL_VALID, gpu::stream(),
                                 gpu::memoryResource()),
            0);
    }
    auto k = values.size();
    if (k > 0) {
        auto view = column.mutable_view();
        byWidth(w, [&](auto t) {
            using T = decltype(t);
            undoKernel<T><<<grid(k), BLOCK, 0, raw()>>>(static_cast<T*>(view.head()), view.null_mask(), n,
                positions.data<int32_t>(), static_cast<const T*>(values.head()), maskOrNull(values), values.offset(), k);
        });
        GG_CUDA_CHECK(cudaGetLastError());
    }
    if (recount && column.nullable()) {
        column.set_null_count(cudf::null_count(column.view().null_mask(), 0, n, gpu::stream()));
    }
}

void revertInPlace(std::unique_ptr<cudf::column>& column, cudf::size_type rows, cudf::size_type nulls,
    const cudf::column* positions, const cudf::column* values) {
    // No device allocation: the old null count is given, the undo kernel writes in place.
    if (positions && positions->size() > 0) {
        applyUndo(*column, positions->view(), values->view(), false);
    }
    const auto type = column->type();
    auto contents = column->release();
    std::vector<std::unique_ptr<cudf::column>> children;
    if (!contents.children.empty()) { // strings: the offsets of the first rows
        auto offsets = contents.children[0]->release();
        children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, rows + 1,
            std::move(*offsets.data), rmm::device_buffer{}, 0));
    }
    column = std::make_unique<cudf::column>(type, rows, std::move(*contents.data), std::move(*contents.null_mask), nulls,
        std::move(children));
}

ChunkWriteStats chunkWriteStats() {
    return {inPlaceCount.load(), copiedCount.load(), copiedBytesCount.load(), rebuildCount.load()};
}

void noteChunkWrite(bool inPlace, uint64_t copiedBytes) {
    (inPlace ? inPlaceCount : copiedCount)++;
    copiedBytesCount += copiedBytes;
}

void noteChunkRebuild() {
    rebuildCount++;
}

} // namespace creekdb::storage
