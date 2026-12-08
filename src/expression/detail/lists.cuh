#pragma once

// Helpers for LIST columns: the elements of a (possibly sliced) list column, rebuilding a list
// column around new elements, and the parent row of every element.

#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <rmm/device_uvector.hpp>

#include "expression/detail/kernels.cuh"

namespace creekdb::kernels {

// Offsets of the view's rows (INT32, size + 1), as a device pointer into the original offsets.
inline const int32_t* listOffsets(cudf::column_view list) {
    return cudf::lists_column_view(list).offsets().data<int32_t>() + list.offset();
}

// The elements of the view's rows (offsets[0] .. offsets[size]).
inline cudf::column_view listElements(cudf::column_view list) {
    return cudf::lists_column_view(list).get_sliced_child(gpu::stream());
}

// Offsets rebased to start at 0.
inline std::unique_ptr<cudf::column> rebasedOffsets(cudf::column_view list) {
    const auto n = list.size();
    auto out = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, n + 1,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto* o = out->mutable_view().data<int32_t>();
    if (n == 0 && cudf::lists_column_view(list).offsets().size() == 0) {
        GG_CUDA_CHECK(cudaMemsetAsync(o, 0, sizeof(int32_t), gpu::stream().get()));
        return out;
    }
    const int32_t* in = listOffsets(list);
    forEach(static_cast<int64_t>(n) + 1, [=] __device__(int64_t i) { o[i] = in[i] - in[0]; });
    return out;
}

// A list column with the rows (offsets, NULLs) of `list` and `elements` as its elements.
inline std::unique_ptr<cudf::column> withElements(cudf::column_view list,
    std::unique_ptr<cudf::column> elements) {
    return cudf::make_lists_column(list.size(), rebasedOffsets(list), std::move(elements),
        list.null_count(), cudf::copy_bitmask(list, gpu::stream(), gpu::memoryResource()));
}

// For every element of `list`, the row it belongs to (INT32).
inline std::unique_ptr<cudf::column> parentRows(cudf::column_view list) {
    const auto n = list.size();
    auto elements = listElements(list).size();
    auto out = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, elements,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    if (elements == 0) {
        return out;
    }
    auto* p = out->mutable_view().data<int32_t>();
    const int32_t* o = listOffsets(list);
    forEach(n, [=] __device__(int64_t row) {
        for (int32_t j = o[row]; j < o[row + 1]; j++) {
            p[j - o[0]] = static_cast<int32_t>(row);
        }
    });
    return out;
}

} // namespace creekdb::kernels
