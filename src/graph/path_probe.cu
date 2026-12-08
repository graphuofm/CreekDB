#include "graph/path_probe.h"

#include <limits>

#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table_view.hpp>

#include "creekdb/exception.h"
#include "graph/csr.h"
#include "graph/detail/device_utils.cuh"

namespace creekdb::graph {

using namespace detail;

std::unique_ptr<cudf::column> probeProperty(cudf::column_view ids,
    const std::vector<uint32_t>& tables, const PropertyFetch& fetch, cudf::data_type type) {
    if (ids.type().id() != cudf::type_id::INT64) {
        throw RuntimeException("probeProperty: ids must be INT64 (INTERNAL_ID)");
    }
    int64_t n = ids.size();
    const int64_t* data = ids.data<int64_t>();
    const uint32_t* nulls = ids.nullable() ? ids.null_mask() : nullptr;
    auto offset = ids.offset();
    // map[i]: row of the concatenated fetched values; out of range (null) by default. (cuDF
    // gather reads negative indices from the end, so -1 would not do.)
    auto map = deviceVector<int32_t>(n);
    thrust::fill(policy(), map.begin(), map.end(), std::numeric_limits<int32_t>::max());
    std::vector<std::unique_ptr<cudf::column>> fetched;
    int64_t base = 0;
    for (uint32_t table : tables) {
        auto positions = deviceVector<int64_t>(n);
        auto counting = thrust::make_counting_iterator<int64_t>(0);
        auto end = thrust::copy_if(policy(), counting, counting + n, positions.begin(),
            [=] __device__(int64_t i) -> bool {
                int64_t j = i + offset;
                bool valid = nulls == nullptr || ((nulls[j >> 5] >> (j & 31)) & 1u);
                return valid && internalIdTable(data[i]) == table;
            });
        int64_t count = end - positions.begin();
        if (count == 0) {
            continue;
        }
        auto offsets = deviceVector<int64_t>(count);
        const int64_t* pos = positions.data();
        thrust::transform(policy(), pos, pos + count, offsets.begin(),
            [=] __device__(int64_t i) -> int64_t { return internalIdOffset(data[i]); });
        auto offsetColumn = std::make_unique<cudf::column>(
            cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(count),
            offsets.release(), rmm::device_buffer{}, 0);
        auto values = fetch(table, offsetColumn->view());
        if (!values) {
            continue; // the table has no such property: nulls
        }
        if (values->size() != count || values->type() != type) {
            throw RuntimeException("probeProperty: fetch returned the wrong size or type");
        }
        int32_t* m = map.data();
        int64_t b = base;
        thrust::for_each(policy(), counting, counting + count,
            [=] __device__(int64_t k) { m[pos[k]] = static_cast<int32_t>(b + k); });
        base += count;
        fetched.push_back(std::move(values));
    }
    if (base > std::numeric_limits<cudf::size_type>::max()) {
        throw RuntimeException("probeProperty: too many values");
    }
    std::unique_ptr<cudf::column> all;
    if (fetched.empty()) {
        auto nullScalar = cudf::make_default_constructed_scalar(type, stream(),
            gpu::memoryResource());
        nullScalar->set_valid_async(false, stream());
        return cudf::make_column_from_scalar(*nullScalar, static_cast<cudf::size_type>(n),
            stream(), gpu::memoryResource());
    }
    if (fetched.size() == 1) {
        all = std::move(fetched[0]);
    } else {
        std::vector<cudf::column_view> views;
        for (auto& f : fetched) views.push_back(f->view());
        all = cudf::concatenate(views, stream(), gpu::memoryResource());
    }
    cudf::column_view mapView(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(n), map.data(), nullptr, 0);
    auto gathered = cudf::gather(cudf::table_view({all->view()}), mapView,
        cudf::out_of_bounds_policy::NULLIFY, stream(), gpu::memoryResource());
    return std::move(gathered->release()[0]);
}

std::unique_ptr<cudf::column> probeListProperty(cudf::column_view idLists,
    const std::vector<uint32_t>& tables, const PropertyFetch& fetch, cudf::data_type type) {
    if (idLists.type().id() != cudf::type_id::LIST) {
        throw RuntimeException("probeListProperty: input must be a LIST column");
    }
    cudf::lists_column_view lists(idLists);
    auto child = lists.get_sliced_child(stream());
    auto values = probeProperty(child, tables, fetch, type);
    // Offsets rebased to the sliced child.
    auto rows = idLists.size();
    auto offsets = deviceVector<int32_t>(rows + 1);
    const int32_t* in = lists.offsets_begin();
    thrust::transform(policy(), in, in + rows + 1, offsets.begin(),
        [=] __device__(int32_t o) -> int32_t { return o - in[0]; });
    auto offsetColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(rows + 1), offsets.release(), rmm::device_buffer{}, 0);
    rmm::device_buffer mask{};
    cudf::size_type nullCount = 0;
    if (idLists.nullable()) {
        mask = cudf::copy_bitmask(idLists, stream(), gpu::memoryResource());
        nullCount = idLists.null_count();
    }
    return cudf::make_lists_column(rows, std::move(offsetColumn), std::move(values), nullCount,
        std::move(mask));
}

} // namespace creekdb::graph
