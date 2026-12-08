// RL-04: runs of equal keys in sorted rows. On its own because the row comparators take long to compile.
#include "processor/operator/window_runs.h"

#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/table/table_device_view.cuh>
#include <rmm/exec_policy.hpp>
#include <thrust/scan.h>

#include "common/gpu.h"
#include "expression/detail/kernels.cuh"

namespace creekdb::processor {

namespace {

template <typename Eq>
void markChanges(Eq eq, int32_t* flags, cudf::size_type n) {
    kernels::forEach(n, [=] __device__(int64_t i) {
        flags[i] = i > 0 && !eq(static_cast<cudf::size_type>(i - 1), static_cast<cudf::size_type>(i)) ? 1 : 0;
    });
}

} // namespace

RunLayout runsOf(const cudf::table_view& keys, cudf::size_type n) {
    RunLayout out{rmm::device_uvector<int32_t>(static_cast<size_t>(n), gpu::stream(), gpu::memoryResource()),
        rmm::device_uvector<int32_t>(static_cast<size_t>(n) + 1, gpu::stream(), gpu::memoryResource())};
    auto* flags = out.id.data();
    if (keys.num_columns() == 0) {
        kernels::forEach(n, [=] __device__(int64_t i) { flags[i] = 0; });
    } else {
        namespace row = cudf::detail::row::equality;
        row::self_comparator comparator(keys, gpu::stream(), gpu::memoryResource());
        const auto nullate = cudf::nullate::DYNAMIC{cudf::has_nested_nulls(keys)};
        if (cudf::has_nested_columns(keys)) {
            markChanges(comparator.equal_to<true>(nullate, cudf::null_equality::EQUAL), flags, n);
        } else {
            markChanges(comparator.equal_to<false>(nullate, cudf::null_equality::EQUAL), flags, n);
        }
        gpu::stream().sync(); // the comparator's device views go away with it
    }
    thrust::inclusive_scan(rmm::exec_policy(gpu::stream(), gpu::memoryResource()), flags, flags + n, flags);
    const auto runs = static_cast<size_t>(out.id.element(static_cast<size_t>(n) - 1, gpu::stream())) + 1;
    auto* starts = out.starts.data();
    const auto* id = out.id.data();
    kernels::forEach(n, [=] __device__(int64_t i) {
        if (i == 0 || id[i] != id[i - 1]) {
            starts[id[i]] = static_cast<int32_t>(i);
        }
    });
    out.starts.resize(runs + 1, gpu::stream());
    const int32_t rows = n;
    out.starts.set_element(runs, rows, gpu::stream());
    return out;
}

} // namespace creekdb::processor
