#include "processor/operator/batch_util.h"

#include <cudf/binaryop.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/table/table_view.hpp>

#include "common/gpu.h"

namespace creekdb::processor {

std::unique_ptr<cudf::column> rowNumberInRuns(const cudf::column_view& sorted) {
    cudf::table_view t({sorted});
    auto first = cudf::lower_bound(t, t, {cudf::order::ASCENDING}, {cudf::null_order::AFTER},
        gpu::stream());
    cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream());
    auto seq = cudf::sequence(sorted.size(), zero, gpu::stream());
    return cudf::binary_operation(seq->view(), first->view(), cudf::binary_operator::SUB,
        cudf::data_type{cudf::type_id::INT64}, gpu::stream());
}

std::unique_ptr<cudf::column> inRange(const cudf::column_view& x, int64_t lo, int64_t hi) {
    const cudf::data_type boolType{cudf::type_id::BOOL8};
    cudf::numeric_scalar<int64_t> loS(lo, true, gpu::stream());
    auto geLo = cudf::binary_operation(x, loS, cudf::binary_operator::GREATER_EQUAL, boolType,
        gpu::stream());
    if (hi < 0) {
        return geLo;
    }
    cudf::numeric_scalar<int64_t> hiS(hi, true, gpu::stream());
    auto ltHi = cudf::binary_operation(x, hiS, cudf::binary_operator::LESS, boolType, gpu::stream());
    return cudf::binary_operation(geLo->view(), ltHi->view(), cudf::binary_operator::LOGICAL_AND,
        boolType, gpu::stream());
}

} // namespace creekdb::processor
