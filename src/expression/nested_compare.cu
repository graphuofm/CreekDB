// FN-CMP for nested types: lexicographic comparison of LIST / STRUCT / MAP rows with cuDF's row
// comparator. NULL rows compare to NULL; a NULL inside compares greater than any value and equal to
// another NULL, as in the reference ([3, 4] > [3, NULL] is false).

#include <cudf/detail/row_operator/lexicographic.cuh>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/table/table_view.hpp>

#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"

namespace creekdb {

namespace {

using cudf::detail::row::lhs_index_type;
using cudf::detail::row::rhs_index_type;

template<typename Less>
std::unique_ptr<cudf::column> runCompare(Less less, kernels::In<int8_t> lv, kernels::In<int8_t> rv,
    cudf::size_type n, CmpOp op) {
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
        [=] __device__(cudf::size_type i, bool& out) {
            if (!lv.valid(i) || !rv.valid(i)) {
                return false;
            }
            const bool lessThan =
                less(static_cast<lhs_index_type>(i), static_cast<rhs_index_type>(i));
            const bool greater =
                less(static_cast<rhs_index_type>(i), static_cast<lhs_index_type>(i));
            switch (op) {
            case CmpOp::EQ: out = !lessThan && !greater; break;
            case CmpOp::NE: out = lessThan || greater; break;
            case CmpOp::LT: out = lessThan; break;
            case CmpOp::LE: out = !greater; break;
            case CmpOp::GT: out = greater; break;
            case CmpOp::GE: out = !lessThan; break;
            }
            return true;
        });
}

template<typename Less>
std::unique_ptr<cudf::column> runListCompare(Less less, kernels::In<int8_t> lv, kernels::In<int8_t> rv,
    const int32_t* lo, const int32_t* ro, cudf::size_type n, CmpOp op) {
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
        [=] __device__(cudf::size_type i, bool& out) {
            if (!lv.valid(i) || !rv.valid(i)) {
                return false;
            }
            const int32_t ln = lo[i + 1] - lo[i], rn = ro[i + 1] - ro[i];
            int order = ln < rn ? -1 : ln > rn ? 1 : 0;
            const int32_t common = ln < rn ? ln : rn;
            for (int32_t j = 0; j < common; j++) {
                const auto a = static_cast<lhs_index_type>(lo[i] + j);
                const auto b = static_cast<rhs_index_type>(ro[i] + j);
                if (less(a, b)) {
                    order = -1;
                    break;
                }
                if (less(b, a)) {
                    order = 1;
                    break;
                }
            }
            switch (op) {
            case CmpOp::EQ: out = order == 0; break;
            case CmpOp::NE: out = order != 0; break;
            case CmpOp::LT: out = order < 0; break;
            case CmpOp::LE: out = order <= 0; break;
            case CmpOp::GT: out = order > 0; break;
            case CmpOp::GE: out = order >= 0; break;
            }
            return true;
        });
}

// cuDF's comparator orders a NULL inside a list by definition level, always first. A list of
// non-list elements is compared here, element by element, with the same comparator on the children.
std::unique_ptr<cudf::column> compareFlatLists(cudf::column_view l, cudf::column_view r, CmpOp op) {
    using namespace cudf::detail::row::lexicographic;
    cudf::lists_column_view ll(l), rl(r);
    auto lchild = ll.child();
    auto rchild = rl.child();
    cudf::table_view lt({lchild});
    cudf::table_view rt({rchild});
    const std::vector<cudf::null_order> nullsLast{cudf::null_order::AFTER};
    two_table_comparator comparator(lt, rt, {}, nullsLast, gpu::stream());
    auto lv = kernels::inColumn<int8_t>(l);
    auto rv = kernels::inColumn<int8_t>(r);
    lv.data = nullptr;
    rv.data = nullptr;
    const int32_t* lo = ll.offsets_begin();
    const int32_t* ro = rl.offsets_begin();
    if (cudf::has_nested_columns(lt)) {
        return runListCompare(comparator.less<true>(cudf::nullate::YES{}), lv, rv, lo, ro, l.size(), op);
    }
    return runListCompare(comparator.less<false>(cudf::nullate::YES{}), lv, rv, lo, ro, l.size(), op);
}

} // namespace

std::unique_ptr<cudf::column> compareNested(cudf::column_view l, cudf::column_view r, CmpOp op) {
    using namespace cudf::detail::row::lexicographic;
    if (l.type().id() == cudf::type_id::LIST &&
        cudf::lists_column_view(l).child().type().id() != cudf::type_id::LIST &&
        cudf::lists_column_view(r).child().type().id() != cudf::type_id::LIST) {
        return compareFlatLists(l, r, op);
    }
    cudf::table_view lt({l});
    cudf::table_view rt({r});
    const std::vector<cudf::null_order> nullsLast{cudf::null_order::AFTER};
    two_table_comparator comparator(lt, rt, {}, nullsLast, gpu::stream());
    auto lv = kernels::inColumn<int8_t>(l);
    auto rv = kernels::inColumn<int8_t>(r);
    lv.data = nullptr;
    rv.data = nullptr;
    if (cudf::has_nested_columns(lt)) {
        return runCompare(comparator.less<true>(cudf::nullate::YES{}), lv, rv, l.size(), op);
    }
    return runCompare(comparator.less<false>(cudf::nullate::YES{}), lv, rv, l.size(), op);
}

} // namespace creekdb
