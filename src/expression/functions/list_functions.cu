// FN-LST, EXP-07, EXP-10, EXP-11: list functions, list operators, quantifiers and lambdas.
// cuDF lists primitives where they fit; segment kernels over the offsets elsewhere. Lambdas are
// evaluated once over all elements of the batch (EvalLambda gathers outer columns per element).

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/combine.hpp>
#include <cudf/lists/contains.hpp>
#include <cudf/search.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/extract.hpp>
#include <cudf/lists/gather.hpp>
#include <cudf/lists/reverse.hpp>
#include <cudf/lists/sorting.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reshape.hpp>
#include <cudf/replace.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/unary.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/scan.h>

#include "common/cudf_types.h"
#include "expression/cast.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/lists.cuh"
#include "expression/detail/type_dispatch.h"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

const auto N = TypeID::INT64;

const LogicalType& elementType(const LogicalType& list) {
    return list.childType();
}

LogicalType listOf(const LogicalType& element) {
    return LogicalType::list(element);
}

bool isListType(const LogicalType& t) {
    return t.id() == TypeID::LIST || t.id() == TypeID::ARRAY;
}

void expectList(const ExprPtr& e, const char* fn) {
    if (!isListType(e->type) && e->type.id() != TypeID::ANY) {
        throw BinderException(std::string(fn) + " expects a LIST, got " + e->type.toString() + ".");
    }
}

LogicalType listTypeOf(const ExprPtr& e) {
    return e->type.id() == TypeID::ANY ? LogicalType::list(TypeID::ANY) : e->type;
}

// LIST views; ARRAY arguments keep their layout (both are cuDF LIST columns).
cudf::lists_column_view lists(const Operand& op, cudf::size_type n) {
    return cudf::lists_column_view(op.materialize(n));
}

std::unique_ptr<cudf::column> toInt64(std::unique_ptr<cudf::column> c) {
    return cudf::cast(c->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(),
        gpu::memoryResource());
}

std::unique_ptr<cudf::column> sizes(cudf::column_view list) {
    return toInt64(cudf::lists::count_elements(cudf::lists_column_view(list), gpu::stream(),
        gpu::memoryResource()));
}

// A list column from per-row element ranges [begin, end) of `list` (indices relative to the row).
// f(row, size, begin&, end&) -> keep row (else NULL).
template<typename F>
std::unique_ptr<cudf::column> sliceRows(cudf::column_view list, F f) {
    const auto n = list.size();
    const int32_t* o = kernels::listOffsets(list);
    auto parent = kernels::inColumn<int8_t>(list);
    parent.data = nullptr;
    rmm::device_uvector<int32_t> begins(n, gpu::stream(), gpu::memoryResource());
    rmm::device_uvector<int32_t> lens(static_cast<size_t>(n) + 1, gpu::stream(), gpu::memoryResource());
    auto* b = begins.data();
    auto* l = lens.data();
    auto [mask, nulls] = kernels::makeValidity(n, [=] __device__(cudf::size_type i) {
        int64_t begin = 0, end = 0;
        bool valid = parent.valid(i) && f(i, static_cast<int64_t>(o[i + 1] - o[i]), begin, end);
        if (!valid || end < begin) {
            begin = end = 0;
        }
        b[i] = static_cast<int32_t>(begin);
        l[i] = static_cast<int32_t>(end - begin);
        return valid;
    });
    GG_CUDA_CHECK(cudaMemsetAsync(l + n, 0, sizeof(int32_t), gpu::stream().get()));
    auto offsets = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, n + 1,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto* off = offsets->mutable_view().data<int32_t>();
    thrust::exclusive_scan(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), l,
        l + n + 1, off);
    int32_t total = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&total, off + n, sizeof(int32_t), cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    auto map = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, total,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto* m = map->mutable_view().data<int32_t>();
    const int32_t first = 0;
    (void)first;
    kernels::forEach(n, [=] __device__(int64_t i) {
        for (int32_t k = 0; k < l[i]; k++) {
            m[off[i] + k] = o[i] - o[0] + b[i] + k;
        }
    });
    auto elements = kernels::listElements(list);
    auto gathered = cudf::gather(cudf::table_view({elements}), map->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), gpu::memoryResource());
    auto child = std::move(gathered->release()[0]);
    return cudf::make_lists_column(n, std::move(offsets), std::move(child), nulls, std::move(mask));
}

// ---------------------------------------------------------------------------------------------
// Construction, size, extract, slice

std::unique_ptr<cudf::column> listCreation(std::vector<Operand>& args, const ExecContext& ec) {
    // Same as the LIST expression node: interleave the arguments.
    std::vector<ExprPtr> unused;
    (void)unused;
    const auto n = ec.numRows;
    const auto k = static_cast<cudf::size_type>(args.size());
    rowsInOneColumn(static_cast<uint64_t>(n) * args.size(), "A list column");
    std::unique_ptr<cudf::column> child;
    if (k == 0) {
        child = makeNullChild(elementType(ec.resultType()), 0);
    } else {
        std::vector<cudf::column_view> views;
        for (auto& a : args) {
            views.push_back(a.materialize(n));
        }
        child = cudf::interleave_columns(cudf::table_view(views), gpu::stream(), gpu::memoryResource());
    }
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
    cudf::numeric_scalar<int32_t> step(k, true, gpu::stream());
    auto offsets = cudf::sequence(n + 1, zero, step, gpu::stream(), gpu::memoryResource());
    return cudf::make_lists_column(n, std::move(offsets), std::move(child), 0, rmm::device_buffer{});
}

std::unique_ptr<cudf::column> sizeFn(std::vector<Operand>& args, const ExecContext& ec) {
    return sizes(args[0].materialize(ec.numRows));
}

std::unique_ptr<cudf::column> listExtract(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto list = args[0].materialize(n);
    const int32_t* o = kernels::listOffsets(list);
    auto parent = kernels::inColumn<int8_t>(list);
    parent.data = nullptr;
    auto idx = kernels::in<int64_t>(args[1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    // 1-based, negative from the end; 0 and out-of-range positions are errors.
    auto index = kernels::map<int32_t>(cudf::data_type{cudf::type_id::INT32}, n,
        [=] __device__(cudf::size_type i, int32_t& out) {
            out = INT32_MAX;
            if (!parent.valid(i) || !idx.valid(i)) {
                return true;
            }
            const int64_t size = o[i + 1] - o[i];
            const int64_t k = idx[i];
            if (k == 0) {
                err.raise(i, 1);
            } else if (k > size || k < -size) { // not -k > size: -INT64_MIN wraps (M-16)
                err.raise(i, 2);
            } else {
                out = static_cast<int32_t>(k > 0 ? k - 1 : size + k);
            }
            return true;
        });
    if (auto e = flag.check()) {
        if (e->code == 1) {
            throw RuntimeException("List extract takes 1-based position.");
        }
        throw RuntimeException("list_extract(list, index): index=" + operandText(args[1], e->row) +
                               " is out of range.");
    }
    return cudf::lists::extract_list_element(cudf::lists_column_view(list), index->view(),
        gpu::stream(), gpu::memoryResource());
}

// LIST_SLICE(list, from, to): 1-based inclusive; 0 means 1; negative counts from the end.
std::unique_ptr<cudf::column> listSlice(std::vector<Operand>& args, const ExecContext& ec) {
    auto list = args[0].materialize(ec.numRows);
    auto a = kernels::in<int64_t>(args[1]);
    auto b = kernels::in<int64_t>(args[2]);
    return sliceRows(list, [=] __device__(cudf::size_type i, int64_t n, int64_t& begin, int64_t& end) {
        if (!a.valid(i) || !b.valid(i)) {
            return false;
        }
        int64_t from = a[i] == 0 ? 1 : a[i];
        int64_t to = b[i];
        from = from < 0 ? n + from + 1 : from;
        to = to < 0 ? n + to + 1 : to;
        from = from < 1 ? 1 : from;
        to = to > n ? n : to;
        begin = from - 1;
        end = to;
        return true;
    });
}

std::unique_ptr<cudf::column> listConcat(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    return cudf::lists::concatenate_rows(
        cudf::table_view({args[0].materialize(n), args[1].materialize(n)}),
        cudf::lists::concatenate_null_policy::NULLIFY_OUTPUT_ROW, gpu::stream(), gpu::memoryResource());
}

// One-element lists of `values`.
std::unique_ptr<cudf::column> singletons(cudf::column_view values) {
    const auto n = values.size();
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
    cudf::numeric_scalar<int32_t> one(1, true, gpu::stream());
    auto offsets = cudf::sequence(n + 1, zero, one, gpu::stream(), gpu::memoryResource());
    return cudf::make_lists_column(n, std::move(offsets),
        std::make_unique<cudf::column>(values, gpu::stream(), gpu::memoryResource()), 0,
        rmm::device_buffer{});
}

template<bool APPEND>
std::unique_ptr<cudf::column> listAppend(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto one = singletons(args[1].materialize(n));
    auto list = args[0].materialize(n);
    return cudf::lists::concatenate_rows(
        APPEND ? cudf::table_view({list, one->view()}) : cudf::table_view({one->view(), list}),
        cudf::lists::concatenate_null_policy::NULLIFY_OUTPUT_ROW, gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> listPosition(std::vector<Operand>& args, const ExecContext& ec) {
    auto l = lists(args[0], ec.numRows);
    std::unique_ptr<cudf::column> idx;
    if (args[1].isConstant() && !args[1].type().isNested()) {
        idx = cudf::lists::index_of(l, args[1].scalar(), cudf::lists::duplicate_find_option::FIND_FIRST,
            gpu::stream(), gpu::memoryResource());
    } else {
        idx = cudf::lists::index_of(l, args[1].materialize(ec.numRows),
            cudf::lists::duplicate_find_option::FIND_FIRST, gpu::stream(), gpu::memoryResource());
    }
    auto in = kernels::inColumn<int32_t>(idx->view());
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            out = static_cast<int64_t>(in[i]) + 1; // -1 (absent) -> 0
            return true;
        });
}

std::unique_ptr<cudf::column> listContains(std::vector<Operand>& args, const ExecContext& ec) {
    // A constant list is one set for all rows: copied to every row, a list of 5000 reaches cuDF's limit
    // of 2^31 elements at 430,000 rows. Rows with a NULL value become NULL in the evaluator.
    const bool oneRow = !args[0].isConstant() && args[0].view().size() == 1 && ec.numRows != 1;
    if ((oneRow || (args[0].isConstant() && !args[1].isConstant())) && !args[1].type().isNested()) {
        std::unique_ptr<cudf::column> held;
        if (!oneRow) {
            held = toColumn({args[0].value()}, args[0].type());
        }
        const cudf::lists_column_view set(oneRow ? args[0].view() : held->view());
        return cudf::contains(set.get_sliced_child(gpu::stream()), args[1].materialize(ec.numRows), gpu::stream(),
            gpu::memoryResource());
    }
    if (oneRow) {
        auto repeated = cudf::repeat(cudf::table_view({args[0].view()}), ec.numRows, gpu::stream(), gpu::memoryResource());
        return cudf::lists::contains(cudf::lists_column_view(repeated->view().column(0)), args[1].materialize(ec.numRows),
            gpu::stream(), gpu::memoryResource());
    }
    auto l = lists(args[0], ec.numRows);
    if (args[1].isConstant() && !args[1].type().isNested()) {
        return cudf::lists::contains(l, args[1].scalar(), gpu::stream(), gpu::memoryResource());
    }
    return cudf::lists::contains(l, args[1].materialize(ec.numRows), gpu::stream(),
        gpu::memoryResource());
}

// LIST_HAS_ALL(a, b): every non-NULL element of b occurs in a.
std::unique_ptr<cudf::column> listHasAll(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto a = args[0].materialize(n);
    auto b = args[1].materialize(n);
    auto parents = kernels::parentRows(b);
    auto aPerElement = cudf::gather(cudf::table_view({a}), parents->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), gpu::memoryResource());
    auto found = cudf::lists::contains(cudf::lists_column_view(aPerElement->view().column(0)),
        kernels::listElements(b), gpu::stream(), gpu::memoryResource());
    auto f = kernels::inColumn<bool>(found->view());
    const int32_t* o = kernels::listOffsets(b);
    auto av = kernels::inColumn<int8_t>(a);
    auto bv = kernels::inColumn<int8_t>(b);
    av.data = bv.data = nullptr;
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
        [=] __device__(cudf::size_type i, bool& out) {
            if (!av.valid(i) || !bv.valid(i)) {
                return false;
            }
            out = true;
            for (int32_t j = o[i]; j < o[i + 1]; j++) {
                const auto e = j - o[0];
                if (f.valid(e) && !f[e]) {
                    out = false;
                    break;
                }
            }
            return true;
        });
}

// ---------------------------------------------------------------------------------------------
// Sorting, distinct, reverse, reductions

bool isNullOrderText(const Operand& op) {
    return op.isConstant() && upperCase(op.value().str()).rfind("NULLS", 0) == 0;
}

cudf::order parseOrder(const Operand& op) {
    if (!op.isConstant()) {
        throw NotImplementedException("LIST_SORT with an order that differs between rows is not supported.");
    }
    const auto s = upperCase(op.value().str());
    if (s == "ASC") {
        return cudf::order::ASCENDING;
    }
    if (s == "DESC") {
        return cudf::order::DESCENDING;
    }
    throw RuntimeException("Invalid sort order: " + op.value().str() + ".");
}

cudf::null_order parseNullOrder(const Operand& op) {
    if (!op.isConstant()) {
        throw NotImplementedException("LIST_SORT with a NULL order that differs between rows is not supported.");
    }
    const auto s = upperCase(op.value().str());
    if (s == "NULLS FIRST") {
        return cudf::null_order::BEFORE;
    }
    if (s == "NULLS LAST") {
        return cudf::null_order::AFTER;
    }
    throw RuntimeException("Invalid NULL order: " + op.value().str() + ".");
}

template<bool REVERSE>
std::unique_ptr<cudf::column> listSort(std::vector<Operand>& args, const ExecContext& ec) {
    auto order = REVERSE ? cudf::order::DESCENDING : cudf::order::ASCENDING;
    // NULLs come first by default, whatever the direction. LIST_REVERSE_SORT(list, 'NULLS LAST'):
    // the second argument is the NULL order when it reads as one.
    auto nulls = cudf::null_order::BEFORE;
    if (args.size() == 2 && isNullOrderText(args[1])) {
        nulls = parseNullOrder(args[1]);
    } else if (args.size() > 1) {
        order = parseOrder(args[1]);
    }
    if (args.size() > 2) {
        nulls = parseNullOrder(args[2]);
    }
    // cuDF's null_order is relative to the sort direction.
    if (order == cudf::order::DESCENDING) {
        nulls = nulls == cudf::null_order::BEFORE ? cudf::null_order::AFTER : cudf::null_order::BEFORE;
    }
    return cudf::lists::stable_sort_lists(lists(args[0], ec.numRows), order, nulls, gpu::stream(),
        gpu::memoryResource());
}

std::unique_ptr<cudf::column> listReverse(std::vector<Operand>& args, const ExecContext& ec) {
    return cudf::lists::reverse(lists(args[0], ec.numRows), gpu::stream(), gpu::memoryResource());
}

// Removes NULL elements.
std::unique_ptr<cudf::column> dropNullElements(cudf::column_view list) {
    auto elements = kernels::listElements(list);
    auto valid = cudf::is_valid(elements, gpu::stream(), gpu::memoryResource());
    auto mask = kernels::withElements(list, std::move(valid));
    return cudf::lists::apply_boolean_mask(cudf::lists_column_view(list),
        cudf::lists_column_view(mask->view()), gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> distinctNonNull(cudf::column_view list) {
    auto noNulls = dropNullElements(list);
    return cudf::lists::distinct(cudf::lists_column_view(noNulls->view()), cudf::null_equality::EQUAL,
        cudf::nan_equality::ALL_EQUAL, cudf::duplicate_keep_option::KEEP_FIRST, gpu::stream(),
        gpu::memoryResource());
}

std::unique_ptr<cudf::column> listDistinct(std::vector<Operand>& args, const ExecContext& ec) {
    return distinctNonNull(args[0].materialize(ec.numRows));
}

std::unique_ptr<cudf::column> listUnique(std::vector<Operand>& args, const ExecContext& ec) {
    auto d = distinctNonNull(args[0].materialize(ec.numRows));
    return sizes(d->view());
}

std::unique_ptr<cudf::column> listAnyValue(std::vector<Operand>& args, const ExecContext& ec) {
    auto list = args[0].materialize(ec.numRows);
    auto noNulls = dropNullElements(list);
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
    return cudf::lists::extract_list_element(cudf::lists_column_view(noNulls->view()), 0,
        gpu::stream(), gpu::memoryResource());
}

// LIST_SUM / LIST_PRODUCT: NULL elements are skipped; empty lists give 0 / 1.
template<bool PRODUCT>
std::unique_ptr<cudf::column> listReduce(std::vector<Operand>& args, const ExecContext& ec) {
    auto list = args[0].materialize(ec.numRows);
    const auto& type = ec.resultType();
    auto outType = toCudfType(type);
    cudf::lists_column_view l(list);
    auto child = kernels::listElements(list);
    std::unique_ptr<cudf::column> cast;
    if (child.type() != outType) {
        cast = castColumn(child, elementType(ec.argType(0)), type);
        child = cast->view();
    }
    auto agg = PRODUCT ? cudf::make_product_aggregation<cudf::segmented_reduce_aggregation>()
                       : cudf::make_sum_aggregation<cudf::segmented_reduce_aggregation>();
    auto offsets = kernels::rebasedOffsets(list);
    cudf::device_span<cudf::size_type const> span(offsets->view().data<int32_t>(),
        static_cast<size_t>(list.size()) + 1);
    auto result = cudf::segmented_reduce(child, span, *agg, outType, cudf::null_policy::EXCLUDE,
        std::nullopt, gpu::stream(), gpu::memoryResource());
    // Empty (or all-NULL) lists: the identity.
    auto identity = toScalar(type.id() == TypeID::DOUBLE ? Value(PRODUCT ? 1.0 : 0.0)
                                                         : Value(int64_t{PRODUCT ? 1 : 0}),
        type);
    result = cudf::replace_nulls(result->view(), *identity, gpu::stream(), gpu::memoryResource());
    mergeNulls(result, {list});
    return result;
}

std::unique_ptr<cudf::column> listToString(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto list = args[1].materialize(n);
    auto elements = castColumn(kernels::listElements(list), elementType(ec.argType(1)), TypeID::STRING);
    auto stringsList = kernels::withElements(list, std::move(elements));
    if (!args[0].isConstant()) {
        auto result = cudf::strings::join_list_elements(cudf::lists_column_view(stringsList->view()),
            cudf::strings_column_view(args[0].view()), cudf::string_scalar("", false, gpu::stream()),
            cudf::string_scalar("", true, gpu::stream()), cudf::strings::separator_on_nulls::NO,
            cudf::strings::output_if_empty_list::EMPTY_STRING, gpu::stream(), gpu::memoryResource());
        return result;
    }
    return cudf::strings::join_list_elements(cudf::lists_column_view(stringsList->view()),
        cudf::string_scalar(args[0].value().str(), true, gpu::stream()),
        cudf::string_scalar("", true, gpu::stream()), cudf::strings::separator_on_nulls::NO,
        cudf::strings::output_if_empty_list::EMPTY_STRING, gpu::stream(), gpu::memoryResource());
}

// RANGE(start, end[, step]): inclusive.
template<typename T>
std::unique_ptr<cudf::column> range(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto a = kernels::in<T>(args[0]);
    auto b = kernels::in<T>(args[1]);
    auto s = args.size() > 2 ? kernels::in<T>(args[2]) : kernels::inConstant<T>(true, T{1});
    rmm::device_uvector<int64_t> counts(static_cast<size_t>(n) + 1, gpu::stream(), gpu::memoryResource());
    auto* c = counts.data();
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto [mask, nulls] = kernels::makeValidity(n, [=] __device__(cudf::size_type i) {
        c[i] = 0;
        if (!a.valid(i) || !b.valid(i) || !s.valid(i)) {
            return false;
        }
        const __int128 step = s[i];
        if (step == 0) {
            err.raise(i, 1);
            return false;
        }
        const __int128 span = static_cast<__int128>(b[i]) - a[i];
        if ((span >= 0) == (step > 0) || span == 0) {
            const __int128 k = span / step + 1;
            if (k > INT32_MAX) {
                err.raise(i, 2);
                return false;
            }
            c[i] = static_cast<int64_t>(k);
        }
        return true;
    });
    if (auto e = flag.check()) {
        if (e->code == 1) {
            throw RuntimeException("Step of range cannot be 0.");
        }
        throw RuntimeException("RANGE produces too many elements.");
    }
    GG_CUDA_CHECK(cudaMemsetAsync(c + n, 0, sizeof(int64_t), gpu::stream().get()));
    thrust::exclusive_scan(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), c, c + n + 1, c);
    int64_t total = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&total, c + n, sizeof(int64_t), cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    if (total > INT32_MAX) {
        throw RuntimeException("RANGE produces too many elements.");
    }
    auto offsets = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, n + 1,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto* off = offsets->mutable_view().data<int32_t>();
    auto child = cudf::make_numeric_column(toCudfType(elementType(ec.resultType())),
        static_cast<cudf::size_type>(total), cudf::mask_state::UNALLOCATED, gpu::stream(),
        gpu::memoryResource());
    auto* v = child->mutable_view().data<T>();
    kernels::forEach(static_cast<int64_t>(n) + 1, [=] __device__(int64_t i) { off[i] = static_cast<int32_t>(c[i]); });
    // One thread per element, not per row: a single long list would keep one thread busy for seconds.
    kernels::forEach(total, [=] __device__(int64_t k) {
        int64_t lo = 0, hi = n;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (c[mid + 1] <= k) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const auto row = static_cast<cudf::size_type>(lo);
        v[k] = static_cast<T>(a[row] + (k - c[lo]) * s[row]);
    });
    return cudf::make_lists_column(n, std::move(offsets), std::move(child), nulls, std::move(mask));
}

// ---------------------------------------------------------------------------------------------
// Lambdas

const Expr& lambdaArg(const ExecContext& ec, size_t i) {
    return *ec.call.children.at(i);
}

std::unique_ptr<cudf::column> listTransform(std::vector<Operand>& args, const ExecContext& ec) {
    auto list = args[0].materialize(ec.numRows);
    auto parents = kernels::parentRows(list);
    auto elements = kernels::listElements(list);
    auto result = evalLambda(lambdaArg(ec, 1), ec.input, parents->view(), {elements}, ec.eval);
    return kernels::withElements(list, result.release(elements.size()));
}

// Lambda predicate per element, NULL counting as false.
std::unique_ptr<cudf::column> predicate(const Operand& listArg, const ExecContext& ec,
    cudf::column_view& list) {
    list = listArg.materialize(ec.numRows);
    auto parents = kernels::parentRows(list);
    auto elements = kernels::listElements(list);
    auto result = evalLambda(lambdaArg(ec, 1), ec.input, parents->view(), {elements}, ec.eval);
    auto col = result.release(elements.size());
    auto p = kernels::inColumn<bool>(col->view());
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, elements.size(),
        [=] __device__(cudf::size_type j, bool& out) {
            out = p.valid(j) && p[j];
            return true;
        });
}

std::unique_ptr<cudf::column> listFilter(std::vector<Operand>& args, const ExecContext& ec) {
    cudf::column_view list;
    auto keep = predicate(args[0], ec, list);
    auto mask = kernels::withElements(list, std::move(keep));
    return cudf::lists::apply_boolean_mask(cudf::lists_column_view(list),
        cudf::lists_column_view(mask->view()), gpu::stream(), gpu::memoryResource());
}

enum QuantKind : int { Q_ALL, Q_ANY, Q_NONE, Q_SINGLE };

template<int KIND>
std::unique_ptr<cudf::column> quantifier(std::vector<Operand>& args, const ExecContext& ec) {
    cudf::column_view list;
    auto keep = predicate(args[0], ec, list);
    auto k = kernels::inColumn<bool>(keep->view());
    const int32_t* o = kernels::listOffsets(list);
    auto parent = kernels::inColumn<int8_t>(list);
    parent.data = nullptr;
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, ec.numRows,
        [=] __device__(cudf::size_type i, bool& out) {
            if (!parent.valid(i)) {
                return false;
            }
            int64_t count = 0;
            for (int32_t j = o[i]; j < o[i + 1]; j++) {
                count += k[j - o[0]];
            }
            const int64_t size = o[i + 1] - o[i];
            switch (KIND) {
            case Q_ALL: out = count == size; break;
            case Q_ANY: out = count > 0; break;
            case Q_NONE: out = count == 0; break;
            default: out = count == 1; break;
            }
            return true;
        });
}

// LIST_REDUCE(list, (acc, x) -> expr): acc starts at the first element; one lambda evaluation per
// element position over all rows at once.
std::unique_ptr<cudf::column> listReduceLambda(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto list = args[0].materialize(n);
    const auto& type = ec.resultType();
    auto lens = sizes(list);
    auto len = kernels::inColumn<int64_t>(lens->view());
    auto parent = kernels::inColumn<int8_t>(list);
    parent.data = nullptr;
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    kernels::forEach(n, [=] __device__(int64_t i) {
        const auto row = static_cast<cudf::size_type>(i);
        if (parent.valid(row) && len[row] == 0) {
            err.raise(i);
        }
    });
    if (flag.check()) {
        throw RuntimeException("Cannot execute list_reduce on an empty list.");
    }
    int64_t maxLen = 0;
    {
        auto agg = cudf::make_max_aggregation<cudf::reduce_aggregation>();
        auto m = cudf::reduce(lens->view(), *agg, cudf::data_type{cudf::type_id::INT64}, gpu::stream(),
            gpu::memoryResource());
        if (m->is_valid(gpu::stream())) {
            maxLen = static_cast<cudf::numeric_scalar<int64_t>*>(m.get())->value(gpu::stream());
        }
    }
    cudf::lists_column_view l(list);
    auto acc = cudf::lists::extract_list_element(l, 0, gpu::stream(), gpu::memoryResource());
    for (int64_t k = 1; k < maxLen; k++) {
        auto x = cudf::lists::extract_list_element(l, static_cast<cudf::size_type>(k), gpu::stream(),
            gpu::memoryResource());
        auto next = evalLambdaPerRow(lambdaArg(ec, 1), ec.input, {acc->view(), x->view()}, ec.eval)
                        .release(n);
        if (next->type() != acc->type()) {
            next = castColumn(next->view(), lambdaArg(ec, 1).type, type);
        }
        // Rows whose list is shorter keep their accumulator.
        auto more = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
            [=] __device__(cudf::size_type i, bool& out) {
                out = len.valid(i) && len[i] > k;
                return true;
            });
        acc = cudf::copy_if_else(next->view(), acc->view(), more->view(), gpu::stream(),
            gpu::memoryResource());
    }
    return acc;
}

// ---------------------------------------------------------------------------------------------
// Binding helpers

BindResult bindList(const std::vector<ExprPtr>& args, const char* fn,
    const std::function<LogicalType(const LogicalType& list)>& result) {
    expectList(args[0], fn);
    auto list = listTypeOf(args[0]);
    BindResult b;
    b.argTypes.push_back(list);
    for (size_t i = 1; i < args.size(); i++) {
        b.argTypes.push_back(args[i]->type);
    }
    b.resultType = result(list);
    return b;
}

ScalarFunction listFunction(std::string name, std::vector<TypeID> params, ScalarExecFn exec,
    std::function<LogicalType(const LogicalType&)> result, uint32_t flags = FN_DEFAULT,
    std::vector<TypeID> fixedTail = {}) {
    ScalarFunction fn;
    fn.name = name;
    fn.params = std::move(params);
    fn.flags = flags;
    fn.exec = std::move(exec);
    fn.bind = [name, result, fixedTail](const std::vector<ExprPtr>& args) {
        auto b = bindList(args, name.c_str(), result);
        for (size_t i = 0; i < fixedTail.size() && i + 1 < b.argTypes.size(); i++) {
            b.argTypes[i + 1] = LogicalType(fixedTail[i]);
        }
        return b;
    };
    return fn;
}

// (list, element) functions: the element is cast to the list's element type.
ScalarFunction elementFunction(std::string name, ScalarExecFn exec,
    std::function<LogicalType(const LogicalType&)> result, bool widenList) {
    ScalarFunction fn;
    fn.name = name;
    fn.params = {TypeID::ANY, TypeID::ANY};
    fn.exec = std::move(exec);
    fn.bind = [name, result, widenList](const std::vector<ExprPtr>& args) {
        expectList(args[0], name.c_str());
        auto list = listTypeOf(args[0]);
        auto element = args[1]->type.id() == TypeID::ANY ? list.childType() : args[1]->type;
        LogicalType child = list.childType();
        if (child.id() == TypeID::ANY) {
            // [] or [NULL]: nothing fixes the element type but the value looked for.
            child = element.id() == TypeID::ANY ? LogicalType(TypeID::INT64) : element;
        } else if (widenList) {
            child = commonType(list.childType(), element);
        } else if (!implicitlyCastable(element, child) && element != child) {
            child = commonType(list.childType(), element);
        }
        auto listType = LogicalType::list(child);
        return BindResult{{listType, child}, result(listType), nullptr};
    };
    return fn;
}

ScalarFunction lambdaFunction(std::string name, ScalarExecFn exec,
    std::function<LogicalType(const LogicalType& list, const LogicalType& body)> result) {
    ScalarFunction fn;
    fn.name = name;
    fn.params = {TypeID::ANY, TypeID::ANY};
    fn.flags = FN_SPECIAL_NULLS | FN_TAKES_LAMBDA;
    fn.exec = std::move(exec);
    fn.bind = [name, result](const std::vector<ExprPtr>& args) {
        expectList(args[0], name.c_str());
        if (args[1]->kind != ExprKind::LAMBDA) {
            throw BinderException(name + " expects a lambda as its second argument.");
        }
        auto list = listTypeOf(args[0]);
        return BindResult{{list, args[1]->type}, result(list, args[1]->type), nullptr};
    };
    return fn;
}

} // namespace

void registerListFunctions(FunctionRegistry& r) {
    const auto A = TypeID::ANY;
    auto same = [](const LogicalType& l) { return l; };
    auto element = [](const LogicalType& l) { return l.childType(); };
    auto int64 = [](const LogicalType&) { return LogicalType(TypeID::INT64); };
    auto boolean = [](const LogicalType&) { return LogicalType(TypeID::BOOL); };
    auto asList = [](const LogicalType& l) { return LogicalType::list(l.childType()); };

    ScalarFunction creation;
    creation.name = "LIST_CREATION";
    creation.params = {A};
    creation.varArgs = true;
    creation.flags = FN_SPECIAL_NULLS;
    creation.bind = [](const std::vector<ExprPtr>& args) {
        LogicalType child;
        for (const auto& a : args) {
            child = commonType(child, a->type);
        }
        if (child.id() == TypeID::ANY) {
            child = TypeID::INT64;
        }
        return BindResult{std::vector<LogicalType>(args.size(), child), LogicalType::list(child), nullptr};
    };
    creation.exec = listCreation;
    r.addScalar(creation);

    for (auto t : {TypeID::INT64, TypeID::INT32, TypeID::INT16, TypeID::INT8}) {
        for (int arity : {2, 3}) {
            ScalarFunction fn;
            fn.name = "RANGE";
            fn.params = std::vector<TypeID>(arity, t);
            fn.flags = FN_MAY_THROW;
            fn.bind = [t, arity](const std::vector<ExprPtr>&) {
                return BindResult{std::vector<LogicalType>(arity, LogicalType(t)), LogicalType::list(t),
                    nullptr};
            };
            switch (t) {
            case TypeID::INT8: fn.exec = range<int8_t>; break;
            case TypeID::INT16: fn.exec = range<int16_t>; break;
            case TypeID::INT32: fn.exec = range<int32_t>; break;
            default: fn.exec = range<int64_t>; break;
            }
            r.addScalar(fn);
        }
    }

    // Other integer types go through INT64.
    for (auto t : {TypeID::UINT8, TypeID::UINT16, TypeID::UINT32, TypeID::UINT64, TypeID::INT128}) {
        for (int arity : {2, 3}) {
            ScalarFunction fn;
            fn.name = "RANGE";
            fn.params = std::vector<TypeID>(arity, t);
            fn.flags = FN_MAY_THROW;
            fn.bind = [arity](const std::vector<ExprPtr>&) {
                return BindResult{std::vector<LogicalType>(arity, LogicalType(TypeID::INT64)),
                    LogicalType::list(TypeID::INT64), nullptr};
            };
            fn.exec = range<int64_t>;
            r.addScalar(fn);
        }
    }

    r.addScalar(listFunction("SIZE", {TypeID::LIST}, sizeFn, int64));
    r.addScalar(listFunction("SIZE", {TypeID::ARRAY}, sizeFn, int64));
    r.addScalar(listFunction("SIZE", {TypeID::MAP}, sizeFn, int64));
    for (auto p : {TypeID::LIST, TypeID::ARRAY}) {
        r.addScalar(listFunction("LIST_EXTRACT", {p, N}, listExtract, element, FN_MAY_THROW, {N}));
        r.addScalar(listFunction("LIST_SLICE", {p, N, N}, listSlice, asList, FN_DEFAULT, {N, N}));
        r.addScalar(listFunction("ARRAY_SLICE", {p, N, N}, listSlice, asList, FN_DEFAULT, {N, N}));
    }
    r.addAlias("LIST_ELEMENT", "LIST_EXTRACT");

    ScalarFunction concat;
    concat.name = "LIST_CONCAT";
    concat.params = {A, A};
    concat.exec = listConcat;
    concat.bind = [](const std::vector<ExprPtr>& args) {
        expectList(args[0], "LIST_CONCAT");
        expectList(args[1], "LIST_CONCAT");
        auto t = LogicalType::list(commonType(listTypeOf(args[0]).childType(), listTypeOf(args[1]).childType()));
        return BindResult{{t, t}, t, nullptr};
    };
    r.addScalar(concat);
    r.addAlias("LIST_CAT", "LIST_CONCAT");
    auto arrayConcat = concat;
    arrayConcat.name = "ARRAY_CONCAT";
    r.addScalar(arrayConcat);
    r.addAlias("ARRAY_CAT", "ARRAY_CONCAT");
    auto plus = concat;
    plus.name = "+";
    plus.params = {TypeID::LIST, TypeID::LIST};
    r.addScalar(plus);

    r.addScalar(elementFunction("LIST_APPEND", listAppend<true>, same, true));
    r.addScalar(elementFunction("ARRAY_APPEND", listAppend<true>, same, true));
    r.addAlias("ARRAY_PUSH_BACK", "ARRAY_APPEND");
    r.addScalar(elementFunction("LIST_PREPEND", listAppend<false>, same, true));
    r.addScalar(elementFunction("ARRAY_PREPEND", listAppend<false>, same, true));
    r.addAlias("ARRAY_PUSH_FRONT", "ARRAY_PREPEND");
    r.addScalar(elementFunction("LIST_POSITION", listPosition, int64, false));
    r.addAlias("LIST_INDEXOF", "LIST_POSITION");
    r.addScalar(elementFunction("ARRAY_POSITION", listPosition, int64, false));
    r.addAlias("ARRAY_INDEXOF", "ARRAY_POSITION");
    auto contains = [&](const char* name) {
        auto fn = elementFunction(name, listContains, boolean, false);
        fn.flags |= FN_ONE_CONSTANT_LIST;
        return fn;
    };
    r.addScalar(contains("LIST_CONTAINS"));
    r.addAlias("LIST_HAS", "LIST_CONTAINS");
    r.addScalar(contains("ARRAY_CONTAINS"));
    r.addAlias("ARRAY_HAS", "ARRAY_CONTAINS");

    ScalarFunction hasAll;
    hasAll.name = "LIST_HAS_ALL";
    hasAll.params = {A, A};
    hasAll.exec = listHasAll;
    hasAll.bind = [](const std::vector<ExprPtr>& args) {
        expectList(args[0], "LIST_HAS_ALL");
        expectList(args[1], "LIST_HAS_ALL");
        auto t = LogicalType::list(commonType(listTypeOf(args[0]).childType(), listTypeOf(args[1]).childType()));
        return BindResult{{t, t}, LogicalType(TypeID::BOOL), nullptr};
    };
    r.addScalar(hasAll);

    for (int arity = 1; arity <= 3; arity++) {
        std::vector<TypeID> params{A};
        std::vector<TypeID> tail;
        for (int i = 1; i < arity; i++) {
            params.push_back(TypeID::STRING);
            tail.push_back(TypeID::STRING);
        }
        r.addScalar(listFunction("LIST_SORT", params, listSort<false>, same, FN_MAY_THROW, tail));
        r.addScalar(listFunction("LIST_REVERSE_SORT", params, listSort<true>, same, FN_MAY_THROW, tail));
    }
    r.addScalar(listFunction("LIST_REVERSE", {A}, listReverse, same));
    r.addScalar(listFunction("LIST_DISTINCT", {A}, listDistinct, asList));
    r.addScalar(listFunction("LIST_UNIQUE", {A}, listUnique, int64));
    r.addScalar(listFunction("LIST_ANY_VALUE", {A}, listAnyValue, element));
    auto sumType = [](const LogicalType& l) {
        const auto& c = l.childType();
        if (c.id() == TypeID::FLOAT || c.id() == TypeID::DOUBLE || c.id() == TypeID::DECIMAL) {
            return LogicalType(TypeID::DOUBLE);
        }
        if (!c.isInteger() && c.id() != TypeID::ANY) {
            throw BinderException("LIST_SUM / LIST_PRODUCT expect a list of numbers, got " +
                                  l.toString() + ".");
        }
        return LogicalType(TypeID::INT64);
    };
    r.addScalar(listFunction("LIST_SUM", {A}, listReduce<false>, sumType));
    r.addScalar(listFunction("LIST_PRODUCT", {A}, listReduce<true>, sumType));

    ScalarFunction toString;
    toString.name = "LIST_TO_STRING";
    toString.params = {TypeID::STRING, A};
    toString.exec = listToString;
    toString.bind = [](const std::vector<ExprPtr>& args) {
        expectList(args[1], "LIST_TO_STRING");
        return BindResult{{LogicalType(TypeID::STRING), listTypeOf(args[1])}, LogicalType(TypeID::STRING),
            nullptr};
    };
    r.addScalar(toString);

    r.addScalar(lambdaFunction("LIST_TRANSFORM", listTransform,
        [](const LogicalType&, const LogicalType& body) { return LogicalType::list(body); }));
    r.addScalar(lambdaFunction("LIST_FILTER", listFilter,
        [](const LogicalType& l, const LogicalType& body) {
            if (body.id() != TypeID::BOOL && body.id() != TypeID::ANY) {
                throw BinderException("LIST_FILTER requires the lambda to return BOOL, not " +
                                      body.toString() + ".");
            }
            return LogicalType::list(l.childType());
        }));
    r.addScalar(lambdaFunction("LIST_REDUCE", listReduceLambda,
        [](const LogicalType& l, const LogicalType&) { return l.childType(); }));
    auto boolResult = [](const LogicalType&, const LogicalType&) { return LogicalType(TypeID::BOOL); };
    r.addScalar(lambdaFunction("ALL", quantifier<Q_ALL>, boolResult));
    r.addScalar(lambdaFunction("ANY", quantifier<Q_ANY>, boolResult));
    r.addScalar(lambdaFunction("NONE", quantifier<Q_NONE>, boolResult));
    r.addScalar(lambdaFunction("SINGLE", quantifier<Q_SINGLE>, boolResult));
    // The lambda functions handle NULL lists themselves; mark LIST_REDUCE as throwing.
}

} // namespace creekdb
