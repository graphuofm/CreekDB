#include "expression/evaluator.h"
#include "common/cudf_types.h"
#include "common/limits.h"

#include <algorithm>
#include <set>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reshape.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "expression/cast.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/fusion.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

bool isStructLike(TypeID id) {
    return id == TypeID::STRUCT || id == TypeID::NODE || id == TypeID::REL || id == TypeID::PATH;
}

std::unique_ptr<cudf::column> boolColumnFromScalar(bool valid, bool value, cudf::size_type n) {
    cudf::numeric_scalar<bool> s(value, valid, gpu::stream(), gpu::memoryResource());
    return cudf::make_column_from_scalar(s, n, gpu::stream(), gpu::memoryResource());
}

// cuDF binary operation on two operands (at most one constant).
std::unique_ptr<cudf::column> binaryOp(const Operand& lhs, const Operand& rhs,
    cudf::binary_operator op, cudf::data_type out, cudf::size_type n) {
    if (lhs.isConstant() && rhs.isConstant()) {
        return cudf::binary_operation(lhs.materialize(n), rhs.materialize(n), op, out,
            gpu::stream(), gpu::memoryResource());
    }
    if (lhs.isConstant()) {
        return cudf::binary_operation(lhs.scalar(), rhs.view(), op, out, gpu::stream(),
            gpu::memoryResource());
    }
    if (rhs.isConstant()) {
        return cudf::binary_operation(lhs.view(), rhs.scalar(), op, out, gpu::stream(),
            gpu::memoryResource());
    }
    return cudf::binary_operation(lhs.view(), rhs.view(), op, out, gpu::stream(),
        gpu::memoryResource());
}

cudf::binary_operator cmpOperator(CmpOp op) {
    switch (op) {
    case CmpOp::EQ: return cudf::binary_operator::EQUAL;
    case CmpOp::NE: return cudf::binary_operator::NOT_EQUAL;
    case CmpOp::LT: return cudf::binary_operator::LESS;
    case CmpOp::LE: return cudf::binary_operator::LESS_EQUAL;
    case CmpOp::GT: return cudf::binary_operator::GREATER;
    case CmpOp::GE: return cudf::binary_operator::GREATER_EQUAL;
    }
    return cudf::binary_operator::EQUAL;
}

// INTERVAL ordering compares the total length with months = 30 days.
__device__ __int128 intervalKey(int32_t months, int32_t days, int64_t micros) {
    constexpr int64_t microsPerDay = 86'400'000'000;
    return static_cast<__int128>(months) * 30 * microsPerDay +
           static_cast<__int128>(days) * microsPerDay + micros;
}

std::unique_ptr<cudf::column> compareIntervals(const Operand& lhs, const Operand& rhs, CmpOp op,
    cudf::size_type n) {
    auto l = lhs.materialize(n);
    auto r = rhs.materialize(n);
    cudf::structs_column_view ls(l), rs(r);
    auto lm = kernels::inColumn<int32_t>(ls.get_sliced_child(0, gpu::stream()));
    auto ld = kernels::inColumn<int32_t>(ls.get_sliced_child(1, gpu::stream()));
    auto lu = kernels::inColumn<int64_t>(ls.get_sliced_child(2, gpu::stream()));
    auto rm = kernels::inColumn<int32_t>(rs.get_sliced_child(0, gpu::stream()));
    auto rd = kernels::inColumn<int32_t>(rs.get_sliced_child(1, gpu::stream()));
    auto ru = kernels::inColumn<int64_t>(rs.get_sliced_child(2, gpu::stream()));
    auto lv = kernels::inColumn<int8_t>(l);
    auto rv = kernels::inColumn<int8_t>(r);
    lv.data = nullptr;
    rv.data = nullptr;
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
        [=] __device__(cudf::size_type i, bool& out) {
            if (!lv.valid(i) || !rv.valid(i)) {
                return false;
            }
            auto a = intervalKey(lm[i], ld[i], lu[i]);
            auto b = intervalKey(rm[i], rd[i], ru[i]);
            switch (op) {
            case CmpOp::EQ: out = a == b; break;
            case CmpOp::NE: out = a != b; break;
            case CmpOp::LT: out = a < b; break;
            case CmpOp::LE: out = a <= b; break;
            case CmpOp::GT: out = a > b; break;
            case CmpOp::GE: out = a >= b; break;
            }
            return true;
        });
}

template<typename T>
std::unique_ptr<cudf::column> compareFixed(const Operand& lhs, const Operand& rhs, CmpOp op,
    cudf::size_type n) {
    auto a = kernels::in<T>(lhs);
    auto b = kernels::in<T>(rhs);
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
        [=] __device__(cudf::size_type i, bool& out) {
            if (!a.valid(i) || !b.valid(i)) {
                return false;
            }
            const T x = a[i];
            const T y = b[i];
            switch (op) {
            case CmpOp::EQ: out = x == y; break;
            case CmpOp::NE: out = x != y; break;
            case CmpOp::LT: out = x < y; break;
            case CmpOp::LE: out = x <= y; break;
            case CmpOp::GT: out = x > y; break;
            case CmpOp::GE: out = x >= y; break;
            }
            return true;
        });
}

// Own kernels for fixed-width types (one pass, constants inline); nullptr for other types.
std::unique_ptr<cudf::column> compareFast(const Operand& lhs, const Operand& rhs, CmpOp op,
    cudf::size_type n) {
    switch (lhs.type().id()) {
    case TypeID::BOOL: return compareFixed<bool>(lhs, rhs, op, n);
    case TypeID::INT8: return compareFixed<int8_t>(lhs, rhs, op, n);
    case TypeID::INT16: return compareFixed<int16_t>(lhs, rhs, op, n);
    case TypeID::INT32:
    case TypeID::DATE: return compareFixed<int32_t>(lhs, rhs, op, n);
    case TypeID::INT64:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ:
    case TypeID::INTERNAL_ID: return compareFixed<int64_t>(lhs, rhs, op, n);
    case TypeID::INT128: return compareFixed<__int128>(lhs, rhs, op, n);
    case TypeID::UINT8: return compareFixed<uint8_t>(lhs, rhs, op, n);
    case TypeID::UINT16: return compareFixed<uint16_t>(lhs, rhs, op, n);
    case TypeID::UINT32: return compareFixed<uint32_t>(lhs, rhs, op, n);
    case TypeID::UINT64: return compareFixed<uint64_t>(lhs, rhs, op, n);
    case TypeID::FLOAT: return compareFixed<float>(lhs, rhs, op, n);
    case TypeID::DOUBLE: return compareFixed<double>(lhs, rhs, op, n);
    default: return nullptr;
    }
}

} // namespace

std::unique_ptr<cudf::column> compareOperands(const Operand& lhs, const Operand& rhs, CmpOp op,
    cudf::size_type n) {
    const auto id = lhs.type().id();
    const auto out = cudf::data_type{cudf::type_id::BOOL8};
    if (id == TypeID::INTERVAL) {
        return compareIntervals(lhs, rhs, op, n);
    }
    if (id == TypeID::NODE || id == TypeID::REL) {
        // Nodes and relationships compare by internal ID.
        const auto field = static_cast<cudf::size_type>(id == TypeID::NODE ? 0 : 2);
        auto l = lhs.materialize(n);
        auto r = rhs.materialize(n);
        auto lid = cudf::structs_column_view(l).get_sliced_child(field, gpu::stream());
        auto rid = cudf::structs_column_view(r).get_sliced_child(field, gpu::stream());
        auto result = cudf::binary_operation(lid, rid, cmpOperator(op), out, gpu::stream(),
            gpu::memoryResource());
        mergeNulls(result, {l, r});
        return result;
    }
    if (lhs.type().isNested() || id == TypeID::PERIOD || id == TypeID::UINT128) {
        return compareNested(lhs.materialize(n), rhs.materialize(n), op);
    }
    if (auto fast = compareFast(lhs, rhs, op, n)) {
        return fast;
    }
    return binaryOp(lhs, rhs, cmpOperator(op), out, n);
}

namespace {

// Three-valued AND / OR / XOR on BOOL8 in one pass.
std::unique_ptr<cudf::column> logical(ExprKind kind, const Operand& lhs, const Operand& rhs,
    cudf::size_type n) {
    auto a = kernels::in<bool>(lhs);
    auto b = kernels::in<bool>(rhs);
    const int k = kind == ExprKind::AND ? 0 : kind == ExprKind::OR ? 1 : 2;
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
        [=] __device__(cudf::size_type i, bool& out) {
            const bool av = a.valid(i);
            const bool bv = b.valid(i);
            const bool x = av && a[i];
            const bool y = bv && b[i];
            if (k == 0) {
                if ((av && !x) || (bv && !y)) {
                    out = false;
                    return true;
                }
                out = true;
                return av && bv;
            }
            if (k == 1) {
                if (x || y) {
                    out = true;
                    return true;
                }
                out = false;
                return av && bv;
            }
            out = x != y;
            return av && bv;
        });
}

std::unique_ptr<cudf::column> notColumn(const Operand& arg, cudf::size_type n) {
    auto a = kernels::in<bool>(arg);
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
        [=] __device__(cudf::size_type i, bool& out) {
            if (!a.valid(i)) {
                return false;
            }
            out = !a[i];
            return true;
        });
}

std::unique_ptr<cudf::column> makeList(std::vector<Operand>& elements, const LogicalType& type,
    cudf::size_type n) {
    const auto k = static_cast<cudf::size_type>(elements.size());
    // n * k elements in one column: checked in 64 bits before anything is allocated.
    rowsInOneColumn(static_cast<uint64_t>(n) * elements.size(), "A list column");
    std::unique_ptr<cudf::column> child;
    if (k == 0 || type.childType().id() == TypeID::ANY) {
        child = makeNullChild(type.childType(), n * k);
    } else {
        std::vector<cudf::column_view> views;
        for (auto& e : elements) {
            views.push_back(e.materialize(n));
        }
        child = k == 1 ? std::make_unique<cudf::column>(views[0], gpu::stream(),
                             gpu::memoryResource())
                       : cudf::interleave_columns(cudf::table_view(views), gpu::stream(),
                             gpu::memoryResource());
    }
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream(), gpu::memoryResource());
    cudf::numeric_scalar<int32_t> step(k, true, gpu::stream(), gpu::memoryResource());
    auto offsets = cudf::sequence(n + 1, zero, step, gpu::stream(), gpu::memoryResource());
    return cudf::make_lists_column(n, std::move(offsets), std::move(child), 0,
        rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()});
}

std::unique_ptr<cudf::column> makeStruct(std::vector<Operand>& fields, cudf::size_type n) {
    std::vector<std::unique_ptr<cudf::column>> children;
    for (auto& f : fields) {
        children.push_back(f.type().id() == TypeID::ANY ? makeNullChild(f.type(), n) : f.release(n));
    }
    return cudf::make_structs_column(n, std::move(children), 0,
        rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()}, gpu::stream(),
        gpu::memoryResource());
}

// Field `index` of a STRUCT-backed column; NULL where the parent is NULL. Zero-copy when the
// parent has no NULLs.
Operand fieldOf(const Operand& parent, uint32_t index, const LogicalType& type, cudf::size_type n) {
    auto view = parent.materialize(n);
    auto child =
        cudf::structs_column_view(view).get_sliced_child(static_cast<int>(index), gpu::stream());
    if (child.type().id() == cudf::type_id::DURATION_MICROSECONDS ||
        (child.type().id() == cudf::type_id::TIMESTAMP_MICROSECONDS &&
            type.id() == TypeID::INT64)) {
        child = cudf::bit_cast(child, cudf::data_type{cudf::type_id::INT64});
    }
    if ((!view.nullable() || view.null_count() == 0) && parent.isBorrowed()) {
        // Zero-copy: the parent lives in the input.
        return Operand::borrowed(child, type);
    }
    auto result = std::make_unique<cudf::column>(child, gpu::stream(), gpu::memoryResource());
    mergeNulls(result, {view});
    return Operand::owned(std::move(result), type);
}

std::unique_ptr<cudf::column> caseWhen(std::vector<Operand>& args, const LogicalType& type,
    cudf::size_type n) {
    // Fold from the last branch to the first: acc = cond_b ? then_b : acc.
    const size_t branches = (args.size() - 1) / 2;
    Operand acc = std::move(args.back());
    const bool simple =
        !type.isNested() && type.id() != TypeID::INTERVAL && type.id() != TypeID::PERIOD;
    for (size_t b = branches; b-- > 0;) {
        auto& cond = args[2 * b];
        auto& then = args[2 * b + 1];
        if (cond.isConstant()) {
            if (!cond.value().isNull() && cond.value().get<uint8_t>()) {
                acc = std::move(then);
            }
            continue;
        }
        std::unique_ptr<cudf::column> next;
        if (simple && then.isConstant() && acc.isConstant()) {
            next = cudf::copy_if_else(then.scalar(), acc.scalar(), cond.view(), gpu::stream(),
                gpu::memoryResource());
        } else if (simple && then.isConstant()) {
            next = cudf::copy_if_else(then.scalar(), acc.view(), cond.view(), gpu::stream(),
                gpu::memoryResource());
        } else if (simple && acc.isConstant()) {
            next = cudf::copy_if_else(then.view(), acc.scalar(), cond.view(), gpu::stream(),
                gpu::memoryResource());
        } else {
            next = cudf::copy_if_else(then.materialize(n), acc.materialize(n), cond.view(),
                gpu::stream(), gpu::memoryResource());
        }
        acc = Operand::owned(std::move(next), type);
    }
    return acc.release(n);
}

Operand lookupParameter(const Expr& e, EvalContext& ctx) {
    if (!ctx.parameters) {
        throw RuntimeException("Parameter $" + e.name + " has no value.");
    }
    auto it = ctx.parameters->find(e.name);
    if (it == ctx.parameters->end()) {
        throw RuntimeException("Parameter $" + e.name + " has no value.");
    }
    const Value& v = it->second;
    if (v.isNull()) {
        return Operand::constant(Value::null(e.type), e.type);
    }
    if (v.type() == e.type || e.type.id() == TypeID::ANY) {
        return Operand::constant(v, v.type());
    }
    auto column = toColumn({v}, v.type());
    return toConstant(castColumn(column->view(), v.type(), e.type), e.type);
}

void collectColumns(const Expr& e, std::set<uint32_t>& out) {
    if (e.kind == ExprKind::COLUMN) {
        out.insert(e.index);
    }
    for (const auto& c : e.children) {
        collectColumns(*c, out);
    }
}

void collectLambdaVars(const Expr& e, std::set<uint32_t>& out) {
    if (e.kind == ExprKind::LAMBDA_VAR) {
        out.insert(e.index);
    }
    for (const auto& c : e.children) {
        collectLambdaVars(*c, out);
    }
}

bool hasVolatileCall(const Expr& e) {
    if (e.kind == ExprKind::FUNCTION && (e.function->flags & FN_VOLATILE)) {
        return true;
    }
    return std::any_of(e.children.begin(), e.children.end(),
        [](const ExprPtr& c) { return hasVolatileCall(*c); });
}

} // namespace

// ---------------------------------------------------------------------------------------------

void mergeNulls(std::unique_ptr<cudf::column>& result, const std::vector<cudf::column_view>& inputs) {
    std::vector<cudf::column_view> masks;
    for (const auto& v : inputs) {
        if (v.nullable() && v.null_count() > 0) {
            masks.push_back(v);
        }
    }
    if (masks.empty()) {
        return;
    }
    if (result->type().id() == cudf::type_id::EMPTY) {
        return;
    }
    if (result->nullable() && result->null_count() > 0) {
        masks.push_back(result->view());
    }
    auto [mask, nulls] =
        cudf::bitmask_and(cudf::table_view(masks), gpu::stream(), gpu::memoryResource());
    result->set_null_mask(std::move(mask), nulls, gpu::stream());
    const auto id = result->type().id();
    if ((id == cudf::type_id::LIST || id == cudf::type_id::STRING || id == cudf::type_id::STRUCT) &&
        cudf::has_nonempty_nulls(result->view(), gpu::stream())) {
        result = cudf::purge_nonempty_nulls(result->view(), gpu::stream(), gpu::memoryResource());
    }
}

Operand toConstant(std::unique_ptr<cudf::column> oneRow, const LogicalType& type) {
    auto v = toValue(oneRow->view(), type, 0);
    return Operand::constant(std::move(v), type);
}

namespace {

// A host Value costs a few hundred bytes per list element and is built one element at a time, with
// no way to interrupt it: range(1, 30000000) took 10 s and 10 GB. Constants past this many elements
// stay device columns and are not folded into literals.
constexpr int64_t MAX_HOST_CONSTANT_ELEMENTS = int64_t{1} << 16;

int64_t nestedElements(cudf::column_view v) {
    int64_t total = v.size();
    if (v.type().id() == cudf::type_id::LIST) {
        if (v.size() > 0) {
            total += nestedElements(cudf::lists_column_view(v).child());
        }
    } else if (v.type().id() == cudf::type_id::STRUCT) {
        for (auto c = v.child_begin(); c != v.child_end(); ++c) {
            total += nestedElements(*c);
        }
    }
    return total;
}

// The value of a constant subtree, computed for one row, for the `rows` rows being evaluated.
Operand constantResult(std::unique_ptr<cudf::column> oneRow, const LogicalType& type, cudf::size_type rows) {
    if (nestedElements(oneRow->view()) <= MAX_HOST_CONSTANT_ELEMENTS) {
        return toConstant(std::move(oneRow), type);
    }
    if (rows == 1) {
        return Operand::owned(std::move(oneRow), type);
    }
    auto repeated = cudf::repeat(cudf::table_view({oneRow->view()}), rows, gpu::stream(), gpu::memoryResource());
    return Operand::owned(std::move(repeated->release().front()), type);
}

} // namespace

static Operand evalFunction(const Expr& e, const EvalInput& input, EvalContext& ctx) {
    const auto& fn = *e.function;
    const bool propagate = !(fn.flags & FN_SPECIAL_NULLS);
    std::vector<Operand> args;
    args.reserve(e.children.size());
    bool allConstant = !(fn.flags & FN_VOLATILE);
    bool hasLambda = false;
    for (const auto& child : e.children) {
        if (child->kind == ExprKind::LAMBDA) {
            args.emplace_back();
            hasLambda = true;
            continue;
        }
        if (args.empty() && (fn.flags & FN_ONE_CONSTANT_LIST) && input.numRows != 1 && child->isConstant()) {
            EvalInput one{{}, 1};
            args.push_back(evalNode(*child, one, ctx));
        } else {
            args.push_back(evalNode(*child, input, ctx));
        }
        if (propagate && args.back().isNullConstant()) {
            return Operand::constant(Value::null(e.type), e.type);
        }
        allConstant &= args.back().isConstant();
    }
    if (allConstant && hasLambda) {
        allConstant = e.isConstant();
    }
    if (allConstant) {
        EvalInput one{{}, 1};
        ExecContext ec{1, e, ctx, one};
        return constantResult(fn.exec(args, ec), e.type, input.numRows);
    }
    ExecContext ec{input.numRows, e, ctx, input};
    auto result = fn.exec(args, ec);
    if (result->size() != input.numRows) {
        throw InternalException(fn.name + " returned " + std::to_string(result->size()) +
                                " rows for " + std::to_string(input.numRows));
    }
    if (propagate) {
        std::vector<cudf::column_view> views;
        for (const auto& a : args) {
            if (!a.isConstant() && a.type().id() != TypeID::ANY && a.view().size() == input.numRows) {
                views.push_back(a.view());
            }
        }
        mergeNulls(result, views);
    }
    return Operand::owned(std::move(result), e.type);
}

namespace {

// `e` on the rows of `input` named by `rows` (row numbers; nullptr: all of them, and the result may
// borrow from `input`).
Operand evalOnRows(const Expr& e, const EvalInput& input, const cudf::column* rows, EvalContext& ctx) {
    if (!rows) {
        return evalNode(e, input, ctx);
    }
    std::set<uint32_t> columns, vars;
    collectColumns(e, columns);
    collectLambdaVars(e, vars);
    std::vector<cudf::column_view> views;
    for (auto c : columns) {
        views.push_back(input.columns.at(c));
    }
    // A variable of an enclosing lambda has one value per row too; one the expression binds itself
    // is not in lambdaValues.
    std::vector<uint32_t> outerVars;
    for (auto v : vars) {
        auto it = ctx.lambdaValues.find(v);
        if (it != ctx.lambdaValues.end()) {
            outerVars.push_back(v);
            views.push_back(it->second);
        }
    }
    const auto n = rows->size();
    // A column of NULLs without a type has nothing to gather.
    std::vector<cudf::column_view> typed;
    for (const auto& v : views) {
        if (v.type().id() != cudf::type_id::EMPTY) {
            typed.push_back(v);
        }
    }
    std::unique_ptr<cudf::table> gathered;
    if (!typed.empty()) {
        gathered = cudf::gather(cudf::table_view(typed), rows->view(), cudf::out_of_bounds_policy::DONT_CHECK,
            gpu::stream(), gpu::memoryResource());
    }
    size_t k = 0, t = 0;
    const auto next = [&]() -> cudf::column_view {
        return views[k++].type().id() == cudf::type_id::EMPTY
                   ? cudf::column_view(cudf::data_type{cudf::type_id::EMPTY}, n, nullptr, nullptr, n)
                   : gathered->view().column(static_cast<cudf::size_type>(t++));
    };
    EvalInput inner;
    inner.numRows = n;
    inner.columns.resize(input.columns.size());
    for (auto c : columns) {
        inner.columns[c] = next();
    }
    const auto saved = ctx.lambdaValues;
    for (auto v : outerVars) {
        ctx.lambdaValues[v] = next();
    }
    Operand result;
    try {
        result = evalNode(e, inner, ctx);
    } catch (...) {
        ctx.lambdaValues = saved;
        throw;
    }
    ctx.lambdaValues = saved;
    if (result.isBorrowed()) {
        auto type = result.type();
        return Operand::owned(result.release(n), type);
    }
    return result;
}

// Values of the branches of a CASE (each for the rows in rowsOf) as one column in row order.
std::unique_ptr<cudf::column> assembleBranches(std::vector<std::unique_ptr<cudf::column>>& valuesOf,
    std::vector<std::unique_ptr<cudf::column>>& rowsOf, cudf::size_type n) {
    if (valuesOf.size() == 1) {
        return std::move(valuesOf[0]);
    }
    std::vector<cudf::column_view> values, rows;
    for (size_t i = 0; i < valuesOf.size(); i++) {
        values.push_back(valuesOf[i]->view());
        rows.push_back(rowsOf[i]->view());
    }
    auto all = cudf::concatenate(values, gpu::stream(), gpu::memoryResource());
    auto order = cudf::concatenate(rows, gpu::stream(), gpu::memoryResource());
    // map[order[i]] = i: the place of each row's value in `all`.
    auto positions = gpu::int64Sequence(0, n);
    auto map = cudf::scatter(cudf::table_view({positions->view()}), order->view(),
        cudf::table_view({positions->view()}), gpu::stream(), gpu::memoryResource());
    auto out = cudf::gather(cudf::table_view({all->view()}), map->view().column(0),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), gpu::memoryResource());
    return std::move(out->release().front());
}

// CASE row by row: each WHEN on the rows no earlier WHEN took, each THEN and the ELSE on the rows that
// take them, so that only a row reaching an expression can make it fail or have a side effect.
Operand caseByRows(const Expr& e, const EvalInput& input, EvalContext& ctx) {
    if (e.type.id() == TypeID::ANY) {
        return Operand::constant(Value(), e.type);
    }
    std::unique_ptr<cudf::column> left; // row numbers no WHEN took yet; nullptr: all of them
    cudf::size_type numLeft = input.numRows;
    std::vector<std::unique_ptr<cudf::column>> rowsOf, valuesOf;
    const auto finish = [&](const Expr& last) {
        if (numLeft > 0) {
            auto value = evalOnRows(last, input, left.get(), ctx);
            if (!left) {
                // No WHEN took a row. The caller may be fusion, whose input columns are about to go.
                return value.isBorrowed() ? Operand::owned(value.release(numLeft), e.type) : std::move(value);
            }
            valuesOf.push_back(value.release(numLeft));
            rowsOf.push_back(std::move(left));
        }
        if (valuesOf.empty()) {
            return Operand::owned(makeNullColumn(e.type, 0), e.type);
        }
        return Operand::owned(assembleBranches(valuesOf, rowsOf, input.numRows), e.type);
    };
    const size_t branches = (e.children.size() - 1) / 2;
    for (size_t b = 0; b < branches && numLeft > 0; b++) {
        auto cond = evalOnRows(*e.children[2 * b], input, left.get(), ctx);
        if (cond.isConstant()) {
            if (!cond.value().isNull() && cond.value().get<uint8_t>()) {
                return finish(*e.children[2 * b + 1]);
            }
            continue;
        }
        if (!left) {
            left = gpu::int64Sequence(0, numLeft);
        }
        const auto when = cond.view();
        auto taken = std::move(cudf::apply_boolean_mask(cudf::table_view({left->view()}), when,
            gpu::stream(), gpu::memoryResource())
                                   ->release()
                                   .front());
        auto w = kernels::inColumn<bool>(when);
        auto notTaken = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, numLeft,
            [=] __device__(cudf::size_type i, bool& out) {
                out = !(w.valid(i) && w[i]);
                return true;
            });
        auto rest = std::move(cudf::apply_boolean_mask(cudf::table_view({left->view()}), notTaken->view(),
            gpu::stream(), gpu::memoryResource())
                                  ->release()
                                  .front());
        if (taken->size() > 0) {
            auto value = evalOnRows(*e.children[2 * b + 1], input, taken.get(), ctx);
            valuesOf.push_back(value.release(taken->size()));
            rowsOf.push_back(std::move(taken));
        }
        left = std::move(rest);
        numLeft = left->size();
    }
    return finish(*e.children.back());
}

Operand evalAllChildren(const Expr& e, const EvalInput& input, EvalContext& ctx);

} // namespace

Operand evalNode(const Expr& e, const EvalInput& input, EvalContext& ctx) {
    limits::checkStack("The expression");
    if (e.kind != ExprKind::CASE) {
        return evalAllChildren(e, input, ctx);
    }
    // Every branch on every row is what a kernel does best, and gives the same answer as long as
    // nothing fails and nothing has a side effect. A failure may come from a row that does not reach
    // that expression, and only row by row tells.
    if (!hasVolatileCall(e)) {
        try {
            return evalAllChildren(e, input, ctx);
        } catch (const Exception& error) {
            const auto kind = error.kind();
            if (kind == ErrorKind::INTERRUPT || kind == ErrorKind::TIMEOUT || kind == ErrorKind::INTERNAL) {
                throw;
            }
        }
    }
    return caseByRows(e, input, ctx);
}

namespace {

Operand evalAllChildren(const Expr& e, const EvalInput& input, EvalContext& ctx) {
    if (ctx.jitThreshold >= 0 && ctx.jitBlocked == 0) {
        if (auto fused = fusion::tryEvaluate(e, input, ctx)) {
            return std::move(*fused);
        }
    }
    switch (e.kind) {
    case ExprKind::LITERAL: return Operand::constant(e.value, e.type);
    case ExprKind::COLUMN:
        if (e.index >= input.columns.size()) {
            throw InternalException("column #" + std::to_string(e.index) + " is not in the input");
        }
        return Operand::borrowed(input.columns[e.index], e.type);
    case ExprKind::PARAMETER: return lookupParameter(e, ctx);
    case ExprKind::LAMBDA_VAR: {
        auto it = ctx.lambdaValues.find(e.index);
        if (it == ctx.lambdaValues.end()) {
            throw InternalException("lambda variable " + e.toString() + " is not bound");
        }
        return Operand::borrowed(it->second, e.type);
    }
    case ExprKind::FUNCTION: return evalFunction(e, input, ctx);
    case ExprKind::LAMBDA:
        throw InternalException("a lambda can only be evaluated by the function it is passed to");
    case ExprKind::AGGREGATE:
        throw InternalException("aggregate " + e.toString() + " was not planned");
    case ExprKind::SUBQUERY:
        throw InternalException("subquery " + e.toString() + " was not planned");
    case ExprKind::WINDOW:
        throw InternalException("window function " + e.toString() + " was not planned");
    default: break;
    }

    std::vector<Operand> args;
    args.reserve(e.children.size());
    bool allConstant = true;
    for (const auto& child : e.children) {
        args.push_back(evalNode(*child, input, ctx));
        allConstant &= args.back().isConstant();
    }
    if (allConstant && !args.empty() && (e.kind == ExprKind::LIST || e.kind == ExprKind::STRUCT)) {
        // A constant list or struct needs no device work (a seed list of a temporal call has one
        // struct per query, written out in the query text).
        std::vector<Value> values;
        values.reserve(args.size());
        for (size_t i = 0; i < args.size(); ++i) {
            const LogicalType want = e.kind == ExprKind::LIST ? e.type.childType() : *e.type.fields()[i].type;
            const Value& v = args[i].value();
            if (v.isNull()) {
                values.push_back(Value::null(want));
            } else if (v.type() == want) {
                values.push_back(v);
            } else {
                break;
            }
        }
        if (values.size() == args.size()) {
            return Operand::constant(Value::nested(e.type, std::move(values)), e.type);
        }
    }
    const cudf::size_type n = allConstant ? 1 : input.numRows;
    std::unique_ptr<cudf::column> result;
    switch (e.kind) {
    case ExprKind::CAST: {
        const auto& from = args[0].type();
        if (args[0].isNullConstant()) {
            return Operand::constant(Value::null(e.type), e.type);
        }
        result = castColumn(args[0].materialize(n), from, e.type);
        break;
    }
    case ExprKind::CASE:
        if (e.type.id() == TypeID::ANY) {
            return Operand::constant(Value(), e.type);
        }
        result = caseWhen(args, e.type, n);
        break;
    case ExprKind::AND:
    case ExprKind::OR:
    case ExprKind::XOR: result = logical(e.kind, args[0], args[1], n); break;
    case ExprKind::NOT:
        if (args[0].isConstant()) {
            const auto& v = args[0].value();
            return Operand::constant(v.isNull() ? Value::null(TypeID::BOOL)
                                                : Value(v.get<uint8_t>() == 0),
                TypeID::BOOL);
        }
        result = notColumn(args[0], n);
        break;
    case ExprKind::COMPARISON:
        if (args[0].isNullConstant() || args[1].isNullConstant()) {
            return Operand::constant(Value::null(TypeID::BOOL), TypeID::BOOL);
        }
        result = compareOperands(args[0], args[1], e.cmp, n);
        break;
    case ExprKind::IS_NULL:
    case ExprKind::IS_NOT_NULL: {
        const bool isNullKind = e.kind == ExprKind::IS_NULL;
        if (args[0].isConstant()) {
            return Operand::constant(Value(args[0].value().isNull() == isNullKind), TypeID::BOOL);
        }
        auto v = args[0].view();
        if (v.type().id() == cudf::type_id::EMPTY) {
            result = boolColumnFromScalar(true, isNullKind, n);
        } else {
            result = isNullKind ? cudf::is_null(v, gpu::stream(), gpu::memoryResource())
                                : cudf::is_valid(v, gpu::stream(), gpu::memoryResource());
        }
        break;
    }
    case ExprKind::LIST: result = makeList(args, e.type, n); break;
    case ExprKind::STRUCT: result = makeStruct(args, n); break;
    case ExprKind::FIELD: {
        if (args[0].isNullConstant()) {
            return Operand::constant(Value::null(e.type), e.type);
        }
        if (args[0].isConstant()) {
            return Operand::constant(args[0].value().children().at(e.index), e.type);
        }
        return fieldOf(args[0], e.index, e.type, n);
    }
    default: throw InternalException("evaluate: unexpected expression " + e.toString());
    }
    if (allConstant) {
        return constantResult(std::move(result), e.type, input.numRows);
    }
    return Operand::owned(std::move(result), e.type);
}

} // namespace

Operand evalLambda(const Expr& lambda, const EvalInput& outer, cudf::column_view parentRow,
    const std::vector<cudf::column_view>& vars, EvalContext& ctx) {
    const auto& body = *lambda.children[0];
    const auto numElements = parentRow.size();
    std::set<uint32_t> referenced;
    collectColumns(body, referenced);
    EvalInput inner;
    inner.numRows = numElements;
    inner.columns.resize(outer.columns.size());
    std::vector<std::unique_ptr<cudf::table>> gathered;
    if (!referenced.empty()) {
        std::vector<cudf::column_view> views;
        for (auto c : referenced) {
            views.push_back(outer.columns.at(c));
        }
        gathered.push_back(cudf::gather(cudf::table_view(views), parentRow,
            cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), gpu::memoryResource()));
        size_t k = 0;
        for (auto c : referenced) {
            inner.columns[c] = gathered.back()->view().column(static_cast<int>(k++));
        }
    }
    auto saved = ctx.lambdaValues;
    for (size_t k = 0; k < lambda.lambdaVars.size(); k++) {
        ctx.lambdaValues[lambda.lambdaVars[k]] = vars.at(k);
    }
    Operand result;
    try {
        result = evalNode(body, inner, ctx);
    } catch (...) {
        ctx.lambdaValues = saved;
        throw;
    }
    ctx.lambdaValues = saved;
    if (!result.isConstant() && (!gathered.empty() || result.isBorrowed())) {
        // The result may borrow from the gathered columns or a variable: take ownership.
        auto owned = result.release(numElements);
        return Operand::owned(std::move(owned), result.type());
    }
    return result;
}

Operand evalLambdaPerRow(const Expr& lambda, const EvalInput& outer,
    const std::vector<cudf::column_view>& vars, EvalContext& ctx) {
    auto saved = ctx.lambdaValues;
    for (size_t k = 0; k < lambda.lambdaVars.size(); k++) {
        ctx.lambdaValues[lambda.lambdaVars[k]] = vars.at(k);
    }
    Operand result;
    try {
        result = evalNode(*lambda.children[0], outer, ctx);
    } catch (...) {
        ctx.lambdaValues = saved;
        throw;
    }
    ctx.lambdaValues = saved;
    if (!result.isConstant() && result.isBorrowed()) {
        // May borrow a lambda variable's column that the caller is about to replace.
        auto owned = result.release(outer.numRows);
        return Operand::owned(std::move(owned), result.type());
    }
    return result;
}

// ---------------------------------------------------------------------------------------------

Operand evaluateOperand(const Expr& e, cudf::table_view input, cudf::size_type numRows,
    EvalContext& ctx) {
    EvalInput in;
    in.numRows = numRows;
    for (const auto& c : input) {
        in.columns.push_back(c);
    }
    return evalNode(e, in, ctx);
}

std::unique_ptr<cudf::column> evaluate(const Expr& e, cudf::table_view input,
    cudf::size_type numRows, EvalContext& ctx) {
    auto op = evaluateOperand(e, input, numRows, ctx);
    return op.release(numRows);
}

std::unique_ptr<cudf::column> evaluate(const Expr& e, const Chunk& input, EvalContext& ctx) {
    if (!input.table) {
        return evaluate(e, cudf::table_view{}, 0, ctx);
    }
    return evaluate(e, input.table->view(), input.numRows(), ctx);
}

Value evaluateConstant(const Expr& e, EvalContext& ctx) {
    EvalInput one{{}, 1};
    auto op = evalNode(e, one, ctx);
    if (op.isConstant()) {
        return op.value();
    }
    auto column = op.release(1);
    return toValue(column->view(), e.type, 0);
}

ExprPtr foldConstants(const ExprPtr& e) {
    if (e->kind == ExprKind::LITERAL) {
        return e;
    }
    if (e->kind != ExprKind::LAMBDA && e->isConstant()) {
        try {
            EvalContext ctx;
            // A repeated MAP key is left for run time: only the session knows if it is an error.
            ctx.checkMapKeys = true;
            EvalInput one{{}, 1};
            auto op = evalNode(*e, one, ctx);
            if (op.isConstant() || nestedElements(op.view()) <= MAX_HOST_CONSTANT_ELEMENTS) {
                auto lit = std::make_shared<Expr>();
                lit->kind = ExprKind::LITERAL;
                lit->type = e->type;
                lit->value = op.isConstant() ? op.value() : toValue(op.view(), e->type, 0);
                return lit;
            }
            return e; // too big for a literal: stays a device column, computed at run time
        } catch (const Exception&) {
            // Leave it for run time: the failing rows might never reach it.
        } catch (const std::bad_alloc&) {
            // Out of device memory now says nothing about run time: the operator may free or split.
            gpu::stream().sync();
        }
    }
    std::vector<ExprPtr> children;
    bool changed = false;
    for (const auto& c : e->children) {
        children.push_back(foldConstants(c));
        changed |= children.back() != c;
    }
    if (!changed) {
        return e;
    }
    auto copy = std::make_shared<Expr>(*e);
    copy->children = std::move(children);
    return copy;
}

std::optional<int64_t> constantListLength(const ExprPtr& e) {
    if (e->kind == ExprKind::LITERAL || !e->isConstant()) {
        return std::nullopt;
    }
    try {
        EvalContext ctx;
        EvalInput one{{}, 1};
        auto op = evalNode(*e, one, ctx);
        if (op.isConstant() || op.view().type().id() != cudf::type_id::LIST) {
            return std::nullopt;
        }
        return static_cast<int64_t>(cudf::lists_column_view(op.view()).child().size());
    } catch (const Exception&) {
    } catch (const std::bad_alloc&) {
        gpu::stream().sync();
    }
    return std::nullopt;
}

} // namespace creekdb
