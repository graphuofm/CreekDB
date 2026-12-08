// FN-CMP (comparison functions) and FN-UTL (COALESCE, IFNULL, NULLIF, CONSTANT_OR_NULL, COUNT_IF,
// ERROR, TYPEOF).

#include <cudf/copying.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/unary.hpp>

#include "common/cudf_types.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/strings.cuh"
#include "expression/detail/type_dispatch.h"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

// Binds every argument to the common type of all arguments.
BindResult bindCommon(const std::vector<ExprPtr>& args, std::optional<LogicalType> result) {
    LogicalType common;
    for (const auto& a : args) {
        common = commonType(common, a->type);
    }
    return BindResult{std::vector<LogicalType>(args.size(), common), result ? *result : common,
        nullptr};
}

ScalarFunction comparisonFunction(std::string name, CmpOp op) {
    ScalarFunction fn;
    fn.name = std::move(name);
    fn.params = {TypeID::ANY, TypeID::ANY};
    fn.bind = [](const std::vector<ExprPtr>& args) {
        return bindCommon(args, LogicalType(TypeID::BOOL));
    };
    fn.exec = [op](std::vector<Operand>& args, const ExecContext& ec) {
        return compareOperands(args[0], args[1], op, ec.numRows);
    };
    return fn;
}

std::unique_ptr<cudf::column> coalesce(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    const auto& type = ec.resultType();
    size_t first = 0;
    while (first < args.size() && args[first].isNullConstant()) {
        first++;
    }
    if (first == args.size() || type.id() == TypeID::ANY) {
        return makeNullColumn(type, n);
    }
    auto result = args[first].release(n);
    const bool simple =
        !type.isNested() && type.id() != TypeID::INTERVAL && type.id() != TypeID::PERIOD;
    for (size_t i = first + 1; i < args.size() && result->null_count() > 0; i++) {
        if (args[i].isNullConstant()) {
            continue;
        }
        if (args[i].isConstant() && simple) {
            result = cudf::replace_nulls(result->view(), args[i].scalar(), gpu::stream(),
                gpu::memoryResource());
        } else if (simple) {
            result = cudf::replace_nulls(result->view(), args[i].materialize(n), gpu::stream(),
                gpu::memoryResource());
        } else {
            // Nested types: cuDF's replace_nulls has no specialization; select instead.
            auto valid = cudf::is_valid(result->view(), gpu::stream(), gpu::memoryResource());
            result = cudf::copy_if_else(result->view(), args[i].materialize(n), valid->view(),
                gpu::stream(), gpu::memoryResource());
        }
    }
    return result;
}

std::unique_ptr<cudf::column> nullIf(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    if (args[0].isNullConstant()) {
        return makeNullColumn(ec.resultType(), n);
    }
    if (args[1].isNullConstant()) {
        return args[0].release(n);
    }
    auto equal = compareOperands(args[0], args[1], CmpOp::EQ, n);
    // NULL comparison (b NULL) keeps a: copy_if_else treats a NULL mask as false.
    auto nullValue = toScalar(Value::null(ec.resultType()), ec.resultType());
    return cudf::copy_if_else(*nullValue, args[0].materialize(n), equal->view(), gpu::stream(),
        gpu::memoryResource());
}

std::unique_ptr<cudf::column> constantOrNull(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto result = args[0].release(n);
    if (args[1].isConstant()) {
        return args[1].isNullConstant() ? makeNullColumn(ec.resultType(), n) : std::move(result);
    }
    mergeNulls(result, {args[1].view()});
    return result;
}

template<typename T>
std::unique_ptr<cudf::column> countIf(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::in<T>(args[0]);
    return kernels::map<uint8_t>(cudf::data_type{cudf::type_id::UINT8}, ec.numRows,
        [=] __device__(cudf::size_type i, uint8_t& out) {
            if (!a.valid(i)) {
                return false;
            }
            out = a[i] != T(0) ? 1 : 0;
            return true;
        });
}

std::unique_ptr<cudf::column> errorFn(std::vector<Operand>& args, const ExecContext& ec) {
    // The first non-NULL message aborts the query.
    if (args[0].isConstant()) {
        if (!args[0].value().isNull() && ec.numRows > 0) {
            throw RuntimeException(args[0].value().str());
        }
        return makeNullColumn(TypeID::ANY, ec.numRows);
    }
    auto v = args[0].view();
    auto in = kernels::inColumn<int8_t>(v);
    in.data = nullptr;
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    kernels::forEach(ec.numRows, [=] __device__(int64_t i) {
        if (in.valid(static_cast<cudf::size_type>(i))) {
            err.raise(i);
        }
    });
    if (auto e = flag.check()) {
        throw RuntimeException(toValue(v, TypeID::STRING, static_cast<cudf::size_type>(e->row)).str());
    }
    return makeNullColumn(TypeID::ANY, ec.numRows);
}

std::string typeName(const LogicalType& t) {
    return t.id() == TypeID::ANY ? "NULL" : t.toString();
}

} // namespace

void registerComparisonFunctions(FunctionRegistry& r) {
    r.addScalar(comparisonFunction("EQUALS", CmpOp::EQ));
    r.addScalar(comparisonFunction("NOT_EQUALS", CmpOp::NE));
    r.addScalar(comparisonFunction("GREATER_THAN", CmpOp::GT));
    r.addScalar(comparisonFunction("GREATER_THAN_EQUALS", CmpOp::GE));
    r.addScalar(comparisonFunction("LESS_THAN", CmpOp::LT));
    r.addScalar(comparisonFunction("LESS_THAN_EQUALS", CmpOp::LE));
}

void registerUtilityFunctions(FunctionRegistry& r) {
    ScalarFunction coalesceFn;
    coalesceFn.name = "COALESCE";
    coalesceFn.params = {TypeID::ANY};
    coalesceFn.varArgs = true;
    coalesceFn.flags = FN_SPECIAL_NULLS;
    coalesceFn.bind = [](const std::vector<ExprPtr>& args) {
        if (args.empty()) {
            throw BinderException("COALESCE needs at least one argument.");
        }
        return bindCommon(args, std::nullopt);
    };
    coalesceFn.exec = coalesce;
    r.addScalar(coalesceFn);

    ScalarFunction ifNull = coalesceFn;
    ifNull.name = "IFNULL";
    ifNull.params = {TypeID::ANY, TypeID::ANY};
    ifNull.varArgs = false;
    r.addScalar(ifNull);

    ScalarFunction nullIfFn;
    nullIfFn.name = "NULLIF";
    nullIfFn.params = {TypeID::ANY, TypeID::ANY};
    nullIfFn.flags = FN_SPECIAL_NULLS;
    nullIfFn.bind = [](const std::vector<ExprPtr>& args) {
        auto common = commonType(args[0]->type, args[1]->type);
        return BindResult{{common, common}, common, nullptr};
    };
    nullIfFn.exec = nullIf;
    r.addScalar(nullIfFn);

    ScalarFunction constOrNull;
    constOrNull.name = "CONSTANT_OR_NULL";
    constOrNull.params = {TypeID::ANY, TypeID::ANY};
    constOrNull.flags = FN_SPECIAL_NULLS;
    constOrNull.bind = [](const std::vector<ExprPtr>& args) {
        return BindResult{{args[0]->type, args[1]->type}, args[0]->type, nullptr};
    };
    constOrNull.exec = constantOrNull;
    r.addScalar(constOrNull);

    r.addScalar(makeFunction("COUNT_IF", {TypeID::BOOL}, TypeID::UINT8, countIf<bool>));
#define GG_COUNT_IF(ID, T)                                                                         \
    r.addScalar(makeFunction("COUNT_IF", {TypeID::ID}, TypeID::UINT8, countIf<T>));
    GG_FOR_EACH_NUMERIC(GG_COUNT_IF)
#undef GG_COUNT_IF

    r.addScalar(makeFunction("ERROR", {TypeID::STRING}, TypeID::ANY, errorFn,
        FN_MAY_THROW | FN_VOLATILE));

    ScalarFunction typeOf;
    typeOf.name = "TYPEOF";
    typeOf.params = {TypeID::ANY};
    typeOf.flags = FN_SPECIAL_NULLS;
    typeOf.bind = [](const std::vector<ExprPtr>& args) {
        return BindResult{{args[0]->type}, LogicalType(TypeID::STRING), nullptr};
    };
    typeOf.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        return makeConstantColumn(Value(typeName(args[0].type())), TypeID::STRING, ec.numRows);
    };
    r.addScalar(typeOf);
}

} // namespace creekdb
