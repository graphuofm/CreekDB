// FN-NRL (OFFSET, ID, START_NODE, END_NODE, LABEL, LABELS, COST) and FN-PTH (NODES, RELS,
// RELATIONSHIPS, PROPERTIES, IS_TRAIL, IS_ACYCLIC, LENGTH). NODE / REL / PATH values are STRUCT
// columns (include/creekdb/types.h): NODE (_ID, _LABEL, props...), REL (_SRC, _DST, _ID, _LABEL,
// props...), PATH (_NODES, _RELS).

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/unary.hpp>

#include "common/cudf_types.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/lists.cuh"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

// Field `index` of a STRUCT-backed column, NULL where the parent is NULL.
std::unique_ptr<cudf::column> fieldColumn(cudf::column_view parent, int index) {
    auto child = cudf::structs_column_view(parent).get_sliced_child(index, gpu::stream());
    auto result = std::make_unique<cudf::column>(child, gpu::stream(), gpu::memoryResource());
    mergeNulls(result, {parent});
    return result;
}

int fieldIndex(const LogicalType& t, std::string_view name) {
    const auto upper = upperCase(name);
    const auto& fields = t.fields();
    for (size_t i = 0; i < fields.size(); i++) {
        if (upperCase(fields[i].name) == upper) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

ScalarFunction fieldFunction(std::string name, TypeID param, std::string field) {
    ScalarFunction fn;
    fn.name = std::move(name);
    fn.params = {param};
    fn.bind = [field](const std::vector<ExprPtr>& args) {
        const auto& t = args[0]->type;
        const int idx = fieldIndex(t, field);
        if (idx < 0) {
            throw BinderException(t.toString() + " has no field " + field + ".");
        }
        return BindResult{{t}, *t.fields()[idx].type, nullptr};
    };
    fn.exec = [field](std::vector<Operand>& args, const ExecContext& ec) {
        return fieldColumn(args[0].materialize(ec.numRows), fieldIndex(args[0].type(), field));
    };
    return fn;
}

std::unique_ptr<cudf::column> offsetFn(std::vector<Operand>& args, const ExecContext& ec) {
    auto x = kernels::in<int64_t>(args[0]);
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!x.valid(i)) {
                return false;
            }
            out = static_cast<int64_t>(static_cast<uint64_t>(x[i]) & ((uint64_t{1} << 48) - 1));
            return true;
        });
}

// START_NODE / END_NODE: a NODE (_ID, _LABEL) from the rel's _SRC / _DST; properties are not
// materialized here (the planner fetches them when they are used).
std::unique_ptr<cudf::column> endpoint(std::vector<Operand>& args, const ExecContext& ec, int field) {
    const auto n = ec.numRows;
    auto rel = args[0].materialize(n);
    auto ids = fieldColumn(rel, field);
    std::unique_ptr<cudf::column> labels;
    const auto* names = ec.eval.tableNames;
    if (names && !names->empty()) {
        std::vector<Value> nameValues;
        for (const auto& s : *names) {
            nameValues.emplace_back(s);
        }
        auto nameColumn = toColumn(nameValues, TypeID::STRING);
        const auto count = static_cast<int32_t>(names->size());
        auto idIn = kernels::inColumn<int64_t>(ids->view());
        auto index = kernels::map<int32_t>(cudf::data_type{cudf::type_id::INT32}, n,
            [=] __device__(cudf::size_type i, int32_t& out) {
                // Out-of-range indices gather NULL.
                out = count;
                if (idIn.valid(i)) {
                    const auto table = static_cast<int32_t>(static_cast<uint64_t>(idIn[i]) >> 48);
                    out = table < count ? table : count;
                }
                return true;
            });
        labels = std::move(cudf::gather(cudf::table_view({nameColumn->view()}), index->view(),
            cudf::out_of_bounds_policy::NULLIFY, gpu::stream(), gpu::memoryResource())
                               ->release()[0]);
    } else {
        labels = makeNullColumn(TypeID::STRING, n);
    }
    std::vector<std::unique_ptr<cudf::column>> children;
    auto mask = cudf::copy_bitmask(rel, gpu::stream(), gpu::memoryResource());
    const auto nulls = rel.null_count();
    children.push_back(std::move(ids));
    children.push_back(std::move(labels));
    return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask), gpu::stream(),
        gpu::memoryResource());
}

std::unique_ptr<cudf::column> lengthFn(std::vector<Operand>& args, const ExecContext& ec) {
    auto rels = fieldColumn(args[0].materialize(ec.numRows), 1);
    auto counts = cudf::lists::count_elements(cudf::lists_column_view(rels->view()), gpu::stream(),
        gpu::memoryResource());
    return cudf::cast(counts->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(),
        gpu::memoryResource());
}

// IS_TRAIL (rels distinct) / IS_ACYCLIC (nodes distinct), by internal id.
std::unique_ptr<cudf::column> distinctIds(std::vector<Operand>& args, const ExecContext& ec,
    int pathField, int idField) {
    auto list = fieldColumn(args[0].materialize(ec.numRows), pathField);
    auto ids = fieldColumn(kernels::listElements(list->view()), idField);
    auto idLists = kernels::withElements(list->view(), std::move(ids));
    auto distinct = cudf::lists::distinct(cudf::lists_column_view(idLists->view()),
        cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL,
        cudf::duplicate_keep_option::KEEP_ANY, gpu::stream(), gpu::memoryResource());
    auto before = cudf::lists::count_elements(cudf::lists_column_view(idLists->view()),
        gpu::stream(), gpu::memoryResource());
    auto after = cudf::lists::count_elements(cudf::lists_column_view(distinct->view()),
        gpu::stream(), gpu::memoryResource());
    auto b = kernels::inColumn<int32_t>(before->view());
    auto a = kernels::inColumn<int32_t>(after->view());
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, ec.numRows,
        [=] __device__(cudf::size_type i, bool& out) {
            if (!b.valid(i)) {
                return false;
            }
            out = a[i] == b[i];
            return true;
        });
}

struct PropertyBindData : FunctionBindData {
    int field;
};

} // namespace

void registerGraphFunctions(FunctionRegistry& r) {
    r.addScalar(fieldFunction("ID", TypeID::NODE, "_ID"));
    r.addScalar(fieldFunction("ID", TypeID::REL, "_ID"));
    r.addScalar(fieldFunction("LABEL", TypeID::NODE, "_LABEL"));
    r.addScalar(fieldFunction("LABEL", TypeID::REL, "_LABEL"));
    r.addAlias("LABELS", "LABEL");
    r.addScalar(fieldFunction("COST", TypeID::PATH, "_COST"));
    r.addScalar(makeFunction("OFFSET", {TypeID::INTERNAL_ID}, TypeID::INT64, offsetFn));
    for (int which = 0; which < 2; which++) {
        ScalarFunction fn;
        fn.name = which == 0 ? "START_NODE" : "END_NODE";
        fn.params = {TypeID::REL};
        fn.bind = [](const std::vector<ExprPtr>& args) {
            return BindResult{{args[0]->type}, LogicalType::node({}), nullptr};
        };
        fn.exec = [which](std::vector<Operand>& args, const ExecContext& ec) {
            return endpoint(args, ec, which);
        };
        r.addScalar(std::move(fn));
    }
    r.addScalar(fieldFunction("NODES", TypeID::PATH, "_NODES"));
    r.addScalar(fieldFunction("RELS", TypeID::PATH, "_RELS"));
    r.addAlias("RELATIONSHIPS", "RELS");
    r.addScalar(makeFunction("LENGTH", {TypeID::PATH}, TypeID::INT64, lengthFn));
    r.addScalar(makeFunction("IS_TRAIL", {TypeID::PATH}, TypeID::BOOL,
        [](std::vector<Operand>& args, const ExecContext& ec) { return distinctIds(args, ec, 1, 2); }));
    r.addScalar(makeFunction("IS_ACYCLIC", {TypeID::PATH}, TypeID::BOOL,
        [](std::vector<Operand>& args, const ExecContext& ec) { return distinctIds(args, ec, 0, 0); }));

    // PROPERTIES(list of nodes / rels / structs, 'name') -> list of that property.
    ScalarFunction props;
    props.name = "PROPERTIES";
    props.params = {TypeID::LIST, TypeID::STRING};
    props.bind = [](const std::vector<ExprPtr>& args) {
        const auto& listType = args[0]->type;
        const auto& element = listType.childType();
        if (element.id() != TypeID::NODE && element.id() != TypeID::REL &&
            element.id() != TypeID::STRUCT) {
            throw BinderException("PROPERTIES expects a list of nodes or relationships, got " +
                                  listType.toString() + ".");
        }
        if (args[1]->kind != ExprKind::LITERAL || args[1]->value.isNull()) {
            throw BinderException("The property name of PROPERTIES must be a string literal.");
        }
        const int idx = fieldIndex(element, args[1]->value.str());
        if (idx < 0) {
            throw BinderException("Invalid property name " + args[1]->value.str() + ".");
        }
        auto data = std::make_shared<PropertyBindData>();
        data->field = idx;
        return BindResult{{listType, TypeID::STRING},
            LogicalType::list(*element.fields()[idx].type), data};
    };
    props.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        auto list = args[0].materialize(ec.numRows);
        auto values = fieldColumn(kernels::listElements(list), ec.bindData<PropertyBindData>().field);
        return kernels::withElements(list, std::move(values));
    };
    r.addScalar(std::move(props));
}

} // namespace creekdb
