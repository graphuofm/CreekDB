// FN-ARR (fixed-size arrays and vector similarity), FN-STC (STRUCT_PACK, STRUCT_EXTRACT, KEYS)
// and FN-MAP (MAP, MAP_EXTRACT, ELEMENT_AT, CARDINALITY, MAP_KEYS, MAP_VALUES).

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/reshape.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/unary.hpp>

#include "common/cudf_types.h"
#include "expression/cast.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/lists.cuh"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

// ---------------------------------------------------------------------------------------------
// FN-ARR

std::unique_ptr<cudf::column> interleaveToList(std::vector<Operand>& args, cudf::size_type n,
    const LogicalType& elementType) {
    const auto k = static_cast<cudf::size_type>(args.size());
    rowsInOneColumn(static_cast<uint64_t>(n) * args.size(), "A list column");
    std::unique_ptr<cudf::column> child;
    if (k == 0) {
        child = makeNullChild(elementType, 0);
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

enum VecFn : int { V_COSINE, V_DISTANCE, V_SQUARED, V_INNER };

// One warp per pair of vectors; NULL elements count as 0.
template<typename T, int FN>
__global__ void vectorKernel(cudf::size_type n, const int32_t* ao, const int32_t* bo, const T* a,
    const T* b, const cudf::bitmask_type* am, const cudf::bitmask_type* bm, cudf::size_type aOff,
    cudf::size_type bOff, T* out, kernels::ErrorRef sizeError) {
    const int lane = threadIdx.x % 32;
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int64_t warps = static_cast<int64_t>(gridDim.x) * blockDim.x / 32;
    for (int64_t row = warp; row < n; row += warps) {
        const int32_t la = ao[row + 1] - ao[row];
        const int32_t lb = bo[row + 1] - bo[row];
        if (la != lb) {
            if (lane == 0) {
                sizeError.raise(row);
            }
            continue;
        }
        double dot = 0, na = 0, nb = 0, sq = 0;
        for (int32_t k = lane; k < la; k += 32) {
            const auto ia = ao[row] - ao[0] + k;
            const auto ib = bo[row] - bo[0] + k;
            const double x = (am && !cudf::bit_is_set(am, aOff + ia)) ? 0.0 : static_cast<double>(a[ia]);
            const double y = (bm && !cudf::bit_is_set(bm, bOff + ib)) ? 0.0 : static_cast<double>(b[ib]);
            dot += x * y;
            na += x * x;
            nb += y * y;
            sq += (x - y) * (x - y);
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
            na += __shfl_down_sync(0xffffffffu, na, offset);
            nb += __shfl_down_sync(0xffffffffu, nb, offset);
            sq += __shfl_down_sync(0xffffffffu, sq, offset);
        }
        if (lane == 0) {
            double r;
            switch (FN) {
            case V_COSINE: r = na == 0 || nb == 0 ? 0.0 : dot / sqrt(na * nb); break;
            case V_DISTANCE: r = sqrt(sq); break;
            case V_SQUARED: r = sq; break;
            default: r = dot; break;
            }
            out[row] = static_cast<T>(r);
        }
    }
}

template<typename T, int FN>
std::unique_ptr<cudf::column> vectorFunction(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto a = args[0].materialize(n);
    auto b = args[1].materialize(n);
    auto ae = kernels::listElements(a);
    auto be = kernels::listElements(b);
    auto result = cudf::make_numeric_column(toCudfType(ec.resultType()), n,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    kernels::ErrorFlag flag;
    if (n > 0) {
        const int32_t* ao = kernels::listOffsets(a);
        const int32_t* bo = kernels::listOffsets(b);
        auto ref = flag.ref();
        vectorKernel<T, FN><<<kernels::gridFor(static_cast<int64_t>(n) * 32), kernels::BLOCK, 0,
            gpu::stream().get()>>>(n, ao, bo, ae.data<T>(), be.data<T>(),
            ae.nullable() && ae.null_count() ? ae.null_mask() : nullptr,
            be.nullable() && be.null_count() ? be.null_mask() : nullptr, ae.offset(), be.offset(),
            result->mutable_view().data<T>(), ref);
        GG_CUDA_CHECK(cudaGetLastError());
    }
    mergeNulls(result, {a, b});
    if (auto e = flag.check()) {
        const auto row = static_cast<cudf::size_type>(e->row);
        throw RuntimeException("Vectors at row " + std::to_string(row) + " differ in size: " +
                               operandText(args[0], row) + " and " + operandText(args[1], row) + ".");
    }
    return result;
}

// T must be the physical element type of both arguments and of the result (the caller dispatches
// on the logical type: security review M-2). Every non-NULL row of both arguments must hold
// exactly `size` elements, which the kernel checks before it reads (M-6); LIST arguments have no
// size in their type.
template<typename T>
std::unique_ptr<cudf::column> crossProductOf(cudf::column_view a, cudf::column_view b, const LogicalType& resultType,
    cudf::size_type n, std::vector<Operand>& args) {
    auto ae = kernels::listElements(a);
    auto be = kernels::listElements(b);
    // An empty child is never read (no row can have `size` elements), whatever its type is.
    if ((ae.size() > 0 && ae.type().id() != cudf::type_to_id<T>()) ||
        (be.size() > 0 && be.type().id() != cudf::type_to_id<T>()) ||
        toCudfType(resultType.childType()).id() != cudf::type_to_id<T>()) {
        throw InternalException("ARRAY_CROSS_PRODUCT: element layout does not match its kernel.");
    }
    const int32_t* ao = n > 0 ? kernels::listOffsets(a) : nullptr;
    const int32_t* bo = n > 0 ? kernels::listOffsets(b) : nullptr;
    if (resultType.arraySize() > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw RuntimeException("ARRAY_CROSS_PRODUCT: array size is out of range.");
    }
    const int32_t size = static_cast<int32_t>(resultType.arraySize());
    auto x = kernels::inColumn<T>(ae);
    auto y = kernels::inColumn<T>(be);
    auto rowA = kernels::inColumn<int8_t>(a); // validity of the rows only
    auto rowB = kernels::inColumn<int8_t>(b);
    rowA.data = nullptr;
    rowB.data = nullptr;
    // 64 bits before the allocation: n * size is the element count of one column.
    const auto elements = rowsInOneColumn(static_cast<uint64_t>(n) * static_cast<uint64_t>(size),
        "The result of ARRAY_CROSS_PRODUCT");
    auto child = cudf::make_numeric_column(toCudfType(resultType.childType()),
        elements, cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto* out = child->mutable_view().data<T>();
    kernels::ErrorFlag flag;
    const auto sizeError = flag.ref();
    kernels::forEach(n, [=] __device__(int64_t row) {
        const auto i = ao[row] - ao[0];
        const auto j = bo[row] - bo[0];
        auto at = [&](kernels::In<T> v, int32_t base, int k) {
            return v.valid(base + k) ? v[base + k] : T(0);
        };
        T* o = out + row * size;
        for (int k = 0; k < size; k++) {
            o[k] = 0;
        }
        const bool present = rowA.valid(static_cast<cudf::size_type>(row)) &&
                             rowB.valid(static_cast<cudf::size_type>(row));
        if (!present) {
            return; // NULL row: its elements are never read
        }
        if (ao[row + 1] - ao[row] != size || bo[row + 1] - bo[row] != size) {
            sizeError.raise(row);
            return;
        }
        if (size == 3) {
            o[0] = at(x, i, 1) * at(y, j, 2) - at(x, i, 2) * at(y, j, 1);
            o[1] = at(x, i, 2) * at(y, j, 0) - at(x, i, 0) * at(y, j, 2);
            o[2] = at(x, i, 0) * at(y, j, 1) - at(x, i, 1) * at(y, j, 0);
        }
    });
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
    cudf::numeric_scalar<int32_t> step(size, true, gpu::stream());
    auto offsets = cudf::sequence(n + 1, zero, step, gpu::stream(), gpu::memoryResource());
    if (auto e = flag.check()) {
        const auto row = static_cast<cudf::size_type>(e->row);
        throw RuntimeException("ARRAY_CROSS_PRODUCT expects vectors of " + std::to_string(size) +
                               " elements; row " + std::to_string(row) + " has " + operandText(args[0], row) +
                               " and " + operandText(args[1], row) + ".");
    }
    auto result = cudf::make_lists_column(n, std::move(offsets), std::move(child), 0, rmm::device_buffer{});
    mergeNulls(result, {a, b});
    return result;
}

// Both arguments become arrays of the same FLOAT / DOUBLE element type and size.
BindResult bindVectors(const std::vector<ExprPtr>& args, const char* fn, bool sameResult,
    bool numericElements) {
    LogicalType element;
    uint32_t size = 0;
    for (const auto& a : args) {
        const auto& t = a->type;
        if (t.id() != TypeID::ARRAY && t.id() != TypeID::LIST) {
            throw BinderException(std::string(fn) + " expects arrays, got " + t.toString() + ".");
        }
        element = commonType(element, t.childType());
        if (t.id() == TypeID::ARRAY) {
            if (size && size != t.arraySize()) {
                throw BinderException(std::string(fn) + " expects arrays of the same size.");
            }
            size = t.arraySize();
        }
    }
    if (!numericElements && element.id() != TypeID::FLOAT && element.id() != TypeID::DOUBLE) {
        throw BinderException(std::string(fn) + " requires argument type to be FLOAT[] or DOUBLE[].");
    }
    if (numericElements && !element.isNumeric()) {
        throw BinderException(std::string(fn) + " requires numeric arrays.");
    }
    // LIST arguments keep their type; ARRAY sizes are checked per row.
    std::vector<LogicalType> argTypes;
    for (const auto& a : args) {
        argTypes.push_back(a->type.id() == TypeID::ARRAY
                               ? LogicalType::array(element, a->type.arraySize())
                               : LogicalType::list(element));
    }
    LogicalType result = sameResult ? LogicalType::array(element, size ? size : 3) : element;
    return BindResult{argTypes, result, nullptr};
}

// ---------------------------------------------------------------------------------------------
// FN-STC

struct FieldBindData : FunctionBindData {
    int field;
};

std::unique_ptr<cudf::column> structField(cudf::column_view parent, int index) {
    auto child = cudf::structs_column_view(parent).get_sliced_child(index, gpu::stream());
    auto result = std::make_unique<cudf::column>(child, gpu::stream(), gpu::memoryResource());
    mergeNulls(result, {parent});
    return result;
}

std::unique_ptr<cudf::column> structPack(std::vector<Operand>& args, const ExecContext& ec) {
    std::vector<std::unique_ptr<cudf::column>> children;
    for (auto& a : args) {
        children.push_back(a.release(ec.numRows));
    }
    return cudf::make_structs_column(ec.numRows, std::move(children), 0, rmm::device_buffer{},
        gpu::stream(), gpu::memoryResource());
}

// KEYS(node / rel): property names (fields not starting with '_').
std::unique_ptr<cudf::column> keysFn(std::vector<Operand>& args, const ExecContext& ec) {
    std::vector<Value> names;
    for (const auto& f : args[0].type().fields()) {
        if (!f.name.empty() && f.name[0] != '_') {
            names.emplace_back(f.name);
        }
    }
    auto result = makeConstantColumn(Value::nested(LogicalType::list(TypeID::STRING), names),
        LogicalType::list(TypeID::STRING), ec.numRows);
    if (!args[0].isConstant()) {
        mergeNulls(result, {args[0].view()});
    }
    return result;
}

// ---------------------------------------------------------------------------------------------
// FN-MAP

std::unique_ptr<cudf::column> makeMap(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto keys = args[0].materialize(n);
    auto values = args[1].materialize(n);
    const int32_t* ko = kernels::listOffsets(keys);
    const int32_t* vo = kernels::listOffsets(values);
    auto kv = kernels::inColumn<int8_t>(keys);
    auto vv = kernels::inColumn<int8_t>(values);
    kv.data = vv.data = nullptr;
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    kernels::forEach(n, [=] __device__(int64_t i) {
        const auto r = static_cast<cudf::size_type>(i);
        if (kv.valid(r) && vv.valid(r) && ko[i + 1] - ko[i] != vo[i + 1] - vo[i]) {
            err.raise(i);
        }
    });
    if (flag.check()) {
        throw RuntimeException("Unaligned key list and value list.");
    }
    if (ec.eval.checkMapKeys) {
        // CFG-11: a list whose distinct keys are fewer than its keys has a duplicate.
        auto distinct = cudf::lists::distinct(cudf::lists_column_view(keys), cudf::null_equality::EQUAL,
            cudf::nan_equality::ALL_EQUAL, cudf::duplicate_keep_option::KEEP_ANY, gpu::stream(),
            gpu::memoryResource());
        const int32_t* d = kernels::listOffsets(distinct->view());
        kernels::ErrorFlag duplicate;
        auto dup = duplicate.ref();
        kernels::forEach(n, [=] __device__(int64_t i) {
            if (d[i + 1] - d[i] != ko[i + 1] - ko[i]) {
                dup.raise(i);
            }
        });
        if (duplicate.check()) {
            throw RuntimeException("Found a duplicate key in a map.");
        }
    }
    std::vector<std::unique_ptr<cudf::column>> fields;
    fields.push_back(std::make_unique<cudf::column>(kernels::listElements(keys), gpu::stream(),
        gpu::memoryResource()));
    fields.push_back(std::make_unique<cudf::column>(kernels::listElements(values), gpu::stream(),
        gpu::memoryResource()));
    const auto m = fields[0]->size();
    auto entries = cudf::make_structs_column(m, std::move(fields), 0, rmm::device_buffer{},
        gpu::stream(), gpu::memoryResource());
    auto result = kernels::withElements(keys, std::move(entries));
    mergeNulls(result, {values});
    return result;
}

std::unique_ptr<cudf::column> mapPart(std::vector<Operand>& args, const ExecContext& ec, int field) {
    auto map = args[0].materialize(ec.numRows);
    auto entries = kernels::listElements(map);
    return kernels::withElements(map, structField(entries, field));
}

// MAP_EXTRACT(map, key): the list of values stored under `key`.
std::unique_ptr<cudf::column> mapExtract(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto map = args[0].materialize(n);
    auto entries = kernels::listElements(map);
    const auto& entryType = args[0].type().childType();
    auto keys = structField(entries, 0);
    auto values = kernels::withElements(map, structField(entries, 1));
    std::unique_ptr<cudf::column> match;
    const LogicalType& keyType = *entryType.fields()[0].type;
    if (args[1].isConstant()) {
        Operand key = Operand::constant(args[1].value(), keyType);
        match = compareOperands(Operand::borrowed(keys->view(), keyType), key, CmpOp::EQ, keys->size());
    } else {
        auto parents = kernels::parentRows(map);
        auto perElement = cudf::gather(cudf::table_view({args[1].view()}), parents->view(),
            cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), gpu::memoryResource());
        match = compareOperands(Operand::borrowed(keys->view(), keyType),
            Operand::borrowed(perElement->view().column(0), keyType), CmpOp::EQ, keys->size());
    }
    auto m = kernels::inColumn<bool>(match->view());
    auto keep = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, match->size(),
        [=] __device__(cudf::size_type j, bool& out) {
            out = m.valid(j) && m[j];
            return true;
        });
    auto mask = kernels::withElements(map, std::move(keep));
    return cudf::lists::apply_boolean_mask(cudf::lists_column_view(values->view()),
        cudf::lists_column_view(mask->view()), gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> cardinality(std::vector<Operand>& args, const ExecContext& ec) {
    auto counts = cudf::lists::count_elements(cudf::lists_column_view(args[0].materialize(ec.numRows)),
        gpu::stream(), gpu::memoryResource());
    return cudf::cast(counts->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(),
        gpu::memoryResource());
}

// ---------------------------------------------------------------------------------------------
// FN-UNI

int memberIndex(const LogicalType& u, const std::string& name) {
    const auto upper = upperCase(name);
    const auto& members = u.fields();
    for (size_t i = 0; i < members.size(); i++) {
        if (upperCase(members[i].name) == upper) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

std::unique_ptr<cudf::column> unionTag(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto u = args[0].materialize(n);
    std::vector<Value> names;
    for (const auto& m : args[0].type().fields()) {
        names.emplace_back(m.name);
    }
    auto nameColumn = toColumn(names, TypeID::STRING);
    auto tags = cudf::structs_column_view(u).get_sliced_child(0, gpu::stream());
    auto tagIn = kernels::inColumn<uint8_t>(tags);
    const auto count = static_cast<int32_t>(names.size());
    auto index = kernels::map<int32_t>(cudf::data_type{cudf::type_id::INT32}, n,
        [=] __device__(cudf::size_type i, int32_t& out) {
            out = tagIn.valid(i) && tagIn[i] < count ? tagIn[i] : count;
            return true;
        });
    auto result = std::move(cudf::gather(cudf::table_view({nameColumn->view()}), index->view(),
        cudf::out_of_bounds_policy::NULLIFY, gpu::stream(), gpu::memoryResource())
                                ->release()[0]);
    mergeNulls(result, {u});
    return result;
}

struct MemberBindData : FunctionBindData {
    int member;
};

// The member's value where it is the active one, NULL elsewhere.
std::unique_ptr<cudf::column> unionExtract(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    auto u = args[0].materialize(n);
    const int m = ec.bindData<MemberBindData>().member;
    cudf::structs_column_view s(u);
    auto value = std::make_unique<cudf::column>(s.get_sliced_child(m + 1, gpu::stream()), gpu::stream(),
        gpu::memoryResource());
    auto tagIn = kernels::inColumn<uint8_t>(s.get_sliced_child(0, gpu::stream()));
    auto active = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
        [=] __device__(cudf::size_type i, bool& out) {
            out = true;
            return tagIn.valid(i) && tagIn[i] == m;
        });
    mergeNulls(value, {u, active->view()});
    return value;
}

} // namespace

void registerUnionFunctions(FunctionRegistry& r) {
    ScalarFunction value;
    value.name = "UNION_VALUE";
    value.params = {TypeID::ANY};
    value.bind = [](const std::vector<ExprPtr>& args) {
        auto t = args[0]->type.id() == TypeID::ANY ? LogicalType(TypeID::INT64) : args[0]->type;
        std::vector<StructField> members;
        members.emplace_back("v", t);
        return BindResult{{t}, LogicalType::unionOf(std::move(members)), nullptr};
    };
    value.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        return makeUnion(args[0].materialize(ec.numRows), args[0].type(), ec.resultType(), 0);
    };
    r.addScalar(value);

    ScalarFunction tag;
    tag.name = "UNION_TAG";
    tag.params = {TypeID::UNION};
    tag.bind = [](const std::vector<ExprPtr>& args) {
        return BindResult{{args[0]->type}, LogicalType(TypeID::STRING), nullptr};
    };
    tag.exec = unionTag;
    r.addScalar(tag);

    ScalarFunction extract;
    extract.name = "UNION_EXTRACT";
    extract.params = {TypeID::UNION, TypeID::STRING};
    extract.bind = [](const std::vector<ExprPtr>& args) {
        if (args[1]->kind != ExprKind::LITERAL || args[1]->value.isNull()) {
            throw BinderException("The member name of UNION_EXTRACT must be a string literal.");
        }
        const int m = memberIndex(args[0]->type, args[1]->value.str());
        if (m < 0) {
            throw BinderException("Invalid union member name: " + args[1]->value.str() + ".");
        }
        auto data = std::make_shared<MemberBindData>();
        data->member = m;
        return BindResult{{args[0]->type, LogicalType(TypeID::STRING)}, *args[0]->type.fields()[m].type, data};
    };
    extract.exec = unionExtract;
    r.addScalar(extract);
}

void registerArrayFunctions(FunctionRegistry& r) {
    ScalarFunction value;
    value.name = "ARRAY_VALUE";
    value.params = {TypeID::ANY};
    value.varArgs = true;
    value.flags = FN_SPECIAL_NULLS;
    value.bind = [](const std::vector<ExprPtr>& args) {
        LogicalType element;
        for (const auto& a : args) {
            element = commonType(element, a->type);
        }
        if (element.id() == TypeID::ANY) {
            element = TypeID::INT64;
        }
        return BindResult{std::vector<LogicalType>(args.size(), element),
            LogicalType::array(element, static_cast<uint32_t>(args.size())), nullptr};
    };
    value.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        return interleaveToList(args, ec.numRows, ec.resultType().childType());
    };
    r.addScalar(value);

    auto vector = [&](const char* name, ScalarExecFn f32, ScalarExecFn f64) {
        ScalarFunction fn;
        fn.name = name;
        fn.params = {TypeID::ANY, TypeID::ANY};
        fn.flags = FN_MAY_THROW;
        fn.bind = [name](const std::vector<ExprPtr>& args) { return bindVectors(args, name, false, false); };
        fn.exec = [f32, f64](std::vector<Operand>& args, const ExecContext& ec) {
            return ec.resultType().id() == TypeID::FLOAT ? f32(args, ec) : f64(args, ec);
        };
        r.addScalar(fn);
    };
    vector("ARRAY_COSINE_SIMILARITY", vectorFunction<float, V_COSINE>, vectorFunction<double, V_COSINE>);
    vector("ARRAY_DISTANCE", vectorFunction<float, V_DISTANCE>, vectorFunction<double, V_DISTANCE>);
    vector("ARRAY_SQUARED_DISTANCE", vectorFunction<float, V_SQUARED>, vectorFunction<double, V_SQUARED>);
    vector("ARRAY_INNER_PRODUCT", vectorFunction<float, V_INNER>, vectorFunction<double, V_INNER>);
    vector("ARRAY_DOT_PRODUCT", vectorFunction<float, V_INNER>, vectorFunction<double, V_INNER>);

    ScalarFunction cross;
    cross.name = "ARRAY_CROSS_PRODUCT";
    cross.params = {TypeID::ANY, TypeID::ANY};
    cross.bind = [](const std::vector<ExprPtr>& args) {
        return bindVectors(args, "ARRAY_CROSS_PRODUCT", true, true);
    };
    cross.exec = [](std::vector<Operand>& args, const ExecContext& ec) -> std::unique_ptr<cudf::column> {
        const auto n = ec.numRows;
        const auto& type = ec.resultType();
        auto a = args[0].materialize(n);
        auto b = args[1].materialize(n);
        // One instantiation per physical element type. Anything without one is an error: the
        // kernel reads and writes sizeof(T) bytes per element (M-2: unsigned types used to fall
        // into an int64 default and overran the 1-, 2- and 4-byte buffers).
        switch (type.childType().id()) {
        case TypeID::FLOAT: return crossProductOf<float>(a, b, type, n, args);
        case TypeID::DOUBLE: return crossProductOf<double>(a, b, type, n, args);
        case TypeID::INT64: return crossProductOf<int64_t>(a, b, type, n, args);
        case TypeID::INT32: return crossProductOf<int32_t>(a, b, type, n, args);
        case TypeID::INT16: return crossProductOf<int16_t>(a, b, type, n, args);
        case TypeID::INT8: return crossProductOf<int8_t>(a, b, type, n, args);
        case TypeID::UINT64: return crossProductOf<uint64_t>(a, b, type, n, args);
        case TypeID::UINT32: return crossProductOf<uint32_t>(a, b, type, n, args);
        case TypeID::UINT16: return crossProductOf<uint16_t>(a, b, type, n, args);
        case TypeID::UINT8: return crossProductOf<uint8_t>(a, b, type, n, args);
        case TypeID::INT128: {
            // Through INT64: elements that do not fit raise an overflow error.
            const auto wide = LogicalType::array(TypeID::INT64, type.arraySize());
            auto x = castColumn(a, type, wide);
            auto y = castColumn(b, type, wide);
            auto r = crossProductOf<int64_t>(x->view(), y->view(), wide, n, args);
            return castColumn(r->view(), wide, type);
        }
        default:
            throw NotImplementedException("ARRAY_CROSS_PRODUCT is not supported for elements of type " +
                                          type.childType().toString() + ".");
        }
    };
    r.addScalar(cross);
}

void registerNestedFunctions(FunctionRegistry& r) {
    // STRUCT_PACK with names from the binder (name := value) is expr::structOf; called as a
    // function (the binder rejects that for queries: no names) the fields are named v1, v2, ...
    ScalarFunction pack;
    pack.name = "STRUCT_PACK";
    pack.params = {TypeID::ANY};
    pack.varArgs = true;
    pack.flags = FN_SPECIAL_NULLS;
    pack.bind = [](const std::vector<ExprPtr>& args) {
        std::vector<StructField> fields;
        std::vector<LogicalType> types;
        for (size_t i = 0; i < args.size(); i++) {
            fields.emplace_back("v" + std::to_string(i + 1), args[i]->type);
            types.push_back(args[i]->type);
        }
        return BindResult{types, LogicalType::structOf(std::move(fields)), nullptr};
    };
    pack.exec = structPack;
    r.addScalar(pack);

    ScalarFunction extract;
    extract.name = "STRUCT_EXTRACT";
    extract.params = {TypeID::ANY, TypeID::STRING};
    extract.bind = [](const std::vector<ExprPtr>& args) {
        const auto& t = args[0]->type;
        if (t.id() != TypeID::STRUCT && t.id() != TypeID::NODE && t.id() != TypeID::REL) {
            throw BinderException("STRUCT_EXTRACT expects a STRUCT, got " + t.toString() + ".");
        }
        if (args[1]->kind != ExprKind::LITERAL || args[1]->value.isNull()) {
            throw BinderException("The field name of STRUCT_EXTRACT must be a string literal.");
        }
        auto field = expr::field(args[0], args[1]->value.str());
        auto data = std::make_shared<FieldBindData>();
        data->field = static_cast<int>(field->index);
        return BindResult{{t, LogicalType(TypeID::STRING)}, field->type, data};
    };
    extract.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        return structField(args[0].materialize(ec.numRows), ec.bindData<FieldBindData>().field);
    };
    r.addScalar(extract);

    for (auto t : {TypeID::NODE, TypeID::REL}) {
        ScalarFunction keys;
        keys.name = "KEYS";
        keys.params = {t};
        keys.bind = [](const std::vector<ExprPtr>& args) {
            return BindResult{{args[0]->type}, LogicalType::list(TypeID::STRING), nullptr};
        };
        keys.exec = keysFn;
        r.addScalar(keys);
    }

    ScalarFunction map;
    map.name = "MAP";
    map.params = {TypeID::ANY, TypeID::ANY};
    map.flags = FN_MAY_THROW;
    map.bind = [](const std::vector<ExprPtr>& args) {
        for (const auto& a : args) {
            if (a->type.id() != TypeID::LIST && a->type.id() != TypeID::ARRAY && a->type.id() != TypeID::ANY) {
                throw BinderException("MAP expects a list of keys and a list of values.");
            }
        }
        auto k = args[0]->type.id() == TypeID::ANY ? LogicalType::list(TypeID::INT64)
                                                   : LogicalType::list(args[0]->type.childType());
        auto v = args[1]->type.id() == TypeID::ANY ? LogicalType::list(TypeID::INT64)
                                                   : LogicalType::list(args[1]->type.childType());
        return BindResult{{k, v}, LogicalType::map(k.childType(), v.childType()), nullptr};
    };
    map.exec = makeMap;
    r.addScalar(map);

    auto mapFn = [&](const char* name, std::function<LogicalType(const LogicalType&)> result,
                     ScalarExecFn exec) {
        ScalarFunction fn;
        fn.name = name;
        fn.params = {TypeID::MAP};
        fn.bind = [result](const std::vector<ExprPtr>& args) {
            return BindResult{{args[0]->type}, result(args[0]->type), nullptr};
        };
        fn.exec = std::move(exec);
        r.addScalar(fn);
    };
    mapFn("MAP_KEYS",
        [](const LogicalType& m) { return LogicalType::list(*m.childType().fields()[0].type); },
        [](std::vector<Operand>& args, const ExecContext& ec) { return mapPart(args, ec, 0); });
    mapFn("MAP_VALUES",
        [](const LogicalType& m) { return LogicalType::list(*m.childType().fields()[1].type); },
        [](std::vector<Operand>& args, const ExecContext& ec) { return mapPart(args, ec, 1); });
    mapFn("CARDINALITY", [](const LogicalType&) { return LogicalType(TypeID::INT64); }, cardinality);

    ScalarFunction extractMap;
    extractMap.name = "MAP_EXTRACT";
    extractMap.params = {TypeID::MAP, TypeID::ANY};
    extractMap.bind = [](const std::vector<ExprPtr>& args) {
        const auto& keyType = *args[0]->type.childType().fields()[0].type;
        const auto& valueType = *args[0]->type.childType().fields()[1].type;
        return BindResult{{args[0]->type, keyType}, LogicalType::list(valueType), nullptr};
    };
    extractMap.exec = mapExtract;
    r.addScalar(extractMap);
    r.addAlias("ELEMENT_AT", "MAP_EXTRACT");
}

} // namespace creekdb
