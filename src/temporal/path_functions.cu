// Time functions over the rels of a path (guide/10 TT-09), on the list of the rels' event times the
// binder extracts (binder/temporal_binder.cpp): _PATH_ARRIVAL, _PATH_DEPARTURE, _PATH_TRAVEL_TIME,
// _PATH_WAITS, _PATH_RESPECTING. Each is a segmented operation on the list's offsets and child, on
// the GPU. Differences are in the unit of the time type (microseconds, days, the integers).

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/copying.hpp>
#include <cudf/lists/extract.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reshape.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>

#include "common/cudf_types.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "temporal/detail/device.cuh"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;

namespace {

auto counting() {
    return thrust::make_counting_iterator<int64_t>(0);
}

struct IsSet {
    __device__ bool operator()(uint8_t b) const { return b != 0; }
};

// The list child's times as INT64 in their own unit; validity of each element.
struct Times {
    rmm::device_uvector<int64_t> value;
    rmm::device_uvector<uint8_t> valid;
    const int32_t* offsets = nullptr; // rows + 1, into value
};

// The whole child (not sliced by the row offsets): offsets stay as they are.
Times timesOf(cudf::column_view list) {
    cudf::lists_column_view lv(list);
    const auto child = lv.child();
    const auto n = child.size();
    Times t{deviceVector<int64_t>(n), deviceVector<uint8_t>(n), lv.offsets().data<int32_t>() + lv.offset()};
    const auto width = cudf::size_of(child.type());
    const char* data = static_cast<const char*>(child.head()) + child.offset() * width;
    const cudf::bitmask_type* mask = child.nullable() ? child.null_mask() : nullptr;
    const auto off = child.offset();
    int64_t* vo = t.value.data();
    uint8_t* va = t.valid.data();
    const bool wide = width == 8;
    if (!wide && width != 4) {
        throw BinderException("The event times of a path must be INT64, INT32, TIMESTAMP or DATE.");
    }
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        vo[i] = wide ? reinterpret_cast<const int64_t*>(data)[i] : reinterpret_cast<const int32_t*>(data)[i];
        va[i] = !mask || cudf::bit_is_set(mask, off + static_cast<cudf::size_type>(i));
    });
    return t;
}

std::pair<rmm::device_buffer, cudf::size_type> rowMask(cudf::column_view list) {
    if (!list.nullable()) {
        return {rmm::device_buffer{}, 0};
    }
    return {cudf::copy_bitmask(list), list.null_count()};
}

std::unique_ptr<cudf::column> fixedInt64(rmm::device_uvector<int64_t> v, rmm::device_buffer mask, cudf::size_type nulls) {
    const auto n = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, n, v.release(), std::move(mask), nulls);
}

std::pair<rmm::device_buffer, cudf::size_type> maskOf(const rmm::device_uvector<uint8_t>& valid) {
    return cudf::detail::valid_if(valid.begin(), valid.end(), IsSet{}, gpu::stream(), gpu::memoryResource());
}

// last - first; NULL for an empty list, a NULL list or a NULL end.
std::unique_ptr<cudf::column> travelTime(cudf::column_view list) {
    auto t = timesOf(list);
    const auto rows = list.size();
    auto out = deviceVector<int64_t>(rows);
    auto valid = deviceVector<uint8_t>(rows);
    const int32_t* off = t.offsets;
    const int64_t* v = t.value.data();
    const uint8_t* va = t.valid.data();
    const cudf::bitmask_type* lm = list.nullable() ? list.null_mask() : nullptr;
    const auto lo = list.offset();
    int64_t* o = out.data();
    uint8_t* ov = valid.data();
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
        const auto a = off[i], b = off[i + 1];
        const bool ok = (!lm || cudf::bit_is_set(lm, lo + static_cast<cudf::size_type>(i))) && b > a && va[a] && va[b - 1];
        o[i] = ok ? v[b - 1] - v[a] : 0;
        ov[i] = ok;
    });
    auto m = maskOf(valid);
    return fixedInt64(std::move(out), std::move(m.first), m.second);
}

// LIST<INT64>: the gap between consecutive rels; n - 1 values for n rels. Two passes.
std::unique_ptr<cudf::column> waits(cudf::column_view list) {
    auto t = timesOf(list);
    const auto rows = list.size();
    auto offsets = deviceVector<int32_t>(rows + 1);
    const int32_t* off = t.offsets;
    int32_t* oo = offsets.data();
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
        const int32_t k = off[i + 1] - off[i];
        oo[i] = k > 1 ? k - 1 : 0;
    });
    thrust::exclusive_scan(policy(), offsets.begin(), offsets.begin() + rows, offsets.begin());
    int32_t total = 0;
    if (rows > 0) {
        const auto lastCount = detail::readValue(off + rows) - detail::readValue(off + rows - 1);
        total = detail::readValue(oo + rows - 1) + (lastCount > 1 ? lastCount - 1 : 0);
    }
    GG_CUDA_CHECK(cudaMemcpyAsync(oo + rows, &total, sizeof(int32_t), cudaMemcpyHostToDevice, detail::rawStream()));
    gpu::stream().sync();
    auto out = deviceVector<int64_t>(total);
    auto valid = deviceVector<uint8_t>(total);
    const int64_t* v = t.value.data();
    const uint8_t* va = t.valid.data();
    int64_t* o = out.data();
    uint8_t* ov = valid.data();
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
        const auto a = off[i], b = off[i + 1];
        for (int32_t j = a; j + 1 < b; ++j) {
            const auto at = oo[i] + (j - a);
            o[at] = v[j + 1] - v[j];
            ov[at] = va[j] && va[j + 1];
        }
    });
    auto childMask = maskOf(valid);
    auto child = fixedInt64(std::move(out), std::move(childMask.first), childMask.second);
    auto offsetColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, rows + 1,
        offsets.release(), rmm::device_buffer{}, 0);
    auto m = rowMask(list);
    return cudf::make_lists_column(rows, std::move(offsetColumn), std::move(child), m.second, std::move(m.first));
}

// BOOL: every next rel strictly (or not) later; a path with fewer than two rels is. A NULL time gives NULL.
std::unique_ptr<cudf::column> respecting(cudf::column_view list, bool strict) {
    auto t = timesOf(list);
    const auto rows = list.size();
    auto out = deviceVector<bool>(rows);
    auto valid = deviceVector<uint8_t>(rows);
    const int32_t* off = t.offsets;
    const int64_t* v = t.value.data();
    const uint8_t* va = t.valid.data();
    const cudf::bitmask_type* lm = list.nullable() ? list.null_mask() : nullptr;
    const auto lo = list.offset();
    bool* o = out.data();
    uint8_t* ov = valid.data();
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
        bool ok = true, known = !lm || cudf::bit_is_set(lm, lo + static_cast<cudf::size_type>(i));
        for (int32_t j = off[i]; j < off[i + 1]; ++j) {
            known = known && va[j];
            if (j > off[i]) {
                ok = ok && (strict ? v[j - 1] < v[j] : v[j - 1] <= v[j]);
            }
        }
        o[i] = ok;
        ov[i] = known;
    });
    auto m = maskOf(valid);
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, rows, out.release(),
        std::move(m.first), m.second);
}

ScalarFunction listFn(const char* name, ScalarExecFn fn, std::function<LogicalType(const LogicalType&)> result) {
    ScalarFunction f;
    f.name = name;
    f.params = {TypeID::LIST};
    f.flags = FN_SPECIAL_NULLS;
    f.exec = std::move(fn);
    f.bind = [result = std::move(result)](const std::vector<ExprPtr>& a) {
        if (a[0]->type.id() != TypeID::LIST) {
            throw BinderException("A path time function needs the list of event times.");
        }
        return BindResult{{a[0]->type}, result(a[0]->type.childType()), nullptr};
    };
    return f;
}

[[maybe_unused]] const bool registered = [] {
    using Args = std::vector<Operand>;
    auto& r = FunctionRegistry::instance();
    auto sameAsTime = [](const LogicalType& t) { return t; };
    auto int64Type = [](const LogicalType&) { return LogicalType(TypeID::INT64); };
    r.addScalar(listFn("_PATH_ARRIVAL",
        [](Args& a, const ExecContext& c) {
            return cudf::lists::extract_list_element(cudf::lists_column_view(a[0].materialize(c.numRows)), -1);
        },
        sameAsTime));
    r.addScalar(listFn("_PATH_DEPARTURE",
        [](Args& a, const ExecContext& c) {
            return cudf::lists::extract_list_element(cudf::lists_column_view(a[0].materialize(c.numRows)), 0);
        },
        sameAsTime));
    r.addScalar(listFn("_PATH_TRAVEL_TIME",
        [](Args& a, const ExecContext& c) { return travelTime(a[0].materialize(c.numRows)); }, int64Type));
    r.addScalar(listFn("_PATH_WAITS", [](Args& a, const ExecContext& c) { return waits(a[0].materialize(c.numRows)); },
        [](const LogicalType&) { return LogicalType::list(LogicalType(TypeID::INT64)); }));
    r.addScalar(listFn("_PATH_RESPECTING",
        [](Args& a, const ExecContext& c) { return respecting(a[0].materialize(c.numRows), true); },
        [](const LogicalType&) { return LogicalType(TypeID::BOOL); }));
    r.addScalar(listFn("_PATH_RESPECTING_NONSTRICT",
        [](Args& a, const ExecContext& c) { return respecting(a[0].materialize(c.numRows), false); },
        [](const LogicalType&) { return LogicalType(TypeID::BOOL); }));
    return true;
}();

} // namespace

} // namespace creekdb::temporal
