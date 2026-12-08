#pragma once

// PERIOD / INTERVAL column access and construction shared by the temporal module's CUDA sources.
// Not part of the public interface.

#include <memory>
#include <utility>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>

#include "creekdb/exception.h"
#include "temporal/detail/device.cuh"
#include "temporal/period.h"

namespace creekdb::temporal::detail::periods {

struct PView {
    const int64_t* s = nullptr;
    const int64_t* e = nullptr;
    const cudf::bitmask_type* eMask = nullptr;
    cudf::size_type eOff = 0;

    __device__ period_t at(int64_t i) const {
        const bool unbounded = eMask && !cudf::bit_is_set(eMask, eOff + static_cast<cudf::size_type>(i));
        return period_t{s[i], unbounded ? PERIOD_POS_INF : e[i]};
    }
};

inline PView periodView(cudf::column_view p) {
    if (p.type().id() != cudf::type_id::STRUCT || p.num_children() != 2) {
        throw RuntimeException("expected a PERIOD column");
    }
    cudf::structs_column_view sv(p);
    auto s = sv.get_sliced_child(0, cudf::get_default_stream());
    auto e = sv.get_sliced_child(1, cudf::get_default_stream());
    PView v;
    v.s = s.head<int64_t>() + s.offset();
    v.e = e.head<int64_t>() + e.offset();
    v.eMask = e.nullable() ? e.null_mask() : nullptr;
    v.eOff = e.offset();
    return v;
}

// An INT64-like column (TIMESTAMP, INT64, DURATION).
inline const int64_t* int64Data(cudf::column_view c) {
    if (cudf::size_of(c.type()) != 8) {
        throw RuntimeException("expected a 64-bit column");
    }
    return c.head<int64_t>() + c.offset();
}

struct IView {
    const int32_t* months = nullptr;
    const int32_t* days = nullptr;
    const int64_t* micros = nullptr;
};

inline IView intervalView(cudf::column_view c) {
    if (c.type().id() != cudf::type_id::STRUCT || c.num_children() != 3) {
        throw RuntimeException("expected an INTERVAL column");
    }
    cudf::structs_column_view sv(c);
    auto m = sv.get_sliced_child(0, cudf::get_default_stream());
    auto d = sv.get_sliced_child(1, cudf::get_default_stream());
    auto u = sv.get_sliced_child(2, cudf::get_default_stream());
    return IView{m.head<int32_t>() + m.offset(), d.head<int32_t>() + d.offset(),
        u.head<int64_t>() + u.offset()};
}

// Null mask = AND of the top-level masks of the given columns.
inline std::pair<rmm::device_buffer, cudf::size_type> andMasks(std::vector<cudf::column_view> cols) {
    std::vector<cudf::column_view> nullable;
    for (auto& c : cols) {
        if (c.nullable()) {
            nullable.push_back(c);
        }
    }
    if (nullable.empty()) {
        return {rmm::device_buffer{}, 0};
    }
    return cudf::bitmask_and(cudf::table_view(nullable), cudf::get_default_stream());
}

inline void checkSizes(std::initializer_list<cudf::column_view> cols) {
    const auto n = cols.begin()->size();
    for (auto& c : cols) {
        if (c.size() != n) {
            throw RuntimeException("PERIOD function arguments have different lengths");
        }
    }
}

inline std::unique_ptr<cudf::column> fixedColumn(cudf::type_id type, rmm::device_buffer data,
    cudf::size_type n, std::pair<rmm::device_buffer, cudf::size_type> mask) {
    return std::make_unique<cudf::column>(cudf::data_type{type}, n, std::move(data),
        std::move(mask.first), mask.second);
}

inline std::unique_ptr<cudf::column> periodColumn(rmm::device_uvector<int64_t> start,
    rmm::device_uvector<int64_t> end, std::pair<rmm::device_buffer, cudf::size_type> mask) {
    const auto n = static_cast<cudf::size_type>(start.size());
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(fixedColumn(cudf::type_id::TIMESTAMP_MICROSECONDS, start.release(), n, {}));
    children.push_back(fixedColumn(cudf::type_id::TIMESTAMP_MICROSECONDS, end.release(), n, {}));
    return cudf::make_structs_column(n, std::move(children), mask.second, std::move(mask.first),
        cudf::get_default_stream());
}

// LIST<PERIOD> from per-row counts (filled by the caller) and the flattened periods.
inline std::unique_ptr<cudf::column> periodListColumn(rmm::device_uvector<int32_t> offsets,
    rmm::device_uvector<int64_t> start, rmm::device_uvector<int64_t> end,
    std::pair<rmm::device_buffer, cudf::size_type> mask) {
    const auto n = static_cast<cudf::size_type>(offsets.size() - 1);
    auto child = periodColumn(std::move(start), std::move(end), {});
    auto off = fixedColumn(cudf::type_id::INT32, offsets.release(), n + 1, {});
    return cudf::make_lists_column(n, std::move(off), std::move(child), mask.second,
        std::move(mask.first));
}

// Null mask with valid[i] = row i is valid.
inline std::pair<rmm::device_buffer, cudf::size_type> maskFromBools(const rmm::device_uvector<bool>& valid) {
    const auto n = static_cast<cudf::size_type>(valid.size());
    if (n == 0) {
        return {rmm::device_buffer{}, 0};
    }
    cudf::column_view v(cudf::data_type{cudf::type_id::BOOL8}, n, valid.data(), nullptr, 0);
    auto [mask, nulls] = cudf::bools_to_mask(v, cudf::get_default_stream());
    if (nulls == 0) {
        return {rmm::device_buffer{}, 0};
    }
    return {std::move(*mask), nulls};
}

struct ErrorFlag {
    rmm::device_uvector<int32_t> flag = deviceVector<int32_t>(1);
    ErrorFlag() { GG_CUDA_CHECK(cudaMemsetAsync(flag.data(), 0, sizeof(int32_t), rawStream())); }
    int32_t* get() { return flag.data(); }
    void raise(const char* message) {
        if (detail::readValue(flag.data())) {
            throw RuntimeException(message);
        }
    }
};


} // namespace creekdb::temporal::detail::periods
