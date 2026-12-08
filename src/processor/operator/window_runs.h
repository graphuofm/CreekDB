#pragma once

#include <cstdint>

#include <cudf/table/table_view.hpp>
#include <rmm/device_uvector.hpp>

namespace creekdb::processor {

// Consecutive rows with equal keys (NULLs equal, NaNs equal, as the sort sees them).
struct RunLayout {
    rmm::device_uvector<int32_t> id;     // run of each row
    rmm::device_uvector<int32_t> starts; // first row of each run, then the number of rows
    int32_t count() const { return static_cast<int32_t>(starts.size()) - 1; }
};

// keys: sorted rows; no columns: one run. n > 0 rows.
RunLayout runsOf(const cudf::table_view& keys, cudf::size_type n);

} // namespace creekdb::processor
