#pragma once

#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

namespace creekdb::processor {

// For a column whose equal values are adjacent and ascending (e.g. the batch column after a
// sort): the 0-based position of each row within its run of equal values, as INT64.
std::unique_ptr<cudf::column> rowNumberInRuns(const cudf::column_view& sorted);

// BOOL column: lo <= x < hi for an INT64 column x (hi < 0: no upper bound).
std::unique_ptr<cudf::column> inRange(const cudf::column_view& x, int64_t lo, int64_t hi);

} // namespace creekdb::processor
