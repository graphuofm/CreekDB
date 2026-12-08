#pragma once
// G-5 (security review of 2026-11-17): a batched retrieval call (QUERY_VECTOR_INDEX, QUERY_FTS_INDEX,
// their *_BATCH forms, QUERY_HYBRID_INDEX) runs its queries in slices, with the statement's interrupt and
// timeout checked before each, so that a long batch stops between slices. One slice is one GPU call
// (one cuVS / BM25 search) and is not interruptible.

#include <functional>
#include <memory>

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>

namespace creekdb::processor {
class ExecContext;
}

namespace creekdb::graph {

// Query rows per slice of a batched retrieval call.
inline constexpr int RETRIEVAL_SLICE_ROWS = 1024;

// Calls `run` on consecutive slices of at most `sliceRows` rows of `queries` (each a compact copy;
// `queries` itself when it fits in one slice), with ec.checkInterrupt() before each, and concatenates the
// hit tables. Column 0 of a hit table is the query row (INT32) within the slice; it is shifted to the row
// within `queries`.
std::unique_ptr<cudf::table> runQuerySlices(processor::ExecContext& ec, cudf::column_view queries, int sliceRows,
    const std::function<std::unique_ptr<cudf::table>(cudf::column_view)>& run);

} // namespace creekdb::graph
