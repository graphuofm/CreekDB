#pragma once

// Single-hop expansion over a CSR / CSC (the GPU core of OP-04 SCAN_REL_TABLE / extend).
//
// Input: a column of source nodes, one per input row (rows may belong to different batched
// queries q; they are just rows). Output: one row per (input row, incident edge) with the input
// row index, the neighbor and the edge id, grouped by input row in input order (the row column
// is sorted, so it doubles as the "parent row + segment" factorized form).
//
// Work is assigned by output position (degree count -> exclusive scan -> each thread finds its
// row by binary search within its block's row range), so skewed degrees are balanced and writes
// are coalesced. Masks are applied to the candidates and the survivors compacted.

#include <cstdint>
#include <limits>
#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/device_uvector.hpp>

#include "graph/csr.h"

namespace creekdb::graph {

struct ExpandOptions {
    Direction direction = Direction::FORWARD;
    // Keep only edges whose edge id passes (rel predicate pushed into the scan).
    MaskView edgeMask;
    // When active: instead of edgeMask for the edges of the backward CSR.
    MaskView edgeMaskBackward;
    // Keep only neighbors (offsets in their node table) that pass (semi-mask / node predicate).
    MaskView neighborMask;
    // Table ids. If fromTable >= 0, sources are INTERNAL_IDs: a row expands FORWARD only if its
    // table is fromTable and BACKWARD only if it is toTable (rows of other tables produce
    // nothing), and neighbors are produced as INTERNAL_IDs (toTable for forward edges, fromTable
    // for backward ones). Otherwise sources are offsets (the low 48 bits are used) and neighbors
    // are offsets. If relTable >= 0, edges are produced as INTERNAL_IDs of relTable, otherwise as
    // the CSR's edge ids (rel offsets).
    int32_t fromTable = -1;
    int32_t toTable = -1;
    int32_t relTable = -1;
    // Also produce the BOOL8 column `forward` (true if the edge was followed from its FROM end).
    bool emitForwardFlag = false;
    // Produce the edge column (edge masks are applied either way).
    bool emitEdges = true;
};

struct ExpandResult {
    std::unique_ptr<cudf::column> row;      // INT32: index of the input row
    std::unique_ptr<cudf::column> neighbor; // INT64
    std::unique_ptr<cudf::column> edge;     // INT64, unless emitEdges is false
    std::unique_ptr<cudf::column> forward;  // BOOL8, only if emitForwardFlag

    int64_t numRows() const { return row ? row->size() : 0; }
};

// Incremental expansion: candidates (incident edges before masks) are numbered in output order;
// next() produces the output for the next maxCandidates of them, so an expansion whose result
// would not fit in one cuDF column (2^31 - 1 rows) or in memory can be consumed piecewise. One
// input row's edges may be split across pieces.
class Expander {
public:
    // forward is the CSR, backward the CSC of the same rel table; only the ones the direction
    // needs are read. The views and the sources column must outlive the Expander.
    Expander(const CsrView& forward, const CsrView& backward, cudf::column_view sources,
        const ExpandOptions& options);
    Expander(const Topology& topology, cudf::column_view sources, const ExpandOptions& options)
        : Expander(topology.forward.view(), topology.backward.view(), sources, options) {}
    ~Expander();
    Expander(Expander&&) noexcept;

    // Total number of candidate edges (sum of the rows' degrees).
    int64_t numCandidates() const { return total_; }
    int64_t position() const { return position_; }
    bool done() const { return position_ >= total_; }
    ExpandResult next(int64_t maxCandidates = std::numeric_limits<int32_t>::max());

    // Per input row: number of incident edges (before masks), INT64.
    std::unique_ptr<cudf::column> degrees() const;

private:
    struct State;
    std::unique_ptr<State> state_;
    int64_t total_ = 0;
    int64_t position_ = 0;
};

// Whole expansion in one piece. Throws RuntimeException if more than 2^31 - 1 candidates.
ExpandResult expand(const CsrView& forward, const CsrView& backward, cudf::column_view sources,
    const ExpandOptions& options);
inline ExpandResult expand(const Topology& topology, cudf::column_view sources,
    const ExpandOptions& options) {
    return expand(topology.forward.view(), topology.backward.view(), sources, options);
}

} // namespace creekdb::graph
