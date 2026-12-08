#pragma once

// Zero-copy hand-off of our device topology to libcugraph 26.10 (ARCHITECTURE §6), for the tests that
// call cuGraph directly. The engine's own calls go through the plug-in (src/plugins/cugraph_plugin.cu,
// which builds the same views); libcreekdb does not link libcugraph.
//
// libcugraph instantiates its algorithms for (vertex_t, edge_t) = (int32, int32) and
// (int64, int64). Our CSR arrays are int64 offsets + int64 indices, so a CsrView *is* a
// single-GPU cugraph::graph_view_t<int64_t, int64_t, store_transposed, false>: no copy, no
// renumbering (vertex numbers are node-table offsets, ARCHITECTURE §5).
//   store_transposed = false: built from a CSR (major = source). WCC, SCC, BFS, SSSP, Louvain,
//                             Leiden, k-core, triangle count, similarity, betweenness.
//   store_transposed = true:  built from a CSC (major = destination). PageRank, HITS, Katz,
//                             eigenvector centrality.
// Edge properties in CSR position order (e.g. weights gathered by edgeIds) become
// edge_property_view_t over the same positions, also without copying.
//
// cuGraph requirements the caller is responsible for: one vertex set (numSources ==
// numTargets), neighbors sorted within each vertex (our builder guarantees it), `symmetric`
// only for graphs that contain every edge in both directions (buildSymmetricSimple), and
// `multigraph` set if parallel edges may exist.

#include <cstdint>
#include <optional>

#include <cugraph/edge_property.hpp>
#include <cugraph/graph_view.hpp>
#include <raft/core/handle.hpp>

#include "graph/csr.h"

namespace creekdb::graph {

using CugraphView = cugraph::graph_view_t<int64_t, int64_t, false, false>;
using CugraphTransposedView = cugraph::graph_view_t<int64_t, int64_t, true, false>;
template <typename T>
using CugraphEdgeValues = cugraph::edge_property_view_t<int64_t, T const*>;

// A raft handle on gpu::stream(); cuGraph allocates through RMM's current device resource, which
// gpu::initialize set to the database's limited pool.
raft::handle_t makeRaftHandle();

// csr must be a CSR (sources = rows) over a single vertex set.
CugraphView toCugraphView(const CsrView& csr, bool symmetric, bool multigraph);
// csc must be the CSC (rows = destinations) over a single vertex set.
CugraphTransposedView toCugraphTransposedView(const CsrView& csc, bool symmetric,
    bool multigraph);

// Per-position values (numEdges of them, in the CSR's position order) as a cuGraph edge
// property view.
template <typename T>
CugraphEdgeValues<T> toCugraphEdgeValues(const CsrView& csr, const T* values) {
    return CugraphEdgeValues<T>(std::vector<T const*>{values},
        std::vector<int64_t>{csr.numEdges});
}

} // namespace creekdb::graph
