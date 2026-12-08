#include "graph/cugraph_bridge.h"

#include <raft/core/device_span.hpp>

#include "creekdb/exception.h"

namespace creekdb::graph {

raft::handle_t makeRaftHandle() {
    return raft::handle_t(gpu::stream());
}

namespace {

template <bool transposed>
cugraph::graph_view_t<int64_t, int64_t, transposed, false> makeView(const CsrView& csr,
    bool symmetric, bool multigraph) {
    if (csr.numSources != csr.numTargets) {
        throw RuntimeException(
            "cuGraph needs one vertex set: the graph's source and target node counts differ");
    }
    cugraph::graph_view_meta_t<int64_t, int64_t, transposed, false> meta;
    meta.number_of_vertices = csr.numSources;
    meta.number_of_edges = csr.numEdges;
    meta.properties = cugraph::graph_properties_t{symmetric, multigraph};
    return cugraph::graph_view_t<int64_t, int64_t, transposed, false>(
        raft::device_span<int64_t const>(csr.offsets, static_cast<size_t>(csr.numSources + 1)),
        raft::device_span<int64_t const>(csr.indices, static_cast<size_t>(csr.numEdges)), meta);
}

} // namespace

CugraphView toCugraphView(const CsrView& csr, bool symmetric, bool multigraph) {
    return makeView<false>(csr, symmetric, multigraph);
}

CugraphTransposedView toCugraphTransposedView(const CsrView& csc, bool symmetric,
    bool multigraph) {
    return makeView<true>(csc, symmetric, multigraph);
}

} // namespace creekdb::graph
