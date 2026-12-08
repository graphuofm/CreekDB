#pragma once

// Device graph topology: CSR (by source) and CSC (by destination) of one rel table or of a
// projected graph, built on the GPU from edge-list columns.
//
// Layout (ARCHITECTURE §6): three device arrays of int64,
//   offsets  numSources + 1 entries; the neighbors of v are positions [offsets[v], offsets[v+1])
//   indices  numEdges entries; the neighbor's offset within its node table (vertex number)
//   edgeIds  numEdges entries; the rel's offset within its rel table (or whatever edge identifier
//            the builder was given)
// Within a vertex the neighbors are sorted by (neighbor, edge id), so the adjacency lists can be
// intersected (OP-09) and the arrays are exactly what cuGraph's graph_view_t<int64_t, int64_t,
// store_transposed, false> consumes: a CSR is a cuGraph view with store_transposed = false and a
// CSC one with store_transposed = true, without copying (see graph/cugraph_bridge.h).
//
// All builders run on gpu::stream() and allocate through gpu::memoryResource().

#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>

#include <cudf/column/column_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include "common/gpu.h"

namespace creekdb::graph {

// ---- Internal IDs (ARCHITECTURE §5): table id in the high 16 bits, offset in the low 48. ----
constexpr int kIdTableShift = 48;
constexpr int64_t kIdOffsetMask = (int64_t{1} << kIdTableShift) - 1;

GG_HD int64_t makeInternalId(uint32_t table, int64_t offset) {
    return static_cast<int64_t>((static_cast<uint64_t>(table) << kIdTableShift) |
                                static_cast<uint64_t>(offset & kIdOffsetMask));
}
GG_HD uint32_t internalIdTable(int64_t id) {
    return static_cast<uint32_t>(static_cast<uint64_t>(id) >> kIdTableShift);
}
GG_HD int64_t internalIdOffset(int64_t id) {
    return id & kIdOffsetMask;
}

// Which adjacency an expansion follows: FORWARD uses the CSR (src -> dst), BACKWARD the CSC
// (dst -> src), BOTH the union of the two (each edge seen from both of its ends).
enum class Direction : uint8_t { FORWARD = 0, BACKWARD = 1, BOTH = 2 };

// Non-owning view of a CSR (or CSC) in device memory. Trivially copyable: pass it to kernels by
// value.
struct CsrView {
    int64_t numSources = 0; // vertices on the offsets side
    int64_t numTargets = 0; // indices lie in [0, numTargets)
    int64_t numEdges = 0;
    const int64_t* offsets = nullptr; // numSources + 1 (may be null when numSources == 0)
    const int64_t* indices = nullptr; // numEdges
    // numEdges; never null once numEdges > 0: Csr always carries ids (edge i has id i when the
    // input gave none), and a view built by hand must set it too. expand.cu reads it unguarded.
    const int64_t* edgeIds = nullptr;

    GG_HD int64_t begin(int64_t v) const { return offsets[v]; }
    GG_HD int64_t end(int64_t v) const { return offsets[v + 1]; }
    GG_HD int64_t degree(int64_t v) const { return offsets[v + 1] - offsets[v]; }
};

// A boolean per element of some index space (vertices of a node table, edge ids of a rel table),
// e.g. a predicate evaluated into a cuDF BOOL8 column. Null elements count as false. An inactive
// mask (values == nullptr) lets everything through. Trivially copyable.
struct MaskView {
    const uint8_t* values = nullptr;
    const uint32_t* nulls = nullptr; // cuDF bitmask, may be null
    int64_t size = 0;

    GG_HD bool active() const { return values != nullptr; }
    // Indices outside [0, size) are false.
    GG_HD bool test(int64_t i) const {
        if (values == nullptr) {
            return true;
        }
        if (i < 0 || i >= size) {
            return false;
        }
        if (nulls != nullptr && ((nulls[i >> 5] >> (i & 31)) & 1u) == 0) {
            return false;
        }
        // cuDF stores BOOL8 true as 1. A lazy mask (graph::LazyMask) holds 2 for "not computed yet": the
        // engine fills every id before testing it, so 2 here is a bug, and it does not pass.
        assert(values[i] != 2);
        return values[i] == 1;
    }
};

// Mask over a BOOL8 column (nulls are false). The column must outlive the view.
MaskView maskView(cudf::column_view boolColumn);
// Sets mask[positions[i]] for all i. positions: INT64, no NULLs, inside the column.
void setMaskAt(cudf::mutable_column_view mask, cudf::column_view positions);

// Owning CSR. Movable, not copyable.
class Csr {
public:
    Csr();
    Csr(int64_t numSources, int64_t numTargets, int64_t numEdges);
    // The arrays from another resource: gpu::hostResource() for a CSR that stays in pinned host memory, which kernels read
    // through the same pointers.
    Csr(int64_t numSources, int64_t numTargets, int64_t numEdges, rmm::device_async_resource_ref memory);
    Csr(Csr&&) noexcept = default;
    Csr& operator=(Csr&&) noexcept = default;

    int64_t numSources() const { return numSources_; }
    int64_t numTargets() const { return numTargets_; }
    int64_t numEdges() const { return static_cast<int64_t>(indices_.size()); }
    CsrView view() const;
    // Device bytes held by the three arrays.
    size_t deviceBytes() const;

    rmm::device_uvector<int64_t>& offsets() { return offsets_; }
    rmm::device_uvector<int64_t>& indices() { return indices_; }
    rmm::device_uvector<int64_t>& edgeIds() { return edgeIds_; }
    const rmm::device_uvector<int64_t>& offsets() const { return offsets_; }
    const rmm::device_uvector<int64_t>& indices() const { return indices_; }
    const rmm::device_uvector<int64_t>& edgeIds() const { return edgeIds_; }

private:
    int64_t numSources_ = 0;
    int64_t numTargets_ = 0;
    rmm::device_uvector<int64_t> offsets_;
    rmm::device_uvector<int64_t> indices_;
    rmm::device_uvector<int64_t> edgeIds_;
};

// Both directions of one rel table (or projected graph).
struct TopologyAttachments; // recursive.cu

struct Topology {
    Csr forward;  // CSR: sources = FROM node table, indices = TO offsets
    Csr backward; // CSC: sources = TO node table, indices = FROM offsets
    // Structures derived from this topology (with others), cached for as long as it lives: see
    // graph::unifiedTopology (KERN-O17). Opaque here.
    mutable std::shared_ptr<TopologyAttachments> attachments;

    const Csr& get(Direction d) const { return d == Direction::BACKWARD ? backward : forward; }
    size_t deviceBytes() const { return forward.deviceBytes() + backward.deviceBytes(); }
};

// An edge list in device memory. Endpoints may be plain offsets or packed internal IDs (only the
// low 48 bits are used). edgeIds may be null, meaning edge i has id i.
struct EdgeListView {
    const int64_t* src = nullptr;
    const int64_t* dst = nullptr;
    const int64_t* edgeIds = nullptr;
    int64_t numEdges = 0;
};

// Builds the CSR keyed by src (reverse = false) or the CSC keyed by dst (reverse = true) with a
// stable two-pass radix sort; neighbors end up sorted by (neighbor, input position). Throws
// RuntimeException if an endpoint is outside [0, numSources) / [0, numTargets) (numSources is
// the key side: the FROM table for a CSR, the TO table for a CSC).
Csr buildCsr(const EdgeListView& edges, int64_t numSources, int64_t numTargets,
    bool reverse = false);

// Same from cuDF columns: src and dst are INT64 (offsets or INTERNAL_ID), without nulls; edgeIds,
// if given, is INT64 without nulls.
Csr buildCsr(cudf::column_view src, cudf::column_view dst,
    std::optional<cudf::column_view> edgeIds, int64_t numSources, int64_t numTargets,
    bool reverse = false);

// CSR and CSC of a rel table from FROM table with numFrom nodes to TO table with numTo nodes.
Topology buildTopology(const EdgeListView& edges, int64_t numFrom, int64_t numTo);
Topology buildTopology(cudf::column_view src, cudf::column_view dst,
    std::optional<cudf::column_view> edgeIds, int64_t numFrom, int64_t numTo);

// KERN-B2: the CSR of base's edges whose id passes `keep` (an inactive mask keeps all) plus all of delta's
// edges, over numSources x numTargets (at least base's and delta's). Base and delta are each sorted as the
// builders sort, within a vertex by (neighbour, edge id), and their edge ids differ: the result has exactly
// the arrays buildCsr gives for the union of those edges in edge-id order, with O(E) work and no sort.
// The result is in device memory.
Csr mergeCsr(const CsrView& base, MaskView keep, const CsrView& delta, int64_t numSources, int64_t numTargets);

// The same topology from edges that do not fit in device memory together: two passes over the edges in batches,
// the first counts, the second moves each edge to its vertex range in both directions, then each range of
// at most `workingBytes` of work is sorted on the device. Gives what buildTopology gives (neighbours sorted by
// (neighbour, edge id)), as long as edge ids are unique. `memory` is where the result stays.
class TopologyBuilder {
public:
    TopologyBuilder(int64_t numFrom, int64_t numTo, int64_t maxEdgeId, size_t workingBytes,
        rmm::device_async_resource_ref memory);
    ~TopologyBuilder();
    // First pass, all edges, in any batches.
    void count(cudf::column_view src, cudf::column_view dst);
    // Second pass, the same edges.
    void place(cudf::column_view src, cudf::column_view dst, cudf::column_view edgeIds);
    Topology finish();

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Undirected simple view of a homogeneous graph (numSources == numTargets): every edge in both
// directions, self-loops dropped, parallel edges merged (the smallest edge id is kept). This is the
// symmetric, non-multi graph cuGraph's WCC, Louvain, k-core, triangle count and similarity need.
// Takes the CSR and CSC of the same graph.
Csr buildSymmetricSimple(const CsrView& forward, const CsrView& backward, bool keepSelfLoops = false);

// True if some vertex's neighbours are not in ascending order (the builder always sorts them).
bool anyListUnsorted(const CsrView& g);

// Removes parallel edges (keeps the smallest edge id) and optionally self-loops of a CSR.
Csr buildSimple(const CsrView& csr, bool keepSelfLoops = true);

// The source vertex of every CSR position (numEdges entries): turns a CSR back into an edge list.
rmm::device_uvector<int64_t> csrSources(const CsrView& csr);

} // namespace creekdb::graph
