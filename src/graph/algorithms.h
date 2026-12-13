#pragma once

// Graph algorithms over projected graphs (XT-10..17, ARCHITECTURE §6), all on the GPU.
//
// The algorithms run on our CSR / CSC directly, all with our own kernels (none needs cuGraph or a
// plug-in; the cuGraph plug-in is only a reference in the comparison tests). Results are cuDF tables
// whose first column `node` is the vertex (INTERNAL_ID when the graph has an IdSpace, the
// graph-local number otherwise), one row per vertex of the projected graph in vertex order.
//
// How the query engine maps CALL <algo>('G', ...) here: PROJECT_GRAPH('G', [node tables],
// [rel tables]) is an AlgoGraph over the tables' topology (one rel table between one node table:
// its Topology directly, zero-copy; several: buildUnifiedTopology), with node / rel predicates of
// PROJECT_GRAPH_CYPHER as vertexMask / edgeMask (BOOL8 columns over the unified numbers / edge
// ids).
//
//   CALL page_rank('G', dampingFactor, maxIterations, tolerance, normalizeInitial)
//       -> pageRank            (node, rank)
//   CALL weakly_connected_components('G') / wcc  -> weaklyConnectedComponents (node, group_id)
//   CALL strongly_connected_components('G') / scc, strongly_connected_components_kosaraju / scc_ko
//       -> stronglyConnectedComponents (node, group_id)
//   CALL k_core_decomposition('G') / kcore -> kCoreDecomposition (node, k_degree)
//   CALL louvain('G', maxPhases, maxIterations) -> louvain (node, louvain_id)
//   CALL spanning_forest('G'[, weight]) / sf -> spanningForest (edge rows)
// plus algorithms without a Kuzu counterpart (cuGraph's semantics): leiden, bfs, sssp, betweenness,
// triangle count, Jaccard / overlap / Sorensen / cosine similarity, HITS, Katz, eigenvector centrality.

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>

#include "graph/csr.h"
#include "graph/recursive.h"

namespace creekdb::graph {

// A projected graph: one vertex set [0, numVertices) with its CSR and CSC.
struct AlgoGraph {
    CsrView forward;
    CsrView backward;
    // Vertices outside the mask are not part of the graph (no row, their edges dropped).
    MaskView vertexMask;
    // Edges (by edge id) outside the mask are dropped.
    MaskView edgeMask;
    // XT-17: FORWARD uses the edges as stored, BACKWARD reversed, BOTH each edge both ways.
    Direction direction = Direction::FORWARD;
    // Weight per edge id for weighted algorithms (numEdgeIds of them); null: weight 1.
    const double* weights = nullptr;
    int64_t numEdgeIds = 0;
    // Output numbering: INTERNAL_IDs of these tables, or local numbers if empty.
    IdSpace vertices;
    // gpu_deterministic (CFG-35): no floating-point atomics where the algorithm has them.
    bool deterministic = false;
};

// ---- Kuzu algo extension (XT-10..16) -------------------------------------------------------

struct PageRankOptions {
    double dampingFactor = 0.85;
    int64_t maxIterations = 20;
    double tolerance = 1e-7;
    bool normalizeInitial = true;
    int64_t* iterations = nullptr; // temporal hook (TN-01): adds the updates made
};
// XT-10, Kuzu semantics: initial rank 1/N (normalizeInitial) or 1; each iteration
//   rank'(v) = (1 - d) / N [or (1 - d)] + d * sum over edges u->v of rank(u) / outdeg(u)
// (no redistribution from vertices without out-edges); at most maxIterations - 1 updates,
// stopping after the first whose L1 change is below tolerance. Columns: node, rank FLOAT64.
std::unique_ptr<cudf::table> pageRank(const AlgoGraph& g, const PageRankOptions& options = {});

// XT-11 (own union-find, graph/own_basic.h). group_id INT64 = smallest vertex (local number) of the component (Kuzu
// numbers its components differently; the partitions agree, checked on LDBC SF0.1).
std::unique_ptr<cudf::table> weaklyConnectedComponents(const AlgoGraph& g);
// XT-12 / XT-13 (own signature rounds, graph/own_basic.h; one GPU implementation for both Kuzu
// variants). group_id as WCC.
std::unique_ptr<cudf::table> stronglyConnectedComponents(const AlgoGraph& g);
// XT-14: core numbers of the multigraph, degree = in + out edges with multiplicity (a self-loop
// counts 2), as Kuzu. Parallel peeling. Columns: node, k_degree INT64.
std::unique_ptr<cudf::table> kCoreDecomposition(const AlgoGraph& g);

struct LouvainOptions {
    int64_t maxLevels = 20;
    double threshold = 1e-7;
    double resolution = 1.0;
    // temporal hook (TN-01, warm start): the community each vertex starts in (a vertex of the graph, in the
    // numbers of the mask's vertices); null: every vertex alone.
    const int64_t* initial = nullptr;
};
// XT-15: multi-level Louvain on the GPU with colored local moving (graph/detail/louvain.cuh) on
// the undirected graph (parallel edges add up as weight, self-loops ignored). cuGraph's
// synchronous Louvain was ~3% below Kuzu's modularity on LDBC SF0.1; this one is above it.
// louvain_id INT64: communities numbered 0, 1, ... by their smallest vertex; vertices without
// any edge get -1 (as Kuzu). The modularity is returned through `modularity` if given.
std::unique_ptr<cudf::table> louvain(const AlgoGraph& g, const LouvainOptions& options = {},
    double* modularity = nullptr);

// XT-16: minimum spanning forest of the undirected graph (weights, or 1). One row per forest
// edge: src, dst (vertices), edge (edge id; INTERNAL_ID with RecursiveIds-style edgeSpace),
// weight FLOAT64, and component INT64 (smallest vertex of the tree).
std::unique_ptr<cudf::table> spanningForest(const AlgoGraph& g,
    const std::optional<IdSpace>& edgeSpace = std::nullopt, bool maximum = false);

// ---- Algorithms with cuGraph semantics (our kernels) ----------------------------------------

// Leiden (our kernels, own_leiden.h); community INT64 numbered like louvain; every community
// connected. The modularity is the partition's (cuGraph's reported figure was not always).
std::unique_ptr<cudf::table> leiden(const AlgoGraph& g, const LouvainOptions& options = {},
    double* modularity = nullptr, uint64_t seed = 42);
// BFS from one source (own kernel, graph/own_basic.h): distance INT64 (null if unreachable), predecessor (null if none).
std::unique_ptr<cudf::table> bfs(const AlgoGraph& g, int64_t source,
    int64_t depthLimit = std::numeric_limits<int64_t>::max());
// SSSP from one source (own kernel; weights required, non-negative): distance FLOAT64 (null if
// unreachable), predecessor.
std::unique_ptr<cudf::table> sssp(const AlgoGraph& g, int64_t source);
// Betweenness centrality (exact, Brandes, own_centrality.h; cuGraph's scaling): betweenness FLOAT64.
std::unique_ptr<cudf::table> betweennessCentrality(const AlgoGraph& g, bool normalized = true,
    bool includeEndpoints = false);
// Triangles through each vertex of the undirected simple graph (own kernel): triangles INT64.
std::unique_ptr<cudf::table> triangleCount(const AlgoGraph& g);

enum class Similarity : uint8_t { JACCARD, OVERLAP, SORENSEN, COSINE };
// Similarity of the given vertex pairs (local numbers, INT64 columns) on the undirected simple
// graph (own kernel). Jaccard |A∩B|/|A∪B|, overlap |A∩B|/min(|A|,|B|), Sorensen 2|A∩B|/(|A|+|B|),
// 0 when the denominator is 0. Cosine is unweighted and, as in cuGraph, compares the two neighbor
// vectors on the common neighbors only: 1 when the two vertices share a neighbor, 0 otherwise.
// Columns: first, second, similarity FLOAT64.
std::unique_ptr<cudf::table> similarity(const AlgoGraph& g, cudf::column_view first,
    cudf::column_view second, Similarity kind);
// The same for every pair of distinct vertices at distance 2 (all pairs sharing a neighbor).
std::unique_ptr<cudf::table> similarityAllPairs(const AlgoGraph& g, Similarity kind);

// HITS (own_centrality.h, cuGraph's semantics): hub, authority FLOAT64.
std::unique_ptr<cudf::table> hits(const AlgoGraph& g, double epsilon = 1e-8,
    int64_t maxIterations = 500);
// Katz centrality (own_centrality.h, cuGraph's semantics): katz FLOAT64.
std::unique_ptr<cudf::table> katzCentrality(const AlgoGraph& g, double alpha = 0.1,
    double beta = 1.0, double epsilon = 1e-8, int64_t maxIterations = 500);
// Eigenvector centrality (own_centrality.h, cuGraph's semantics): eigenvector FLOAT64.
std::unique_ptr<cudf::table> eigenvectorCentrality(const AlgoGraph& g, double epsilon = 1e-8,
    int64_t maxIterations = 500);

// ---- Export / import helpers -----------------------------------------------------------------

// Edge list of a CSR as a cuDF table (src, dst, edge INT64), in CSR order, without host copies.
std::unique_ptr<cudf::table> toEdgeTable(const CsrView& csr);
// Projected graph (masks and direction applied, vertices renumbered 0..n-1 if masked) as an
// owning topology plus the map from new to original vertex numbers.
struct ProjectedGraph {
    Topology topology;
    rmm::device_uvector<int64_t> originalVertex{0, gpu::stream(), gpu::memoryResource()};
    // originalVertex empty: identity
    int64_t numVertices = 0;
};
ProjectedGraph project(const AlgoGraph& g);

} // namespace creekdb::graph
