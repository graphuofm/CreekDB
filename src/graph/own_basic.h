#pragma once

// Our own kernels for algorithms that used to call the cuGraph plug-in (owngraph, 2026-12-13): WCC,
// SCC, BFS, SSSP, triangle count, similarity. They take our CSR views (graph/csr.h) directly, run on
// gpu::stream() with temporaries from gpu::memoryResource(), and write into buffers the caller
// allocated (num vertices values unless said otherwise). Only CUDA, CUB and Thrust; sm_70.
// Results are those of cuGraph 26.10 (test/graph/own_algorithms_test.cpp compares them when the
// plug-in is present): the same partitions / distances / counts / values; labels and predecessors
// may differ where cuGraph's are arbitrary too.

#include <cstdint>

#include "graph/algorithms.h"
#include "graph/csr.h"

namespace creekdb::graph::own {

// Weakly connected components of `csr` seen undirected (directed, parallel edges and self-loops
// allowed; every edge is needed in one direction only). labels[v] = the smallest vertex of v's
// component. Lock-free union-find (ECL-CC style hooking of the larger root under the smaller).
void weaklyConnectedComponents(const CsrView& csr, int64_t* labels);

// Strongly connected components of the directed graph given by its CSR (parallel edges and self-loops
// allowed; the CSC is not needed). labels[v] = the smallest vertex of v's component. Signature rounds
// (ECL-SCC style, see own_cc.cu): smallest ancestor / descendant priority by propagation with pointer
// jumping, settle in == out, drop edges between different signatures, repeat on what is left. Typically
// few rounds (vertex numbers as priorities first, then a fixed hash of them, so no numbering forces one
// round per vertex) and about log(path length) sweeps per round; worst case one SCC per round and
// path-length sweeps, on inputs built against the hash.
struct SccStats {
    int64_t rounds = 0;     // rounds of settling
    int64_t iterations = 0; // propagation sweeps, summed over the rounds
};
void stronglyConnectedComponents(const CsrView& forward, const CsrView& backward, int64_t* labels,
    SccStats* stats = nullptr);
// Test hook: SCC uses 64-bit vertex numbers even when 32 bits would do (process-wide, not thread-safe).
void forceWideVertexIdsForTesting(bool on);

// BFS from `source`: distances in hops (INT64_MAX: not reached), predecessors (-1: source or not
// reached). Vertices more than depthLimit hops away are not reached (cuGraph's depth_limit; as
// there, a limit below 1 acts as 1).
void bfs(const CsrView& csr, int64_t source, int64_t depthLimit, int64_t* distances,
    int64_t* predecessors);

// SSSP from `source` with non-negative weights (one per CSR position): distances (DBL_MAX: not
// reached), predecessors (-1: source or not reached) forming a shortest-path tree. Frontier
// Bellman-Ford; the tree comes from a BFS over the tight edges, so zero-weight cycles are safe.
void sssp(const CsrView& csr, const double* weights, int64_t source, double* distances,
    int64_t* predecessors);

// Triangles through each vertex of a symmetric simple graph without self-loops
// (buildSymmetricSimple). Degree-ordered orientation and sorted-list intersection.
void triangleCount(const CsrView& symmetric, int64_t* counts);

// Similarity of numPairs vertex pairs on a symmetric simple graph without self-loops (neighbor lists
// sorted). values: numPairs. Jaccard |A∩B| / |A∪B|, overlap |A∩B| / min(|A|,|B|), Sorensen
// 2|A∩B| / (|A|+|B|); 0 where the denominator is 0. Cosine is cuGraph's without weights: the two
// 0/1 vectors restricted to the common neighbors, so 1 if A∩B is not empty, else 0.
void similarity(const CsrView& symmetric, Similarity kind, const int64_t* first,
    const int64_t* second, int64_t numPairs, double* values);

} // namespace creekdb::graph::own
