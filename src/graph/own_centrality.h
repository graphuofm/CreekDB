#pragma once

// Our own GPU kernels for the cuGraph algorithms that used to need the plug-in libcreekdb_cugraph.so
// (owngraph2): HITS, Katz, eigenvector centrality (power iterations, own_centrality.cu), exact
// betweenness (Brandes, own_betweenness.cu), node2vec walks (own_walks.cu) and Leiden (own_leiden.cu).
//
// They take the graph as the plug-in did (plugins/plugin_api.h): one vertex set, offsets / indices of
// a CSR or CSC (neighbours sorted within each vertex), results written into buffers the caller
// allocated, on gpu::stream(). Semantics follow cuGraph 26.10's so that the answers did not change
// when the plug-in call was replaced; test/graph/own_centrality_walks_test.cpp compares both when the
// plug-in is installed. Errors throw RuntimeException (std::bad_alloc when memory runs out).

#include <cstdint>

#include "graph/csr.h"

namespace creekdb::graph::own {

// HITS on the CSC (rows = destinations) of a simple graph, cuGraph's iteration: hubs start at 1/n;
// each round authority(v) = sum of hubs of v's in-neighbours, divided by the largest authority, then
// hub(u) = sum of authorities of u's out-neighbours, divided by the largest hub; it stops when the L1
// change of the hubs is below n * epsilon (as cuGraph 26.10 does; its header says epsilon). Both are
// then scaled to sum 1. Throws, as cuGraph, if maxIterations rounds do not converge or the graph has no
// edges (no positive norm).
void hits(const CsrView& csc, double* hubs, double* authorities, double epsilon, int64_t maxIterations);

// Katz centrality on the CSC (parallel edges count with their multiplicity): x starts at 0,
// x'(v) = alpha * sum over in-edges u->v of x(u) + beta, until the L1 change is below epsilon (cuGraph
// 26.10's test; its header says n * epsilon).
// Not normalized. Throws if maxIterations rounds do not converge (as cuGraph).
// All three refuse maxIterations < 1 (cuGraph fails for 0 and loops without bound for a negative one).
void katz(const CsrView& csc, double* values, double alpha, double beta, double epsilon, int64_t maxIterations);

// Eigenvector centrality on the CSC: x starts at 1/n; x'(v) = x(v) + sum over in-edges u->v of x(u)
// (power iteration on A + I, as cuGraph and networkx), scaled to L2 norm 1, until the L1 change is
// below n * epsilon. Throws if maxIterations rounds do not converge.
void eigenvector(const CsrView& csc, double* values, double epsilon, int64_t maxIterations);

// Exact betweenness centrality of a simple, unweighted graph (CSR), Brandes' algorithm from every
// vertex, several sources at a time. Scaling as cuGraph: normalized divides by (n-1)(n-2), or n(n-1)
// with endpoints; unnormalized divides by 2 if `symmetric`. includeEndpoints counts a path's ends:
// the source gets the number of vertices it reaches, every reached vertex 1 per source.
// Where cuGraph divides by zero (n = 1; normalized with n = 2, or n = 1 with endpoints) and returns
// NaN, the values here are 0 (all the raw sums are 0 there). Throws if a vertex has more shortest paths
// from a source than a double holds (cuGraph returns NaN or inf then), or if one source's working arrays
// (44 bytes per vertex) exceed batchBytes (0: 160 MiB, the size of a batch of sources).
// deterministic (gpu_deterministic, CFG-35): no floating-point atomics, the same bits every run; it needs
// a transposed copy of the graph unless symmetric (16 bytes per edge and 8 per vertex kept, taken from
// batchBytes; about 24 bytes per edge while it is built, plus the sort's buffers).
void betweenness(const CsrView& csr, bool symmetric, bool normalized, bool includeEndpoints, double* values,
    bool deterministic = false, int64_t batchBytes = 0);

// node2vec walks: from each of the numStarts start vertices one walk of up to walkLength steps along
// out-edges; walks holds numStarts * (walkLength + 1) vertices, the start first, -1 after a walk that
// reaches a vertex without out-edges, or whose out-edges all have weight 0 (the same: nowhere to go).
// The first step picks an edge with probability proportional to its weight; later steps from v
// (previous vertex t) weight edge v->x by w / p if x == t, w if t has an edge to x, w / q otherwise.
// weights: one per CSR position, or null for 1; negative, NaN or infinite weights are refused. The
// neighbour lists must be sorted (checked in debug builds). The same seed gives the same walks.
void node2vecWalks(const CsrView& csr, const double* weights, const int64_t* starts, int64_t numStarts,
    int64_t walkLength, double p, double q, uint64_t seed, int64_t* walks);

} // namespace creekdb::graph::own
