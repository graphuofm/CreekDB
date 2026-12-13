#pragma once

// Our own Leiden (own_leiden.cu), replacing cuGraph's (see own_centrality.h for the others).

#include <cstdint>

#include "graph/csr.h"

namespace creekdb::graph::own {

// Leiden (Traag, Waltman, van Eck 2019) on an undirected graph: CSR with every edge both ways, no
// self-loops, no parallel edges, weights per position (as algorithms.cu's undirectedWeighted gives).
// Levels: colored local moving (our Louvain's, detail/louvain.cuh) from the previous partition P;
// refinement inside each community of P, where only vertices still alone and well connected to their
// community join a well-connected subcommunity of a neighbour (greedy: the largest modularity gain, the
// theta -> 0 limit of Leiden's randomized choice; theta is accepted for cuGraph's interface and not
// used); then the graph is aggregated by the refined partition, starting the next level from P. At
// most maxLevels levels. Every community is connected (a final split of each community into its
// connected parts can only raise the modularity). Vertices without edges stay alone.
// threshold: local moving repeats its passes while the modularity grows by more than this (as Louvain's).
// deterministic (gpu_deterministic, CFG-35): no floating-point atomics, the same bits every run.
// clustering: n labels (a vertex of the community). Returns the modularity of the result.
double leiden(const CsrView& graph, const double* weights, int64_t* clustering, int64_t maxLevels, double threshold,
    double resolution, double theta, uint64_t seed, bool deterministic = false);

} // namespace creekdb::graph::own
