#pragma once

// Multi-level Louvain on the GPU with colored local moving (XT-15).
//
// cuGraph's Louvain moves all vertices at once and lands noticeably below sequential Louvain
// (0.318 vs Kuzu's 0.329 - 0.332 on LDBC SF0.1 knows). Here each level colors the graph (Jones-
// Plassmann with hashed priorities) and moves one color class at a time: vertices moved together
// are never adjacent, which keeps the modularity close to the sequential algorithm. Each pass
// over all colors is repeated while the modularity improves by more than the threshold; then
// communities are contracted into vertices (intra-community weight kept as self weight) and the
// next level starts.
//
// Graph: undirected, simple, both directions stored, no self-loops; weights per position.

#include <cstdint>

#include <rmm/device_uvector.hpp>

#include "graph/csr.h"

namespace creekdb::graph::detail {

struct LouvainResult {
    rmm::device_uvector<int64_t> community{0, gpu::stream(), gpu::memoryResource()}; // per vertex
    double modularity = 0;
    int64_t levels = 0;
};

// deterministic: no floating-point atomics, the same bits every run (gpu_deterministic, CFG-35).
// initial (temporal hook, TN-01): the community each vertex starts in at the first level; null: alone.
LouvainResult gpuLouvain(const CsrView& graph, const double* weights, int64_t maxLevels,
    double threshold, double resolution, bool deterministic = false, const int64_t* initial = nullptr);

// One level of the multi-level algorithm, shared with our Leiden (own_leiden.cu).
struct LevelGraph {
    int64_t n = 0;
    Csr csr;
    rmm::device_uvector<double> weight{0, gpu::stream(), gpu::memoryResource()};     // per position
    rmm::device_uvector<double> selfWeight{0, gpu::stream(), gpu::memoryResource()}; // per vertex
};

// Colored local moving on one level from the communities in comm (tot: their summed degrees k; m2:
// twice the total edge weight). Returns whether any vertex moved; comm and tot are updated.
bool louvainLocalMoving(const LevelGraph& g, rmm::device_uvector<int64_t>& comm, rmm::device_uvector<double>& tot,
    const rmm::device_uvector<double>& k, double m2, double threshold, double resolution, uint64_t seed,
    bool deterministic);

// out[k] = the sum of values[i] with keys[i] == k (out sized outSize, zeroed first), in a fixed order: the same
// bits every run (gpu_deterministic, CFG-35).
void louvainCanonicalSums(double* out, int64_t outSize, const int64_t* keys, const double* values, int64_t n);

} // namespace creekdb::graph::detail
