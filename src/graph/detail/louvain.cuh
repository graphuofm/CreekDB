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

} // namespace creekdb::graph::detail
