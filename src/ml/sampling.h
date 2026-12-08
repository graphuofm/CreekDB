#pragma once

// ML-01: GNN neighbour sampling on the GPU over a CSR (a projected graph as GRAPH_EXPORT lays it
// out, graph/projected_graph.h). Uniform or weighted, with or without replacement, several hops,
// many minibatches per call. The output is what GNN loaders take without conversion: a renumber
// map (sampled vertices per minibatch, seeds first) and a CSR over those local numbers, plus COO
// arrays in the layout of cuGraph's sampler (majors, minors, edge position, hop, batch).
//
// Semantics (SPEC_DECISIONS M1):
//   - Hop h expands the vertices first reached at hop h-1 (the seeds for h = 0), each once per
//     minibatch: duplicates are merged and vertices reached earlier are not expanded again
//     (cuGraph's dedupe_sources + prior_sources_behavior EXCLUDE; PyG's NeighborLoader does the
//     same).
//   - A frontier vertex v with degree d and fanout k (k < 0: all neighbours):
//       uniform, without replacement: min(k, d) distinct CSR positions, a uniform k-subset
//                                     (Floyd's algorithm);
//       uniform, with replacement:    k independent uniform positions when d > 0;
//       weighted, without replacement: successive sampling proportional to the weights
//                                     (Efraimidis-Spirakis keys -log(u) / w, the k smallest);
//                                     positions of weight 0 are never taken;
//       weighted, with replacement:   k independent draws proportional to the weights.
//   - Randomness is counter based (temporal/counter_rng.h): the draw j of vertex v at hop h in
//     minibatch b uses H(rngSeed, b, h, v, j), so a minibatch's sample does not depend on the
//     other minibatches of the call.
//   - Local numbers per minibatch: the seeds in their order (first occurrence), then the vertices
//     first reached at hop 0 by vertex number, then those of hop 1, ... ("levels").
//   - Edges are ordered by (minibatch, major's local number, CSR position): per minibatch a CSR
//     whose rows are the sampled vertices (rows of the last level are empty).

#include <cstdint>
#include <vector>

#include <rmm/device_uvector.hpp>

#include "common/gpu.h"
#include "graph/csr.h"

namespace creekdb::ml {

struct SampleOptions {
    std::vector<int32_t> fanouts; // one per hop; negative: every neighbour
    bool replace = false;
    uint64_t rngSeed = 0;
    // Weight per CSR position (numEdges of them), finite and >= 0; null: uniform.
    const double* weights = nullptr;
};

struct SampleResult {
    int64_t numBatches = 0;
    int32_t numHops = 0;
    // Renumber map: vertex number of each local number, minibatch after minibatch.
    rmm::device_uvector<int64_t> nodes{0, gpu::stream(), gpu::memoryResource()};
    // numBatches + 1: minibatch b owns nodes[nodeOffsets[b], nodeOffsets[b + 1]).
    rmm::device_uvector<int64_t> nodeOffsets{0, gpu::stream(), gpu::memoryResource()};
    // numBatches * (numHops + 1) + 1: level l of minibatch b is
    // nodes[levelOffsets[b * (numHops + 1) + l], levelOffsets[b * (numHops + 1) + l + 1]).
    rmm::device_uvector<int64_t> levelOffsets{0, gpu::stream(), gpu::memoryResource()};
    // nodes.size() + 1: the CSR over the sampled vertices; row k (k indexes nodes) owns the edges
    // [majorOffsets[k], majorOffsets[k + 1]).
    rmm::device_uvector<int64_t> majorOffsets{0, gpu::stream(), gpu::memoryResource()};
    // Per sampled edge, in CSR order.
    rmm::device_uvector<int64_t> majorLocal{0, gpu::stream(), gpu::memoryResource()};
    rmm::device_uvector<int64_t> minorLocal{0, gpu::stream(), gpu::memoryResource()};
    rmm::device_uvector<int64_t> major{0, gpu::stream(), gpu::memoryResource()}; // vertex numbers
    rmm::device_uvector<int64_t> minor{0, gpu::stream(), gpu::memoryResource()};
    rmm::device_uvector<int64_t> position{0, gpu::stream(), gpu::memoryResource()}; // in the CSR
    rmm::device_uvector<int32_t> hop{0, gpu::stream(), gpu::memoryResource()};
    rmm::device_uvector<int32_t> batch{0, gpu::stream(), gpu::memoryResource()};

    int64_t numEdges() const { return static_cast<int64_t>(position.size()); }
};

// seeds: vertex numbers in [0, csr.numSources); seedBatch: the minibatch of each seed, in
// [0, numSeeds), or null for one minibatch. numBatches = largest batch number + 1 (empty minibatches
// allowed; the result holds an entry per number, which is why the numbers are bounded by the seeds).
// Throws RuntimeException for a seed outside the graph, a batch number out of range or a bad weight.
SampleResult sampleNeighbors(const graph::CsrView& csr, const int64_t* seeds,
    const int32_t* seedBatch, int64_t numSeeds, const SampleOptions& options);

} // namespace creekdb::ml
