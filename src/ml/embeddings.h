#pragma once

// ML-04: node embeddings on the GPU over a projected graph's CSR (local vertex numbers). Results
// are row-major float32 matrices, numVertices x dimension. SPEC_DECISIONS M5, M6.
//
// FastRP (Chen et al., CIKM 2019, in the form Neo4j GDS uses):
//   X0[v]  = R[v] * deg(v)^beta, R a very sparse random projection: each entry sqrt(s) * (+1 with
//            probability 1/(2s), -1 with probability 1/(2s), 0 otherwise), drawn by counter from
//            H(seed, v, j) (temporal/counter_rng.h), s = sparsity (default 3);
//   Xi     = row-L2-normalised mean of Xi-1 over the out-neighbours (weighted mean with weights;
//            a vertex without neighbours gets 0), i = 1..K;
//   E      = selfInfluence * X0 + sum_i iterationWeights[i-1] * Xi.
// Project the graph with direction := 'BOTH' for the undirected neighbourhood the paper uses.
//
// node2vec (Grover & Leskovec, KDD 2016): walksPerNode walks of walkLength steps from every vertex
// with return parameter p and in-out parameter q (our walks on the CSR, graph::own::node2vecWalks,
// weighted when `weights` is given), then skip-gram with negative sampling trained on the GPU (word2vec's update rule:
// window, negatives drawn from walk frequency^0.75, learning rate decaying linearly to 1e-4 of the
// start; lock-free updates across walks, so the result varies slightly from run to run).

#include <cstdint>
#include <functional>
#include <vector>

#include <rmm/device_uvector.hpp>

#include "graph/csr.h"

namespace creekdb::ml {

struct FastRpOptions {
    int32_t dimension = 128;
    std::vector<double> iterationWeights{0.0, 1.0, 1.0};
    double normalizationStrength = 0.0; // beta
    double selfInfluence = 0.0;
    double sparsity = 3.0;
    uint64_t rngSeed = 42;
    const double* weights = nullptr; // per CSR position; null: unweighted
};

rmm::device_uvector<float> fastRP(const graph::CsrView& csr, const FastRpOptions& options);

struct Node2VecOptions {
    int32_t dimension = 64;
    int32_t walkLength = 20;
    int32_t walksPerNode = 10;
    double p = 1.0;
    double q = 1.0;
    int32_t window = 5;
    int32_t negatives = 5;
    int32_t epochs = 1;
    double learningRate = 0.025;
    uint64_t rngSeed = 42;
    bool symmetric = false;          // the CSR holds every edge both ways
    const double* weights = nullptr; // per CSR position; null: unweighted
    // Called after every epoch (the device work of the epoch is done): throws to give the training up
    // (the statement's interrupt and timeout). Empty: never asked.
    std::function<void()> checkInterrupt;
};

// Upper bounds of what node2vec's time is proportional to. `window` has none: it is cut to the walk.
inline constexpr int32_t MAX_WALK_LENGTH = 10000;
inline constexpr int32_t MAX_WALKS_PER_NODE = 10000;
inline constexpr int32_t MAX_NEGATIVES = 1000;
inline constexpr int32_t MAX_EPOCHS = 100000;

rmm::device_uvector<float> node2vec(const graph::CsrView& csr, const Node2VecOptions& options);

// The skip-gram trainer alone: walks are numWalks rows of `width` vertex numbers, -1 after a walk
// ends. Exposed for tests.
rmm::device_uvector<float> skipGram(const int64_t* walks, int64_t numWalks, int32_t width, int64_t numVertices,
    const Node2VecOptions& options);

} // namespace creekdb::ml
