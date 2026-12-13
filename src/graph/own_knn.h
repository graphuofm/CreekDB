#pragma once

// Our own brute-force k nearest neighbours on the GPU, so that vector search needs no cuVS: a tiled distance
// kernel (register-tiled like a GEMM, the metric and the filter in its epilogue) over chunks of the indexed rows,
// then per query a radix selection of the k smallest float keys, first per segment of a chunk and then, together
// with the k kept from the chunks before, over the segments' winners. Every row is scanned (no approximation),
// but the candidates are chosen by float distances: the caller (graph/vector_index.cu) computes the returned
// distances exactly, in double.
//
// The float distance of a (query, row) pair is summed over the dimensions in order 0, 1, ..., dim - 1 by every
// kernel, whatever the batch of queries or the workspace, so a query gets the same rows alone or in a batch.
//
// Metrics (the ranking of the cuVS brute force this replaced, plugins/cuvs_plugin.cu):
//   L2             smallest sum of (q_i - x_i)^2, computed directly (not |q|^2 + |x|^2 - 2 q.x, which loses
//                  near neighbours of large vectors to cancellation)
//   INNER_PRODUCT  largest inner product
//   COSINE         smallest 1 - q.x / (|q| |x|); a zero vector (query or row), and one with a NaN norm, has
//                  similarity 0, distance 1, as Kuzu's distance and the exact re-score have. In float, distances
//                  below about 6e-8 (one ulp at 1) become 0: such near-duplicates tie.
// A NaN distance ranks after every number (and +inf); rows the filter excludes are never returned. Equal float
// distances go to the lower row. Fewer than k rows pass: the remaining slots are -1. The k neighbours of a query
// come back in no particular order; the caller ranks them by exact distance.
//
// Memory: the indexed rows (and, for COSINE, their squared norms), plus a workspace of `workspaceBytes`: more
// queries or rows mean more passes, not more memory. Only a k so large that one query's minimum (about 4 segment
// lengths of 2k: some 40 bytes per k) exceeds it makes the workspace that minimum instead.

#include <cstdint>

#include <rmm/device_uvector.hpp>

namespace creekdb::graph {

enum class KnnMetric : uint8_t { L2 = 0, INNER_PRODUCT = 1, COSINE = 2 };

// Squared L2 norm of each of the n rows of a row-major n x dim matrix (COSINE needs them).
rmm::device_uvector<float> knnSquaredNorms(const float* data, int64_t n, int64_t dim);

// k nearest of the n rows of `data` (row-major n x dim) for each of numQueries row-major query rows, into
// neighbors[q * k + j] (row numbers, -1 where there is none). norms: knnSquaredNorms of the rows for COSINE,
// ignored (may be null) for the others. filter: a bitset over the n rows (bit set: may be returned) or null.
// Runs on the graph module's stream (detail::stream()), allocates from gpu::memoryResource(); does not
// synchronise. n must be below 2^31.
void bruteForceKnn(const float* data, const float* norms, int64_t n, int64_t dim, KnnMetric metric,
    const float* queries, int64_t numQueries, int64_t k, const uint32_t* filter, int64_t* neighbors,
    int64_t workspaceBytes = int64_t{128} << 20);

// How bruteForceKnn splits the work (for tests): queries per batch, rows per chunk, the segment length of the
// selection, the workspace it allocates, and the merge rounds after a full chunk.
struct KnnPlan {
    int64_t segLen = 0;
    int64_t batch = 0;
    int64_t chunk = 0;
    int64_t bytes = 0;
    int64_t rounds = 0;
};
KnnPlan knnPlan(int64_t n, int64_t numQueries, int64_t k, int64_t workspaceBytes = int64_t{128} << 20);

} // namespace creekdb::graph
