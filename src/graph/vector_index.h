#pragma once

// GPU vector index (XT-30..34): brute force over every row (our own kernels, graph/own_knn.h: candidates by
// float distance, the distances returned computed in double) for any size, and the
// CAGRA graph index of the optional cuVS plug-in above a threshold when that plug-in is installed; batched
// queries; candidate filters.
//
// Distances follow Kuzu's vector extension (checked against Kuzu 0.11.3):
//   COSINE       1 - cosine similarity
//   L2           Euclidean distance
//   L2SQ         squared Euclidean distance
//   DOT_PRODUCT  the dot product itself, smallest first (Kuzu returns the K smallest products)
// Results come back nearest first.
//
// The query engine maps CREATE_VECTOR_INDEX(table, name, column, ..., metric) to
// VectorIndex::build over the column's values (one per node offset) and QUERY_VECTOR_INDEX(
// table or projected graph, name, vector(s), K) to search(); a projected graph's node predicate
// becomes the filter mask (XT-33).

#include <cstdint>
#include <memory>

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>

#include "graph/csr.h"

namespace creekdb::graph {

enum class VectorMetric : uint8_t { COSINE = 0, L2 = 1, L2SQ = 2, DOT_PRODUCT = 3 };

struct VectorIndexOptions {
    VectorMetric metric = VectorMetric::COSINE;
    // Up to this many vectors the index is exact (brute force); above it CAGRA if the cuVS plug-in is
    // installed, else exact too.
    int64_t exactThreshold = 50000;
    // CAGRA graph degrees (Kuzu's mu / ml play the same role for its HNSW).
    int64_t graphDegree = 32;
    int64_t intermediateGraphDegree = 64;
};

class VectorIndex {
public:
    // embeddings: LIST of FLOAT32 or FLOAT64, row i = node offset i. Null rows, and rows whose
    // length differs from the first non-null row's, are not indexed.
    static VectorIndex build(cudf::column_view embeddings, const VectorIndexOptions& options);
    // The same over rows that are not offsets 0..n-1: row i is node offset nodes[i] (INT64, no nulls).
    // The delta of an incremental index (rows written since the main index was built) is built this way.
    static VectorIndex build(cudf::column_view embeddings, cudf::column_view nodes,
        const VectorIndexOptions& options);

    VectorIndex(VectorIndex&&) noexcept;
    VectorIndex& operator=(VectorIndex&&) noexcept;
    ~VectorIndex();

    int64_t size() const;      // indexed vectors
    int64_t dimension() const; // vector length
    bool exact() const;        // brute force (true) or CAGRA (false)
    VectorMetric metric() const;

    // queries: LIST of FLOAT32 / FLOAT64, one query vector per row (rows may be different
    // queries q of a batch). filter: only node offsets passing are returned (XT-33). With
    // table >= 0 nodes come out as INTERNAL_IDs of that table. efSearch: CAGRA search width.
    // Columns: query INT32 (row), node INT64, distance FLOAT64; up to k rows per query, nearest
    // first. Queries of the wrong length or null produce nothing.
    std::unique_ptr<cudf::table> search(cudf::column_view queries, int64_t k,
        MaskView filter = {}, int32_t table = -1, int64_t efSearch = 200) const;

    // The general search: this index as it was built, minus the nodes of `removed` (deleted or rewritten
    // since), plus the rows of `delta` (an exact index over the rows written since); `filter` applies to
    // both. One batched GPU search per index for all query rows, merged per query by exact distance, ties
    // by node. deterministic (gpu_deterministic): CAGRA searches with one thread block per query, which
    // gives the same candidates run after run (the multi-block search races on its visited table).
    struct SearchOptions {
        MaskView filter;
        MaskView removed;
        const VectorIndex* delta = nullptr;
        int32_t table = -1;
        int64_t efSearch = 200;
        bool deterministic = false;
    };
    std::unique_ptr<cudf::table> search(cudf::column_view queries, int64_t k,
        const SearchOptions& options) const;

    struct State;

private:
    VectorIndex();
    std::unique_ptr<State> state_;
};

// XT-31: row-wise distance between two LIST<FLOAT32 / FLOAT64> columns of equal length vectors
// (Kuzu's array_cosine_similarity, array_distance, array_squared_distance, array_dot_product;
// COSINE gives the similarity here, as array_cosine_similarity does). FLOAT64, null where a
// row is null or the lengths differ.
std::unique_ptr<cudf::column> rowDistance(cudf::column_view a, cudf::column_view b,
    VectorMetric metric);

} // namespace creekdb::graph
