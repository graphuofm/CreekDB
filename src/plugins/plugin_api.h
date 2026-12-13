#ifndef CREEKDB_PLUGIN_API_H
#define CREEKDB_PLUGIN_API_H

/* Plug-ins: the parts of creekdb that need a large optional library live in their own shared library,
 * which libcreekdb loads with dlopen the first time a query needs it (src/plugins/loader.h). The base
 * install then needs only libcudf, RMM and kvikio; the plug-in and its RAPIDS library come with the
 * Python extras creekdb[graph] / creekdb[vector] or the matching conda packages.
 *
 *   libcreekdb_cugraph.so   cuGraph algorithms (WCC, SCC, Leiden, BFS, SSSP, betweenness, triangles,
 *                        similarity, HITS, Katz, eigenvector, node2vec walks)   needs libcugraph
 *   libcreekdb_cuvs.so      CAGRA for vector indexes above exactThreshold (optional;  needs libcuvs
 *                        exact search is graph/own_knn.h; brute force stays for own_knn_test)
 *
 * The interface is C: plain device pointers and sizes in, results written to buffers the caller
 * allocated (or, for an index, an opaque handle). Every call runs on the given CUDA stream and
 * allocates its temporaries from RMM's current device resource, which is libcreekdb's limited pool
 * (librmm is shared, so the plug-in sees the resource gpu::initialize set). Nothing throws across
 * the boundary: a call returns CREEKDB_PLUGIN_OK or an error code with a message in `error`.
 *
 * A plug-in exports one symbol, creekdb_<name>_plugin (type creekdb_plugin_entry), which fills the table
 * of functions. It must come from the same creekdb build: the loader compares `version` with
 * CREEKDB_VERSION and `abi` with CREEKDB_PLUGIN_ABI. Our own vertex numbers, CSR layout and masks are
 * described in graph/csr.h; a CSR here is offsets (num_vertices + 1 INT64) and indices (num_edges
 * INT64) over one vertex set, neighbors sorted within each vertex. */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CREEKDB_PLUGIN_ABI 1

enum creekdb_plugin_status { CREEKDB_PLUGIN_OK = 0, CREEKDB_PLUGIN_ERROR = 1, CREEKDB_PLUGIN_OUT_OF_MEMORY = 2 };

/* Where a failing call writes its message (NUL-terminated, truncated to capacity). */
typedef struct creekdb_plugin_error {
    char* message;
    size_t capacity;
} creekdb_plugin_error;

typedef struct creekdb_plugin_csr {
    const int64_t* offsets;
    const int64_t* indices;
    int64_t num_vertices;
    int64_t num_edges;
    int symmetric;  /* every edge is stored both ways */
    int multigraph; /* parallel edges may exist */
} creekdb_plugin_csr;

typedef void* creekdb_plugin_stream; /* a cudaStream_t */

/* ---- cuGraph (libcreekdb_cugraph.so, entry creekdb_cugraph_plugin) -------------------------------------------- */

enum creekdb_similarity { CREEKDB_JACCARD = 0, CREEKDB_OVERLAP = 1, CREEKDB_SORENSEN = 2, CREEKDB_COSINE = 3 };

typedef struct creekdb_cugraph_api {
    int abi;
    const char* version;
    /* Output buffers hold num_vertices values unless said otherwise. */
    int (*wcc)(creekdb_plugin_stream, const creekdb_plugin_csr*, int64_t* labels, creekdb_plugin_error*);
    int (*scc)(creekdb_plugin_stream, const creekdb_plugin_csr*, int64_t* labels, creekdb_plugin_error*);
    /* weights: one per edge position. */
    int (*leiden)(creekdb_plugin_stream, const creekdb_plugin_csr*, const double* weights, int64_t* clustering,
        int64_t max_levels, double resolution, double theta, uint64_t seed, double* modularity, creekdb_plugin_error*);
    /* sources: device array of num_sources vertices. Unreached: distance INT64_MAX, predecessor -1. */
    int (*bfs)(creekdb_plugin_stream, const creekdb_plugin_csr*, int64_t* distances, int64_t* predecessors,
        const int64_t* sources, int64_t num_sources, int64_t depth_limit, creekdb_plugin_error*);
    /* Unreached: distance DBL_MAX, predecessor -1. */
    int (*sssp)(creekdb_plugin_stream, const creekdb_plugin_csr*, const double* weights, double* distances,
        int64_t* predecessors, int64_t source, creekdb_plugin_error*);
    int (*betweenness)(creekdb_plugin_stream, const creekdb_plugin_csr*, int normalized, int include_endpoints,
        double* values, creekdb_plugin_error*);
    int (*triangle_count)(creekdb_plugin_stream, const creekdb_plugin_csr*, int64_t* counts, creekdb_plugin_error*);
    /* num_pairs pairs (first[i], second[i]) of a symmetric simple graph; values: num_pairs. */
    int (*similarity)(creekdb_plugin_stream, const creekdb_plugin_csr*, int kind, const int64_t* first,
        const int64_t* second, int64_t num_pairs, double* values, creekdb_plugin_error*);
    /* The next three take the CSC (rows = destinations). */
    int (*hits)(creekdb_plugin_stream, const creekdb_plugin_csr* csc, double* hubs, double* authorities, double epsilon,
        int64_t max_iterations, creekdb_plugin_error*);
    int (*katz)(creekdb_plugin_stream, const creekdb_plugin_csr* csc, double* values, double alpha, double beta,
        double epsilon, int64_t max_iterations, creekdb_plugin_error*);
    int (*eigenvector)(creekdb_plugin_stream, const creekdb_plugin_csr* csc, double* values, double epsilon,
        int64_t max_iterations, creekdb_plugin_error*);
    /* node2vec walks from num_starts start vertices; walks: num_starts * (walk_length + 1) vertices, a walk
     * that stops early padded with cuGraph's invalid vertex. weights: one per edge position or null. */
    int (*node2vec_walks)(creekdb_plugin_stream, const creekdb_plugin_csr*, const double* weights, const int64_t* starts,
        int64_t num_starts, int64_t walk_length, double p, double q, uint64_t seed, int64_t* walks,
        creekdb_plugin_error*);
} creekdb_cugraph_api;

/* ---- cuVS (libcreekdb_cuvs.so, entry creekdb_cuvs_plugin) --------------------------------------------------- */

enum creekdb_vector_metric { CREEKDB_VECTOR_L2 = 0, CREEKDB_VECTOR_COSINE = 1, CREEKDB_VECTOR_INNER_PRODUCT = 2 };

typedef struct creekdb_cuvs_api {
    int abi;
    const char* version;
    /* Exact index over n x dim row-major floats. The index refers to `data`, which must outlive it. */
    int (*brute_force_build)(creekdb_plugin_stream, const float* data, int64_t n, int64_t dim, int metric,
        void** index, creekdb_plugin_error*);
    /* CAGRA graph index; metric L2 or INNER_PRODUCT. When dim is a multiple of 4 (16-byte rows) the index
     * refers to `data`, which must outlive it; otherwise the plug-in keeps a padded copy and `data` may go. */
    int (*cagra_build)(creekdb_plugin_stream, const float* data, int64_t n, int64_t dim, int metric,
        int64_t graph_degree, int64_t intermediate_graph_degree, void** index, creekdb_plugin_error*);
    /* k nearest rows of each of num_queries query rows into neighbors (num_queries * k, -1: none).
     * filter: bitset over the n index rows (bit set: may be returned) or null. ef_search and deterministic
     * apply to CAGRA. Distances are not returned: the caller computes exact ones. */
    int (*search)(creekdb_plugin_stream, void* index, const float* queries, int64_t num_queries, int64_t dim,
        int64_t k, const uint32_t* filter, int64_t ef_search, int deterministic, int64_t* neighbors,
        creekdb_plugin_error*);
    void (*destroy)(void* index);
} creekdb_cuvs_api;

/* Both entries: return the table (static storage), or null. */
typedef const void* (*creekdb_plugin_entry)(void);

#ifdef __cplusplus
}
#endif

#endif
