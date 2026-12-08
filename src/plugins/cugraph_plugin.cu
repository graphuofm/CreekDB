// libcreekdb_cugraph.so: the cuGraph plug-in (plugin_api.h). Zero-copy hand-off of our CSR to libcugraph
// 26.10: a CSR of int64 offsets and indices *is* a single-GPU graph_view_t<int64, int64, transposed,
// false>, no copy, no renumbering. store_transposed = false is built from a CSR (major = source), true
// from a CSC (major = destination: HITS, Katz, eigenvector). The graph-side preparation (masks,
// renumbering, symmetrising) stays in libcreekdb (graph/algorithms.cu); only the cuGraph calls are here.

#include <algorithm>
#include <cstring>
#include <new>
#include <optional>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include <cugraph/algorithms.hpp>
#include <cugraph/edge_property.hpp>
#include <cugraph/graph_view.hpp>
#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/random/rng_state.hpp>
#include <cuda/stream_ref>

#include "creekdb/version.h"
#include "plugins/plugin_api.h"

namespace {

template <bool transposed>
using View = cugraph::graph_view_t<int64_t, int64_t, transposed, false>;
template <typename T>
using EdgeValues = cugraph::edge_property_view_t<int64_t, T const*>;

cudaStream_t cudaStream(creekdb_plugin_stream s) {
    return static_cast<cudaStream_t>(s);
}

raft::handle_t handleOn(creekdb_plugin_stream s) {
    return raft::handle_t(cuda::stream_ref(cudaStream(s)));
}

template <bool transposed>
View<transposed> viewOf(const creekdb_plugin_csr* csr) {
    cugraph::graph_view_meta_t<int64_t, int64_t, transposed, false> meta;
    meta.number_of_vertices = csr->num_vertices;
    meta.number_of_edges = csr->num_edges;
    meta.properties = cugraph::graph_properties_t{csr->symmetric != 0, csr->multigraph != 0};
    return View<transposed>(
        raft::device_span<int64_t const>(csr->offsets, static_cast<size_t>(csr->num_vertices + 1)),
        raft::device_span<int64_t const>(csr->indices, static_cast<size_t>(csr->num_edges)), meta);
}

template <typename T>
EdgeValues<T> edgeValues(const creekdb_plugin_csr* csr, const T* values) {
    return EdgeValues<T>(std::vector<T const*>{values}, std::vector<int64_t>{csr->num_edges});
}

void fail(creekdb_plugin_error* error, const char* message) {
    if (error && error->message && error->capacity > 0) {
        size_t n = std::min(std::strlen(message), error->capacity - 1);
        std::memcpy(error->message, message, n);
        error->message[n] = '\0';
    }
}

// Runs f; exceptions become a status and a message. Waits for the stream so that the caller sees the
// results (and so that the cuGraph temporaries freed here are no longer in use).
template <typename F>
int guarded(creekdb_plugin_stream stream, creekdb_plugin_error* error, F&& f) {
    try {
        f();
        cudaError_t e = cudaStreamSynchronize(cudaStream(stream));
        if (e != cudaSuccess) {
            // The error's name too (cudaErrorMemoryAllocation, ...); out of memory keeps its status, so that
            // the statement is retried alone (memory governor).
            fail(error, (std::string("cuGraph: ") + cudaGetErrorName(e) + ": " + cudaGetErrorString(e)).c_str());
            return e == cudaErrorMemoryAllocation ? CREEKDB_PLUGIN_OUT_OF_MEMORY : CREEKDB_PLUGIN_ERROR;
        }
        return CREEKDB_PLUGIN_OK;
    } catch (const std::bad_alloc& e) {
        fail(error, e.what());
        return CREEKDB_PLUGIN_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        fail(error, e.what());
        // A failed allocation inside a thrust algorithm arrives as a CUDA error, not std::bad_alloc.
        return std::strstr(e.what(), "cudaErrorMemoryAllocation") != nullptr ? CREEKDB_PLUGIN_OUT_OF_MEMORY
                                                                             : CREEKDB_PLUGIN_ERROR;
    } catch (...) {
        fail(error, "cuGraph: unknown error");
        return CREEKDB_PLUGIN_ERROR;
    }
}

template <typename T>
void copyOut(T* to, const T* from, size_t n, creekdb_plugin_stream s) {
    if (n == 0) return;
    cudaError_t e = cudaMemcpyAsync(to, from, n * sizeof(T), cudaMemcpyDeviceToDevice, cudaStream(s));
    if (e != cudaSuccess) throw std::runtime_error(std::string("cuGraph: copy failed: ") + cudaGetErrorString(e));
}

int wcc(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, int64_t* labels, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        cugraph::weakly_connected_components(handle, viewOf<false>(csr), labels);
    });
}

int scc(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, int64_t* labels, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        auto result = cugraph::strongly_connected_components(handle, viewOf<false>(csr));
        copyOut(labels, result.data(), static_cast<size_t>(csr->num_vertices), s);
        handle.sync_stream();
    });
}

int leiden(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, const double* weights, int64_t* clustering,
    int64_t maxLevels, double resolution, double theta, uint64_t seed, double* modularity,
    creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        raft::random::RngState rng(seed);
        auto result = cugraph::leiden<int64_t, int64_t, double, false>(handle, rng, viewOf<false>(csr),
            edgeValues<double>(csr, weights), clustering, static_cast<size_t>(maxLevels), resolution, theta);
        if (modularity) *modularity = result.second;
    });
}

int bfs(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, int64_t* distances, int64_t* predecessors,
    const int64_t* sources, int64_t numSources, int64_t depthLimit, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        cugraph::bfs(handle, viewOf<false>(csr), distances, predecessors, sources, static_cast<size_t>(numSources),
            false, depthLimit);
    });
}

int sssp(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, const double* weights, double* distances,
    int64_t* predecessors, int64_t source, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        cugraph::sssp(handle, viewOf<false>(csr), edgeValues<double>(csr, weights), distances, predecessors, source);
    });
}

int betweenness(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, int normalized, int includeEndpoints,
    double* values, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        auto result = cugraph::betweenness_centrality<int64_t, int64_t, double, false>(handle, viewOf<false>(csr),
            std::nullopt, std::nullopt, normalized != 0, includeEndpoints != 0);
        copyOut(values, result.data(), static_cast<size_t>(csr->num_vertices), s);
        handle.sync_stream();
    });
}

int triangleCount(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, int64_t* counts, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        cugraph::triangle_count<int64_t, int64_t, false>(handle, viewOf<false>(csr), std::nullopt,
            raft::device_span<int64_t>(counts, static_cast<size_t>(csr->num_vertices)));
    });
}

int similarity(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, int kind, const int64_t* first,
    const int64_t* second, int64_t numPairs, double* values, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        auto view = viewOf<false>(csr);
        auto pairs = std::make_tuple(raft::device_span<int64_t const>(first, static_cast<size_t>(numPairs)),
            raft::device_span<int64_t const>(second, static_cast<size_t>(numPairs)));
        std::optional<rmm::device_uvector<double>> result;
        switch (kind) {
        case CREEKDB_JACCARD:
            result.emplace(cugraph::jaccard_coefficients<int64_t, int64_t, double, false>(handle, view, std::nullopt, pairs));
            break;
        case CREEKDB_OVERLAP:
            result.emplace(cugraph::overlap_coefficients<int64_t, int64_t, double, false>(handle, view, std::nullopt, pairs));
            break;
        case CREEKDB_SORENSEN:
            result.emplace(cugraph::sorensen_coefficients<int64_t, int64_t, double, false>(handle, view, std::nullopt, pairs));
            break;
        case CREEKDB_COSINE:
            result.emplace(cugraph::cosine_similarity_coefficients<int64_t, int64_t, double, false>(handle, view,
                std::nullopt, pairs));
            break;
        default:
            throw std::runtime_error("cuGraph: unknown similarity");
        }
        copyOut(values, result->data(), static_cast<size_t>(numPairs), s);
        handle.sync_stream();
    });
}

int hits(creekdb_plugin_stream s, const creekdb_plugin_csr* csc, double* hubs, double* authorities, double epsilon,
    int64_t maxIterations, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        cugraph::hits<int64_t, int64_t, double, false>(handle, viewOf<true>(csc), hubs, authorities, epsilon,
            static_cast<size_t>(maxIterations), false, true, false);
    });
}

int katz(creekdb_plugin_stream s, const creekdb_plugin_csr* csc, double* values, double alpha, double beta,
    double epsilon, int64_t maxIterations, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        cugraph::katz_centrality<int64_t, int64_t, double, double, false>(handle, viewOf<true>(csc), std::nullopt,
            nullptr, values, alpha, beta, epsilon, static_cast<size_t>(maxIterations), false, false, false);
    });
}

int eigenvector(creekdb_plugin_stream s, const creekdb_plugin_csr* csc, double* values, double epsilon,
    int64_t maxIterations, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        auto result = cugraph::eigenvector_centrality<int64_t, int64_t, double, false>(handle, viewOf<true>(csc),
            std::nullopt, std::nullopt, epsilon, static_cast<size_t>(maxIterations));
        copyOut(values, result.data(), static_cast<size_t>(csc->num_vertices), s);
        handle.sync_stream();
    });
}

int node2vecWalks(creekdb_plugin_stream s, const creekdb_plugin_csr* csr, const double* weights, const int64_t* starts,
    int64_t numStarts, int64_t walkLength, double p, double q, uint64_t seed, int64_t* walks,
    creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto handle = handleOn(s);
        raft::random::RngState rng(seed);
        std::optional<EdgeValues<double>> w;
        if (weights) w = edgeValues<double>(csr, weights);
        auto walked = cugraph::node2vec_random_walks<int64_t, int64_t, double, false>(handle, rng, viewOf<false>(csr),
            w, raft::device_span<int64_t const>(starts, static_cast<size_t>(numStarts)),
            static_cast<size_t>(walkLength), p, q);
        auto& vertices = std::get<0>(walked);
        const size_t expected = static_cast<size_t>(numStarts) * static_cast<size_t>(walkLength + 1);
        if (vertices.size() != expected) {
            throw std::runtime_error("cuGraph: node2vec returned " + std::to_string(vertices.size()) +
                                     " walk vertices, expected " + std::to_string(expected));
        }
        copyOut(walks, vertices.data(), expected, s);
        handle.sync_stream();
    });
}

const creekdb_cugraph_api api = {CREEKDB_PLUGIN_ABI, CREEKDB_VERSION, wcc, scc, leiden, bfs, sssp, betweenness,
    triangleCount, similarity, hits, katz, eigenvector, node2vecWalks};

} // namespace

extern "C" __attribute__((visibility("default"))) const void* creekdb_cugraph_plugin(void) {
    return &api;
}
