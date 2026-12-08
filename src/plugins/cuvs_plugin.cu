// libcreekdb_cuvs.so: the cuVS plug-in (plugin_api.h). Brute force (GEMM-based) and CAGRA indexes over a
// row-major float matrix that libcreekdb owns (graph/vector_index.cu prepares it: normalised for cosine on
// CAGRA, the dot product negated where needed); searches return neighbor rows only, libcreekdb computes
// the exact distances itself.

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <string>

#include <cuda_runtime_api.h>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/handle.hpp>
#include <cuda/stream_ref>
#include <rmm/device_uvector.hpp>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>

#include "creekdb/version.h"
#include "plugins/plugin_api.h"

namespace {

cudaStream_t cudaStream(creekdb_plugin_stream s) {
    return static_cast<cudaStream_t>(s);
}

// One raft handle per host thread and stream: making one reads the device's properties (1.2 ms
// measured), which a query of a few vectors would pay every time.
raft::handle_t& handleOn(creekdb_plugin_stream s) {
    thread_local std::unique_ptr<raft::handle_t> handle;
    thread_local cudaStream_t on = nullptr;
    if (!handle || on != cudaStream(s)) {
        handle = std::make_unique<raft::handle_t>(cuda::stream_ref(cudaStream(s)));
        on = cudaStream(s);
    }
    return *handle;
}

void fail(creekdb_plugin_error* error, const char* message) {
    if (error && error->message && error->capacity > 0) {
        size_t n = std::min(std::strlen(message), error->capacity - 1);
        std::memcpy(error->message, message, n);
        error->message[n] = '\0';
    }
}

template <typename F>
int guarded(creekdb_plugin_stream stream, creekdb_plugin_error* error, F&& f) {
    try {
        f();
        cudaError_t e = cudaStreamSynchronize(cudaStream(stream));
        if (e != cudaSuccess) {
            // The error's name too (cudaErrorMemoryAllocation, ...); out of memory keeps its status, so that
            // the statement is retried alone (memory governor).
            fail(error, (std::string("cuVS: ") + cudaGetErrorName(e) + ": " + cudaGetErrorString(e)).c_str());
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
        fail(error, "cuVS: unknown error");
        return CREEKDB_PLUGIN_ERROR;
    }
}

cuvs::distance::DistanceType distanceOf(int metric) {
    switch (metric) {
    case CREEKDB_VECTOR_COSINE:
        return cuvs::distance::DistanceType::CosineExpanded;
    case CREEKDB_VECTOR_INNER_PRODUCT:
        return cuvs::distance::DistanceType::InnerProduct;
    default:
        return cuvs::distance::DistanceType::L2Expanded;
    }
}

struct Index {
    int64_t n = 0;
    std::optional<cuvs::neighbors::brute_force::index<float, float>> bruteForce;
    std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>> padded;
    std::optional<cuvs::neighbors::cagra::device_padded_index<float, uint32_t>> cagra;
};

int bruteForceBuild(creekdb_plugin_stream s, const float* data, int64_t n, int64_t dim, int metric, void** out,
    creekdb_plugin_error* error) {
    *out = nullptr;
    return guarded(s, error, [&] {
        auto& handle = handleOn(s);
        auto index = std::make_unique<Index>();
        index->n = n;
        cuvs::neighbors::brute_force::index_params params;
        params.metric = distanceOf(metric);
        auto view = raft::make_device_matrix_view<const float, int64_t>(data, n, dim);
        index->bruteForce.emplace(cuvs::neighbors::brute_force::build(handle, params, view));
        handle.sync_stream();
        *out = index.release();
    });
}

int cagraBuild(creekdb_plugin_stream s, const float* data, int64_t n, int64_t dim, int metric, int64_t graphDegree,
    int64_t intermediateGraphDegree, void** out, creekdb_plugin_error* error) {
    *out = nullptr;
    return guarded(s, error, [&] {
        auto& handle = handleOn(s);
        auto index = std::make_unique<Index>();
        index->n = n;
        cuvs::neighbors::cagra::index_params params;
        params.metric = distanceOf(metric);
        params.graph_degree = static_cast<size_t>(graphDegree);
        params.intermediate_graph_degree = static_cast<size_t>(intermediateGraphDegree);
        auto view = raft::make_device_matrix_view<const float, int64_t>(data, n, dim);
        uint32_t stride = cuvs::neighbors::cagra_required_row_width<float>(static_cast<uint32_t>(dim), 16);
        // cuVS logs "The new dataset dimension (d) does not match the index dimension (0)" here: build makes
        // an index without a dataset (dimension 0) and then attaches ours. Nothing is wrong with the index.
        if (stride == static_cast<uint32_t>(dim)) {
            // Rows are already aligned: CAGRA works on the caller's matrix directly.
            auto padded = cuvs::neighbors::make_device_padded_dataset_view(handle, view);
            index->cagra.emplace(cuvs::neighbors::cagra::build(handle, params, padded));
        } else {
            index->padded = cuvs::neighbors::make_device_padded_dataset(handle, view);
            index->cagra.emplace(cuvs::neighbors::cagra::build(handle, params, index->padded->as_dataset_view()));
        }
        handle.sync_stream();
        *out = index.release();
    });
}

int search(creekdb_plugin_stream s, void* opaque, const float* queries, int64_t numQueries, int64_t dim, int64_t k,
    const uint32_t* filter, int64_t efSearch, int deterministic, int64_t* neighbors, creekdb_plugin_error* error) {
    return guarded(s, error, [&] {
        auto& index = *static_cast<Index*>(opaque);
        auto& handle = handleOn(s);
        const int64_t n = index.n;
        auto qv = raft::make_device_matrix_view<const float, int64_t>(queries, numQueries, dim);
        rmm::device_uvector<float> distances(static_cast<size_t>(numQueries * k), cuda::stream_ref(cudaStream(s)));
        auto dv = raft::make_device_matrix_view<float, int64_t>(distances.data(), numQueries, k);
        if (index.bruteForce) {
            auto nv = raft::make_device_matrix_view<int64_t, int64_t>(neighbors, numQueries, k);
            cuvs::neighbors::brute_force::search_params params;
            if (filter) {
                auto bitset = cuvs::core::bitset_view<uint32_t, int64_t>(const_cast<uint32_t*>(filter), n);
                cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> f(bitset);
                cuvs::neighbors::brute_force::search(handle, params, *index.bruteForce, qv, nv, dv, f);
            } else {
                cuvs::neighbors::brute_force::search(handle, params, *index.bruteForce, qv, nv, dv);
            }
        } else {
            rmm::device_uvector<uint32_t> ids(static_cast<size_t>(numQueries * k), cuda::stream_ref(cudaStream(s)));
            auto nv = raft::make_device_matrix_view<uint32_t, int64_t>(ids.data(), numQueries, k);
            cuvs::neighbors::cagra::search_params params;
            params.itopk_size = static_cast<size_t>(std::max<int64_t>(efSearch, k));
            if (deterministic) {
                // One thread block per query gives the same candidates run after run (the multi-block search
                // races on its visited table).
                params.algo = cuvs::neighbors::cagra::search_algo::SINGLE_CTA;
            }
            if (filter) {
                auto bitset = cuvs::core::bitset_view<uint32_t, int64_t>(const_cast<uint32_t*>(filter), n);
                cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> f(bitset);
                cuvs::neighbors::cagra::search(handle, params, *index.cagra, qv, nv, dv, f);
            } else {
                cuvs::neighbors::cagra::search(handle, params, *index.cagra, qv, nv, dv);
            }
            const uint32_t* ip = ids.data();
            thrust::transform(thrust::cuda::par_nosync.on(cudaStream(s)), ip, ip + numQueries * k, neighbors,
                [] __device__(uint32_t id) -> int64_t { return id == ~0u ? -1 : static_cast<int64_t>(id); });
        }
        handle.sync_stream();
    });
}

void destroy(void* index) {
    delete static_cast<Index*>(index);
}

const creekdb_cuvs_api api = {CREEKDB_PLUGIN_ABI, CREEKDB_VERSION, bruteForceBuild, cagraBuild, search, destroy};

} // namespace

extern "C" __attribute__((visibility("default"))) const void* creekdb_cuvs_plugin(void) {
    return &api;
}
