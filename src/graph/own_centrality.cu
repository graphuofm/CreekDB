// HITS, Katz and eigenvector centrality: power iterations on the CSC, cuGraph 26.10's update rules,
// norms and stopping tests (own_centrality.h). Sums per vertex are segmented reductions over the
// CSC rows (no atomics: the same bits every run).

#include "graph/own_centrality.h"

#include <cmath>
#include <limits>
#include <string>

#include <cub/device/device_segmented_reduce.cuh>
#include <rmm/device_buffer.hpp>
#include <thrust/extrema.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"
#include "processor/exec_context.h"

namespace creekdb::graph::own {

using namespace detail;

namespace {

// out[v] = sum over the positions of row v of x[indices[position]] (0 for an empty row): CUB's segmented
// reduction over the offsets, a fixed order per row (the same bits every run), no per-edge scratch.
struct GatherAt {
    const double* x;
    const int64_t* indices;
    __device__ double operator()(int64_t position) const { return x[indices[position]]; }
};

class RowSums {
public:
    explicit RowSums(const CsrView& g) : g_(g) {
        // Older CUB takes the number of segments as an int.
        if (g_.numSources > std::numeric_limits<int>::max()) {
            throw RuntimeException("graph algorithm: more than 2^31 - 1 vertices");
        }
        size_t bytes = 0;
        GG_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(nullptr, bytes, values(nullptr), static_cast<double*>(nullptr),
            static_cast<int>(g_.numSources), g_.offsets, g_.offsets + 1, stream().get()));
        temp_ = rmm::device_buffer(bytes, stream(), gpu::memoryResource());
    }

    void operator()(const double* x, double* out) {
        size_t bytes = temp_.size();
        GG_CUDA_CHECK(cub::DeviceSegmentedReduce::Sum(temp_.data(), bytes, values(x), out,
            static_cast<int>(g_.numSources), g_.offsets, g_.offsets + 1, stream().get()));
    }

private:
    thrust::transform_iterator<GatherAt, thrust::counting_iterator<int64_t>> values(const double* x) const {
        return thrust::make_transform_iterator(thrust::make_counting_iterator<int64_t>(0), GatherAt{x, g_.indices});
    }

    CsrView g_;
    rmm::device_buffer temp_;
};

double l1Change(const double* a, const double* b, int64_t n) {
    return thrust::transform_reduce(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t v) -> double { return fabs(a[v] - b[v]); },
        0.0, thrust::plus<double>());
}

void divideBy(double* x, int64_t n, double by) {
    thrust::transform(policy(), x, x + n, x, [by] __device__(double v) -> double { return v / by; });
}

// Divides by the largest value; as cuGraph, an error if it is not positive (a graph without edges).
void divideByMax(double* x, int64_t n) {
    const double largest = thrust::reduce(policy(), x, x + n, -std::numeric_limits<double>::infinity(), thrust::maximum<double>());
    if (!(largest > 0)) throw RuntimeException("hits: the scores have no positive norm (the graph has no edges)");
    divideBy(x, n, largest);
}

double sumOf(const double* x, int64_t n) {
    return thrust::reduce(policy(), x, x + n, 0.0, thrust::plus<double>());
}

// cuGraph 26.10 fails for maxIterations 0 (after one round) and loops without bound for a negative one (it takes
// a size_t); both are refused here.
void checkArguments(const CsrView& g, int64_t maxIterations, const char* what) {
    if (g.numSources != g.numTargets) {
        throw RuntimeException(std::string(what) + ": needs one vertex set");
    }
    if (maxIterations < 1) {
        throw RuntimeException(std::string(what) + ": the maximum number of iterations must be at least 1");
    }
}

} // namespace

void hits(const CsrView& csc, double* hubs, double* authorities, double epsilon, int64_t maxIterations) {
    checkArguments(csc, maxIterations, "hits");
    const int64_t n = csc.numSources;
    if (n == 0) return;
    // The CSR (rows = sources) for the hub sums.
    Csr csr;
    {
        auto cscRows = csrSources(csc);
        csr = buildCsr(EdgeListView{csc.indices, cscRows.data(), nullptr, csc.numEdges}, n, n);
    }
    RowSums pullAuthorities(csc);
    RowSums pullHubs(csr.view());
    auto previous = deviceVector<double>(n);
    thrust::fill(policy(), previous.begin(), previous.end(), 1.0 / static_cast<double>(n));
    for (int64_t iteration = 0;;) {
        processor::checkStatement();
        pullAuthorities(previous.data(), authorities);
        divideByMax(authorities, n);
        pullHubs(authorities, hubs);
        divideByMax(hubs, n);
        const double change = l1Change(hubs, previous.data(), n);
        ++iteration;
        // cuGraph 26.10: n * epsilon (its header says epsilon), and an error after maxIterations.
        if (change < static_cast<double>(n) * epsilon) break;
        if (iteration >= maxIterations) {
            throw RuntimeException("hits: HITS failed to converge in " + std::to_string(maxIterations) + " iterations");
        }
        GG_CUDA_CHECK(cudaMemcpyAsync(previous.data(), hubs, n * sizeof(double), cudaMemcpyDeviceToDevice,
            stream().get()));
    }
    divideBy(hubs, n, sumOf(hubs, n));
    divideBy(authorities, n, sumOf(authorities, n));
}

void katz(const CsrView& csc, double* values, double alpha, double beta, double epsilon, int64_t maxIterations) {
    checkArguments(csc, maxIterations, "katz_centrality");
    const int64_t n = csc.numSources;
    if (n == 0) return;
    RowSums pull(csc);
    auto previous = deviceVector<double>(n);
    thrust::fill(policy(), values, values + n, 0.0);
    for (int64_t iteration = 0;;) {
        processor::checkStatement();
        GG_CUDA_CHECK(cudaMemcpyAsync(previous.data(), values, n * sizeof(double), cudaMemcpyDeviceToDevice,
            stream().get()));
        pull(previous.data(), values);
        thrust::transform(policy(), values, values + n, values,
            [alpha, beta] __device__(double s) -> double { return alpha * s + beta; });
        const double change = l1Change(values, previous.data(), n);
        ++iteration;
        if (change < epsilon) break; // cuGraph 26.10: epsilon itself, not n * epsilon as its header says
        if (iteration >= maxIterations) {
            throw RuntimeException("katz_centrality: Katz centrality failed to converge in " +
                                   std::to_string(maxIterations) + " iterations");
        }
    }
}

void eigenvector(const CsrView& csc, double* values, double epsilon, int64_t maxIterations) {
    checkArguments(csc, maxIterations, "eigenvector_centrality");
    const int64_t n = csc.numSources;
    if (n == 0) return;
    RowSums pull(csc);
    auto previous = deviceVector<double>(n);
    thrust::fill(policy(), values, values + n, 1.0 / static_cast<double>(n));
    for (int64_t iteration = 0;;) {
        processor::checkStatement();
        GG_CUDA_CHECK(cudaMemcpyAsync(previous.data(), values, n * sizeof(double), cudaMemcpyDeviceToDevice,
            stream().get()));
        pull(previous.data(), values);
        const double* old = previous.data();
        thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(n),
            values, [=] __device__(int64_t v) -> double { return values[v] + old[v]; });
        const double norm = std::sqrt(thrust::transform_reduce(policy(), values, values + n,
            [] __device__(double x) -> double { return x * x; }, 0.0, thrust::plus<double>()));
        divideBy(values, n, norm);
        const double change = l1Change(values, old, n);
        ++iteration;
        if (change < static_cast<double>(n) * epsilon) break;
        if (iteration >= maxIterations) {
            throw RuntimeException("eigenvector_centrality: eigenvector centrality failed to converge in " +
                                   std::to_string(maxIterations) + " iterations");
        }
    }
}

} // namespace creekdb::graph::own
