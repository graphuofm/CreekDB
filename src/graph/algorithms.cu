#include "graph/algorithms.h"
#include "processor/exec_context.h"

#include <cmath>
#include <limits>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/extrema.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/unique.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/transform.hpp>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"
#include "graph/detail/louvain.cuh"
#include "graph/expand.h"
#include "plugins/loader.h"

namespace creekdb::graph {

using namespace detail;

namespace {

// cuGraph runs in the plug-in libcreekdb_cugraph.so (plugins/plugin_api.h), on our CSR without a copy.
// Its requirements: one vertex set, neighbors sorted within each vertex (our builder guarantees it),
// `symmetric` only for graphs with every edge both ways, `multigraph` if parallel edges may exist.
creekdb_plugin_csr pluginCsr(const CsrView& csr, bool symmetric, bool multigraph) {
    if (csr.numSources != csr.numTargets) {
        throw RuntimeException("cuGraph needs one vertex set: the graph's source and target node counts differ");
    }
    return creekdb_plugin_csr{csr.offsets, csr.indices, csr.numSources, csr.numEdges, symmetric ? 1 : 0,
        multigraph ? 1 : 0};
}

creekdb_plugin_stream pluginStream() {
    return static_cast<creekdb_plugin_stream>(stream().get());
}

constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();

// ------------------------------------------------------------------ columns

template <typename T>
std::unique_ptr<cudf::column> makeColumn(rmm::device_uvector<T>&& v, cudf::type_id id) {
    auto size = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{id}, size, v.release(),
        rmm::device_buffer{}, 0);
}

// Column with nulls where valid[i] == 0.
template <typename T>
std::unique_ptr<cudf::column> makeNullableColumn(rmm::device_uvector<T>&& v,
    rmm::device_uvector<uint8_t>&& valid, cudf::type_id id) {
    auto validColumn = makeColumn(std::move(valid), cudf::type_id::BOOL8);
    auto [mask, nullCount] = cudf::bools_to_mask(validColumn->view(), stream(),
        gpu::memoryResource());
    auto column = makeColumn(std::move(v), id);
    if (nullCount > 0) {
        column->set_null_mask(std::move(*mask), nullCount);
    }
    return column;
}

cudf::column_view int64View(const int64_t* data, int64_t n) {
    return cudf::column_view(cudf::data_type{cudf::type_id::INT64},
        static_cast<cudf::size_type>(n), data, nullptr, 0);
}

// ------------------------------------------------------------------ projected graph

struct Prepared {
    CsrView forward;
    CsrView backward;
    std::optional<Topology> owned;
    rmm::device_uvector<int64_t> originalVertex = deviceVector<int64_t>(0); // empty: identity
    int64_t numVertices = 0;

    bool identity() const { return originalVertex.size() == 0; }
};

void checkGraph(const AlgoGraph& g) {
    if (g.forward.numSources != g.forward.numTargets ||
        g.backward.numSources != g.forward.numSources ||
        g.backward.numTargets != g.forward.numTargets ||
        g.backward.numEdges != g.forward.numEdges) {
        throw RuntimeException(
            "graph algorithm: needs the CSR and CSC of one graph over one vertex set");
    }
}

Prepared prepare(const AlgoGraph& g, Direction direction) {
    checkGraph(g);
    Prepared p;
    p.numVertices = g.forward.numSources;
    bool masked = g.vertexMask.active() || g.edgeMask.active();
    if (!masked && direction == Direction::FORWARD) {
        p.forward = g.forward;
        p.backward = g.backward;
        return p;
    }
    if (!masked && direction == Direction::BACKWARD) {
        p.forward = g.backward;
        p.backward = g.forward;
        return p;
    }
    int64_t n = g.forward.numSources;
    int64_t e = g.forward.numEdges;
    // New vertex numbers.
    auto newId = deviceVector<int64_t>(n + 1);
    int64_t kept = n;
    if (g.vertexMask.active()) {
        auto flags = deviceVector<int64_t>(n);
        MaskView vm = g.vertexMask;
        thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(n), flags.begin(),
            [=] __device__(int64_t v) -> int64_t { return vm.test(v) ? 1 : 0; });
        kept = exclusiveScanWithTotal(flags.data(), newId.data(), n);
        p.originalVertex = deviceVector<int64_t>(kept);
        auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(n), p.originalVertex.begin(),
            [=] __device__(int64_t v) -> bool { return vm.test(v); });
        (void)end;
    } else {
        thrust::sequence(policy(), newId.begin(), newId.end(), int64_t{0});
    }
    p.numVertices = kept;
    auto src = csrSources(g.forward);
    // Kept edges.
    const int64_t* s = src.data();
    CsrView f = g.forward;
    MaskView vm = g.vertexMask, em = g.edgeMask;
    auto positions = deviceVector<int64_t>(e);
    auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(e), positions.begin(),
        [=] __device__(int64_t i) -> bool {
            return em.test(f.edgeIds[i]) && vm.test(s[i]) && vm.test(f.indices[i]);
        });
    int64_t m = end - positions.begin();
    int64_t total = direction == Direction::BOTH ? 2 * m : m;
    auto s2 = deviceVector<int64_t>(total);
    auto d2 = deviceVector<int64_t>(total);
    auto id2 = deviceVector<int64_t>(total);
    {
        const int64_t* pos = positions.data();
        const int64_t* ni = newId.data();
        int64_t* so = s2.data();
        int64_t* dout = d2.data();
        int64_t* io = id2.data();
        bool reverse = direction == Direction::BACKWARD;
        bool both = direction == Direction::BOTH;
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(m), [=] __device__(int64_t i) {
                int64_t q = pos[i];
                int64_t a = ni[s[q]], b = ni[f.indices[q]];
                so[i] = reverse ? b : a;
                dout[i] = reverse ? a : b;
                io[i] = f.edgeIds[q];
                if (both) {
                    so[m + i] = b;
                    dout[m + i] = a;
                    io[m + i] = f.edgeIds[q];
                }
            });
    }
    EdgeListView edges{s2.data(), d2.data(), id2.data(), total};
    p.owned = buildTopology(edges, kept, kept);
    p.forward = p.owned->forward.view();
    p.backward = p.owned->backward.view();
    return p;
}

// Original local number of compact vertices.
rmm::device_uvector<int64_t> originalNumbers(const Prepared& p) {
    auto out = deviceVector<int64_t>(p.numVertices);
    if (p.identity()) {
        thrust::sequence(policy(), out.begin(), out.end(), int64_t{0});
    } else {
        GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), p.originalVertex.data(),
            p.numVertices * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
    }
    return out;
}

// Maps compact vertices in place to original local numbers (negative values are left alone).
void toOriginal(const Prepared& p, int64_t* values, int64_t n) {
    if (p.identity()) {
        return;
    }
    const int64_t* ov = p.originalVertex.data();
    thrust::transform(policy(), values, values + n, values,
        [=] __device__(int64_t v) -> int64_t { return v >= 0 ? ov[v] : v; });
}

// Original local number -> compact (or -1 if not in the projected graph).
int64_t toCompact(const Prepared& p, int64_t v) {
    if (p.identity()) {
        return v >= 0 && v < p.numVertices ? v : -1;
    }
    auto it = thrust::lower_bound(policy(), p.originalVertex.begin(), p.originalVertex.end(), v);
    int64_t i = it - p.originalVertex.begin();
    if (i >= p.numVertices || readValue(p.originalVertex.data() + i) != v) {
        return -1;
    }
    return i;
}

void toCompactInPlace(const Prepared& p, int64_t* values, int64_t n) {
    int64_t nv = p.numVertices;
    if (p.identity()) {
        thrust::transform(policy(), values, values + n, values,
            [=] __device__(int64_t v) -> int64_t { return v >= 0 && v < nv ? v : -1; });
        return;
    }
    const int64_t* ov = p.originalVertex.data();
    thrust::transform(policy(), values, values + n, values, [=] __device__(int64_t v) -> int64_t {
        int64_t lo = 0, hi = nv;
        while (lo < hi) {
            int64_t mid = (lo + hi) / 2;
            if (ov[mid] < v) lo = mid + 1; else hi = mid;
        }
        return lo < nv && ov[lo] == v ? lo : -1;
    });
}

// The node column (original numbers, INTERNAL_IDs with an IdSpace) followed by `values`.
std::unique_ptr<cudf::table> vertexTable(const AlgoGraph& g, const Prepared& p,
    std::vector<std::unique_ptr<cudf::column>> values) {
    auto nodes = makeColumn(originalNumbers(p), cudf::type_id::INT64);
    if (!g.vertices.tables.empty()) {
        nodes = toInternalIds(nodes->view(), g.vertices);
    }
    values.insert(values.begin(), std::move(nodes));
    return std::make_unique<cudf::table>(std::move(values));
}

// Translates a column of original local numbers to INTERNAL_IDs if the graph has an IdSpace.
std::unique_ptr<cudf::column> vertexColumn(const AlgoGraph& g, std::unique_ptr<cudf::column> c) {
    if (g.vertices.tables.empty()) {
        return c;
    }
    return toInternalIds(c->view(), g.vertices);
}

// For each element, the smallest index i with the same label (labels arbitrary int64).
rmm::device_uvector<int64_t> smallestWithSameLabel(const int64_t* labels, int64_t n) {
    auto keys = deviceVector<int64_t>(n);
    auto vals = deviceVector<int64_t>(n);
    GG_CUDA_CHECK(cudaMemcpyAsync(keys.data(), labels, n * sizeof(int64_t),
        cudaMemcpyDeviceToDevice, stream().get()));
    thrust::sequence(policy(), vals.begin(), vals.end(), int64_t{0});
    thrust::stable_sort_by_key(policy(), keys.begin(), keys.end(), vals.begin());
    auto head = deviceVector<int64_t>(n);
    const int64_t* k = keys.data();
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), head.begin(),
        [=] __device__(int64_t i) -> int64_t { return i == 0 || k[i] != k[i - 1] ? i : 0; });
    thrust::inclusive_scan(policy(), head.begin(), head.end(), head.begin(),
        [] __device__(int64_t a, int64_t b) -> int64_t { return a > b ? a : b; });
    auto out = deviceVector<int64_t>(n);
    const int64_t* v = vals.data();
    const int64_t* h = head.data();
    int64_t* o = out.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n),
        [=] __device__(int64_t i) { o[v[i]] = v[h[i]]; });
    return out;
}

// Weight of each CSR position (by edge id), 1 if the graph has no weights.
rmm::device_uvector<double> positionWeights(const CsrView& csr, const AlgoGraph& g) {
    auto w = deviceVector<double>(csr.numEdges);
    const double* weights = g.weights;
    int64_t numIds = g.numEdgeIds;
    const int64_t* ids = csr.edgeIds;
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(csr.numEdges), w.begin(),
        [=] __device__(int64_t i) -> double {
            if (weights == nullptr) return 1.0;
            int64_t e = ids[i];
            return e >= 0 && e < numIds ? weights[e] : 1.0;
        });
    return w;
}

// Undirected simple graph with summed weights (parallel edges in either direction add up),
// self-loops dropped.
struct WeightedCsr {
    Csr csr;
    rmm::device_uvector<double> weights = deviceVector<double>(0);
};

WeightedCsr undirectedWeighted(const Prepared& p, const AlgoGraph& g) {
    int64_t e = p.forward.numEdges;
    int64_t n = p.numVertices;
    // Sorted lists merge per vertex without the scratch arrays of the sort below, which take over 8 GB
    // on soc-LiveJournal1.
    if (n > 0 && p.forward.numSources == n && p.backward.numSources == n && !anyListUnsorted(p.forward) && !anyListUnsorted(p.backward)) {
        const CsrView f = p.forward, b = p.backward;
        const auto forwardWeights = positionWeights(p.forward, g);
        const auto backwardWeights = positionWeights(p.backward, g);
        const double* fw = forwardWeights.data();
        const double* bw = backwardWeights.data();
        // The walk over vertex v's neighbours: emit(neighbour, summed weight).
        const auto merge = [=] __device__(int64_t v, auto&& emit) {
            int64_t i = f.begin(v), iEnd = f.end(v), j = b.begin(v), jEnd = b.end(v);
            while (i < iEnd || j < jEnd) {
                const int64_t x = i < iEnd ? f.indices[i] : INT64_MAX;
                const int64_t y = j < jEnd ? b.indices[j] : INT64_MAX;
                const int64_t w = x < y ? x : y;
                double sum = 0;
                for (; i < iEnd && f.indices[i] == w; i++) {
                    sum += fw[i];
                }
                for (; j < jEnd && b.indices[j] == w; j++) {
                    sum += bw[j];
                }
                if (w != v) {
                    emit(w, sum);
                }
            }
        };
        auto counts = deviceVector<int64_t>(n);
        int64_t* cp = counts.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t v) {
                int64_t count = 0;
                merge(v, [&count] __device__(int64_t, double) { count++; });
                cp[v] = count;
            });
        auto prefix = deviceVector<int64_t>(n + 1);
        const int64_t total = exclusiveScanWithTotal(counts.data(), prefix.data(), n);
        WeightedCsr out;
        out.csr = Csr(n, n, total);
        out.csr.offsets() = std::move(prefix);
        thrust::sequence(policy(), out.csr.edgeIds().begin(), out.csr.edgeIds().end(), int64_t{0});
        out.weights = deviceVector<double>(total);
        const int64_t* offsets = out.csr.offsets().data();
        int64_t* indices = out.csr.indices().data();
        double* weights = out.weights.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t v) {
                int64_t at = offsets[v];
                merge(v, [&at, indices, weights] __device__(int64_t w, double sum) {
                    indices[at] = w;
                    weights[at] = sum;
                    at++;
                });
            });
        return out;
    }
    auto src = csrSources(p.forward);
    auto w = positionWeights(p.forward, g);
    auto s2 = deviceVector<int64_t>(2 * e);
    auto d2 = deviceVector<int64_t>(2 * e);
    auto w2 = deviceVector<double>(2 * e);
    {
        const int64_t* s = src.data();
        const int64_t* d = p.forward.indices;
        const double* wp = w.data();
        int64_t* so = s2.data();
        int64_t* dout = d2.data();
        double* wo = w2.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(e), [=] __device__(int64_t i) {
                so[i] = s[i];
                dout[i] = d[i];
                wo[i] = wp[i];
                so[e + i] = d[i];
                dout[e + i] = s[i];
                wo[e + i] = wp[i];
            });
    }
    // Drop self-loops.
    auto pos = deviceVector<int64_t>(2 * e);
    const int64_t* sp = s2.data();
    const int64_t* dp = d2.data();
    auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(2 * e), pos.begin(),
        [=] __device__(int64_t i) -> bool { return sp[i] != dp[i]; });
    int64_t m = end - pos.begin();
    auto s3 = deviceVector<int64_t>(m);
    auto d3 = deviceVector<int64_t>(m);
    thrust::gather(policy(), pos.begin(), pos.begin() + m, s2.begin(), s3.begin());
    thrust::gather(policy(), pos.begin(), pos.begin() + m, d2.begin(), d3.begin());
    auto sorted = buildCsr(EdgeListView{s3.data(), d3.data(), pos.data(), m}, n, n);
    // Sum weights of equal (row, column).
    auto rows = csrSources(sorted.view());
    auto sortedWeights = deviceVector<double>(m);
    thrust::gather(policy(), sorted.edgeIds().begin(), sorted.edgeIds().end(), w2.begin(),
        sortedWeights.begin());
    auto uRows = deviceVector<int64_t>(m);
    auto uCols = deviceVector<int64_t>(m);
    auto uWeights = deviceVector<double>(m);
    auto keysIn = thrust::make_zip_iterator(rows.begin(), sorted.indices().begin());
    auto keysOut = thrust::make_zip_iterator(uRows.begin(), uCols.begin());
    auto ends = thrust::reduce_by_key(policy(), keysIn, keysIn + m, sortedWeights.begin(),
        keysOut, uWeights.begin());
    int64_t k = ends.second - uWeights.begin();
    WeightedCsr out;
    out.csr = buildCsr(EdgeListView{uRows.data(), uCols.data(), nullptr, k}, n, n);
    out.weights = deviceVector<double>(k);
    thrust::gather(policy(), out.csr.edgeIds().begin(), out.csr.edgeIds().end(),
        uWeights.begin(), out.weights.begin());
    return out;
}

// Total degree (in + out, self-loops twice) per compact vertex.
rmm::device_uvector<int64_t> totalDegree(const Prepared& p) {
    auto deg = deviceVector<int64_t>(p.numVertices);
    CsrView f = p.forward, b = p.backward;
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(p.numVertices), deg.begin(),
        [=] __device__(int64_t v) -> int64_t { return f.degree(v) + b.degree(v); });
    return deg;
}

// Community labels -> 0, 1, ... by smallest vertex; vertices with zero total degree -> -1.
rmm::device_uvector<int64_t> numberCommunities(const Prepared& p, const int64_t* labels) {
    int64_t n = p.numVertices;
    auto smallest = smallestWithSameLabel(labels, n);
    auto isFirst = deviceVector<int64_t>(n);
    const int64_t* sm = smallest.data();
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), isFirst.begin(),
        [=] __device__(int64_t v) -> int64_t { return sm[v] == v ? 1 : 0; });
    auto rank = deviceVector<int64_t>(n + 1);
    exclusiveScanWithTotal(isFirst.data(), rank.data(), n);
    auto deg = totalDegree(p);
    auto out = deviceVector<int64_t>(n);
    const int64_t* r = rank.data();
    const int64_t* dg = deg.data();
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), out.begin(),
        [=] __device__(int64_t v) -> int64_t { return dg[v] == 0 ? -1 : r[sm[v]]; });
    // Renumber so that -1 vertices do not use up numbers: rank only first vertices with edges.
    auto used = deviceVector<int64_t>(n);
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), used.begin(),
        [=] __device__(int64_t v) -> int64_t { return sm[v] == v && dg[v] != 0 ? 1 : 0; });
    auto rank2 = deviceVector<int64_t>(n + 1);
    exclusiveScanWithTotal(used.data(), rank2.data(), n);
    const int64_t* r2 = rank2.data();
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), out.begin(),
        [=] __device__(int64_t v) -> int64_t { return dg[v] == 0 ? -1 : r2[sm[v]]; });
    return out;
}

std::unique_ptr<cudf::table> componentTable(const AlgoGraph& g, const Prepared& p,
    const int64_t* labels, const char*) {
    auto smallest = smallestWithSameLabel(labels, p.numVertices);
    toOriginal(p, smallest.data(), p.numVertices);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(smallest), cudf::type_id::INT64));
    return vertexTable(g, p, std::move(cols));
}

// ------------------------------------------------------------------ k-core peeling

__global__ void peelNeighbors(const int64_t* neighbors, int64_t n, const uint8_t* removed,
    int64_t* degree, int64_t k, int64_t* next, unsigned long long* nextCount) {
    GG_GRID_STRIDE(i, n) {
        int64_t u = neighbors[i];
        if (removed[u]) {
            continue;
        }
        auto old = atomicAdd(reinterpret_cast<unsigned long long*>(&degree[u]),
            static_cast<unsigned long long>(-1ll));
        if (static_cast<int64_t>(old) == k + 1) {
            next[atomicAdd(nextCount, 1ull)] = u;
        }
    }
}

// ------------------------------------------------------------------ Borůvka

__device__ __forceinline__ uint64_t orderedBits(double w) {
    uint64_t b = static_cast<uint64_t>(__double_as_longlong(w));
    return (b & 0x8000000000000000ull) ? ~b : (b | 0x8000000000000000ull);
}

} // namespace

// ================================================================== public

ProjectedGraph project(const AlgoGraph& g) {
    auto p = prepare(g, g.direction);
    ProjectedGraph out;
    out.numVertices = p.numVertices;
    if (p.owned) {
        out.topology = std::move(*p.owned);
    } else {
        // Copy the views.
        auto copy = [](const CsrView& v) {
            Csr c(v.numSources, v.numTargets, v.numEdges);
            auto s = stream().get();
            GG_CUDA_CHECK(cudaMemcpyAsync(c.offsets().data(), v.offsets,
                (v.numSources + 1) * sizeof(int64_t), cudaMemcpyDeviceToDevice, s));
            GG_CUDA_CHECK(cudaMemcpyAsync(c.indices().data(), v.indices,
                v.numEdges * sizeof(int64_t), cudaMemcpyDeviceToDevice, s));
            GG_CUDA_CHECK(cudaMemcpyAsync(c.edgeIds().data(), v.edgeIds,
                v.numEdges * sizeof(int64_t), cudaMemcpyDeviceToDevice, s));
            return c;
        };
        out.topology.forward = copy(p.forward);
        out.topology.backward = copy(p.backward);
    }
    out.originalVertex = std::move(p.originalVertex);
    return out;
}

std::unique_ptr<cudf::table> toEdgeTable(const CsrView& csr) {
    auto src = csrSources(csr);
    auto dst = deviceVector<int64_t>(csr.numEdges);
    auto ids = deviceVector<int64_t>(csr.numEdges);
    if (csr.numEdges > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(dst.data(), csr.indices, csr.numEdges * sizeof(int64_t),
            cudaMemcpyDeviceToDevice, stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(ids.data(), csr.edgeIds, csr.numEdges * sizeof(int64_t),
            cudaMemcpyDeviceToDevice, stream().get()));
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(src), cudf::type_id::INT64));
    cols.push_back(makeColumn(std::move(dst), cudf::type_id::INT64));
    cols.push_back(makeColumn(std::move(ids), cudf::type_id::INT64));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> pageRank(const AlgoGraph& g, const PageRankOptions& o) {
    auto p = prepare(g, g.direction);
    int64_t n = p.numVertices;
    double d = o.dampingFactor;
    double teleport = o.normalizeInitial ? (n > 0 ? (1.0 - d) / n : 0.0) : (1.0 - d);
    auto rank = deviceVector<double>(n);
    auto next = deviceVector<double>(n);
    thrust::fill(policy(), rank.begin(), rank.end(), o.normalizeInitial && n > 0 ? 1.0 / n : 1.0);
    // 1 / out-degree.
    auto inverse = deviceVector<double>(n);
    CsrView f = p.forward;
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), inverse.begin(),
        [=] __device__(int64_t v) -> double {
            int64_t deg = f.degree(v);
            return deg > 0 ? 1.0 / static_cast<double>(deg) : 0.0;
        });
    // Pull: for every destination v (CSC row), sum over sources u of rank(u) / outdeg(u).
    CsrView b = p.backward;
    auto rows = csrSources(b);
    auto keysOut = deviceVector<int64_t>(b.numEdges);
    auto sums = deviceVector<double>(b.numEdges);
    for (int64_t it = 1; it < o.maxIterations && n > 0; it++) {
        processor::checkStatement(); // G-5: timeout and interrupt between iterations
        const double* r = rank.data();
        const double* inv = inverse.data();
        const int64_t* in = b.indices;
        auto contributions = thrust::make_transform_iterator(
            thrust::make_counting_iterator<int64_t>(0),
            [=] __device__(int64_t pos) -> double { return r[in[pos]] * inv[in[pos]]; });
        auto ends = thrust::reduce_by_key(policy(), rows.begin(), rows.end(), contributions,
            keysOut.begin(), sums.begin());
        int64_t k = ends.first - keysOut.begin();
        thrust::fill(policy(), next.begin(), next.end(), teleport);
        double* nx = next.data();
        const int64_t* ko = keysOut.data();
        const double* sm = sums.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(k),
            [=] __device__(int64_t i) { nx[ko[i]] = teleport + d * sm[i]; });
        double change = thrust::transform_reduce(policy(),
            thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(n),
            [=] __device__(int64_t v) -> double { return fabs(nx[v] - r[v]); }, 0.0,
            thrust::plus<double>());
        std::swap(rank, next);
        if (o.iterations) { // temporal hook (TN-01)
            ++*o.iterations;
        }
        if (change < o.tolerance) {
            break;
        }
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(rank), cudf::type_id::FLOAT64));
    return vertexTable(g, p, std::move(cols));
}

std::unique_ptr<cudf::table> weaklyConnectedComponents(const AlgoGraph& g) {
    auto p = prepare(g, Direction::FORWARD);
    auto sym = buildSymmetricSimple(p.forward, p.backward);
    auto labels = deviceVector<int64_t>(p.numVertices);
    if (p.numVertices > 0) {
        const auto& api = plugins::cugraph("CALL weakly_connected_components");
        auto csr = pluginCsr(sym.view(), true, false);
        plugins::Error error;
        plugins::check(api.wcc(pluginStream(), &csr, labels.data(), error.get()), error, "weakly_connected_components");
    }
    return componentTable(g, p, labels.data(), "group_id");
}

std::unique_ptr<cudf::table> stronglyConnectedComponents(const AlgoGraph& g) {
    auto p = prepare(g, Direction::FORWARD);
    rmm::device_uvector<int64_t> labels = deviceVector<int64_t>(p.numVertices);
    if (p.numVertices > 0) {
        const auto& api = plugins::cugraph("CALL strongly_connected_components");
        auto simple = buildSimple(p.forward, false);
        auto csr = pluginCsr(simple.view(), false, false);
        plugins::Error error;
        plugins::check(api.scc(pluginStream(), &csr, labels.data(), error.get()), error, "strongly_connected_components");
    }
    return componentTable(g, p, labels.data(), "group_id");
}

std::unique_ptr<cudf::table> kCoreDecomposition(const AlgoGraph& g) {
    auto p = prepare(g, Direction::FORWARD);
    int64_t n = p.numVertices;
    auto degree = totalDegree(p);
    auto core = deviceVector<int64_t>(n);
    auto removed = deviceVector<uint8_t>(n);
    thrust::fill(policy(), removed.begin(), removed.end(), uint8_t{0});
    auto frontier = deviceVector<int64_t>(n);
    auto next = deviceVector<int64_t>(n);
    auto nextCount = deviceVector<unsigned long long>(1);
    int64_t remaining = n;
    int64_t k = 0;
    while (remaining > 0) {
        const int64_t* dg = degree.data();
        const uint8_t* rm = removed.data();
        int64_t kk = k;
        auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(n), frontier.begin(),
            [=] __device__(int64_t v) -> bool { return !rm[v] && dg[v] <= kk; });
        int64_t size = end - frontier.begin();
        if (size == 0) {
            k = thrust::transform_reduce(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(n),
                [=] __device__(int64_t v) -> int64_t { return rm[v] ? kMaxInt64 : dg[v]; },
                kMaxInt64, thrust::minimum<int64_t>());
            continue;
        }
        while (size > 0) {
            int64_t* fr = frontier.data();
            uint8_t* rmw = removed.data();
            int64_t* co = core.data();
            thrust::for_each(policy(), fr, fr + size, [=] __device__(int64_t v) {
                rmw[v] = 1;
                co[v] = kk;
            });
            remaining -= size;
            ExpandOptions eo;
            eo.direction = Direction::BOTH;
            Expander expander(p.forward, p.backward, int64View(fr, size), eo);
            GG_CUDA_CHECK(cudaMemsetAsync(nextCount.data(), 0, sizeof(unsigned long long),
                stream().get()));
            while (!expander.done()) {
                auto piece = expander.next();
                int64_t m = piece.numRows();
                if (m > 0) {
                    peelNeighbors<<<gridFor(m), kBlock, 0, stream().get()>>>(
                        piece.neighbor->view().data<int64_t>(), m, removed.data(),
                        degree.data(), k, next.data(), nextCount.data());
                    checkLaunch();
                }
            }
            size = static_cast<int64_t>(readValue(nextCount.data()));
            std::swap(frontier, next);
        }
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(core), cudf::type_id::INT64));
    return vertexTable(g, p, std::move(cols));
}

namespace {

template <bool kLeiden>
std::unique_ptr<cudf::table> community(const AlgoGraph& g, const LouvainOptions& o,
    double* modularity, uint64_t seed) {
    auto p = prepare(g, Direction::FORWARD);
    int64_t n = p.numVertices;
    auto clustering = deviceVector<int64_t>(n);
    double q = 0.0;
    auto w = undirectedWeighted(p, g);
    if constexpr (!kLeiden) {
        // Our colored GPU Louvain (detail/louvain.cuh): cuGraph's synchronous Louvain stays
        // ~3% below Kuzu's modularity on LDBC SF0.1, outside XT-15's 1%.
        auto result = detail::gpuLouvain(w.csr.view(), w.weights.data(), o.maxLevels,
            o.threshold, o.resolution, g.deterministic, o.initial);
        clustering = std::move(result.community);
        q = result.modularity;
    } else {
        // cuGraph's Louvain / Leiden read out of bounds on non-renumbered graphs with isolated
        // vertices (libcugraph 26.10, found with compute-sanitizer), so Leiden runs on the vertices
        // that have edges, renumbered 0..k-1; the others get singleton labels n + v.
        CsrView wv = w.csr.view();
        auto active = deviceVector<int64_t>(n);
        thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(n), active.begin(),
            [=] __device__(int64_t v) -> int64_t { return wv.degree(v) > 0 ? 1 : 0; });
        auto newId = deviceVector<int64_t>(n + 1);
        int64_t k = exclusiveScanWithTotal(active.data(), newId.data(), n);
        thrust::sequence(policy(), clustering.begin(), clustering.end(), n);
        if (k > 0) {
            int64_t m = wv.numEdges;
            auto rows = csrSources(wv);
            auto s2 = deviceVector<int64_t>(m);
            auto d2 = deviceVector<int64_t>(m);
            const int64_t* ni = newId.data();
            const int64_t* rp = rows.data();
            int64_t* so = s2.data();
            int64_t* dout = d2.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(m), [=] __device__(int64_t i) {
                    so[i] = ni[rp[i]];
                    dout[i] = ni[wv.indices[i]];
                });
            auto sub = buildCsr(EdgeListView{s2.data(), d2.data(), nullptr, m}, k, k);
            auto subWeights = deviceVector<double>(m);
            thrust::gather(policy(), sub.edgeIds().begin(), sub.edgeIds().end(), w.weights.begin(),
                subWeights.begin());
            auto subClustering = deviceVector<int64_t>(k);
            const auto& api = plugins::cugraph("CALL leiden");
            auto csr = pluginCsr(sub.view(), true, false);
            plugins::Error error;
            plugins::check(api.leiden(pluginStream(), &csr, subWeights.data(), subClustering.data(), o.maxLevels,
                               o.resolution, 1.0, seed, &q, error.get()),
                error, "leiden");
            const int64_t* ac = active.data();
            const int64_t* sc = subClustering.data();
            int64_t* cl = clustering.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t v) {
                    if (ac[v]) cl[v] = sc[ni[v]];
                });
        }
    }
    if (modularity) {
        *modularity = q;
    }
    auto ids = numberCommunities(p, clustering.data());
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(ids), cudf::type_id::INT64));
    return vertexTable(g, p, std::move(cols));
}

} // namespace

std::unique_ptr<cudf::table> louvain(const AlgoGraph& g, const LouvainOptions& o,
    double* modularity) {
    return community<false>(g, o, modularity, 0);
}

std::unique_ptr<cudf::table> leiden(const AlgoGraph& g, const LouvainOptions& o,
    double* modularity, uint64_t seed) {
    return community<true>(g, o, modularity, seed);
}

std::unique_ptr<cudf::table> spanningForest(const AlgoGraph& g,
    const std::optional<IdSpace>& edgeSpace, bool maximum) {
    auto p = prepare(g, Direction::FORWARD);
    int64_t n = p.numVertices;
    // Undirected edge list: every edge once, self-loops dropped.
    auto allSrc = csrSources(p.forward);
    auto allW = positionWeights(p.forward, g);
    {
        auto bad = thrust::count_if(policy(), allW.begin(), allW.end(),
            [] __device__(double x) -> bool { return isnan(x); });
        if (bad > 0) {
            throw RuntimeException("spanning forest: NaN weight");
        }
    }
    auto positions = deviceVector<int64_t>(p.forward.numEdges);
    {
        const int64_t* s = allSrc.data();
        const int64_t* d = p.forward.indices;
        auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(p.forward.numEdges), positions.begin(),
            [=] __device__(int64_t i) -> bool { return s[i] != d[i]; });
        positions.resize(end - positions.begin(), stream());
    }
    int64_t m = positions.size();
    auto comp = deviceVector<int64_t>(n);
    auto parent = deviceVector<int64_t>(n);
    auto bestKey = deviceVector<unsigned long long>(n);
    auto bestEdge = deviceVector<unsigned long long>(n);
    auto inForest = deviceVector<uint8_t>(m);
    auto changed = deviceVector<int>(1);
    thrust::sequence(policy(), comp.begin(), comp.end(), int64_t{0});
    thrust::fill(policy(), inForest.begin(), inForest.end(), uint8_t{0});
    const int64_t* pos = positions.data();
    const int64_t* s = allSrc.data();
    const int64_t* d = p.forward.indices;
    const double* w = allW.data();
    double sign = maximum ? -1.0 : 1.0;
    while (m > 0) {
        int64_t* cp = comp.data();
        int64_t* pa = parent.data();
        unsigned long long* bk = bestKey.data();
        unsigned long long* be = bestEdge.data();
        uint8_t* inf = inForest.data();
        thrust::fill(policy(), bestKey.begin(), bestKey.end(), ~0ull);
        thrust::fill(policy(), bestEdge.begin(), bestEdge.end(), ~0ull);
        auto edges = thrust::make_counting_iterator<int64_t>(0);
        thrust::for_each(policy(), edges, edges + m, [=] __device__(int64_t e) {
            int64_t q = pos[e];
            int64_t cu = cp[s[q]], cv = cp[d[q]];
            if (cu == cv) return;
            unsigned long long key = orderedBits(sign * w[q]);
            atomicMin(&bk[cu], key);
            atomicMin(&bk[cv], key);
        });
        thrust::for_each(policy(), edges, edges + m, [=] __device__(int64_t e) {
            int64_t q = pos[e];
            int64_t cu = cp[s[q]], cv = cp[d[q]];
            if (cu == cv) return;
            unsigned long long key = orderedBits(sign * w[q]);
            if (key == bk[cu]) atomicMin(&be[cu], static_cast<unsigned long long>(e));
            if (key == bk[cv]) atomicMin(&be[cv], static_cast<unsigned long long>(e));
        });
        GG_CUDA_CHECK(cudaMemsetAsync(changed.data(), 0, sizeof(int), stream().get()));
        int* ch = changed.data();
        auto vertices = thrust::make_counting_iterator<int64_t>(0);
        thrust::for_each(policy(), vertices, vertices + n, [=] __device__(int64_t c) {
            pa[c] = c;
            if (cp[c] != c || be[c] == ~0ull) return;
            int64_t e = static_cast<int64_t>(be[c]);
            int64_t q = pos[e];
            int64_t cu = cp[s[q]], cv = cp[d[q]];
            pa[c] = cu == c ? cv : cu;
            inf[e] = 1;
            *ch = 1;
        });
        if (readValue(changed.data()) == 0) {
            break;
        }
        // Break mutual choices: the smaller component stays a root.
        thrust::for_each(policy(), vertices, vertices + n, [=] __device__(int64_t c) {
            int64_t q = pa[c];
            if (q != c && pa[q] == c && c < q) pa[c] = c;
        });
        // Pointer jumping to the roots.
        while (true) {
            GG_CUDA_CHECK(cudaMemsetAsync(changed.data(), 0, sizeof(int), stream().get()));
            thrust::for_each(policy(), vertices, vertices + n, [=] __device__(int64_t c) {
                int64_t q = pa[c];
                int64_t r = pa[q];
                if (r != q) {
                    pa[c] = r;
                    *ch = 1;
                }
            });
            if (readValue(changed.data()) == 0) break;
        }
        thrust::for_each(policy(), vertices, vertices + n,
            [=] __device__(int64_t v) { cp[v] = pa[cp[v]]; });
    }
    // Forest edges.
    auto chosen = deviceVector<int64_t>(m);
    const uint8_t* infc = inForest.data();
    auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(m), chosen.begin(),
        [=] __device__(int64_t e) -> bool { return infc[e] != 0; });
    int64_t k = end - chosen.begin();
    auto tree = smallestWithSameLabel(comp.data(), n);
    auto outSrc = deviceVector<int64_t>(k);
    auto outDst = deviceVector<int64_t>(k);
    auto outEdge = deviceVector<int64_t>(k);
    auto outW = deviceVector<double>(k);
    auto outTree = deviceVector<int64_t>(k);
    {
        const int64_t* ch2 = chosen.data();
        const int64_t* tr = tree.data();
        const int64_t* ids = p.forward.edgeIds;
        int64_t *os = outSrc.data(), *od = outDst.data(), *oe = outEdge.data(),
                *ot = outTree.data();
        double* ow = outW.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(k), [=] __device__(int64_t i) {
                int64_t q = pos[ch2[i]];
                os[i] = s[q];
                od[i] = d[q];
                oe[i] = ids[q];
                ow[i] = w[q];
                ot[i] = tr[s[q]];
            });
    }
    // Sort the rows by edge id for a stable output.
    thrust::sort_by_key(policy(), outEdge.begin(), outEdge.end(),
        thrust::make_zip_iterator(outSrc.begin(), outDst.begin(), outW.begin(), outTree.begin()));
    toOriginal(p, outSrc.data(), k);
    toOriginal(p, outDst.data(), k);
    toOriginal(p, outTree.data(), k);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(vertexColumn(g, makeColumn(std::move(outSrc), cudf::type_id::INT64)));
    cols.push_back(vertexColumn(g, makeColumn(std::move(outDst), cudf::type_id::INT64)));
    auto edgeCol = makeColumn(std::move(outEdge), cudf::type_id::INT64);
    if (edgeSpace) {
        edgeCol = toInternalIds(edgeCol->view(), *edgeSpace);
    }
    cols.push_back(std::move(edgeCol));
    cols.push_back(makeColumn(std::move(outW), cudf::type_id::FLOAT64));
    cols.push_back(makeColumn(std::move(outTree), cudf::type_id::INT64));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> bfs(const AlgoGraph& g, int64_t source, int64_t depthLimit) {
    auto p = prepare(g, g.direction);
    int64_t n = p.numVertices;
    int64_t src = toCompact(p, source);
    if (src < 0) {
        throw RuntimeException("bfs: the source is not a vertex of the graph");
    }
    auto distances = deviceVector<int64_t>(n);
    auto predecessors = deviceVector<int64_t>(n);
    auto sources = deviceVector<int64_t>(1);
    writeValue(sources.data(), src);
    const auto& api = plugins::cugraph("CALL bfs");
    auto csr = pluginCsr(p.forward, false, true);
    plugins::Error error;
    plugins::check(api.bfs(pluginStream(), &csr, distances.data(), predecessors.data(), sources.data(), 1, depthLimit,
                       error.get()),
        error, "bfs");
    auto dvalid = deviceVector<uint8_t>(n);
    auto pvalid = deviceVector<uint8_t>(n);
    const int64_t* dp = distances.data();
    const int64_t* pp = predecessors.data();
    thrust::transform(policy(), dp, dp + n, dvalid.begin(),
        [] __device__(int64_t x) -> uint8_t { return x != kMaxInt64; });
    thrust::transform(policy(), pp, pp + n, pvalid.begin(),
        [] __device__(int64_t x) -> uint8_t { return x >= 0; });
    toOriginal(p, predecessors.data(), n);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeNullableColumn(std::move(distances), std::move(dvalid),
        cudf::type_id::INT64));
    cols.push_back(vertexColumn(g, makeNullableColumn(std::move(predecessors), std::move(pvalid),
        cudf::type_id::INT64)));
    return vertexTable(g, p, std::move(cols));
}

std::unique_ptr<cudf::table> sssp(const AlgoGraph& g, int64_t source) {
    auto p = prepare(g, g.direction);
    int64_t n = p.numVertices;
    int64_t src = toCompact(p, source);
    if (src < 0) {
        throw RuntimeException("sssp: the source is not a vertex of the graph");
    }
    auto w = positionWeights(p.forward, g);
    auto bad = thrust::count_if(policy(), w.begin(), w.end(),
        [] __device__(double x) -> bool { return !(x >= 0.0); });
    if (bad > 0) {
        throw RuntimeException("sssp: weights must be non-negative");
    }
    auto distances = deviceVector<double>(n);
    auto predecessors = deviceVector<int64_t>(n);
    const auto& api = plugins::cugraph("CALL sssp");
    auto csr = pluginCsr(p.forward, false, true);
    plugins::Error error;
    plugins::check(api.sssp(pluginStream(), &csr, w.data(), distances.data(), predecessors.data(), src, error.get()),
        error, "sssp");
    auto dvalid = deviceVector<uint8_t>(n);
    auto pvalid = deviceVector<uint8_t>(n);
    const double* dp = distances.data();
    const int64_t* pp = predecessors.data();
    thrust::transform(policy(), dp, dp + n, dvalid.begin(), [] __device__(double x) -> uint8_t {
        return x < std::numeric_limits<double>::max();
    });
    thrust::transform(policy(), pp, pp + n, pvalid.begin(),
        [] __device__(int64_t x) -> uint8_t { return x >= 0; });
    toOriginal(p, predecessors.data(), n);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeNullableColumn(std::move(distances), std::move(dvalid),
        cudf::type_id::FLOAT64));
    cols.push_back(vertexColumn(g, makeNullableColumn(std::move(predecessors), std::move(pvalid),
        cudf::type_id::INT64)));
    return vertexTable(g, p, std::move(cols));
}

std::unique_ptr<cudf::table> betweennessCentrality(const AlgoGraph& g, bool normalized,
    bool includeEndpoints) {
    auto p = prepare(g, g.direction);
    auto simple = buildSimple(p.forward, false);
    rmm::device_uvector<double> result = deviceVector<double>(p.numVertices);
    if (p.numVertices > 0) { // an empty graph needs no plug-in
        const auto& api = plugins::cugraph("CALL betweenness_centrality");
        auto csr = pluginCsr(simple.view(), false, false);
        plugins::Error error;
        plugins::check(api.betweenness(pluginStream(), &csr, normalized ? 1 : 0, includeEndpoints ? 1 : 0,
                           result.data(), error.get()),
            error, "betweenness_centrality");
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(result), cudf::type_id::FLOAT64));
    return vertexTable(g, p, std::move(cols));
}

std::unique_ptr<cudf::table> triangleCount(const AlgoGraph& g) {
    auto p = prepare(g, Direction::FORWARD);
    auto sym = buildSymmetricSimple(p.forward, p.backward);
    auto counts = deviceVector<int64_t>(p.numVertices);
    if (p.numVertices > 0) {
        const auto& api = plugins::cugraph("CALL triangle_count");
        auto csr = pluginCsr(sym.view(), true, false);
        plugins::Error error;
        plugins::check(api.triangle_count(pluginStream(), &csr, counts.data(), error.get()), error, "triangle_count");
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(counts), cudf::type_id::INT64));
    return vertexTable(g, p, std::move(cols));
}

namespace {

std::unique_ptr<cudf::table> similarityCompact(const AlgoGraph& g, const Prepared& p,
    const Csr& sym, rmm::device_uvector<int64_t>&& first, rmm::device_uvector<int64_t>&& second,
    Similarity kind) {
    int64_t n = first.size();
    rmm::device_uvector<double> values = deviceVector<double>(n);
    if (n > 0) {
        const auto& api = plugins::cugraph("CALL similarity");
        auto csr = pluginCsr(sym.view(), true, false);
        const int k = kind == Similarity::JACCARD ? CREEKDB_JACCARD
                      : kind == Similarity::OVERLAP ? CREEKDB_OVERLAP
                      : kind == Similarity::SORENSEN ? CREEKDB_SORENSEN
                                                     : CREEKDB_COSINE;
        plugins::Error error;
        plugins::check(api.similarity(pluginStream(), &csr, k, first.data(), second.data(), n, values.data(),
                           error.get()),
            error, "similarity");
    }
    toOriginal(p, first.data(), n);
    toOriginal(p, second.data(), n);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(vertexColumn(g, makeColumn(std::move(first), cudf::type_id::INT64)));
    cols.push_back(vertexColumn(g, makeColumn(std::move(second), cudf::type_id::INT64)));
    cols.push_back(makeColumn(std::move(values), cudf::type_id::FLOAT64));
    return std::make_unique<cudf::table>(std::move(cols));
}

} // namespace

std::unique_ptr<cudf::table> similarity(const AlgoGraph& g, cudf::column_view first,
    cudf::column_view second, Similarity kind) {
    if (first.type().id() != cudf::type_id::INT64 || second.type().id() != cudf::type_id::INT64 ||
        first.size() != second.size() || first.has_nulls() || second.has_nulls()) {
        throw RuntimeException("similarity: needs two INT64 columns of equal length, no nulls");
    }
    auto p = prepare(g, Direction::FORWARD);
    auto sym = buildSymmetricSimple(p.forward, p.backward);
    int64_t n = first.size();
    auto a = deviceVector<int64_t>(n);
    auto b = deviceVector<int64_t>(n);
    if (n > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(a.data(), first.data<int64_t>(), n * sizeof(int64_t),
            cudaMemcpyDeviceToDevice, stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(b.data(), second.data<int64_t>(), n * sizeof(int64_t),
            cudaMemcpyDeviceToDevice, stream().get()));
    }
    toCompactInPlace(p, a.data(), n);
    toCompactInPlace(p, b.data(), n);
    const int64_t* ap = a.data();
    const int64_t* bp = b.data();
    auto bad = thrust::count_if(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n),
        [=] __device__(int64_t i) -> bool { return ap[i] < 0 || bp[i] < 0; });
    if (bad > 0) {
        throw RuntimeException("similarity: a vertex is not part of the graph");
    }
    return similarityCompact(g, p, sym, std::move(a), std::move(b), kind);
}

std::unique_ptr<cudf::table> similarityAllPairs(const AlgoGraph& g, Similarity kind) {
    auto p = prepare(g, Direction::FORWARD);
    auto sym = buildSymmetricSimple(p.forward, p.backward);
    int64_t n = p.numVertices;
    CsrView sv = sym.view();
    // Pairs of neighbors (a < b) of every middle vertex: deg * (deg - 1) / 2 of them.
    auto counts = deviceVector<int64_t>(n);
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), counts.begin(),
        [=] __device__(int64_t v) -> int64_t {
            int64_t dg = sv.degree(v);
            return dg * (dg - 1) / 2;
        });
    auto prefix = deviceVector<int64_t>(n + 1);
    int64_t total = exclusiveScanWithTotal(counts.data(), prefix.data(), n);
    auto keys = deviceVector<uint64_t>(total);
    uint64_t* kp = keys.data();
    auto writer = [=] __device__(int64_t item, int64_t v, int64_t rank) {
        // rank -> (i, j), i < j, among deg neighbors: row i has deg - 1 - i pairs.
        int64_t dg = sv.degree(v);
        int64_t i = 0, r = rank;
        while (r >= dg - 1 - i) {
            r -= dg - 1 - i;
            i++;
        }
        int64_t j = i + 1 + r;
        int64_t a = sv.indices[sv.offsets[v] + i];
        int64_t b = sv.indices[sv.offsets[v] + j];
        kp[item] = static_cast<uint64_t>(a) * static_cast<uint64_t>(n) + static_cast<uint64_t>(b);
    };
    forEachSegmentItem(prefix.data(), n, 0, total, writer);
    thrust::sort(policy(), keys.begin(), keys.end());
    auto uend = thrust::unique(policy(), keys.begin(), keys.end());
    int64_t m = uend - keys.begin();
    auto first = deviceVector<int64_t>(m);
    auto second = deviceVector<int64_t>(m);
    thrust::transform(policy(), keys.begin(), keys.begin() + m, first.begin(),
        [=] __device__(uint64_t k) -> int64_t { return static_cast<int64_t>(k / n); });
    thrust::transform(policy(), keys.begin(), keys.begin() + m, second.begin(),
        [=] __device__(uint64_t k) -> int64_t { return static_cast<int64_t>(k % n); });
    return similarityCompact(g, p, sym, std::move(first), std::move(second), kind);
}

std::unique_ptr<cudf::table> hits(const AlgoGraph& g, double epsilon, int64_t maxIterations) {
    auto p = prepare(g, g.direction);
    int64_t n = p.numVertices;
    auto hubs = deviceVector<double>(n);
    auto authorities = deviceVector<double>(n);
    if (n > 0) {
        auto simple = buildSimple(p.backward, true);
        const auto& api = plugins::cugraph("CALL hits");
        auto csc = pluginCsr(simple.view(), false, false);
        plugins::Error error;
        plugins::check(api.hits(pluginStream(), &csc, hubs.data(), authorities.data(), epsilon, maxIterations,
                           error.get()),
            error, "hits");
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(hubs), cudf::type_id::FLOAT64));
    cols.push_back(makeColumn(std::move(authorities), cudf::type_id::FLOAT64));
    return vertexTable(g, p, std::move(cols));
}

std::unique_ptr<cudf::table> katzCentrality(const AlgoGraph& g, double alpha, double beta,
    double epsilon, int64_t maxIterations) {
    auto p = prepare(g, g.direction);
    int64_t n = p.numVertices;
    auto result = deviceVector<double>(n);
    if (n > 0) {
        const auto& api = plugins::cugraph("CALL katz_centrality");
        auto csc = pluginCsr(p.backward, false, true);
        plugins::Error error;
        plugins::check(api.katz(pluginStream(), &csc, result.data(), alpha, beta, epsilon, maxIterations, error.get()),
            error, "katz_centrality");
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(result), cudf::type_id::FLOAT64));
    return vertexTable(g, p, std::move(cols));
}

std::unique_ptr<cudf::table> eigenvectorCentrality(const AlgoGraph& g, double epsilon,
    int64_t maxIterations) {
    auto p = prepare(g, g.direction);
    int64_t n = p.numVertices;
    rmm::device_uvector<double> result = deviceVector<double>(n);
    if (n > 0) {
        const auto& api = plugins::cugraph("CALL eigenvector_centrality");
        auto csc = pluginCsr(p.backward, false, true);
        plugins::Error error;
        plugins::check(api.eigenvector(pluginStream(), &csc, result.data(), epsilon, maxIterations, error.get()),
            error, "eigenvector_centrality");
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(result), cudf::type_id::FLOAT64));
    return vertexTable(g, p, std::move(cols));
}

} // namespace creekdb::graph
