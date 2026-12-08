#include "temporal/tcsr.h"

#include <algorithm>

#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/fill.h>

#include <cudf/types.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include "creekdb/exception.h"
#include "temporal/detail/device.cuh"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::gridFor;
using detail::kBlock;
using detail::policy;
using detail::rawStream;

namespace detail {

namespace {
thread_local Traffic* currentTraffic = nullptr;
} // namespace

Traffic* trafficSink() {
    return currentTraffic;
}

TrafficScope::TrafficScope(Traffic* sink) : previous_(currentTraffic) {
    currentTraffic = sink;
}

TrafficScope::~TrafficScope() {
    currentTraffic = previous_;
}

int64_t exclusiveScan(const int64_t* counts, int64_t* offsets, int64_t n) {
    charge(n * 8, n * 8);
    GG_CUDA_CHECK(cudaMemsetAsync(offsets, 0, sizeof(int64_t), rawStream()));
    if (n > 0) {
        thrust::inclusive_scan(policy(), counts, counts + n, offsets + 1);
    }
    return readValue(offsets + n);
}

} // namespace detail

TemporalCsr::TemporalCsr()
    : rowPtr_(deviceVector<int64_t>(1)), nbr_(deviceVector<int32_t>(0)),
      ts_(deviceVector<int64_t>(0)), eid_(deviceVector<int64_t>(0)), w_(deviceVector<float>(0)),
      bigIndex_(deviceVector<int32_t>(0)), bucketStart_(deviceVector<int64_t>(0)),
      bucketWidth_(deviceVector<uint64_t>(0)) {
    GG_CUDA_CHECK(cudaMemsetAsync(rowPtr_.data(), 0, sizeof(int64_t), rawStream()));
}

TemporalCsr::TemporalCsr(int32_t numVertices, int64_t numEdges, bool weighted)
    : numVertices_(numVertices), weighted_(weighted),
      rowPtr_(deviceVector<int64_t>(numVertices + 1)), nbr_(deviceVector<int32_t>(numEdges)),
      ts_(deviceVector<int64_t>(numEdges)), eid_(deviceVector<int64_t>(numEdges)),
      w_(deviceVector<float>(weighted ? numEdges : 0)), bigIndex_(deviceVector<int32_t>(0)),
      bucketStart_(deviceVector<int64_t>(0)), bucketWidth_(deviceVector<uint64_t>(0)) {}

TcsrView TemporalCsr::view() const {
    TcsrView v;
    v.numVertices = numVertices_;
    v.numEdges = numEdges();
    v.rowPtr = rowPtr_.data();
    v.nbr = nbr_.data();
    v.ts = ts_.data();
    v.eid = eid_.data();
    v.w = w_.size() ? w_.data() : nullptr;
    if (bigIndex_.size() > 0) {
        v.bigIndex = bigIndex_.data();
        v.bucketStart = bucketStart_.data();
        v.bucketWidth = bucketWidth_.data();
        v.numBuckets = numBuckets_;
    }
    return v;
}

void TemporalCsr::buildBucketIndex(int64_t minDegree, int32_t buckets) {
    bigIndex_ = deviceVector<int32_t>(0);
    bucketStart_ = deviceVector<int64_t>(0);
    bucketWidth_ = deviceVector<uint64_t>(0);
    numBuckets_ = buckets;
    const int32_t n = numVertices_;
    if (n == 0 || buckets <= 0) {
        return;
    }
    const int64_t* rows = rowPtr_.data();
    auto index = deviceVector<int32_t>(n);
    int32_t* idx = index.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int32_t>(0), n,
        [=] __device__(int32_t v) { idx[v] = rows[v + 1] - rows[v] >= minDegree ? 1 : 0; });
    // Running count: a big vertex's place; the others -1.
    const int32_t big = thrust::reduce(policy(), index.begin(), index.end(), int32_t{0});
    if (big == 0) {
        return;
    }
    auto places = deviceVector<int32_t>(n);
    thrust::exclusive_scan(policy(), index.begin(), index.end(), places.begin(), int32_t{0});
    const int32_t* place = places.data();
    auto vertices = deviceVector<int32_t>(big);
    int32_t* verts = vertices.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int32_t>(0), n, [=] __device__(int32_t v) {
        if (idx[v] != 0) {
            verts[place[v]] = v;
        }
    });
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int32_t>(0), n,
        [=] __device__(int32_t v) { idx[v] = idx[v] != 0 ? place[v] : -1; });
    bucketWidth_ = deviceVector<uint64_t>(big);
    bucketStart_ = deviceVector<int64_t>(static_cast<int64_t>(big) * (buckets + 1));
    uint64_t* width = bucketWidth_.data();
    int64_t* starts = bucketStart_.data();
    const int64_t* times = ts_.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int32_t>(0), big, [=] __device__(int32_t i) {
        const int32_t v = verts[i];
        const uint64_t span = static_cast<uint64_t>(times[rows[v + 1] - 1]) - static_cast<uint64_t>(times[rows[v]]);
        width[i] = span / static_cast<uint64_t>(buckets) + 1;
    });
    const int32_t per = buckets + 1;
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), static_cast<int64_t>(big) * per,
        [=] __device__(int64_t i) {
            const int32_t b = static_cast<int32_t>(i % per);
            const int32_t v = verts[i / per];
            int64_t lo = rows[v], hi = rows[v + 1];
            if (b == per - 1) {
                starts[i] = hi;
                return;
            }
            const uint64_t target = static_cast<uint64_t>(times[lo]) + static_cast<uint64_t>(b) * width[i / per];
            while (lo < hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (static_cast<uint64_t>(times[mid]) - static_cast<uint64_t>(times[rows[v]]) <
                    target - static_cast<uint64_t>(times[rows[v]])) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            starts[i] = lo;
        });
    bigIndex_ = std::move(index);
    gpu::stream().sync();
}

size_t TemporalCsr::deviceBytes() const {
    return rowPtr_.size() * 8 + nbr_.size() * 4 + ts_.size() * 8 + eid_.size() * 8 +
           w_.size() * 4;
}

namespace {

template<typename T>
std::vector<T> toHost(const rmm::device_uvector<T>& d) {
    std::vector<T> h(d.size());
    if (!h.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(h.data(), d.data(), h.size() * sizeof(T),
            cudaMemcpyDeviceToHost, rawStream()));
    }
    gpu::stream().sync();
    return h;
}

} // namespace

std::vector<int64_t> TemporalCsr::hostRowPtr() const {
    return toHost(rowPtr_);
}
std::vector<int32_t> TemporalCsr::hostNbr() const {
    return toHost(nbr_);
}
std::vector<int64_t> TemporalCsr::hostTs() const {
    return toHost(ts_);
}
std::vector<int64_t> TemporalCsr::hostEid() const {
    return toHost(eid_);
}

namespace {

struct OutOfRange {
    const int32_t* src;
    const int32_t* dst;
    int32_t n;
    __device__ bool operator()(int64_t i) const {
        return src[i] < 0 || src[i] >= n || dst[i] < 0 || dst[i] >= n;
    }
};

// rowPtr[v] = number of sorted keys < v, v = 0..n.
void offsetsFromSortedKeys(const int32_t* sortedKeys, int64_t m, int32_t n, int64_t* rowPtr) {
    auto first = thrust::make_counting_iterator<int32_t>(0);
    thrust::lower_bound(policy(), sortedKeys, sortedKeys + m, first, first + n + 1, rowPtr);
}

// Sorts the permutation by (key, ts, eid) with stable LSD passes. eid null: positions are eids.
void sortByKeyTimeEid(rmm::device_uvector<int64_t>& perm, const int32_t* key, int32_t n,
    const int64_t* ts, const int64_t* eid) {
    if (eid) {
        detail::stableSortPass<int64_t>(eid, perm);
    }
    detail::stableSortPass<int64_t>(ts, perm);
    // Keys are validated to lie in [0, n), so their unsigned low bits sort them.
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(key), perm, 0,
        detail::bitsFor(n));
}

} // namespace

TemporalCsr buildTemporalCsr(const TemporalEdgeListView& edges, int32_t numVertices,
    PathDirection dir) {
    const int64_t m = edges.numEdges;
    if (numVertices < 0) {
        throw RuntimeException("T-CSR: negative vertex count");
    }
    if (m > 0) {
        const int64_t bad = thrust::count_if(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(m), OutOfRange{edges.src, edges.dst, numVertices});
        if (bad > 0) {
            throw RuntimeException("T-CSR: " + std::to_string(bad) +
                                   " edges have an endpoint outside [0, " +
                                   std::to_string(numVertices) + ")");
        }
    }
    const int32_t* key = dir == PathDirection::OUT ? edges.src : edges.dst;
    const int32_t* other = dir == PathDirection::OUT ? edges.dst : edges.src;
    auto perm = deviceVector<int64_t>(m);
    thrust::sequence(policy(), perm.begin(), perm.end());
    sortByKeyTimeEid(perm, key, numVertices, edges.ts, edges.eid);

    TemporalCsr csr(numVertices, 0, edges.w != nullptr);
    auto sortedKey = detail::gather(key, perm);
    offsetsFromSortedKeys(sortedKey.data(), m, numVertices, csr.rowPtr().data());
    csr.nbr() = detail::gather(other, perm);
    csr.ts() = detail::gather(edges.ts, perm);
    if (edges.w) {
        csr.w() = detail::gather(edges.w, perm);
    }
    if (edges.eid) {
        csr.eid() = detail::gather(edges.eid, perm);
    } else {
        csr.eid() = std::move(perm); // input positions are the eids
    }
    gpu::stream().sync();
    return csr;
}

TemporalGraph buildTemporalGraph(const TemporalEdgeListView& edges, int32_t numVertices) {
    TemporalGraph g;
    g.out = buildTemporalCsr(edges, numVertices, PathDirection::OUT);
    g.in = buildTemporalCsr(edges, numVertices, PathDirection::IN);
    return g;
}

namespace {

__global__ void narrowVertex(const int64_t* in, int32_t* out, int64_t n) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        const int64_t off = graph::internalIdOffset(in[i]);
        out[i] = off > INT32_MAX ? -1 : static_cast<int32_t>(off);
    }
}

template<typename From, typename To>
__global__ void convert(const From* in, To* out, int64_t n) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        out[i] = static_cast<To>(in[i]);
    }
}

rmm::device_uvector<int32_t> vertexColumn(cudf::column_view c, const char* what) {
    const int64_t n = c.size();
    auto out = deviceVector<int32_t>(n);
    if (c.null_count() > 0) {
        throw RuntimeException(std::string("T-CSR: ") + what + " has nulls");
    }
    if (n == 0) {
        return out;
    }
    if (c.type().id() == cudf::type_id::INT32) {
        GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), c.data<int32_t>(), n * 4,
            cudaMemcpyDeviceToDevice, rawStream()));
    } else if (c.type().id() == cudf::type_id::INT64) {
        narrowVertex<<<gridFor(n), kBlock, 0, rawStream()>>>(c.data<int64_t>(), out.data(), n);
        detail::checkLaunch();
    } else {
        throw RuntimeException(std::string("T-CSR: ") + what + " must be INT32 or INT64");
    }
    return out;
}

rmm::device_uvector<int64_t> timeColumn(cudf::column_view c) {
    const int64_t n = c.size();
    auto out = deviceVector<int64_t>(n);
    if (c.null_count() > 0) {
        throw RuntimeException("T-CSR: the time column has " + std::to_string(c.null_count()) +
                               " NULL value(s); rels without an event time must be dropped before the build.");
    }
    if (n == 0) {
        return out;
    }
    switch (c.type().id()) {
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
        GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), c.head<int64_t>() + c.offset(), n * 8,
            cudaMemcpyDeviceToDevice, rawStream()));
        break;
    case cudf::type_id::INT32:
    case cudf::type_id::TIMESTAMP_DAYS:
        convert<<<gridFor(n), kBlock, 0, rawStream()>>>(c.head<int32_t>() + c.offset(),
            out.data(), n);
        detail::checkLaunch();
        break;
    default:
        throw RuntimeException(
            "T-CSR: the time column must be INT64, INT32, TIMESTAMP (microseconds) or DATE");
    }
    return out;
}

} // namespace

TemporalGraph buildTemporalGraph(cudf::column_view src, cudf::column_view dst, cudf::column_view ts,
    std::optional<cudf::column_view> eid, std::optional<cudf::column_view> weight,
    int32_t numVertices) {
    const int64_t m = src.size();
    if (dst.size() != m || ts.size() != m || (eid && eid->size() != m) ||
        (weight && weight->size() != m)) {
        throw RuntimeException("T-CSR: edge columns have different lengths");
    }
    auto s = vertexColumn(src, "src");
    auto d = vertexColumn(dst, "dst");
    auto t = timeColumn(ts);
    rmm::device_uvector<int64_t> e = deviceVector<int64_t>(0);
    if (eid) {
        if (eid->type().id() != cudf::type_id::INT64 || eid->null_count() > 0) {
            throw RuntimeException("T-CSR: eid must be INT64 without nulls");
        }
        e = deviceVector<int64_t>(m);
        if (m) {
            GG_CUDA_CHECK(cudaMemcpyAsync(e.data(), eid->data<int64_t>(), m * 8,
                cudaMemcpyDeviceToDevice, rawStream()));
        }
    }
    rmm::device_uvector<float> w = deviceVector<float>(0);
    if (weight) {
        w = deviceVector<float>(m);
        if (weight->null_count() > 0) {
            throw RuntimeException("T-CSR: weight has nulls");
        }
        if (m && weight->type().id() == cudf::type_id::FLOAT32) {
            GG_CUDA_CHECK(cudaMemcpyAsync(w.data(), weight->data<float>(), m * 4,
                cudaMemcpyDeviceToDevice, rawStream()));
        } else if (m && weight->type().id() == cudf::type_id::FLOAT64) {
            convert<<<gridFor(m), kBlock, 0, rawStream()>>>(weight->data<double>(), w.data(), m);
            detail::checkLaunch();
        } else if (m) {
            throw RuntimeException("T-CSR: weight must be FLOAT or DOUBLE");
        }
    }
    TemporalEdgeListView view{s.data(), d.data(), t.data(), eid ? e.data() : nullptr,
        weight ? w.data() : nullptr, m};
    return buildTemporalGraph(view, numVertices);
}

namespace {

__global__ void csrPositions(graph::CsrView csr, const int64_t* timeByEdgeId,
    int64_t numEdgeIds, int32_t* seg, int32_t* nbr, int64_t* ts, int64_t* eid, int32_t* bad) {
    GG_TEMPORAL_GRID_STRIDE(v, csr.numSources) {
        for (int64_t i = csr.offsets[v]; i < csr.offsets[v + 1]; ++i) {
            const int64_t id = csr.edgeIds[i];
            seg[i] = static_cast<int32_t>(v);
            nbr[i] = static_cast<int32_t>(csr.indices[i]);
            eid[i] = id;
            if (id < 0 || id >= numEdgeIds) {
                atomicExch(bad, 1);
                ts[i] = 0;
            } else {
                ts[i] = timeByEdgeId[id];
            }
        }
    }
}

} // namespace

TemporalCsr fromCsr(const graph::CsrView& csr, const int64_t* timeByEdgeId,
    const float* weightByEdgeId, int64_t numEdgeIds) {
    if (csr.numSources > INT32_MAX - 1 || csr.numTargets > INT32_MAX) {
        throw RuntimeException("T-CSR: vertex numbers must fit in int32");
    }
    if (csr.numSources != csr.numTargets) {
        throw RuntimeException("T-CSR: a temporal projection needs one vertex numbering on both "
                               "sides");
    }
    const int32_t n = static_cast<int32_t>(csr.numSources);
    const int64_t m = csr.numEdges;
    auto seg = deviceVector<int32_t>(m);
    TemporalCsr out(n, m, weightByEdgeId != nullptr);
    auto bad = deviceVector<int32_t>(1);
    GG_CUDA_CHECK(cudaMemsetAsync(bad.data(), 0, sizeof(int32_t), rawStream()));
    if (n > 0) {
        csrPositions<<<gridFor(n), kBlock, 0, rawStream()>>>(csr, timeByEdgeId, numEdgeIds,
            seg.data(), out.nbr().data(), out.ts().data(), out.eid().data(), bad.data());
        detail::checkLaunch();
    }
    if (detail::readValue(bad.data())) {
        throw RuntimeException("T-CSR: an edge id lies outside the time column");
    }
    auto perm = deviceVector<int64_t>(m);
    thrust::sequence(policy(), perm.begin(), perm.end());
    sortByKeyTimeEid(perm, seg.data(), n, out.ts().data(), out.eid().data());
    out.nbr() = detail::gather(out.nbr().data(), perm);
    out.ts() = detail::gather(out.ts().data(), perm);
    out.eid() = detail::gather(out.eid().data(), perm);
    if (weightByEdgeId) {
        auto w = deviceVector<float>(m);
        thrust::transform(policy(), out.eid().begin(), out.eid().end(), w.begin(),
            [weightByEdgeId] __device__(int64_t id) { return weightByEdgeId[id]; });
        out.w() = std::move(w);
    }
    if (csr.offsets) {
        GG_CUDA_CHECK(cudaMemcpyAsync(out.rowPtr().data(), csr.offsets, (n + 1) * sizeof(int64_t),
            cudaMemcpyDeviceToDevice, rawStream()));
    } else {
        GG_CUDA_CHECK(cudaMemsetAsync(out.rowPtr().data(), 0, sizeof(int64_t), rawStream()));
    }
    gpu::stream().sync();
    return out;
}

namespace {

constexpr int ERR_MONOTONE = 2, ERR_NBR = 3, ERR_ORDER = 4;

__global__ void validateKernel(TcsrView c, unsigned long long* firstBad) {
    GG_TEMPORAL_GRID_STRIDE(v, c.numVertices) {
        const int64_t b = c.rowPtr[v], e = c.rowPtr[v + 1];
        if (b > e) {
            atomicMin(firstBad + ERR_MONOTONE, static_cast<unsigned long long>(v));
            continue;
        }
        for (int64_t i = b; i < e; ++i) {
            if (i < 0 || i >= c.numEdges) {
                atomicMin(firstBad + ERR_MONOTONE, static_cast<unsigned long long>(v));
                break;
            }
            if (c.nbr[i] < 0 || c.nbr[i] >= c.numVertices) {
                atomicMin(firstBad + ERR_NBR, static_cast<unsigned long long>(i));
            }
            if (i > b && (c.ts[i - 1] > c.ts[i] || (c.ts[i - 1] == c.ts[i] && c.eid[i - 1] >= c.eid[i]))) {
                atomicMin(firstBad + ERR_ORDER, static_cast<unsigned long long>(i));
            }
        }
    }
}

} // namespace

std::string validate(const TemporalCsr& csr) {
    const auto v = csr.view();
    const auto rowPtr = csr.hostRowPtr();
    if (rowPtr.size() != static_cast<size_t>(v.numVertices) + 1) {
        return "rowPtr has " + std::to_string(rowPtr.size()) + " entries for " +
               std::to_string(v.numVertices) + " vertices";
    }
    if (rowPtr.front() != 0) {
        return "rowPtr[0] = " + std::to_string(rowPtr.front()) + ", expected 0";
    }
    if (rowPtr.back() != v.numEdges) {
        return "rowPtr[n] = " + std::to_string(rowPtr.back()) + ", expected " +
               std::to_string(v.numEdges);
    }
    auto bad = deviceVector<unsigned long long>(5);
    thrust::fill(policy(), bad.begin(), bad.end(), ~0ull);
    if (v.numVertices > 0) {
        validateKernel<<<gridFor(v.numVertices), kBlock, 0, rawStream()>>>(v, bad.data());
        detail::checkLaunch();
    }
    std::vector<unsigned long long> h(5);
    GG_CUDA_CHECK(cudaMemcpyAsync(h.data(), bad.data(), 5 * sizeof(unsigned long long),
        cudaMemcpyDeviceToHost, rawStream()));
    gpu::stream().sync();
    if (h[ERR_MONOTONE] != ~0ull) {
        return "rowPtr decreases at vertex " + std::to_string(h[ERR_MONOTONE]);
    }
    if (h[ERR_NBR] != ~0ull) {
        return "neighbor out of range at position " + std::to_string(h[ERR_NBR]);
    }
    if (h[ERR_ORDER] != ~0ull) {
        return "(ts, eid) not strictly increasing at position " + std::to_string(h[ERR_ORDER]);
    }
    return {};
}

namespace {

__global__ void rangesKernel(TcsrView c, TimeRule rule, bool strict, const int32_t* v,
    const int64_t* tau, const int64_t* param, int64_t n, int64_t* lo, int64_t* hi) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        const TimeWindow w = timeRuleWindow(rule, strict, param ? param[i] : 0, tau[i]);
        c.range(v[i], w, lo[i], hi[i]);
    }
}

__global__ void degreeHistogramKernel(const int64_t* rowPtr, int32_t n, unsigned long long* hist) {
    GG_TEMPORAL_GRID_STRIDE(v, n) {
        const uint64_t d = static_cast<uint64_t>(rowPtr[v + 1] - rowPtr[v]) + 1;
        const int b = 63 - __clzll(static_cast<long long>(d));
        atomicAdd(hist + b, 1ull);
    }
}

} // namespace

void segmentRanges(const TcsrView& csr, TimeRule rule, bool strict, const int32_t* v,
    const int64_t* tau, const int64_t* param, int64_t n, int64_t* lo, int64_t* hi) {
    if (n <= 0) {
        return;
    }
    rangesKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(csr, rule, strict, v, tau, param, n, lo,
        hi);
    detail::checkLaunch();
}

TemporalStats computeStats(const TemporalCsr& csr, int numQuantiles) {
    TemporalStats s;
    const int64_t m = csr.numEdges();
    s.numEdges = m;
    auto hist = deviceVector<unsigned long long>(64);
    thrust::fill(policy(), hist.begin(), hist.end(), 0ull);
    if (csr.numVertices() > 0) {
        degreeHistogramKernel<<<gridFor(csr.numVertices()), kBlock, 0, rawStream()>>>(
            csr.view().rowPtr, csr.numVertices(), hist.data());
        detail::checkLaunch();
    }
    std::vector<unsigned long long> h(64);
    GG_CUDA_CHECK(cudaMemcpyAsync(h.data(), hist.data(), 64 * sizeof(unsigned long long),
        cudaMemcpyDeviceToHost, rawStream()));
    gpu::stream().sync();
    int last = 0;
    for (int b = 0; b < 64; ++b) {
        if (h[b]) {
            last = b;
        }
    }
    s.degreeHistogram.assign(h.begin(), h.begin() + last + 1);
    if (m == 0 || numQuantiles < 2) {
        return s;
    }
    auto sorted = deviceVector<int64_t>(m);
    GG_CUDA_CHECK(cudaMemcpyAsync(sorted.data(), csr.view().ts, m * 8, cudaMemcpyDeviceToDevice,
        rawStream()));
    thrust::sort(policy(), sorted.begin(), sorted.end());
    std::vector<int64_t> ranks(numQuantiles);
    for (int i = 0; i < numQuantiles; ++i) {
        ranks[i] = static_cast<int64_t>(static_cast<__int128>(i) * (m - 1) / (numQuantiles - 1));
    }
    auto dRanks = detail::toDevice(ranks.data(), ranks.size());
    auto dQ = deviceVector<int64_t>(numQuantiles);
    const int64_t* sp = sorted.data();
    thrust::transform(policy(), dRanks.begin(), dRanks.end(), dQ.begin(),
        [sp] __device__(int64_t r) { return sp[r]; });
    s.quantiles = toHost(dQ);
    s.minTime = s.quantiles.front();
    s.maxTime = s.quantiles.back();
    return s;
}

double TemporalStats::fraction(int64_t lo, int64_t hi) const {
    if (quantiles.empty() || lo > hi) {
        return 0;
    }
    const int q = static_cast<int>(quantiles.size());
    // cdf(x) ~ fraction of edges with t <= x.
    auto cdf = [&](int64_t x) -> double {
        if (x < quantiles.front()) {
            return 0;
        }
        if (x >= quantiles.back()) {
            return 1;
        }
        const int j = static_cast<int>(
                          std::upper_bound(quantiles.begin(), quantiles.end(), x) -
                          quantiles.begin()) -
                      1;
        const double span = static_cast<double>(quantiles[j + 1]) - static_cast<double>(quantiles[j]);
        const double frac = span > 0 ? (static_cast<double>(x) - quantiles[j] + 1) / span : 1;
        return std::min(1.0, (j + std::min(frac, 1.0)) / (q - 1));
    };
    const double lower = lo == INT64_MIN ? 0 : cdf(lo - 1);
    return std::max(0.0, cdf(hi) - lower);
}

} // namespace creekdb::temporal
