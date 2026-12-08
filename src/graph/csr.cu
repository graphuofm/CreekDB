#include "graph/csr.h"

#include <algorithm>
#include <string>
#include <vector>

#include <rmm/device_scalar.hpp>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/for_each.h>
#include <thrust/merge.h>
#include <thrust/tuple.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>

#include <cudf/types.hpp>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"

namespace creekdb::graph {

using detail::deviceVector;
using detail::policy;

Csr::Csr()
    : offsets_(deviceVector<int64_t>(1)), indices_(deviceVector<int64_t>(0)),
      edgeIds_(deviceVector<int64_t>(0)) {
    GG_CUDA_CHECK(
        cudaMemsetAsync(offsets_.data(), 0, sizeof(int64_t), detail::stream().get()));
}

Csr::Csr(int64_t numSources, int64_t numTargets, int64_t numEdges)
    : numSources_(numSources), numTargets_(numTargets),
      offsets_(deviceVector<int64_t>(numSources + 1)), indices_(deviceVector<int64_t>(numEdges)),
      edgeIds_(deviceVector<int64_t>(numEdges)) {}

Csr::Csr(int64_t numSources, int64_t numTargets, int64_t numEdges, rmm::device_async_resource_ref memory)
    : numSources_(numSources), numTargets_(numTargets),
      offsets_(static_cast<size_t>(numSources + 1), detail::stream(), memory),
      indices_(static_cast<size_t>(numEdges), detail::stream(), memory),
      edgeIds_(static_cast<size_t>(numEdges), detail::stream(), memory) {}

void setMaskAt(cudf::mutable_column_view mask, cudf::column_view positions) {
    auto* values = mask.data<uint8_t>();
    const auto* at = positions.data<int64_t>();
    thrust::for_each_n(detail::policy(), thrust::counting_iterator<cudf::size_type>(0), positions.size(),
        [=] __device__(cudf::size_type i) { values[at[i]] = 1; });
}

MaskView maskView(cudf::column_view boolColumn) {
    if (boolColumn.type().id() != cudf::type_id::BOOL8) {
        throw RuntimeException("maskView: column must be BOOL8");
    }
    MaskView m;
    m.values = boolColumn.data<uint8_t>();
    m.nulls = boolColumn.nullable() ? boolColumn.null_mask() : nullptr;
    m.size = boolColumn.size();
    if (boolColumn.offset() != 0 && m.nulls != nullptr) {
        throw RuntimeException("maskView: sliced nullable columns are not supported");
    }
    if (m.values == nullptr) {
        // An empty column: an active mask that rejects everything.
        static const uint8_t none = 0;
        m.values = &none;
        m.size = 0;
    }
    return m;
}

CsrView Csr::view() const {
    CsrView v;
    v.numSources = numSources_;
    v.numTargets = numTargets_;
    v.numEdges = numEdges();
    v.offsets = offsets_.data();
    v.indices = indices_.data();
    v.edgeIds = edgeIds_.data();
    return v;
}

size_t Csr::deviceBytes() const {
    return (offsets_.size() + indices_.size() + edgeIds_.size()) * sizeof(int64_t);
}

namespace {

__global__ void gatherMaskedKeys(const int64_t* keys, const int64_t* perm, uint64_t* out,
    int64_t n) {
    GG_GRID_STRIDE(i, n) {
        out[i] = static_cast<uint64_t>(keys[perm[i]] & kIdOffsetMask);
    }
}

__global__ void gatherKeys(const int64_t* keys, const int64_t* perm, uint64_t* out, int64_t n) {
    GG_GRID_STRIDE(i, n) {
        out[i] = static_cast<uint64_t>(keys[perm[i]]);
    }
}

__global__ void gatherIndicesAndIds(const int64_t* dstKeys, const int64_t* ids,
    const int64_t* perm, int64_t* indices, int64_t* edgeIds, int64_t n) {
    GG_GRID_STRIDE(i, n) {
        int64_t p = perm[i];
        indices[i] = dstKeys[p] & kIdOffsetMask;
        edgeIds[i] = ids ? ids[p] : p;
    }
}

// Keeps the first of each run of equal (src, dst) in sorted order.
__global__ void markFirstOfRun(const uint64_t* sortedSrc, const int64_t* dstKeys,
    const int64_t* perm, uint8_t* keep, int64_t n) {
    GG_GRID_STRIDE(i, n) {
        bool first = i == 0 || sortedSrc[i] != sortedSrc[i - 1] ||
                     (dstKeys[perm[i]] & kIdOffsetMask) != (dstKeys[perm[i - 1]] & kIdOffsetMask);
        keep[i] = first ? 1 : 0;
    }
}

// Core builder: keys are offsets (or internal IDs, masked to the low 48 bits); ids may be null
// (edge i has id i). If dropSelfLoops, edges with src == dst are skipped; if dedupe, of all edges
// with the same (src, dst) only the one with the smallest id is kept. `idBits`: the input is not in id order, so
// parallel edges are sorted by id too, ids below 2^idBits.
Csr buildFromArrays(const int64_t* srcKeys, const int64_t* dstKeys, const int64_t* ids,
    int64_t numEdges, int64_t numSources, int64_t numTargets, bool dropSelfLoops, bool dedupe, int idBits = 0) {
    if (numSources < 0 || numTargets < 0 || numEdges < 0) {
        throw RuntimeException("buildCsr: negative size");
    }
    if (numEdges > 0) {
        auto counting = thrust::make_counting_iterator<int64_t>(0);
        int64_t bad = thrust::count_if(policy(), counting, counting + numEdges,
            [srcKeys, dstKeys, numSources, numTargets] __device__(int64_t i) -> bool {
                int64_t s = srcKeys[i] & kIdOffsetMask;
                int64_t d = dstKeys[i] & kIdOffsetMask;
                return s >= numSources || d >= numTargets;
            });
        if (bad > 0) {
            throw RuntimeException("buildCsr: " + std::to_string(bad) +
                                   " edge endpoints out of range");
        }
    }

    // perm = positions of the edges taking part, in input order.
    auto perm = deviceVector<int64_t>(numEdges);
    thrust::sequence(policy(), perm.begin(), perm.end(), int64_t{0});
    int64_t n = numEdges;
    if (dropSelfLoops && n > 0) {
        auto kept = deviceVector<int64_t>(n);
        auto end = thrust::copy_if(policy(), perm.begin(), perm.end(), kept.begin(),
            [srcKeys, dstKeys] __device__(int64_t i) -> bool {
                return (srcKeys[i] & kIdOffsetMask) != (dstKeys[i] & kIdOffsetMask);
            });
        n = end - kept.begin();
        perm = std::move(kept);
    }

    auto keys = deviceVector<uint64_t>(n);
    auto keysAlt = deviceVector<uint64_t>(n);
    auto permAlt = deviceVector<int64_t>(n);
    auto grid = detail::gridFor(n);
    // Least significant key first: (id), dst, src. Each pass is stable.
    if ((dedupe || idBits > 0) && ids && n > 1) {
        gatherKeys<<<grid, detail::kBlock, 0, detail::stream().get()>>>(ids, perm.data(),
            keys.data(), n);
        detail::checkLaunch();
        detail::stableSortPairs(keys, keysAlt, perm, permAlt, n, idBits > 0 ? idBits : 64);
    }
    if (n > 1) {
        gatherMaskedKeys<<<grid, detail::kBlock, 0, detail::stream().get()>>>(dstKeys,
            perm.data(), keys.data(), n);
        detail::checkLaunch();
        detail::stableSortPairs(keys, keysAlt, perm, permAlt, n, detail::bitsFor(numTargets));
    }
    if (n > 0) {
        gatherMaskedKeys<<<grid, detail::kBlock, 0, detail::stream().get()>>>(srcKeys,
            perm.data(), keys.data(), n);
        detail::checkLaunch();
        if (n > 1) {
            detail::stableSortPairs(keys, keysAlt, perm, permAlt, n,
                detail::bitsFor(numSources));
        }
    }
    if (dedupe && n > 1) {
        auto keep = deviceVector<uint8_t>(n);
        markFirstOfRun<<<grid, detail::kBlock, 0, detail::stream().get()>>>(keys.data(),
            dstKeys, perm.data(), keep.data(), n);
        detail::checkLaunch();
        auto zipped = thrust::make_zip_iterator(keys.begin(), perm.begin());
        auto zippedOut = thrust::make_zip_iterator(keysAlt.begin(), permAlt.begin());
        auto end = thrust::copy_if(policy(), zipped, zipped + n, keep.begin(), zippedOut,
            [] __device__(uint8_t k) -> bool { return k != 0; });
        n = end - zippedOut;
        std::swap(keys, keysAlt);
        std::swap(perm, permAlt);
    }

    Csr csr(numSources, numTargets, n);
    if (n > 0) {
        gatherIndicesAndIds<<<detail::gridFor(n), detail::kBlock, 0,
            detail::stream().get()>>>(dstKeys, ids, perm.data(), csr.indices().data(),
            csr.edgeIds().data(), n);
        detail::checkLaunch();
    }
    // offsets[v] = first position whose source is >= v.
    auto vertices = thrust::make_counting_iterator<uint64_t>(0);
    thrust::lower_bound(policy(), keys.begin(), keys.begin() + n, vertices,
        vertices + numSources + 1, csr.offsets().begin());
    return csr;
}

void checkColumn(cudf::column_view column, const char* what) {
    if (column.type().id() != cudf::type_id::INT64) {
        throw RuntimeException(std::string("buildCsr: ") + what + " must be INT64");
    }
    if (column.has_nulls()) {
        throw RuntimeException(std::string("buildCsr: ") + what + " has nulls");
    }
}

// Source vertex of every CSR position.
__global__ void scatterRowStarts(const int64_t* offsets, int64_t numSources, int64_t* rows) {
    GG_GRID_STRIDE(v, numSources) {
        if (offsets[v + 1] > offsets[v]) {
            rows[offsets[v]] = v;
        }
    }
}

rmm::device_uvector<int64_t> positionSources(const CsrView& csr) {
    auto rows = deviceVector<int64_t>(csr.numEdges);
    if (csr.numEdges == 0) {
        return rows;
    }
    GG_CUDA_CHECK(cudaMemsetAsync(rows.data(), 0, rows.size() * sizeof(int64_t),
        detail::stream().get()));
    scatterRowStarts<<<detail::gridFor(csr.numSources), detail::kBlock, 0,
        detail::stream().get()>>>(csr.offsets, csr.numSources, rows.data());
    detail::checkLaunch();
    thrust::inclusive_scan(policy(), rows.begin(), rows.end(), rows.begin(),
        [] __device__(int64_t a, int64_t b) -> int64_t { return a > b ? a : b; });
    return rows;
}

} // namespace

Csr buildCsr(const EdgeListView& edges, int64_t numSources, int64_t numTargets, bool reverse) {
    const int64_t* keys = reverse ? edges.dst : edges.src;
    const int64_t* values = reverse ? edges.src : edges.dst;
    return buildFromArrays(keys, values, edges.edgeIds, edges.numEdges, numSources, numTargets,
        false, false);
}

Csr buildCsr(cudf::column_view src, cudf::column_view dst,
    std::optional<cudf::column_view> edgeIds, int64_t numSources, int64_t numTargets,
    bool reverse) {
    checkColumn(src, "src");
    checkColumn(dst, "dst");
    if (src.size() != dst.size()) {
        throw RuntimeException("buildCsr: src and dst differ in length");
    }
    EdgeListView edges;
    edges.src = src.data<int64_t>();
    edges.dst = dst.data<int64_t>();
    edges.numEdges = src.size();
    if (edgeIds) {
        checkColumn(*edgeIds, "edgeIds");
        if (edgeIds->size() != src.size()) {
            throw RuntimeException("buildCsr: edgeIds differs in length");
        }
        edges.edgeIds = edgeIds->data<int64_t>();
    }
    return buildCsr(edges, numSources, numTargets, reverse);
}

Topology buildTopology(const EdgeListView& edges, int64_t numFrom, int64_t numTo) {
    Topology topology;
    topology.forward = buildCsr(edges, numFrom, numTo, false);
    topology.backward = buildCsr(edges, numTo, numFrom, true);
    return topology;
}

Topology buildTopology(cudf::column_view src, cudf::column_view dst,
    std::optional<cudf::column_view> edgeIds, int64_t numFrom, int64_t numTo) {
    Topology topology;
    topology.forward = buildCsr(src, dst, edgeIds, numFrom, numTo, false);
    topology.backward = buildCsr(src, dst, edgeIds, numTo, numFrom, true);
    return topology;
}

namespace {

using EdgeKey = thrust::tuple<int64_t, int64_t, int64_t>; // (source vertex, neighbour, edge id)

struct EdgeKeyLess {
    __device__ bool operator()(const EdgeKey& a, const EdgeKey& b) const {
        if (thrust::get<0>(a) != thrust::get<0>(b)) {
            return thrust::get<0>(a) < thrust::get<0>(b);
        }
        if (thrust::get<1>(a) != thrust::get<1>(b)) {
            return thrust::get<1>(a) < thrust::get<1>(b);
        }
        return thrust::get<2>(a) < thrust::get<2>(b);
    }
};

struct KeepEdge {
    MaskView keep;
    __device__ bool operator()(const EdgeKey& e) const { return keep.test(thrust::get<2>(e)); }
};

} // namespace

Csr mergeCsr(const CsrView& base, MaskView keep, const CsrView& delta, int64_t numSources, int64_t numTargets) {
    if (base.numSources > numSources || delta.numSources > numSources || base.numTargets > numTargets ||
        delta.numTargets > numTargets) {
        throw RuntimeException("mergeCsr: the parts have more vertices than the result");
    }
    // Sorted by (source, neighbour, edge id) as a whole: merging the two runs gives the builders' order.
    auto baseSources = positionSources(base);
    const int64_t* baseIndices = base.indices;
    const int64_t* baseIds = base.edgeIds;
    int64_t numBase = base.numEdges;
    rmm::device_uvector<int64_t> keptSources(0, detail::stream(), gpu::memoryResource());
    rmm::device_uvector<int64_t> keptIndices(0, detail::stream(), gpu::memoryResource());
    rmm::device_uvector<int64_t> keptIds(0, detail::stream(), gpu::memoryResource());
    if (keep.active() && numBase > 0) {
        keptSources = deviceVector<int64_t>(numBase);
        keptIndices = deviceVector<int64_t>(numBase);
        keptIds = deviceVector<int64_t>(numBase);
        auto in = thrust::make_zip_iterator(baseSources.begin(), baseIndices, baseIds);
        auto out = thrust::make_zip_iterator(keptSources.begin(), keptIndices.begin(), keptIds.begin());
        auto end = thrust::copy_if(policy(), in, in + numBase, out, KeepEdge{keep});
        numBase = end - out; // copy_if is stable: still sorted
        baseSources = std::move(keptSources);
        baseIndices = keptIndices.data();
        baseIds = keptIds.data();
    }
    auto deltaSources = positionSources(delta);
    const int64_t n = numBase + delta.numEdges;
    Csr out(numSources, numTargets, n);
    auto sources = deviceVector<int64_t>(static_cast<size_t>(n));
    if (n > 0) {
        auto a = thrust::make_zip_iterator(baseSources.begin(), baseIndices, baseIds);
        auto b = thrust::make_zip_iterator(deltaSources.begin(), delta.indices, delta.edgeIds);
        auto o = thrust::make_zip_iterator(sources.begin(), out.indices().begin(), out.edgeIds().begin());
        thrust::merge(policy(), a, a + numBase, b, b + delta.numEdges, o, EdgeKeyLess{});
    }
    auto vertices = thrust::make_counting_iterator<int64_t>(0);
    thrust::lower_bound(policy(), sources.begin(), sources.end(), vertices, vertices + numSources + 1,
        out.offsets().begin());
    return out;
}

namespace {

__global__ void countDegreesKernel(const int64_t* src, const int64_t* dst, int64_t n, int64_t numFrom, int64_t numTo,
    unsigned long long* fromDegree, unsigned long long* toDegree, unsigned long long* bad) {
    GG_GRID_STRIDE(i, n) {
        const int64_t s = src[i] & kIdOffsetMask;
        const int64_t d = dst[i] & kIdOffsetMask;
        if (s >= numFrom || d >= numTo) {
            atomicAdd(bad, 1ull);
            continue;
        }
        atomicAdd(fromDegree + s, 1ull);
        atomicAdd(toDegree + d, 1ull);
    }
}

// The range of each edge's key, and how many edges each range gets.
__global__ void rangesOfKernel(const int64_t* keys, int64_t n, const int64_t* boundaries, int ranges, int32_t* range,
    unsigned long long* counts) {
    GG_GRID_STRIDE(i, n) {
        const int64_t key = keys[i] & kIdOffsetMask;
        int lo = 0, hi = ranges - 1;
        while (lo < hi) { // the last range whose first vertex is at most key
            const int mid = hi - (hi - lo) / 2;
            if (boundaries[mid] <= key) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        range[i] = lo;
        atomicAdd(counts + lo, 1ull);
    }
}

// Each edge's source within its range, neighbour and id to the range's run in a device buffer: the runs go to host
// memory in one copy each.
__global__ void gatherRunsKernel(const int64_t* keys, const int64_t* values, const int64_t* ids, const int32_t* range, int64_t n,
    const int64_t* boundaries, unsigned long long* cursors, int64_t* sources, int64_t* neighbours, int64_t* edgeIds) {
    GG_GRID_STRIDE(i, n) {
        const auto at = static_cast<int64_t>(atomicAdd(cursors + range[i], 1ull));
        sources[at] = (keys[i] & kIdOffsetMask) - boundaries[range[i]];
        neighbours[at] = values[i] & kIdOffsetMask;
        edgeIds[at] = ids[i] & kIdOffsetMask;
    }
}

// Vertex ranges of at most about `workingBytes` of sort work each, by the CSR's offsets: the first vertex of each range,
// then numSources. A vertex with more edges than a range makes a larger range.
std::vector<int64_t> vertexRanges(const Csr& csr, size_t workingBytes) {
    const int64_t edges = csr.numEdges();
    // What a range takes: its source, neighbour and id, the sort's keys and permutations, and the result.
    constexpr size_t BYTES_PER_EDGE = 90;
    const int64_t perRange = std::clamp<int64_t>(static_cast<int64_t>(workingBytes / BYTES_PER_EDGE), 4096, std::max<int64_t>(edges, 4096));
    std::vector<int64_t> targets;
    for (int64_t t = perRange; t < edges; t += perRange) {
        targets.push_back(t);
    }
    std::vector<int64_t> boundaries{0};
    if (!targets.empty()) {
        std::vector<int64_t> firsts(targets.size());
        auto needles = deviceVector<int64_t>(targets.size());
        auto found = deviceVector<int64_t>(targets.size());
        GG_CUDA_CHECK(cudaMemcpyAsync(needles.data(), targets.data(), targets.size() * sizeof(int64_t), cudaMemcpyHostToDevice,
            detail::stream().get()));
        detail::stream().sync();
        thrust::lower_bound(policy(), csr.offsets().begin(), csr.offsets().end(), needles.begin(), needles.end(), found.begin());
        GG_CUDA_CHECK(cudaMemcpyAsync(firsts.data(), found.data(), firsts.size() * sizeof(int64_t), cudaMemcpyDeviceToHost,
            detail::stream().get()));
        detail::stream().sync();
        for (const auto v : firsts) {
            if (v > boundaries.back() && v < csr.numSources()) {
                boundaries.push_back(v);
            }
        }
    }
    boundaries.push_back(csr.numSources());
    return boundaries;
}

// Sorts the neighbours of each vertex, a range at a time.
void sortAdjacency(Csr& csr, const rmm::device_uvector<int64_t>& sources, int idBits, const std::vector<int64_t>& boundaries) {
    if (csr.numEdges() == 0) {
        return;
    }
    for (size_t r = 0; r + 1 < boundaries.size(); r++) {
        const int64_t first = boundaries[r], last = boundaries[r + 1];
        const int64_t begin = detail::readValue(csr.offsets().data() + first);
        const int64_t end = detail::readValue(csr.offsets().data() + last);
        const int64_t n = end - begin;
        if (n <= 1) {
            continue;
        }
        // The range's edges on the device, for the sort's reads.
        auto rows = deviceVector<int64_t>(static_cast<size_t>(n));
        auto neighbours = deviceVector<int64_t>(static_cast<size_t>(n));
        auto ids = deviceVector<int64_t>(static_cast<size_t>(n));
        GG_CUDA_CHECK(cudaMemcpyAsync(rows.data(), sources.data() + begin, static_cast<size_t>(n) * sizeof(int64_t),
            cudaMemcpyDefault, detail::stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(neighbours.data(), csr.indices().data() + begin, static_cast<size_t>(n) * sizeof(int64_t),
            cudaMemcpyDefault, detail::stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(ids.data(), csr.edgeIds().data() + begin, static_cast<size_t>(n) * sizeof(int64_t),
            cudaMemcpyDefault, detail::stream().get()));
        auto piece = buildFromArrays(rows.data(), neighbours.data(), ids.data(), n, last - first, csr.numTargets(), false, false, idBits);
        GG_CUDA_CHECK(cudaMemcpyAsync(csr.indices().data() + begin, piece.indices().data(), static_cast<size_t>(n) * sizeof(int64_t),
            cudaMemcpyDefault, detail::stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(csr.edgeIds().data() + begin, piece.edgeIds().data(), static_cast<size_t>(n) * sizeof(int64_t),
            cudaMemcpyDefault, detail::stream().get()));
        detail::stream().sync(); // the working memory of this range goes before the next one's
    }
}

} // namespace

struct TopologyBuilder::State {
    // One direction: edges go to their vertex range's part of the arrays, in any order, and the sort settles the rest.
    struct Direction {
        rmm::device_uvector<unsigned long long> degrees;
        std::vector<int64_t> boundaries;
        rmm::device_uvector<int64_t> boundariesOnDevice;
        std::vector<int64_t> nextFree; // per range, the next position of the arrays
        rmm::device_uvector<int64_t> sources; // each edge's source within its range, beside the arrays until they are sorted
        Direction(int64_t numSources)
            : degrees(deviceVector<unsigned long long>(static_cast<size_t>(numSources) + 1)), boundariesOnDevice(deviceVector<int64_t>(0)),
              sources(deviceVector<int64_t>(0)) {
            GG_CUDA_CHECK(cudaMemsetAsync(degrees.data(), 0, degrees.size() * sizeof(unsigned long long), detail::stream().get()));
        }
    };
    int64_t numFrom, numTo;
    int idBits;
    size_t workingBytes;
    rmm::device_async_resource_ref memory;
    Direction from, to;
    rmm::device_scalar<unsigned long long> bad;
    std::optional<Topology> topology;

    State(int64_t numFromIn, int64_t numToIn, int bits, size_t working, rmm::device_async_resource_ref placement)
        : numFrom(numFromIn), numTo(numToIn), idBits(bits), workingBytes(working), memory(placement), from(numFromIn), to(numToIn),
          bad(detail::stream(), gpu::memoryResource()) {
        bad.set_value_to_zero_async(detail::stream());
    }

    // Degrees into offsets, and the ranges.
    void startPlacing() {
        const auto badEdges = bad.value(detail::stream());
        if (badEdges > 0) {
            throw RuntimeException("buildCsr: " + std::to_string(badEdges) + " edge endpoints out of range");
        }
        auto scan = [&](Direction& d, int64_t sources, int64_t targets) {
            auto offsets = deviceVector<int64_t>(static_cast<size_t>(sources) + 1);
            const int64_t total = detail::exclusiveScanWithTotal(reinterpret_cast<const int64_t*>(d.degrees.data()), offsets.data(), sources);
            d.degrees = deviceVector<unsigned long long>(0);
            Csr csr(sources, targets, total, memory);
            d.sources = rmm::device_uvector<int64_t>(static_cast<size_t>(total), detail::stream(), memory);
            GG_CUDA_CHECK(cudaMemcpyAsync(csr.offsets().data(), offsets.data(), offsets.size() * sizeof(int64_t), cudaMemcpyDefault,
                detail::stream().get()));
            d.boundaries = vertexRanges(csr, workingBytes);
            d.boundariesOnDevice = deviceVector<int64_t>(d.boundaries.size());
            GG_CUDA_CHECK(cudaMemcpyAsync(d.boundariesOnDevice.data(), d.boundaries.data(), d.boundaries.size() * sizeof(int64_t),
                cudaMemcpyHostToDevice, detail::stream().get()));
            detail::stream().sync();
            for (size_t r = 0; r + 1 < d.boundaries.size(); r++) {
                d.nextFree.push_back(detail::readValue(offsets.data() + d.boundaries[r]));
            }
            return csr;
        };
        topology.emplace();
        topology->forward = scan(from, numFrom, numTo);
        topology->backward = scan(to, numTo, numFrom);
    }

    // The edges of a batch from their keys' side, to the host (or wherever the arrays are) in one copy per range.
    void placeDirection(Direction& d, Csr& csr, const int64_t* keys, const int64_t* values, const int64_t* ids, int64_t n) {
        const int ranges = static_cast<int>(d.nextFree.size());
        auto range = deviceVector<int32_t>(static_cast<size_t>(n));
        auto counts = deviceVector<unsigned long long>(static_cast<size_t>(ranges));
        GG_CUDA_CHECK(cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(unsigned long long), detail::stream().get()));
        rangesOfKernel<<<detail::gridFor(n), detail::kBlock, 0, detail::stream().get()>>>(keys, n, d.boundariesOnDevice.data(), ranges,
            range.data(), counts.data());
        detail::checkLaunch();
        std::vector<unsigned long long> hostCounts(static_cast<size_t>(ranges)), runStart(static_cast<size_t>(ranges));
        GG_CUDA_CHECK(cudaMemcpyAsync(hostCounts.data(), counts.data(), hostCounts.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
            detail::stream().get()));
        detail::stream().sync();
        unsigned long long at = 0;
        for (int r = 0; r < ranges; r++) {
            runStart[static_cast<size_t>(r)] = at;
            at += hostCounts[static_cast<size_t>(r)];
        }
        GG_CUDA_CHECK(cudaMemcpyAsync(counts.data(), runStart.data(), runStart.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice,
            detail::stream().get()));
        detail::stream().sync();
        auto localSources = deviceVector<int64_t>(static_cast<size_t>(n));
        auto neighbours = deviceVector<int64_t>(static_cast<size_t>(n));
        auto edgeIds = deviceVector<int64_t>(static_cast<size_t>(n));
        gatherRunsKernel<<<detail::gridFor(n), detail::kBlock, 0, detail::stream().get()>>>(keys, values, ids, range.data(), n,
            d.boundariesOnDevice.data(), counts.data(), localSources.data(), neighbours.data(), edgeIds.data());
        detail::checkLaunch();
        for (int r = 0; r < ranges; r++) {
            const auto count = hostCounts[static_cast<size_t>(r)];
            if (count == 0) {
                continue;
            }
            const auto start = runStart[static_cast<size_t>(r)];
            const auto to = d.nextFree[static_cast<size_t>(r)];
            GG_CUDA_CHECK(cudaMemcpyAsync(d.sources.data() + to, localSources.data() + start, count * sizeof(int64_t), cudaMemcpyDefault,
                detail::stream().get()));
            GG_CUDA_CHECK(cudaMemcpyAsync(csr.indices().data() + to, neighbours.data() + start, count * sizeof(int64_t), cudaMemcpyDefault,
                detail::stream().get()));
            GG_CUDA_CHECK(cudaMemcpyAsync(csr.edgeIds().data() + to, edgeIds.data() + start, count * sizeof(int64_t), cudaMemcpyDefault,
                detail::stream().get()));
            d.nextFree[static_cast<size_t>(r)] += static_cast<int64_t>(count);
        }
        detail::stream().sync();
    }
};

TopologyBuilder::TopologyBuilder(int64_t numFrom, int64_t numTo, int64_t maxEdgeId, size_t workingBytes,
    rmm::device_async_resource_ref memory)
    : state_(std::make_unique<State>(numFrom, numTo, detail::bitsFor(maxEdgeId + 1), workingBytes, memory)) {}

TopologyBuilder::~TopologyBuilder() = default;

void TopologyBuilder::count(cudf::column_view src, cudf::column_view dst) {
    checkColumn(src, "src");
    checkColumn(dst, "dst");
    const int64_t n = src.size();
    if (n == 0) {
        return;
    }
    countDegreesKernel<<<detail::gridFor(n), detail::kBlock, 0, detail::stream().get()>>>(src.data<int64_t>(), dst.data<int64_t>(), n,
        state_->numFrom, state_->numTo, state_->from.degrees.data(), state_->to.degrees.data(), state_->bad.data());
    detail::checkLaunch();
}

void TopologyBuilder::place(cudf::column_view src, cudf::column_view dst, cudf::column_view edgeIds) {
    checkColumn(edgeIds, "edgeIds");
    if (!state_->topology) {
        state_->startPlacing();
    }
    const int64_t n = src.size();
    if (n == 0) {
        return;
    }
    auto& t = *state_->topology;
    const auto* s0 = src.data<int64_t>();
    const auto* d0 = dst.data<int64_t>();
    const auto* e0 = edgeIds.data<int64_t>();
    state_->placeDirection(state_->from, t.forward, s0, d0, e0, n);
    state_->placeDirection(state_->to, t.backward, d0, s0, e0, n);
}

Topology TopologyBuilder::finish() {
    if (!state_->topology) {
        state_->startPlacing();
    }
    auto& t = *state_->topology;
    sortAdjacency(t.forward, state_->from.sources, state_->idBits, state_->from.boundaries);
    state_->from.sources = deviceVector<int64_t>(0);
    sortAdjacency(t.backward, state_->to.sources, state_->idBits, state_->to.boundaries);
    state_->to.sources = deviceVector<int64_t>(0);
    detail::stream().sync();
    return std::move(t);
}

// One vertex's neighbours in either direction, each once with its smallest edge id: a merge of two
// sorted lists. fill = false counts them into out[v]; fill = true writes them at out[v] onwards.
template <bool fill>
__global__ void mergeNeighbours(CsrView f, CsrView b, bool keepSelfLoops, int64_t* out, int64_t* indices,
    int64_t* edgeIds, int64_t n) {
    GG_GRID_STRIDE(v, n) {
        int64_t i = f.begin(v), iEnd = f.end(v), j = b.begin(v), jEnd = b.end(v);
        int64_t at = fill ? out[v] : 0;
        while (i < iEnd || j < jEnd) {
            const int64_t a = i < iEnd ? (f.indices[i] & kIdOffsetMask) : INT64_MAX;
            const int64_t c = j < jEnd ? (b.indices[j] & kIdOffsetMask) : INT64_MAX;
            const int64_t w = a < c ? a : c;
            int64_t id = INT64_MAX;
            for (; i < iEnd && (f.indices[i] & kIdOffsetMask) == w; i++) {
                id = f.edgeIds[i] < id ? f.edgeIds[i] : id;
            }
            for (; j < jEnd && (b.indices[j] & kIdOffsetMask) == w; j++) {
                id = b.edgeIds[j] < id ? b.edgeIds[j] : id;
            }
            if (w == v && !keepSelfLoops) {
                continue;
            }
            if constexpr (fill) {
                indices[at] = w;
                edgeIds[at] = id;
            }
            at++;
        }
        if constexpr (!fill) {
            out[v] = at;
        }
    }
}

bool anyListUnsorted(const CsrView& g) {
    auto vertices = thrust::make_counting_iterator<int64_t>(0);
    return thrust::count_if(policy(), vertices, vertices + g.numSources, [g] __device__(int64_t v) -> bool {
        for (int64_t k = g.begin(v) + 1; k < g.end(v); k++) {
            if ((g.indices[k - 1] & kIdOffsetMask) > (g.indices[k] & kIdOffsetMask)) {
                return true;
            }
        }
        return false;
    }) > 0;
}

Csr buildSymmetricSimple(const CsrView& forward, const CsrView& backward, bool keepSelfLoops) {
    if (forward.numSources != forward.numTargets || backward.numSources != forward.numSources ||
        backward.numTargets != forward.numTargets || backward.numEdges != forward.numEdges) {
        throw RuntimeException(
            "buildSymmetricSimple: needs the CSR and CSC of one graph over one vertex set");
    }
    int64_t e = forward.numEdges;
    // Sorted lists (what the builder makes) merge per vertex with no scratch memory. Sorting 2 x edges
    // needs seven such arrays: over 7 GB on soc-LiveJournal1, which kept WCC from fitting in 10 GiB.
    if (forward.numSources > 0 && !anyListUnsorted(forward) && !anyListUnsorted(backward)) {
        const int64_t n = forward.numSources;
        auto counts = deviceVector<int64_t>(n);
        mergeNeighbours<false><<<detail::gridFor(n), detail::kBlock, 0, detail::stream().get()>>>(forward, backward,
            keepSelfLoops, counts.data(), nullptr, nullptr, n);
        detail::checkLaunch();
        auto prefix = deviceVector<int64_t>(n + 1);
        const int64_t total = detail::exclusiveScanWithTotal(counts.data(), prefix.data(), n);
        Csr csr(n, n, total);
        csr.offsets() = std::move(prefix);
        // The fill kernel reads each vertex's start from its offset.
        mergeNeighbours<true><<<detail::gridFor(n), detail::kBlock, 0, detail::stream().get()>>>(forward, backward,
            keepSelfLoops, csr.offsets().data(), csr.indices().data(), csr.edgeIds().data(), n);
        detail::checkLaunch();
        return csr;
    }
    auto src = deviceVector<int64_t>(2 * e);
    auto dst = deviceVector<int64_t>(2 * e);
    auto ids = deviceVector<int64_t>(2 * e);
    if (e > 0) {
        auto forwardRows = positionSources(forward);
        auto backwardRows = positionSources(backward);
        auto s = detail::stream().get();
        auto copy = [&](int64_t* to, const int64_t* from) {
            GG_CUDA_CHECK(cudaMemcpyAsync(to, from, e * sizeof(int64_t), cudaMemcpyDeviceToDevice,
                s));
        };
        copy(src.data(), forwardRows.data());
        copy(src.data() + e, backwardRows.data());
        copy(dst.data(), forward.indices);
        copy(dst.data() + e, backward.indices);
        copy(ids.data(), forward.edgeIds);
        copy(ids.data() + e, backward.edgeIds);
    }
    return buildFromArrays(src.data(), dst.data(), ids.data(), 2 * e, forward.numSources,
        forward.numTargets, !keepSelfLoops, true);
}

rmm::device_uvector<int64_t> csrSources(const CsrView& csr) {
    return positionSources(csr);
}

Csr buildSimple(const CsrView& csr, bool keepSelfLoops) {
    auto rows = positionSources(csr);
    return buildFromArrays(rows.data(), csr.indices, csr.edgeIds, csr.numEdges, csr.numSources,
        csr.numTargets, !keepSelfLoops, true);
}

} // namespace creekdb::graph
