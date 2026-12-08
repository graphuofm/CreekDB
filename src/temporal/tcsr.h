#pragma once

// Time-sorted CSR (T-CSR, guide/02 ST-T): the device topology of a temporal projected graph
// (guide/01 §2). One direction is four SoA device arrays
//   rowPtr  int64, numVertices + 1; the edges of v are positions [rowPtr[v], rowPtr[v+1])
//   nbr     int32, numEdges; the other endpoint (dense vertex number of the projection)
//   ts      int64, numEdges; the edge time
//   eid     int64, numEdges; the edge identity (the rel's internal ID, or the input position)
//   w       float, numEdges or empty; the optional weight
// and every segment is sorted by (ts, eid). That order is part of the semantics (LAST(k) and the
// sampled index refer to it), and it makes the admissible edges of a time rule one contiguous range
// found by two binary searches (ST-T3, temporal/time_rule.h timeRuleWindow).
//
// The plain CSR of the graph module (graph/csr.h) sorts segments by (neighbor, edge id) and uses
// int64 indices; a T-CSR can be derived from one (fromCsr) when it already exists. All functions run
// on gpu::stream() and allocate through gpu::memoryResource().

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <cudf/column/column_view.hpp>
#include <rmm/device_uvector.hpp>

#include "common/gpu.h"
#include "graph/csr.h"
#include "temporal/time_rule.h"

namespace creekdb::temporal {

// Non-owning view, passed to kernels by value.
struct TcsrView {
    int32_t numVertices = 0;
    int64_t numEdges = 0;
    const int64_t* rowPtr = nullptr;
    const int32_t* nbr = nullptr;
    const int64_t* ts = nullptr;
    const int64_t* eid = nullptr;
    const float* w = nullptr; // null when the graph has no weights
    // ST-T4: time buckets of the big vertices only (buildBucketIndex). bigIndex[v] is v's place among
    // them or -1; bucketStart holds numBuckets + 1 positions per big vertex, the first edge at or
    // after first + b * width, where first is the vertex's first time.
    const int32_t* bigIndex = nullptr;
    const int64_t* bucketStart = nullptr;
    const uint64_t* bucketWidth = nullptr;
    int32_t numBuckets = 0;

    GG_HD int64_t begin(int32_t v) const { return rowPtr[v]; }
    GG_HD int64_t end(int32_t v) const { return rowPtr[v + 1]; }

    // The part of a big vertex's segment [segBegin, segEnd) that holds the bound t of a binary search.
    GG_HD void narrow(int32_t big, int64_t segBegin, int64_t segEnd, int64_t t, int64_t& l, int64_t& h) const {
        const int64_t first = ts[segBegin];
        if (t < first) {
            l = h = segBegin;
            return;
        }
        const uint64_t bucket = (static_cast<uint64_t>(t) - static_cast<uint64_t>(first)) / bucketWidth[big];
        if (bucket >= static_cast<uint64_t>(numBuckets)) {
            l = h = segEnd;
            return;
        }
        const int64_t* starts = bucketStart + static_cast<int64_t>(big) * (numBuckets + 1);
        l = starts[bucket];
        h = starts[bucket + 1];
    }

    // ST-T3: positions [lo, hi) of the segment of v whose times lie in the closed window w.
    GG_HD void range(int32_t v, TimeWindow w, int64_t& lo, int64_t& hi) const {
        int64_t b = rowPtr[v], e = rowPtr[v + 1];
        if (w.lo > w.hi) {
            lo = hi = b;
            return;
        }
        // lower_bound(ts, w.lo)
        int64_t l = b, h = e;
        int64_t upperLow = b, upperHigh = e;
        if (bigIndex != nullptr && bigIndex[v] >= 0) {
            narrow(bigIndex[v], b, e, w.lo, l, h);
            narrow(bigIndex[v], b, e, w.hi, upperLow, upperHigh);
        }
        while (l < h) {
            const int64_t m = l + (h - l) / 2;
            if (ts[m] < w.lo) {
                l = m + 1;
            } else {
                h = m;
            }
        }
        lo = l;
        // upper_bound(ts, w.hi)
        l = upperLow > lo ? upperLow : lo;
        h = upperHigh > l ? upperHigh : l;
        while (l < h) {
            const int64_t m = l + (h - l) / 2;
            if (ts[m] <= w.hi) {
                l = m + 1;
            } else {
                h = m;
            }
        }
        hi = l;
    }
};

// One direction, owning. Movable, not copyable.
class TemporalCsr {
public:
    TemporalCsr();
    TemporalCsr(int32_t numVertices, int64_t numEdges, bool weighted);
    TemporalCsr(TemporalCsr&&) noexcept = default;
    TemporalCsr& operator=(TemporalCsr&&) noexcept = default;

    int32_t numVertices() const { return numVertices_; }
    int64_t numEdges() const { return static_cast<int64_t>(nbr_.size()); }
    bool weighted() const { return w_.size() > 0 || (numEdges() == 0 && weighted_); }
    TcsrView view() const;
    size_t deviceBytes() const;
    // ST-T4: a bucket index for vertices with at least minDegree edges; range() then searches one
    // bucket instead of the whole segment, with the same result.
    void buildBucketIndex(int64_t minDegree, int32_t buckets);
    int64_t numIndexedVertices() const { return static_cast<int64_t>(bucketWidth_.size()); }

    rmm::device_uvector<int64_t>& rowPtr() { return rowPtr_; }
    rmm::device_uvector<int32_t>& nbr() { return nbr_; }
    rmm::device_uvector<int64_t>& ts() { return ts_; }
    rmm::device_uvector<int64_t>& eid() { return eid_; }
    rmm::device_uvector<float>& w() { return w_; }

    // Host copies, for tests and diagnostics (synchronize).
    std::vector<int64_t> hostRowPtr() const;
    std::vector<int32_t> hostNbr() const;
    std::vector<int64_t> hostTs() const;
    std::vector<int64_t> hostEid() const;

private:
    int32_t numVertices_ = 0;
    bool weighted_ = false;
    rmm::device_uvector<int64_t> rowPtr_;
    rmm::device_uvector<int32_t> nbr_;
    rmm::device_uvector<int64_t> ts_;
    rmm::device_uvector<int64_t> eid_;
    rmm::device_uvector<float> w_;
    int32_t numBuckets_ = 0;
    rmm::device_uvector<int32_t> bigIndex_;
    rmm::device_uvector<int64_t> bucketStart_;
    rmm::device_uvector<uint64_t> bucketWidth_;
};

// Both directions: out follows src -> dst (dir OUT), in follows dst -> src (dir IN).
struct TemporalGraph {
    TemporalCsr out;
    TemporalCsr in;

    int32_t numVertices() const { return out.numVertices(); }
    int64_t numEdges() const { return out.numEdges(); }
    const TemporalCsr& get(PathDirection d) const { return d == PathDirection::OUT ? out : in; }
    size_t deviceBytes() const { return out.deviceBytes() + in.deviceBytes(); }
};

// An edge list in device memory. eid null: edge i has eid i. w null: unweighted.
struct TemporalEdgeListView {
    const int32_t* src = nullptr;
    const int32_t* dst = nullptr;
    const int64_t* ts = nullptr;
    const int64_t* eid = nullptr;
    const float* w = nullptr;
    int64_t numEdges = 0;
};

// ST-T1: builds one direction with stable radix sorts on (key, ts, eid), key = src for OUT and dst
// for IN. Throws RuntimeException if an endpoint lies outside [0, numVertices).
TemporalCsr buildTemporalCsr(const TemporalEdgeListView& edges, int32_t numVertices,
    PathDirection dir);
TemporalGraph buildTemporalGraph(const TemporalEdgeListView& edges, int32_t numVertices);

// The same from cuDF columns. src, dst: INT32 or INT64 vertex numbers (INT64 may be packed internal
// IDs: the low 48 bits are used); ts: INT64, INT32, TIMESTAMP_MICROSECONDS (microseconds) or
// TIMESTAMP_DAYS (days), as guide/01 §2 prescribes; eid: INT64; weight: FLOAT32 or FLOAT64. No
// nulls.
TemporalGraph buildTemporalGraph(cudf::column_view src, cudf::column_view dst, cudf::column_view ts,
    std::optional<cudf::column_view> eid, std::optional<cudf::column_view> weight,
    int32_t numVertices);

// A T-CSR from a plain CSR of the same direction (graph::buildCsr): same rowPtr, each segment
// re-sorted by (ts, eid). timeByEdgeId[x] is the time of the edge whose edgeIds entry is x (an
// offset into the rel table, 0 <= x < numEdgeIds); weightByEdgeId likewise, or null. Requires
// numTargets < 2^31.
TemporalCsr fromCsr(const graph::CsrView& csr, const int64_t* timeByEdgeId,
    const float* weightByEdgeId, int64_t numEdgeIds);

// ST-T2: offsets start at 0, are monotone and end at numEdges; inside each segment (ts, eid) is
// strictly increasing; neighbors lie in [0, numVertices). Returns an empty string when valid,
// otherwise what is wrong (first offending position).
std::string validate(const TemporalCsr& csr);

// ST-T3, batched: for row i, the positions [lo[i], hi[i]) of the segment of v[i] admissible from
// time tau[i] under (rule, strict, param[i]) (param may be null: 0). One thread per row.
void segmentRanges(const TcsrView& csr, TimeRule rule, bool strict, const int32_t* v,
    const int64_t* tau, const int64_t* param, int64_t n, int64_t* lo, int64_t* hi);

// ST-T8: timestamp quantiles and degree histogram, for the temporal cost model (PL-T15).
struct TemporalStats {
    int64_t numEdges = 0;
    int64_t minTime = 0;
    int64_t maxTime = 0;
    // quantiles[i] = the time at rank floor(i * (m - 1) / (Q - 1)) of all edge times, i = 0..Q-1.
    std::vector<int64_t> quantiles;
    // degreeHistogram[b] = number of vertices with degree in [2^b - 1, 2^(b+1) - 1), i.e. b =
    // floor(log2(degree + 1)).
    std::vector<int64_t> degreeHistogram;

    // Fraction of edges with lo <= t <= hi, interpolated from the quantiles.
    double fraction(int64_t lo, int64_t hi) const;
};
TemporalStats computeStats(const TemporalCsr& csr, int numQuantiles = 65);

} // namespace creekdb::temporal
