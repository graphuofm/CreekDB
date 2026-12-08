#pragma once

#include <algorithm>
#include <map>
#include <random>
#include <tuple>
#include <vector>

#include "reference/frontier_reference.h"
#include "reference/r1.h"

namespace creekdb::temporal::testing {

namespace ref = creekdb::temporal::reference;
using ref::ArrivalRow;
using ref::FrontierRow;
using ref::NeighborRow;
using ref::SampleRow;
using ref::TriangleRow;
using ref::WalkRow;

// Random temporal graph in the style of TS-T02: n <= maxN vertices, m <= maxM edges, timestamps in
// [0, maxT] with many equal values, about 10% self loops and 10% duplicates of an earlier edge.
inline ref::TemporalGraph randomGraph(std::mt19937_64& rng, int32_t maxN = 20, int32_t maxM = 60,
    int64_t maxT = 20) {
    const int32_t n = 1 + static_cast<int32_t>(rng() % maxN);
    const int32_t m = static_cast<int32_t>(rng() % (maxM + 1));
    // A few popular timestamps make ties common.
    const int64_t hot[3] = {static_cast<int64_t>(rng() % (maxT + 1)),
        static_cast<int64_t>(rng() % (maxT + 1)), static_cast<int64_t>(rng() % (maxT + 1))};
    std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
    for (int32_t i = 0; i < m; ++i) {
        const auto r = rng() % 10;
        const int64_t t = rng() % 3 == 0 ? hot[rng() % 3] : static_cast<int64_t>(rng() % (maxT + 1));
        if (r == 0 && !edges.empty()) {
            edges.push_back(edges[rng() % edges.size()]);
        } else if (r == 1) {
            const auto v = static_cast<int32_t>(rng() % n);
            edges.emplace_back(v, v, t);
        } else {
            edges.emplace_back(static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n), t);
        }
    }
    return ref::makeTemporalGraph(n, edges);
}

// Rows of one query as R1 arrival rows (v, tau, hop), sorted by v.
inline std::vector<ArrivalRow> arrivalsOf(const std::vector<FrontierRow>& rows, int32_t q) {
    std::vector<ArrivalRow> out;
    for (auto& r : rows) {
        if (r.q == q) {
            out.push_back(ArrivalRow{r.v, r.tau, r.hop});
        }
    }
    std::sort(out.begin(), out.end(),
        [](const ArrivalRow& a, const ArrivalRow& b) { return a.v < b.v; });
    return out;
}

inline std::map<int32_t, int64_t> timesOf(const std::vector<FrontierRow>& rows, int32_t q = 0) {
    std::map<int32_t, int64_t> out;
    for (auto& r : rows) {
        if (r.q == q) {
            out[r.v] = r.tau;
        }
    }
    return out;
}

inline std::map<int32_t, int64_t> countsOf(const std::vector<FrontierRow>& rows, int32_t q = 0) {
    std::map<int32_t, int64_t> out;
    for (auto& r : rows) {
        if (r.q == q) {
            out[r.v] = r.a;
        }
    }
    return out;
}

inline SeedTable oneSeed(int32_t v, int64_t tau) {
    SeedTable s;
    s.add(v, tau);
    return s;
}

// Sample rows of QY-05 as R1 SampleRows, sorted.
inline std::vector<SampleRow> sampleRowsOf(const std::vector<FrontierRow>& rows, int32_t q) {
    std::vector<SampleRow> out;
    for (auto& r : rows) {
        if (r.q == q) {
            out.push_back(SampleRow{r.hop, r.pv, r.ptau, r.v, r.tau, r.e});
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

inline std::vector<WalkRow> walkRowsOf(const std::vector<FrontierRow>& rows, int32_t q) {
    std::vector<WalkRow> out;
    for (auto& r : rows) {
        if (r.q == q) {
            out.push_back(WalkRow{r.hop, r.v, r.tau, r.e});
        }
    }
    std::sort(out.begin(), out.end(),
        [](const WalkRow& a, const WalkRow& b) { return a.step < b.step; });
    return out;
}

inline std::vector<TriangleRow> triangleRowsOf(const std::vector<FrontierRow>& rows, int32_t q) {
    std::vector<TriangleRow> out;
    for (auto& r : rows) {
        if (r.q == q) {
            out.push_back(TriangleRow{static_cast<int32_t>(r.slot[1]), static_cast<int32_t>(r.slot[2]),
                r.slot[0], r.slot[3], r.tau, r.slot[4], r.slot[5], r.e});
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

inline std::vector<NeighborRow> neighborRowsOf(const std::vector<FrontierRow>& rows, int32_t q) {
    std::vector<NeighborRow> out;
    for (auto& r : rows) {
        if (r.q == q) {
            out.push_back(NeighborRow{r.v, r.tau, r.e});
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace creekdb::temporal::testing
