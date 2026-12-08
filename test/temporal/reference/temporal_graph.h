#pragma once

#include <cstdint>
#include <tuple>
#include <vector>

#include "temporal/time_rule.h"

namespace creekdb::temporal::reference {

// The engine-internal view of a temporal graph (spec 01 §2): an edge table E(src, dst, t, eid[, w])
// over dense vertex ids 0 <= id < n. Duplicate edges, self loops and negative timestamps are
// allowed.
struct TemporalEdge {
    int32_t src;
    int32_t dst;
    int64_t t;
    int64_t eid;
    double w = 1.0;
};

struct TemporalGraph {
    int32_t numVertices = 0;
    std::vector<TemporalEdge> edges;

    // Edges leaving v in direction dir, sorted by (t, eid). The order is part of the semantics:
    // LAST(k) and sampled indices refer to positions in this order.
    std::vector<TemporalEdge> segment(int32_t v, PathDirection dir) const;

    static int32_t from(const TemporalEdge& e, PathDirection dir) {
        return dir == PathDirection::OUT ? e.src : e.dst;
    }
    static int32_t to(const TemporalEdge& e, PathDirection dir) {
        return dir == PathDirection::OUT ? e.dst : e.src;
    }
};

// Builds a graph whose eids are the insertion positions 0, 1, 2, ...
TemporalGraph makeTemporalGraph(int32_t numVertices,
    const std::vector<std::tuple<int32_t, int32_t, int64_t>>& edges);

// Small fixtures of spec 01 §10. Every example in the spec is checked on these graphs.
TemporalGraph fixtureG0();
TemporalGraph fixtureG1();
TemporalGraph fixtureG2();
TemporalGraph fixtureG3();

} // namespace creekdb::temporal::reference
