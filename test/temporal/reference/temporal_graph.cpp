#include "temporal_graph.h"

#include <algorithm>

namespace creekdb::temporal::reference {

std::vector<TemporalEdge> TemporalGraph::segment(int32_t v, PathDirection dir) const {
    std::vector<TemporalEdge> result;
    for (auto& e : edges) {
        if (from(e, dir) == v) {
            result.push_back(e);
        }
    }
    std::sort(result.begin(), result.end(), [](const TemporalEdge& a, const TemporalEdge& b) {
        return std::tie(a.t, a.eid) < std::tie(b.t, b.eid);
    });
    return result;
}

TemporalGraph makeTemporalGraph(int32_t numVertices,
    const std::vector<std::tuple<int32_t, int32_t, int64_t>>& edges) {
    TemporalGraph g;
    g.numVertices = numVertices;
    for (auto& [src, dst, t] : edges) {
        g.edges.push_back(
            TemporalEdge{src, dst, t, static_cast<int64_t>(g.edges.size()), 1.0});
    }
    return g;
}

TemporalGraph fixtureG0() {
    return makeTemporalGraph(5, {{0, 1, 1}, {0, 2, 4}, {1, 2, 2}, {1, 3, 5}, {2, 3, 3}, {2, 4, 6},
                                    {3, 4, 7}, {3, 0, 8}, {4, 0, 2}});
}

TemporalGraph fixtureG1() {
    return makeTemporalGraph(4, {{0, 1, 1}, {0, 2, 2}, {2, 1, 3}, {1, 3, 6}});
}

TemporalGraph fixtureG2() {
    return makeTemporalGraph(2, {{0, 1, 5}, {1, 0, 5}});
}

TemporalGraph fixtureG3() {
    return makeTemporalGraph(5, {{0, 1, 1}, {0, 2, 1}, {1, 3, 2}, {2, 3, 4}, {3, 4, 3}});
}

} // namespace creekdb::temporal::reference
