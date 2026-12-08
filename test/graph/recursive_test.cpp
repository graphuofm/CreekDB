#include <map>
#include <set>

#include <cudf/lists/lists_column_view.hpp>

#include "creekdb/exception.h"
#include "graph/recursive.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

// ------------------------------------------------------------------ host reference

struct Step {
    int64_t edge, to;
    bool forward;
};

struct HostPath {
    int32_t row;
    int64_t dst;
    std::vector<int64_t> nodes; // intermediate
    std::vector<int64_t> edges;
    std::vector<bool> forward;
    double cost = 0;
    bool operator<(const HostPath& o) const {
        return std::tie(row, dst, edges, forward, nodes) <
               std::tie(o.row, o.dst, o.edges, o.forward, o.nodes);
    }
    bool operator==(const HostPath& o) const {
        return row == o.row && dst == o.dst && edges == o.edges && forward == o.forward &&
               nodes == o.nodes;
    }
};

struct Ref {
    const HostGraph& g;
    Direction dir;
    std::vector<uint8_t> nodeMask, edgeMask, targetMask;
    std::vector<double> weights;

    std::vector<Step> steps(int64_t v) const {
        std::vector<Step> out;
        // Same order as the GPU: forward neighbors by (neighbor, input order), then backward.
        std::vector<std::tuple<int64_t, size_t>> f, b;
        for (size_t i = 0; i < g.edges.size(); i++) {
            if (g.edges[i].src == v) f.emplace_back(g.edges[i].dst, i);
            if (g.edges[i].dst == v) b.emplace_back(g.edges[i].src, i);
        }
        std::stable_sort(f.begin(), f.end());
        std::stable_sort(b.begin(), b.end());
        auto add = [&](auto& list, bool fwd) {
            for (auto& [to, i] : list) {
                int64_t id = g.edges[i].id;
                if (!edgeMask.empty() && !edgeMask[id]) continue;
                out.push_back({id, to, fwd});
            }
        };
        if (dir != Direction::BACKWARD) add(f, true);
        if (dir != Direction::FORWARD) add(b, false);
        return out;
    }
    bool target(int64_t v) const { return targetMask.empty() || targetMask[v]; }

    // All paths (by semantic) from each source with lb <= len <= ub.
    std::vector<HostPath> allPaths(const std::vector<int64_t>& sources, PathSemantic sem,
        int64_t lb, int64_t ub) const {
        std::vector<HostPath> out;
        for (size_t r = 0; r < sources.size(); r++) {
            if (sources[r] < 0) continue;
            HostPath p;
            p.row = int32_t(r);
            std::vector<int64_t> pathNodes{sources[r]};
            dfs(sources[r], sources[r], p, pathNodes, sem, lb, ub, out);
        }
        return out;
    }
    void dfs(int64_t src, int64_t v, HostPath& p, std::vector<int64_t>& pathNodes,
        PathSemantic sem, int64_t lb, int64_t ub, std::vector<HostPath>& out) const {
        int64_t len = p.edges.size();
        if (len >= lb && target(v)) {
            HostPath q = p;
            q.dst = v;
            out.push_back(q);
        }
        if (len >= ub) return;
        if (len > 0) {
            if (!nodeMask.empty() && !nodeMask[v]) return;
            if (sem == PathSemantic::ACYCLIC && v == src) return;
        }
        for (auto& s : steps(v)) {
            if (sem == PathSemantic::TRAIL &&
                std::find(p.edges.begin(), p.edges.end(), s.edge) != p.edges.end())
                continue;
            if (sem == PathSemantic::ACYCLIC && s.to != src &&
                std::find(pathNodes.begin() + 1, pathNodes.end(), s.to) != pathNodes.end())
                continue;
            if (len > 0) p.nodes.push_back(v);
            p.edges.push_back(s.edge);
            p.forward.push_back(s.forward);
            p.cost += weights.empty() ? 0 : weights[s.edge];
            pathNodes.push_back(s.to);
            dfs(src, s.to, p, pathNodes, sem, lb, ub, out);
            pathNodes.pop_back();
            p.cost -= weights.empty() ? 0 : weights[s.edge];
            p.forward.pop_back();
            p.edges.pop_back();
            if (len > 0) p.nodes.pop_back();
        }
    }

    // BFS distances with intermediate node mask (dist[src] = 0).
    std::map<int64_t, int64_t> bfs(int64_t src, int64_t ub) const {
        std::map<int64_t, int64_t> dist{{src, 0}};
        std::vector<int64_t> frontier{src};
        for (int64_t level = 1; level <= ub && !frontier.empty(); level++) {
            std::vector<int64_t> next;
            for (int64_t v : frontier) {
                if (level > 1 && !nodeMask.empty() && !nodeMask[v]) continue;
                for (auto& s : steps(v)) {
                    if (!dist.count(s.to)) {
                        dist[s.to] = level;
                        next.push_back(s.to);
                    }
                }
            }
            frontier = next;
        }
        return dist;
    }

    // Minimum cost over paths with at most ub edges (Bellman-Ford by hops, Jacobi style).
    std::map<int64_t, double> bellmanFord(int64_t src, int64_t ub) const {
        std::map<int64_t, double> d{{src, 0.0}};
        std::set<int64_t> frontier{src};
        for (int64_t k = 1; k <= ub && !frontier.empty(); k++) {
            auto next = d;
            std::set<int64_t> improved;
            for (int64_t v : frontier) {
                if (k > 1 && !nodeMask.empty() && !nodeMask[v]) continue;
                for (auto& s : steps(v)) {
                    double nc = d.at(v) + weights[s.edge];
                    if (!next.count(s.to) || nc < next[s.to]) {
                        next[s.to] = nc;
                        improved.insert(s.to);
                    }
                }
            }
            d = next;
            frontier = improved;
        }
        return d;
    }
};

// GPU result rows.
struct GpuRow {
    int32_t row;
    int64_t dst, length, multiplicity;
    double cost;
    std::vector<int64_t> nodes, edges;
    std::vector<bool> forward;
};

std::vector<int64_t> listRow(cudf::column_view list, int i) {
    cudf::lists_column_view lv(list);
    auto offsets = columnToHost<int32_t>(lv.offsets());
    auto child = columnToHost<int64_t>(lv.child());
    return std::vector<int64_t>(child.begin() + offsets[i], child.begin() + offsets[i + 1]);
}

std::vector<GpuRow> rows(const cudf::table& t, const RecursiveOptions& o) {
    auto v = t.view();
    auto src = columnToHost<int32_t>(v.column(0));
    auto dst = columnToHost<int64_t>(v.column(1));
    auto len = columnToHost<int64_t>(v.column(2));
    auto mult = columnToHost<int64_t>(v.column(3));
    std::vector<double> cost;
    if (RecursiveColumns::isWeighted(o.mode)) cost = columnToHost<double>(v.column(4));
    std::vector<GpuRow> out;
    std::vector<int32_t> nodeOff, edgeOff;
    std::vector<int64_t> nodes, edges;
    std::vector<uint8_t> fwd;
    if (o.trackPaths) {
        cudf::lists_column_view nl(v.column(RecursiveColumns::nodes(o.mode)));
        cudf::lists_column_view el(v.column(RecursiveColumns::edges(o.mode)));
        cudf::lists_column_view fl(v.column(RecursiveColumns::forward(o.mode)));
        nodeOff = columnToHost<int32_t>(nl.offsets());
        edgeOff = columnToHost<int32_t>(el.offsets());
        nodes = columnToHost<int64_t>(nl.child());
        edges = columnToHost<int64_t>(el.child());
        fwd = columnToHost<uint8_t>(fl.child());
    }
    for (size_t i = 0; i < src.size(); i++) {
        GpuRow r{src[i], dst[i], len[i], mult[i], cost.empty() ? 0 : cost[i], {}, {}, {}};
        if (o.trackPaths) {
            r.nodes.assign(nodes.begin() + nodeOff[i], nodes.begin() + nodeOff[i + 1]);
            r.edges.assign(edges.begin() + edgeOff[i], edges.begin() + edgeOff[i + 1]);
            for (int j = edgeOff[i]; j < edgeOff[i + 1]; j++) r.forward.push_back(fwd[j] != 0);
        }
        out.push_back(r);
    }
    // Rows grouped by source row in input order.
    for (size_t i = 1; i < out.size(); i++) EXPECT_LE(out[i - 1].row, out[i].row);
    return out;
}

using CountKey = std::tuple<int32_t, int64_t, int64_t>; // row, dst, length

std::map<CountKey, int64_t> countHost(const std::vector<HostPath>& paths) {
    std::map<CountKey, int64_t> m;
    for (auto& p : paths) m[{p.row, p.dst, int64_t(p.edges.size())}]++;
    return m;
}

std::map<CountKey, int64_t> countGpu(const std::vector<GpuRow>& rows) {
    std::map<CountKey, int64_t> m;
    for (auto& r : rows) m[{r.row, r.dst, r.length}] += r.multiplicity;
    return m;
}

std::vector<HostPath> pathsGpu(const std::vector<GpuRow>& rows) {
    std::vector<HostPath> out;
    for (auto& r : rows) {
        EXPECT_EQ(r.multiplicity, 1);
        EXPECT_EQ(int64_t(r.edges.size()), r.length);
        HostPath p;
        p.row = r.row;
        p.dst = r.dst;
        p.nodes = r.nodes;
        p.edges = r.edges;
        p.forward = r.forward;
        out.push_back(p);
    }
    std::sort(out.begin(), out.end());
    return out;
}

struct DeviceGraph {
    Topology t;
    rmm::device_uvector<uint8_t> nodeMask, edgeMask, targetMask;
    rmm::device_uvector<double> weights;
    std::unique_ptr<cudf::column> nodeCol, edgeCol, targetCol;
    RecursiveGraph graph;
    MaskView target;

    DeviceGraph(const HostGraph& g, const Ref& ref)
        : t(deviceTopology(g)), nodeMask(toDevice(ref.nodeMask)), edgeMask(toDevice(ref.edgeMask)),
          targetMask(toDevice(ref.targetMask)), weights(toDevice(ref.weights)) {
        graph.forward = t.forward.view();
        graph.backward = t.backward.view();
        auto mask = [](rmm::device_uvector<uint8_t>& v) {
            MaskView m;
            if (v.size() > 0) {
                m.values = v.data();
                m.size = v.size();
            }
            return m;
        };
        graph.nodeMask = mask(nodeMask);
        graph.edgeMask = mask(edgeMask);
        target = mask(targetMask);
        graph.weights = weights.size() ? weights.data() : nullptr;
        graph.numEdgeIds = weights.size();
    }
};

// targets: empty, or one per source (the row keeps only its paths ending there).
std::vector<GpuRow> run(DeviceGraph& dg, const std::vector<int64_t>& sources, RecursiveOptions o,
    const std::vector<int64_t>& targets = {}) {
    o.targetMask = dg.target;
    // Negative values are nulls.
    struct Nullable {
        rmm::device_uvector<int64_t> data;
        rmm::device_uvector<uint32_t> mask;
        cudf::column_view view;
    };
    auto column = [](std::vector<int64_t> s) {
        std::vector<uint32_t> bits((s.size() + 31) / 32 + 1, 0);
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] >= 0) bits[i / 32] |= 1u << (i % 32);
            else s[i] = 0;
        }
        Nullable n{toDevice(s), toDevice(bits), {}};
        n.view = cudf::column_view(cudf::data_type{cudf::type_id::INT64}, int(s.size()), n.data.data(),
            n.mask.data(), -1);
        return n;
    };
    auto src = column(sources);
    if (targets.empty()) {
        return rows(*recursiveExtend(dg.graph, src.view, o), o);
    }
    auto dst = column(targets);
    return rows(*recursiveExtend(dg.graph, src.view, o, std::nullopt, &dst.view), o);
}

HostGraph kuzuProbeGraph() {
    // The graph used to probe Kuzu: 0->1, 1->2, 2->0, 1->1 (self-loop), 2->3.
    HostGraph g;
    g.numFrom = g.numTo = 4;
    g.edges = {{0, 1, 0}, {1, 2, 1}, {2, 0, 2}, {1, 1, 3}, {2, 3, 4}};
    return g;
}

} // namespace

class RecursiveTest : public GraphTest {};

// Results Kuzu 0.11.3 gives on the probe graph (row counts per query).
TEST_F(RecursiveTest, AgreesWithKuzuOnProbeGraph) {
    auto g = kuzuProbeGraph();
    Ref ref{g, Direction::FORWARD, {}, {}, {}, {}};
    DeviceGraph dg(g, ref);
    RecursiveOptions o;
    o.trackPaths = true;
    o.lowerBound = 1;
    o.upperBound = 3;
    // MATCH (a {id:0})-[e*1..3]->(b): 7 walks.
    EXPECT_EQ(run(dg, {0}, o).size(), 7u);
    // TRAIL 1..4: 8 paths.
    o.semantic = PathSemantic::TRAIL;
    o.upperBound = 4;
    auto trail = run(dg, {0}, o);
    EXPECT_EQ(trail.size(), 8u);
    // Undirected WALK 1..2 from 1: 17 paths (the self-loop counts twice per use).
    o.semantic = PathSemantic::WALK;
    o.direction = Direction::BOTH;
    o.upperBound = 2;
    EXPECT_EQ(run(dg, {1}, o).size(), 17u);
    // Undirected TRAIL 1..2 from 1: 11.
    o.semantic = PathSemantic::TRAIL;
    EXPECT_EQ(run(dg, {1}, o).size(), 11u);
    // SHORTEST 1..4 from 0: 1 (len 1), 2 (len 2 via [1]), 3 (len 3 via [1,2]).
    o = RecursiveOptions{};
    o.mode = RecursiveMode::SHORTEST;
    o.upperBound = 4;
    o.trackPaths = true;
    auto sp = run(dg, {0}, o);
    ASSERT_EQ(sp.size(), 3u);
    std::map<int64_t, std::vector<int64_t>> nodesByDst;
    for (auto& r : sp) nodesByDst[r.dst] = r.nodes;
    EXPECT_EQ(nodesByDst[1], (std::vector<int64_t>{}));
    EXPECT_EQ(nodesByDst[2], (std::vector<int64_t>{1}));
    EXPECT_EQ(nodesByDst[3], (std::vector<int64_t>{1, 2}));
    // WALK 0..2 from 0: the source itself (len 0) plus 3 walks.
    o = RecursiveOptions{};
    o.lowerBound = 0;
    o.upperBound = 2;
    o.trackPaths = true;
    auto zero = run(dg, {0}, o);
    EXPECT_EQ(zero.size(), 4u);
    EXPECT_EQ(zero[0].length, 0);
    EXPECT_EQ(zero[0].dst, 0);
}

// ACYCLIC on a graph without self-loops: 0->1, 1->2, 2->0, 2->1.
TEST_F(RecursiveTest, AcyclicClosesCyclesOnlyAtTheSource) {
    HostGraph g;
    g.numFrom = g.numTo = 3;
    g.edges = {{0, 1, 0}, {1, 2, 1}, {2, 0, 2}, {2, 1, 3}};
    Ref ref{g, Direction::FORWARD, {}, {}, {}, {}};
    DeviceGraph dg(g, ref);
    RecursiveOptions o;
    o.semantic = PathSemantic::ACYCLIC;
    o.upperBound = 5;
    o.trackPaths = true;
    auto r = run(dg, {0}, o);
    // 0->1, 0->1->2, 0->1->2->0 (closes at the source). Not 0->1->2->1 (repeats 1).
    ASSERT_EQ(r.size(), 3u);
    std::set<std::vector<int64_t>> edges;
    for (auto& x : r) edges.insert(x.edges);
    EXPECT_EQ(edges, (std::set<std::vector<int64_t>>{{0}, {0, 1}, {0, 1, 2}}));
}

TEST_F(RecursiveTest, RecursiveFiltersOnIntermediateNodesAndAllRels) {
    // Kuzu probe: 0->1 w1, 1->2 w1, 2->3 w1, 0->3 w10, 0->2 w2, 3->4 w0;
    // (r, n | WHERE r.w < 5 AND n.id <> 1), 1..2 from 0 -> 1 (len 1), 2 (len 1), 3 (len 2 via 2).
    HostGraph g;
    g.numFrom = g.numTo = 5;
    g.edges = {{0, 1, 0}, {1, 2, 1}, {2, 3, 2}, {0, 3, 3}, {0, 2, 4}, {3, 4, 5}};
    Ref ref{g, Direction::FORWARD, {1, 0, 1, 1, 1}, {1, 1, 1, 0, 1, 1}, {}, {}};
    DeviceGraph dg(g, ref);
    RecursiveOptions o;
    o.upperBound = 2;
    o.trackPaths = true;
    auto r = run(dg, {0}, o);
    std::set<std::tuple<int64_t, int64_t>> got;
    for (auto& x : r) got.insert({x.dst, x.length});
    EXPECT_EQ(got, (std::set<std::tuple<int64_t, int64_t>>{{1, 1}, {2, 1}, {3, 2}}));
}

TEST_F(RecursiveTest, WeightedShortestOnKuzuProbe) {
    HostGraph g;
    g.numFrom = g.numTo = 5;
    g.edges = {{0, 1, 0}, {1, 2, 1}, {2, 3, 2}, {0, 3, 3}, {0, 2, 4}, {3, 4, 5}};
    Ref ref{g, Direction::FORWARD, {}, {}, {}, {1, 1, 1, 10, 2, 0}};
    DeviceGraph dg(g, ref);
    RecursiveOptions o;
    o.mode = RecursiveMode::WEIGHTED_SHORTEST;
    o.trackPaths = true;
    auto r = run(dg, {0}, o);
    std::map<int64_t, std::tuple<int64_t, double, std::vector<int64_t>>> byDst;
    for (auto& x : r) byDst[x.dst] = {x.length, x.cost, x.nodes};
    ASSERT_EQ(byDst.size(), 4u);
    EXPECT_EQ(byDst[1], std::make_tuple(int64_t(1), 1.0, std::vector<int64_t>{}));
    EXPECT_EQ(byDst[2], std::make_tuple(int64_t(1), 2.0, std::vector<int64_t>{}));
    EXPECT_EQ(byDst[3], std::make_tuple(int64_t(2), 3.0, std::vector<int64_t>{2}));
    EXPECT_EQ(byDst[4], std::make_tuple(int64_t(3), 3.0, std::vector<int64_t>{2, 3}));
    // Hop-bounded: with at most 2 edges, 4 is only reachable via 0->3->4 (cost 10).
    o.upperBound = 2;
    r = run(dg, {0}, o);
    for (auto& x : r) {
        if (x.dst == 4) {
            EXPECT_EQ(x.cost, 10.0);
            EXPECT_EQ(x.length, 2);
            EXPECT_EQ(x.edges, (std::vector<int64_t>{3, 5}));
        }
    }
    // ALL WSHORTEST (Kuzu: 7 rows, e.g. 2 via [1] and directly, both cost 2).
    o.upperBound = 30;
    o.mode = RecursiveMode::ALL_WEIGHTED_SHORTEST;
    r = run(dg, {0}, o);
    EXPECT_EQ(r.size(), 7u);
    o.trackPaths = false;
    r = run(dg, {0}, o);
    int64_t total = 0;
    for (auto& x : r) total += x.multiplicity;
    EXPECT_EQ(total, 7);
}

TEST_F(RecursiveTest, NegativeWeightsRejected) {
    HostGraph g;
    g.numFrom = g.numTo = 2;
    g.edges = {{0, 1, 0}};
    Ref ref{g, Direction::FORWARD, {}, {}, {}, {-1.0}};
    DeviceGraph dg(g, ref);
    RecursiveOptions o;
    o.mode = RecursiveMode::WEIGHTED_SHORTEST;
    EXPECT_THROW(run(dg, {0}, o), RuntimeException);
}

// Random small multigraphs with self-loops vs exhaustive host enumeration, all modes, all
// directions, with and without masks and path tracking, many sources (repeated and null) at once.
namespace {
// withTargets: every source row also has a target (some null, some shared), and only the paths
// ending there are expected: what the plain call gives, filtered.
void randomVsHost(bool withTargets = false) {
    // GG_TRIALS / GG_SEED widen the search when debugging.
    int trials = getenv("GG_TRIALS") ? atoi(getenv("GG_TRIALS")) : 60;
    std::mt19937 rng(getenv("GG_SEED") ? atoi(getenv("GG_SEED")) : 42);
    for (int trial = 0; trial < trials; trial++) {
        int64_t n = 3 + rng() % 5;
        int64_t m = 1 + rng() % 9;
        auto g = randomGraph(n, n, m, rng());
        Ref ref{g, Direction(trial % 3), {}, {}, {}, {}};
        bool masks = trial % 4 >= 2;
        if (masks) {
            ref.nodeMask.resize(n);
            for (auto& x : ref.nodeMask) x = rng() % 4 != 0;
            ref.edgeMask.resize(m);
            for (auto& x : ref.edgeMask) x = rng() % 5 != 0;
            ref.targetMask.resize(n);
            for (auto& x : ref.targetMask) x = rng() % 3 != 0;
        }
        ref.weights.resize(m);
        for (auto& w : ref.weights) w = double(rng() % 4); // ties and zero weights
        DeviceGraph dg(g, ref);
        std::vector<int64_t> sources;
        for (int i = 0; i < 6; i++) sources.push_back(int64_t(rng() % n));
        sources.push_back(-1); // null
        sources.push_back(sources[0]);
        std::vector<int64_t> targets;
        if (withTargets) {
            for (size_t i = 0; i < sources.size(); i++) {
                targets.push_back(rng() % 6 == 0 ? -1 : int64_t(rng() % n));
            }
            targets[1] = sources[1] >= 0 ? sources[1] : targets[1]; // a row asking for its own source
        }
        auto keepWanted = [&](std::vector<HostPath>& paths) {
            if (withTargets) {
                std::erase_if(paths, [&](const HostPath& p) { return targets[size_t(p.row)] != p.dst; });
            }
        };
        int64_t lb = rng() % 2, ub = 1 + rng() % 4;
        SCOPED_TRACE(testing::Message() << "trial " << trial << " n " << n << " m " << m << " lb "
                                        << lb << " ub " << ub << " dir " << int(ref.dir));
        for (auto sem : {PathSemantic::WALK, PathSemantic::TRAIL, PathSemantic::ACYCLIC}) {
            auto host = ref.allPaths(sources, sem, lb, ub);
            keepWanted(host);
            for (bool track : {false, true}) {
                RecursiveOptions o;
                o.semantic = sem;
                o.direction = ref.dir;
                o.lowerBound = lb;
                o.upperBound = ub;
                o.trackPaths = track;
                auto gpu = run(dg, sources, o, targets);
                SCOPED_TRACE(testing::Message() << "semantic " << int(sem) << " track " << track);
                EXPECT_EQ(countGpu(gpu), countHost(host));
                if (track) {
                    auto h = host;
                    std::sort(h.begin(), h.end());
                    EXPECT_EQ(pathsGpu(gpu), h);
                }
            }
        }
        // SHORTEST / ALL SHORTEST: lb in {0, 1}.
        for (bool track : {false, true}) {
            RecursiveOptions o;
            o.direction = ref.dir;
            o.lowerBound = lb;
            o.upperBound = ub;
            o.trackPaths = track;
            o.mode = RecursiveMode::SHORTEST;
            auto sp = run(dg, sources, o, targets);
            // The hash-table BFS (used when the dense bitmap would not fit) gives the same.
            const char* denseBefore = getenv("GG_RECURSIVE_DENSE");
            setenv("GG_RECURSIVE_DENSE", "0", 1);
            auto spHash = run(dg, sources, o, targets);
            if (!denseBefore) unsetenv("GG_RECURSIVE_DENSE");
            EXPECT_EQ(countGpu(spHash), countGpu(sp));
            o.mode = RecursiveMode::ALL_SHORTEST;
            auto asp = run(dg, sources, o, targets);
            // Expected: every walk whose length equals the BFS distance.
            std::vector<HostPath> shortest;
            auto walks = ref.allPaths(sources, PathSemantic::WALK, lb, ub);
            std::map<int32_t, std::map<int64_t, int64_t>> dist;
            for (size_t r = 0; r < sources.size(); r++) {
                if (sources[r] >= 0) dist[r] = ref.bfs(sources[r], ub);
            }
            for (auto& p : walks) {
                if (dist[p.row].count(p.dst) && dist[p.row][p.dst] == int64_t(p.edges.size()))
                    shortest.push_back(p);
            }
            keepWanted(shortest);
            SCOPED_TRACE(testing::Message() << "shortest track " << track);
            EXPECT_EQ(countGpu(asp), countHost(shortest));
            if (track) {
                std::sort(shortest.begin(), shortest.end());
                EXPECT_EQ(pathsGpu(asp), shortest);
            }
            // SHORTEST: one row per reachable (row, dst) with the right length; paths valid.
            std::map<CountKey, int64_t> expected;
            for (auto& [k, c] : countHost(shortest)) expected[k] = 1;
            EXPECT_EQ(countGpu(sp), expected);
            if (track) {
                std::set<HostPath> valid(shortest.begin(), shortest.end());
                for (auto& p : pathsGpu(sp)) EXPECT_TRUE(valid.count(p));
            }
        }
        // WSHORTEST / ALL WSHORTEST (lb <= 1).
        for (bool track : {false, true}) {
            RecursiveOptions o;
            o.direction = ref.dir;
            o.lowerBound = lb;
            o.upperBound = ub;
            o.trackPaths = track;
            o.mode = RecursiveMode::WEIGHTED_SHORTEST;
            auto wsp = run(dg, sources, o, targets);
            o.mode = RecursiveMode::ALL_WEIGHTED_SHORTEST;
            auto awsp = run(dg, sources, o, targets);
            auto walks = ref.allPaths(sources, PathSemantic::WALK, lb, ub);
            std::map<int32_t, std::map<int64_t, double>> best;
            for (size_t r = 0; r < sources.size(); r++) {
                if (sources[r] >= 0) best[r] = ref.bellmanFord(sources[r], ub);
            }
            // Minimum-cost paths that do not come back to their source (like SHORTEST).
            std::vector<HostPath> minimal;
            for (auto& p : walks) {
                int64_t s = sources[p.row];
                bool back = !p.edges.empty() &&
                            (p.dst == s || std::find(p.nodes.begin(), p.nodes.end(), s) !=
                                               p.nodes.end());
                if (!back && best[p.row].count(p.dst) && best[p.row][p.dst] == p.cost)
                    minimal.push_back(p);
            }
            keepWanted(minimal);
            SCOPED_TRACE(testing::Message() << "weighted track " << track);
            EXPECT_EQ(countGpu(awsp), countHost(minimal));
            if (track) {
                std::sort(minimal.begin(), minimal.end());
                EXPECT_EQ(pathsGpu(awsp), minimal);
            }
            // WSHORTEST: one row per (row, dst) with the minimum cost.
            std::set<std::pair<int32_t, int64_t>> expectedPairs;
            for (auto& p : minimal) expectedPairs.insert({p.row, p.dst});
            std::set<std::pair<int32_t, int64_t>> gotPairs;
            for (auto& r : wsp) {
                EXPECT_TRUE(gotPairs.insert({r.row, r.dst}).second);
                EXPECT_EQ(r.cost, best[r.row][r.dst]);
            }
            EXPECT_EQ(gotPairs, expectedPairs);
            if (track) {
                std::set<HostPath> valid(minimal.begin(), minimal.end());
                for (auto& p : pathsGpu(wsp)) EXPECT_TRUE(valid.count(p));
            }
        }
    }
}

} // namespace

TEST_F(RecursiveTest, RandomVsHost) {
    randomVsHost();
}

// Hash tables instead of the dense per-group arrays give the same results.
TEST_F(RecursiveTest, HashTablesVsHost) {
    setenv("GG_RECURSIVE_DENSE", "0", 1);
    setenv("GG_TRIALS", "25", 1);
    randomVsHost();
    unsetenv("GG_RECURSIVE_DENSE");
    unsetenv("GG_TRIALS");
}

// Levels processed in pieces of a few candidate edges give the same results.
TEST_F(RecursiveTest, TinyPiecesVsHost) {
    setenv("GG_RECURSIVE_PIECE", "3", 1);
    setenv("GG_TRIALS", "25", 1);
    randomVsHost();
    unsetenv("GG_RECURSIVE_PIECE");
    unsetenv("GG_TRIALS");
}

// Per-row targets: each row gets its paths to its own target, a source shared by several rows is
// computed once, and stopping early (BFS after the last target's level, the weighted search when
// nothing cheaper than the dearest target is left) changes no answer: lengths, costs, counts of
// tied paths and the paths themselves equal the full run's, in every mode.
TEST_F(RecursiveTest, RowTargetsVsHost) {
    randomVsHost(true);
    setenv("GG_RECURSIVE_DENSE", "0", 1);
    setenv("GG_TRIALS", "25", 1);
    randomVsHost(true);
    unsetenv("GG_RECURSIVE_DENSE");
    setenv("GG_RECURSIVE_PIECE", "3", 1);
    randomVsHost(true);
    unsetenv("GG_RECURSIVE_PIECE");
    unsetenv("GG_TRIALS");
}

// The same on graphs deep enough for the early stop to cut most of the search: with targets the
// rows are those of the full run that end at each row's target (lengths, costs, numbers of tied
// paths, and for the ALL modes the paths).
TEST_F(RecursiveTest, RowTargetsEqualFilteredFullRun) {
    std::mt19937 rng(11);
    for (int trial = 0; trial < 3; trial++) {
        const int64_t n = 150 + rng() % 100;
        const int64_t m = n * (2 + trial % 3);
        auto g = randomGraph(n, n, m, rng());
        Ref ref{g, Direction(trial % 3), {}, {}, {}, {}};
        ref.weights.resize(m);
        for (auto& w : ref.weights) w = double(rng() % 5); // ties and zero weights
        DeviceGraph dg(g, ref);
        std::vector<int64_t> sources, targets;
        for (int i = 0; i < 40; i++) {
            sources.push_back(i % 4 == 0 ? 3 : int64_t(rng() % 6)); // few distinct sources, many targets
            targets.push_back(i % 9 == 0 ? -1 : i % 7 == 0 ? sources.back() : int64_t(rng() % n));
        }
        using Key = std::tuple<int32_t, int64_t, int64_t, int64_t, double>; // row, dst, length, multiplicity, cost
        for (auto mode : {RecursiveMode::SHORTEST, RecursiveMode::ALL_SHORTEST, RecursiveMode::WEIGHTED_SHORTEST,
                 RecursiveMode::ALL_WEIGHTED_SHORTEST, RecursiveMode::ALL_PATHS}) {
            for (bool track : {false, true}) {
                RecursiveOptions o;
                o.mode = mode;
                o.direction = ref.dir;
                o.lowerBound = trial % 2;
                o.upperBound = mode == RecursiveMode::ALL_PATHS ? 3 : 30;
                o.trackPaths = track;
                if (track && mode != RecursiveMode::SHORTEST && mode != RecursiveMode::WEIGHTED_SHORTEST && mode != RecursiveMode::ALL_PATHS) {
                    o.upperBound = 8; // tied paths through zero-weight cycles grow with the bound
                }
                SCOPED_TRACE(testing::Message() << "trial " << trial << " mode " << int(mode) << " track " << track);
                auto full = run(dg, sources, o);
                auto got = run(dg, sources, o, targets);
                std::erase_if(full, [&](const GpuRow& r) { return targets[size_t(r.row)] != r.dst; });
                auto keys = [&](const std::vector<GpuRow>& rows) {
                    std::multiset<Key> out;
                    for (const auto& r : rows) out.insert({r.row, r.dst, r.length, r.multiplicity, r.cost});
                    return out;
                };
                EXPECT_EQ(keys(got), keys(full));
                EXPECT_FALSE(got.empty());
                const bool onePath = mode == RecursiveMode::SHORTEST || mode == RecursiveMode::WEIGHTED_SHORTEST;
                if (track && !onePath) { // which of several equal paths SHORTEST returns is not specified
                    EXPECT_EQ(pathsGpu(got), pathsGpu(full));
                }
            }
        }
    }
}

// A point-to-point search stops when the target's answer is final: for a near target it looks at a
// small part of the edges the single-source run looks at, and returns that run's row for the target.
// (WSHORTEST from one node to one node used to cost as much as to every node.)
TEST_F(RecursiveTest, PointToPointStopsEarly) {
    const int64_t n = 20000, m = 100000;
    auto g = randomGraph(n, n, m, 5);
    Ref ref{g, Direction::FORWARD, {}, {}, {}, {}};
    ref.weights.resize(m);
    std::mt19937 rng(5);
    for (auto& w : ref.weights) w = double(1 + rng() % 100);
    DeviceGraph dg(g, ref);
    const std::vector<int64_t> source{17};
    for (auto mode : {RecursiveMode::SHORTEST, RecursiveMode::ALL_SHORTEST, RecursiveMode::WEIGHTED_SHORTEST,
             RecursiveMode::ALL_WEIGHTED_SHORTEST}) {
        SCOPED_TRACE(testing::Message() << "mode " << int(mode));
        const bool weighted = RecursiveColumns::isWeighted(mode);
        RecursiveOptions o;
        o.mode = mode;
        int64_t fullWork = 0;
        o.candidateEdges = &fullWork;
        auto full = run(dg, source, o);
        ASSERT_GT(full.size(), size_t(n / 2));
        // The nearest, a middle and the farthest destination (by cost, or by length).
        std::sort(full.begin(), full.end(), [&](const GpuRow& a, const GpuRow& b) {
            return weighted ? std::tie(a.cost, a.dst) < std::tie(b.cost, b.dst) : std::tie(a.length, a.dst) < std::tie(b.length, b.dst);
        });
        const std::vector<size_t> picks{0, full.size() / 2, full.size() - 1};
        std::vector<int64_t> work;
        for (size_t pick : picks) {
            const int64_t target = full[pick].dst;
            int64_t targetWork = 0;
            o.candidateEdges = &targetWork;
            auto got = run(dg, source, o, {target});
            std::vector<GpuRow> expected;
            for (const auto& r : full) {
                if (r.dst == target) expected.push_back(r);
            }
            ASSERT_EQ(got.size(), expected.size());
            for (size_t i = 0; i < got.size(); i++) {
                EXPECT_EQ(got[i].dst, expected[i].dst);
                EXPECT_EQ(got[i].length, expected[i].length);
                EXPECT_EQ(got[i].multiplicity, expected[i].multiplicity);
                EXPECT_EQ(got[i].cost, expected[i].cost);
            }
            work.push_back(targetWork);
        }
        EXPECT_LT(work[0] * 50, fullWork) << "nearest: " << work[0] << " of " << fullWork;
        EXPECT_LT(work[1] * 10, fullWork * 9) << "middle: " << work[1] << " of " << fullWork;
        EXPECT_LE(work[2], fullWork);
        std::printf("  mode %d: candidate edges full %lld, to the nearest %lld, a middle %lld, the farthest %lld\n", int(mode),
            (long long)fullWork, (long long)work[0], (long long)work[1], (long long)work[2]);
    }
}

TEST_F(RecursiveTest, InternalIdsAndUnifiedGraph) {
    // Node tables 3 (2 nodes) and 4 (2 nodes); rel table 7: 3->4, rel table 8: 4->3.
    // Unified vertices: table 3 -> [0, 2), table 4 -> [2, 4); edges: table 7 -> [0, 2),
    // table 8 -> [2, 3).
    HostGraph r7;
    r7.numFrom = 2;
    r7.numTo = 2;
    r7.edges = {{0, 1, 0}, {1, 0, 1}};
    HostGraph r8;
    r8.numFrom = 2;
    r8.numTo = 2;
    r8.edges = {{1, 1, 0}};
    auto t7 = deviceTopology(r7);
    auto t8 = deviceTopology(r8);
    auto unified = buildUnifiedTopology({{&t7, 0, 2, 0}, {&t8, 2, 0, 2}}, 4);
    RecursiveGraph g;
    g.forward = unified.forward.view();
    g.backward = unified.backward.view();
    RecursiveIds ids{IdSpace{{3, 4}, {0, 2, 4}}, IdSpace{{7, 8}, {0, 2, 3}}};
    RecursiveOptions o;
    o.upperBound = 3;
    o.trackPaths = true;
    auto src = toColumn(std::vector<int64_t>{makeInternalId(3, 0), makeInternalId(9, 0)});
    auto t = recursiveExtend(g, src->view(), o, ids);
    auto rs = rows(*t, o);
    // From 3:0: ->4:1 (7:0), ->4:1->3:1 (8:0), ->4:1->3:1->4:0 (7:1).
    ASSERT_EQ(rs.size(), 3u);
    EXPECT_EQ(rs[0].dst, makeInternalId(4, 1));
    EXPECT_EQ(rs[0].edges, (std::vector<int64_t>{makeInternalId(7, 0)}));
    EXPECT_EQ(rs[1].dst, makeInternalId(3, 1));
    EXPECT_EQ(rs[1].nodes, (std::vector<int64_t>{makeInternalId(4, 1)}));
    EXPECT_EQ(rs[2].dst, makeInternalId(4, 0));
    EXPECT_EQ(rs[2].edges,
        (std::vector<int64_t>{makeInternalId(7, 0), makeInternalId(8, 0), makeInternalId(7, 1)}));
    // ID translation helpers.
    auto local = toLocalIds(src->view(), ids.vertices);
    EXPECT_EQ(local->null_count(), 1);
    EXPECT_EQ(columnToHost<int64_t>(local->view())[0], 0);
    auto back = toInternalIds(toColumn(std::vector<int64_t>{3, 0, 7})->view(), ids.vertices);
    auto h = columnToHost<int64_t>(back->view());
    EXPECT_EQ(h[0], makeInternalId(4, 1));
    EXPECT_EQ(h[1], makeInternalId(3, 0));
    EXPECT_EQ(back->null_count(), 1);
}

// A larger batched BFS: many sources at once vs per-source host BFS.
TEST_F(RecursiveTest, BatchedShortestLarge) {
    auto g = randomGraph(3000, 3000, 12000, 9, false);
    Ref ref{g, Direction::FORWARD, {}, {}, {}, {}};
    DeviceGraph dg(g, ref);
    std::vector<int64_t> sources;
    std::mt19937 rng(3);
    for (int i = 0; i < 64; i++) sources.push_back(rng() % 3000);
    RecursiveOptions o;
    o.mode = RecursiveMode::SHORTEST;
    o.upperBound = 30;
    auto gpu = run(dg, sources, o);
    std::map<CountKey, int64_t> expected;
    for (size_t r = 0; r < sources.size(); r++) {
        for (auto& [v, d] : ref.bfs(sources[r], 30)) {
            if (d >= 1) expected[{int32_t(r), v, d}] = 1;
        }
    }
    EXPECT_EQ(countGpu(gpu), expected);
}
