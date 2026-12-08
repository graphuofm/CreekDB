#include <functional>
#include <map>
#include <numeric>
#include <set>

#include "creekdb/exception.h"
#include "graph/algorithms.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

struct Holder {
    Topology t;
    AlgoGraph g;
    explicit Holder(const HostGraph& h) : t(deviceTopology(h)) {
        g.forward = t.forward.view();
        g.backward = t.backward.view();
    }
};

HostGraph graphOf(int64_t n, std::vector<std::pair<int64_t, int64_t>> edges) {
    HostGraph g;
    g.numFrom = g.numTo = n;
    for (size_t i = 0; i < edges.size(); i++) {
        g.edges.push_back({edges[i].first, edges[i].second, int64_t(i)});
    }
    return g;
}

// Kuzu probe graph 1: 0->1, 1->2, 2->0, 2->3, 3->4, 4->3, 1->1; 5 isolated.
HostGraph probe1() {
    return graphOf(6, {{0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 3}, {1, 1}});
}
// Kuzu probe graph 2: 0->1 twice, 1->0, 2->2, 2->3, 3->4, 4->2, 5->5; 6 isolated.
HostGraph probe2() {
    return graphOf(7, {{0, 1}, {0, 1}, {1, 0}, {2, 2}, {2, 3}, {3, 4}, {4, 2}, {5, 5}});
}

std::vector<int64_t> nodes(const cudf::table& t) {
    return columnToHost<int64_t>(t.view().column(0));
}
template <typename T>
std::vector<T> col(const cudf::table& t, int c) {
    return columnToHost<T>(t.view().column(c));
}

void expectNear(const std::vector<double>& got, const std::vector<double>& want, double eps) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); i++) EXPECT_NEAR(got[i], want[i], eps) << "at " << i;
}

// Host references.
std::vector<int64_t> hostWcc(const HostGraph& g) {
    std::vector<int64_t> parent(g.numFrom);
    std::iota(parent.begin(), parent.end(), 0);
    std::function<int64_t(int64_t)> find = [&](int64_t x) {
        return parent[x] == x ? x : parent[x] = find(parent[x]);
    };
    for (auto& e : g.edges) {
        int64_t a = find(e.src), b = find(e.dst);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
    std::vector<int64_t> out(g.numFrom);
    for (int64_t v = 0; v < g.numFrom; v++) out[v] = find(v);
    return out;
}

std::vector<int64_t> hostScc(const HostGraph& g) {
    int64_t n = g.numFrom;
    std::vector<std::vector<int64_t>> adj(n), radj(n);
    for (auto& e : g.edges) {
        adj[e.src].push_back(e.dst);
        radj[e.dst].push_back(e.src);
    }
    // Reachability closure (small graphs).
    auto reach = [&](const std::vector<std::vector<int64_t>>& a, int64_t s) {
        std::vector<bool> seen(n);
        std::vector<int64_t> st{s};
        seen[s] = true;
        while (!st.empty()) {
            int64_t v = st.back();
            st.pop_back();
            for (int64_t u : a[v])
                if (!seen[u]) seen[u] = true, st.push_back(u);
        }
        return seen;
    };
    std::vector<int64_t> out(n, -1);
    for (int64_t v = 0; v < n; v++) {
        if (out[v] >= 0) continue;
        auto f = reach(adj, v), b = reach(radj, v);
        for (int64_t u = 0; u < n; u++)
            if (f[u] && b[u]) out[u] = v;
    }
    return out;
}

std::vector<int64_t> hostCore(const HostGraph& g) {
    int64_t n = g.numFrom;
    std::vector<int64_t> deg(n, 0), core(n, 0);
    std::vector<std::vector<int64_t>> nbr(n);
    for (auto& e : g.edges) {
        deg[e.src]++;
        deg[e.dst]++;
        nbr[e.src].push_back(e.dst);
        nbr[e.dst].push_back(e.src);
    }
    std::vector<bool> removed(n);
    int64_t left = n, k = 0;
    while (left > 0) {
        bool any = false;
        for (int64_t v = 0; v < n; v++) {
            if (!removed[v] && deg[v] <= k) {
                removed[v] = true;
                core[v] = k;
                left--;
                any = true;
                for (int64_t u : nbr[v])
                    if (!removed[u]) deg[u]--;
            }
        }
        if (!any) k++;
    }
    return core;
}

} // namespace

class AlgorithmsTest : public GraphTest {};

TEST_F(AlgorithmsTest, PageRankMatchesKuzu) {
    Holder h(probe1());
    auto t = pageRank(h.g);
    EXPECT_EQ(nodes(*t), (std::vector<int64_t>{0, 1, 2, 3, 4, 5}));
    expectNear(col<double>(*t, 1), {0.059400, 0.131405, 0.080887, 0.291611, 0.270030, 0.025000},
        1e-6);
    PageRankOptions o;
    o.dampingFactor = 0.5;
    o.maxIterations = 100;
    o.normalizeInitial = false;
    expectNear(col<double>(*pageRank(h.g, o), 1),
        {0.695652, 1.130435, 0.782609, 1.260870, 1.130435, 0.5}, 1e-6);
    o = PageRankOptions{};
    o.maxIterations = 1;
    expectNear(col<double>(*pageRank(h.g, o), 1), std::vector<double>(6, 1.0 / 6), 1e-9);
    o.maxIterations = 2;
    expectNear(col<double>(*pageRank(h.g, o), 1),
        {0.095833, 0.237500, 0.095833, 0.237500, 0.166667, 0.025000}, 1e-6);
    o.maxIterations = 1000;
    o.tolerance = 0.01;
    expectNear(col<double>(*pageRank(h.g, o), 1),
        {0.059478, 0.131628, 0.081018, 0.291988, 0.269221, 0.025}, 1e-6);
    Holder h2(probe2());
    expectNear(col<double>(*pageRank(h2.g), 1),
        {0.142857, 0.142857, 0.205738, 0.108870, 0.113964, 0.142857, 0.021429}, 1e-6);
}

TEST_F(AlgorithmsTest, ComponentsCoresCommunitiesMatchKuzu) {
    Holder h(probe1());
    EXPECT_EQ(col<int64_t>(*weaklyConnectedComponents(h.g), 1),
        (std::vector<int64_t>{0, 0, 0, 0, 0, 5}));
    EXPECT_EQ(col<int64_t>(*stronglyConnectedComponents(h.g), 1),
        (std::vector<int64_t>{0, 0, 0, 3, 3, 5}));
    EXPECT_EQ(col<int64_t>(*kCoreDecomposition(h.g), 1), (std::vector<int64_t>{2, 2, 2, 2, 2, 0}));
    double q = 0;
    EXPECT_EQ(col<int64_t>(*louvain(h.g, {}, &q), 1), (std::vector<int64_t>{0, 0, 0, 1, 1, -1}));
    EXPECT_GT(q, 0.0);
    Holder h2(probe2());
    EXPECT_EQ(col<int64_t>(*kCoreDecomposition(h2.g), 1),
        (std::vector<int64_t>{3, 3, 2, 2, 2, 2, 0}));
    EXPECT_EQ(col<int64_t>(*louvain(h2.g), 1), (std::vector<int64_t>{0, 0, 1, 1, 1, 2, -1}));
    EXPECT_EQ(col<int64_t>(*weaklyConnectedComponents(h2.g), 1),
        (std::vector<int64_t>{0, 0, 2, 2, 2, 5, 6}));
    EXPECT_EQ(col<int64_t>(*leiden(h2.g), 1), (std::vector<int64_t>{0, 0, 1, 1, 1, 2, -1}));
}

TEST_F(AlgorithmsTest, RandomComponentsAndCoresVsHost) {
    for (int trial = 0; trial < 12; trial++) {
        int64_t n = 50 + trial * 40;
        auto g = randomGraph(n, n, n + trial * 30, 500 + trial);
        Holder h(g);
        SCOPED_TRACE(trial);
        EXPECT_EQ(col<int64_t>(*weaklyConnectedComponents(h.g), 1), hostWcc(g));
        EXPECT_EQ(col<int64_t>(*stronglyConnectedComponents(h.g), 1), hostScc(g));
        EXPECT_EQ(col<int64_t>(*kCoreDecomposition(h.g), 1), hostCore(g));
    }
}

TEST_F(AlgorithmsTest, MasksDirectionAndIds) {
    // 0->1->2->3; vertex 2 masked out; output as INTERNAL_IDs of table 5.
    Holder h(graphOf(4, {{0, 1}, {1, 2}, {2, 3}}));
    std::vector<uint8_t> vm{1, 1, 0, 1};
    auto mask = toDevice(vm);
    h.g.vertexMask = MaskView{mask.data(), nullptr, 4};
    h.g.vertices = IdSpace::single(5, 4);
    auto t = weaklyConnectedComponents(h.g);
    EXPECT_EQ(nodes(*t), (std::vector<int64_t>{makeInternalId(5, 0), makeInternalId(5, 1),
                             makeInternalId(5, 3)}));
    EXPECT_EQ(col<int64_t>(*t, 1), (std::vector<int64_t>{0, 0, 3}));
    // PageRank over 3 vertices: N = 3.
    auto pr = col<double>(*pageRank(h.g), 1);
    EXPECT_NEAR(pr[0], 0.15 / 3, 1e-12);
    // Edge mask drops 0->1; BACKWARD reverses.
    Holder h2(graphOf(3, {{0, 1}, {1, 2}}));
    std::vector<uint8_t> em{0, 1};
    auto emask = toDevice(em);
    h2.g.edgeMask = MaskView{emask.data(), nullptr, 2};
    EXPECT_EQ(col<int64_t>(*weaklyConnectedComponents(h2.g), 1), (std::vector<int64_t>{0, 1, 1}));
    h2.g.edgeMask = MaskView{};
    h2.g.direction = Direction::BACKWARD;
    auto b = bfs(h2.g, 2);
    EXPECT_EQ(col<int64_t>(*b, 1), (std::vector<int64_t>{2, 1, 0}));
    EXPECT_EQ(col<int64_t>(*b, 2)[1], 2);
    h2.g.direction = Direction::BOTH;
    auto both = bfs(h2.g, 1);
    EXPECT_EQ(col<int64_t>(*both, 1), (std::vector<int64_t>{1, 0, 1}));
    // Projected graph export.
    auto proj = project(h.g);
    EXPECT_EQ(proj.numVertices, 3);
    EXPECT_EQ(toHost(proj.originalVertex), (std::vector<int64_t>{0, 1, 3}));
    EXPECT_EQ(proj.topology.forward.numEdges(), 1);
    auto edges = toEdgeTable(h2.t.forward.view());
    EXPECT_EQ(col<int64_t>(*edges, 0), (std::vector<int64_t>{0, 1}));
    EXPECT_EQ(col<int64_t>(*edges, 1), (std::vector<int64_t>{1, 2}));
}

TEST_F(AlgorithmsTest, BfsSsspVsHost) {
    // 0->1 (w 4), 0->2 (w 1), 2->1 (w 1), 1->3 (w 1), 4 unreachable.
    Holder h(graphOf(5, {{0, 1}, {0, 2}, {2, 1}, {1, 3}}));
    std::vector<double> w{4, 1, 1, 1};
    auto wd = toDevice(w);
    h.g.weights = wd.data();
    h.g.numEdgeIds = 4;
    auto b = bfs(h.g, 0);
    auto dist = b->view().column(1);
    EXPECT_EQ(dist.null_count(), 1);
    auto d = columnToHost<int64_t>(dist);
    EXPECT_EQ(d[0], 0);
    EXPECT_EQ(d[1], 1);
    EXPECT_EQ(d[2], 1);
    EXPECT_EQ(d[3], 2);
    auto s = sssp(h.g, 0);
    auto sd = col<double>(*s, 1);
    EXPECT_EQ(sd[1], 2.0);
    EXPECT_EQ(sd[3], 3.0);
    EXPECT_EQ(col<int64_t>(*s, 2)[1], 2);
    EXPECT_EQ(s->view().column(1).null_count(), 1);
    EXPECT_THROW(bfs(h.g, 17), RuntimeException);
}

TEST_F(AlgorithmsTest, CentralitiesTrianglesSimilarity) {
    // Directed path 0->1->2: betweenness of 1 is 1 (unnormalized).
    Holder path(graphOf(3, {{0, 1}, {1, 2}}));
    auto bc = col<double>(*betweennessCentrality(path.g, false), 1);
    EXPECT_NEAR(bc[1], 1.0, 1e-9);
    EXPECT_NEAR(bc[0], 0.0, 1e-9);
    // Triangle 0-1-2 (with a parallel edge and a self-loop) plus pendant 3.
    Holder tri(graphOf(4, {{0, 1}, {1, 2}, {2, 0}, {0, 1}, {2, 2}, {2, 3}}));
    EXPECT_EQ(col<int64_t>(*triangleCount(tri.g), 1), (std::vector<int64_t>{1, 1, 1, 0}));
    auto a = toColumn(std::vector<int64_t>{0, 0});
    auto bcol = toColumn(std::vector<int64_t>{1, 3});
    auto j = similarity(tri.g, a->view(), bcol->view(), Similarity::JACCARD);
    auto jv = col<double>(*j, 2);
    EXPECT_NEAR(jv[0], 1.0 / 3, 1e-9); // N(0) = {1, 2}, N(1) = {0, 2}
    EXPECT_NEAR(jv[1], 1.0 / 2, 1e-9); // N(3) = {2}
    auto o = similarity(tri.g, a->view(), bcol->view(), Similarity::OVERLAP);
    EXPECT_NEAR(col<double>(*o, 2)[1], 1.0, 1e-9);
    auto all = similarityAllPairs(tri.g, Similarity::JACCARD);
    // Pairs sharing a neighbor: (0,1), (0,2), (0,3), (1,2), (1,3).
    EXPECT_EQ(col<int64_t>(*all, 0), (std::vector<int64_t>{0, 0, 0, 1, 1}));
    EXPECT_EQ(col<int64_t>(*all, 1), (std::vector<int64_t>{1, 2, 3, 2, 3}));
    // HITS / Katz / eigenvector on a star 1,2,3 -> 0: 0 is the authority.
    Holder star(graphOf(4, {{1, 0}, {2, 0}, {3, 0}, {0, 1}}));
    auto hh = hits(star.g);
    auto auth = col<double>(*hh, 2);
    EXPECT_GT(auth[0], auth[1]);
    auto katz = col<double>(*katzCentrality(star.g, 0.1), 1);
    EXPECT_GT(katz[0], katz[2]);
    Holder sym(graphOf(3, {{0, 1}, {1, 0}, {1, 2}, {2, 1}}));
    auto ev = col<double>(*eigenvectorCentrality(sym.g), 1);
    EXPECT_GT(ev[1], ev[0]);
    EXPECT_NEAR(ev[0], ev[2], 1e-4);
}

TEST_F(AlgorithmsTest, SpanningForestVsKruskal) {
    std::mt19937 rng(11);
    for (int trial = 0; trial < 10; trial++) {
        int64_t n = 20 + trial * 30;
        auto g = randomGraph(n, n, 3 * n, 900 + trial);
        std::vector<double> w(g.edges.size());
        for (auto& x : w) x = double(rng() % 7); // many ties
        auto wd = toDevice(w);
        Holder h(g);
        h.g.weights = wd.data();
        h.g.numEdgeIds = w.size();
        for (bool maximum : {false, true}) {
            auto t = spanningForest(h.g, std::nullopt, maximum);
            auto ws = col<double>(*t, 3);
            double total = std::accumulate(ws.begin(), ws.end(), 0.0);
            // Kruskal.
            std::vector<size_t> order(g.edges.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                double wa = w[g.edges[a].id], wb = w[g.edges[b].id];
                return maximum ? wa > wb : wa < wb;
            });
            std::vector<int64_t> parent(n);
            std::iota(parent.begin(), parent.end(), 0);
            std::function<int64_t(int64_t)> find = [&](int64_t x) {
                return parent[x] == x ? x : parent[x] = find(parent[x]);
            };
            double expected = 0;
            int64_t count = 0;
            for (size_t i : order) {
                int64_t a = find(g.edges[i].src), b = find(g.edges[i].dst);
                if (a != b) {
                    parent[a] = b;
                    expected += w[g.edges[i].id];
                    count++;
                }
            }
            SCOPED_TRACE(testing::Message() << trial << " max " << maximum);
            EXPECT_EQ(t->num_rows(), count);
            EXPECT_DOUBLE_EQ(total, expected);
            // Tree ids are the smallest vertex of the component.
            auto wcc = hostWcc(g);
            auto src = col<int64_t>(*t, 0);
            auto tree = col<int64_t>(*t, 4);
            for (size_t i = 0; i < src.size(); i++) EXPECT_EQ(tree[i], wcc[src[i]]);
        }
    }
}

TEST_F(AlgorithmsTest, LouvainModularityOnPlantedCommunities) {
    // 8 cliques of 10 vertices joined in a ring by single edges.
    std::vector<std::pair<int64_t, int64_t>> edges;
    for (int c = 0; c < 8; c++) {
        for (int i = 0; i < 10; i++)
            for (int j = i + 1; j < 10; j++) edges.push_back({c * 10 + i, c * 10 + j});
        edges.push_back({c * 10, ((c + 1) % 8) * 10 + 1});
    }
    Holder h(graphOf(80, edges));
    double q = 0;
    auto ids = col<int64_t>(*louvain(h.g, {}, &q), 1);
    for (int c = 0; c < 8; c++)
        for (int i = 0; i < 10; i++) EXPECT_EQ(ids[c * 10 + i], ids[c * 10]);
    std::set<int64_t> distinct(ids.begin(), ids.end());
    EXPECT_EQ(distinct.size(), 8u);
    EXPECT_GT(q, 0.8);
}

TEST_F(AlgorithmsTest, EmptyGraph) {
    HostGraph g;
    Holder h(g);
    EXPECT_EQ(pageRank(h.g)->num_rows(), 0);
    EXPECT_EQ(weaklyConnectedComponents(h.g)->num_rows(), 0);
    EXPECT_EQ(stronglyConnectedComponents(h.g)->num_rows(), 0);
    EXPECT_EQ(kCoreDecomposition(h.g)->num_rows(), 0);
    EXPECT_EQ(louvain(h.g)->num_rows(), 0);
    EXPECT_EQ(spanningForest(h.g)->num_rows(), 0);
    EXPECT_EQ(triangleCount(h.g)->num_rows(), 0);
}
