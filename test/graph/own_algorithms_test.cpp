// Our WCC / SCC / BFS / SSSP / triangle count / similarity kernels (graph/own_basic.h) against host
// references on hand-made, random and power-law graphs (self-loops, parallel edges, isolated
// vertices, directed graphs in several pieces), and against the cuGraph plug-in when it is present.
// CREEKDB_OWNGRAPH_TIMING=1 also times both on a ~1M-edge power-law graph (OwnAlgorithmsTest.Timing).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <set>

#include "creekdb/exception.h"
#include "graph/algorithms.h"
#include "graph/own_basic.h"
#include "plugins/loader.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

constexpr int64_t kInf = std::numeric_limits<int64_t>::max();

HostGraph graphOf(int64_t n, std::vector<std::pair<int64_t, int64_t>> edges) {
    HostGraph g;
    g.numFrom = g.numTo = n;
    for (size_t i = 0; i < edges.size(); i++) g.edges.push_back({edges[i].first, edges[i].second, int64_t(i)});
    return g;
}

// Power-law-ish: endpoints drawn with probability ~ 1 / (rank + 1), shuffled vertex numbers.
HostGraph powerLaw(int64_t n, int64_t m, uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int64_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    auto draw = [&] {
        double x = std::pow(double(n), u(rng)) - 1.0; // log-uniform over [0, n)
        return perm[std::min<int64_t>(n - 1, int64_t(x))];
    };
    HostGraph g;
    g.numFrom = g.numTo = n;
    for (int64_t i = 0; i < m; i++) g.edges.push_back({draw(), draw(), i});
    return g;
}

// Two random pieces with no edge between them, plus isolated vertices at the end.
HostGraph pieces(uint32_t seed) {
    auto a = randomGraph(300, 300, 700, seed);
    auto b = randomGraph(200, 200, 300, seed + 1);
    HostGraph g;
    g.numFrom = g.numTo = 520;
    for (auto e : a.edges) g.edges.push_back(e);
    for (auto e : b.edges) g.edges.push_back({e.src + 300, e.dst + 300, int64_t(g.edges.size())});
    for (size_t i = 0; i < g.edges.size(); i++) g.edges[i].id = int64_t(i);
    return g;
}

struct Case {
    std::string name;
    HostGraph g;
};

std::vector<Case> cases() {
    std::vector<Case> c;
    c.push_back({"probe1", graphOf(6, {{0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 3}, {1, 1}})});
    c.push_back({"probe2", graphOf(7, {{0, 1}, {0, 1}, {1, 0}, {2, 2}, {2, 3}, {3, 4}, {4, 2}, {5, 5}})});
    c.push_back({"triangle+pendant", graphOf(4, {{0, 1}, {1, 2}, {2, 0}, {0, 1}, {2, 2}, {2, 3}})});
    c.push_back({"single", graphOf(1, {})});
    c.push_back({"selfloop-only", graphOf(3, {{1, 1}, {1, 1}})});
    // A chain of 2-cycles (many SCC rounds) and a long directed path (deep trim).
    {
        std::vector<std::pair<int64_t, int64_t>> e;
        for (int i = 0; i < 40; i++) {
            e.push_back({2 * i, 2 * i + 1});
            e.push_back({2 * i + 1, 2 * i});
            if (i + 1 < 40) e.push_back({2 * i + 1, 2 * i + 2});
        }
        for (int i = 80; i < 199; i++) e.push_back({i, i + 1});
        c.push_back({"chains", graphOf(200, e)});
    }
    for (int t = 0; t < 4; t++) {
        int64_t n = 100 + 300 * t;
        c.push_back({"random" + std::to_string(t), randomGraph(n, n, n * (1 + t), 7000 + t)});
    }
    c.push_back({"powerlaw", powerLaw(3000, 20000, 42)});
    c.push_back({"powerlaw-sparse", powerLaw(5000, 4000, 43)});
    c.push_back({"pieces", pieces(99)});
    // One directed cycle through every vertex, numbered at random: the whole graph is one SCC.
    {
        std::vector<int64_t> perm(2000);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), std::mt19937_64(123));
        std::vector<std::pair<int64_t, int64_t>> e;
        for (size_t i = 0; i < perm.size(); i++) e.push_back({perm[i], perm[(i + 1) % perm.size()]});
        c.push_back({"shuffled-cycle", graphOf(2000, e)});
    }
    return c;
}

// ---- host references

std::vector<std::vector<int64_t>> adjacency(const HostGraph& g, bool reverse) {
    std::vector<std::vector<int64_t>> a(g.numFrom);
    for (auto& e : g.edges) {
        if (reverse) a[e.dst].push_back(e.src); else a[e.src].push_back(e.dst);
    }
    return a;
}

// Undirected simple neighbor sets, self-loops dropped.
std::vector<std::set<int64_t>> undirected(const HostGraph& g) {
    std::vector<std::set<int64_t>> a(g.numFrom);
    for (auto& e : g.edges) {
        if (e.src == e.dst) continue;
        a[e.src].insert(e.dst);
        a[e.dst].insert(e.src);
    }
    return a;
}

// Labels -> smallest vertex with the same label.
std::vector<int64_t> canonical(const std::vector<int64_t>& labels) {
    std::map<int64_t, int64_t> smallest;
    for (size_t v = 0; v < labels.size(); v++) smallest.emplace(labels[v], int64_t(v));
    std::vector<int64_t> out(labels.size());
    for (size_t v = 0; v < labels.size(); v++) out[v] = smallest[labels[v]];
    return out;
}

std::vector<int64_t> hostWcc(const HostGraph& g) {
    std::vector<int64_t> parent(g.numFrom);
    std::iota(parent.begin(), parent.end(), 0);
    std::function<int64_t(int64_t)> find = [&](int64_t x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
    for (auto& e : g.edges) {
        int64_t a = find(e.src), b = find(e.dst);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
    std::vector<int64_t> out(g.numFrom);
    for (int64_t v = 0; v < g.numFrom; v++) out[v] = find(v);
    return canonical(out);
}

// Kosaraju, iterative.
std::vector<int64_t> hostScc(const HostGraph& g) {
    int64_t n = g.numFrom;
    auto fw = adjacency(g, false), bw = adjacency(g, true);
    std::vector<int64_t> order;
    std::vector<char> seen(n, 0);
    for (int64_t s = 0; s < n; s++) {
        if (seen[s]) continue;
        std::vector<std::pair<int64_t, size_t>> st{{s, 0}};
        seen[s] = 1;
        while (!st.empty()) {
            auto& [v, i] = st.back();
            if (i < fw[v].size()) {
                int64_t w = fw[v][i++];
                if (!seen[w]) {
                    seen[w] = 1;
                    st.push_back({w, 0});
                }
            } else {
                order.push_back(v);
                st.pop_back();
            }
        }
    }
    std::vector<int64_t> label(n, -1);
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        if (label[*it] >= 0) continue;
        std::vector<int64_t> st{*it};
        label[*it] = *it;
        while (!st.empty()) {
            int64_t v = st.back();
            st.pop_back();
            for (int64_t u : bw[v])
                if (label[u] < 0) label[u] = *it, st.push_back(u);
        }
    }
    return canonical(label);
}

std::vector<int64_t> hostBfs(const HostGraph& g, int64_t s, int64_t limit) {
    auto fw = adjacency(g, false);
    std::vector<int64_t> d(g.numFrom, kInf);
    std::queue<int64_t> q;
    d[s] = 0;
    q.push(s);
    while (!q.empty()) {
        int64_t v = q.front();
        q.pop();
        if (d[v] >= limit) continue;
        for (int64_t w : fw[v])
            if (d[w] == kInf) d[w] = d[v] + 1, q.push(w);
    }
    return d;
}

std::vector<double> hostDijkstra(const HostGraph& g, const std::vector<double>& w, int64_t s) {
    std::vector<std::vector<std::pair<int64_t, double>>> a(g.numFrom);
    for (auto& e : g.edges) a[e.src].push_back({e.dst, w[e.id]});
    std::vector<double> d(g.numFrom, std::numeric_limits<double>::max());
    using Item = std::pair<double, int64_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    d[s] = 0;
    pq.push({0.0, s});
    while (!pq.empty()) {
        auto [dv, v] = pq.top();
        pq.pop();
        if (dv > d[v]) continue;
        for (auto [x, wx] : a[v])
            if (dv + wx < d[x]) d[x] = dv + wx, pq.push({d[x], x});
    }
    return d;
}

std::vector<int64_t> hostTriangles(const HostGraph& g) {
    auto a = undirected(g);
    std::vector<int64_t> c(g.numFrom, 0);
    for (int64_t u = 0; u < g.numFrom; u++)
        for (int64_t v : a[u])
            if (v > u)
                for (int64_t w : a[v])
                    if (w > v && a[u].count(w)) c[u]++, c[v]++, c[w]++;
    return c;
}

double hostSimilarity(const std::vector<std::set<int64_t>>& a, int64_t u, int64_t v, Similarity kind) {
    double c = 0;
    for (int64_t x : a[u]) c += a[v].count(x);
    double du = double(a[u].size()), dv = double(a[v].size());
    switch (kind) {
    case Similarity::JACCARD: return du + dv - c > 0 ? c / (du + dv - c) : 0.0;
    case Similarity::OVERLAP: return std::min(du, dv) > 0 ? c / std::min(du, dv) : 0.0;
    case Similarity::SORENSEN: return du + dv > 0 ? 2 * c / (du + dv) : 0.0;
    default: return c > 0 ? 1.0 : 0.0;
    }
}

// ---- the plug-in (when present)

bool havePlugin() {
    static const bool have = plugins::available("cugraph");
    return have;
}

creekdb_plugin_csr pluginCsr(const CsrView& v, bool symmetric, bool multigraph) {
    return creekdb_plugin_csr{v.offsets, v.indices, v.numSources, v.numEdges, symmetric ? 1 : 0, multigraph ? 1 : 0};
}

creekdb_plugin_stream pluginStream() {
    return static_cast<creekdb_plugin_stream>(gpu::stream().get());
}

const creekdb_cugraph_api& api() {
    return plugins::cugraph("own_algorithms_test");
}

#define PLUGIN_OK(call)                                                                              \
    do {                                                                                             \
        plugins::Error error_;                                                                       \
        plugins::check(call, error_, #call);                                                         \
    } while (0)

int pluginKind(Similarity k) {
    return k == Similarity::JACCARD ? CREEKDB_JACCARD : k == Similarity::OVERLAP ? CREEKDB_OVERLAP
         : k == Similarity::SORENSEN ? CREEKDB_SORENSEN : CREEKDB_COSINE;
}

template <typename T>
rmm::device_uvector<T> deviceOf(size_t n) {
    return rmm::device_uvector<T>(n, gpu::stream(), gpu::memoryResource());
}

// Predecessors form a tree into `source` along edges that satisfy ok(pred, v).
void expectTree(const std::vector<int64_t>& pred, int64_t source, const std::function<bool(int64_t)>& reached,
    const std::function<bool(int64_t, int64_t)>& ok) {
    int64_t n = int64_t(pred.size());
    EXPECT_EQ(pred[source], -1);
    for (int64_t v = 0; v < n; v++) {
        if (v == source) continue;
        if (!reached(v)) {
            EXPECT_EQ(pred[v], -1) << "unreached " << v;
            continue;
        }
        ASSERT_GE(pred[v], 0) << "vertex " << v;
        EXPECT_TRUE(ok(pred[v], v)) << "edge " << pred[v] << " -> " << v;
        int64_t x = v, steps = 0;
        while (x != source && x >= 0 && steps <= n) x = pred[x], steps++;
        EXPECT_EQ(x, source) << "predecessor chain of " << v;
    }
}

} // namespace

class OwnAlgorithmsTest : public GraphTest {};

TEST_F(OwnAlgorithmsTest, ComponentsMatchHostAndCugraph) {
    for (auto& c : cases()) {
        SCOPED_TRACE(c.name);
        auto t = deviceTopology(c.g);
        auto f = t.forward.view(), b = t.backward.view();
        int64_t n = c.g.numFrom;
        auto labels = deviceOf<int64_t>(n);
        own::weaklyConnectedComponents(f, labels.data());
        auto wcc = toHost(labels);
        EXPECT_EQ(wcc, canonical(wcc)) << "labels are the smallest vertex";
        EXPECT_EQ(wcc, hostWcc(c.g));
        own::stronglyConnectedComponents(f, b, labels.data());
        auto scc = toHost(labels);
        EXPECT_EQ(scc, canonical(scc));
        EXPECT_EQ(scc, hostScc(c.g));
        // The same through 64-bit vertex numbers.
        own::forceWideVertexIdsForTesting(true);
        own::stronglyConnectedComponents(f, b, labels.data());
        own::forceWideVertexIdsForTesting(false);
        EXPECT_EQ(toHost(labels), scc) << "64-bit vertex numbers";
        if (c.name == "shuffled-cycle") {
            EXPECT_EQ(scc, std::vector<int64_t>(n, 0));
        }
        if (havePlugin()) {
            auto sym = buildSymmetricSimple(f, b);
            auto csr = pluginCsr(sym.view(), true, false);
            PLUGIN_OK(api().wcc(pluginStream(), &csr, labels.data(), error_.get()));
            EXPECT_EQ(canonical(toHost(labels)), wcc) << "cuGraph WCC";
            auto simple = buildSimple(f, false);
            csr = pluginCsr(simple.view(), false, false);
            PLUGIN_OK(api().scc(pluginStream(), &csr, labels.data(), error_.get()));
            EXPECT_EQ(canonical(toHost(labels)), scc) << "cuGraph SCC";
        }
    }
}

TEST_F(OwnAlgorithmsTest, BfsAndSsspMatchHostAndCugraph) {
    std::mt19937 rng(5);
    for (auto& c : cases()) {
        SCOPED_TRACE(c.name);
        auto t = deviceTopology(c.g);
        auto f = t.forward.view();
        int64_t n = c.g.numFrom;
        // Weights per edge id: small integers (many ties and zeros) or fractions.
        std::vector<double> w(c.g.edges.size());
        bool integral = c.name.size() % 2 == 0;
        for (auto& x : w) x = integral ? double(rng() % 4) : double(rng() % 1000) / 7.0;
        auto hostCsrIds = toHost(f.edgeIds, f.numEdges);
        std::vector<double> posW(f.numEdges);
        for (int64_t i = 0; i < f.numEdges; i++) posW[i] = w[hostCsrIds[i]];
        auto wd = toDevice(posW);
        // Edges u -> v and their smallest weight.
        std::map<std::pair<int64_t, int64_t>, double> minW;
        for (auto& e : c.g.edges) {
            auto key = std::make_pair(e.src, e.dst);
            auto it = minW.find(key);
            if (it == minW.end() || w[e.id] < it->second) minW[key] = w[e.id];
        }
        // Sources: 0, the vertex with most out-edges, a random one.
        std::vector<int64_t> outdeg(n, 0);
        for (auto& e : c.g.edges) outdeg[e.src]++;
        std::vector<int64_t> sources{0, int64_t(std::max_element(outdeg.begin(), outdeg.end()) - outdeg.begin()),
            int64_t(rng() % n)};
        auto dist = deviceOf<int64_t>(n);
        auto pred = deviceOf<int64_t>(n);
        auto sd = deviceOf<double>(n);
        for (int64_t s : sources) {
            for (int64_t limit : {kInf, int64_t{2}, int64_t{0}, int64_t{-1}}) {
                SCOPED_TRACE(testing::Message() << "bfs from " << s << " limit " << limit);
                own::bfs(f, s, limit, dist.data(), pred.data());
                auto d = toHost(dist);
                auto p = toHost(pred);
                // cuGraph does at least one level: a limit below 1 acts as 1.
                EXPECT_EQ(d, hostBfs(c.g, s, std::max<int64_t>(limit, 1)));
                expectTree(p, s, [&](int64_t v) { return d[v] != kInf; },
                    [&](int64_t u, int64_t v) { return minW.count({u, v}) && d[u] + 1 == d[v]; });
                if (havePlugin()) {
                    auto src = toDevice(std::vector<int64_t>{s});
                    auto csr = pluginCsr(f, false, true);
                    PLUGIN_OK(api().bfs(pluginStream(), &csr, dist.data(), pred.data(), src.data(), 1, limit,
                        error_.get()));
                    EXPECT_EQ(toHost(dist), d) << "cuGraph BFS";
                }
            }
            SCOPED_TRACE(testing::Message() << "sssp from " << s);
            own::sssp(f, wd.data(), s, sd.data(), pred.data());
            auto d = toHost(sd);
            auto p = toHost(pred);
            auto want = hostDijkstra(c.g, w, s);
            for (int64_t v = 0; v < n; v++) {
                if (want[v] == std::numeric_limits<double>::max()) EXPECT_EQ(d[v], want[v]) << v;
                else EXPECT_NEAR(d[v], want[v], 1e-9 * std::max(1.0, want[v])) << v;
            }
            expectTree(p, s, [&](int64_t v) { return d[v] < std::numeric_limits<double>::max(); },
                [&](int64_t u, int64_t v) {
                    auto it = minW.find({u, v});
                    return it != minW.end() && std::abs(d[u] + it->second - d[v]) <= 1e-9 * std::max(1.0, d[v]);
                });
            if (havePlugin()) {
                auto csr = pluginCsr(f, false, true);
                PLUGIN_OK(api().sssp(pluginStream(), &csr, wd.data(), sd.data(), pred.data(), s, error_.get()));
                auto cd = toHost(sd);
                for (int64_t v = 0; v < n; v++) {
                    if (d[v] == std::numeric_limits<double>::max()) EXPECT_EQ(cd[v], d[v]) << "cuGraph SSSP " << v;
                    else EXPECT_NEAR(cd[v], d[v], 1e-9 * std::max(1.0, d[v])) << "cuGraph SSSP " << v;
                }
            }
        }
    }
}

TEST_F(OwnAlgorithmsTest, TrianglesAndSimilarityMatchHostAndCugraph) {
    std::mt19937 rng(9);
    for (auto& c : cases()) {
        SCOPED_TRACE(c.name);
        auto t = deviceTopology(c.g);
        auto sym = buildSymmetricSimple(t.forward.view(), t.backward.view());
        auto sv = sym.view();
        int64_t n = c.g.numFrom;
        auto counts = deviceOf<int64_t>(n);
        own::triangleCount(sv, counts.data());
        auto tri = toHost(counts);
        EXPECT_EQ(tri, hostTriangles(c.g));
        if (havePlugin()) {
            auto csr = pluginCsr(sv, true, false);
            PLUGIN_OK(api().triangle_count(pluginStream(), &csr, counts.data(), error_.get()));
            EXPECT_EQ(toHost(counts), tri) << "cuGraph triangle count";
        }
        // Pairs: two-hop pairs from a few vertices, random pairs, (v, v), an isolated vertex.
        auto a = undirected(c.g);
        std::vector<int64_t> first, second;
        for (int64_t v = 0; v < std::min<int64_t>(n, 20); v++)
            for (int64_t x : a[v])
                for (int64_t y : a[x])
                    if (y != v) first.push_back(v), second.push_back(y);
        for (int i = 0; i < 200; i++) first.push_back(rng() % n), second.push_back(rng() % n);
        for (int64_t v = 0; v < std::min<int64_t>(n, 5); v++) first.push_back(v), second.push_back(v);
        auto fd = toDevice(first), sd2 = toDevice(second);
        int64_t m = int64_t(first.size());
        auto values = deviceOf<double>(m);
        for (Similarity kind : {Similarity::JACCARD, Similarity::OVERLAP, Similarity::SORENSEN, Similarity::COSINE}) {
            SCOPED_TRACE(int(kind));
            own::similarity(sv, kind, fd.data(), sd2.data(), m, values.data());
            auto got = toHost(values);
            for (int64_t i = 0; i < m; i++)
                EXPECT_NEAR(got[i], hostSimilarity(a, first[i], second[i], kind), 1e-12) << first[i] << "," << second[i];
            if (havePlugin()) {
                auto csr = pluginCsr(sv, true, false);
                PLUGIN_OK(api().similarity(pluginStream(), &csr, pluginKind(kind), fd.data(), sd2.data(), m,
                    values.data(), error_.get()));
                auto want = toHost(values);
                for (int64_t i = 0; i < m; i++)
                    EXPECT_NEAR(got[i], want[i], 1e-12) << "cuGraph " << first[i] << "," << second[i];
            }
        }
    }
}

// The public functions (masks, numbering, nulls) still give what they gave with cuGraph.
TEST_F(OwnAlgorithmsTest, PublicFunctionsKeepTheirOutput) {
    auto g = pieces(3);
    // A few triangles (the random pieces are too sparse for any); 7 -> 8 -> 9 -> 7 loses vertex 7 to the mask.
    for (auto [u, v] : std::vector<std::pair<int64_t, int64_t>>{
             {8, 9}, {9, 10}, {10, 8}, {15, 16}, {16, 17}, {17, 15}, {15, 17}, {8, 15}, {9, 15}, {7, 8}, {9, 7}}) {
        g.edges.push_back({u, v, int64_t(g.edges.size())});
    }
    auto t = deviceTopology(g);
    AlgoGraph ag;
    ag.forward = t.forward.view();
    ag.backward = t.backward.view();
    std::vector<uint8_t> vm(g.numFrom, 1);
    for (int64_t v = 0; v < g.numFrom; v += 7) vm[v] = 0;
    auto mask = toDevice(vm);
    ag.vertexMask = MaskView{mask.data(), nullptr, g.numFrom};
    HostGraph kept;
    kept.numFrom = kept.numTo = g.numFrom;
    for (auto& e : g.edges)
        if (vm[e.src] && vm[e.dst]) kept.edges.push_back(e);
    std::vector<int64_t> keptVertices;
    for (int64_t v = 0; v < g.numFrom; v++)
        if (vm[v]) keptVertices.push_back(v);
    auto wcc = columnToHost<int64_t>(weaklyConnectedComponents(ag)->view().column(1));
    auto scc = columnToHost<int64_t>(stronglyConnectedComponents(ag)->view().column(1));
    auto hw = hostWcc(kept), hs = hostScc(kept);
    ASSERT_EQ(wcc.size(), keptVertices.size());
    for (size_t i = 0; i < keptVertices.size(); i++) {
        EXPECT_EQ(wcc[i], hw[keptVertices[i]]);
        EXPECT_EQ(scc[i], hs[keptVertices[i]]);
    }
    auto b = bfs(ag, 1);
    auto bd = b->view().column(1);
    auto hb = hostBfs(kept, 1, kInf);
    int64_t unreached = 0;
    auto bv = columnToHost<int64_t>(bd);
    for (size_t i = 0; i < keptVertices.size(); i++) {
        if (hb[keptVertices[i]] == kInf) unreached++;
        else EXPECT_EQ(bv[i], hb[keptVertices[i]]);
    }
    EXPECT_EQ(bd.null_count(), unreached);
    EXPECT_GT(unreached, 0);
    EXPECT_THROW(bfs(ag, 0), RuntimeException); // masked out
    // SSSP with weights per edge id (many ties and zeros).
    std::vector<double> w(g.edges.size());
    std::mt19937 rng(17);
    for (auto& x : w) x = double(rng() % 4);
    auto wd = toDevice(w);
    ag.weights = wd.data();
    ag.numEdgeIds = int64_t(w.size());
    auto sp = sssp(ag, 1);
    auto sdCol = sp->view().column(1);
    auto sd = columnToHost<double>(sdCol);
    auto sPred = columnToHost<int64_t>(sp->view().column(2));
    auto hd = hostDijkstra(kept, w, 1);
    std::map<std::pair<int64_t, int64_t>, double> minW;
    for (auto& e : kept.edges) {
        auto it = minW.find({e.src, e.dst});
        if (it == minW.end() || w[e.id] < it->second) minW[{e.src, e.dst}] = w[e.id];
    }
    std::map<int64_t, size_t> row;
    for (size_t i = 0; i < keptVertices.size(); i++) row[keptVertices[i]] = i;
    int64_t sUnreached = 0;
    for (size_t i = 0; i < keptVertices.size(); i++) {
        int64_t v = keptVertices[i];
        if (hd[v] == std::numeric_limits<double>::max()) {
            sUnreached++;
            continue;
        }
        EXPECT_NEAR(sd[i], hd[v], 1e-9) << v;
        if (v == 1) continue;
        int64_t p = sPred[i];
        ASSERT_TRUE(row.count(p)) << v;
        auto it = minW.find({p, v});
        ASSERT_NE(it, minW.end()) << p << " -> " << v;
        EXPECT_NEAR(sd[row[p]] + it->second, sd[i], 1e-9) << p << " -> " << v;
    }
    EXPECT_EQ(sdCol.null_count(), sUnreached);
    w[3] = -1.0;
    auto negative = toDevice(w);
    ag.weights = negative.data();
    EXPECT_THROW(sssp(ag, 1), RuntimeException);
    w[3] = std::nan("");
    auto nan = toDevice(w);
    ag.weights = nan.data();
    EXPECT_THROW(sssp(ag, 1), RuntimeException);
    ag.weights = nullptr;
    // Triangles and similarity on the masked graph.
    auto tri = columnToHost<int64_t>(triangleCount(ag)->view().column(1));
    auto ht = hostTriangles(kept);
    ASSERT_EQ(tri.size(), keptVertices.size());
    int64_t total = 0;
    for (size_t i = 0; i < keptVertices.size(); i++) {
        EXPECT_EQ(tri[i], ht[keptVertices[i]]);
        total += tri[i];
    }
    EXPECT_GT(total, 0);
    auto a = undirected(kept);
    std::vector<int64_t> first, second;
    for (int i = 0; i < 300; i++) {
        first.push_back(keptVertices[rng() % keptVertices.size()]);
        second.push_back(keptVertices[rng() % keptVertices.size()]);
    }
    auto fc = toColumn(first), sc = toColumn(second);
    for (Similarity kind : {Similarity::JACCARD, Similarity::OVERLAP, Similarity::SORENSEN, Similarity::COSINE}) {
        auto r = similarity(ag, fc->view(), sc->view(), kind);
        EXPECT_EQ(columnToHost<int64_t>(r->view().column(0)), first);
        EXPECT_EQ(columnToHost<int64_t>(r->view().column(1)), second);
        auto v = columnToHost<double>(r->view().column(2));
        for (size_t i = 0; i < first.size(); i++)
            EXPECT_NEAR(v[i], hostSimilarity(a, first[i], second[i], kind), 1e-12) << int(kind);
    }
    auto masked = toColumn(std::vector<int64_t>{0});
    EXPECT_THROW(similarity(ag, masked->view(), masked->view(), Similarity::JACCARD), RuntimeException);
}

// Graphs without edges, and calls on an empty vertex set.
TEST_F(OwnAlgorithmsTest, NoEdgesAndNoVertices) {
    auto g = graphOf(5, {});
    auto t = deviceTopology(g);
    auto f = t.forward.view(), b = t.backward.view();
    auto labels = deviceOf<int64_t>(5), pred = deviceOf<int64_t>(5);
    auto dist = deviceOf<double>(5);
    std::vector<int64_t> identity{0, 1, 2, 3, 4};
    own::weaklyConnectedComponents(f, labels.data());
    EXPECT_EQ(toHost(labels), identity);
    own::stronglyConnectedComponents(f, b, labels.data());
    EXPECT_EQ(toHost(labels), identity);
    own::bfs(f, 2, kInf, labels.data(), pred.data());
    EXPECT_EQ(toHost(labels), (std::vector<int64_t>{kInf, kInf, 0, kInf, kInf}));
    EXPECT_EQ(toHost(pred), std::vector<int64_t>(5, -1));
    own::sssp(f, nullptr, 3, dist.data(), pred.data());
    const double m = std::numeric_limits<double>::max();
    EXPECT_EQ(toHost(dist), (std::vector<double>{m, m, m, 0.0, m}));
    EXPECT_EQ(toHost(pred), std::vector<int64_t>(5, -1));
    auto sym = buildSymmetricSimple(f, b);
    own::triangleCount(sym.view(), labels.data());
    EXPECT_EQ(toHost(labels), std::vector<int64_t>(5, 0));
    auto pa = toDevice(std::vector<int64_t>{0, 1, 4}), pb = toDevice(std::vector<int64_t>{0, 3, 4});
    auto values = deviceOf<double>(3);
    for (Similarity kind : {Similarity::JACCARD, Similarity::OVERLAP, Similarity::SORENSEN, Similarity::COSINE}) {
        own::similarity(sym.view(), kind, pa.data(), pb.data(), 3, values.data());
        EXPECT_EQ(toHost(values), std::vector<double>(3, 0.0));
    }
    // n = 0: nothing to do, no pointer is touched.
    CsrView empty;
    own::weaklyConnectedComponents(empty, nullptr);
    own::stronglyConnectedComponents(empty, empty, nullptr);
    own::triangleCount(empty, nullptr);
    own::similarity(empty, Similarity::JACCARD, nullptr, nullptr, 0, nullptr);
    gpu::stream().sync();
    // Public functions on a graph without edges.
    AlgoGraph ag;
    ag.forward = f;
    ag.backward = b;
    EXPECT_EQ(columnToHost<int64_t>(weaklyConnectedComponents(ag)->view().column(1)), identity);
    EXPECT_EQ(columnToHost<int64_t>(stronglyConnectedComponents(ag)->view().column(1)), identity);
    EXPECT_EQ(bfs(ag, 4)->view().column(1).null_count(), 4);
    EXPECT_EQ(sssp(ag, 4)->view().column(1).null_count(), 4);
}

// ~1e5 vertices around a hub that has a third of the edges in both directions: union-find and the
// SCC propagation under contention on one vertex.
TEST_F(OwnAlgorithmsTest, HubGraphComponents) {
    const int64_t n = 100000;
    std::mt19937_64 rng(31);
    HostGraph g;
    g.numFrom = g.numTo = n;
    const int64_t hub = 4242;
    for (int64_t i = 0; i < 150000; i++) {
        int64_t u = int64_t(rng() % n), v = int64_t(rng() % n);
        if (i % 3 == 0) {
            if (rng() % 2) u = hub; else v = hub;
        }
        // Leave a fifth of the vertices out of the random part: many small components and singletons.
        if (u % 5 == 1 || v % 5 == 1) {
            v = u % 5 == 1 && v % 5 == 1 ? v : u; // a self-loop, or an edge between two left-out vertices
        }
        g.edges.push_back({u, v, i});
    }
    auto t = deviceTopology(g);
    auto labels = deviceOf<int64_t>(n);
    own::weaklyConnectedComponents(t.forward.view(), labels.data());
    auto wcc = toHost(labels);
    EXPECT_EQ(wcc, hostWcc(g));
    own::SccStats stats;
    own::stronglyConnectedComponents(t.forward.view(), t.backward.view(), labels.data(), &stats);
    auto scc = toHost(labels);
    EXPECT_EQ(scc, hostScc(g));
    std::set<int64_t> w(wcc.begin(), wcc.end()), sc(scc.begin(), scc.end());
    std::printf("hub graph: %zu weak, %zu strong components; SCC %lld rounds, %lld sweeps\n", w.size(), sc.size(),
        (long long)stats.rounds, (long long)stats.iterations);
    EXPECT_GT(w.size(), 1000u);
    EXPECT_LT(sc.size(), size_t(n));
}

// A chain of 2-cycles numbered along the chain (2i <-> 2i+1 -> 2i+2): no vertex can be trimmed, and an
// algorithm that settles one component per round needs one round per link. CREEKDB_SCC_CHAIN_PAIRS
// changes the length (default 1e5).
TEST_F(OwnAlgorithmsTest, SccChainOfTwoCycles) {
    int64_t k = 100000;
    if (const char* e = std::getenv("CREEKDB_SCC_CHAIN_PAIRS")) k = std::atoll(e);
    const int64_t n = 2 * k;
    HostGraph g;
    g.numFrom = g.numTo = n;
    for (int64_t i = 0; i < k; i++) {
        g.edges.push_back({2 * i, 2 * i + 1, 0});
        g.edges.push_back({2 * i + 1, 2 * i, 0});
        if (i + 1 < k) g.edges.push_back({2 * i + 1, 2 * i + 2, 0});
    }
    for (size_t i = 0; i < g.edges.size(); i++) g.edges[i].id = int64_t(i);
    auto t = deviceTopology(g);
    auto labels = deviceOf<int64_t>(n);
    own::SccStats stats;
    gpu::stream().sync();
    auto t0 = std::chrono::steady_clock::now();
    own::stronglyConnectedComponents(t.forward.view(), t.backward.view(), labels.data(), &stats);
    gpu::stream().sync();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto got = toHost(labels);
    std::vector<int64_t> want(n);
    for (int64_t v = 0; v < n; v++) want[v] = v & ~int64_t{1};
    EXPECT_EQ(got, want);
    std::printf("chain of %lld 2-cycles: %.2f ms, %lld rounds, %lld sweeps\n", (long long)k, ms,
        (long long)stats.rounds, (long long)stats.iterations);
    EXPECT_LE(stats.rounds, 10);
    // The same chain numbered the other way round.
    HostGraph r;
    r.numFrom = r.numTo = n;
    for (auto e : g.edges) r.edges.push_back({n - 1 - e.src, n - 1 - e.dst, e.id});
    auto tr = deviceTopology(r);
    own::SccStats reverse;
    own::stronglyConnectedComponents(tr.forward.view(), tr.backward.view(), labels.data(), &reverse);
    got = toHost(labels);
    std::vector<int64_t> reverseWant(n);
    for (int64_t v = 0; v < n; v++) reverseWant[v] = std::min(v, n - 1 - ((n - 1 - v) ^ 1));
    EXPECT_EQ(got, reverseWant);
    EXPECT_LE(reverse.rounds, 10);
    // cuGraph is quadratic on this input too (48 s at 500 pairs, 207 s at 1000): compared only on short chains.
    if (havePlugin() && k <= 200) {
        auto simple = buildSimple(t.forward.view(), false);
        auto csr = pluginCsr(simple.view(), false, false);
        gpu::stream().sync();
        t0 = std::chrono::steady_clock::now();
        PLUGIN_OK(api().scc(pluginStream(), &csr, labels.data(), error_.get()));
        double theirs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        EXPECT_EQ(canonical(toHost(labels)), want) << "cuGraph";
        std::printf("  cuGraph on the same chain: %.2f ms\n", theirs);
    }
}

// Times our kernels and the plug-in's on one graph (best of 3 after a warm-up) and checks that they agree.
void timeAndCompare(const std::string& name, const HostGraph& g) {
    auto t = deviceTopology(g);
    auto f = t.forward.view(), b = t.backward.view();
    auto sym = buildSymmetricSimple(f, b);
    auto simple = buildSimple(f, false);
    int64_t n = g.numFrom;
    std::vector<double> w(f.numEdges);
    std::mt19937 rng(1);
    for (auto& x : w) x = double(rng() % 1000) / 10.0;
    auto wd = toDevice(w);
    auto mine = deviceOf<int64_t>(n), theirs = deviceOf<int64_t>(n), pred = deviceOf<int64_t>(n);
    auto myDist = deviceOf<double>(n), theirDist = deviceOf<double>(n);
    std::vector<int64_t> outdeg(n, 0);
    for (auto& e : g.edges) outdeg[e.src]++;
    int64_t s = int64_t(std::max_element(outdeg.begin(), outdeg.end()) - outdeg.begin());
    auto src = toDevice(std::vector<int64_t>{s});
    std::vector<int64_t> pa, pb;
    for (int i = 0; i < 100000; i++) pa.push_back(rng() % n), pb.push_back(rng() % n);
    auto pad = toDevice(pa), pbd = toDevice(pb);
    auto myValues = deviceOf<double>(pa.size()), theirValues = deviceOf<double>(pa.size());
    auto time = [](const std::function<void()>& fn) {
        fn(); // warm-up
        double best = 1e30;
        for (int i = 0; i < 3; i++) {
            gpu::stream().sync();
            auto t0 = std::chrono::steady_clock::now();
            fn();
            gpu::stream().sync();
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    };
    auto symCsr = pluginCsr(sym.view(), true, false);
    auto simpleCsr = pluginCsr(simple.view(), false, false);
    auto fCsr = pluginCsr(f, false, true);
    auto sameInts = [&] { return toHost(mine) == toHost(theirs); };
    auto samePartition = [&] { return canonical(toHost(mine)) == canonical(toHost(theirs)); };
    auto sameDoubles = [](const rmm::device_uvector<double>& x, const rmm::device_uvector<double>& y) {
        auto a = toHost(x), c = toHost(y);
        for (size_t i = 0; i < a.size(); i++)
            if (std::abs(a[i] - c[i]) > 1e-9 * std::max(1.0, std::abs(a[i]))) return false;
        return true;
    };
    struct Row {
        const char* name;
        std::function<void()> own, cugraph;
        std::function<bool()> same;
    };
    std::vector<Row> rows{
        {"wcc", [&] { own::weaklyConnectedComponents(f, mine.data()); },
            [&] { PLUGIN_OK(api().wcc(pluginStream(), &symCsr, theirs.data(), error_.get())); }, samePartition},
        {"scc", [&] { own::stronglyConnectedComponents(f, b, mine.data()); },
            [&] { PLUGIN_OK(api().scc(pluginStream(), &simpleCsr, theirs.data(), error_.get())); }, samePartition},
        {"bfs", [&] { own::bfs(f, s, kInf, mine.data(), pred.data()); },
            [&] { PLUGIN_OK(api().bfs(pluginStream(), &fCsr, theirs.data(), pred.data(), src.data(), 1, kInf, error_.get())); },
            sameInts},
        {"sssp", [&] { own::sssp(f, wd.data(), s, myDist.data(), pred.data()); },
            [&] { PLUGIN_OK(api().sssp(pluginStream(), &fCsr, wd.data(), theirDist.data(), pred.data(), s, error_.get())); },
            [&] { return sameDoubles(myDist, theirDist); }},
        {"triangles", [&] { own::triangleCount(sym.view(), mine.data()); },
            [&] { PLUGIN_OK(api().triangle_count(pluginStream(), &symCsr, theirs.data(), error_.get())); }, sameInts},
        {"jaccard 100k pairs",
            [&] { own::similarity(sym.view(), Similarity::JACCARD, pad.data(), pbd.data(), pa.size(), myValues.data()); },
            [&] { PLUGIN_OK(api().similarity(pluginStream(), &symCsr, CREEKDB_JACCARD, pad.data(), pbd.data(), pa.size(), theirValues.data(), error_.get())); },
            [&] { return sameDoubles(myValues, theirValues); }},
    };
    std::printf("%s: %lld vertices, %lld edges, %lld symmetric simple; BFS/SSSP from the vertex of largest out-degree\n",
        name.c_str(), (long long)n, (long long)f.numEdges, (long long)sym.numEdges());
    for (auto& r : rows) {
        double ownMs = time(r.own);
        double theirMs = havePlugin() ? time(r.cugraph) : -1;
        bool same = havePlugin() && r.same();
        if (havePlugin()) {
            EXPECT_TRUE(same) << name << " " << r.name;
        }
        std::printf("  %-20s own %8.2f ms   cuGraph %8.2f ms   %s\n", r.name, ownMs, theirMs,
            havePlugin() ? (same ? "same result" : "DIFFERENT") : "");
    }
}

TEST_F(OwnAlgorithmsTest, Timing) {
    const char* on = std::getenv("CREEKDB_OWNGRAPH_TIMING");
    if (on == nullptr || std::string(on) != "1") GTEST_SKIP() << "set CREEKDB_OWNGRAPH_TIMING=1";
    timeAndCompare("power law", powerLaw(100000, 1000000, 77));
    timeAndCompare("uniform random", randomGraph(100000, 100000, 1000000, 78));
    // 300 x 300 grid, edges both ways (a long diameter: ~600 BFS levels).
    HostGraph grid;
    grid.numFrom = grid.numTo = 90000;
    for (int64_t r = 0; r < 300; r++)
        for (int64_t c = 0; c < 300; c++) {
            int64_t v = r * 300 + c;
            if (c + 1 < 300) grid.edges.push_back({v, v + 1, 0}), grid.edges.push_back({v + 1, v, 0});
            if (r + 1 < 300) grid.edges.push_back({v, v + 300, 0}), grid.edges.push_back({v + 300, v, 0});
        }
    for (size_t i = 0; i < grid.edges.size(); i++) grid.edges[i].id = int64_t(i);
    timeAndCompare("grid", grid);
}

// A directed path numbered as a hairpin, 0 -> 2 -> 4 -> ... -> 2K -> 2K+1 -> 2K-1 -> ... -> 3 -> 1: with
// raw vertex numbers as priorities only the smallest remaining vertex settles per round. Every vertex is
// its own SCC. Also numbered the other way round (v -> n-1-v). CREEKDB_SCC_HAIRPIN_N sets the large n.
TEST_F(OwnAlgorithmsTest, SccHairpinPath) {
    int64_t big = 100002;
    if (const char* e = std::getenv("CREEKDB_SCC_HAIRPIN_N")) big = std::atoll(e);
    for (int64_t n : {int64_t{2002}, big}) {
        for (bool mirrored : {false, true}) {
            const int64_t k = (n - 2) / 2;
            std::vector<int64_t> order;
            for (int64_t i = 0; i <= k; i++) order.push_back(2 * i);
            for (int64_t i = k; i >= 0; i--) order.push_back(2 * i + 1);
            HostGraph g;
            g.numFrom = g.numTo = n;
            for (size_t i = 0; i + 1 < order.size(); i++) {
                int64_t u = order[i], v = order[i + 1];
                if (mirrored) u = n - 1 - u, v = n - 1 - v;
                g.edges.push_back({u, v, int64_t(i)});
            }
            auto t = deviceTopology(g);
            auto labels = deviceOf<int64_t>(n);
            own::SccStats stats;
            gpu::stream().sync();
            auto t0 = std::chrono::steady_clock::now();
            own::stronglyConnectedComponents(t.forward.view(), t.backward.view(), labels.data(), &stats);
            gpu::stream().sync();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::vector<int64_t> want(n);
            std::iota(want.begin(), want.end(), 0);
            EXPECT_EQ(toHost(labels), want);
            std::printf("hairpin path n=%lld%s: %.2f ms, %lld rounds, %lld sweeps\n", (long long)n,
                mirrored ? " (mirrored)" : "", ms, (long long)stats.rounds, (long long)stats.iterations);
            EXPECT_LE(stats.rounds, 64) << n << (mirrored ? " mirrored" : "");
        }
    }
}
