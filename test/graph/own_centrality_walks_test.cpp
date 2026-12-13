// owngraph2: our own HITS, Katz, eigenvector, betweenness, node2vec walks and Leiden (graph/own_*.cu)
// against cuGraph's (the plug-in libcreekdb_cugraph.so, when it can be loaded) and against host
// references / properties (always). Graphs: small hand-made ones, random multigraphs with self-loops,
// parallel edges and isolated vertices, a power-law graph and a disconnected one.
//
// GG_OWN_TIMING=1 also times both on graphs of up to 1M edges (printed, not checked).

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <string>

#include "creekdb/exception.h"
#include "graph/own_centrality.h"
#include "graph/algorithms.h"
#include "graph/detail/louvain.cuh"
#include "graph/own_leiden.h"
#include "plugins/loader.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

bool pluginPresent() {
    static const bool present = plugins::available("cugraph");
    return present;
}

creekdb_plugin_csr pcsr(const CsrView& v, bool symmetric, bool multigraph) {
    return creekdb_plugin_csr{v.offsets, v.indices, v.numSources, v.numEdges, symmetric ? 1 : 0, multigraph ? 1 : 0};
}

creekdb_plugin_stream pstream() {
    return static_cast<creekdb_plugin_stream>(gpu::stream().get());
}

// Runs a plug-in call; nullopt-like failure is reported through the returned message.
std::string pluginCall(const std::function<int(creekdb_plugin_error*)>& f) {
    plugins::Error error;
    int status = f(error.get());
    return status == CREEKDB_PLUGIN_OK ? std::string() : std::string(error.text[0] ? error.text : "failed");
}

template <typename T>
rmm::device_uvector<T> deviceVector(size_t n) {
    return rmm::device_uvector<T>(n, gpu::stream(), gpu::memoryResource());
}

// ---- graphs

HostGraph graphOf(int64_t n, std::vector<std::pair<int64_t, int64_t>> edges) {
    HostGraph g;
    g.numFrom = g.numTo = n;
    for (size_t i = 0; i < edges.size(); i++) g.edges.push_back({edges[i].first, edges[i].second, int64_t(i)});
    return g;
}

HostGraph symmetrize(const HostGraph& h) {
    std::set<std::pair<int64_t, int64_t>> seen;
    HostGraph g;
    g.numFrom = g.numTo = h.numFrom;
    for (auto& e : h.edges) {
        if (e.src == e.dst) continue;
        seen.insert({e.src, e.dst});
        seen.insert({e.dst, e.src});
    }
    for (auto& [a, b] : seen) g.edges.push_back({a, b, int64_t(g.edges.size())});
    return g;
}

// Chung-Lu style power-law graph: endpoints drawn with probability ~ (i + 1)^-0.8.
HostGraph powerLaw(int64_t n, int64_t m, uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> w(n);
    for (int64_t i = 0; i < n; i++) w[i] = std::pow(double(i + 1), -0.8);
    std::discrete_distribution<int64_t> pick(w.begin(), w.end());
    std::vector<int64_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    HostGraph g;
    g.numFrom = g.numTo = n;
    for (int64_t i = 0; i < m; i++) g.edges.push_back({perm[pick(rng)], perm[pick(rng)], i});
    return g;
}

// Two random graphs side by side plus isolated vertices.
HostGraph disconnected(uint32_t seed) {
    auto a = randomGraph(40, 40, 90, seed);
    auto b = randomGraph(30, 30, 60, seed + 1);
    HostGraph g;
    g.numFrom = g.numTo = 75;
    for (auto& e : a.edges) g.edges.push_back({e.src, e.dst, int64_t(g.edges.size())});
    for (auto& e : b.edges) g.edges.push_back({e.src + 40, e.dst + 40, int64_t(g.edges.size())});
    return g;
}

struct Named {
    std::string name;
    HostGraph g;
};

std::vector<Named> testGraphs() {
    std::vector<Named> out;
    out.push_back({"path", graphOf(4, {{0, 1}, {1, 2}, {2, 3}})});
    out.push_back({"star", graphOf(4, {{1, 0}, {2, 0}, {3, 0}, {0, 1}})});
    out.push_back({"probe1", graphOf(6, {{0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 3}, {1, 1}})});
    out.push_back({"probe2", graphOf(7, {{0, 1}, {0, 1}, {1, 0}, {2, 2}, {2, 3}, {3, 4}, {4, 2}, {5, 5}})});
    out.push_back({"cycle5", graphOf(5, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 0}})});
    out.push_back({"random60", randomGraph(60, 60, 200, 7)});
    out.push_back({"random300", randomGraph(300, 300, 1500, 8)});
    out.push_back({"powerlaw500", powerLaw(500, 3000, 9)});
    out.push_back({"disconnected", disconnected(10)});
    return out;
}

struct Device {
    Topology t;
    Csr simpleForward;  // no parallel edges, no self-loops
    Csr simpleBackward; // CSC, no parallel edges, self-loops kept (as hits() prepares it)
    explicit Device(const HostGraph& h)
        : t(deviceTopology(h)), simpleForward(buildSimple(t.forward.view(), false)),
          simpleBackward(buildSimple(t.backward.view(), true)) {
        gpu::stream().sync();
    }
};

double maxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (std::isnan(a[i]) != std::isnan(b[i])) return INFINITY;
        if (!std::isnan(a[i])) d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

// ---- host references

// Brandes on the simple graph (no self-loops, no parallel edges), cuGraph's scaling.
std::vector<double> hostBetweenness(const HostGraph& h, bool symmetric, bool normalized, bool endpoints) {
    const int64_t n = h.numFrom;
    std::vector<std::set<int64_t>> adj(n);
    for (auto& e : h.edges)
        if (e.src != e.dst) adj[e.src].insert(e.dst);
    std::vector<double> bc(n, 0.0);
    for (int64_t s = 0; s < n; s++) {
        std::vector<int64_t> dist(n, -1), order;
        std::vector<double> sigma(n, 0), delta(n, 0);
        dist[s] = 0;
        sigma[s] = 1;
        std::deque<int64_t> queue{s};
        while (!queue.empty()) {
            int64_t v = queue.front();
            queue.pop_front();
            order.push_back(v);
            for (int64_t w : adj[v]) {
                if (dist[w] < 0) {
                    dist[w] = dist[v] + 1;
                    queue.push_back(w);
                }
                if (dist[w] == dist[v] + 1) sigma[w] += sigma[v];
            }
        }
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            int64_t v = *it;
            for (int64_t w : adj[v])
                if (dist[w] == dist[v] + 1) delta[v] += sigma[v] / sigma[w] * (1 + delta[w]);
        }
        for (int64_t v : order) {
            if (v == s) {
                if (endpoints) bc[s] += double(order.size() - 1);
            } else {
                bc[v] += delta[v] + (endpoints ? 1.0 : 0.0);
            }
        }
    }
    double nv = double(n), scale = 1.0;
    if (endpoints) {
        if (normalized) scale = nv * (nv - 1);
        else if (symmetric) scale = 2;
    } else if (normalized) {
        scale = (nv - 1) * (nv - 2);
    } else if (symmetric) {
        scale = 2;
    }
    if (scale > 0)
        for (auto& x : bc) x /= scale;
    return bc;
}

class OwnGraphTest : public GraphTest {};

// ---- HITS / Katz / eigenvector

TEST_F(OwnGraphTest, HitsKatzEigenvectorMatchCugraph) {
    if (!pluginPresent()) GTEST_SKIP() << "cuGraph plug-in not installed (OwnGraphTest.*Properties cover this)";
    const auto& api = plugins::cugraph("test");
    for (auto& [name, h] : testGraphs()) {
        for (bool sym : {false, true}) {
            HostGraph hg = sym ? symmetrize(h) : h;
            SCOPED_TRACE(name + (sym ? " symmetric" : " directed"));
            Device d(hg);
            const int64_t n = hg.numFrom;
            // HITS on the simple CSC.
            {
                auto csc = d.simpleBackward.view();
                auto h1 = deviceVector<double>(n), a1 = deviceVector<double>(n);
                auto h2 = deviceVector<double>(n), a2 = deviceVector<double>(n);
                std::string ownErr;
                try {
                    own::hits(csc, h1.data(), a1.data(), 1e-8, 500);
                } catch (const RuntimeException& e) {
                    ownErr = e.what();
                }
                auto c = pcsr(csc, false, false);
                std::string err = pluginCall([&](creekdb_plugin_error* e) {
                    return api.hits(pstream(), &c, h2.data(), a2.data(), 1e-8, 500, e);
                });
                EXPECT_EQ(ownErr.empty(), err.empty()) << ownErr << " | " << err.substr(0, 200);
                if (ownErr.empty() && err.empty()) {
                    EXPECT_LT(maxAbsDiff(toHost(h1), toHost(h2)), 1e-9) << "hubs";
                    EXPECT_LT(maxAbsDiff(toHost(a1), toHost(a2)), 1e-9) << "authorities";
                }
            }
            // Katz on the multigraph CSC, a few alphas (some diverge: both must fail).
            for (double alpha : {0.01, 0.1, 0.5}) {
                auto csc = d.t.backward.view();
                auto k1 = deviceVector<double>(n), k2 = deviceVector<double>(n);
                std::string ownErr;
                try {
                    own::katz(csc, k1.data(), alpha, 1.0, 1e-8, 200);
                } catch (const RuntimeException& e) {
                    ownErr = e.what();
                }
                auto c = pcsr(csc, false, true);
                std::string err = pluginCall([&](creekdb_plugin_error* e) {
                    return api.katz(pstream(), &c, k2.data(), alpha, 1.0, 1e-8, 200, e);
                });
                SCOPED_TRACE("katz alpha " + std::to_string(alpha));
                EXPECT_EQ(ownErr.empty(), err.empty()) << ownErr << " | " << err.substr(0, 200);
                if (ownErr.empty() && err.empty()) EXPECT_LT(maxAbsDiff(toHost(k1), toHost(k2)), 1e-9);
            }
            // Eigenvector on the multigraph CSC.
            {
                auto csc = d.t.backward.view();
                auto e1 = deviceVector<double>(n), e2 = deviceVector<double>(n);
                std::string ownErr;
                try {
                    own::eigenvector(csc, e1.data(), 1e-8, 500);
                } catch (const RuntimeException& e) {
                    ownErr = e.what();
                }
                auto c = pcsr(csc, false, true);
                std::string err = pluginCall([&](creekdb_plugin_error* e) {
                    return api.eigenvector(pstream(), &c, e2.data(), 1e-8, 500, e);
                });
                EXPECT_EQ(ownErr.empty(), err.empty()) << ownErr << " | " << err.substr(0, 200);
                if (ownErr.empty() && err.empty()) EXPECT_LT(maxAbsDiff(toHost(e1), toHost(e2)), 1e-9);
            }
        }
    }
}

TEST_F(OwnGraphTest, HitsKatzEigenvectorProperties) {
    // Star 1,2,3 -> 0 and 0 -> 1: 0 is the authority, hubs 1..3; both sum to 1.
    Device star(graphOf(4, {{1, 0}, {2, 0}, {3, 0}, {0, 1}}));
    auto hubs = deviceVector<double>(4), auth = deviceVector<double>(4);
    own::hits(star.simpleBackward.view(), hubs.data(), auth.data(), 1e-10, 500);
    auto hh = toHost(hubs), ah = toHost(auth);
    EXPECT_NEAR(std::accumulate(hh.begin(), hh.end(), 0.0), 1.0, 1e-12);
    EXPECT_NEAR(std::accumulate(ah.begin(), ah.end(), 0.0), 1.0, 1e-12);
    EXPECT_GT(ah[0], ah[1]);
    EXPECT_NEAR(hh[1], hh[2], 1e-12);
    // Katz on a directed path 0->1->2 (alpha 0.1, beta 1): 1, 1.1, 1.11.
    Device path(graphOf(3, {{0, 1}, {1, 2}}));
    auto k = deviceVector<double>(3);
    own::katz(path.t.backward.view(), k.data(), 0.1, 1.0, 1e-12, 100);
    auto kh = toHost(k);
    EXPECT_NEAR(kh[0], 1.0, 1e-12);
    EXPECT_NEAR(kh[1], 1.1, 1e-12);
    EXPECT_NEAR(kh[2], 1.11, 1e-12);
    // Katz with alpha above 1 / lambda on a cycle diverges: an error, as cuGraph.
    Device cycle(graphOf(3, {{0, 1}, {1, 2}, {2, 0}}));
    EXPECT_THROW(own::katz(cycle.t.backward.view(), k.data(), 2.0, 1.0, 1e-8, 50), RuntimeException);
    // Eigenvector of the undirected path 0-1-2: (1, sqrt 2, 1) / 2.
    Device upath(graphOf(3, {{0, 1}, {1, 0}, {1, 2}, {2, 1}}));
    auto ev = deviceVector<double>(3);
    own::eigenvector(upath.t.backward.view(), ev.data(), 1e-12, 1000);
    auto eh = toHost(ev);
    EXPECT_NEAR(eh[0], 0.5, 1e-6);
    EXPECT_NEAR(eh[1], std::sqrt(0.5), 1e-6);
    EXPECT_NEAR(eh[2], 0.5, 1e-6);
}

TEST_F(OwnGraphTest, IterationLimits) {
    Device d(randomGraph(60, 60, 200, 7));
    const int64_t n = 60;
    auto a = deviceVector<double>(n), b = deviceVector<double>(n);
    // Two rounds do not converge: an error, as cuGraph's.
    EXPECT_THROW(own::hits(d.simpleBackward.view(), a.data(), b.data(), 1e-8, 2), RuntimeException);
    if (pluginPresent()) {
        auto c = pcsr(d.simpleBackward.view(), false, false);
        EXPECT_NE(pluginCall([&](creekdb_plugin_error* e) {
            return plugins::cugraph("test").hits(pstream(), &c, a.data(), b.data(), 1e-8, 2, e);
        }), "") << "cuGraph's HITS converged in 2 rounds";
    }
    // maxIterations < 1 is refused (cuGraph: fails for 0, never stops for -1).
    for (int64_t it : {0, -1}) {
        EXPECT_THROW(own::hits(d.simpleBackward.view(), a.data(), b.data(), 1e-8, it), RuntimeException);
        EXPECT_THROW(own::katz(d.t.backward.view(), a.data(), 0.01, 1.0, 1e-8, it), RuntimeException);
        EXPECT_THROW(own::eigenvector(d.t.backward.view(), a.data(), 1e-8, it), RuntimeException);
    }
}

// ---- betweenness

TEST_F(OwnGraphTest, BetweennessMatchesBrandesAndCugraph) {
    const bool plugin = pluginPresent();
    for (auto& [name, h] : testGraphs()) {
        for (bool sym : {false, true}) {
            HostGraph hg = sym ? symmetrize(h) : h;
            Device d(hg);
            const int64_t n = hg.numFrom;
            for (bool normalized : {false, true}) {
                for (bool endpoints : {false, true}) {
                    SCOPED_TRACE(name + (sym ? " symmetric" : " directed") + (normalized ? " normalized" : "") +
                                 (endpoints ? " endpoints" : ""));
                    auto v1 = deviceVector<double>(n);
                    own::betweenness(d.simpleForward.view(), sym, normalized, endpoints, v1.data());
                    auto mine = toHost(v1);
                    auto want = hostBetweenness(hg, sym, normalized, endpoints);
                    for (int64_t i = 0; i < n; i++) EXPECT_NEAR(mine[i], want[i], 1e-9 * (1 + std::fabs(want[i]))) << i;
                    if (!plugin) continue;
                    auto v2 = deviceVector<double>(n);
                    auto c = pcsr(d.simpleForward.view(), sym, false);
                    std::string err = pluginCall([&](creekdb_plugin_error* e) {
                        return plugins::cugraph("test").betweenness(pstream(), &c, normalized, endpoints, v2.data(), e);
                    });
                    ASSERT_EQ(err, "");
                    auto theirs = toHost(v2);
                    for (int64_t i = 0; i < n; i++) {
                        EXPECT_NEAR(mine[i], theirs[i], 1e-9 * (1 + std::fabs(theirs[i]))) << "vs cuGraph at " << i;
                    }
                }
            }
        }
    }
}

// Several batches of sources: a 3000-vertex random graph (3 batches at the default 160 MiB), and a small graph
// with a budget of 7 sources per batch; with and without gpu_deterministic.
TEST_F(OwnGraphTest, BetweennessInBatchesAndDeterministic) {
    std::vector<std::pair<HostGraph, int64_t>> cases{{randomGraph(3000, 3000, 12000, 41), 0},
        {randomGraph(300, 300, 1500, 8), 44 * 300 * 7}};
    for (auto& [h, budget] : cases) {
        SCOPED_TRACE(std::to_string(h.numFrom) + " vertices, budget " + std::to_string(budget));
        Device d(h);
        const int64_t n = h.numFrom;
        // The deterministic transposed copy comes out of the budget: give it room on the small graph.
        const int64_t detBudget = budget == 0 ? 0 : budget + 24 * 1500 + 8 * 301 + 4096;
        for (bool flags : {true, false}) { // normalized and endpoints both on, both off
            auto want = hostBetweenness(h, false, flags, flags);
            std::vector<double> first;
            for (bool deterministic : {false, true, true}) {
                SCOPED_TRACE(std::string(flags ? "normalized, endpoints" : "raw") + (deterministic ? ", deterministic" : ""));
                auto v = deviceVector<double>(n);
                own::betweenness(d.simpleForward.view(), false, flags, flags, v.data(), deterministic,
                    deterministic ? detBudget : budget);
                auto got = toHost(v);
                for (int64_t i = 0; i < n; i++) ASSERT_NEAR(got[i], want[i], 1e-9 * (1 + std::fabs(want[i]))) << i;
                if (deterministic) {
                    if (first.empty()) first = got;
                    else EXPECT_EQ(std::memcmp(first.data(), got.data(), n * sizeof(double)), 0) << "not the same bits";
                }
            }
        }
    }
    // One source's arrays above the budget: an error, not a silent overrun (sizes below 1 MiB in bytes).
    Device small(graphOf(4, {{0, 1}, {1, 2}}));
    auto v = deviceVector<double>(4);
    try {
        own::betweenness(small.simpleForward.view(), false, true, false, v.data(), false, 100);
        ADD_FAILURE() << "no error";
    } catch (const RuntimeException& e) {
        EXPECT_NE(std::string(e.what()).find("176 bytes per source"), std::string::npos) << e.what();
    }
    // Symmetric: the deterministic pull uses the graph itself (no transposed copy), same answer.
    HostGraph sym = symmetrize(randomGraph(200, 200, 800, 5));
    Device ds(sym);
    auto want = hostBetweenness(sym, true, false, false);
    auto sv = deviceVector<double>(200);
    own::betweenness(ds.simpleForward.view(), true, false, false, sv.data(), true);
    auto got = toHost(sv);
    for (int64_t i = 0; i < 200; i++) EXPECT_NEAR(got[i], want[i], 1e-9 * (1 + std::fabs(want[i]))) << i;
}

// 1100 layers of 2 vertices, each joined to the next by all 4 edges: 2^1098 shortest paths from the first layer to
// the last, beyond a double. An error, not NaN (cuGraph's sigma overflows to inf). Also when only a later batch of
// sources overflows: 10 vertices of a path first, a budget of a few sources per batch.
TEST_F(OwnGraphTest, BetweennessPathCountOverflowIsAnError) {
    const int64_t layers = 1100;
    std::vector<std::pair<int64_t, int64_t>> edges;
    for (int64_t l = 0; l + 1 < layers; l++)
        for (int64_t a = 0; a < 2; a++)
            for (int64_t b = 0; b < 2; b++) edges.push_back({2 * l + a, 2 * (l + 1) + b});
    for (int64_t offset : {0, 10}) {
        std::vector<std::pair<int64_t, int64_t>> shifted;
        for (int64_t i = 0; i + 1 < offset; i++) shifted.push_back({i, i + 1});
        for (auto [a, b] : edges) shifted.push_back({a + offset, b + offset});
        const int64_t n = 2 * layers + offset;
        Device d(graphOf(n, shifted));
        auto v = deviceVector<double>(n);
        const int64_t budget = offset == 0 ? 0 : 44 * n * 10; // later batches: some sources of the path come first
        for (bool deterministic : {false, true}) {
            SCOPED_TRACE(std::to_string(offset) + (deterministic ? " deterministic" : ""));
            try {
                own::betweenness(d.simpleForward.view(), false, true, false, v.data(), deterministic, budget);
                ADD_FAILURE() << "no error";
            } catch (const RuntimeException& e) {
                EXPECT_NE(std::string(e.what()).find("exceeds the range of a double"), std::string::npos) << e.what();
            }
        }
    }
}

// gpu_deterministic through the algorithms.h entry point (AlgoGraph::deterministic), direction BOTH.
TEST_F(OwnGraphTest, BetweennessCentralityDeterministicEntryPoint) {
    HostGraph h = randomGraph(500, 500, 2500, 12);
    Topology t = deviceTopology(h);
    AlgoGraph ag;
    ag.forward = t.forward.view();
    ag.backward = t.backward.view();
    ag.direction = Direction::BOTH;
    ag.deterministic = true;
    auto want = hostBetweenness(symmetrize(h), false, true, false); // symmetric = false: as algorithms.cu passes
    std::vector<double> first;
    for (int run = 0; run < 2; run++) {
        auto got = columnToHost<double>(betweennessCentrality(ag, true, false)->view().column(1));
        for (size_t i = 0; i < got.size(); i++) ASSERT_NEAR(got[i], want[i], 1e-9 * (1 + std::fabs(want[i]))) << i;
        if (run == 0) first = got;
        else EXPECT_EQ(std::memcmp(first.data(), got.data(), got.size() * sizeof(double)), 0);
    }
}

// ---- node2vec walks

struct Walks {
    std::vector<int64_t> v;
    int64_t width;
    int64_t at(int64_t w, int64_t i) const { return v[w * width + i]; }
};

using WalkFn = std::function<void(const CsrView&, const double*, const int64_t*, int64_t, int64_t, double, double,
    uint64_t, int64_t*)>;

WalkFn ownWalks() {
    return [](const CsrView& g, const double* w, const int64_t* s, int64_t k, int64_t len, double p, double q,
               uint64_t seed, int64_t* out) { own::node2vecWalks(g, w, s, k, len, p, q, seed, out); };
}

WalkFn pluginWalks() {
    return [](const CsrView& g, const double* w, const int64_t* s, int64_t k, int64_t len, double p, double q,
               uint64_t seed, int64_t* out) {
        auto c = pcsr(g, false, true);
        std::string err = pluginCall([&](creekdb_plugin_error* e) {
            return plugins::cugraph("test").node2vec_walks(pstream(), &c, w, s, k, len, p, q, seed, out, e);
        });
        if (!err.empty()) throw RuntimeException(err);
    };
}

Walks runWalks(const WalkFn& f, const CsrView& g, const double* weights, const std::vector<int64_t>& starts,
    int64_t len, double p, double q, uint64_t seed) {
    auto s = toDevice(starts);
    auto out = deviceVector<int64_t>(starts.size() * (len + 1));
    f(g, weights, s.data(), int64_t(starts.size()), len, p, q, seed, out.data());
    gpu::stream().sync();
    return Walks{toHost(out), len + 1};
}

void checkLegal(const HostGraph& h, const Walks& w, const std::vector<int64_t>& starts, const std::string& who) {
    std::set<std::pair<int64_t, int64_t>> edges;
    std::vector<int64_t> outDegree(h.numFrom, 0);
    for (auto& e : h.edges) {
        edges.insert({e.src, e.dst});
        outDegree[e.src]++;
    }
    for (size_t k = 0; k < starts.size(); k++) {
        ASSERT_EQ(w.at(k, 0), starts[k]) << who;
        bool ended = false;
        for (int64_t i = 1; i < w.width; i++) {
            int64_t a = w.at(k, i - 1), b = w.at(k, i);
            if (ended) {
                ASSERT_EQ(b, -1) << who << " walk " << k;
                continue;
            }
            if (b == -1) {
                // A walk stops only at a vertex without out-edges.
                ASSERT_EQ(outDegree[a], 0) << who << " walk " << k << " stopped at " << a;
                ended = true;
                continue;
            }
            ASSERT_TRUE(edges.count({a, b})) << who << " walk " << k << " step " << a << "->" << b;
        }
    }
}

TEST_F(OwnGraphTest, Node2VecWalksAreLegalAndReproducible) {
    for (auto& [name, h] : testGraphs()) {
        SCOPED_TRACE(name);
        Device d(h);
        std::vector<int64_t> starts;
        for (int64_t r = 0; r < 3; r++)
            for (int64_t v = 0; v < h.numFrom; v++) starts.push_back(v);
        std::vector<double> w(h.edges.size());
        std::mt19937 rng(3);
        for (auto& x : w) x = 0.5 + rng() % 4;
        // Weights per CSR position (by edge id).
        auto ids = toHost(d.t.forward.edgeIds());
        std::vector<double> pw(ids.size());
        for (size_t i = 0; i < ids.size(); i++) pw[i] = w[ids[i]];
        auto wd = toDevice(pw);
        for (const double* weights : {static_cast<const double*>(nullptr), static_cast<const double*>(wd.data())}) {
            auto a = runWalks(ownWalks(), d.t.forward.view(), weights, starts, 12, 0.5, 2.0, 42);
            checkLegal(h, a, starts, "own");
            auto b = runWalks(ownWalks(), d.t.forward.view(), weights, starts, 12, 0.5, 2.0, 42);
            EXPECT_EQ(a.v, b.v) << "same seed, same walks";
            auto c = runWalks(ownWalks(), d.t.forward.view(), weights, starts, 12, 0.5, 2.0, 43);
            if (h.edges.size() > 10) EXPECT_NE(a.v, c.v) << "another seed, other walks";
            if (pluginPresent()) {
                auto e = runWalks(pluginWalks(), d.t.forward.view(), weights, starts, 12, 0.5, 2.0, 42);
                checkLegal(h, e, starts, "cuGraph");
            }
        }
    }
}

// Two-step walks from vertex 0 of a small directed multigraph: the frequencies of (step 1, step 2)
// against node2vec's probabilities. 3 -> 0 exists but 0 -> 3 does not (t "adjacent" to x means t -> x),
// 1 -> 4 twice (parallel edges count twice).
TEST_F(OwnGraphTest, Node2VecTransitionFrequencies) {
    HostGraph h = graphOf(5, {{0, 1}, {0, 2}, {1, 0}, {1, 2}, {1, 3}, {3, 0}, {2, 1}, {1, 4}, {1, 4}, {2, 3}});
    Device d(h);
    std::vector<double> w(h.edges.size());
    for (size_t i = 0; i < w.size(); i++) w[i] = 1.0 + double(i % 3);
    auto ids = toHost(d.t.forward.edgeIds());
    std::vector<double> pw(ids.size());
    for (size_t i = 0; i < ids.size(); i++) pw[i] = w[ids[i]];
    auto wd = toDevice(pw);
    std::map<std::pair<int64_t, int64_t>, double> edgeWeight; // summed over parallel edges
    for (size_t i = 0; i < h.edges.size(); i++) edgeWeight[{h.edges[i].src, h.edges[i].dst}] += w[i];
    const int64_t N = 200000;
    std::vector<int64_t> starts(N, 0);
    std::map<std::pair<double, double>, std::map<std::pair<int64_t, int64_t>, double>> unweightedExpect;
    for (bool weighted : {false, true}) {
        // p or q 1e-3: most candidates are refused, so the exact draw after 32 refusals is exercised.
        for (auto [p, q] : {std::pair{0.5, 2.0}, std::pair{2.0, 0.25}, std::pair{1.0, 1.0}, std::pair{1e-3, 1.0},
                 std::pair{1.0, 1e-3}}) {
            // Expected joint distribution.
            auto weightOf = [&](int64_t a, int64_t b) {
                double s = 0;
                for (size_t i = 0; i < h.edges.size(); i++)
                    if (h.edges[i].src == a && h.edges[i].dst == b) s += weighted ? w[i] : 1.0;
                return s;
            };
            std::map<std::pair<int64_t, int64_t>, double> expect;
            double first = 0;
            for (int64_t v = 0; v < 5; v++) first += weightOf(0, v);
            for (int64_t v = 0; v < 5; v++) {
                double pv = weightOf(0, v) / first;
                if (pv == 0) continue;
                double total = 0;
                std::vector<double> bx(5);
                for (int64_t x = 0; x < 5; x++) {
                    double bias = x == 0 ? 1 / p : (edgeWeight.count({0, x}) ? 1.0 : 1 / q);
                    bx[x] = weightOf(v, x) * bias;
                    total += bx[x];
                }
                for (int64_t x = 0; x < 5; x++)
                    if (bx[x] > 0) expect[{v, x}] = pv * bx[x] / total;
            }
            if (!weighted) unweightedExpect[{p, q}] = expect;
            std::vector<std::pair<std::string, WalkFn>> impls{{"own", ownWalks()}};
            if (pluginPresent()) impls.push_back({"cuGraph", pluginWalks()});
            for (auto& [who, f] : impls) {
                SCOPED_TRACE(who + (weighted ? " weighted" : "") + " p " + std::to_string(p) + " q " + std::to_string(q));
                auto walks = runWalks(f, d.t.forward.view(), weighted ? wd.data() : nullptr, starts, 2, p, q, 1234);
                std::map<std::pair<int64_t, int64_t>, int64_t> seen;
                for (int64_t k = 0; k < N; k++) seen[{walks.at(k, 1), walks.at(k, 2)}]++;
                // cuGraph 26.10 ignores the weights: its weighted walks follow the unweighted probabilities. This pins
                // that down (it fails if a cuGraph release starts using them).
                const auto& want = who == "cuGraph" && weighted ? unweightedExpect[{p, q}] : expect;
                for (auto& [key, count] : seen) EXPECT_TRUE(want.count(key)) << key.first << "," << key.second;
                for (auto& [key, prob] : want) {
                    double f2 = double(seen[key]) / N;
                    double sd = std::sqrt(prob * (1 - prob) / N);
                    EXPECT_NEAR(f2, prob, 5 * sd + 1e-4) << key.first << "," << key.second;
                }
            }
        }
    }
}

TEST_F(OwnGraphTest, Node2VecRefusesBadWeights) {
    Device d(graphOf(3, {{0, 1}, {1, 2}, {2, 0}}));
    auto s = toDevice(std::vector<int64_t>{0});
    auto out = deviceVector<int64_t>(4);
    for (double bad : {-1.0, std::nan(""), static_cast<double>(INFINITY)}) {
        auto w = toDevice(std::vector<double>{1.0, bad, 1.0});
        EXPECT_THROW(own::node2vecWalks(d.t.forward.view(), w.data(), s.data(), 1, 3, 1.0, 1.0, 1, out.data()),
            RuntimeException);
    }
    // Finite weights whose sum over a vertex's out-edges is not.
    Device two(graphOf(2, {{0, 1}, {0, 1}, {1, 0}}));
    auto big = toDevice(std::vector<double>{1e308, 1e308, 1.0});
    EXPECT_THROW(own::node2vecWalks(two.t.forward.view(), big.data(), s.data(), 1, 3, 1.0, 1.0, 1, out.data()),
        RuntimeException);
    // All out-edges of 1 weigh 0: the walk ends there, as at a vertex without out-edges.
    auto w = toDevice(std::vector<double>{1.0, 0.0, 1.0});
    own::node2vecWalks(d.t.forward.view(), w.data(), s.data(), 1, 3, 1.0, 1.0, 1, out.data());
    EXPECT_EQ(toHost(out), (std::vector<int64_t>{0, 1, -1, -1}));
}

// ---- Leiden

double hostModularity(int64_t n, const std::vector<std::tuple<int64_t, int64_t, double>>& und,
    const std::vector<int64_t>& c, double resolution) {
    // und: every undirected edge once (a != b).
    double m2 = 0;
    std::vector<double> k(n, 0);
    std::map<int64_t, double> tot;
    double inside = 0;
    for (auto& [a, b, w] : und) {
        m2 += 2 * w;
        k[a] += w;
        k[b] += w;
        if (c[a] == c[b]) inside += 2 * w;
    }
    for (int64_t v = 0; v < n; v++) tot[c[v]] += k[v];
    double sq = 0;
    for (auto& [_, t] : tot) sq += (t / m2) * (t / m2);
    return inside / m2 - resolution * sq;
}

struct Undirected {
    int64_t n;
    std::vector<std::tuple<int64_t, int64_t, double>> edges; // a < b, summed weights
    Csr csr;
    rmm::device_uvector<double> weights = deviceVector<double>(0);
};

Undirected undirectedOf(const HostGraph& h) {
    Undirected u;
    u.n = h.numFrom;
    std::map<std::pair<int64_t, int64_t>, double> sum;
    for (auto& e : h.edges)
        if (e.src != e.dst) sum[{std::min(e.src, e.dst), std::max(e.src, e.dst)}] += 1.0;
    std::vector<std::tuple<int64_t, int64_t, int64_t>> both;
    std::vector<double> w;
    for (auto& [k, x] : sum) {
        u.edges.push_back({k.first, k.second, x});
        both.push_back({k.first, k.second, int64_t(w.size())});
        w.push_back(x);
        both.push_back({k.second, k.first, int64_t(w.size())});
        w.push_back(x);
    }
    auto hc = hostCsr(u.n, both);
    u.csr = Csr(u.n, u.n, int64_t(hc.indices.size()));
    auto off = toDevice(hc.offsets), ind = toDevice(hc.indices);
    GG_CUDA_CHECK(cudaMemcpy(u.csr.offsets().data(), off.data(), off.size() * 8, cudaMemcpyDeviceToDevice));
    if (!hc.indices.empty()) {
        GG_CUDA_CHECK(cudaMemcpy(u.csr.indices().data(), ind.data(), ind.size() * 8, cudaMemcpyDeviceToDevice));
        auto idd = toDevice(hc.edgeIds);
        GG_CUDA_CHECK(cudaMemcpy(u.csr.edgeIds().data(), idd.data(), idd.size() * 8, cudaMemcpyDeviceToDevice));
    }
    std::vector<double> pw(hc.edgeIds.size());
    for (size_t i = 0; i < pw.size(); i++) pw[i] = w[hc.edgeIds[i]];
    u.weights = toDevice(pw);
    return u;
}

// Every community connected through its own edges.
void expectConnectedCommunities(const Undirected& u, const std::vector<int64_t>& c) {
    std::vector<std::vector<int64_t>> adj(u.n);
    for (auto& [a, b, w] : u.edges) {
        adj[a].push_back(b);
        adj[b].push_back(a);
    }
    std::map<int64_t, int64_t> members;
    for (int64_t v = 0; v < u.n; v++) members[c[v]]++;
    std::set<int64_t> done;
    for (int64_t v = 0; v < u.n; v++) {
        if (done.count(c[v])) continue;
        done.insert(c[v]);
        std::vector<char> seen(u.n, 0);
        std::vector<int64_t> stack{v};
        seen[v] = 1;
        int64_t reached = 0;
        while (!stack.empty()) {
            int64_t x = stack.back();
            stack.pop_back();
            reached++;
            for (int64_t y : adj[x])
                if (!seen[y] && c[y] == c[v]) seen[y] = 1, stack.push_back(y);
        }
        EXPECT_EQ(reached, members[c[v]]) << "community of " << v << " is not connected";
    }
}

TEST_F(OwnGraphTest, LeidenCommunitiesConnectedAndModularityAsCugraph) {
    std::vector<Named> graphs = testGraphs();
    graphs.push_back({"random2000", randomGraph(2000, 2000, 8000, 21)});
    graphs.push_back({"powerlaw3000", powerLaw(3000, 15000, 22)});
    for (auto& [name, h] : graphs) {
        SCOPED_TRACE(name);
        auto u = undirectedOf(h);
        const int64_t n = u.n;
        auto c1 = deviceVector<int64_t>(n);
        double q1 = own::leiden(u.csr.view(), u.weights.data(), c1.data(), 100, 1e-7, 1.0, 1.0, 42);
        auto mine = toHost(c1);
        for (auto x : mine) ASSERT_TRUE(x >= 0 && x < n);
        expectConnectedCommunities(u, mine);
        if (!u.edges.empty()) EXPECT_NEAR(q1, hostModularity(n, u.edges, mine, 1.0), 1e-9);
        // Isolated vertices are alone.
        std::vector<int64_t> deg(n, 0);
        for (auto& [a, b, w] : u.edges) deg[a]++, deg[b]++;
        std::map<int64_t, int64_t> size;
        for (auto x : mine) size[x]++;
        for (int64_t v = 0; v < n; v++)
            if (deg[v] == 0) EXPECT_EQ(size[mine[v]], 1);
        if (!pluginPresent() || u.edges.empty()) {
            std::printf("[leiden] %-14s own Q %.6f\n", name.c_str(), q1);
            continue;
        }
        // cuGraph on the vertices with edges (it reads out of bounds with isolated ones, algorithms.cu).
        std::vector<int64_t> newId(n, -1);
        int64_t k = 0;
        for (int64_t v = 0; v < n; v++)
            if (deg[v] > 0) newId[v] = k++;
        HostGraph sub;
        sub.numFrom = sub.numTo = k;
        for (auto& [a, b, w] : u.edges) {
            for (int r = 0; r < int(w); r++) sub.edges.push_back({newId[a], newId[b], int64_t(sub.edges.size())});
        }
        auto su = undirectedOf(sub);
        auto c2 = deviceVector<int64_t>(k);
        double q2 = 0;
        auto c = pcsr(su.csr.view(), true, false);
        std::string err = pluginCall([&](creekdb_plugin_error* e) {
            return plugins::cugraph("test").leiden(pstream(), &c, su.weights.data(), c2.data(), 100, 1.0, 1.0, 42, &q2, e);
        });
        ASSERT_EQ(err, "");
        // cuGraph's partition on the whole graph (its own modularity figure is not always the partition's).
        auto theirs = toHost(c2);
        std::vector<int64_t> full(n);
        int64_t disconnectedCommunities = 0;
        for (int64_t v = 0; v < n; v++) full[v] = newId[v] >= 0 ? theirs[newId[v]] : n + v;
        {
            // Count cuGraph communities that are not connected (informational).
            std::vector<std::vector<int64_t>> adj(n);
            for (auto& [a, b, w] : u.edges) adj[a].push_back(b), adj[b].push_back(a);
            std::map<int64_t, int64_t> members;
            for (int64_t v = 0; v < n; v++) members[full[v]]++;
            std::set<int64_t> done;
            for (int64_t v = 0; v < n; v++) {
                if (!done.insert(full[v]).second) continue;
                std::vector<char> seen(n, 0);
                std::vector<int64_t> stack{v};
                seen[v] = 1;
                int64_t reached = 0;
                while (!stack.empty()) {
                    int64_t x = stack.back();
                    stack.pop_back();
                    reached++;
                    for (int64_t y : adj[x])
                        if (!seen[y] && full[y] == full[v]) seen[y] = 1, stack.push_back(y);
                }
                if (reached != members[full[v]]) disconnectedCommunities++;
            }
        }
        const double q2host = hostModularity(n, u.edges, full, 1.0);
        std::printf("[leiden] %-14s own Q %.6f  cuGraph Q %.6f (reported %.6f, %ld disconnected communities)\n",
            name.c_str(), q1, q2host, q2, (long)disconnectedCommunities);
        EXPECT_GE(q1, q2host - 0.02) << "modularity clearly below cuGraph's";
    }
}

// gpu_deterministic (CFG-35): the same communities and the same modularity bits every run.
TEST_F(OwnGraphTest, LeidenDeterministic) {
    auto u = undirectedOf(powerLaw(3000, 15000, 22));
    std::vector<int64_t> firstLabels;
    double firstQ = 0;
    for (int run = 0; run < 2; run++) {
        auto c = deviceVector<int64_t>(u.n);
        const double q = own::leiden(u.csr.view(), u.weights.data(), c.data(), 100, 1e-7, 1.0, 1.0, 42, true);
        auto labels = toHost(c);
        expectConnectedCommunities(u, labels);
        EXPECT_NEAR(q, hostModularity(u.n, u.edges, labels, 1.0), 1e-9);
        if (run == 0) {
            firstLabels = labels;
            firstQ = q;
        } else {
            EXPECT_EQ(labels, firstLabels);
            EXPECT_EQ(std::memcmp(&q, &firstQ, sizeof q), 0);
        }
    }
}

// ---- timing (GG_OWN_TIMING=1)

template <typename F>
double seconds(F&& f) {
    gpu::stream().sync();
    auto t0 = std::chrono::steady_clock::now();
    f();
    gpu::stream().sync();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

TEST_F(OwnGraphTest, Timing) {
    if (!std::getenv("GG_OWN_TIMING")) GTEST_SKIP() << "set GG_OWN_TIMING=1";
    const bool plugin = pluginPresent();
    auto report = [&](const char* what, const char* graph, double own, double cg) {
        std::printf("[timing] %-12s %-30s own %8.3f s   cuGraph %s\n", what, graph, own,
            plugin && cg >= 0 ? (std::to_string(cg) + " s").c_str() : "-");
        std::fflush(stdout);
    };
    // Device memory of the algorithms.h entry points (projection, simple graphs, our kernels) beyond the graph's
    // CSR + CSC, on the 1M-edge graph: GG_OWN_TIMING=memory.
    if (std::string(std::getenv("GG_OWN_TIMING")) == "memory") {
        auto g = powerLaw(100000, 1000000, 31);
        Topology t = deviceTopology(g);
        AlgoGraph ag;
        ag.forward = t.forward.view();
        ag.backward = t.backward.view();
        gpu::stream().sync();
        const uint64_t graphBytes = gpu::memoryUsed();
        auto measure = [&](const char* what, auto&& f) {
            gpu::resetMemoryPeak();
            const uint64_t before = gpu::memoryUsed();
            f();
            gpu::stream().sync();
            std::printf("[memory] %-12s graph %.1f MiB, peak beyond it %.1f MiB (%.1f bytes per edge)\n", what,
                graphBytes / 1048576.0, (gpu::memoryPeak() - before) / 1048576.0,
                double(gpu::memoryPeak() - before) / double(g.edges.size()));
        };
        measure("hits", [&] { hits(ag); });
        std::vector<int64_t> inDegree(g.numFrom, 0);
        for (auto& e : g.edges) inDegree[e.dst]++;
        const double alpha = 0.5 / double(*std::max_element(inDegree.begin(), inDegree.end()));
        measure("katz", [&] { katzCentrality(ag, alpha); });
        measure("eigenvector", [&] { eigenvectorCentrality(ag, 1e-6, 1000); });
        measure("leiden", [&] { leiden(ag); });
        return;
    }
    // GG_OWN_TIMING=centrality / leiden / betweenness runs one part, anything else all.
    const std::string part = std::getenv("GG_OWN_TIMING");
    auto runs = [&](const char* p) { return part == p || (part != "centrality" && part != "leiden" && part != "betweenness"); };
    // 1M edges for the power iterations, node2vec and Leiden.
    auto big = powerLaw(100000, 1000000, 31);
    if (runs("centrality")) {
        Device d(big);
        const int64_t n = big.numFrom;
        auto a = deviceVector<double>(n), b = deviceVector<double>(n);
        const auto* api = plugin ? &plugins::cugraph("test") : nullptr;
        auto simple = d.simpleBackward.view();
        auto cs = pcsr(simple, false, false);
        auto cm = pcsr(d.t.backward.view(), false, true);
        // Warm-up both.
        own::hits(simple, a.data(), b.data(), 1e-8, 500);
        if (api) pluginCall([&](creekdb_plugin_error* e) { return api->hits(pstream(), &cs, a.data(), b.data(), 1e-8, 500, e); });
        double t1 = seconds([&] { own::hits(simple, a.data(), b.data(), 1e-8, 500); });
        double t2 = api ? seconds([&] { pluginCall([&](creekdb_plugin_error* e) { return api->hits(pstream(), &cs, a.data(), b.data(), 1e-8, 500, e); }); }) : 0;
        report("hits", "powerlaw 100k / 1M", t1, t2);
        // alpha below 1 / (largest in-degree) <= 1 / lambda: converges.
        std::vector<int64_t> inDegree(n, 0);
        for (auto& e : big.edges) inDegree[e.dst]++;
        const double alpha = 0.5 / double(*std::max_element(inDegree.begin(), inDegree.end()));
        t1 = seconds([&] { own::katz(d.t.backward.view(), a.data(), alpha, 1.0, 1e-8, 500); });
        t2 = api ? seconds([&] { EXPECT_EQ(pluginCall([&](creekdb_plugin_error* e) { return api->katz(pstream(), &cm, a.data(), alpha, 1.0, 1e-8, 500, e); }), ""); }) : 0;
        report("katz", "powerlaw 100k / 1M", t1, t2);
        t1 = seconds([&] { own::eigenvector(d.t.backward.view(), a.data(), 1e-6, 1000); });
        t2 = api ? seconds([&] { EXPECT_EQ(pluginCall([&](creekdb_plugin_error* e) { return api->eigenvector(pstream(), &cm, a.data(), 1e-6, 1000, e); }), ""); }) : 0;
        report("eigenvector", "powerlaw 100k / 1M", t1, t2);
        // node2vec, 20 steps: one walk from every vertex (both), ten (ours only: cuGraph's walks of 1M starts went past
        // the 1 GiB pool and did not finish in 3 minutes, 2026-12-13).
        for (int64_t perVertex : {1, 10}) {
            std::vector<int64_t> starts(perVertex * n);
            for (size_t i = 0; i < starts.size(); i++) starts[i] = int64_t(i) % n;
            auto sd = toDevice(starts);
            auto out = deviceVector<int64_t>(starts.size() * 21);
            auto fw = pcsr(d.t.forward.view(), false, true);
            const int64_t k = int64_t(starts.size());
            t1 = seconds([&] { own::node2vecWalks(d.t.forward.view(), nullptr, sd.data(), k, 20, 0.5, 2.0, 1, out.data()); });
            t2 = api && perVertex == 1 ? seconds([&] { EXPECT_EQ(pluginCall([&](creekdb_plugin_error* e) { return api->node2vec_walks(pstream(), &fw, nullptr, sd.data(), k, 20, 0.5, 2.0, 1, out.data(), e); }), ""); }) : -1;
            const std::string name = "powerlaw 100k / 1M, " + std::to_string(k / 1000) + "k walks";
            report("node2vec", name.c_str(), t1, t2);
        }
    }
    if (runs("leiden")) {
        auto u = undirectedOf(big);
        auto c1 = deviceVector<int64_t>(u.n);
        double q1 = 0, q2 = 0;
        double t1 = seconds([&] { q1 = own::leiden(u.csr.view(), u.weights.data(), c1.data(), 100, 1e-7, 1.0, 1.0, 42); });
        double t2 = 0;
        if (plugin) {
            // Vertices with edges only (see the Leiden test); the power-law graph has isolated ones.
            std::vector<int64_t> deg(u.n, 0), newId(u.n, -1);
            for (auto& [a, b, w] : u.edges) deg[a]++, deg[b]++;
            int64_t k = 0;
            for (int64_t v = 0; v < u.n; v++)
                if (deg[v]) newId[v] = k++;
            HostGraph sub;
            sub.numFrom = sub.numTo = k;
            for (auto& [a, b, w] : u.edges)
                for (int r = 0; r < int(w); r++) sub.edges.push_back({newId[a], newId[b], int64_t(sub.edges.size())});
            auto su = undirectedOf(sub);
            auto c2 = deviceVector<int64_t>(k);
            auto c = pcsr(su.csr.view(), true, false);
            t2 = seconds([&] { pluginCall([&](creekdb_plugin_error* e) { return plugins::cugraph("test").leiden(pstream(), &c, su.weights.data(), c2.data(), 100, 1.0, 1.0, 42, &q2, e); }); });
            auto theirs = toHost(c2);
            std::vector<int64_t> full(u.n);
            for (int64_t v = 0; v < u.n; v++) full[v] = newId[v] >= 0 ? theirs[newId[v]] : u.n + v;
            q2 = hostModularity(u.n, u.edges, full, 1.0);
        }
        report("leiden", "powerlaw 100k / 1M", t1, t2);
        double t3 = 0;
        const double q3 = [&] {
            double q = 0;
            t3 = seconds([&] { q = detail::gpuLouvain(u.csr.view(), u.weights.data(), 100, 1e-7, 1.0).modularity; });
            return q;
        }();
        std::printf("[timing] leiden modularity own %.6f cuGraph %.6f (of its partition); our Louvain %.6f in %.3f s\n", q1,
            q2, q3, t3);
    }
    // Betweenness (exact, a BFS from every vertex). cuGraph only on the small graph: on 10k vertices / 100k
    // edges it went past the 1 GiB pool into host memory until the process was killed (2026-12-13).
    if (runs("betweenness")) {
        for (auto [n, m, withPlugin] : {std::tuple{2000, 20000, true}, std::tuple{10000, 100000, false}}) {
            auto g = powerLaw(n, m, 32);
            Device d(g);
            auto a = deviceVector<double>(g.numFrom);
            double t1 = seconds([&] { own::betweenness(d.simpleForward.view(), false, true, false, a.data()); });
            double t2 = 0;
            if (plugin && withPlugin) {
                auto c = pcsr(d.simpleForward.view(), false, false);
                t2 = seconds([&] { EXPECT_EQ(pluginCall([&](creekdb_plugin_error* e) { return plugins::cugraph("test").betweenness(pstream(), &c, 1, 0, a.data(), e); }), ""); });
            }
            const std::string name = "powerlaw " + std::to_string(n / 1000) + "k / " + std::to_string(m / 1000) + "k";
            report("betweenness", name.c_str(), t1, withPlugin ? t2 : -1);
        }
    }
}

} // namespace
