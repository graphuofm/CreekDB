// Temporal analytics through creekdb::Connection against brute force on the host (guide/10 TN-02,
// TN-03, TN-04, TN-06).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <sstream>

#include <cudf/interop.hpp>
#include <cudf/unary.hpp>
#include <dlpack/dlpack.h>

#include "common/gpu.h"
#include "e2e_util.h"
#include "creekdb/dlpack_export.h"
#include "reference/r1.h"
#include "reference/temporal_graph.h"
#include "temporal/counter_rng.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

using Rows = std::vector<std::string>;

class TemporalE2EAnalyticsTest : public TemporalE2E {
protected:
    // A random graph, loaded; edges in stream order (t, eid).
    ref::TemporalGraph randomGraph(uint64_t seed, int n, int m, int span) {
        std::mt19937_64 rng(seed);
        ref::TemporalGraph g;
        g.numVertices = n;
        for (int e = 0; e < m; ++e) {
            auto a = static_cast<int32_t>(rng() % n);
            auto b = static_cast<int32_t>(rng() % n);
            g.edges.push_back({a, b, static_cast<int64_t>(rng() % span), e});
        }
        loadGraph(g, "INT64", true);
        return g;
    }
    // id -> value from "id|value" rows.
    std::map<int, double> values(const std::string& q) {
        std::map<int, double> out;
        for (const auto& r : rows(q)) {
            const auto bar = r.find('|');
            out[std::stoi(r.substr(0, bar))] = std::stod(r.substr(bar + 1));
        }
        return out;
    }
};

// Stream order of the engine: (t, eid); eid is the rel's INTERNAL_ID, in insertion order here.
std::vector<ref::TemporalEdge> inStreamOrder(ref::TemporalGraph g) {
    std::stable_sort(g.edges.begin(), g.edges.end(), [](const auto& a, const auto& b) { return a.t < b.t; });
    return g.edges;
}

// TN-02: the event-stream definition applied sequentially.
TEST_F(TemporalE2EAnalyticsTest, TemporalPageRankMatchesSequential) {
    for (double beta : {0.5, 1.0}) {
        SetUp();
        const auto g = randomGraph(7, 25, 200, 1000);
        const double alpha = 0.85;
        std::vector<double> r(g.numVertices, 0), s(g.numVertices, 0);
        for (const auto& e : inStreamOrder(g)) {
            r[e.src] += 1 - alpha;
            s[e.src] += 1 - alpha;
            const double su = s[e.src];
            r[e.dst] += su * alpha;
            if (beta < 1) {
                s[e.dst] += su * (1 - beta) * alpha;
                s[e.src] = (e.src == e.dst ? s[e.src] : su) * beta;
            } else {
                s[e.dst] += su * alpha;
                s[e.src] = e.src == e.dst ? s[e.src] - su : 0;
            }
        }
        double total = 0;
        for (double x : r) {
            total += x;
        }
        auto got = values("CALL T_PAGERANK('Transfer', alpha := 0.85, beta := " + std::to_string(beta) + ") RETURN node.id, rank");
        ASSERT_EQ(got.size(), r.size());
        for (int v = 0; v < g.numVertices; ++v) {
            EXPECT_NEAR(got[v], r[v] / total, 1e-9) << "vertex " << v << " beta " << beta;
        }
    }
}

// All time-respecting simple paths from s after t0, strictly increasing times.
void enumerate(const ref::TemporalGraph& g, int s, int64_t t0, int maxHops,
    const std::function<void(const std::vector<int>&, const std::vector<int64_t>&)>& visit) {
    std::vector<int> nodes{s};
    std::vector<int64_t> times;
    std::function<void(int64_t)> go = [&](int64_t tau) {
        if (!times.empty()) {
            visit(nodes, times);
        }
        if (static_cast<int>(times.size()) == maxHops) {
            return;
        }
        for (const auto& e : g.edges) {
            if (e.src == nodes.back() && e.t > tau && std::find(nodes.begin(), nodes.end(), e.dst) == nodes.end()) {
                nodes.push_back(e.dst);
                times.push_back(e.t);
                go(e.t);
                nodes.pop_back();
                times.pop_back();
            }
        }
    };
    go(t0);
}

// TN-03: closeness and betweenness under each measure.
TEST_F(TemporalE2EAnalyticsTest, ClosenessAndBetweennessMatchBruteForce) {
    const auto g = randomGraph(21, 9, 40, 30);
    constexpr int64_t T0 = 2;
    constexpr int MAX_HOPS = 5;
    for (const std::string mode : {"EARLIEST", "FASTEST", "SHORTEST"}) {
        std::vector<double> closeness(g.numVertices, 0);
        std::vector<int> reached(g.numVertices, 0);
        std::map<int, double> betweenness;
        for (int s = 0; s < g.numVertices; ++s) {
            // Best cost and the optimal paths per destination.
            std::map<int, int64_t> best;
            std::map<int, std::vector<std::vector<int>>> optimal;
            enumerate(g, s, T0, MAX_HOPS, [&](const std::vector<int>& nodes, const std::vector<int64_t>& times) {
                const int z = nodes.back();
                const int64_t cost = mode == "SHORTEST" ? static_cast<int64_t>(times.size()) :
                                     mode == "EARLIEST" ? times.back() :
                                                          times.back() - times.front();
                auto it = best.find(z);
                if (it == best.end() || cost < it->second) {
                    best[z] = cost;
                    optimal[z] = {nodes};
                } else if (cost == it->second) {
                    optimal[z].push_back(nodes);
                }
            });
            for (const auto& [z, cost] : best) {
                const double d = mode == "SHORTEST" ? static_cast<double>(cost) :
                                 mode == "EARLIEST" ? static_cast<double>(cost - T0 + 1) :
                                                      static_cast<double>(cost + 1);
                closeness[s] += 1 / d;
                reached[s]++;
                const auto& paths = optimal[z];
                for (const auto& p : paths) {
                    for (size_t i = 1; i + 1 < p.size(); ++i) {
                        betweenness[p[i]] += 1.0 / static_cast<double>(paths.size());
                    }
                }
            }
        }
        // MAX_HOPS exceeds every path on this graph with these times? Closeness has no hop bound.
        auto got = values("CALL T_CLOSENESS('Transfer', t0 := 2, mode := '" + mode + "') RETURN node.id, closeness");
        for (int v = 0; v < g.numVertices; ++v) {
            EXPECT_NEAR(got[v], closeness[v], 1e-9) << mode << " vertex " << v;
        }
        auto between = values("CALL T_BETWEENNESS('Transfer', t0 := 2, max_hops := 5, mode := '" + mode + "') RETURN node.id, betweenness");
        for (int v = 0; v < g.numVertices; ++v) {
            EXPECT_NEAR(between[v], betweenness[v], 1e-9) << mode << " vertex " << v;
        }
    }
}

// TN-04 / TE-10: motif counts equal the triple loop.
// BM-T05: the partial matches of a large delta exceed the test's 1 GiB of device memory (30M rows of 40 bytes): the first layer
// goes in pieces. Two nodes, n edges one way, times 1..n: the count has a closed form.
TEST_F(TemporalE2EAnalyticsTest, MotifsLargerThanDeviceMemory) {
    constexpr int64_t N = 20000, DELTA = 1500;
    run("CREATE NODE TABLE N(id INT64 PRIMARY KEY)");
    run("CREATE REL TABLE R(FROM N TO N, ts INT64, EVENT TIME (ts))");
    const LogicalType i(TypeID::INT64);
    loadRows(*db, "N", {i}, {{Value(int64_t{0})}, {Value(int64_t{1})}});
    std::vector<std::vector<Value>> rels;
    for (int64_t t = 1; t <= N; t++) {
        rels.push_back({Value(int64_t{0}), Value(int64_t{1}), Value(t)});
    }
    loadRows(*db, "R", {i, i, i}, rels);
    int64_t want = 0;
    for (int64_t t = 1; t <= N; t++) {
        const int64_t later = std::min(DELTA, N - t);
        want += later * (later - 1) / 2;
    }
    EXPECT_EQ(rows("CALL T_MOTIFS('R', delta := " + std::to_string(DELTA) + ", edges := 3, max_nodes := 3) RETURN motif, count"),
        (std::vector<std::string>{"01,01,01|" + std::to_string(want)}));
}

TEST_F(TemporalE2EAnalyticsTest, MotifsMatchBruteForce) {
    const auto g = randomGraph(5, 7, 60, 40);
    constexpr int64_t DELTA = 8;
    auto name = [](const std::vector<const ref::TemporalEdge*>& seq, int maxNodes, std::string& out) {
        std::map<int, int> label;
        auto labelOf = [&](int v) {
            auto it = label.find(v);
            if (it != label.end()) {
                return it->second;
            }
            const int l = static_cast<int>(label.size());
            label[v] = l;
            return l;
        };
        out.clear();
        for (size_t i = 0; i < seq.size(); ++i) {
            // Each edge after the first touches an earlier node.
            if (i > 0 && !label.count(seq[i]->src) && !label.count(seq[i]->dst)) {
                return false;
            }
            const int a = labelOf(seq[i]->src);
            const int b = labelOf(seq[i]->dst);
            out += (i ? "," : "") + std::to_string(a) + std::to_string(b);
        }
        return static_cast<int>(label.size()) <= maxNodes;
    };
    std::map<std::string, int64_t> expect3, expect2, expect4;
    for (const auto& e1 : g.edges) {
        for (const auto& e2 : g.edges) {
            if (e2.t <= e1.t || e2.t - e1.t > DELTA) {
                continue;
            }
            std::string m;
            if (name({&e1, &e2}, 3, m)) {
                expect2[m]++;
            }
            for (const auto& e3 : g.edges) {
                if (e3.t <= e2.t || e3.t - e1.t > DELTA) {
                    continue;
                }
                if (name({&e1, &e2, &e3}, 3, m)) {
                    expect3[m]++;
                }
            }
        }
    }
    auto toMap = [&](const std::string& q) {
        std::map<std::string, int64_t> out;
        for (const auto& r : rows(q)) {
            const auto bar = r.find('|');
            out[r.substr(0, bar)] = std::stoll(r.substr(bar + 1));
        }
        return out;
    };
    EXPECT_EQ(toMap("CALL T_MOTIFS('Transfer', delta := 8) RETURN motif, count"), expect3);
    EXPECT_EQ(toMap("CALL T_MOTIFS('Transfer', delta := 8, edges := 2) RETURN motif, count"), expect2);
    ASSERT_FALSE(expect3.empty());
}

// The motif of a hand-made example: a->b, b->a, a->c at 1, 2, 3.
TEST_F(TemporalE2EAnalyticsTest, MotifExample) {
    ref::TemporalGraph g;
    g.numVertices = 3;
    g.edges = {{0, 1, 1, 0}, {1, 0, 2, 1}, {0, 2, 3, 2}};
    loadGraph(g, "INT64", true);
    EXPECT_EQ(rows("CALL T_MOTIFS('Transfer', delta := 2) RETURN motif, count"), Rows{"01,10,02|1"});
    EXPECT_EQ(rows("CALL T_MOTIFS('Transfer', delta := 1) RETURN motif, count"), Rows{});
    EXPECT_NE(error("CALL T_MOTIFS('Transfer', delta := 2, edges := 9) RETURN motif").find("edges must"), std::string::npos);
}

// TN-06: the cascades equal a host replay with the same coins; and a chain gives its expected size.
TEST_F(TemporalE2EAnalyticsTest, InfluenceReplayAndStatistics) {
    const auto g = randomGraph(9, 20, 120, 100);
    constexpr int RUNS = 50;
    constexpr double PROB = 0.5;
    constexpr int64_t SEED = 17;
    const auto stream = inStreamOrder(g);
    const std::vector<int> sources{0, 7};
    // The rel table's id in the high 16 bits (makeInternalId), as the engine's eid.
    auto idRow = conn->query("MATCH ()-[t:Transfer]->() RETURN ID(t) LIMIT 1");
    ASSERT_TRUE(idRow->isSuccess());
    const int64_t relBase = idRow->getValue(0, 0).get<int64_t>() & ~((int64_t{1} << 48) - 1);
    std::vector<double> expected;
    for (size_t q = 0; q < sources.size(); ++q) {
        double sum = 0;
        for (int r = 0; r < RUNS; ++r) {
            std::vector<int64_t> arrival(g.numVertices, INT64_MAX);
            arrival[sources[q]] = 3;
            for (const auto& e : stream) {
                // eid of the engine: rel INTERNAL_ID (table in the high bits).
                const int64_t eid = relBase | e.eid;
                const uint64_t h = counterHash(SEED, static_cast<int64_t>(q), r, eid);
                if (arrival[e.src] < e.t && static_cast<double>(h) < PROB * 18446744073709551616.0 && e.t < arrival[e.dst]) {
                    arrival[e.dst] = e.t;
                }
            }
            sum += static_cast<double>(std::count_if(arrival.begin(), arrival.end(), [](int64_t a) { return a != INT64_MAX; }));
        }
        expected.push_back(sum / RUNS);
    }
    auto got = rows("CALL T_INFLUENCE('Transfer', seeds := [{v: 0, t0: 3}, {v: 7, t0: 3}], prob := 0.5, runs := 50, rng_seed := 17) "
                    "RETURN q, mean ORDER BY q");
    ASSERT_EQ(got.size(), 2u);
    for (size_t q = 0; q < 2; ++q) {
        EXPECT_NEAR(std::stod(got[q].substr(got[q].find('|') + 1)), expected[q], 1e-9) << q;
    }
}

TEST_F(TemporalE2EAnalyticsTest, InfluenceChainStatistics) {
    ref::TemporalGraph g;
    g.numVertices = 4;
    g.edges = {{0, 1, 1, 0}, {1, 2, 2, 1}, {2, 3, 3, 2}};
    loadGraph(g, "INT64", true);
    // E[size] = 1 + p + p^2 + p^3 = 1.875 at p = 0.5.
    auto got = rows("CALL T_INFLUENCE('Transfer', seeds := [{v: 0, t0: 0}], prob := 0.5, runs := 4000, rng_seed := 1) RETURN mean, stddev");
    ASSERT_EQ(got.size(), 1u);
    const auto bar = got[0].find('|');
    const double mean = std::stod(got[0].substr(0, bar)), dev = std::stod(got[0].substr(bar + 1));
    EXPECT_NEAR(mean, 1.875, 4 * dev / std::sqrt(4000.0)) << "stddev " << dev;
    EXPECT_EQ(rows("CALL T_INFLUENCE('Transfer', seeds := [{v: 0, t0: 0}], prob := 1.0, runs := 3) RETURN mean, stddev"), Rows{"4.0|0.0"});
    EXPECT_EQ(rows("CALL T_INFLUENCE('Transfer', seeds := [{v: 0, t0: 0}], prob := 0.0, runs := 3) RETURN mean"), Rows{"1.0"});
}

// TM-14: expand, select and merge in one kernel give the frontier plan's answers (arrival and hops).
TEST_F(TemporalE2EAnalyticsTest, FusedReachKeepsResults) {
    const auto g = randomGraph(13, 60, 500, 200);
    std::string seeds;
    for (int i = 0; i < 12; ++i) {
        seeds += std::string(i ? ", " : "") + "{v: " + std::to_string(i * 5) + ", t0: " + std::to_string(i * 7) + ", deadline: " + std::to_string(100 + i) + "}";
    }
    const std::string list = "seeds := [" + seeds + "]";
    const std::string tail = " RETURN q, node.id, arrival, hops ORDER BY q, node.id";
    EXPECT_EQ(rows("CALL T_REACH('Transfer', " + list + ", mode := 'DEADLINE', fuse_kernels := true)" + tail),
        rows("CALL T_REACH('Transfer', " + list + ", mode := 'DEADLINE')" + tail));
    EXPECT_EQ(rows("CALL T_REACH('Transfer', " + list + ", fuse_kernels := true)" + tail), rows("CALL T_REACH('Transfer', " + list + ")" + tail));
    EXPECT_EQ(rows("CALL T_REACH('Transfer', " + list + ", mode := 'BWD', dir := 'IN', fuse_kernels := true)" + tail),
        rows("CALL T_REACH('Transfer', " + list + ", mode := 'BWD', dir := 'IN')" + tail));
    EXPECT_EQ(rows("CALL T_REACH('Transfer', " + list + ", strict := false, fuse_kernels := true)" + tail),
        rows("CALL T_REACH('Transfer', " + list + ", strict := false)" + tail));
}

// TE-10: rows whose time window lies on a hub: the work of a window is spread over the threads of a warp
// and more (nobody walks it alone); counts in closed form. X edges x_i -> hub at times 0 .. X-1, then
// H edges hub -> u_j at time X: the window of every x edge holds all H of them, those of the H edges
// are empty. Motif 01,12 = X * H; 01,21 = pairs of x edges.
TEST_F(TemporalE2EAnalyticsTest, MotifHubWindow) {
    constexpr int64_t X = 200, H = 1000000;
    run("CREATE NODE TABLE Account(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE Transfer(FROM Account TO Account, ts INT64, EVENT TIME (ts))");
    run("COPY Account FROM (UNWIND range(0, " + std::to_string(X + H) + ") AS i RETURN i)");
    run("COPY Transfer FROM (UNWIND range(1, " + std::to_string(X) + ") AS i RETURN i AS a, 0 AS b, i - 1 AS ts)");
    run("COPY Transfer FROM (UNWIND range(" + std::to_string(X + 1) + ", " + std::to_string(X + H) + ") AS i RETURN 0 AS a, i AS b, " + std::to_string(X) + " AS ts)");
    const auto start = std::chrono::steady_clock::now();
    const auto got = rows("CALL T_MOTIFS('Transfer', delta := " + std::to_string(2 * X) + ", edges := 2, max_nodes := 3) RETURN motif, count ORDER BY motif");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "TE-10: hub windows, " << X * H + X * (X - 1) / 2 << " candidates: " << ms << " ms\n";
    EXPECT_EQ(got, (Rows{"01,12|" + std::to_string(X * H), "01,21|" + std::to_string(X * (X - 1) / 2)}));
}

// TM-14: every query type that runs in one kernel gives the rows of the separate operators, and the kernels
// move fewer bytes (counted: rows times width, not hardware counters).
TEST_F(TemporalE2EAnalyticsTest, FusedKernelsKeepResultsAndMoveLess) {
    const auto g = randomGraph(23, 2000, 40000, 5000);
    std::string seeds;
    for (int i = 0; i < 16; ++i) {
        seeds += std::string(i ? ", " : "") + "{v: " + std::to_string(i * 97) + ", t0: " + std::to_string(i * 11) + ", deadline: " + std::to_string(3000 + i) + "}";
    }
    const std::string list = "seeds := [" + seeds + "]";
    const std::string tail = " RETURN q, node.id, arrival, hops ORDER BY q, node.id";
    for (const std::string extra : {"", ", mode := 'DEADLINE'", ", mode := 'BWD', dir := 'IN'", ", strict := false"}) {
        const std::string head = "('Transfer', " + list + extra;
        const auto off = rows("CALL T_REACH" + head + ", fuse_kernels := false)" + tail);
        ASSERT_FALSE(off.empty());
        EXPECT_EQ(rows("CALL T_REACH" + head + ", fuse_kernels := true)" + tail), off) << extra;
        EXPECT_EQ(rows("CALL T_REACH" + head + ")" + tail), off) << extra; // chosen by itself
        EXPECT_EQ(rows("CALL T_KHOP" + head + ", k := 3, fuse_kernels := true)" + tail),
            rows("CALL T_KHOP" + head + ", k := 3, fuse_kernels := false)" + tail)) << extra;
    }
    const std::string cycle = "CALL T_CYCLE('Transfer', " + list + ", k := 4";
    const std::string cycleTail = ") RETURN q, return_time, hops ORDER BY q";
    const auto cycles = rows(cycle + ", fuse_kernels := false" + cycleTail);
    EXPECT_EQ(rows(cycle + ", fuse_kernels := true" + cycleTail), cycles);
    EXPECT_FALSE(cycles.empty());
    // Counted traffic through Connection: same result, less read and written.
    const auto traffic = rows("CALL T_KERNEL_TRAFFIC('Transfer', " + list + ") RETURN kernels, bytes_read, bytes_written, rows, rounds, same_result, ms ORDER BY kernels");
    ASSERT_EQ(traffic.size(), 2u);
    auto field = [](const std::string& row, int index) {
        std::stringstream in(row);
        std::string x;
        for (int i = 0; i <= index; ++i) {
            std::getline(in, x, '|');
        }
        return x;
    };
    const int64_t fused = std::stoll(field(traffic[0], 1)) + std::stoll(field(traffic[0], 2));
    const int64_t separate = std::stoll(field(traffic[1], 1)) + std::stoll(field(traffic[1], 2));
    std::cout << "TM-14 " << traffic[0] << "\nTM-14 " << traffic[1] << "\n";
    EXPECT_EQ(field(traffic[0], 0), "fused");
    EXPECT_EQ(field(traffic[0], 5), "true");
    EXPECT_EQ(field(traffic[0], 3), field(traffic[1], 3));
    EXPECT_LT(fused, separate);
    EXPECT_NE(error("CALL T_KERNEL_TRAFFIC('Transfer', seeds := [{v: 0, t0: 0, delta: 3}], mode := 'WAIT') RETURN kernels").find("monotone"), std::string::npos);
}

// Not run by default: T_REACH in a loop, for a look at nvidia-smi's utilization.memory beside the counted
// bytes of T_KERNEL_TRAFFIC. CREEKDB_FUSE=true|false; prints queries done in 15 s.
TEST_F(TemporalE2EAnalyticsTest, DISABLED_FusedTrafficLoop) {
    const auto g = randomGraph(23, 2000, 40000, 5000);
    std::string seeds;
    for (int i = 0; i < 16; ++i) {
        seeds += std::string(i ? ", " : "") + "{v: " + std::to_string(i * 97) + ", t0: " + std::to_string(i * 11) + "}";
    }
    const char* mode = std::getenv("CREEKDB_FUSE");
    const std::string q = "CALL T_REACH('Transfer', seeds := [" + seeds + "], fuse_kernels := " + (mode ? mode : "true") + ") RETURN count(*)";
    const auto start = std::chrono::steady_clock::now();
    int64_t done = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < 15) {
        rows(q);
        ++done;
    }
    std::cout << "queries in 15 s: " << done << "\n";
}

// TM-14: a TEMPORAL EARLIEST pattern in one kernel: from one hop on a way back to the start is a row; against
// every walk of at most six edges.
TEST_F(TemporalE2EAnalyticsTest, FusedEarliestPatternMatchesWalks) {
    const auto g = randomGraph(31, 12, 70, 60);
    Rows expected;
    for (int a = 0; a < g.numVertices; ++a) {
        std::map<int32_t, int64_t> best;
        const ref::PathRule rule{TimeRule::FWD, true, 0, PathDirection::OUT};
        ref::enumerateWalks(g, rule, ref::Seed{a, 5}, 6, [&](const ref::Walk& w) {
            if (w.hops() >= 1) {
                auto [it, fresh] = best.emplace(w.last().v, w.last().tau);
                if (!fresh) {
                    it->second = std::min(it->second, w.last().tau);
                }
            }
        });
        for (const auto& [v, t] : best) {
            expected.push_back(std::to_string(a) + "|" + std::to_string(v) + "|" + std::to_string(t));
        }
    }
    EXPECT_EQ(rows("MATCH (a:Account)-[e:Transfer* TEMPORAL EARLIEST FROM 5 1..6]->(b:Account) RETURN a.id, b.id, ARRIVAL(e) ORDER BY a.id, b.id"), expected);
}

// TM-13 / PL-T13: a series shares segment searches, with or without the same rows.
TEST_F(TemporalE2EAnalyticsTest, SharedTimeSeriesKeepsResults) {
    const auto g = randomGraph(19, 40, 400, 100);
    std::string times;
    for (int t = 5; t < 100; t += 5) {
        times += std::string(t > 5 ? ", " : "") + std::to_string(t);
    }
    const std::string call = "CALL T_REACH_SERIES('Transfer', v := 3, times := [" + times + "], window := 30";
    const auto shared = rows(call + ") RETURN q, count ORDER BY q");
    EXPECT_EQ(shared, rows(call + ", share_time_series := false) RETURN q, count ORDER BY q"));
    ASSERT_FALSE(shared.empty());
    // Merged expansions give each query its brute-force answer: unsorted, repeated times; non-strict; IN.
    const std::vector<int64_t> scattered{70, 5, 90, 5, 40, 55, 0, 100};
    std::string listed;
    for (auto t : scattered) {
        listed += (listed.empty() ? "" : ", ") + std::to_string(t);
    }
    for (const bool strict : {true, false}) {
        for (const auto dir : {PathDirection::OUT, PathDirection::IN}) {
            Rows brute;
            for (const auto& r : ref::reachSeries(g, dir, strict, 3, scattered, 30)) {
                brute.push_back(std::to_string(r.q) + "|" + std::to_string(r.count));
            }
            const std::string options = std::string(", strict := ") + (strict ? "true" : "false") + ", dir := '" + (dir == PathDirection::OUT ? "OUT" : "IN") + "'";
            EXPECT_EQ(rows("CALL T_REACH_SERIES('Transfer', v := 3, times := [" + listed + "], window := 30" + options + ") RETURN q, count ORDER BY q"), brute);
        }
    }
    // T_REACH with a sharing plan too.
    EXPECT_EQ(rows("CALL T_REACH('Transfer', seeds := [{v: 1, t0: 0}, {v: 1, t0: 0}, {v: 2, t0: 3}], share_time_series := true) RETURN q, node.id, arrival ORDER BY q, node.id"),
        rows("CALL T_REACH('Transfer', seeds := [{v: 1, t0: 0}, {v: 1, t0: 0}, {v: 2, t0: 3}]) RETURN q, node.id, arrival ORDER BY q, node.id"));
}

// TM-15: EXP sampling in closed form on evenly spaced times has the distribution of the exact scan.
TEST_F(TemporalE2EAnalyticsTest, ClosedFormExponentialSampling) {
    ref::TemporalGraph g;
    g.numVertices = 12;
    for (int i = 0; i < 10; ++i) { // in-edges of 0 from 1..10 at times 10, 20, ..., 100
        g.edges.push_back({i + 1, 0, (i + 1) * 10, i});
    }
    loadGraph(g, "INT64", true);
    constexpr int DRAWS = 40000;
    constexpr double LAMBDA = 0.02;
    std::vector<double> expected(11, 0);
    double total = 0;
    for (int i = 1; i <= 10; ++i) {
        expected[i] = std::exp(-LAMBDA * std::abs(i * 10.0 - 110.0));
        total += expected[i];
    }
    auto frequencies = [&](const std::string& extra) {
        std::vector<int64_t> count(12, 0);
        for (const auto& r : rows("CALL T_SAMPLE_RECENT('Transfer', seeds := [{v: 0, t0: 110, rng_seed: 5}], fanouts := [" + std::to_string(DRAWS) +
                                  "], policy := 'EXP', lambda := 0.02" + extra + ") RETURN nbr.id, count(*)")) {
            const auto bar = r.find('|');
            count[std::stoi(r.substr(0, bar))] = std::stoll(r.substr(bar + 1));
        }
        return count;
    };
    const auto closed = frequencies(", closed_form := true");
    double chi2 = 0;
    for (int i = 1; i <= 10; ++i) {
        const double want = DRAWS * expected[i] / total;
        chi2 += (closed[i] - want) * (closed[i] - want) / want;
    }
    EXPECT_LT(chi2, 30.0); // chi-square, 9 degrees of freedom: p < 0.001
    // Times that are not evenly spaced take the exact scan: same answer as without the option.
    run("MATCH (a:Account {id: 11}), (b:Account {id: 0}) CREATE (a)-[:Transfer {ts: 103, amount: 1.0}]->(b)");
    EXPECT_EQ(frequencies(", closed_form := true"), frequencies(""));
}

// TM-15: node2vec transition frequencies at the first biased step.
TEST_F(TemporalE2EAnalyticsTest, Node2VecBias) {
    ref::TemporalGraph g;
    g.numVertices = 5;
    // 0 -> 1 first; from 1: back to 0, to 2 (a neighbour of 0), to 3 (not one).
    g.edges = {{0, 1, 1, 0}, {0, 2, 2, 1}, {1, 0, 5, 2}, {1, 2, 5, 3}, {1, 3, 5, 4}};
    loadGraph(g, "INT64", true);
    constexpr int WALKS = 800;
    constexpr double P = 0.5, Q = 2.0; // weights 2, 1, 0.5 of total 3.5
    std::string zeroSeeds;
    for (int i = 0; i < WALKS; ++i) {
        zeroSeeds += std::string(i ? ", " : "") + "{v: 0, t0: 0}";
    }
    // Step 1 from 0 is 1 or 2 uniformly (edges @1, @2); count those through 1 at step 2.
    std::map<int, int64_t> nextAfterOne;
    auto walked = rows("CALL T_NODE2VEC('Transfer', seeds := [" + zeroSeeds + "], length := 2, p := 0.5, q := 2.0, rng_seed := 3) RETURN q, step, node.id ORDER BY q, step");
    std::map<int, std::vector<int>> byQuery;
    for (const auto& r : walked) {
        const auto a = r.find('|');
        const auto b = r.find('|', a + 1);
        byQuery[std::stoi(r.substr(0, a))].push_back(std::stoi(r.substr(b + 1)));
    }
    int64_t throughOne = 0;
    for (const auto& [q, nodes] : byQuery) {
        ASSERT_EQ(nodes[0], 0);
        if (nodes.size() >= 3 && nodes[1] == 1) {
            nextAfterOne[nodes[2]]++;
            throughOne++;
        }
    }
    ASSERT_GT(throughOne, WALKS / 3);
    const double total = 1 / P + 1 + 1 / Q;
    for (const auto& [node, weight] : std::map<int, double>{{0, 1 / P}, {2, 1.0}, {3, 1 / Q}}) {
        const double want = static_cast<double>(throughOne) * weight / total;
        EXPECT_NEAR(static_cast<double>(nextAfterOne[node]), want, 4 * std::sqrt(want) + 1) << "next " << node;
    }
    // p = q = 1 is an unbiased walk in the same format, and the batch is repeatable.
    EXPECT_EQ(rows("CALL T_NODE2VEC('Transfer', seeds := [{v: 0, t0: 0}], length := 3, rng_seed := 9) RETURN step, node.id ORDER BY step"),
        rows("CALL T_NODE2VEC('Transfer', seeds := [{v: 0, t0: 0}], length := 3, rng_seed := 9) RETURN step, node.id ORDER BY step"));
}

// TE-11: batch by batch, the paths closed by each batch's edges add up to all paths on the prefix.
TEST_F(TemporalE2EAnalyticsTest, IncrementalPathsEqualRerun) {
    const auto g = randomGraph(29, 10, 60, 100);
    constexpr int MAX_HOPS = 3;
    constexpr int64_t WINDOW = 40;
    auto enumerateAll = [&](bool cycles, int64_t upTo) {
        // Every time-respecting walk of 1..3 edges with times up to upTo, closing edge last.
        std::multiset<std::string> out;
        std::function<void(int, int64_t, int64_t, int, int)> go = [&](int first, int64_t start, int64_t tau, int at, int hops) {
            for (const auto& e : g.edges) {
                if (e.src != at || e.t <= tau || e.t > upTo || (hops > 0 && e.t - start > WINDOW)) {
                    continue;
                }
                const int64_t s = hops == 0 ? e.t : start;
                const int f = hops == 0 ? e.src : first;
                if (!cycles || f == e.dst) {
                    out.insert(std::to_string(f) + "|" + std::to_string(e.dst) + "|" + std::to_string(s) + "|" + std::to_string(e.t) + "|" + std::to_string(hops + 1));
                }
                if (hops + 1 < MAX_HOPS) {
                    go(f, s, e.t, e.dst, hops + 1);
                }
            }
        };
        for (int v = 0; v < g.numVertices; ++v) {
            go(v, 0, INT64_MIN, v, 0);
        }
        return out;
    };
    for (const bool cycles : {false, true}) {
        const std::string flag = cycles ? ", cycles := true" : "";
        std::multiset<std::string> collected;
        int64_t since = -1;
        for (const int64_t until : {30, 60, 100}) {
            // Only edges up to `until`: the batches are cut by the closing time, as a stream would be.
            for (const auto& r : rows("CALL T_NEW_PATHS('Transfer', since := " + std::to_string(since) + ", max_hops := 3, window := 40" + flag +
                                      ") WHERE last_time <= " + std::to_string(until) + " RETURN first.id, last.id, first_time, last_time, hops")) {
                collected.insert(r);
            }
            EXPECT_EQ(collected, enumerateAll(cycles, until)) << "until " << until << " cycles " << cycles;
            since = until;
        }
    }
}

// TL-06: result columns leave as DLPack tensors over the same device memory.
TEST_F(TemporalE2EAnalyticsTest, DLPackZeroCopy) {
    ref::TemporalGraph g;
    g.numVertices = 3;
    g.edges = {{0, 1, 5, 0}, {1, 2, 7, 1}};
    loadGraph(g, "INT64", true);
    auto result = conn->query("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}]) RETURN arrival ORDER BY arrival");
    ASSERT_TRUE(result->isSuccess()) << result->getErrorMessage();
    auto table = result->releaseDeviceTable();
    const void* devicePointer = table->view().column(0).head<char>();
    auto columns = table->release();
    DLManagedTensor* tensor = columnToDLPack(std::move(columns[0]));
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->dl_tensor.data, devicePointer); // no copy
    EXPECT_EQ(tensor->dl_tensor.device.device_type, kDLCUDA);
    EXPECT_EQ(tensor->dl_tensor.ndim, 1);
    EXPECT_EQ(tensor->dl_tensor.shape[0], 3);
    EXPECT_EQ(tensor->dl_tensor.dtype.code, kDLInt);
    EXPECT_EQ(tensor->dl_tensor.dtype.bits, 64);
    std::vector<int64_t> host(3);
    GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), tensor->dl_tensor.data, 24, cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    EXPECT_EQ(host, (std::vector<int64_t>{0, 5, 7}));
    tensor->deleter(tensor);
    // Through cuDF's own consumer of the format.
    auto again = conn->query("CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}]) RETURN hops ORDER BY hops");
    ASSERT_TRUE(again->isSuccess());
    auto cols = again->releaseDeviceTable()->release();
    auto wide = cudf::cast(cols[0]->view(), cudf::data_type{cudf::type_id::INT64});
    DLManagedTensor* t2 = columnToDLPack(std::move(wide));
    auto back = cudf::from_dlpack(t2);
    ASSERT_EQ(back->num_rows(), 3);
    t2->deleter(t2);
}

} // namespace
