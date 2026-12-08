// TS-T05 (chi-square tests, the randomness is deterministic so the outcome is reproducible),
// TS-T06 (bit-exact vectors of guide/01 §9) and TS-T07 (usefulness on a SAGA graph). All through
// creekdb::Connection except the device kernel of TS-T06.
#include <array>
#include <functional>
#include <bit>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <unordered_map>

#include "path_sweep.h"
#include "temporal/counter_rng.h"
#include "ts_rng_device.h"

using namespace creekdb;
using namespace creekdb::tsuite;

namespace {

// Upper quantile of chi-square at p = 0.001, by degrees of freedom.
double chi2Limit(int df) {
    switch (df) {
    case 2:
        return 13.816;
    case 5:
        return 20.515;
    case 19:
        return 43.820;
    default:
        throw std::runtime_error("no limit for this df");
    }
}

double chiSquare(const std::map<int64_t, int64_t>& freq, const std::map<int64_t, double>& probability, int64_t n) {
    double chi = 0;
    for (const auto& [k, p] : probability) {
        const double e = p * static_cast<double>(n);
        const auto it = freq.find(k);
        const double f = it == freq.end() ? 0 : static_cast<double>(it->second);
        chi += (f - e) * (f - e) / e;
    }
    return chi;
}

std::map<int64_t, int64_t> codeCounts(const Rows& rows) {
    std::map<int64_t, int64_t> m;
    for (const auto& r : rows) {
        const auto bar = r.find('|');
        m[std::stoll(r.substr(0, bar))] = std::stoll(r.substr(bar + 1));
    }
    return m;
}

std::string seedFile(const Scratch& dir, int64_t n, int64_t vertexKeyValue, int64_t t0) {
    const auto path = dir.file("seeds.csv");
    std::ofstream out(path);
    out << "v,t0\n";
    for (int64_t i = 0; i < n; i++) {
        out << vertexKeyValue << "," << t0 << "\n";
    }
    return path;
}

} // namespace

// QY-06: 10^6 walks on G0 against the exact distribution of guide/01 (0->1->2: 1/4, 0->1->3: 1/4,
// 0->2->4: 1/2).
TEST(TsStats, T05WalkFrequencies) {
    constexpr int64_t N = 1'000'000;
    Scratch dir("t05");
    Engine e;
    loadTemporalGraph(e, dir, ref::fixtureG0(), LoadStyle{true});
    const auto seeds = seedFile(dir, N, vertexKey(0), 0);
    auto counts = codeCounts(e.rows("CALL T_WALK('Transfer', seeds := '" + seeds + "', length := 2, rng_seed := 42) "
                                    "WITH q, sum(CASE WHEN step = 1 THEN node.id * 1000 ELSE node.id END) AS code "
                                    "RETURN code, count(*)"));
    auto code = [](int a, int b) { return vertexKey(a) * 1000 + vertexKey(b); };
    const std::map<int64_t, double> exact{{code(1, 2), 0.25}, {code(1, 3), 0.25}, {code(2, 4), 0.5}};
    ASSERT_EQ(counts.size(), exact.size());
    int64_t total = 0;
    for (const auto& [k, n] : counts) {
        ASSERT_TRUE(exact.count(k)) << "impossible path " << k;
        total += n;
    }
    EXPECT_EQ(total, N);
    const double chi = chiSquare(counts, exact, N);
    std::cout << "TS-T05 walks: chi2 = " << chi << " (limit " << chi2Limit(2) << ")\n";
    EXPECT_LT(chi, chi2Limit(2));
}

namespace {

// A star: vertex 0 with incoming edges from 1..6 at t = 1..6, queried from tau = 7.
struct Star {
    Scratch dir{"t05star"};
    Engine e;
    std::string seeds;
    explicit Star(int64_t n) {
        std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
        for (int t = 1; t <= 6; t++) {
            edges.emplace_back(t, 0, t);
        }
        loadTemporalGraph(e, dir, ref::makeTemporalGraph(7, edges), LoadStyle{true});
        seeds = seedFile(dir, n, vertexKey(0), 7);
    }
};

} // namespace

// EXP(1, lambda): each candidate with weight exp(-lambda * |t - tau|).
TEST(TsStats, T05ShardExp) {
    constexpr int64_t N = 1'000'000;
    Star s(N);
    for (double lambda : {0.1, 0.4, 1.0}) {
        auto counts = codeCounts(s.e.rows("CALL T_SAMPLE_RECENT('Transfer', seeds := '" + s.seeds +
                                          "', fanouts := [1], policy := 'EXP', lambda := " + std::to_string(lambda) +
                                          ", rng_seed := 11) RETURN t, count(*)"));
        std::map<int64_t, double> p;
        double total = 0;
        for (int t = 1; t <= 6; t++) {
            total += std::exp(-lambda * (7 - t));
        }
        for (int t = 1; t <= 6; t++) {
            p[t] = std::exp(-lambda * (7 - t)) / total;
        }
        const double chi = chiSquare(counts, p, N);
        std::cout << "TS-T05 EXP lambda " << lambda << ": chi2 = " << chi << " (limit " << chi2Limit(5) << ")\n";
        EXPECT_LT(chi, chi2Limit(5)) << "lambda " << lambda;
    }
}

// UNIFORM(1): each of the six candidates alike.
TEST(TsStats, T05ShardUniform) {
    constexpr int64_t N = 1'000'000;
    Star s(N);
    auto counts = codeCounts(s.e.rows("CALL T_SAMPLE_RECENT('Transfer', seeds := '" + s.seeds +
                                      "', fanouts := [1], policy := 'UNIFORM', rng_seed := 12) RETURN t, count(*)"));
    std::map<int64_t, double> p;
    for (int t = 1; t <= 6; t++) {
        p[t] = 1.0 / 6;
    }
    const double chi = chiSquare(counts, p, N);
    std::cout << "TS-T05 UNIFORM: chi2 = " << chi << " (limit " << chi2Limit(5) << ")\n";
    EXPECT_LT(chi, chi2Limit(5));
}

// UNIFORM_NR(3) of 6: never the same edge twice in a query; all 20 subsets alike.
TEST(TsStats, T05ShardNoReplacement) {
    constexpr int64_t N = 1'000'000;
    Star s(N);
    auto counts = codeCounts(s.e.rows(
        "CALL T_SAMPLE_RECENT('Transfer', seeds := '" + s.seeds + "', fanouts := [3], policy := 'UNIFORM_NR', rng_seed := 13) "
        "WITH q, count(*) AS c, CAST(sum(pow(2.0, t)) AS INT64) AS code WHERE c = 3 RETURN code, count(*)"));
    std::map<int64_t, double> p;
    for (int64_t code = 0; code < 256; code += 2) {
        if (std::popcount(static_cast<uint64_t>(code)) == 3 && code < 128) {
            p[code] = 1.0 / 20;
        }
    }
    ASSERT_EQ(p.size(), 20u);
    int64_t total = 0;
    for (const auto& [code, n] : counts) {
        ASSERT_TRUE(p.count(code)) << "subset code " << code << " has a repeated or impossible edge";
        total += n;
    }
    EXPECT_EQ(total, N) << "every query takes exactly 3 distinct edges";
    const double chi = chiSquare(counts, p, N);
    std::cout << "TS-T05 UNIFORM_NR: chi2 = " << chi << " (limit " << chi2Limit(19) << ")\n";
    EXPECT_LT(chi, chi2Limit(19));
}

// TS-T06: guide/01 §9 on the host and on the device, and the walk vector of QY-06 through the engine.
TEST(TsStats, T06BitExactVectors) {
    using namespace creekdb::temporal;
    const std::vector<uint64_t> want{0xe220a8397b1dcdafull, 0x93a9bdb51e5d5285ull, 0x1cf1d2a64ca6803eull,
        0xf94f17cbe64a80eeull, 0x294999654c7b8eccull, 9, 0, 0x1cf1d2a64ca6803eull, 0x79aa50ae4804b216ull,
        0xb14bf3a150857395ull, 0, 0, 1};
    const std::vector<uint64_t> host{splitmix64(0), counterHash(0, 0), counterHash(42, 0, 0, 0, 0, 0),
        counterHash(1, 2, 3, 4, 5, 6), counterHash(7, 0, 0, 3, INT64_MIN, 0), pick(0xffffffffffffffffull, 10), pick(0, 10),
        sampleKey(42, 0, 0, 0, 0, 0), sampleKey(42, 0, 1, 1, 1, 0), sampleKey(42, 0, 2, 2, 2, 0),
        pick(sampleKey(42, 0, 0, 0, 0, 0), 2), pick(sampleKey(42, 0, 1, 1, 1, 0), 2), pick(sampleKey(42, 0, 2, 2, 2, 0), 2)};
    EXPECT_EQ(host, want);
    Scratch dir("t06");
    Engine e;
    loadTemporalGraph(e, dir, ref::fixtureG0(), LoadStyle{true});
    EXPECT_EQ(rngVectorsOnDevice(), want);
    // The four walks of guide/01 QY-06 example 2, every column of every step.
    auto k = [](int v) { return std::to_string(vertexKey(v)); };
    const std::string s = "{v: " + k(0) + ", t0: 0}";
    EXPECT_EQ(sorted(e.rows("CALL T_WALK('Transfer', seeds := [" + s + ", " + s + ", " + s + ", " + s +
                            "], length := 3, rng_seed := 42) RETURN q, step, node.id, t, rel.eid")),
        sorted(Rows{"0|1|" + k(1) + "|1|0", "0|2|" + k(2) + "|2|2", "0|3|" + k(4) + "|6|5", "1|1|" + k(2) + "|4|1",
            "1|2|" + k(4) + "|6|5", "2|1|" + k(2) + "|4|1", "2|2|" + k(4) + "|6|5", "3|1|" + k(1) + "|1|0",
            "3|2|" + k(2) + "|2|2", "3|3|" + k(4) + "|6|5"}));
}

// ---- TS-V04: the path kinds of guide/10 §4 through the Cypher pattern, against R1. ----------------

namespace {

constexpr auto OUT = PathDirection::OUT;
constexpr auto IN = PathDirection::IN;

// A graph with keys vertexKey(v) as an EVENT TIME table; `w` is an integer-valued weight.
struct PatternGraph {
    Scratch dir{"v04"};
    Engine e;
    explicit PatternGraph(const ref::TemporalGraph& g) { loadTemporalGraph(e, dir, g, LoadStyle{true}); }
};

std::string arrow(PathDirection d, const std::string& inside) {
    return d == OUT ? "-[" + inside + "]->" : "<-[" + inside + "]-";
}

std::string cat2(int64_t a, int64_t b) {
    return std::to_string(a) + "|" + std::to_string(b);
}
std::string cat3(int64_t a, int64_t b, int64_t c) {
    return cat2(a, b) + "|" + std::to_string(c);
}

std::string listOf(const std::vector<int64_t>& xs) {
    std::string s = "[";
    for (size_t i = 0; i < xs.size(); i++) {
        s += (i ? ", " : "") + std::to_string(xs[i]);
    }
    return s + "]";
}

} // namespace

// guide/10 §4, every number of the examples.
TEST(TsV04, Section4Examples) {
    const auto g0 = ref::fixtureG0();
    PatternGraph p(g0);
    auto k = [](int v) { return vertexKey(v); };
    const std::string from0 = "MATCH (a:Account {id: " + std::to_string(k(0)) + "})-[e:Transfer* TEMPORAL ";
    auto rowsOf = [&](const std::string& tail) { return p.e.rows(from0 + tail); };
    // Earliest arrival.
    EXPECT_EQ(rowsOf("EARLIEST FROM 0]->(b) WHERE b.id <> " + std::to_string(k(0)) +
                     " RETURN b.id, ARRIVAL(e) ORDER BY b.id"),
        (Rows{cat2(k(1), 1), cat2(k(2), 2), cat2(k(3), 3), cat2(k(4), 6)}));
    // Fastest: duration.
    EXPECT_EQ(rowsOf("FASTEST FROM 0]->(b) WHERE b.id <> " + std::to_string(k(0)) + " RETURN b.id, TRAVEL_TIME(e) ORDER BY b.id"),
        (Rows{cat2(k(1), 0), cat2(k(2), 0), cat2(k(3), 2), cat2(k(4), 2)}));
    // Fewest hops, with the arrival of that path.
    EXPECT_EQ(rowsOf("SHORTEST FROM 0]->(b) RETURN b.id, length(e), ARRIVAL(e) ORDER BY b.id"),
        (Rows{cat3(k(1), 1, 1), cat3(k(2), 1, 4), cat3(k(3), 2, 5), cat3(k(4), 2, 6)}));
    // Latest departure.
    EXPECT_EQ(p.e.rows(from0 + "LATEST BY 7]->(b:Account {id: " + std::to_string(k(4)) + "}) RETURN DEPARTURE(e)"), Rows{"4"});
    EXPECT_EQ(p.e.rows(from0 + "LATEST BY 8]->(b:Account {id: " + std::to_string(k(3)) + "}) RETURN DEPARTURE(e)"), Rows{"1"});

    // G4: interval availability, all four rows of the table.
    Engine e4;
    e4.run("CREATE NODE TABLE Stop(id INT64, PRIMARY KEY(id))");
    e4.run("CREATE REL TABLE Link(FROM Stop TO Stop, vf INT64, vt INT64, d INT64, VALID TIME (vf, vt))");
    e4.run("CREATE (:Stop {id: 0}), (:Stop {id: 1}), (:Stop {id: 2})");
    for (auto [a, b, s, x] : std::vector<std::array<int, 4>>{{0, 1, 1, 3}, {1, 2, 0, 2}, {1, 2, 5, 8}, {0, 2, 6, 9}}) {
        e4.run("MATCH (a:Stop {id: " + std::to_string(a) + "}), (b:Stop {id: " + std::to_string(b) +
               "}) CREATE (a)-[:Link {vf: " + std::to_string(s) + ", vt: " + std::to_string(x) + ", d: 1}]->(b)");
    }
    auto q4 = [&](const std::string& part) {
        return e4.rows("MATCH (a:Stop {id: 0})-[e:Link* TEMPORAL INTERVAL " + part + "]->(b) RETURN b.id, ARRIVAL(e) ORDER BY b.id");
    };
    EXPECT_EQ(q4("FROM 0"), (Rows{"1|1", "2|1"}));
    EXPECT_EQ(q4("FROM 2"), (Rows{"1|2", "2|5"}));
    EXPECT_EQ(q4("FROM 4"), (Rows{"2|6"}));
    EXPECT_EQ(q4("DURATION 1 FROM 0"), (Rows{"1|2", "2|6"}));
    EXPECT_EQ(q4("DURATION d FROM 0"), (Rows{"1|2", "2|6"}));
}

// Random graphs: every kind through the pattern (one UNWIND row per query) and through the calls.
class TsV04Kinds : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsV04Kinds, ::testing::Range(0, 4));

TEST_P(TsV04Kinds, PathKindsAgainstR1) {
    constexpr int GRAPHS = 30; // 4 shards: 120 graphs.
    Failures failures("ts_v04");
    std::mt19937_64 rng(404 + shard());
    int64_t compared = 0, skipped = 0;
    for (int iter = 0; iter < GRAPHS && failures.count() < 30; iter++) {
        auto g = [&] {
            const int32_t n = 1 + static_cast<int32_t>(rng() % 12);
            const int32_t m = static_cast<int32_t>(rng() % 36);
            std::vector<std::tuple<int32_t, int32_t, int64_t>> edges;
            for (int i = 0; i < m; i++) {
                edges.emplace_back(static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n), static_cast<int64_t>(rng() % 15));
            }
            auto graph = ref::makeTemporalGraph(n, edges);
            for (auto& x : graph.edges) {
                x.w = 1 + static_cast<double>(rng() % 6);
            }
            return graph;
        }();
        PatternGraph p(g);
        PathSweep sweep(p.e, g, "Transfer", failures, "graph " + std::to_string(iter));
        std::vector<SeedParams> seeds;
        for (int q = 0; q < 5; q++) {
            SeedParams s;
            s.v = static_cast<int32_t>(rng() % g.numVertices);
            s.t0 = static_cast<int64_t>(rng() % 16) - 1;
            s.deadline = s.t0 + static_cast<int64_t>(rng() % 10);
            s.delta = 1 + static_cast<int64_t>(rng() % 5);
            s.window = 1 + static_cast<int64_t>(rng() % 5);
            seeds.push_back(s);
        }
        std::string unwind = "UNWIND [";
        for (size_t q = 0; q < seeds.size(); q++) {
            unwind += std::string(q ? ", " : "") + "{q: " + std::to_string(q) + ", v: " + std::to_string(vertexKey(seeds[q].v)) +
                      ", t: " + std::to_string(seeds[q].t0) + ", d: " + std::to_string(seeds[q].deadline) + "}";
        }
        unwind += "] AS s MATCH (a:Account {id: s.v})";
        try {
            for (bool strict : {true, false}) {
                const std::string ns = strict ? "" : " NONSTRICT";
                for (auto dir : {OUT, IN}) {
                    const std::string far = "(b:Account) RETURN s.q, b.id, ";
                    // EARLIEST: every destination reached by at least one edge, the seed through a cycle.
                    for (auto rule : {TimeRule::FWD, TimeRule::DEADLINE}) {
                        Rows want;
                        for (size_t q = 0; q < seeds.size(); q++) {
                            const ref::PathRule r{rule, strict, seeds[q].deadline, dir};
                            const ref::Seed seed{seeds[q].v, seeds[q].t0};
                            for (const auto& a : ref::bestArrival(g, r, seed, -1)) {
                                if (a.v != seed.v) {
                                    want.push_back(PathSweep::cat(q, vertexKey(a.v), a.time, a.hops));
                                }
                            }
                            if (auto c = ref::temporalCycle(g, r, seed, 40)) {
                                want.push_back(PathSweep::cat(q, vertexKey(seed.v), c->returnTime, c->hops));
                            }
                        }
                        const std::string kind = std::string("e:Transfer* TEMPORAL EARLIEST FROM s.t") +
                                                 (rule == TimeRule::DEADLINE ? " DEADLINE s.d" : "") + ns;
                        sweep.compare(unwind + arrow(dir, kind) + far + "ARRIVAL(e), length(e)", want);
                    }
                    // FASTEST.
                    {
                        Rows want;
                        for (size_t q = 0; q < seeds.size(); q++) {
                            for (const auto& a : ref::fastestPaths(g, {TimeRule::FWD, strict, 0, dir}, {seeds[q].v, seeds[q].t0})) {
                                want.push_back(PathSweep::cat(q, vertexKey(a.v), a.duration, a.departure, a.arrival, a.hops));
                            }
                        }
                        sweep.compare(unwind + arrow(dir, "e:Transfer* TEMPORAL FASTEST FROM s.t" + ns) + far +
                                          "TRAVEL_TIME(e), DEPARTURE(e), ARRIVAL(e), length(e)",
                            want);
                    }
                    // SHORTEST.
                    {
                        Rows want;
                        for (size_t q = 0; q < seeds.size(); q++) {
                            for (const auto& a : ref::fewestHopPaths(g, {TimeRule::FWD, strict, 0, dir}, {seeds[q].v, seeds[q].t0})) {
                                if (a.hops > 0) {
                                    want.push_back(PathSweep::cat(q, vertexKey(a.v), a.hops, a.arrival));
                                }
                            }
                        }
                        sweep.compare(unwind + arrow(dir, "e:Transfer* TEMPORAL SHORTEST FROM s.t" + ns) + far + "length(e), ARRIVAL(e)", want);
                    }
                    // WSHORTEST (weights are small integers here, so the cost prints exactly).
                    {
                        Rows want;
                        for (size_t q = 0; q < seeds.size(); q++) {
                            for (const auto& a : ref::cheapestPaths(g, {TimeRule::FWD, strict, 0, dir}, {seeds[q].v, seeds[q].t0})) {
                                if (a.hops > 0) {
                                    want.push_back(PathSweep::cat(q, vertexKey(a.v), static_cast<int64_t>(a.cost), a.arrival, a.hops));
                                }
                            }
                        }
                        sweep.compare(unwind + arrow(dir, "e:Transfer* TEMPORAL WSHORTEST(w) FROM s.t" + ns) + far +
                                          "CAST(COST(e) AS INT64), ARRIVAL(e), length(e)",
                            want);
                    }
                    // The calls.
                    sweep.fastest(seeds, TimeRule::FWD, dir, strict);
                    sweep.shortest(seeds, TimeRule::FWD, dir, strict);
                    sweep.cheapest(seeds, TimeRule::FWD, dir, strict);
                    sweep.fastest(seeds, TimeRule::DEADLINE, dir, strict);
                    sweep.shortest(seeds, TimeRule::DEADLINE, dir, strict);
                    sweep.cheapest(seeds, TimeRule::DEADLINE, dir, strict);
                }
                // LATEST BY d: for each destination, the latest departure from every vertex that can
                // reach it by time d (BWD against the arrows).
                for (const auto& s : seeds) {
                    Rows want;
                    for (const auto& a : ref::bestArrival(g, {TimeRule::BWD, strict, 0, IN}, {s.v, s.t0}, -1)) {
                        if (a.v != s.v) {
                            want.push_back(cat2(vertexKey(a.v), a.time));
                        }
                    }
                    sweep.compare("MATCH (a:Account)-[e:Transfer* TEMPORAL LATEST BY " + std::to_string(s.t0) + ns +
                                      "]->(b:Account {id: " + std::to_string(vertexKey(s.v)) + "}) WHERE a.id <> b.id RETURN a.id, DEPARTURE(e)",
                        want);
                }
                // TP-01: every walk of 1..k edges with all its time functions, plain, TRAIL, ACYCLIC.
                const int32_t k = 1 + static_cast<int32_t>(rng() % 3);
                for (const std::string shape : {"", "TRAIL ", "ACYCLIC "}) {
                    Rows want;
                    for (size_t q = 0; q < seeds.size(); q++) {
                        ref::enumerateWalks(g, {TimeRule::FWD, strict, 0, OUT}, {seeds[q].v, seeds[q].t0}, k, [&](const ref::Walk& w) {
                            if (w.edges.empty()) {
                                return;
                            }
                            if (shape == "TRAIL ") {
                                std::set<int64_t> ids;
                                for (const auto& x : w.edges) {
                                    if (!ids.insert(x.eid).second) {
                                        return;
                                    }
                                }
                            }
                            if (shape == "ACYCLIC ") {
                                std::set<int32_t> vs;
                                for (const auto& st : w.states) {
                                    if (!vs.insert(st.v).second) {
                                        return;
                                    }
                                }
                            }
                            std::vector<int64_t> nodes, eids, waits;
                            for (const auto& st : w.states) {
                                nodes.push_back(vertexKey(st.v));
                            }
                            for (size_t i = 0; i < w.edges.size(); i++) {
                                eids.push_back(w.edges[i].eid);
                                if (i > 0) {
                                    waits.push_back(w.edges[i].t - w.edges[i - 1].t);
                                }
                            }
                            want.push_back(std::to_string(q) + "|" + listOf(nodes) + "|" + listOf(eids) + "|" +
                                           std::to_string(w.edges.back().t) + "|" + std::to_string(w.edges.front().t) + "|" +
                                           std::to_string(w.edges.back().t - w.edges.front().t) + "|" + listOf(waits));
                        });
                    }
                    sweep.compare(unwind.substr(0, unwind.find(" MATCH")) + " MATCH p = (a:Account {id: s.v})-[e:Transfer* " + shape +
                                      "TEMPORAL FROM s.t" + ns + " 1.." + std::to_string(k) +
                                      "]->(b) RETURN s.q, [n IN nodes(p) | n.id], [r IN rels(p) | r.eid], ARRIVAL(p), DEPARTURE(p), "
                                      "TRAVEL_TIME(p), WAITS(p)",
                        want);
                }
            }
            // TP-08: TEMPORAL_REACHABLE, all pairs, deadline inclusive.
            for (const auto& s : seeds) {
                Rows want;
                for (int32_t a = 0; a < g.numVertices; a++) {
                    for (const auto& r : ref::bestArrival(g, {TimeRule::DEADLINE, true, s.deadline, OUT}, {a, s.t0}, -1)) {
                        want.push_back(cat2(vertexKey(a), vertexKey(r.v)));
                    }
                }
                sweep.compare("MATCH (a:Account), (b:Account) WHERE TEMPORAL_REACHABLE(a, b, " + std::to_string(s.t0) + ", " +
                                  std::to_string(s.deadline) + ") RETURN a.id, b.id",
                    want);
            }
        } catch (const std::runtime_error& ex) {
            ASSERT_NE(std::string(ex.what()).find("WALK_LIMIT"), std::string::npos) << ex.what();
            skipped++;
        }
        compared += sweep.compared();
    }
    EXPECT_EQ(failures.count(), 0);
    std::cout << "TS-V04 shard " << GetParam() << ": " << GRAPHS << " graphs, " << compared << " statements compared, " << skipped << " graphs cut short by the R1 limit\n";
}

// TP-07 on random interval graphs against R1's interval model.
TEST(TsV04, IntervalShard) {
    constexpr int GRAPHS = 100;
    Failures failures("ts_v04_interval");
    std::mt19937_64 rng(405);
    int64_t compared = 0;
    for (int iter = 0; iter < GRAPHS && failures.count() < 20; iter++) {
        const int32_t n = 2 + static_cast<int32_t>(rng() % 8);
        const int m = static_cast<int>(rng() % 25);
        std::vector<ref::IntervalEdge> edges;
        Engine e;
        e.run("CREATE NODE TABLE Stop(id INT64, PRIMARY KEY(id))");
        e.run("CREATE REL TABLE Link(FROM Stop TO Stop, vf INT64, vt INT64, d INT64, VALID TIME (vf, vt))");
        e.run("UNWIND range(0, " + std::to_string(n - 1) + ") AS i CREATE (:Stop {id: i})");
        for (int i = 0; i < m; i++) {
            ref::IntervalEdge x;
            x.src = static_cast<int32_t>(rng() % n);
            x.dst = static_cast<int32_t>(rng() % n);
            x.start = static_cast<int64_t>(rng() % 15);
            x.end = x.start + 1 + static_cast<int64_t>(rng() % 6);
            x.duration = static_cast<int64_t>(rng() % 4);
            edges.push_back(x);
            e.run("MATCH (a:Stop {id: " + std::to_string(x.src) + "}), (b:Stop {id: " + std::to_string(x.dst) +
                  "}) CREATE (a)-[:Link {vf: " + std::to_string(x.start) + ", vt: " + std::to_string(x.end) +
                  ", d: " + std::to_string(x.duration) + "}]->(b)");
        }
        for (int q = 0; q < 4; q++) {
            const int32_t v = static_cast<int32_t>(rng() % n);
            const int64_t t = static_cast<int64_t>(rng() % 18);
            const bool withDuration = rng() % 2;
            auto model = edges;
            if (!withDuration) {
                for (auto& x : model) {
                    x.duration = 0;
                }
            }
            Rows want;
            for (const auto& a : ref::intervalEarliestArrival(n, model, {v, t})) {
                if (a.v != v) {
                    want.push_back(cat3(a.v, a.time, a.hops));
                }
            }
            const std::string q4 = "MATCH (a:Stop {id: " + std::to_string(v) + "})-[e:Link* TEMPORAL INTERVAL " +
                                   (withDuration ? "DURATION d " : "") + "FROM " + std::to_string(t) +
                                   "]->(b) WHERE b.id <> a.id RETURN b.id, ARRIVAL(e), length(e)";
            auto got = e.attempt(q4);
            compared++;
            if (!got.ok || sorted(got.rows) != sorted(want)) {
                std::ostringstream os;
                for (const auto& x : edges) {
                    os << x.src << "->" << x.dst << " [" << x.start << "," << x.end << ") d=" << x.duration << "\n";
                }
                failures.add("graph " + std::to_string(iter), os.str(), q4, got.ok ? rowDiff(want, got.rows) : got.error);
            }
        }
    }
    EXPECT_EQ(failures.count(), 0);
    std::cout << "TS-V04 interval: " << GRAPHS << " graphs, " << compared << " queries compared\n";
}

// ---- TS-T07: usefulness. Known paths and cycles planted in a SAGA graph are all found; SAGA's own labelled
// round trips are found by T_CYCLE; so are the cycles labelled in the IBM AML data (the second half of the row).
// The host scan below is also an oracle for T_REACH at a size R1 cannot enumerate. ----------------------

namespace {

// The owner's generator (a SAGA2.0 checkout, not in this repository), built outside its tree:
//   cd <SAGA2.0 checkout> && CARGO_TARGET_DIR=<checkout>/build/saga-target cargo build --release --locked --offline -p saga-cli
std::string sagaBinary() {
    if (const char* e = std::getenv("CREEKDB_TS_SAGA")) {
        return e;
    }
    return std::string(CREEKDB_TS_SOURCE_DIR) + "/build/saga-target/release/saga";
}

struct SagaEdge {
    int64_t src, dst, t, eid;
    std::string label;
    int64_t anomaly;
};

std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> out;
    std::string field;
    for (char c : line) {
        if (c == ',') {
            out.push_back(field);
            field.clear();
        } else {
            field += c;
        }
    }
    out.push_back(field);
    return out;
}

// Earliest arrival by one pass over the edges sorted by time (strict: t > arrival of src).
std::map<int64_t, int64_t> scanEarliest(const std::vector<SagaEdge>& byTime, int64_t source, int64_t t0, int64_t deadline) {
    std::map<int64_t, int64_t> arrival{{source, t0}};
    for (const auto& e : byTime) {
        if (e.t > deadline) {
            break;
        }
        const auto it = arrival.find(e.src);
        if (it != arrival.end() && e.t > it->second) {
            const auto dst = arrival.find(e.dst);
            if (dst == arrival.end() || e.t < dst->second) {
                arrival[e.dst] = e.t;
            }
        }
    }
    return arrival;
}

// A time-respecting walk from v back to v among these edges, at most `limit` hops: the earliest return.
std::optional<std::pair<int64_t, int>> bruteCycle(const std::vector<SagaEdge>& edges, int64_t v, int limit) {
    std::optional<std::pair<int64_t, int>> best;
    std::function<void(int64_t, int64_t, int)> walk = [&](int64_t at, int64_t tau, int hops) {
        if (hops == limit) {
            return;
        }
        for (const auto& e : edges) {
            if (e.src == at && e.t > tau) {
                if (e.dst == v) {
                    if (!best || e.t < best->first) {
                        best = std::make_pair(e.t, hops + 1);
                    }
                } else {
                    walk(e.dst, e.t, hops + 1);
                }
            }
        }
    };
    walk(v, INT64_MIN, 0);
    return best;
}

void sagaSuite(int64_t nodes, int64_t edgesWanted, int planted) {
    const auto saga = sagaBinary();
    if (!std::filesystem::exists(saga)) {
        GTEST_SKIP() << "the SAGA generator is not built at " << saga;
    }
    Scratch dir("t07");
    const std::string command = saga + " generate --domain finance --nodes " + std::to_string(nodes) + " --edges " + std::to_string(edgesWanted) +
                                " --time-span 30 --anomaly-rate 0.02 --seed 7 --format csv -q --out " + dir.file("saga") + " > /dev/null 2>&1";
    ASSERT_EQ(std::system(command.c_str()), 0) << command;
    std::vector<SagaEdge> edges;
    {
        std::ifstream in(dir.file("saga/edges_00000.csv"));
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            const auto f = splitCsvLine(line);
            edges.push_back({std::stoll(f[0]), std::stoll(f[1]), std::stoll(f[2]), static_cast<int64_t>(edges.size()), f[4], std::stoll(f[5])});
        }
    }
    ASSERT_GT(edges.size(), static_cast<size_t>(edgesWanted / 2));
    int64_t tMin = INT64_MAX, tMax = INT64_MIN;
    for (const auto& e : edges) {
        tMin = std::min(tMin, e.t);
        tMax = std::max(tMax, e.t);
    }
    // Plant paths and cycles among the accounts, at seconds that fall inside the graph's time span. Each has a
    // tight window, so that the query for it is not a question about the whole graph.
    std::mt19937_64 rng(77);
    struct Plant {
        std::vector<int64_t> vertices, times, eids;
        bool cycle;
    };
    std::vector<Plant> plants;
    for (int i = 0; i < planted; i++) {
        Plant p;
        p.cycle = i % 2 == 0;
        const int hops = 2 + static_cast<int>(rng() % 5);
        std::set<int64_t> used;
        while (static_cast<int>(used.size()) < hops + (p.cycle ? 0 : 1)) {
            used.insert(static_cast<int64_t>(rng() % nodes));
        }
        p.vertices.assign(used.begin(), used.end());
        std::shuffle(p.vertices.begin(), p.vertices.end(), rng);
        if (p.cycle) {
            p.vertices.push_back(p.vertices[0]);
        }
        int64_t t = tMin + static_cast<int64_t>(rng() % static_cast<uint64_t>(tMax - tMin - 1000));
        for (int h = 0; h < hops; h++) {
            t += 1 + static_cast<int64_t>(rng() % 60);
            p.times.push_back(t);
            p.eids.push_back(static_cast<int64_t>(edges.size()));
            edges.push_back({p.vertices[h], p.vertices[h + 1], t, static_cast<int64_t>(edges.size()), "planted", -1});
        }
        plants.push_back(std::move(p));
    }
    Engine e;
    e.run("CREATE NODE TABLE Account(id INT64, PRIMARY KEY(id))");
    e.run("CREATE REL TABLE Tx(FROM Account TO Account, ts INT64, eid INT64, EVENT TIME (ts))");
    {
        std::ofstream n(dir.file("n.csv")), r(dir.file("r.csv"));
        for (int64_t v = 0; v < nodes; v++) {
            n << v << "\n";
        }
        for (const auto& x : edges) {
            r << x.src << "," << x.dst << "," << x.t << "," << x.eid << "\n";
        }
    }
    e.run("COPY Account FROM '" + dir.file("n.csv") + "'");
    e.run("COPY Tx FROM '" + dir.file("r.csv") + "'");
    int foundCycles = 0, foundPaths = 0, cycles = 0, paths = 0;
    for (const auto& p : plants) {
        const int hops = static_cast<int>(p.times.size());
        const auto v0 = std::to_string(p.vertices.front());
        const auto vk = std::to_string(p.vertices.back());
        const auto t0 = std::to_string(p.times.front() - 1), last = std::to_string(p.times.back());
        const auto seed = "[{v: " + v0 + ", t0: " + t0 + ", deadline: " + last + "}]";
        if (p.cycle) {
            cycles++;
            const auto rows = e.rows("CALL T_CYCLE('Tx', seeds := " + seed + ", k := " + std::to_string(hops) + ") RETURN return_time, hops");
            EXPECT_EQ(rows.size(), 1u) << "planted cycle from " << v0 << " not found";
            if (rows.size() == 1) {
                EXPECT_LE(std::stoll(rows[0].substr(0, rows[0].find('|'))), p.times.back());
                foundCycles++;
            }
        } else {
            paths++;
            const auto rows = e.rows("CALL T_REACH('Tx', seeds := " + seed + ", mode := 'DEADLINE') WHERE node.id = " + vk + " RETURN arrival");
            EXPECT_EQ(rows.size(), 1u) << "planted path to " << vk << " not reached";
            if (rows.size() == 1) {
                EXPECT_LE(std::stoll(rows[0]), p.times.back());
                foundPaths++;
            }
        }
        // The very path, edge by edge, through the Cypher pattern.
        std::string planted_list = "[";
        for (size_t i = 0; i < p.eids.size(); i++) {
            planted_list += (i ? ", " : "") + std::to_string(p.eids[i]);
        }
        planted_list += "]";
        const auto listed = e.rows("MATCH q = (a:Account {id: " + v0 + "})-[x:Tx* TEMPORAL FROM " + t0 + " DEADLINE " + last + " " + std::to_string(hops) + ".." + std::to_string(hops) +
                                   "]->(b:Account {id: " + vk + "}) RETURN [r IN rels(q) | r.eid]");
        EXPECT_NE(std::find(listed.begin(), listed.end(), planted_list), listed.end()) << "planted path " << planted_list << " is not among " << listed.size() << " listed";
    }
    // SAGA's labelled round trips: wherever the instance's own edges hold a time-respecting cycle, T_CYCLE finds
    // one at least as early, and what the graph's other edges add can only make it earlier.
    std::map<int64_t, std::vector<SagaEdge>> byInstance;
    for (const auto& x : edges) {
        if (x.label == "round_tripping") {
            byInstance[x.anomaly].push_back(x);
        }
    }
    int labelled = 0, labelledFound = 0;
    for (const auto& [id, own] : byInstance) {
        std::set<int64_t> vertices;
        for (const auto& x : own) {
            vertices.insert(x.src);
        }
        for (int64_t v : vertices) {
            if (const auto best = bruteCycle(own, v, 6)) {
                labelled++;
                const auto rows = e.rows("CALL T_CYCLE('Tx', seeds := [{v: " + std::to_string(v) + ", t0: " + std::to_string(tMin - 1) + ", deadline: " + std::to_string(best->first) + "}], k := 6) RETURN return_time");
                if (!rows.empty() && std::stoll(rows[0]) <= best->first) {
                    labelledFound++;
                }
                break;
            }
        }
    }
    EXPECT_EQ(labelledFound, labelled);
    // T_REACH at this size against one pass over the sorted edges.
    auto byTime = edges;
    std::sort(byTime.begin(), byTime.end(), [](const SagaEdge& a, const SagaEdge& b) { return std::tie(a.t, a.eid) < std::tie(b.t, b.eid); });
    int reachChecks = 0;
    for (int k = 0; k < 20; k++) {
        const auto source = static_cast<int64_t>(rng() % nodes);
        const int64_t t0 = tMin + static_cast<int64_t>(rng() % static_cast<uint64_t>(tMax - tMin));
        const int64_t deadline = t0 + static_cast<int64_t>(rng() % static_cast<uint64_t>(tMax - t0 + 1));
        Rows want;
        for (const auto& [v, t] : scanEarliest(byTime, source, t0, deadline)) {
            want.push_back(std::to_string(v) + "|" + std::to_string(t));
        }
        EXPECT_EQ(sorted(e.rows("CALL T_REACH('Tx', seeds := [{v: " + std::to_string(source) + ", t0: " + std::to_string(t0) + ", deadline: " + std::to_string(deadline) +
                                "}], mode := 'DEADLINE') RETURN node.id, arrival")),
            sorted(want));
        reachChecks++;
    }
    std::cout << "TS-T07: " << edges.size() << " edges; planted cycles found " << foundCycles << "/" << cycles << ", planted paths found " << foundPaths << "/" << paths
              << "; labelled round trips with a time-respecting cycle found " << labelledFound << "/" << labelled << " (of " << byInstance.size() << " instances); " << reachChecks
              << " T_REACH calls equal the host scan\n";
    EXPECT_EQ(foundCycles, cycles);
    EXPECT_EQ(foundPaths, paths);
}

} // namespace

TEST(TsStats, T07Small) {
    sagaSuite(2000, 20000, 10);
}

TEST(TsStats, T07ShardSaga) {
    sagaSuite(50000, 1000000, 100);
}

// A temporal path runs from its left node even when only the other end is bound. Walking it from the bound end
// gave wrong rows for every mode: the planner picked that end because of the key on it.
TEST(TsV04, TemporalPathFromTheLeftNodeOnly) {
    const auto g = ref::fixtureG0();
    PatternGraph p(g);
    auto key = [](int v) { return std::to_string(vertexKey(v)); };
    for (int target = 0; target < g.numVertices; target++) {
        Rows earliest, latest;
        for (int a = 0; a < g.numVertices; a++) {
            if (a == target) {
                continue;
            }
            for (const auto& r : ref::bestArrival(g, {TimeRule::FWD, true, 0, OUT}, {a, 0}, -1)) {
                if (r.v == target) {
                    earliest.push_back(key(a) + "|" + std::to_string(r.time));
                }
            }
        }
        for (const auto& r : ref::bestArrival(g, {TimeRule::BWD, true, 0, IN}, {target, 8}, -1)) {
            if (r.v != target) {
                latest.push_back(key(r.v) + "|" + std::to_string(r.time));
            }
        }
        const auto b = "(b:Account {id: " + key(target) + "})";
        EXPECT_EQ(sorted(p.e.rows("MATCH (a:Account)-[e:Transfer* TEMPORAL EARLIEST FROM 0]->" + b + " WHERE a.id <> b.id RETURN a.id, ARRIVAL(e)")), sorted(earliest));
        EXPECT_EQ(sorted(p.e.rows("MATCH (a:Account)-[e:Transfer* TEMPORAL LATEST BY 8]->" + b + " WHERE a.id <> b.id RETURN a.id, DEPARTURE(e)")), sorted(latest));
        // The destination bound by an earlier clause.
        EXPECT_EQ(sorted(p.e.rows("MATCH " + b + " MATCH (a:Account)-[e:Transfer* TEMPORAL EARLIEST FROM 0]->(b) WHERE a.id <> b.id RETURN a.id, ARRIVAL(e)")), sorted(earliest));
    }
}

namespace {

// "2022/09/01 00:20" in minutes since 2022-01-01 (the data spans a few weeks of 2022).
int64_t amlMinutes(const std::string& s) {
    static const int cumulative[] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
    const int year = std::stoi(s.substr(0, 4)), month = std::stoi(s.substr(5, 2)), day = std::stoi(s.substr(8, 2));
    const int hour = std::stoi(s.substr(11, 2)), minute = std::stoi(s.substr(14, 2));
    return (static_cast<int64_t>(year - 2022) * 365 + cumulative[month - 1] + day - 1) * 1440 + hour * 60 + minute;
}

} // namespace

// TS-T07, second half: the cycles IBM's AML data labels (HI-Small: Altman et al., NeurIPS 2023). T_CYCLE gets every
// member of each attempt at the attempt's first time, with its last time as the deadline. An attempt is found if a
// member returns by then. The row asks for the share ("写进论文"); the test also holds T_CYCLE to the brute force: any
// attempt whose own edges close a time-respecting walk must be found.
TEST(TsStats, T07ShardIbmAml) {
    const char* env = std::getenv("CREEKDB_TS_AML_DIR");
    const std::string dataDir = env ? env : std::string(CREEKDB_TS_SOURCE_DIR) + "/build/aml";
    if (!std::filesystem::exists(dataDir + "/HI-Small_Trans.csv")) {
        GTEST_SKIP() << "IBM AML data not at " << dataDir;
    }
    Scratch dir("t07aml");
    std::unordered_map<std::string, int64_t> ids;
    auto idOf = [&](const std::string& bank, const std::string& account) {
        return ids.emplace(bank + ":" + account, static_cast<int64_t>(ids.size())).first->second;
    };
    int64_t edges = 0;
    {
        std::ifstream in(dataDir + "/HI-Small_Trans.csv");
        std::ofstream rels(dir.file("r.csv"));
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            const auto f = splitCsvLine(line);
            const auto src = idOf(f[1], f[2]);
            const auto dst = idOf(f[3], f[4]);
            if (src == dst) {
                continue; // A transfer to the same account is no cycle, and would "return" at once.
            }
            rels << src << "," << dst << "," << amlMinutes(f[0]) << "\n";
            edges++;
        }
    }
    {
        std::ofstream nodes(dir.file("n.csv"));
        for (int64_t v = 0; v < static_cast<int64_t>(ids.size()); v++) {
            nodes << v << "\n";
        }
    }
    struct Attempt {
        std::vector<SagaEdge> edges;
        std::set<int64_t> members;
        int64_t first = INT64_MAX, last = INT64_MIN;
    };
    std::vector<Attempt> attempts;
    {
        std::ifstream in(dataDir + "/HI-Small_Patterns.txt");
        std::string line;
        bool inside = false;
        while (std::getline(in, line)) {
            if (line.rfind("BEGIN LAUNDERING ATTEMPT - CYCLE", 0) == 0) {
                inside = true;
                attempts.emplace_back();
            } else if (line.rfind("END LAUNDERING ATTEMPT", 0) == 0 || line.rfind("BEGIN", 0) == 0) {
                inside = false;
            } else if (inside && !line.empty()) {
                const auto f = splitCsvLine(line);
                auto& a = attempts.back();
                const SagaEdge e{idOf(f[1], f[2]), idOf(f[3], f[4]), amlMinutes(f[0]), 0, "", 0};
                if (e.src == e.dst) {
                    continue;
                }
                a.edges.push_back(e);
                a.members.insert(e.src);
                a.members.insert(e.dst);
                a.first = std::min(a.first, e.t);
                a.last = std::max(a.last, e.t);
            }
        }
    }
    ASSERT_FALSE(attempts.empty());
    Engine e;
    e.run("CREATE NODE TABLE Acc(id INT64, PRIMARY KEY(id))");
    e.run("CREATE REL TABLE Tx(FROM Acc TO Acc, ts INT64, EVENT TIME (ts))");
    e.run("COPY Acc FROM '" + dir.file("n.csv") + "'");
    e.run("COPY Tx FROM '" + dir.file("r.csv") + "'");
    // One call answers all the members of all the attempts, one seed per member.
    std::string seeds = "[";
    std::vector<size_t> attemptOfSeed;
    constexpr int MAX_HOPS = 12;
    for (size_t i = 0; i < attempts.size(); i++) {
        for (int64_t v : attempts[i].members) {
            seeds += std::string(attemptOfSeed.empty() ? "" : ", ") + "{v: " + std::to_string(v) + ", t0: " + std::to_string(attempts[i].first - 1) + ", deadline: " + std::to_string(attempts[i].last) + "}";
            attemptOfSeed.push_back(i);
        }
    }
    seeds += "]";
    // The base rate: the same windows and as many accounts per attempt, drawn at random.
    std::mt19937_64 rng(1729);
    std::string controlSeeds = "[";
    std::vector<size_t> controlAttempt;
    for (size_t i = 0; i < attempts.size(); i++) {
        for (size_t m = 0; m < attempts[i].members.size(); m++) {
            controlSeeds += std::string(controlAttempt.empty() ? "" : ", ") + "{v: " + std::to_string(rng() % ids.size()) + ", t0: " + std::to_string(attempts[i].first - 1) + ", deadline: " + std::to_string(attempts[i].last) + "}";
            controlAttempt.push_back(i);
        }
    }
    controlSeeds += "]";
    for (const bool strict : {true, false}) {
        std::set<size_t> controlFound;
        for (const auto& r : e.rows("CALL T_CYCLE('Tx', seeds := " + controlSeeds + ", k := " + std::to_string(MAX_HOPS) + ", strict := " + (strict ? "true" : "false") + ") RETURN q")) {
            controlFound.insert(controlAttempt[static_cast<size_t>(std::stoll(r))]);
        }
        const auto rows = e.rows("CALL T_CYCLE('Tx', seeds := " + seeds + ", k := " + std::to_string(MAX_HOPS) + ", strict := " + (strict ? "true" : "false") + ") RETURN q, return_time");
        std::set<size_t> found;
        for (const auto& r : rows) {
            found.insert(attemptOfSeed[static_cast<size_t>(std::stoll(r.substr(0, r.find('|'))))]);
        }
        // What the attempt's own edges prove: a time-respecting closed walk of at most MAX_HOPS hops.
        int provable = 0, missed = 0;
        for (size_t i = 0; i < attempts.size(); i++) {
            bool closes = false;
            for (int64_t v : attempts[i].members) {
                std::function<void(int64_t, int64_t, int)> walk = [&](int64_t at, int64_t tau, int hops) {
                    if (hops == MAX_HOPS || closes) {
                        return;
                    }
                    for (const auto& x : attempts[i].edges) {
                        if (x.src == at && (strict ? x.t > tau : x.t >= tau)) {
                            if (x.dst == v) {
                                closes = true;
                                return;
                            }
                            walk(x.dst, x.t, hops + 1);
                        }
                    }
                };
                walk(v, attempts[i].first - 1, 0);
            }
            if (closes) {
                provable++;
                missed += !found.count(i);
            }
        }
        EXPECT_EQ(missed, 0) << "attempts whose own edges close a time-respecting walk, not found by T_CYCLE";
        std::cout << "TS-T07 IBM AML HI-Small, " << (strict ? "strict" : "non-strict") << ": " << edges << " transactions, " << attempts.size() << " labelled cycles, " << attemptOfSeed.size() << " seeds; T_CYCLE found " << found.size() << " ("
                  << 100.0 * static_cast<double>(found.size()) / static_cast<double>(attempts.size()) << "%); their own edges close a walk in " << provable << "; random accounts over the same windows: " << controlFound.size() << "\n";
    }
}
