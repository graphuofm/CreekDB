#pragma once
// COST baseline for the temporal benchmarks (guide/06 BM-21, guide/10 BM-T04): good single-threaded
// C++ on the same machine, no GPU and no database. Everything here is written from the definitions
// in guide/01 (time rules, QY-01..QY-10, the counter RNG), independently of src/temporal, so it also
// serves as the check that verifies the engine's answers before they are timed.
//
// Time unit: int64. Vertex numbers: dense, 0..n-1, here the same as the node keys. Edge order in a
// segment: (t, eid), eid = position in the input file.
#include <cstdint>
#include <string>
#include <vector>

namespace tbench::cost {

struct EdgeList {
    int64_t n = 0;
    std::vector<int32_t> src, dst;
    std::vector<int64_t> t;
    int64_t m() const { return static_cast<int64_t>(src.size()); }
};

// CSV "from,to,ts[,...]" with a header line; or whitespace-separated "src dst t" without one.
EdgeList readEdges(const std::string& path);

struct Csr {
    std::vector<int64_t> off;
    std::vector<int32_t> nbr;
    std::vector<int64_t> t, eid;
};

// A temporal graph as the baseline holds it: time-sorted adjacency both ways and the global
// time-sorted edge stream.
struct Graph {
    int64_t n = 0;
    Csr out, in;
    std::vector<int32_t> ssrc, sdst;
    std::vector<int64_t> st;
    double buildMs = 0;
};
Graph buildGraph(const EdgeList& e);

// One query's answer in aggregate: what `RETURN q, count(*), sum(...)` gives on the engine.
struct Check {
    int64_t rows = 0;
    int64_t sumTime = 0;
    int64_t sumHops = 0;
    int64_t sumNode = 0;
    bool operator==(const Check&) const = default;
};
std::string str(const Check& c);

struct Seed {
    int32_t v = 0;
    int64_t t0 = 0;
    int64_t param = 0; // deadline, delta or window, by query
};

constexpr int64_t NO_DEADLINE = INT64_MAX;

// Reusable scratch arrays (epoch stamps instead of clearing) for one thread.
class Reach {
public:
    explicit Reach(const Graph& g);
    // QY-02 by best-first search over the adjacency (good when the reachable set is small).
    Check frontier(const Seed& s, int64_t deadline);
    // QY-02 by one pass over the time-sorted stream from t0 on (Wu et al., VLDB 2014; good when it is
    // large). The seed is a row with hops 0.
    Check stream(const Seed& s, int64_t deadline);

private:
    const Graph& g_;
    std::vector<int64_t> arr_;
    std::vector<int32_t> hops_, stamp_;
    int32_t epoch_ = 0;
};

// QY-02 for many seeds at once: one pass over the stream with 256 sources per word (AVX2). No hops
// in the answer (sumHops stays 0, sumNode filled). Deadlines may differ per seed.
void reachBitParallel(const Graph& g, const std::vector<Seed>& seeds, bool useDeadline, std::vector<Check>& out);

// QY-01 T_KHOP: best arrival per vertex within k hops, ties take the fewest hops; the seed is a row.
Check kHop(const Graph& g, const Seed& s, int32_t k, int64_t deadline, std::vector<int64_t>& scratchArr,
    std::vector<int32_t>& scratchHops, std::vector<int32_t>& stamp, int32_t& epoch);

// One temporal expand: edges of v with t0 < t <= deadline, in direction OUT. Rows, sum t, sum nbr.
Check expand(const Graph& g, const Seed& s, int64_t deadline);

// QY-03: states (v, tau), WAIT rule; per vertex the earliest arrival, ties the fewest hops.
Check reachWait(const Graph& g, const Seed& s, int64_t delta);
// QY-04: earliest return to the seed within 1..k hops, DEADLINE rule; rows 0 or 1.
Check cycle(const Graph& g, const Seed& s, int32_t k, int64_t deadline);
// QY-05: layered LAST sampling, direction IN, rule BWD, with the dedupe of (v, tau) per layer.
// sumTime = sum t of the sampled edges, sumNode = sum nbr, sumHops = sum layer.
Check sampleRecent(const Graph& g, const Seed& s, const std::vector<int32_t>& fanouts);
// One layer of LAST forward in time: the last k out-edges of v with t > t0. sumTime, sumNode, sumHops = rows (layer 1).
Check lastForward(const Graph& g, const Seed& s, int32_t k);
// QY-06: rows = steps taken; sumTime = sum t, sumNode = sum node, sumHops = sum step.
Check walk(const Graph& g, const Seed& s, int64_t q, int32_t length, int64_t rngSeed);
// Same draw as an engine's UNIFORM sample: H(rngSeed, q, hop, v, tau, j).
uint64_t counterHash6(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f);
uint32_t pick(uint64_t u, uint32_t n);
// QY-07: number of vertices other than v reached from (v, h) by h + window, for each time.
void reachSeries(const Graph& g, int32_t v, const std::vector<int64_t>& times, int64_t window, std::vector<int64_t>& counts);
// QY-08: walks of 1..k edges per end vertex (FWD). rows = vertices, sumHops = sum counts (wraps).
Check countPaths(const Graph& g, const Seed& s, int32_t k);
// QY-09: a -> b -> c -> a with t0 < t1 < t2 < t3 <= t1 + delta. rows; sumTime = sum t3.
Check triangles(const Graph& g, const Seed& s, int64_t delta);
// QY-10: edges of v (dir OUT or IN) with T - W <= t < T.
Check asOf(const Graph& g, const Seed& s, int64_t window, bool in);
// TP-03: latest departure from every vertex that still reaches v by deadline t0 (BWD, IN).
Check latestDeparture(const Graph& g, const Seed& s);
// TP-04: fastest paths from (v, t0): per vertex other than v the smallest arrival - departure.
// rows; sumTime = sum of the durations.
Check fastest(const Graph& g, const Seed& s);
// TP-05: fewest hops; rows include the seed, sumHops = sum hops, sumTime = sum arrival (ties earliest).
Check fewestHops(const Graph& g, const Seed& s);

} // namespace tbench::cost
