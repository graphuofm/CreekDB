#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <vector>

#include "temporal_graph.h"

namespace creekdb::temporal::reference {

// R1: brute-force reference for temporal path queries (test oracle O4, spec 06 §1). Every answer
// is computed by explicitly enumerating time-respecting walks, never through the frontier algebra
// of spec 01 §6, so R1 is an independent check of the algebra and of the GPU operators. It is
// meant for graphs with at most about 60 edges.

struct PathRule {
    TimeRule rule = TimeRule::FWD;
    bool strict = true;
    // D for DEADLINE, delta for WAIT, W for BWD_WINDOW; ignored by FWD and BWD.
    int64_t param = 0;
    PathDirection dir = PathDirection::OUT;

    bool accepts(int64_t tau, int64_t t) const {
        return timeRuleAccepts(rule, strict, param, tau, t);
    }
};

struct Seed {
    int32_t v;
    int64_t tau0;
};

struct WalkState {
    int32_t v;
    int64_t tau;
};

// states[0] is the seed; edges[i] leads from states[i] to states[i + 1].
struct Walk {
    std::vector<WalkState> states;
    std::vector<TemporalEdge> edges;

    int32_t hops() const { return static_cast<int32_t>(edges.size()); }
    const WalkState& last() const { return states.back(); }
};

using WalkVisitor = std::function<void(const Walk&)>;

// Calls visit for every time-respecting walk from the seed, the empty walk included.
// maxHops >= 0: every walk with at most maxHops edges.
// maxHops < 0: every walk that never repeats a state (v, tau). The future of a walk depends only
// on its current state, so cutting the loop between two equal states keeps the final state and
// does not move the first edge earlier. Earliest / latest arrival, fewest hops, fastest and
// cheapest (with non-negative weights) are therefore all attained inside this finite set.
// Throws if more than WALK_LIMIT walks would be enumerated.
void enumerateWalks(const TemporalGraph& g, const PathRule& rule, Seed seed, int32_t maxHops,
    const WalkVisitor& visit);

static constexpr uint64_t WALK_LIMIT = 50'000'000;

// Best arrival per vertex. Forward rules keep the earliest time, backward rules the latest
// (for BWD rules the time is the latest moment one can leave the vertex and still reach the seed
// before tau0); ties take the fewest hops. The seed is included with hops = 0. Covers QY-01
// (maxHops = k), QY-02, QY-03 and TP-02, TP-03 (maxHops < 0).
struct ArrivalRow {
    int32_t v;
    int64_t time;
    int32_t hops;
    bool operator==(const ArrivalRow&) const = default;
};
std::vector<ArrivalRow> bestArrival(const TemporalGraph& g, const PathRule& rule, Seed seed,
    int32_t maxHops);

// QY-04: earliest return to the seed vertex within 1..k hops; ties take the fewest hops.
struct CycleRow {
    int64_t returnTime;
    int32_t hops;
    bool operator==(const CycleRow&) const = default;
};
std::optional<CycleRow> temporalCycle(const TemporalGraph& g, const PathRule& rule, Seed seed,
    int32_t k);

// QY-05: layered sampling. Each layer deduplicates its input on (v, tau) (rule L6), takes the
// candidate edges accepted by theta in (t, eid) order and keeps the last (or first) k of them.
enum class SampleOrder : uint8_t { LAST, FIRST };
struct SampleRow {
    int32_t layer;
    int32_t v;
    int64_t tau;
    int32_t u;
    int64_t t;
    int64_t eid;
    auto operator<=>(const SampleRow&) const = default;
};
std::vector<SampleRow> layeredSample(const TemporalGraph& g, const PathRule& rule, Seed seed,
    const std::vector<int32_t>& fanouts, SampleOrder order);

// QY-06: random walk of query q. Step s draws index pick(H(rngSeed, q, s - 1, v, tau, 0), n)
// among the n accepted candidates of the current (v, tau). Stops early at a dead end.
struct WalkRow {
    int32_t step;
    int32_t v;
    int64_t t;
    int64_t eid;
    bool operator==(const WalkRow&) const = default;
};
std::vector<WalkRow> randomWalk(const TemporalGraph& g, const PathRule& rule, Seed seed, int64_t q,
    int32_t length, int64_t rngSeed);

// Exact distribution of the vertex sequence of a uniform random walk (QY-06 example 1).
std::map<std::vector<int32_t>, double> walkDistribution(const TemporalGraph& g,
    const PathRule& rule, Seed seed, int32_t length);

// QY-07: for each time h, the number of vertices other than v reachable from (v, h) under
// DEADLINE h + window. Only queries with count > 0 produce a row: the plan ends in
// merge[q, COUNT], which has no group for a query whose frontier is empty.
struct SeriesRow {
    int32_t q;
    int64_t count;
    bool operator==(const SeriesRow&) const = default;
};
std::vector<SeriesRow> reachSeries(const TemporalGraph& g, PathDirection dir, bool strict,
    int32_t v, const std::vector<int64_t>& times, int64_t window);

// QY-08: number of walks with 1..k edges ending at each vertex. Counts saturate at INT64_MAX
// (EC-12). Only vertices with count > 0 appear.
struct CountRow {
    int32_t v;
    int64_t count;
    bool operator==(const CountRow&) const = default;
};
struct CountResult {
    std::vector<CountRow> rows;
    bool saturated = false;
};
CountResult countPaths(const TemporalGraph& g, const PathRule& rule, Seed seed, int32_t k);

// QY-09: a -> b -> c -> a with tau0 < t1 < t2 < t3 <= t1 + delta.
struct TriangleRow {
    int32_t b;
    int32_t c;
    int64_t t1;
    int64_t t2;
    int64_t t3;
    int64_t e1;
    int64_t e2;
    int64_t e3;
    auto operator<=>(const TriangleRow&) const = default;
};
std::vector<TriangleRow> temporalTriangles(const TemporalGraph& g, int32_t a, int64_t tau0,
    int64_t delta);

// QY-10: neighbours through edges with T - W <= t < T.
struct NeighborRow {
    int32_t u;
    int64_t t;
    int64_t eid;
    auto operator<=>(const NeighborRow&) const = default;
};
std::vector<NeighborRow> asofNeighbors(const TemporalGraph& g, PathDirection dir, Seed seed,
    int64_t window);

// TP-04: fastest path, minimising arrival - (time of the first edge) over non-empty walks.
// Ties take the earliest arrival, then the fewest hops. Backward rules are the mirror image: the
// duration is (time of the first edge) - (time of the last edge) and ties take the latest arrival.
struct FastestRow {
    int32_t v;
    int64_t duration;
    int64_t departure;
    int64_t arrival;
    int32_t hops;
    bool operator==(const FastestRow&) const = default;
};
std::vector<FastestRow> fastestPaths(const TemporalGraph& g, const PathRule& rule, Seed seed);

// TP-05: fewest hops; ties take the earliest arrival (latest for backward rules). The seed is
// included with hops = 0.
struct FewestHopsRow {
    int32_t v;
    int32_t hops;
    int64_t arrival;
    bool operator==(const FewestHopsRow&) const = default;
};
std::vector<FewestHopsRow> fewestHopPaths(const TemporalGraph& g, const PathRule& rule, Seed seed);

// TP-06: minimum total weight (weights must be non-negative); ties take the earliest arrival
// (latest for backward rules), then the fewest hops. The seed is included with cost 0.
struct CheapestRow {
    int32_t v;
    double cost;
    int64_t arrival;
    int32_t hops;
    bool operator==(const CheapestRow&) const = default;
};
std::vector<CheapestRow> cheapestPaths(const TemporalGraph& g, const PathRule& rule, Seed seed);

// TP-07: interval availability model. An edge can be entered at any time in [start, end); a
// traveller reaching u at tau leaves at max(tau, start) if that is before end and arrives at the
// other side duration later. Returns the earliest arrival per vertex (ties: fewest hops),
// including the seed.
struct IntervalEdge {
    int32_t src;
    int32_t dst;
    int64_t start;
    int64_t end;
    int64_t duration;
};
std::vector<ArrivalRow> intervalEarliestArrival(int32_t numVertices,
    const std::vector<IntervalEdge>& edges, Seed seed);

} // namespace creekdb::temporal::reference
