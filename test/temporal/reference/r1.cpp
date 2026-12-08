#include "r1.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>

#include "temporal/counter_rng.h"

namespace creekdb::temporal::reference {

namespace {

std::vector<TemporalEdge> candidates(const TemporalGraph& g, const PathRule& rule, int32_t v,
    int64_t tau) {
    std::vector<TemporalEdge> result;
    for (auto& e : g.segment(v, rule.dir)) {
        if (rule.accepts(tau, e.t)) {
            result.push_back(e);
        }
    }
    return result;
}

class WalkEnumerator {
public:
    WalkEnumerator(const TemporalGraph& g, const PathRule& rule, int32_t maxHops,
        const WalkVisitor& visit)
        : g{g}, rule{rule}, maxHops{maxHops}, visit{visit} {
        for (int32_t v = 0; v < g.numVertices; ++v) {
            segments.push_back(g.segment(v, rule.dir));
        }
    }

    void run(Seed seed) {
        walk.states.push_back(WalkState{seed.v, seed.tau0});
        onPath.insert({seed.v, seed.tau0});
        extend();
    }

private:
    void extend() {
        if (++numWalks > WALK_LIMIT) {
            throw std::runtime_error("R1 walk enumeration exceeded WALK_LIMIT");
        }
        visit(walk);
        if (maxHops >= 0 && walk.hops() >= maxHops) {
            return;
        }
        const auto state = walk.last();
        for (auto& e : segments[state.v]) {
            if (!rule.accepts(state.tau, e.t)) {
                continue;
            }
            const WalkState next{TemporalGraph::to(e, rule.dir), e.t};
            if (maxHops < 0 && onPath.contains({next.v, next.tau})) {
                continue;
            }
            walk.states.push_back(next);
            walk.edges.push_back(e);
            if (maxHops < 0) {
                onPath.insert({next.v, next.tau});
            }
            extend();
            if (maxHops < 0) {
                onPath.erase({next.v, next.tau});
            }
            walk.states.pop_back();
            walk.edges.pop_back();
        }
    }

    const TemporalGraph& g;
    const PathRule& rule;
    int32_t maxHops;
    const WalkVisitor& visit;
    std::vector<std::vector<TemporalEdge>> segments;
    Walk walk;
    std::set<std::pair<int32_t, int64_t>> onPath;
    uint64_t numWalks = 0;
};

template<typename Row>
std::vector<Row> valuesOf(const std::map<int32_t, Row>& rows) {
    std::vector<Row> result;
    for (auto& [_, row] : rows) {
        result.push_back(row);
    }
    return result;
}

} // namespace

void enumerateWalks(const TemporalGraph& g, const PathRule& rule, Seed seed, int32_t maxHops,
    const WalkVisitor& visit) {
    WalkEnumerator(g, rule, maxHops, visit).run(seed);
}

std::vector<ArrivalRow> bestArrival(const TemporalGraph& g, const PathRule& rule, Seed seed,
    int32_t maxHops) {
    const bool forward = isForwardRule(rule.rule);
    std::map<int32_t, ArrivalRow> best;
    enumerateWalks(g, rule, seed, maxHops, [&](const Walk& w) {
        const ArrivalRow row{w.last().v, w.last().tau, w.hops()};
        auto it = best.find(row.v);
        if (it == best.end()) {
            best.emplace(row.v, row);
            return;
        }
        auto& cur = it->second;
        const bool betterTime = forward ? row.time < cur.time : row.time > cur.time;
        if (betterTime || (row.time == cur.time && row.hops < cur.hops)) {
            cur = row;
        }
    });
    return valuesOf(best);
}

std::optional<CycleRow> temporalCycle(const TemporalGraph& g, const PathRule& rule, Seed seed,
    int32_t k) {
    std::optional<CycleRow> best;
    enumerateWalks(g, rule, seed, k, [&](const Walk& w) {
        if (w.hops() == 0 || w.last().v != seed.v) {
            return;
        }
        const CycleRow row{w.last().tau, w.hops()};
        if (!best || std::make_pair(row.returnTime, row.hops) <
                         std::make_pair(best->returnTime, best->hops)) {
            best = row;
        }
    });
    return best;
}

std::vector<SampleRow> layeredSample(const TemporalGraph& g, const PathRule& rule, Seed seed,
    const std::vector<int32_t>& fanouts, SampleOrder order) {
    std::vector<SampleRow> result;
    std::set<std::pair<int32_t, int64_t>> frontier{{seed.v, seed.tau0}};
    for (size_t layer = 0; layer < fanouts.size(); ++layer) {
        std::set<std::pair<int32_t, int64_t>> next;
        for (auto& [v, tau] : frontier) {
            const auto c = candidates(g, rule, v, tau);
            const size_t k = std::min<size_t>(fanouts[layer], c.size());
            const size_t begin = order == SampleOrder::LAST ? c.size() - k : 0;
            for (size_t i = begin; i < begin + k; ++i) {
                const auto u = TemporalGraph::to(c[i], rule.dir);
                result.push_back(SampleRow{static_cast<int32_t>(layer + 1), v, tau, u, c[i].t,
                    c[i].eid});
                next.insert({u, c[i].t});
            }
        }
        frontier = std::move(next);
    }
    return result;
}

std::vector<WalkRow> randomWalk(const TemporalGraph& g, const PathRule& rule, Seed seed, int64_t q,
    int32_t length, int64_t rngSeed) {
    std::vector<WalkRow> result;
    WalkState state{seed.v, seed.tau0};
    for (int32_t step = 1; step <= length; ++step) {
        const auto c = candidates(g, rule, state.v, state.tau);
        if (c.empty()) {
            break;
        }
        if (c.size() >= (uint64_t{1} << 32)) {
            throw std::runtime_error("candidate list too long for pick (EC-11)");
        }
        const auto key = sampleKey(rngSeed, q, step - 1, state.v, state.tau, 0);
        const auto& e = c[pick(key, static_cast<uint32_t>(c.size()))];
        state = WalkState{TemporalGraph::to(e, rule.dir), e.t};
        result.push_back(WalkRow{step, state.v, e.t, e.eid});
    }
    return result;
}

std::map<std::vector<int32_t>, double> walkDistribution(const TemporalGraph& g,
    const PathRule& rule, Seed seed, int32_t length) {
    std::map<std::vector<int32_t>, double> dist;
    std::vector<int32_t> path{seed.v};
    std::function<void(WalkState, double)> go = [&](WalkState s, double p) {
        const auto c = candidates(g, rule, s.v, s.tau);
        if (static_cast<int32_t>(path.size()) == length + 1 || c.empty()) {
            dist[path] += p;
            return;
        }
        for (auto& e : c) {
            const auto u = TemporalGraph::to(e, rule.dir);
            path.push_back(u);
            go(WalkState{u, e.t}, p / static_cast<double>(c.size()));
            path.pop_back();
        }
    };
    go(WalkState{seed.v, seed.tau0}, 1.0);
    return dist;
}

std::vector<SeriesRow> reachSeries(const TemporalGraph& g, PathDirection dir, bool strict,
    int32_t v, const std::vector<int64_t>& times, int64_t window) {
    std::vector<SeriesRow> result;
    for (size_t q = 0; q < times.size(); ++q) {
        const PathRule rule{TimeRule::DEADLINE, strict, saturatingAdd(times[q], window), dir};
        int64_t count = 0;
        for (auto& row : bestArrival(g, rule, Seed{v, times[q]}, -1)) {
            count += row.v != v;
        }
        if (count > 0) {
            result.push_back(SeriesRow{static_cast<int32_t>(q), count});
        }
    }
    return result;
}

CountResult countPaths(const TemporalGraph& g, const PathRule& rule, Seed seed, int32_t k) {
    if (k < 0) {
        throw std::invalid_argument("path counting needs a hop bound (rule L4)");
    }
    std::map<int32_t, CountRow> counts;
    bool saturated = false;
    enumerateWalks(g, rule, seed, k, [&](const Walk& w) {
        if (w.hops() == 0) {
            return;
        }
        auto& row = counts.try_emplace(w.last().v, CountRow{w.last().v, 0}).first->second;
        if (row.count == INT64_MAX) {
            saturated = true;
        } else {
            row.count++;
        }
    });
    return CountResult{valuesOf(counts), saturated};
}

std::vector<TriangleRow> temporalTriangles(const TemporalGraph& g, int32_t a, int64_t tau0,
    int64_t delta) {
    std::vector<TriangleRow> result;
    for (auto& e1 : g.segment(a, PathDirection::OUT)) {
        if (e1.t <= tau0) {
            continue;
        }
        const int64_t limit = saturatingAdd(e1.t, delta);
        for (auto& e2 : g.segment(e1.dst, PathDirection::OUT)) {
            if (e2.t <= e1.t || e2.t > limit) {
                continue;
            }
            for (auto& e3 : g.segment(e2.dst, PathDirection::OUT)) {
                if (e3.dst != a || e3.t <= e2.t || e3.t > limit) {
                    continue;
                }
                result.push_back(
                    TriangleRow{e1.dst, e2.dst, e1.t, e2.t, e3.t, e1.eid, e2.eid, e3.eid});
            }
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

std::vector<NeighborRow> asofNeighbors(const TemporalGraph& g, PathDirection dir, Seed seed,
    int64_t window) {
    const PathRule rule{TimeRule::BWD_WINDOW, true, window, dir};
    std::vector<NeighborRow> result;
    for (auto& e : candidates(g, rule, seed.v, seed.tau0)) {
        result.push_back(NeighborRow{TemporalGraph::to(e, dir), e.t, e.eid});
    }
    std::sort(result.begin(), result.end());
    return result;
}

namespace {

// Arrival a is better than b: earlier for forward rules, later for backward rules.
bool betterArrival(bool forward, int64_t a, int64_t b) {
    return forward ? a < b : a > b;
}

} // namespace

std::vector<FastestRow> fastestPaths(const TemporalGraph& g, const PathRule& rule, Seed seed) {
    const bool forward = isForwardRule(rule.rule);
    std::map<int32_t, FastestRow> best;
    // Loops may only be cut after the first edge: a walk that comes back to the seed state (a
    // non-strict rule with an edge at tau0) is a non-empty walk whose first edge must stay. So the
    // first edge is fixed and the rest is enumerated without repeated states.
    for (auto& first : candidates(g, rule, seed.v, seed.tau0)) {
        const Seed after{TemporalGraph::to(first, rule.dir), first.t};
        enumerateWalks(g, rule, after, -1, [&](const Walk& w) {
        const int64_t departure = first.t;
        const int64_t arrival = w.last().tau;
        const int64_t duration =
            forward ? saturatingSub(arrival, departure) : saturatingSub(departure, arrival);
        const FastestRow row{w.last().v, duration, departure, arrival, w.hops() + 1};
        auto it = best.find(row.v);
        if (it == best.end()) {
            best.emplace(row.v, row);
            return;
        }
        const auto& cur = it->second;
        if (row.duration != cur.duration ? row.duration < cur.duration :
            row.arrival != cur.arrival   ? betterArrival(forward, row.arrival, cur.arrival) :
                                           row.hops < cur.hops) {
            it->second = row;
        }
        });
    }
    return valuesOf(best);
}

std::vector<FewestHopsRow> fewestHopPaths(const TemporalGraph& g, const PathRule& rule,
    Seed seed) {
    const bool forward = isForwardRule(rule.rule);
    std::map<int32_t, FewestHopsRow> best;
    enumerateWalks(g, rule, seed, -1, [&](const Walk& w) {
        const FewestHopsRow row{w.last().v, w.hops(), w.last().tau};
        auto it = best.find(row.v);
        if (it == best.end() || row.hops < it->second.hops ||
            (row.hops == it->second.hops && betterArrival(forward, row.arrival, it->second.arrival))) {
            best[row.v] = row;
        }
    });
    return valuesOf(best);
}

std::vector<CheapestRow> cheapestPaths(const TemporalGraph& g, const PathRule& rule, Seed seed) {
    const bool forward = isForwardRule(rule.rule);
    std::map<int32_t, CheapestRow> best;
    enumerateWalks(g, rule, seed, -1, [&](const Walk& w) {
        double cost = 0;
        for (auto& e : w.edges) {
            if (e.w < 0) {
                throw std::invalid_argument("cheapest temporal path needs non-negative weights");
            }
            cost += e.w;
        }
        const CheapestRow row{w.last().v, cost, w.last().tau, w.hops()};
        auto it = best.find(row.v);
        if (it == best.end()) {
            best.emplace(row.v, row);
            return;
        }
        const auto& cur = it->second;
        if (row.cost != cur.cost       ? row.cost < cur.cost :
            row.arrival != cur.arrival ? betterArrival(forward, row.arrival, cur.arrival) :
                                         row.hops < cur.hops) {
            it->second = row;
        }
    });
    return valuesOf(best);
}

std::vector<ArrivalRow> intervalEarliestArrival(int32_t numVertices,
    const std::vector<IntervalEdge>& edges, Seed seed) {
    std::map<int32_t, ArrivalRow> best;
    std::set<std::pair<int32_t, int64_t>> onPath;
    std::function<void(WalkState, int32_t)> go = [&](WalkState s, int32_t hops) {
        auto it = best.find(s.v);
        if (it == best.end() || std::make_pair(s.tau, hops) <
                                    std::make_pair(it->second.time, it->second.hops)) {
            best[s.v] = ArrivalRow{s.v, s.tau, hops};
        }
        for (auto& e : edges) {
            if (e.src != s.v || e.src >= numVertices || e.dst >= numVertices) {
                continue;
            }
            const int64_t departure = std::max(s.tau, e.start);
            if (departure >= e.end) {
                continue;
            }
            const WalkState next{e.dst, saturatingAdd(departure, e.duration)};
            if (onPath.contains({next.v, next.tau})) {
                continue;
            }
            onPath.insert({next.v, next.tau});
            go(next, hops + 1);
            onPath.erase({next.v, next.tau});
        }
    };
    onPath.insert({seed.v, seed.tau0});
    go(WalkState{seed.v, seed.tau0}, 0);
    return valuesOf(best);
}

} // namespace creekdb::temporal::reference
