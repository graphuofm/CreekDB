#include "pareto_reference.h"

#include <algorithm>
#include <map>
#include <tuple>

namespace creekdb::temporal::reference {

namespace {

struct State {
    int32_t v;
    double x;      // smaller is better
    int64_t tau;   // arrival
    int32_t hops;
    int64_t dep;   // first edge time (fastest)
    double cost;   // cheapest
};

class Pruned {
public:
    enum class Kind { FASTEST, FEWEST, CHEAPEST };

    Pruned(const TemporalGraph& g, const PathRule& rule, Kind kind)
        : g{g}, rule{rule}, kind{kind}, forward{isForwardRule(rule.rule)} {
        for (int32_t v = 0; v < g.numVertices; ++v) {
            segments.push_back(g.segment(v, rule.dir));
        }
    }

    std::vector<State> run(Seed seed) {
        std::vector<State> level;
        if (kind == Kind::FASTEST) {
            const State s{seed.v, 0, seed.tau0, 0, 0, 0};
            for (auto& n : expand(s)) {
                n.dep = n.tau;
                n.x = forward ? -static_cast<double>(n.dep) : static_cast<double>(n.dep);
                level.push_back(n);
            }
        } else {
            level.push_back(State{seed.v, 0, seed.tau0, 0, 0, 0});
        }
        std::vector<State> history;
        auto delta = insert(level);
        while (!delta.empty()) {
            history.insert(history.end(), delta.begin(), delta.end());
            std::vector<State> next;
            for (auto& s : delta) {
                for (auto& n : expand(s)) {
                    next.push_back(n);
                }
            }
            delta = insert(next);
        }
        return history;
    }

    bool betterArrival(int64_t a, int64_t b) const { return forward ? a < b : a > b; }

private:
    // y: smaller is better.
    double y(const State& s) const {
        return forward ? static_cast<double>(s.tau) : -static_cast<double>(s.tau);
    }

    std::vector<State> expand(const State& s) const {
        std::vector<State> out;
        for (auto& e : segments[s.v]) {
            if (!rule.accepts(s.tau, e.t)) {
                continue;
            }
            State n = s;
            n.v = TemporalGraph::to(e, rule.dir);
            n.tau = e.t;
            n.hops = s.hops + 1;
            if (kind == Kind::CHEAPEST) {
                n.cost = s.cost + e.w;
                n.x = n.cost;
            }
            out.push_back(n);
        }
        return out;
    }

    // Inserts the states that no known state at their vertex weakly dominates; returns them.
    std::vector<State> insert(std::vector<State> states) {
        std::stable_sort(states.begin(), states.end(), [&](const State& a, const State& b) {
            return std::make_tuple(a.v, a.x, y(a)) < std::make_tuple(b.v, b.x, y(b));
        });
        std::vector<State> kept;
        for (auto& s : states) {
            auto& set = pareto[s.v];
            bool dominated = false;
            for (auto& p : set) {
                dominated = dominated || (p.x <= s.x && y(p) <= y(s));
            }
            if (dominated) {
                continue;
            }
            std::erase_if(set, [&](const State& p) { return s.x <= p.x && y(s) <= y(p); });
            set.push_back(s);
            kept.push_back(s);
        }
        return kept;
    }

    const TemporalGraph& g;
    const PathRule& rule;
    Kind kind;
    bool forward;
    std::vector<std::vector<TemporalEdge>> segments;
    std::map<int32_t, std::vector<State>> pareto;
};

} // namespace

std::vector<FastestRow> fastestPruned(const TemporalGraph& g, const PathRule& rule, Seed seed) {
    Pruned p(g, rule, Pruned::Kind::FASTEST);
    const bool forward = isForwardRule(rule.rule);
    std::map<int32_t, FastestRow> best;
    for (auto& s : p.run(seed)) {
        const int64_t d = forward ? saturatingSub(s.tau, s.dep) : saturatingSub(s.dep, s.tau);
        const FastestRow row{s.v, d, s.dep, s.tau, s.hops};
        auto it = best.find(s.v);
        if (it == best.end()) {
            best.emplace(s.v, row);
            continue;
        }
        auto& cur = it->second;
        if (row.duration != cur.duration ? row.duration < cur.duration :
            row.arrival != cur.arrival   ? p.betterArrival(row.arrival, cur.arrival) :
                                           row.hops < cur.hops) {
            cur = row;
        }
    }
    std::vector<FastestRow> out;
    for (auto& [_, r] : best) {
        out.push_back(r);
    }
    return out;
}

std::vector<FewestHopsRow> fewestHopsPruned(const TemporalGraph& g, const PathRule& rule,
    Seed seed) {
    Pruned p(g, rule, Pruned::Kind::FEWEST);
    std::map<int32_t, FewestHopsRow> best;
    for (auto& s : p.run(seed)) {
        auto it = best.find(s.v);
        if (it == best.end() || s.hops < it->second.hops ||
            (s.hops == it->second.hops && p.betterArrival(s.tau, it->second.arrival))) {
            best[s.v] = FewestHopsRow{s.v, s.hops, s.tau};
        }
    }
    std::vector<FewestHopsRow> out;
    for (auto& [_, r] : best) {
        out.push_back(r);
    }
    return out;
}

std::vector<CheapestRow> cheapestPruned(const TemporalGraph& g, const PathRule& rule, Seed seed) {
    Pruned p(g, rule, Pruned::Kind::CHEAPEST);
    std::map<int32_t, CheapestRow> best;
    for (auto& s : p.run(seed)) {
        const CheapestRow row{s.v, s.cost, s.tau, s.hops};
        auto it = best.find(s.v);
        if (it == best.end()) {
            best.emplace(s.v, row);
            continue;
        }
        auto& cur = it->second;
        if (row.cost != cur.cost       ? row.cost < cur.cost :
            row.arrival != cur.arrival ? p.betterArrival(row.arrival, cur.arrival) :
                                         row.hops < cur.hops) {
            cur = row;
        }
    }
    std::vector<CheapestRow> out;
    for (auto& [_, r] : best) {
        out.push_back(r);
    }
    return out;
}

} // namespace creekdb::temporal::reference
