#include "planner/join_order.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "planner/cost_model.h"

namespace creekdb::planner {

double scanLogicalCost(const JoinNodeInfo& node) {
    if (node.indexLookup) {
        return 1;
    }
    // Reading the table, then what is left of it.
    return (node.hasPredicate ? 0.25 * node.rows : 0) + node.rows * node.selectivity;
}

double extendLogicalCost(double outputBeforeFilter) {
    return outputBeforeFilter;
}

double hashJoinLogicalCost(double probeRows, double buildRows, double outputRows) {
    return 2 * buildRows + probeRows + outputRows;
}

double lookupLogicalCost(double inputRows, double outputRows) {
    return 1.5 * inputRows + outputRows;
}

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

// The steps of all subplans, and the operations both enumerators do on them.
struct PlanTable {
    std::vector<JoinStep> arena;
    struct Entry {
        double cost = INF;
        int step = -1;
    };
    size_t keep;

    explicit PlanTable(size_t keepPerSubset) : keep(keepPerSubset) {}

    void add(std::vector<Entry>& slot, JoinStep step) {
        if (slot.size() >= keep && step.cost >= slot.back().cost) {
            return;
        }
        arena.push_back(step);
        Entry e{step.cost, static_cast<int>(arena.size()) - 1};
        slot.insert(std::upper_bound(slot.begin(), slot.end(), e,
                        [](const Entry& a, const Entry& b) { return a.cost < b.cost; }),
            e);
        if (slot.size() > keep) {
            slot.pop_back();
        }
    }

    // Copies the steps a plan needs, in an order where children come first.
    JoinPlan extract(int root) const {
        JoinPlan plan;
        std::vector<int> map(arena.size(), -1);
        auto copy = [&](auto&& self, int i) -> int {
            if (map[static_cast<size_t>(i)] >= 0) {
                return map[static_cast<size_t>(i)];
            }
            auto step = arena[static_cast<size_t>(i)];
            if (step.left >= 0) {
                step.left = self(self, step.left);
            }
            if (step.right >= 0) {
                step.right = self(self, step.right);
            }
            plan.steps.push_back(step);
            return map[static_cast<size_t>(i)] = static_cast<int>(plan.steps.size()) - 1;
        };
        plan.root = copy(copy, root);
        plan.cost = plan.steps[static_cast<size_t>(plan.root)].cost;
        return plan;
    }
};

// Property equalities: subsets of nodes, since an equality does not extend from a node the way a rel
// does. A subplan is a scan, an index lookup on a smaller subplan, or a hash join of two subplans that
// an equality connects; cross products are never considered, the caller gives connected graphs.
struct EqualityEnumerator : PlanTable {
    const JoinGraph& g;
    const size_t n;
    std::vector<std::vector<double>> selectivity; // per pair of nodes, 1 without an equality
    std::vector<uint64_t> neighbors;
    std::vector<uint64_t> keyedFrom; // nodes from whose columns this node's primary key can be searched
    std::vector<double> rows;        // per subset of nodes; does not depend on the plan
    std::vector<std::vector<Entry>> best;

    EqualityEnumerator(const JoinGraph& graph, size_t keepPerSubset)
        : PlanTable(keepPerSubset), g(graph), n(graph.nodes.size()),
          selectivity(n, std::vector<double>(n, 1.0)), neighbors(n, 0), keyedFrom(n, 0),
          rows(size_t{1} << n, 1.0), best(size_t{1} << n) {
        for (const auto& e : g.equalities) {
            const auto l = static_cast<size_t>(e.left), r = static_cast<size_t>(e.right);
            selectivity[l][r] = selectivity[r][l] = e.selectivity;
            neighbors[l] |= uint64_t{1} << r;
            neighbors[r] |= uint64_t{1} << l;
            if (e.leftIsKey && !g.nodes[l].bound) {
                keyedFrom[l] |= uint64_t{1} << r;
            }
            if (e.rightIsKey && !g.nodes[r].bound) {
                keyedFrom[r] |= uint64_t{1} << l;
            }
        }
        for (size_t m = 1; m < rows.size(); m++) {
            const auto low = static_cast<size_t>(__builtin_ctzll(m));
            const size_t rest = m & (m - 1);
            double r = rows[rest] * scanRows(low);
            for (size_t o = 0; o < n; o++) {
                if (rest & (size_t{1} << o)) {
                    r *= selectivity[low][o];
                }
            }
            rows[m] = r;
        }
    }

    double scanRows(size_t i) const {
        const auto& node = g.nodes[i];
        return node.indexLookup ? 1 : std::max(node.rows, 1.0) * node.selectivity;
    }

    uint64_t neighborsOf(size_t mask) const {
        uint64_t out = 0;
        for (size_t i = 0; i < n; i++) {
            if (mask & (size_t{1} << i)) {
                out |= neighbors[i];
            }
        }
        return out;
    }

    void run() {
        for (size_t i = 0; i < n; i++) {
            JoinStep step;
            step.kind = JoinStep::Kind::SCAN;
            step.node = static_cast<int>(i);
            step.rows = rows[size_t{1} << i];
            step.cost = g.nodes[i].bound ? 0 : scanLogicalCost(g.nodes[i]);
            add(best[size_t{1} << i], step);
        }
        for (size_t mask = 1; mask < best.size(); mask++) {
            if (__builtin_popcountll(mask) < 2) {
                continue;
            }
            for (size_t a = (mask - 1) & mask; a; a = (a - 1) & mask) {
                const size_t b = mask ^ a;
                // Each unordered pair once: the smaller side builds, whichever it is.
                if (a < b || best[a].empty() || best[b].empty() || !(neighborsOf(a) & b)) {
                    continue;
                }
                for (const auto& x : best[a]) {
                    for (const auto& y : best[b]) {
                        const bool xProbes = arena[static_cast<size_t>(x.step)].rows >= arena[static_cast<size_t>(y.step)].rows;
                        const auto& probe = xProbes ? x : y;
                        const auto& build = xProbes ? y : x;
                        JoinStep step;
                        step.kind = JoinStep::Kind::HASH_JOIN;
                        step.left = probe.step;
                        step.right = build.step;
                        step.rows = rows[mask];
                        step.cost = x.cost + y.cost +
                                    hashJoinLogicalCost(arena[static_cast<size_t>(probe.step)].rows,
                                        arena[static_cast<size_t>(build.step)].rows, rows[mask]);
                        add(best[mask], step);
                    }
                }
            }
            for (size_t i = 0; i < n; i++) {
                const size_t bit = size_t{1} << i;
                const size_t rest = mask ^ bit;
                if (!(mask & bit) || !rest || !(keyedFrom[i] & rest)) {
                    continue;
                }
                for (const auto& from : best[rest]) {
                    JoinStep step;
                    step.kind = JoinStep::Kind::LOOKUP;
                    step.node = static_cast<int>(i);
                    step.left = from.step;
                    step.rows = rows[mask];
                    step.cost = from.cost + lookupLogicalCost(arena[static_cast<size_t>(from.step)].rows, rows[mask]);
                    add(best[mask], step);
                }
            }
        }
    }
};

struct Enumerator : PlanTable {
    const JoinGraph& g;
    const size_t k;
    std::vector<uint64_t> nodesOfMask;  // bit set of nodes covered by each rel mask
    // Best plans per rel mask: without the input, and including it. Few per mask keep the table
    // small; they give the GPU cost different shapes to choose from.
    std::vector<std::vector<Entry>> free_, withInput_;
    uint64_t boundNodes = 0;

    Enumerator(const JoinGraph& graph, size_t keepPerMask) : PlanTable(keepPerMask), g(graph), k(graph.rels.size()) {
        nodesOfMask.resize(size_t{1} << k);
        for (size_t m = 1; m < nodesOfMask.size(); m++) {
            auto low = static_cast<size_t>(__builtin_ctzll(m));
            nodesOfMask[m] = nodesOfMask[m & (m - 1)] | (uint64_t{1} << g.rels[low].left) |
                             (uint64_t{1} << g.rels[low].right);
        }
        for (size_t n = 0; n < g.nodes.size(); n++) {
            if (g.nodes[n].bound) {
                boundNodes |= uint64_t{1} << n;
            }
        }
        free_.resize(size_t{1} << k);
        withInput_.resize(size_t{1} << k);
    }

    double tableRows(int n) const { return std::max(1.0, g.nodes[static_cast<size_t>(n)].rows); }

    // Rows of the join of these rels; does not depend on the plan.
    double cardinality(size_t mask, bool input) const {
        double rows = input ? std::max(g.inputRows, 0.0) : 1;
        const uint64_t nodes = nodesOfMask[mask] | (input ? boundNodes : 0);
        for (size_t n = 0; n < g.nodes.size(); n++) {
            if (!(nodes & (uint64_t{1} << n)) || (input && (boundNodes & (uint64_t{1} << n)))) {
                continue;
            }
            const auto& node = g.nodes[n];
            rows *= node.indexLookup ? 1 : std::max(node.rows, 1.0) * node.selectivity;
        }
        for (size_t r = 0; r < k; r++) {
            if (mask & (size_t{1} << r)) {
                const auto& rel = g.rels[r];
                // E / (|left| |right|), per pair of end rows.
                rows *= rel.degreeFromLeft * rel.selectivity / tableRows(rel.right);
            }
        }
        return rows;
    }

    double scanRows(int n) const {
        const auto& node = g.nodes[static_cast<size_t>(n)];
        return node.indexLookup ? 1 : std::max(node.rows, 1.0) * node.selectivity;
    }

    void extendInto(std::vector<Entry>& slot, const Entry& from, size_t fromMask, size_t rel, bool input) {
        const size_t mask = fromMask | (size_t{1} << rel);
        const auto& r = g.rels[rel];
        const uint64_t have = nodesOfMask[fromMask] | (input ? boundNodes : 0);
        const double before = arena[static_cast<size_t>(from.step)].rows;
        const double rows = cardinality(mask, input);
        for (bool fromLeft : {true, false}) {
            const int src = fromLeft ? r.left : r.right;
            if (!(have & (uint64_t{1} << src)) || (!fromLeft && r.oneWay)) {
                continue;
            }
            const int dst = fromLeft ? r.right : r.left;
            const bool closes = (have >> dst) & 1;
            const double raw = closes && r.intersect ? rows : before * (fromLeft ? r.degreeFromLeft : r.degreeFromRight);
            JoinStep step;
            step.kind = JoinStep::Kind::EXTEND;
            step.rel = static_cast<int>(rel);
            step.fromLeft = fromLeft;
            step.left = from.step;
            step.rows = rows;
            step.cost = from.cost + extendLogicalCost(raw);
            add(slot, step);
        }
    }

    void joinInto(std::vector<Entry>& slot, const Entry& a, const Entry& b, size_t mask, bool input) {
        const double probe = arena[static_cast<size_t>(a.step)].rows;
        const double build = arena[static_cast<size_t>(b.step)].rows;
        const double rows = cardinality(mask, input);
        JoinStep step;
        step.kind = JoinStep::Kind::HASH_JOIN;
        step.left = a.step;
        step.right = b.step;
        step.rows = rows;
        step.cost = a.cost + b.cost + hashJoinLogicalCost(probe, build, rows);
        add(slot, step);
    }

    void run() {
        // Start points of the plans without the input: scans of the rels' end nodes.
        std::vector<Entry> scans(g.nodes.size());
        std::vector<int> starts;
        for (size_t r = 0; r < k; r++) {
            for (int n : {g.rels[r].left, g.rels[r].right}) {
                if (std::find(starts.begin(), starts.end(), n) == starts.end()) {
                    starts.push_back(n);
                }
            }
        }
        for (int n : starts) {
            if (g.nodes[static_cast<size_t>(n)].bound) {
                continue;
            }
            JoinStep step;
            step.kind = JoinStep::Kind::SCAN;
            step.node = n;
            step.rows = scanRows(n);
            step.cost = scanLogicalCost(g.nodes[static_cast<size_t>(n)]);
            arena.push_back(step);
            scans[static_cast<size_t>(n)] = Entry{step.cost, static_cast<int>(arena.size()) - 1};
        }
        // Single rels from a scan.
        for (size_t r = 0; r < k; r++) {
            const size_t mask = size_t{1} << r;
            const auto& rel = g.rels[r];
            for (bool fromLeft : {true, false}) {
                const int src = fromLeft ? rel.left : rel.right;
                const auto& scan = scans[static_cast<size_t>(src)];
                if (scan.step < 0 || (!fromLeft && rel.oneWay)) {
                    continue;
                }
                const double raw = arena[static_cast<size_t>(scan.step)].rows *
                                   (fromLeft ? rel.degreeFromLeft : rel.degreeFromRight);
                JoinStep step;
                step.kind = JoinStep::Kind::EXTEND;
                step.rel = static_cast<int>(r);
                step.fromLeft = fromLeft;
                step.left = scan.step;
                step.rows = cardinality(mask, false);
                step.cost = scan.cost + extendLogicalCost(raw);
                add(free_[mask], step);
            }
        }
        if (g.inputRows >= 0) {
            JoinStep step;
            step.kind = JoinStep::Kind::INPUT;
            step.rows = g.inputRows;
            step.cost = g.inputRows;
            add(withInput_[0], step);
        }
        // Subsets by increasing mask: every subset of a mask is smaller than it.
        const size_t full = (size_t{1} << k) - 1;
        for (size_t mask = 1; mask <= full; mask++) {
            for (size_t r = 0; r < k; r++) {
                const size_t bit = size_t{1} << r;
                if (!(mask & bit)) {
                    continue;
                }
                const size_t rest = mask ^ bit;
                if (rest) {
                    for (const auto& e : free_[rest]) {
                        extendInto(free_[mask], e, rest, r, false);
                    }
                }
                for (const auto& e : withInput_[rest]) {
                    extendInto(withInput_[mask], e, rest, r, true);
                }
            }
            // Two subplans over disjoint rels that share nodes (the right one builds). Plans
            // with the input only ever probe.
            for (size_t a = (mask - 1) & mask; a; a = (a - 1) & mask) {
                const size_t b = mask ^ a;
                if (!b) {
                    continue;
                }
                if (nodesOfMask[a] & nodesOfMask[b]) {
                    if (a > b) { // each unordered pair once for both build sides below
                        for (const auto& x : free_[a]) {
                            for (const auto& y : free_[b]) {
                                joinInto(free_[mask], x, y, mask, false);
                                joinInto(free_[mask], y, x, mask, false);
                            }
                        }
                    }
                }
                if ((nodesOfMask[a] | boundNodes) & nodesOfMask[b]) {
                    for (const auto& x : withInput_[a]) {
                        for (const auto& y : free_[b]) {
                            joinInto(withInput_[mask], x, y, mask, true);
                        }
                    }
                }
            }
            // From the input to a rel subset through a shared bound node, with a = 0.
            if (g.inputRows >= 0 && (boundNodes & nodesOfMask[mask])) {
                for (const auto& x : withInput_[0]) {
                    for (const auto& y : free_[mask]) {
                        joinInto(withInput_[mask], x, y, mask, true);
                    }
                }
            }
        }
    }
};

} // namespace

std::vector<JoinPlan> enumerateJoinPlans(const JoinGraph& graph, size_t maxPlans) {
    std::vector<JoinPlan> out;
    if (graph.rels.empty() && !graph.equalities.empty()) {
        if (graph.nodes.size() > MAX_DP_RELS) {
            return out;
        }
        EqualityEnumerator e(graph, graph.nodes.size() <= 8 ? std::max<size_t>(maxPlans, 1) : 1);
        e.run();
        for (const auto& entry : e.best.back()) {
            if (out.size() >= maxPlans) {
                break;
            }
            auto plan = e.extract(entry.step);
            plan.gpuMs = joinGpuMs(graph, plan);
            out.push_back(std::move(plan));
        }
        return out;
    }
    const size_t k = graph.rels.size();
    if (k == 0 || k > MAX_DP_RELS || graph.nodes.size() > 60) {
        return out;
    }
    // A few plans per subset on small patterns (one above 8 rels: 3^k grows fast).
    Enumerator e(graph, k <= 8 ? std::max<size_t>(maxPlans, 1) : 1);
    e.run();
    const size_t full = (size_t{1} << k) - 1;
    const auto& best = graph.inputRows >= 0 ? e.withInput_[full] : e.free_[full];
    for (const auto& entry : best) {
        if (out.size() >= maxPlans) {
            break;
        }
        auto plan = e.extract(entry.step);
        plan.gpuMs = joinGpuMs(graph, plan);
        out.push_back(std::move(plan));
    }
    return out;
}

double joinGpuMs(const JoinGraph& g, const JoinPlan& plan) {
    // Bytes per row of a step's output: an id column per bound node.
    std::vector<uint64_t> nodes(plan.steps.size(), 0);
    double total = 0;
    auto bits = [](uint64_t x) { return static_cast<double>(__builtin_popcountll(x)); };
    for (size_t i = 0; i < plan.steps.size(); i++) {
        const auto& s = plan.steps[i];
        if (s.kind == JoinStep::Kind::INPUT) {
            for (size_t n = 0; n < g.nodes.size(); n++) {
                if (g.nodes[n].bound) {
                    nodes[i] |= uint64_t{1} << n;
                }
            }
        } else if (s.kind == JoinStep::Kind::SCAN) {
            const auto& n = g.nodes[static_cast<size_t>(s.node)];
            nodes[i] = uint64_t{1} << s.node;
            if (n.bound) {
                continue; // a subplan that already exists
            }
            if (n.indexLookup) {
                total += operatorMs("PrimaryKeyLookup", 16, 2, n.coldBytes);
            } else {
                // The predicate columns of every row, then the survivors.
                total += operatorMs("ScanTable", n.rows * (8 + n.width), n.hasPredicate ? 2 : 1, n.coldBytes);
                if (n.hasPredicate) {
                    total += operatorMs("Filter", n.rows * (8 + n.width), 2, 0);
                }
            }
        } else if (s.kind == JoinStep::Kind::EXTEND) {
            const auto& rel = g.rels[static_cast<size_t>(s.rel)];
            const auto left = static_cast<size_t>(s.left);
            const double in = plan.steps[left].rows;
            const int dst = s.fromLeft ? rel.right : rel.left;
            const bool closes = (nodes[left] >> dst) & 1;
            const double raw = closes && rel.intersect ? s.rows : in * (s.fromLeft ? rel.degreeFromLeft : rel.degreeFromRight);
            nodes[i] = nodes[left] | (uint64_t{1} << dst);
            const double width = 8 * (bits(nodes[i]) + (closes ? 1 : 0));
            total += operatorMs("Extend", in * 8 + raw * width, 3, 0);
            double survivors = raw;
            if (rel.width > 0) {
                total += operatorMs("GatherProperties", survivors * (8 + rel.width), 2, 0);
                total += operatorMs("Filter", survivors * (width + rel.width), 2, 0);
                survivors *= rel.selectivity;
            }
            if (closes) {
                total += operatorMs("Filter", survivors * width, 2, 0);
            } else if (g.nodes[static_cast<size_t>(dst)].hasPredicate) {
                // Filter on the destination's own columns: a gather of those rows, which loads
                // only the segments they touch.
                const auto& d = g.nodes[static_cast<size_t>(dst)];
                const double touched = 1 - std::pow(1 - 1 / std::max(d.segments, 1.0), survivors);
                total += operatorMs("GatherProperties", survivors * (8 + d.width), 2, d.coldBytes * touched);
                total += operatorMs("Filter", survivors * (width + d.width), 2, 0);
            }
        } else if (s.kind == JoinStep::Kind::LOOKUP) {
            const auto left = static_cast<size_t>(s.left);
            const auto& n = g.nodes[static_cast<size_t>(s.node)];
            const double in = plan.steps[left].rows;
            nodes[i] = nodes[left] | (uint64_t{1} << s.node);
            total += operatorMs("PrimaryKeyLookup", in * 16, 2, 0);
            if (n.hasPredicate) {
                // As for the destination of an extend: the rows' segments, then the filter.
                const double touched = 1 - std::pow(1 - 1 / std::max(n.segments, 1.0), in);
                total += operatorMs("GatherProperties", in * (8 + n.width), 2, n.coldBytes * touched);
                total += operatorMs("Filter", in * (8 * bits(nodes[i]) + n.width), 2, 0);
            }
        } else {
            const auto probe = static_cast<size_t>(s.left), build = static_cast<size_t>(s.right);
            nodes[i] = nodes[probe] | nodes[build];
            const double buildBytes = plan.steps[build].rows * 8 * bits(nodes[build]);
            total += operatorMs("HashJoin", buildBytes + plan.steps[probe].rows * 8 + s.rows * 8 * bits(nodes[i]), 5, 0);
        }
    }
    return total;
}

} // namespace creekdb::planner
