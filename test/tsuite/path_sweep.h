#pragma once

// A temporal graph behind creekdb::Connection, and every temporal path query on it compared with R1
// (guide/06 O4). Used by TS-T01, TS-T02, TS-T03, TS-T04 and TS-V04.
//
// The primary keys are not the vertex numbers (key = 3 * v + 7), so a key / offset confusion shows.
// The insertion order is the vertex order, because the random numbers of QY-05 and QY-06 are keyed by
// the dense vertex number (guide/01 §9), which is the offset in the node table.

#include <map>
#include <optional>
#include <set>

#include "reference/frontier_reference.h"
#include "reference/pareto_reference.h"
#include "reference/r1.h"
#include "temporal/queries.h"
#include "tsuite_util.h"

namespace creekdb::tsuite {

namespace ref = creekdb::temporal::reference;
using temporal::PathDirection;
using temporal::TimeRule;

inline int64_t vertexKey(int64_t v) {
    return 3 * v + 7;
}
inline int64_t keyVertex(int64_t k) {
    return (k - 7) / 3;
}

inline const char* modeName(TimeRule r) {
    switch (r) {
    case TimeRule::FWD:
        return "FWD";
    case TimeRule::DEADLINE:
        return "DEADLINE";
    case TimeRule::WAIT:
        return "WAIT";
    case TimeRule::BWD:
        return "BWD";
    case TimeRule::BWD_WINDOW:
        return "BWD_WINDOW";
    }
    return "?";
}
inline const char* dirName(PathDirection d) {
    return d == PathDirection::OUT ? "OUT" : "IN";
}
inline bool isBackward(TimeRule r) {
    return r == TimeRule::BWD || r == TimeRule::BWD_WINDOW;
}

struct SeedParams {
    int32_t v = 0;
    int64_t t0 = 0;
    int64_t deadline = 0;
    int64_t delta = 0;
    int64_t window = 0;

    int64_t param(TimeRule r) const {
        return r == TimeRule::DEADLINE ? deadline : r == TimeRule::WAIT ? delta : r == TimeRule::BWD_WINDOW ? window : 0;
    }
};

inline std::string seedList(const std::vector<SeedParams>& seeds) {
    std::string s = "[";
    for (size_t i = 0; i < seeds.size(); i++) {
        const auto& p = seeds[i];
        s += std::string(i ? ", " : "") + "{v: " + std::to_string(vertexKey(p.v)) + ", t0: " + std::to_string(p.t0) +
             ", deadline: " + std::to_string(p.deadline) + ", delta: " + std::to_string(p.delta) +
             ", window: " + std::to_string(p.window) + "}";
    }
    return s + "]";
}

inline std::string graphText(const ref::TemporalGraph& g) {
    std::ostringstream os;
    os << "n=" << g.numVertices << " m=" << g.edges.size() << "\n";
    for (const auto& e : g.edges) {
        os << "  eid " << e.eid << ": " << e.src << " -> " << e.dst << " @" << e.t << " w=" << e.w << "\n";
    }
    return os.str();
}

// How a graph gets into the database.
struct LoadStyle {
    bool eventTime = false; // EVENT TIME (ts) on the table, else PROJECT_TEMPORAL_GRAPH
    int split = 0;          // > 0: the first `split` edges are loaded and queried before the rest
};

inline void loadTemporalGraph(Engine& e, const Scratch& dir, const ref::TemporalGraph& g, LoadStyle style = {},
    const std::string& node = "Account", const std::string& rel = "Transfer") {
    e.run("CREATE NODE TABLE " + node + "(id INT64, name STRING, PRIMARY KEY(id))");
    e.run("CREATE REL TABLE " + rel + "(FROM " + node + " TO " + node + ", ts INT64, eid INT64, w DOUBLE" +
          (style.eventTime ? ", EVENT TIME (ts)" : "") + ")");
    {
        std::ofstream out(dir.file(node + ".csv"));
        for (int32_t v = 0; v < g.numVertices; v++) {
            out << vertexKey(v) << ",n" << v << "\n";
        }
    }
    e.run("COPY " + node + " FROM '" + dir.file(node + ".csv") + "'");
    if (!style.eventTime) {
        e.run("CALL PROJECT_TEMPORAL_GRAPH('TG', ['" + node + "'], ['" + rel + "'], 'ts', 'w')");
    }
    const std::string graph = style.eventTime ? rel : "TG";
    auto copy = [&](size_t from, size_t to) {
        if (from >= to) {
            return;
        }
        std::ofstream(dir.file(rel + ".csv")).close();
        {
            std::ofstream out(dir.file(rel + ".csv"));
            for (size_t i = from; i < to; i++) {
                const auto& x = g.edges[i];
                out << vertexKey(x.src) << "," << vertexKey(x.dst) << "," << x.t << "," << x.eid << "," << x.w << "\n";
            }
        }
        e.run("COPY " + rel + " FROM '" + dir.file(rel + ".csv") + "'");
    };
    const size_t split = std::min<size_t>(style.split, g.edges.size());
    copy(0, split);
    if (split > 0) {
        // Forces the temporal topology of the first part; the rest is then appended to it.
        e.run("CALL T_REACH('" + graph + "', seeds := [{v: " + std::to_string(vertexKey(0)) + ", t0: 0}]) RETURN count(*)");
    }
    copy(split, g.edges.size());
}

// Collects comparison failures: each is archived with its graph, the suite fails at the end.
class Failures {
public:
    explicit Failures(std::string suite) : suite_(std::move(suite)) {}
    void add(const std::string& context, const std::string& graph, const std::string& query, const std::string& what) {
        count_++;
        const std::string text = "context: " + context + "\ngraph:\n" + graph + "query: " + query + "\n" + what + "\n";
        const auto path = archive(suite_, text);
        if (count_ <= 5) {
            ADD_FAILURE() << text << "archived: " << path;
        }
    }
    int count() const { return count_; }

private:
    std::string suite_;
    int count_ = 0;
};

class PathSweep {
public:
    PathSweep(Engine& e, const ref::TemporalGraph& g, std::string graphName, Failures& failures, std::string context)
        : e_(e), g_(g), graph_(std::move(graphName)), failures_(failures), context_(std::move(context)) {}

    int64_t compared() const { return compared_; }
    int64_t skipped() const { return skipped_; }

    void compare(const std::string& query, Rows want) {
        auto got = e_.attempt(query);
        compared_++;
        if (!got.ok) {
            failures_.add(context_, graphText(g_), query, "error: " + got.error);
            return;
        }
        if (sorted(got.rows) != sorted(want)) {
            failures_.add(context_, graphText(g_), query, rowDiff(want, got.rows));
        }
    }

    // Runs one oracle; R1 refuses when a graph has too many walks.
    template<typename F>
    void withOracle(F&& f) {
        try {
            f();
        } catch (const std::runtime_error& ex) {
            if (std::string(ex.what()).find("WALK_LIMIT") == std::string::npos) {
                throw;
            }
            skipped_++;
        }
    }

    std::string opts(TimeRule rule, PathDirection dir, bool strict) const {
        return std::string(", mode := '") + modeName(rule) + "', dir := '" + dirName(dir) + "', strict := " +
               (strict ? "true" : "false");
    }

    void khop(const std::vector<SeedParams>& s, TimeRule rule, PathDirection dir, bool strict, int32_t k) {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& a : ref::bestArrival(g_, {rule, strict, s[q].param(rule), dir}, {s[q].v, s[q].t0}, k)) {
                    want.push_back(cat(q, vertexKey(a.v), a.time, a.hops));
                }
            }
            compare("CALL T_KHOP('" + graph_ + "', seeds := " + seedList(s) + ", k := " + std::to_string(k) +
                        opts(rule, dir, strict) + ") RETURN q, node.id, arrival, hops",
                want);
        });
    }

    void reach(const std::vector<SeedParams>& s, TimeRule rule, PathDirection dir, bool strict,
        const std::string& fn = "T_REACH") {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& a : ref::bestArrival(g_, {rule, strict, s[q].param(rule), dir}, {s[q].v, s[q].t0}, -1)) {
                    want.push_back(cat(q, vertexKey(a.v), a.time, a.hops));
                }
            }
            compare("CALL " + fn + "('" + graph_ + "', seeds := " + seedList(s) + opts(rule, dir, strict) +
                        ") RETURN q, node.id, arrival, hops",
                want);
        });
    }

    // QY-03 under its own name: mode defaults to WAIT.
    void reachWait(const std::vector<SeedParams>& s, PathDirection dir, bool strict) {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& a : ref::bestArrival(g_, {TimeRule::WAIT, strict, s[q].delta, dir}, {s[q].v, s[q].t0}, -1)) {
                    want.push_back(cat(q, vertexKey(a.v), a.time, a.hops));
                }
            }
            compare("CALL T_REACH_WAIT('" + graph_ + "', seeds := " + seedList(s) + ", dir := '" + dirName(dir) +
                        "', strict := " + (strict ? "true" : "false") + ") RETURN q, node.id, arrival, hops",
                want);
        });
    }

    void cycle(const std::vector<SeedParams>& s, int32_t k, bool strict) {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                if (auto c = ref::temporalCycle(g_, {TimeRule::DEADLINE, strict, s[q].deadline, PathDirection::OUT},
                        {s[q].v, s[q].t0}, k)) {
                    want.push_back(cat(q, c->returnTime, c->hops));
                }
            }
            compare("CALL T_CYCLE('" + graph_ + "', seeds := " + seedList(s) + ", k := " + std::to_string(k) +
                        ", strict := " + (strict ? "true" : "false") + ") RETURN q, return_time, hops",
                want);
        });
    }

    void sample(const std::vector<SeedParams>& s, const std::vector<int32_t>& fanouts, PathDirection dir, bool strict,
        ref::SampleOrder order) {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& r : ref::layeredSample(g_, {TimeRule::BWD, strict, 0, dir}, {s[q].v, s[q].t0}, fanouts, order)) {
                    want.push_back(cat(q, r.layer, vertexKey(r.v), r.tau, vertexKey(r.u), r.t, r.eid));
                }
            }
            compare("CALL T_SAMPLE_RECENT('" + graph_ + "', seeds := " + seedList(s) + ", fanouts := " + intList(fanouts) +
                        ", policy := '" + (order == ref::SampleOrder::LAST ? "LAST" : "FIRST") + "', dir := '" + dirName(dir) +
                        "', strict := " + (strict ? "true" : "false") +
                        ") RETURN q, layer, node.id, tau, nbr.id, t, rel.eid",
                want);
        });
    }

    // The random policies against the CPU reference of the frontier algebra (bit for bit, guide/01 §6).
    void sampleRandom(const std::vector<SeedParams>& s, const std::vector<int32_t>& fanouts, PathDirection dir,
        bool strict, temporal::Policy policy, int64_t rngSeed) {
        temporal::SeedTable table;
        for (const auto& p : s) {
            table.add(p.v, p.t0);
        }
        table.setParamAll("rng_seed", rngSeed);
        auto rows = ref::runReference(temporal::planSampleRecent(fanouts, dir, TimeRule::BWD, strict, policy),
            ref::SegmentIndex(g_), table);
        Rows want;
        for (const auto& r : rows) {
            want.push_back(cat(r.q, r.hop, vertexKey(r.pv), r.ptau, vertexKey(r.v), r.tau, r.e));
        }
        compare("CALL T_SAMPLE_RECENT('" + graph_ + "', seeds := " + seedList(s) + ", fanouts := " + intList(fanouts) +
                    ", policy := '" + (policy == temporal::Policy::UNIFORM ? "UNIFORM" : "UNIFORM_NR") +
                    "', rng_seed := " + std::to_string(rngSeed) + ", dir := '" + dirName(dir) +
                    "', strict := " + (strict ? "true" : "false") +
                    ") RETURN q, layer, node.id, tau, nbr.id, t, rel.eid",
            want);
    }

    void walk(const std::vector<SeedParams>& s, int32_t length, TimeRule rule, PathDirection dir, bool strict,
        int64_t rngSeed) {
        Rows want;
        for (size_t q = 0; q < s.size(); q++) {
            for (auto& r : ref::randomWalk(g_, {rule, strict, s[q].param(rule), dir}, {s[q].v, s[q].t0},
                     static_cast<int64_t>(q), length, rngSeed)) {
                want.push_back(cat(q, r.step, vertexKey(r.v), r.t, r.eid));
            }
        }
        compare("CALL T_WALK('" + graph_ + "', seeds := " + seedList(s) + ", length := " + std::to_string(length) +
                    ", rng_seed := " + std::to_string(rngSeed) + opts(rule, dir, strict) +
                    ") RETURN q, step, node.id, t, rel.eid",
            want);
    }

    void series(int32_t v, const std::vector<int64_t>& times, int64_t window, PathDirection dir, bool strict) {
        withOracle([&] {
            Rows want;
            for (auto& r : ref::reachSeries(g_, dir, strict, v, times, window)) {
                want.push_back(cat(r.q, r.count));
            }
            compare("CALL T_REACH_SERIES('" + graph_ + "', v := " + std::to_string(vertexKey(v)) +
                        ", times := " + intList(times) + ", window := " + std::to_string(window) + ", dir := '" +
                        dirName(dir) + "', strict := " + (strict ? "true" : "false") + ") RETURN q, count",
                want);
        });
    }

    void count(const std::vector<SeedParams>& s, TimeRule rule, PathDirection dir, bool strict, int32_t k) {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& r : ref::countPaths(g_, {rule, strict, s[q].param(rule), dir}, {s[q].v, s[q].t0}, k).rows) {
                    want.push_back(cat(q, vertexKey(r.v), r.count));
                }
            }
            compare("CALL T_COUNT_PATHS('" + graph_ + "', seeds := " + seedList(s) + ", k := " + std::to_string(k) +
                        opts(rule, dir, strict) + ") RETURN q, node.id, count",
                want);
        });
    }

    void triangles(const std::vector<SeedParams>& s) {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& r : ref::temporalTriangles(g_, s[q].v, s[q].t0, s[q].delta)) {
                    want.push_back(cat(q, vertexKey(r.b), vertexKey(r.c), r.t1, r.t2, r.t3, r.e1, r.e2, r.e3));
                }
            }
            compare("CALL T_TRIANGLES('" + graph_ + "', seeds := " + seedList(s) +
                        ") RETURN q, b.id, c.id, t1, t2, t3, r1.eid, r2.eid, r3.eid",
                want);
        });
    }

    void asof(const std::vector<SeedParams>& s, PathDirection dir) {
        Rows want;
        for (size_t q = 0; q < s.size(); q++) {
            for (auto& r : ref::asofNeighbors(g_, dir, {s[q].v, s[q].t0}, s[q].window)) {
                want.push_back(cat(q, vertexKey(r.u), r.t, r.eid));
            }
        }
        compare("CALL T_ASOF('" + graph_ + "', seeds := " + seedList(s) + ", dir := '" + dirName(dir) +
                    "') RETURN q, nbr.id, t, rel.eid",
            want);
    }

    // TP-04, TP-05, TP-06 as calls.
    void fastest(const std::vector<SeedParams>& s, TimeRule rule, PathDirection dir, bool strict) {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& r : ref::fastestPaths(g_, {rule, strict, s[q].param(rule), dir}, {s[q].v, s[q].t0})) {
                    want.push_back(cat(q, vertexKey(r.v), r.duration, r.departure, r.arrival, r.hops));
                }
            }
            compare("CALL T_FASTEST('" + graph_ + "', seeds := " + seedList(s) + opts(rule, dir, strict) +
                        ") RETURN q, node.id, duration, departure, arrival, hops",
                want);
        });
    }
    void shortest(const std::vector<SeedParams>& s, TimeRule rule, PathDirection dir, bool strict) {
        withOracle([&] {
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& r : ref::fewestHopPaths(g_, {rule, strict, s[q].param(rule), dir}, {s[q].v, s[q].t0})) {
                    want.push_back(cat(q, vertexKey(r.v), r.hops, r.arrival));
                }
            }
            compare("CALL T_SHORTEST('" + graph_ + "', seeds := " + seedList(s) + opts(rule, dir, strict) +
                        ") RETURN q, node.id, hops, arrival",
                want);
        });
    }
    void cheapest(const std::vector<SeedParams>& s, TimeRule rule, PathDirection dir, bool strict) {
        withOracle([&] {
            // An EVENT TIME table as the graph names no weight: every edge costs 1. A projection names `w`.
            auto weighted = g_;
            if (graph_ != "TG") {
                for (auto& x : weighted.edges) {
                    x.w = 1;
                }
            }
            Rows want;
            for (size_t q = 0; q < s.size(); q++) {
                for (auto& r : ref::cheapestPaths(weighted, {rule, strict, s[q].param(rule), dir}, {s[q].v, s[q].t0})) {
                    want.push_back(cat(q, vertexKey(r.v), static_cast<int64_t>(r.cost), r.arrival, r.hops));
                }
            }
            compare("CALL T_WSHORTEST('" + graph_ + "', seeds := " + seedList(s) + opts(rule, dir, strict) +
                        ") RETURN q, node.id, CAST(cost AS INT64), arrival, hops",
                want);
        });
    }

    template<typename... Ts>
    static std::string cat(Ts... xs) {
        std::string s;
        ((s += (s.empty() ? "" : "|") + std::to_string(xs)), ...);
        return s;
    }
    template<typename T>
    static std::string intList(const std::vector<T>& xs) {
        std::string s = "[";
        for (size_t i = 0; i < xs.size(); i++) {
            s += (i ? ", " : "") + std::to_string(xs[i]);
        }
        return s + "]";
    }

private:
    Engine& e_;
    const ref::TemporalGraph& g_;
    std::string graph_;
    Failures& failures_;
    std::string context_;
    int64_t compared_ = 0;
    int64_t skipped_ = 0;
};

} // namespace creekdb::tsuite
