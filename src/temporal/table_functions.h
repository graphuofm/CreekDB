#pragma once

// The batched temporal table functions (guide/01 §11, guide/10 TP-09, guide/07 CY-T2) as GPU entry
// points for the query engine. Each call answers a whole batch: one query per row of the seeds
// (column q of the result = position in the seed list). Vertices are the dense numbers of the
// temporal projection (guide/01 §2) and rel is the eid stored in the T-CSR; the caller maps them back
// to NODE / REL values. Per-query parameters are seed columns: deadline (DEADLINE), delta (WAIT,
// T_TRIANGLES), window (BWD_WINDOW, T_ASOF), rng_seed (T_WALK and random sampling), target
// (temporalReachable). Shared parameters are function arguments.
//
// Every function checks the legality of its plan (guide/01 §8) and runs entirely on the GPU.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>

#include "temporal/frontier.h"

namespace creekdb::temporal {

struct TableResult {
    std::unique_ptr<cudf::table> table;
    std::vector<std::string> names;
    // COUNT annotations hit INT64_MAX (EC-12).
    bool saturated = false;
    ExecStats stats;
};

struct PathOptions {
    TimeRule rule = TimeRule::FWD;
    PathDirection dir = PathDirection::OUT;
    bool strict = true;
    ExecOptions exec;
};

// QY-01 T_KHOP: (q INT32, node INT32, arrival INT64, hops INT32). rule FWD / DEADLINE (or BWD,
// then arrival is the latest time).
TableResult tKHop(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t k, PathOptions o = {});

// TM-14: the same answers as the frontier plans for monotone rules, relaxing a dense array of (q, v) in one
// kernel per round: no frontier rows. Memory: Q x V times 12 bytes and a bit. At most maxRounds hops
// (T_KHOP, T_CYCLE); returnAtSeed: the seed's own row is not the start but the best way back to it with at
// least one hop, no row when there is none (the frontier plans' select(hop >= 1)).
TableResult tReachFused(const TemporalGraph& g, const DeviceSeeds& seeds, const PathOptions& o, int32_t maxRounds = INT32_MAX,
    bool returnAtSeed = false);
// QY-04 in the same way.
TableResult tCycleFused(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t k, bool strict);
// Whether these options run fused: legal (monotone rule), in the limit, and, when not forced, cheaper.
bool fusedApplies(const TemporalGraph& g, const DeviceSeeds& seeds, const PathOptions& o);

// TM-14: tReach run as separate operators and fused, with the bytes their kernels read and wrote (counted
// by rows times width, see detail::Traffic: not hardware counters).
struct KernelTraffic {
    std::string kernels; // "separate" or "fused"
    int64_t bytesRead = 0;
    int64_t bytesWritten = 0;
    int64_t rows = 0;
    int32_t rounds = 0;
    double ms = 0;
    bool sameResult = false; // the two result tables are equal
};
std::vector<KernelTraffic> reachKernelTraffic(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o);

// QY-02 T_REACH (TP-02; with BWD / IN it is TP-03 latest departure): (q, node, arrival, hops).
// Monotone rules merge early (MIN_T / MAX_T); WAIT and BWD_WINDOW use the final-only merge plan.
TableResult tReach(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o = {});

// QY-03 T_REACH_WAIT: tReach with rule WAIT.
TableResult tReachWait(const TemporalGraph& g, const DeviceSeeds& seeds, PathDirection dir,
    bool strict = true, ExecOptions exec = {});

// QY-04 T_CYCLE: (q, return_time INT64, hops INT32), queries that return only.
TableResult tCycle(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t k, bool strict = true,
    ExecOptions exec = {});

// QY-05 T_SAMPLE_RECENT: (q, layer INT32, node INT32, tau INT64, nbr INT32, t INT64, rel INT64).
// policy LAST by default (TL-01 also FIRST, UNIFORM, UNIFORM_NR, EXP).
TableResult tSampleRecent(const TemporalGraph& g, const DeviceSeeds& seeds,
    const std::vector<int32_t>& fanouts, PathDirection dir = PathDirection::IN,
    Policy policy = Policy::LAST, bool strict = true, double lambda = 0, bool closedForm = false,
    TimeRule rule = TimeRule::BWD);

// QY-06 T_WALK: (q, step INT32, node INT32, t INT64, rel INT64).
TableResult tWalk(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t length,
    TimeRule rule = TimeRule::FWD, PathDirection dir = PathDirection::OUT, bool strict = true);

// QY-07 T_REACH_SERIES: (q, count INT64), queries with count > 0. One query per time. With `share`
// (PL-T13) its plan is rewritten into merged expansions, tReachSeriesMerged, when that is legal;
// otherwise, or without `share`, it runs as a frontier of one row per query and vertex.
TableResult tReachSeries(const TemporalGraph& g, int32_t v, const std::vector<int64_t>& times,
    int64_t window, PathDirection dir = PathDirection::OUT, bool strict = true, bool share = true);

// TM-13 / PL-T13: the same answers as the plan of tReachSeries, by one search over all the times: the
// rows of different starts are merged (temporal/series_merge.cu). stats.expandedRows counts what the
// expansions read.
TableResult tReachSeriesMerged(const TemporalGraph& g, int32_t v, const std::vector<int64_t>& times,
    int64_t window, PathDirection dir = PathDirection::OUT, bool strict = true);

// QY-08 T_COUNT_PATHS: (q, node INT32, count INT64). k < 0: no bound (strict rules only, L4).
TableResult tCountPaths(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t k,
    PathOptions o = {});

// QY-09 T_TRIANGLES: (q, b INT32, c INT32, t1, t2, t3 INT64, e1, e2, e3 INT64).
TableResult tTriangles(const TemporalGraph& g, const DeviceSeeds& seeds);

// QY-10 T_ASOF: (q, nbr INT32, t INT64, rel INT64).
TableResult tAsOf(const TemporalGraph& g, const DeviceSeeds& seeds, PathDirection dir);

// TP-08 TEMPORAL_REACHABLE(a, b, t0, t1): seeds (a, t0) with columns target = b and deadline = t1;
// result BOOL8 per query.
std::unique_ptr<cudf::column> temporalReachable(const TemporalGraph& g, const DeviceSeeds& seeds,
    PathDirection dir = PathDirection::OUT, bool strict = true);

} // namespace creekdb::temporal
