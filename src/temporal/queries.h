#pragma once

#include <cstdint>
#include <vector>

#include "temporal/plan.h"

namespace creekdb::temporal {

// Plans of the temporal table functions (guide/01 §11, guide/10 TP-09), written exactly as the
// "计划" of each query. Per-query parameters are columns of the seed table:
//   deadline  D of DEADLINE (QY-01, QY-02 with mode DEADLINE, QY-04, QY-07)
//   delta     delta of WAIT (QY-03) and of QY-09
//   window    W of BWD_WINDOW (QY-10)
//   rng_seed  QY-06 and the random sample policies
// Each builder documents the frontier columns of its result.

// The time rule of a query, with its parameter read from the column the rule needs.
Step queryStep(TimeRule rule, PathDirection dir, bool strict = true);

// QY-01 T_KHOP: layered(expand(dir, θ), k, merge[(q,v), MIN_T]) -> merge[(q,v), MIN_T]. Backward
// rules use MAX_T. Result: one row per (q, v): tau = arrival, hop = hops (seed included).
Plan planKHop(TimeRule rule, PathDirection dir, int32_t k, bool strict = true);

// QY-02 T_REACH (and TP-02 / TP-03): fix(expand(dir, θ), merge[(q,v), MIN_T]); MAX_T for backward
// rules. Result: one row per (q, v): tau = arrival (latest departure for BWD), hop = hops.
Plan planReach(TimeRule rule, PathDirection dir, bool strict = true, int32_t maxIter = 0);

// QY-03 T_REACH_WAIT (and any non-monotone rule): fix(expand(dir, θ), merge[(q,v,τ), ANY]) ->
// merge[(q,v), MIN_T] (MAX_T for BWD_WINDOW). Result as QY-02.
Plan planReachWait(TimeRule rule, PathDirection dir, bool strict = true, int32_t maxIter = 0);

// QY-04 T_CYCLE: layered(expand(OUT, DEADLINE), k, merge[(q,v), MIN_T]) -> select(v = seed_v and
// hop > 0) -> merge[q, MIN_T]. Result: one row per query that returns: tau = return time, hop.
Plan planCycle(int32_t k, bool strict = true);

// QY-05 T_SAMPLE_RECENT: F_i = sample(dir, θ, LAST(fanouts[i-1]))(dedupe(F_{i-1})), i = 1..L, the
// dedupe inserted by insertSampleDedupe (PL-T5),
// output F_1 u ... u F_L. Result rows: hop = layer, (pv, ptau) = sampled row (v, tau),
// (v, tau, e) = sampled edge (u, t, eid).
Plan planSampleRecent(const std::vector<int32_t>& fanouts, PathDirection dir = PathDirection::IN,
    TimeRule rule = TimeRule::BWD, bool strict = true, Policy policy = Policy::LAST);

// QY-06 T_WALK: L times F = sample(OUT, FWD, UNIFORM(1))(F), every step kept. Result rows:
// hop = step, (v, tau, e) = position after the step.
Plan planWalk(int32_t length, TimeRule rule = TimeRule::FWD, PathDirection dir = PathDirection::OUT,
    bool strict = true);

// QY-07 T_REACH_SERIES: QY-02 with DEADLINE -> select(v <> seed_v) -> merge[q, COUNT]. Seeds:
// one row per time h, (v, h) with deadline = h + window (seriesSeeds). Result: one row per query
// with count > 0, a = count.
Plan planReachSeries(PathDirection dir = PathDirection::OUT, bool strict = true);
SeedTable seriesSeeds(int32_t v, const std::vector<int64_t>& times, int64_t window);

// QY-08 T_COUNT_PATHS (COUNT semiring): layered(expand(dir, θ), k, merge[(q,v,τ), SUM_A]) ->
// select(hop > 0) -> merge[(q,v), SUM_A]. Result: one row per (q, v) with a = number of paths.
Plan planCountPaths(TimeRule rule, PathDirection dir, int32_t k, bool strict = true);

// QY-09 T_TRIANGLES: a -> b -> c -> a with tau0 < t1 < t2 < t3 <= t1 + delta:
// expand(OUT, FWD) -> bind(p1 := tau, p2 := v, p5 := e) -> expand(OUT, DEADLINE p1 + delta) ->
// bind(p3 := v, p4 := tau, p6 := e) -> expand(OUT, DEADLINE p1 + delta) -> select(v = seed_v).
// Result rows: b = p2, c = p3, t1 = p1, t2 = p4, t3 = tau, e1 = p5, e2 = p6, e3 = e.
Plan planTriangles();

// QY-10 T_ASOF: expand(dir, BWD_WINDOW W)(seed). Result rows: (v, tau, e) = (u, t, eid).
Plan planAsOf(PathDirection dir);

} // namespace creekdb::temporal
