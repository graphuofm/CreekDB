#pragma once

// Temporal graph learning support on the GPU (guide/10 TL): point-in-time features that never look
// at the future, and counter-based negative sampling. Batched over the seeds (v, tau) like the
// table functions; per-query parameters are seed columns. Neighbour sampling and walks (TL-01,
// TL-02) are tSampleRecent / tWalk in temporal/table_functions.h.

#include <cstdint>
#include <memory>

#include <cudf/table/table.hpp>

#include "temporal/frontier.h"

namespace creekdb::temporal {

// TL-04 / TL-05: per query q (vertex v, time tau) the edges of v (direction dir) strictly before
// tau and, when the seeds have a "window" column, at or after tau - window:
//   (q INT32, count INT64, decayed DOUBLE = sum exp(-lambda * (tau - t)), last INT64 = latest t,
//    NULL when there is none).
std::unique_ptr<cudf::table> temporalDegree(const TemporalGraph& g, const DeviceSeeds& seeds,
    PathDirection dir, double lambda);

// TL-05: time-aware common neighbours of pairs: query q has seed vertex u, a column "other" = v and
// time tau; result (q INT32, count INT64) = number of distinct vertices w with an edge u-w and an
// edge v-w (direction dir) strictly before tau (and within window when given). Cost per pair is
// O(deg_u * (deg_u + deg_v)) over the admissible edges.
std::unique_ptr<cudf::table> temporalCommonNeighbors(const TemporalGraph& g,
    const DeviceSeeds& seeds, PathDirection dir);

// TL-03: k negative destinations per positive edge, by the protocol of TGB's NegativeEdgeGenerator: the same
// distribution (not the same draws). Query q is a positive edge (src = seed v, t = seed tau) with columns "dst" (the true
// destination) and "rng_seed", optional "first_dst" and "last_dst" (dense vertices: the destinations are the range between
// them; by default, or at -1, the smallest and the largest destination of the data) and optional "split" (end of training).
// Forbidden for q: dst and the destinations of src at exactly time t.
//   RANDOM      TGB 'rnd': k distinct destinations of the range, uniform, none forbidden; fewer when fewer exist.
//   HISTORICAL  TGB 'hist_rnd': up to floor(k * histRatio) distinct destinations src had strictly before the split and before
//               t, not forbidden; the rest distinct from the range, neither forbidden nor in that pool (a
//               destination first seen after the split or after t may be drawn: nothing from the future is read).
//   INDUCTIVE   Not in TGB (Poursafaei et al.; DyGLib): up to k distinct destinations src first had at or after the split, not
//               forbidden; the rest as above.
// Draws walk a keyed permutation of the candidates, key H(rng_seed, q, part, src, t, 0) (guide/01 §9), so a query's answer does
// not depend on its batch. Result (q INT32, j INT32, neg INT32), j = 0.. without gaps.
enum class NegativeKind : uint8_t { RANDOM, HISTORICAL, INDUCTIVE };
std::unique_ptr<cudf::table> negativeSamples(const TemporalGraph& g, const DeviceSeeds& seeds, NegativeKind kind, int32_t k,
    double histRatio = 0.5);

// PL-T15: estimated output rows of expand(step) on frontier f: sum over rows of deg(v) x the
// fraction of all edge times inside the row's admissible window, the fraction read from the time
// quantiles of stats (ST-T8). Exact degrees, approximate time selectivity.
double estimateExpandRows(const TemporalGraph& g, const TemporalStats& stats, const Frontier& f,
    const Step& step, const DeviceSeeds& seeds);

} // namespace creekdb::temporal
