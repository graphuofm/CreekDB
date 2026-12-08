#pragma once

// Temporal graph analytics on the GPU (guide/10 TN-02, TN-03, TN-04, TN-06, TE-10). Vertices are the
// dense numbers of a temporal projection; the query engine's T_* functions (temporal_calls.cu) map
// them to NODE values.

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cudf/table/table.hpp>

#include "temporal/frontier.h"
#include "temporal/table_functions.h"

namespace creekdb::temporal {

// TN-02: temporal PageRank on the event stream (Rozenshtein, Gionis 2016): edges (u, v, t) in order of
// (t, eid) update r and s:
//   r[u] += 1 - alpha; s[u] += 1 - alpha; r[v] += alpha s[u];
//   beta < 1: s[v] += alpha (1 - beta) s[u]; s[u] *= beta.   beta = 1: s[v] += alpha s[u]; s[u] = 0.
// Result (node INT32, rank DOUBLE) with r divided by its sum, one row per vertex. Edges sharing no
// vertex with an earlier unprocessed edge update at the same time: one round per dependency level.
std::unique_ptr<cudf::table> temporalPageRank(const TemporalGraph& g, double alpha, double beta);

enum class TemporalMeasure : uint8_t { EARLIEST, FASTEST, SHORTEST };

// TN-03 closeness of each source (seeds' vertices at their t0, one query each): the harmonic sum over
// the other vertices it reaches of 1 / (1 + arrival - t0) (EARLIEST), 1 / (1 + duration) (FASTEST) or
// 1 / hops (SHORTEST). Result (q INT32, closeness DOUBLE, reached INT64), one row per query.
std::unique_ptr<cudf::table> temporalCloseness(const TemporalGraph& g, const DeviceSeeds& seeds,
    TemporalMeasure measure, PathDirection dir);

// TN-03 betweenness: for every source s (seeds) and destination z != s, the optimal time-respecting
// simple paths of at most maxHops edges (fewest hops, earliest arrival, or smallest duration); each
// intermediate vertex gets 1 / (number of optimal paths of (s, z)) per optimal path through it. All
// paths are enumerated, batched over the sources (temporalPaths); maxRows bounds them (0: no limit).
// Result (node INT32, betweenness DOUBLE), one row per vertex with a positive value.
std::unique_ptr<cudf::table> temporalBetweenness(const TemporalGraph& g, const DeviceSeeds& seeds, TemporalMeasure measure,
    int32_t maxHops, int64_t maxRows);

// TN-04 / TE-10: delta-temporal motifs (Paranjape, Benson, Leskovec 2017): sequences of `edges`
// distinct-time edges t1 < t2 < ... with t_last - t1 <= delta, each edge after the first touching a
// node of the earlier ones, on at most maxNodes nodes. A motif is named by its edges with the nodes
// numbered by first appearance: "01,10,02". Partial matches are frontier rows, expanded layer by layer
// (count, prefix sum, fill); the last layer only counts. edges <= 4, maxNodes <= 4.
// Result: (motif, count), sorted by motif.
std::vector<std::pair<std::string, int64_t>> temporalMotifs(const TemporalGraph& g, int64_t delta, int32_t edges,
    int32_t maxNodes);

// TN-06: independent cascades over time-respecting edges. Query q of seeds runs `runs` times; in run r
// each edge is live with probability p, by the counter-based coin H(rngSeed, q, r, eid) < p; a vertex
// reached at tau passes on over live out-edges with t > tau. Result (q INT32, mean DOUBLE, stddev
// DOUBLE) of the cascade size (the seed included), one row per query. perRun (optional) receives
// (q INT32, run INT32, size INT64) when not null.
std::unique_ptr<cudf::table> temporalInfluence(const TemporalGraph& g, const DeviceSeeds& seeds, double p, int32_t runs,
    int64_t rngSeed, std::unique_ptr<cudf::table>* perRun = nullptr);

// TM-15: node2vec walks on time-respecting edges (out direction, strict). Query q starts at (v, tau);
// from (prev, cur) at time tau the next edge is one with t > tau, weighted 1 / p back to prev, 1 to a
// neighbour of prev, 1 / q otherwise, drawn by rejection (uniform proposal, counter-based coins
// H(rngSeed, q, step, attempt); after 1024 refusals the last proposal is taken). Result (q INT32, step
// INT32, node INT32, t INT64, rel INT64), the seed as step 0, like T_WALK.
std::unique_ptr<cudf::table> temporalNode2Vec(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t length, double p, double q,
    int64_t rngSeed);

// TE-11: what edges with time > since add to the time-respecting paths of the graph: every path of
// minHops..maxHops edges whose last edge is such an edge (older edges cannot complete anything new when
// the stream only appends later times), found by expanding backwards from the new edges only.
// Result (first INT32, last INT32, closing INT64 = eid of the last edge, start INT64 = time of the first
// edge, end INT64 = time of the last edge, hops INT32). window >= 0: end - start <= window. cycles: only
// paths that return to their first vertex.
std::unique_ptr<cudf::table> temporalNewPaths(const TemporalGraph& g, int64_t since, int32_t minHops, int32_t maxHops,
    int64_t window, bool cycles);

} // namespace creekdb::temporal
