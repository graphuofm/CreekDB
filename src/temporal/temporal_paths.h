#pragma once

// Temporal variable-length patterns (guide/10 TP-01, guide/07 CY-T3):
//   MATCH (a)-[e:Transfer* TEMPORAL FROM $t0 1..4 DEADLINE $d]->(b) RETURN ...
// enumerates every time-respecting path of minHops..maxHops edges from each seed, under one time
// rule, with WALK (any), TRAIL (no repeated edge) or ACYCLIC (no repeated vertex) semantics, batched
// over the seeds. Layers are expanded with the frontier expand (guide/03 TM-03); each row keeps the
// index of its parent row, and the paths are materialised at the end by walking parents back
// (two-pass LIST construction).

#include <cstdint>

#include "temporal/table_functions.h"

namespace creekdb::temporal {

enum class PathSemantics : uint8_t { WALK, TRAIL, ACYCLIC };

// One row per path: (q INT32, node INT32 = last vertex, arrival INT64 = last edge time (tau0 for
// the empty path), hops INT32, nodes LIST<INT32> (hops + 1 vertices from the seed), rels
// LIST<INT64> (hops eids), times LIST<INT64> (hops edge times)). Rows are grouped by length.
// minHops may be 0 (the seed itself is a path). Throws if more than maxRows paths would be held
// (0: no limit).
TableResult temporalPaths(const TemporalGraph& g, const DeviceSeeds& seeds, const Step& step,
    int32_t minHops, int32_t maxHops, PathSemantics semantics, int64_t maxRows = 0);

} // namespace creekdb::temporal
