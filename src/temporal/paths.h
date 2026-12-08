#pragma once

// The four kinds of temporal path beyond earliest arrival (guide/10 §4): fastest (TP-04), fewest
// hops (TP-05), cheapest (TP-06) and the interval availability model (TP-07), with the Pareto merge
// they share (TE-09). All batched over the seeds like the table functions.
//
// Method (TE-09): states (q, v, tau, hop, ...) are expanded level by level; a state is kept only if
// no state already known for the same (q, v) is at least as good in two criteria (x, arrival):
//   fastest   x = departure (the first edge's time; later is better)
//   cheapest  x = cost (sum of weights; must be non-negative)
//   fewest    no x: the arrival must be strictly better than with fewer hops
// Answers are taken from every state kept on the way, so ties on hops are exact. This pruning is
// exact iff the time rule is monotone (TO-04, guide/04 §6.3); WAIT and BWD_WINDOW are refused.
// Backward rules are the mirror image (duration = first edge time - last time; a later arrival is
// better).

#include <cstdint>

#include "temporal/table_functions.h"

namespace creekdb::temporal {

// TO-04: throws PlannerException unless the rule is monotone.
void requireParetoLegal(TimeRule rule);

// TP-04: (q, node INT32, duration INT64, departure INT64, arrival INT64, hops INT32), non-empty
// walks only. Ties: earliest arrival, then fewest hops.
TableResult tFastest(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o = {});

// TP-05: (q, node, hops INT32, arrival INT64), the seed included. Ties: earliest arrival.
TableResult tFewestHops(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o = {});

// TP-06: (q, node, cost FLOAT64, arrival INT64, hops INT32), the seed included with cost 0. Uses
// the graph's weights (1 when unweighted). Ties: earliest arrival, then fewest hops.
TableResult tCheapest(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o = {});

// TP-03 forward: per (q, v) the latest departure from the seed (time of the first edge) of a walk
// that reaches v under the rule (use DEADLINE d for "arrive by d"): (q, node, departure INT64,
// arrival INT64, hops INT32), non-empty walks only. Ties: earliest arrival, then fewest hops.
// The backward form (from the target) is tReach with BWD.
TableResult tLatestDeparture(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o = {});

// ---- TE-09 building block ------------------------------------------------------------------

enum class ParetoKind : uint8_t { EARLIEST, FEWEST, FASTEST, CHEAPEST, LATEST };

struct ParetoCriteria {
    ParetoKind kind = ParetoKind::EARLIEST;
    bool forward = true;
    int depSlot = 0;  // FASTEST: slot with the departure
    int costSlot = 1; // CHEAPEST: slot with the cost bits
};

struct ParetoResult {
    Frontier kept;  // the Pareto set of known u incoming, grouped by (q, v)
    Frontier fresh; // the rows of incoming in it (the next delta)
};

// Rows of known u incoming that no other row of the same (q, v) weakly dominates in (x, arrival).
// Among equal rows a known one wins, then the smaller (hop, e). Sort by (q, v, x, arrival, ...),
// then a segmented exclusive prefix minimum of the arrival.
ParetoResult paretoMerge(const Frontier& known, const Frontier& incoming, ParetoCriteria c,
    int64_t numQueries, int32_t numVertices);

// ---- TP-07 interval availability ----------------------------------------------------------

// Each edge can be entered at any time in [start, end) and takes dur to cross. Out direction only,
// segments sorted by (end, eid). Edges with start >= end are dropped.
struct IntervalGraph {
    int32_t numVertices = 0;
    rmm::device_uvector<int64_t> rowPtr;
    rmm::device_uvector<int32_t> nbr;
    rmm::device_uvector<int64_t> start, end, dur, eid;

    IntervalGraph();
    int64_t numEdges() const { return static_cast<int64_t>(nbr.size()); }
};

// dur and eid may be null (0 / input position). Throws if an endpoint is out of range.
IntervalGraph buildIntervalGraph(const int32_t* src, const int32_t* dst, const int64_t* start,
    const int64_t* end, const int64_t* dur, const int64_t* eid, int64_t numEdges,
    int32_t numVertices);

// TP-07: (q, node, arrival INT64, hops INT32): a traveller at u at tau leaves on an edge at
// max(tau, start) if that is before end and arrives dur later. Earliest arrival is monotone, so the
// early merge is legal. Ties: fewest hops.
TableResult tIntervalEarliest(const IntervalGraph& g, const DeviceSeeds& seeds);

} // namespace creekdb::temporal
