#pragma once

#include <vector>

#include "r1.h"

namespace creekdb::temporal::reference {

// The pruned algorithms of TP-04 (fastest), TP-05 (fewest hops) and TP-06 (cheapest), written
// plainly (guide/10 §4, TE-09): states (v, x, tau, hop) are expanded level by level and a state
// is kept only if no state already known at v is at least as good in both x and the arrival
// (fastest: x = departure, later is better; cheapest: x = cost; fewest hops: no x, so the arrival
// must be strictly better than with fewer hops). Answers are taken from all kept states.
// This is exact when the rule is monotone and wrong otherwise (guide/04 §6.3): the oracle for both
// the legal and the illegal cells. Backward rules are mirrored as in r1.h.
std::vector<FastestRow> fastestPruned(const TemporalGraph& g, const PathRule& rule, Seed seed);
std::vector<FewestHopsRow> fewestHopsPruned(const TemporalGraph& g, const PathRule& rule,
    Seed seed);
std::vector<CheapestRow> cheapestPruned(const TemporalGraph& g, const PathRule& rule, Seed seed);

} // namespace creekdb::temporal::reference
