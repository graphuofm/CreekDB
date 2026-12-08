#pragma once

// CALL TEMPORAL_DIFF(node tables, rel tables, t1, t2) (guide/10 TQ-11, TPGM diff): the difference of
// the snapshots at t1 and t2. See temporal_diff.cu.

#include <cstdint>
#include <string>
#include <vector>

#include "common/cudf_types.h"
#include "processor/graph_reader.h"
#include "processor/physical_operator.h"

namespace creekdb::temporal {

struct TemporalDiffRequest {
    std::vector<std::string> nodeTables, relTables;
    Value t1, t2;
};

// One row per element visible at t1 or t2 (a rel is visible with both of its end nodes, TD-05; a table
// without time columns is always visible; EVENT TIME: visible from ts on):
//   _diff INT64 (1 added, 0 persisted, -1 removed), kind STRING (NODE | REL), label STRING, key STRING
//   (the primary key, a rel "src->dst"), before / after INTERNAL_ID (the version rows, NULL when not
//   visible), changes LIST<STRUCT(property STRING, old STRING, new STRING)> (properties other than the
//   time columns that differ between the two versions; empty unless _diff = 0).
// Elements are matched by key (parallel rels of one pair by their order).
Chunk temporalDiffTable(const TemporalDiffRequest& request, const processor::GraphReader& reader);
processor::Schema temporalDiffSchema();

} // namespace creekdb::temporal
