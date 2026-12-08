#pragma once

// Temporal shortcut index (guide/02 IX-T1..IX-T4; owner: tstorage). For a hub u (out-degree at least
// minDegree) and every stride-th of its out-edges, the time `dep` of that edge: the earliest arrival at
// every vertex w from u leaving at or after dep. A row (u, w, dep, arr) is a valid path, so using it
// can never give too early an arrival, and the ordinary edges stay in the search, so earliest-arrival
// queries stay exact with any density; the shortcuts only take away rounds. In an append-only graph
// a shortcut never becomes invalid, and new events extend the table without recomputing it.

#include <cstdint>
#include <map>
#include <memory>
#include <string>

#include <cudf/table/table.hpp>
#include <rmm/device_uvector.hpp>

#include "temporal/frontier.h"
#include "temporal/tcsr.h"

namespace creekdb::temporal {

struct ShortcutConfig {
    int64_t minDegree = 64;
    int32_t stride = 16;
    bool operator==(const ShortcutConfig&) const = default;
};

// Catalog entry of the index: name, and options "min_degree stride".
inline constexpr const char* SHORTCUT_INDEX_NAME = "temporal_shortcuts";
inline constexpr const char* SHORTCUT_INDEX_TYPE = "TEMPORAL_SHORTCUT";
std::string shortcutOptions(ShortcutConfig config);
ShortcutConfig parseShortcutOptions(const std::string& options);

class ShortcutTable {
public:
    ShortcutTable(ShortcutConfig config, std::unique_ptr<cudf::table> rows, int32_t numVertices,
        std::map<int32_t, int64_t> hubDegrees, int64_t watermark);

    const ShortcutConfig& config() const { return config_; }
    // u INT32, w INT32, dep INT64, arr INT64, sorted by (u, w, dep); arr strictly increases with dep
    // within (u, w).
    const cudf::table& rows() const { return *rows_; }
    int64_t numRows() const { return rows_->num_rows(); }
    int32_t numVertices() const { return numVertices_; }
    const std::map<int32_t, int64_t>& hubDegrees() const { return hubDegrees_; }
    int64_t watermark() const { return watermark_; } // the latest event time covered

    // For kernels.
    const int64_t* vertexGroups() const { return vertexGroups_.data(); } // numVertices + 1
    const int64_t* groupRows() const { return groupRows_.data(); }       // groups + 1
    const int32_t* groupTargets() const { return groupTargets_.data(); }

private:
    ShortcutConfig config_;
    std::unique_ptr<cudf::table> rows_;
    int32_t numVertices_;
    std::map<int32_t, int64_t> hubDegrees_; // out-degree of each hub when last extended
    int64_t watermark_;
    rmm::device_uvector<int64_t> vertexGroups_;
    rmm::device_uvector<int64_t> groupRows_;
    rmm::device_uvector<int32_t> groupTargets_;
};

// IX-T1: from scratch, by running the batch of hub departures through T_REACH's plan on the GPU.
std::shared_ptr<const ShortcutTable> buildShortcuts(const TemporalGraph& graph, ShortcutConfig config);

// IX-T2: `old` for `graph`, which is old's graph plus the new events (src, dst INT32, ts INT64, all
// at or after old.watermark()). Old rows stay; only departures that are new and paths through a new
// event are computed. The result equals buildShortcuts(graph, config).
std::shared_ptr<const ShortcutTable> extendShortcuts(const ShortcutTable& old, const TemporalGraph& graph,
    const cudf::column_view& src, const cudf::column_view& dst, const cudf::column_view& ts);

struct EarliestResult {
    std::unique_ptr<cudf::table> table; // q INT32, node INT32, arrival INT64, rounds INT64, relaxations INT64
    int64_t rounds = 0;
    int64_t relaxations = 0;
};

// Earliest arrival under FWD strict, with shortcuts when given (they may be null). Rounds: frontier
// expansions until nothing improves. Relaxations: edges and shortcut groups looked at.
EarliestResult tEarliest(const TemporalGraph& graph, const DeviceSeeds& seeds, const ShortcutTable* shortcuts);

// IX-T4: the same answer through a static time-expanded graph (one node per departure, a waiting arc
// to the next departure of the vertex, a transit arc to the first departure after arriving), BFS on
// the GPU. The baseline the index is measured against.
EarliestResult tTimeExpandedReach(const TemporalGraph& graph, const DeviceSeeds& seeds);

// IX-T3: picks the density by measuring candidates on a sample of queries with the GPU cost model
// below.
ShortcutConfig chooseShortcutDensity(const TemporalGraph& graph);
// What one query run costs in units of an edge looked at: a round has a high fixed cost on the GPU
// (kernel launches, scanning the dense state), so denser tables pay for themselves sooner than on a CPU.
double shortcutCost(int64_t rounds, int64_t relaxations, int64_t tableRows);

} // namespace creekdb::temporal
