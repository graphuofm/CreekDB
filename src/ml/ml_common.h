#pragma once

// Helpers shared by the ml module's table functions (ml_functions.cu and the files of each row).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <rmm/device_uvector.hpp>

#include "creekdb/graph_export.h"
#include "creekdb/value.h"
#include "graph/csr.h"
#include "graph/projected_graph.h"

namespace creekdb::ml {

// Seeds of a call: node IDs (INTERNAL_ID / NODE values) or vertex numbers of the projected graph.
struct SeedList {
    std::vector<int64_t> values;
    bool internalIds = false;
};
SeedList parseSeeds(const Value& list, const std::string& what);
// The seeds as vertex numbers of g, on the device. Throws for a node that is not in the graph.
rmm::device_uvector<int64_t> seedVertices(const GraphExport& g, const SeedList& seeds);

graph::CsrView csrOf(const GraphExport& g);

std::unique_ptr<cudf::column> int64Column(rmm::device_uvector<int64_t>&& v);
std::unique_ptr<cudf::column> int64ColumnOf(const rmm::device_uvector<int32_t>& v);
// INTERNAL_IDs of vertex numbers of g.
std::unique_ptr<cudf::column> gatherNodeIds(const GraphExport& g, const rmm::device_uvector<int64_t>& vertices);
// Rel INTERNAL_IDs of CSR positions of r.graph.
std::unique_ptr<cudf::column> relIds(const graph::ResolvedProjection& r, const rmm::device_uvector<int64_t>& positions);

} // namespace creekdb::ml
