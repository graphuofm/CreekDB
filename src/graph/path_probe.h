#pragma once

// PATH_PROPERTY_PROBE (OP-21): properties of the nodes / rels inside path lists, fetched in bulk
// by internal ID, all on the GPU.
//
// The input is a LIST<INT64> of INTERNAL_IDs (the nodes or edges list of recursiveExtend with
// RecursiveIds). Elements are grouped by table; for each table the caller's fetch returns the
// property values of the given offsets (one value per offset, in order: e.g.
// GraphReader::gather(table, offsets, {property}).column(0)). The result is a LIST<T> with the
// same shape (and the same null rows) as the input; elements of tables not listed, or whose
// table has no such property (fetch returns nullptr), are null.

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

namespace creekdb::graph {

using PropertyFetch =
    std::function<std::unique_ptr<cudf::column>(uint32_t table, cudf::column_view offsets)>;

std::unique_ptr<cudf::column> probeListProperty(cudf::column_view idLists,
    const std::vector<uint32_t>& tables, const PropertyFetch& fetch, cudf::data_type type);

// The same for a flat INT64 column of INTERNAL_IDs (one value per row).
std::unique_ptr<cudf::column> probeProperty(cudf::column_view ids,
    const std::vector<uint32_t>& tables, const PropertyFetch& fetch, cudf::data_type type);

} // namespace creekdb::graph
