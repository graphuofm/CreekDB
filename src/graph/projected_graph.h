#pragma once

// Projected graphs (PROJECT_GRAPH, PROJECT_GRAPH_CYPHER) for table functions outside the graph
// module (ml hook: GNN sampling, embeddings, link features). Binding checks the name and the
// predicates once; resolving at execution gives the graph as of the query's transaction with masks
// and direction applied, in the layout of GRAPH_EXPORT (creekdb/graph_export.h): local vertex numbers
// [0, numVertices), CSR sorted by (neighbor, edge id), INTERNAL_ID per vertex. Implemented in
// graph_functions.cu next to the algorithms that use the same machinery.

#include <memory>
#include <string>
#include <vector>

#include "catalog/catalog.h"
#include "creekdb/graph_export.h"
#include "graph/algorithms.h"
#include "graph/recursive.h"

namespace creekdb::processor {
class ExecContext;
struct TableFunctionContext;
struct ProjectedGraph;
} // namespace creekdb::processor

namespace creekdb::graph {

struct BoundProjection;

// Throws BinderException when the connection has no projected graph of that name.
std::shared_ptr<const BoundProjection> bindProjection(const processor::TableFunctionContext& ctx,
    const std::string& name);
const processor::ProjectedGraph& projectionDefinition(const BoundProjection& projection);

struct ResolvedProjection {
    GraphExport graph;  // owner keeps every array alive
    IdSpace edges;      // edge ids of the CSR -> rel INTERNAL_IDs (toInternalIds)
    AlgoGraph algo;     // the same graph for graph/algorithms.h (arrays owned by graph.owner)
};

// weightProperty: numeric rel property, without NULLs (GraphExport::weights in CSR order); "" none.
ResolvedProjection resolveProjection(processor::ExecContext& ctx, const BoundProjection& projection,
    const std::string& weightProperty = "");

} // namespace creekdb::graph
