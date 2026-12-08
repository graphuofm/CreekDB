#pragma once

// AP-10: a projected graph's adjacency in device memory, for cuGraph and other GPU libraries.
//
//   conn.query("CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])");
//   creekdb::GraphExport g = creekdb::exportGraph(conn, "G", "weight");
//
// Vertices are local numbers [0, numVertices). The layout is what cuGraph's CSR constructors take;
// neighbors are sorted within each vertex.
//
// With sharesStorage the arrays are the engine's own topology, not a copy: a projected graph of one
// rel table between one node table, without predicates or deleted rows, direction FORWARD or
// BACKWARD. Otherwise they are computed for this export on the GPU (several tables, a filter:
// vertices renumbered, direction BOTH: every edge both ways). Never through the host.

#include <cstdint>
#include <memory>
#include <string>

namespace creekdb {

class Connection;

struct GraphExport {
    int64_t numVertices = 0;
    int64_t numEdges = 0;
    const int64_t* offsets = nullptr; // numVertices + 1
    const int64_t* indices = nullptr; // numEdges: the neighbor's vertex number
    const int64_t* edgeIds = nullptr; // numEdges: the rel's offset (several rel tables: a running number)
    const int64_t* nodeIds = nullptr; // numVertices: the vertex's INTERNAL_ID
    const double* weights = nullptr;  // numEdges in CSR position order; null without a weight property
    bool sharesStorage = false;
    bool symmetric = false; // direction BOTH: every edge appears in both directions
    // Keeps the arrays valid, also past the transaction, a later write and the database's close.
    std::shared_ptr<const void> owner;
};

// The adjacency of the projected graph `graphName` of this connection, as of now. `weightProperty`
// names a numeric rel property (it must have no NULLs); empty for none. Throws on failure.
GraphExport exportGraph(Connection& connection, const std::string& graphName,
    const std::string& weightProperty = "");

} // namespace creekdb
