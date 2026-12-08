#pragma once

// Temporal projected graphs (guide/07 CY-T1, guide/10 TD-11) and the glue between storage, the
// temporal GPU operators and query results: building a T-CSR from a transaction's tables, and
// turning dense vertex numbers / edge ids back into NODE and REL values (guide/01 §2).

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/device_uvector.hpp>

#include "catalog/catalog.h"
#include "temporal/tcsr.h"

namespace creekdb::processor {
class GraphReader;
}

namespace creekdb::processor {
class DatabaseState;
}

namespace creekdb::temporal {

// CALL PROJECT_TEMPORAL_GRAPH('TG', ['Account'], ['Transfer'], 'ts' [, weight := 'amount']).
// Definitions name tables and properties, not data: they are resolved against the catalog of each
// query that uses them, so they always see that query's snapshot. Process-wide, by name
// (case-insensitive); defining a name again replaces it.
struct ProjectionDefinition {
    std::string name;
    std::vector<std::string> nodeTables;
    std::vector<std::string> relTables;
    std::string timeProperty;
    std::string weightProperty; // "" = unweighted
};
// Definitions belong to a database (`scope`: its module state, TableFunctionContext::database): another
// database of the process neither sees nor replaces them, and they go with it (G-12 of the 2026-11-17
// review). A null scope is the process's own list, for callers outside a database (tests). A database
// keeps at most MAX_PROJECTIONS; CALL DROP_TEMPORAL_GRAPH(name) removes one.
constexpr size_t MAX_PROJECTIONS = 1024;
void defineProjection(ProjectionDefinition definition, processor::DatabaseState* scope = nullptr);
std::optional<ProjectionDefinition> findProjection(std::string_view name, processor::DatabaseState* scope = nullptr);
bool dropProjection(std::string_view name, processor::DatabaseState* scope = nullptr);

// Where NODE / REL values of one storage table come from.
struct EntitySource {
    catalog::table_id_t storageId = catalog::INVALID_TABLE_ID; // node table or rel FROM-TO pair
    std::string label;
    // Per merged field: the property of this table, or INVALID_PROPERTY_ID (NULL).
    std::vector<catalog::property_id_t> properties;
};

// A projection resolved against one catalog (ids and types copied, no pointers).
struct ResolvedProjection {
    std::string name;
    std::vector<EntitySource> nodes;    // dense numbering: the offsets of nodes[0], then nodes[1]...
    std::vector<LogicalType> nodeKeyTypes;
    std::vector<StructField> nodeFields; // merged properties of the node tables
    struct Part {
        catalog::table_id_t connection;
        int srcNode; // index into nodes
        int dstNode;
        catalog::property_id_t time;
        catalog::property_id_t weight; // INVALID_PROPERTY_ID: unweighted
    };
    std::vector<Part> parts;
    std::vector<EntitySource> rels; // one per part
    std::vector<StructField> relFields;
    LogicalType timeType; // of the time property (INT64, INT32, TIMESTAMP or DATE)
    bool weighted = false;

    LogicalType nodeType() const { return LogicalType::node(nodeFields); }
    LogicalType relType() const { return LogicalType::rel(relFields); }
    int nodeIndex(std::string_view label) const; // -1 if absent
};

// `graph` is a projection name or a rel table with EVENT TIME (its FROM / TO tables, the event time
// as time). Throws BinderException naming `function` when it cannot be resolved.
ResolvedProjection resolveProjection(std::string_view graph, const catalog::Catalog& catalog,
    std::string_view function, processor::DatabaseState* scope = nullptr);
// The same from explicit tables (temporal path patterns): every FROM-TO pair of the rel tables
// whose ends are in nodeTables (all node tables touched by the rels when nodeTables is empty).
ResolvedProjection resolveTables(const std::vector<std::string>& nodeTables,
    const std::vector<std::string>& relTables, const std::string& timeProperty,
    const std::string& weightProperty, const catalog::Catalog& catalog, std::string_view function);

// The T-CSR of a resolved projection in this snapshot. eid = the rel's INTERNAL_ID. Rels whose
// time is NULL are left out.
// A T-CSR the projection owns or shares with storage's cache (TK-01).
class SharedTemporalGraph {
public:
    SharedTemporalGraph() : graph_(std::make_shared<TemporalGraph>()) {}
    SharedTemporalGraph& operator=(TemporalGraph&& g) {
        graph_ = std::make_shared<TemporalGraph>(std::move(g));
        return *this;
    }
    SharedTemporalGraph& operator=(std::shared_ptr<const TemporalGraph> g) {
        graph_ = std::move(g);
        return *this;
    }
    operator const TemporalGraph&() const { return *graph_; } // NOLINT(google-explicit-constructor)
    const TemporalCsr& get(PathDirection d) const { return graph_->get(d); }
    int32_t numVertices() const { return graph_->numVertices(); }
    int64_t numEdges() const { return graph_->numEdges(); }

private:
    std::shared_ptr<const TemporalGraph> graph_;
};

struct ProjectedGraph {
    SharedTemporalGraph graph;
    // tstorage hook (TD-04): per node table, for WITHOUT OVERLAPS tables, offset -> offset of the key's
    // first version: the rows of a key are one vertex. Null otherwise.
    std::vector<std::shared_ptr<const cudf::column>> representatives;
    std::vector<int64_t> base; // dense number of offset 0 of each node table
    int32_t numVertices = 0;
};
ProjectedGraph buildProjectedGraph(const ResolvedProjection& p, const processor::GraphReader& reader);

// Dense vertex numbers (INT32) -> INTERNAL_IDs (INT64).
std::unique_ptr<cudf::column> denseToInternalId(const ResolvedProjection& p,
    const ProjectedGraph& g, cudf::column_view dense);
// NODE (rel = false) or REL values of INTERNAL_IDs (INT64), properties gathered from storage.
std::unique_ptr<cudf::column> entityValues(const std::vector<EntitySource>& sources,
    const std::vector<StructField>& fields, bool rel, cudf::column_view ids,
    const processor::GraphReader& reader);
// INT64 times -> a column of the time type.
std::unique_ptr<cudf::column> timeValues(cudf::column_view times, const LogicalType& timeType);
// A time Value (integer, TIMESTAMP, DATE) as the int64 the T-CSR stores; INTERVAL lengths (for
// deadlines given as offsets) in the time type's unit.
int64_t timeOf(const Value& v, const LogicalType& timeType, std::string_view what);
// A column of times (or INTERVAL lengths) as INT64 in the time type's unit (TIMESTAMP: microseconds,
// DATE: days, integers as they are); NULL rows get nullValue.
rmm::device_uvector<int64_t> timeUnits(cudf::column_view c, const LogicalType& timeType, int64_t nullValue);

} // namespace creekdb::temporal
