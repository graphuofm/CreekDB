// The graph module's functions as seen from Cypher: the algo extension over projected graphs
// (PAGE_RANK, WCC, SCC, KCORE, LOUVAIN, SPANNING_FOREST), full-text search (CREATE / QUERY /
// DROP_FTS_INDEX, STEM, TOKENIZE) and vector search (CREATE / QUERY / DROP_VECTOR_INDEX). Table
// functions register with processor::registerTableFunction, scalar functions with the
// expression registry, when the library loads.
//
// Projected graphs are the query engine's (PROJECT_GRAPH, connection-scoped
// processor::ProjectedGraphs, with this module's predicates and direction). Their predicates
// ('n.age > 30' over nodes, 'r.since < 2020' over rels) are bound by parsing and binding
// `MATCH (n:T) WHERE <predicate> RETURN n` and evaluated on the GPU into masks.
//
// FTS and vector indexes are catalog indexes (types "FTS" / "HNSW"; options = the CREATE call)
// and so persist and show in SHOW_INDEXES; the GPU structures are cached per database
// (TableFunctionContext::database) and rebuilt when the table's data version
// (GraphReader::tableVersion) changed: after writes, after reopening.

#include <algorithm>
#include <cmath>
#include <cctype>
#include <map>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/csv.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include "common/gpu.h"
#include "common/limits.h"
#include "processor/exec_context.h"
#include "binder/binder.h"
#include "binder/bound_statement.h"
#include "catalog/catalog.h"
#include "common/cudf_types.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "creekdb/creekdb.h"
#include "creekdb/graph_export.h"
#include "graph/algorithms.h"
#include "graph/detail/device_utils.cuh"
#include "graph/fts.h"
#include "graph/projected_graph.h"
#include "graph/query_slices.h"
#include "graph/vector_index.h"
#include "parser/parser.h"
#include "planner/planner.h"
#include "processor/chunk_util.h"
#include "processor/expr_adapter.h"
#include "processor/graph_reader.h"
#include "processor/table_function.h"
#include "storage/transaction.h"

namespace creekdb::graph {

namespace {

using catalog::table_id_t;
using processor::BoundTableFunction;
using processor::GraphReader;
using processor::Schema;
using processor::TableFunction;
using processor::TableFunctionContext;

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

// ------------------------------------------------------------------ arguments

double numberOf(const Value& v) {
    switch (v.type().id()) {
    case TypeID::INT8: return v.get<int8_t>();
    case TypeID::INT16: return v.get<int16_t>();
    case TypeID::INT32: return v.get<int32_t>();
    case TypeID::INT64: return static_cast<double>(v.get<int64_t>());
    case TypeID::UINT8: return v.get<uint8_t>();
    case TypeID::UINT16: return v.get<uint16_t>();
    case TypeID::UINT32: return v.get<uint32_t>();
    case TypeID::UINT64: return static_cast<double>(v.get<uint64_t>());
    case TypeID::FLOAT: return v.get<float>();
    case TypeID::DOUBLE: return v.get<double>();
    case TypeID::DECIMAL: {
        double raw = v.type().precision() <= 18 ? static_cast<double>(v.get<int64_t>())
                                                : static_cast<double>(v.get<__int128>());
        double scale = 1;
        for (int i = 0; i < v.type().scale(); i++) scale *= 10;
        return raw / scale;
    }
    default: throw BinderException("Expected a number, got " + v.type().toString() + ".");
    }
}

// Arguments of a call: positional ones by index, `name := value` ones by name (case-insensitive).
class Args {
public:
    Args(std::string function, const std::vector<Value>& values, const TableFunctionContext& ctx,
        size_t positional, std::vector<std::string> knownNames)
        : function_(std::move(function)) {
        for (size_t i = 0; i < values.size(); i++) {
            std::string name = i < ctx.argNames.size() ? upper(ctx.argNames[i]) : "";
            if (name.empty()) {
                if (!named_.empty()) {
                    throw BinderException(function_ + ": positional arguments must come first.");
                }
                positional_.push_back(&values[i]);
            } else {
                if (std::find(knownNames.begin(), knownNames.end(), name) == knownNames.end()) {
                    throw BinderException(function_ + " has no argument " + ctx.argNames[i] + ".");
                }
                named_[name] = &values[i];
            }
        }
        // Positional arguments beyond the required ones fill the optional names in order.
        for (size_t i = positional; i < positional_.size(); i++) {
            size_t k = i - positional;
            if (k >= knownNames.size()) {
                throw BinderException(function_ + ": too many arguments.");
            }
            if (named_.count(knownNames[k])) {
                throw BinderException(function_ + ": argument " + knownNames[k] + " given twice.");
            }
            named_[knownNames[k]] = positional_[i];
        }
        positional_.resize(std::min(positional_.size(), positional));
        if (positional_.size() < positional) {
            throw BinderException(function_ + " expects " + std::to_string(positional) +
                                  " positional arguments.");
        }
    }
    const Value& at(size_t i) const { return *positional_.at(i); }
    std::string string(size_t i, const char* what) const {
        const auto& v = at(i);
        if (v.isNull() || v.type().id() != TypeID::STRING) {
            throw BinderException(function_ + " expects " + what + " (STRING).");
        }
        return v.str();
    }
    const Value* named(const std::string& name) const {
        auto it = named_.find(name);
        return it == named_.end() || it->second->isNull() ? nullptr : it->second;
    }
    double number(const std::string& name, double fallback) const {
        const auto* v = named(name);
        return v ? numberOf(*v) : fallback;
    }
    // A whole number in [lo, hi]. Never cast from an unchecked double: an iteration count is a
    // resource limit (G-5), and a double outside int64 has no defined conversion.
    int64_t integerIn(const std::string& name, int64_t fallback, int64_t lo, int64_t hi) const {
        const auto* v = named(name);
        if (!v) {
            return fallback;
        }
        const double d = numberOf(*v);
        if (!(d >= static_cast<double>(lo) && d <= static_cast<double>(hi))) {
            throw BinderException(function_ + ": " + name + " must be between " + std::to_string(lo) + " and " +
                                  std::to_string(hi) + ".");
        }
        return static_cast<int64_t>(d);
    }
    bool boolean(const std::string& name, bool fallback) const {
        const auto* v = named(name);
        if (!v) return fallback;
        if (v->type().id() != TypeID::BOOL) {
            throw BinderException(function_ + ": " + name + " must be a BOOLEAN.");
        }
        return v->get<bool>();
    }
    std::string text(const std::string& name, const std::string& fallback) const {
        const auto* v = named(name);
        if (!v) return fallback;
        if (v->type().id() != TypeID::STRING) {
            throw BinderException(function_ + ": " + name + " must be a STRING.");
        }
        return v->str();
    }

private:
    std::string function_;
    // KERN-E7: pointers into the caller's values, which outlive the Args (no copy of a list of 4096 query
    // vectors per argument check).
    std::vector<const Value*> positional_;
    std::map<std::string, const Value*> named_;
};

std::vector<std::string> stringList(const Value& v, const char* what) {
    std::vector<std::string> out;
    if (v.type().id() == TypeID::STRING) {
        out.push_back(v.str());
        return out;
    }
    if (v.type().id() != TypeID::LIST && v.type().id() != TypeID::ARRAY) {
        throw BinderException(std::string("Expected a list of ") + what + ".");
    }
    for (const auto& c : v.children()) {
        if (c.isNull() || c.type().id() != TypeID::STRING) {
            throw BinderException(std::string("Expected a list of ") + what + ".");
        }
        out.push_back(c.str());
    }
    return out;
}

// ------------------------------------------------------------------ predicates over tables

// A predicate bound against one node table (variable n) or rel table (variable r).
struct TablePredicate {
    std::vector<creekdb::ExprPtr> conjuncts;
    std::string idColumn;
    std::vector<binder::PropertyColumn> properties;
    std::vector<table_id_t> tables; // the variable's tables (node table / FROM-TO pairs)
};

std::string quoteName(const std::string& name) {
    std::string out = "`";
    for (char c : name) {
        out += c;
        if (c == '`') out += '`';
    }
    return out + "`";
}

TablePredicate bindTablePredicate(const catalog::Catalog& c, const catalog::TableEntry& table,
    const std::string& text) {
    std::string query = table.isNode()
                            ? "MATCH (n:" + quoteName(table.name) + ") WHERE (" + text + ") RETURN n"
                            : "MATCH ()-[r:" + quoteName(table.name) + "]->() WHERE (" + text +
                                  ") RETURN r";
    std::vector<std::unique_ptr<parser::Statement>> statements;
    try {
        statements = parser::parse(query);
    } catch (const Exception& e) {
        throw BinderException("Invalid predicate '" + text + "' for " + table.name + ": " + e.what());
    }
    binder::Binder b(c, binder::BindOptions{});
    auto bound = b.bind(*statements.at(0));
    const auto& q = static_cast<const binder::BoundQuery&>(*bound);
    const auto& match = std::get<binder::BoundMatch>(q.singles.at(0).parts.at(0).reading.at(0));
    TablePredicate p;
    p.conjuncts = match.predicates;
    if (table.isNode()) {
        const auto& n = *match.graph.nodes.at(0);
        p.idColumn = n.idColumn();
        p.properties = n.properties;
        p.tables = n.tables;
    } else {
        const auto& r = *match.graph.rels.at(0);
        p.idColumn = r.idColumn();
        p.properties = r.properties;
        p.tables = r.connections;
    }
    return p;
}

std::unique_ptr<cudf::column> boolColumn(rmm::device_uvector<uint8_t>&& v) {
    auto n = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, n, v.release(),
        rmm::device_buffer{}, 0);
}

// BOOL8 per offset of `table` (a node table or a FROM-TO pair of the predicate's variable):
// the predicate (NULL counts as false), or all true without one.
std::unique_ptr<cudf::column> evaluatePredicate(processor::ExecContext& ctx,
    const TablePredicate* pred, table_id_t table) {
    const auto& r = *ctx.reader;
    auto n = rowsInOneColumn(r.numOffsets(table), "a per-row mask of a projected graph");
    if (!pred) {
        return processor::constantColumn(Value(true), n);
    }
    auto offsets = processor::sequenceColumn(n);
    auto ti = static_cast<size_t>(
        std::find(pred->tables.begin(), pred->tables.end(), table) - pred->tables.begin());
    std::vector<catalog::property_id_t> props;
    std::vector<size_t> which;
    for (size_t i = 0; i < pred->properties.size(); i++) {
        if (ti < pred->tables.size() &&
            pred->properties[i].perTable[ti] != catalog::INVALID_PROPERTY_ID) {
            props.push_back(pred->properties[i].perTable[ti]);
            which.push_back(i);
        }
    }
    auto gathered = r.gather(table, offsets->view(), props).table->release();
    std::vector<std::unique_ptr<cudf::column>> cols(pred->properties.size());
    Chunk chunk;
    for (size_t k = 0; k < which.size(); k++) {
        cols[which[k]] = std::move(gathered[k]);
    }
    for (size_t i = 0; i < pred->properties.size(); i++) {
        if (!cols[i]) {
            cols[i] = processor::constantColumn(Value::null(pred->properties[i].type), n);
        }
        chunk.names.push_back(pred->properties[i].column);
        chunk.types.push_back(pred->properties[i].type);
    }
    cudf::numeric_scalar<int64_t> tag(static_cast<int64_t>(table) << kIdTableShift, true,
        detail::stream());
    cols.push_back(cudf::binary_operation(offsets->view(), tag, cudf::binary_operator::BITWISE_OR,
        cudf::data_type{cudf::type_id::INT64}, detail::stream()));
    chunk.names.push_back(pred->idColumn);
    chunk.types.push_back(TypeID::INTERNAL_ID);
    chunk.table = std::make_unique<cudf::table>(std::move(cols));
    std::unique_ptr<cudf::column> result = processor::constantColumn(Value(true), n);
    cudf::numeric_scalar<bool> no(false, true, detail::stream());
    for (const auto& c : pred->conjuncts) {
        auto pe = processor::physicalExpr(c, processor::schemaOf(chunk));
        auto value = cudf::replace_nulls(pe->evaluate(chunk, ctx)->view(), no, detail::stream());
        result = cudf::binary_operation(result->view(), value->view(),
            cudf::binary_operator::LOGICAL_AND, cudf::data_type{cudf::type_id::BOOL8},
            detail::stream());
    }
    return result;
}

// BOOL8 per offset of a node table: live (not deleted) rows; nullptr if all are.
std::unique_ptr<cudf::column> liveRows(const GraphReader& r, table_id_t table) {
    uint64_t offsets = r.numOffsets(table);
    if (r.numRows(table) == offsets) {
        return nullptr;
    }
    auto live = detail::deviceVector<uint8_t>(offsets);
    GG_CUDA_CHECK(cudaMemsetAsync(live.data(), 0, offsets, detail::stream().get()));
    for (uint32_t s = 0; s < r.numSegments(table); s++) {
        auto chunk = r.readSegment(table, s, {processor::ID_COLUMN});
        auto ids = chunk.table->view().column(0);
        const int64_t* ip = ids.data<int64_t>();
        uint8_t* lp = live.data();
        thrust::for_each(detail::policy(), ip, ip + ids.size(),
            [=] __device__(int64_t id) { lp[internalIdOffset(id)] = 1; });
    }
    return boolColumn(std::move(live));
}

std::unique_ptr<cudf::column> andColumns(std::unique_ptr<cudf::column> a,
    std::unique_ptr<cudf::column> b) {
    if (!a) return b;
    if (!b) return a;
    return cudf::binary_operation(a->view(), b->view(), cudf::binary_operator::LOGICAL_AND,
        cudf::data_type{cudf::type_id::BOOL8}, detail::stream());
}

// ------------------------------------------------------------------ PROJECT_GRAPH_CYPHER

// The query of PROJECT_GRAPH_CYPHER, parsed and bound: its RETURN items must be node and rel
// variables (TF-05).
struct CypherProjection {
    std::vector<std::unique_ptr<parser::Statement>> statements;
    std::shared_ptr<binder::BoundQuery> query;
    std::vector<table_id_t> nodeTables;
    std::vector<table_id_t> relTables;
};

CypherProjection bindCypherProjection(const catalog::Catalog& c, const std::string& text) {
    CypherProjection p;
    try {
        p.statements = parser::parse(text);
    } catch (const Exception& e) {
        throw BinderException(std::string("Invalid PROJECT_GRAPH_CYPHER query: ") + e.what());
    }
    if (p.statements.size() != 1 || p.statements[0]->kind != parser::StatementKind::QUERY) {
        throw BinderException("PROJECT_GRAPH_CYPHER expects one read-only query.");
    }
    binder::Binder b(c, binder::BindOptions{});
    p.query = std::static_pointer_cast<binder::BoundQuery>(b.bind(*p.statements[0]));
    if (!p.query->readOnly || !p.query->parameters.empty()) {
        throw BinderException("PROJECT_GRAPH_CYPHER expects a read-only query without parameters.");
    }
    auto addTo = [](std::vector<table_id_t>& v, table_id_t t) {
        if (std::find(v.begin(), v.end(), t) == v.end()) v.push_back(t);
    };
    auto addNode = [&](const binder::NodeVariable& n) {
        for (auto t : n.tables) addTo(p.nodeTables, t);
    };
    for (const auto& single : p.query->singles) {
        for (const auto& item : single.parts.back().projection.items) {
            const auto id = item.expr->type.id();
            if (item.expr->kind != ExprKind::COLUMN || (id != TypeID::NODE && id != TypeID::REL)) {
                throw BinderException("PROJECT_GRAPH_CYPHER expects a query that returns node and "
                                      "relationship variables, not " + item.alias + ".");
            }
            for (const auto& part : single.parts) {
                for (const auto& reading : part.reading) {
                    const auto* m = std::get_if<binder::BoundMatch>(&reading);
                    if (!m) continue;
                    for (const auto& n : m->graph.nodes) {
                        if (n->id == item.expr->name) addNode(*n);
                    }
                    for (const auto& r : m->graph.rels) {
                        if (r->id != item.expr->name) continue;
                        for (auto conn : r->connections) {
                            const auto* owner = c.findRelTableOfConnection(conn);
                            addTo(p.relTables, owner->id);
                            const auto* cn = owner->findConnection(conn);
                            addTo(p.nodeTables, cn->src);
                            addTo(p.nodeTables, cn->dst);
                        }
                    }
                }
            }
        }
    }
    return p;
}

// Sets mask[offset] = 1 for the ids of `ids` in each table of `masks`.
void markIds(const cudf::column_view& ids, std::map<table_id_t, rmm::device_uvector<uint8_t>>& masks) {
    auto valid = cudf::is_valid(ids, detail::stream());
    auto present = cudf::apply_boolean_mask(cudf::table_view({ids}), valid->view(), detail::stream());
    auto idColumn = present->view().column(0);
    for (auto& [table, mask] : masks) {
        const int64_t* ip = idColumn.data<int64_t>();
        uint8_t* mp = mask.data();
        const auto t = table;
        thrust::for_each(detail::policy(), ip, ip + idColumn.size(), [=] __device__(int64_t id) {
            if (internalIdTable(id) == t) {
                mp[internalIdOffset(id)] = 1;
            }
        });
    }
}

// The returned nodes (with the ends of the returned rels) and rels of the query, as BOOL8 per
// offset of each node table and FROM-TO pair of the graph.
struct CypherMasks {
    std::map<table_id_t, std::unique_ptr<cudf::column>> tables;
};

CypherMasks evaluateCypherProjection(processor::ExecContext& ctx, const std::string& text,
    const std::vector<table_id_t>& nodeTables, const std::vector<table_id_t>& connections) {
    const auto& r = *ctx.reader;
    auto bound = bindCypherProjection(r.catalog(), text);
    auto chunk = planner::runQuery(*bound.query, ctx);
    std::map<table_id_t, rmm::device_uvector<uint8_t>> nodes, rels;
    auto zeroed = [&](table_id_t t) {
        auto n = r.numOffsets(t);
        auto v = detail::deviceVector<uint8_t>(n);
        GG_CUDA_CHECK(cudaMemsetAsync(v.data(), 0, n, detail::stream().get()));
        return v;
    };
    for (auto t : nodeTables) nodes.emplace(t, zeroed(t));
    for (auto t : connections) rels.emplace(t, zeroed(t));
    for (size_t i = 0; i < chunk.types.size(); i++) {
        cudf::structs_column_view value(chunk.table->view().column(static_cast<cudf::size_type>(i)));
        const auto& fields = chunk.types[i].fields();
        auto field = [&](const char* name) {
            for (size_t f = 0; f < fields.size(); f++) {
                if (fields[f].name == name) return value.child(static_cast<cudf::size_type>(f));
            }
            throw InternalException(std::string("no field ") + name);
        };
        if (chunk.types[i].id() == TypeID::NODE) {
            markIds(field("_ID"), nodes);
        } else {
            markIds(field("_ID"), rels);
            markIds(field("_SRC"), nodes);
            markIds(field("_DST"), nodes);
        }
    }
    gpu::stream().sync();
    CypherMasks masks;
    for (auto& [t, v] : nodes) masks.tables[t] = boolColumn(std::move(v));
    for (auto& [t, v] : rels) masks.tables[t] = boolColumn(std::move(v));
    return masks;
}

// Values of a property for every offset of a table; rows outside `keep` are NULL.
std::unique_ptr<cudf::column> propertyByOffset(const GraphReader& r, table_id_t table,
    catalog::property_id_t property, const cudf::column* keep) {
    auto n = rowsInOneColumn(r.numOffsets(table), "a per-row mask of a projected graph");
    auto offsets = processor::sequenceColumn(n);
    auto column = std::move(r.gather(table, offsets->view(), {property}).table->release()[0]);
    if (keep != nullptr) {
        auto [mask, nulls] = cudf::bools_to_mask(keep->view(), detail::stream(),
            gpu::memoryResource());
        auto maskColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT8}, n,
            rmm::device_buffer(n, detail::stream(), gpu::memoryResource()), std::move(*mask), nulls);
        auto [combined, count] = cudf::bitmask_and(
            cudf::table_view({column->view(), maskColumn->view()}), detail::stream(),
            gpu::memoryResource());
        column->set_null_mask(std::move(combined), count);
    }
    return column;
}

// ------------------------------------------------------------------ projected graph on the GPU

struct GraphSpec {
    processor::ProjectedGraph graph;
    // Bound predicates by table id.
    std::map<table_id_t, std::shared_ptr<const TablePredicate>> predicates;
};

GraphSpec graphSpec(const TableFunctionContext& ctx, const std::string& name) {
    if (!ctx.graphs) {
        throw BinderException("Projected graphs are not available here.");
    }
    const auto* g = ctx.graphs->find(name);
    if (!g) {
        throw BinderException("Projected graph " + name + " does not exist.");
    }
    // Review M3: a projected graph is the connection's and keeps table ids; a member table dropped since
    // is a Binder error naming the graph, not an internal one from the catalog.
    for (const auto& tables : {g->nodeTables, g->relTables}) {
        for (auto id : tables) {
            if (!ctx.catalog->findTable(id)) {
                throw BinderException("Projected graph " + g->name +
                                      " refers to a table that no longer exists: drop it and project it again.");
            }
        }
    }
    GraphSpec spec;
    spec.graph = *g;
    for (const auto& [t, text] : g->predicates) {
        spec.predicates[t] = std::make_shared<const TablePredicate>(
            bindTablePredicate(*ctx.catalog, ctx.catalog->getTable(t), text));
    }
    return spec;
}

struct ResolvedGraph {
    AlgoGraph graph;
    std::vector<std::shared_ptr<const void>> owners;
    std::unique_ptr<cudf::column> vertexMask, edgeMask, weights;
    IdSpace edges;
};

ResolvedGraph resolve(processor::ExecContext& ctx, const GraphSpec& spec,
    const std::string& weightProperty = "") {
    const auto& r = *ctx.reader;
    const auto& c = r.catalog();
    const auto& g = spec.graph;
    struct Conn {
        table_id_t id, src, dst, owner;
        catalog::property_id_t weight = catalog::INVALID_PROPERTY_ID;
    };
    std::vector<Conn> conns;
    for (auto rt : g.relTables) {
        const auto& t = c.getTable(rt);
        for (const auto& conn : t.connections) {
            bool srcIn = std::count(g.nodeTables.begin(), g.nodeTables.end(), conn.src) > 0;
            bool dstIn = std::count(g.nodeTables.begin(), g.nodeTables.end(), conn.dst) > 0;
            if (!srcIn || !dstIn) continue;
            Conn x{conn.id, conn.src, conn.dst, rt};
            if (!weightProperty.empty()) {
                const auto* p = t.findProperty(weightProperty);
                if (!p || !p->type.isNumeric()) {
                    throw BinderException("Weight property " + weightProperty + " of " + t.name +
                                          " must exist and be numeric.");
                }
                x.weight = p->id;
            }
            conns.push_back(x);
        }
    }
    ResolvedGraph out;
    std::map<table_id_t, int64_t> base;
    int64_t numVertices = 0;
    for (auto t : g.nodeTables) {
        out.graph.vertices.tables.push_back(t);
        out.graph.vertices.bases.push_back(numVertices);
        base[t] = numVertices;
        numVertices += static_cast<int64_t>(r.numOffsets(t));
    }
    out.graph.vertices.bases.push_back(numVertices);
    // PROJECT_GRAPH_CYPHER: the query decides which rows are in the graph.
    CypherMasks cypher;
    if (!g.cypher.empty()) {
        std::vector<table_id_t> ids;
        for (const auto& x : conns) ids.push_back(x.id);
        cypher = evaluateCypherProjection(ctx, g.cypher, g.nodeTables, ids);
    }
    // Vertices: live and passing the table's predicate.
    bool masked = false;
    std::vector<std::unique_ptr<cudf::column>> vparts;
    for (auto t : g.nodeTables) {
        auto it = spec.predicates.find(t);
        auto part = andColumns(liveRows(r, t),
            !g.cypher.empty() ? std::move(cypher.tables.at(t))
            : it == spec.predicates.end() ? nullptr
                                          : evaluatePredicate(ctx, it->second.get(), t));
        masked |= part != nullptr;
        vparts.push_back(part ? std::move(part)
                              : processor::constantColumn(Value(true),
                                    rowsInOneColumn(r.numOffsets(t), "a per-row mask of a projected graph")));
    }
    if (masked) {
        std::vector<cudf::column_view> views;
        for (auto& p : vparts) views.push_back(p->view());
        out.vertexMask = cudf::concatenate(views, detail::stream());
        out.graph.vertexMask = maskView(out.vertexMask->view());
    }
    std::vector<std::shared_ptr<const Topology>> topologies;
    std::vector<TopologyPart> parts;
    int64_t numEdges = 0;
    bool edgeMasked = false;
    std::vector<std::unique_ptr<cudf::column>> eparts;
    for (const auto& x : conns) {
        auto topo = r.topology(x.id);
        out.edges.tables.push_back(x.id);
        out.edges.bases.push_back(numEdges);
        parts.push_back({topo.get(), base[x.src], base[x.dst], numEdges});
        numEdges += static_cast<int64_t>(r.numOffsets(x.id));
        topologies.push_back(std::move(topo));
        auto it = spec.predicates.find(x.owner);
        edgeMasked |= it != spec.predicates.end() || !g.cypher.empty();
        if (!g.cypher.empty()) {
            eparts.push_back(std::move(cypher.tables.at(x.id)));
            continue;
        }
        eparts.push_back(evaluatePredicate(ctx,
            it == spec.predicates.end() ? nullptr : it->second.get(), x.id));
    }
    out.edges.bases.push_back(numEdges);
    if (edgeMasked) {
        std::vector<cudf::column_view> views;
        for (auto& p : eparts) views.push_back(p->view());
        out.edgeMask = cudf::concatenate(views, detail::stream());
        out.graph.edgeMask = maskView(out.edgeMask->view());
    }
    std::shared_ptr<const Topology> unified;
    if (conns.size() == 1 && g.nodeTables.size() == 1) {
        unified = topologies[0];
    } else {
        unified = std::make_shared<const Topology>(buildUnifiedTopology(parts, numVertices));
    }
    out.graph.forward = unified->forward.view();
    out.graph.backward = unified->backward.view();
    out.owners.push_back(unified);
    for (auto& t : topologies) out.owners.push_back(std::move(t));
    out.graph.deterministic = ctx.deterministic;
    out.graph.direction = g.direction == "BACKWARD" ? Direction::BACKWARD
                          : g.direction == "BOTH"   ? Direction::BOTH
                                                    : Direction::FORWARD;
    if (!weightProperty.empty() && !conns.empty()) {
        std::vector<std::unique_ptr<cudf::column>> pieces;
        for (const auto& x : conns) {
            auto offsets = processor::sequenceColumn(rowsInOneColumn(r.numOffsets(x.id), "a per-row mask of a projected graph"));
            auto chunk = r.gather(x.id, offsets->view(), {x.weight});
            pieces.push_back(cudf::cast(chunk.table->view().column(0),
                cudf::data_type{cudf::type_id::FLOAT64}, detail::stream()));
        }
        if (pieces.size() == 1) {
            out.weights = std::move(pieces[0]);
        } else {
            std::vector<cudf::column_view> views;
            for (auto& p : pieces) views.push_back(p->view());
            out.weights = cudf::concatenate(views, detail::stream());
        }
        out.graph.weights = out.weights->view().data<double>();
        out.graph.numEdgeIds = numEdges;
    }
    return out;
}

using AlgoRun = std::function<std::unique_ptr<cudf::table>(const AlgoGraph&, const Args&)>;

void registerAlgorithm(const std::vector<std::string>& names, std::vector<std::string> options,
    std::vector<std::pair<std::string, LogicalType>> outputs, AlgoRun run) {
    for (const auto& name : names) {
        TableFunction f;
        f.name = name;
        f.minArgs = 1;
        f.maxArgs = 1 + options.size();
        f.bind = [name, options, outputs, run](const std::vector<Value>& values,
                     const TableFunctionContext& ctx) {
            Args args(upper(name), values, ctx, 1, options);
            auto spec = std::make_shared<const GraphSpec>(
                graphSpec(ctx, args.string(0, "a projected graph name")));
            Schema schema;
            schema.add("node", TypeID::INTERNAL_ID);
            for (const auto& [n, t] : outputs) schema.add(n, t);
            BoundTableFunction b;
            b.name = upper(name);
            b.schema = schema;
            b.nodeColumns["node"] = spec->graph.nodeTables;
            // The options are read at execution from a copy of the values: Args points into the caller's
            // values (KERN-E7), which do not outlive the binding (a captured Args read freed memory: the first
            // execution of a prepared PAGE_RANK(..., dampingFactor := $d) failed with "got ANY").
            auto owned = std::make_shared<const std::vector<Value>>(values);
            auto names = ctx.argNames;
            b.produce = [spec, schema, owned, names, name, options, run](processor::ExecContext& ec) {
                TableFunctionContext argContext;
                argContext.argNames = names;
                Args args(upper(name), *owned, argContext, 1, options);
                auto resolved = resolve(ec, *spec);
                auto result = run(resolved.graph, args);
                return processor::makeChunk(std::move(result), schema);
            };
            return b;
        };
        // ARCH-R4: options from parameters (dampingFactor := $d) in a batch: each set's run in one operator.
        f.bindBatch = processor::batchEachSet(f.bind);
        f.restrictedSafe = true; // reads a projected graph only
        processor::registerTableFunction(std::move(f));
    }
}

// ------------------------------------------------------------------ AP-10: GRAPH_EXPORT

// A chunk of a table function holds cuDF columns, which own their memory, so the arrays of an export
// cannot travel in one: GRAPH_EXPORT's produce() leaves them here and returns the key, and
// exportGraph() takes them. Only the last few stay, for a CALL nobody follows up.
std::mutex exportsMutex;
std::map<int64_t, GraphExport> pendingExports;
int64_t nextExportId = 1;

int64_t rememberExport(GraphExport g) {
    std::lock_guard lock(exportsMutex);
    const int64_t id = nextExportId++;
    pendingExports.emplace(id, std::move(g));
    while (pendingExports.size() > 16) {
        pendingExports.erase(pendingExports.begin());
    }
    return id;
}

// Everything an export keeps alive besides the resolved graph.
struct ExportOwner {
    ResolvedGraph resolved;
    std::optional<graph::ProjectedGraph> projected;
    std::unique_ptr<cudf::column> nodeIds;
    std::optional<rmm::device_uvector<double>> weights;
};

GraphExport makeExport(ResolvedGraph resolved) {
    if (resolved.weights && resolved.weights->null_count() > 0) {
        throw BinderException("The weight property of an exported graph must have no NULLs.");
    }
    auto owner = std::make_shared<ExportOwner>();
    owner->resolved = std::move(resolved);
    const AlgoGraph& g = owner->resolved.graph;
    GraphExport out;
    const bool masked = g.vertexMask.active() || g.edgeMask.active();
    CsrView view;
    if (!masked && g.direction != Direction::BOTH) {
        view = g.direction == Direction::BACKWARD ? g.backward : g.forward;
        // owners[0] is the topology in use, the next ones the rel tables' stored topologies.
        const auto& owners = owner->resolved.owners;
        out.sharesStorage = owners.size() == 2 && owners[0] == owners[1];
    } else {
        owner->projected.emplace(project(g));
        view = owner->projected->topology.forward.view();
    }
    out.symmetric = g.direction == Direction::BOTH;
    out.numVertices = view.numSources;
    out.numEdges = view.numEdges;
    out.offsets = view.offsets;
    out.indices = view.indices;
    out.edgeIds = view.edgeIds;
    // The vertices' INTERNAL_IDs.
    {
        std::unique_ptr<cudf::column> numbers;
        if (owner->projected && owner->projected->originalVertex.size() > 0) {
            auto copy = detail::deviceVector<int64_t>(owner->projected->originalVertex.size());
            GG_CUDA_CHECK(cudaMemcpyAsync(copy.data(), owner->projected->originalVertex.data(),
                copy.size() * sizeof(int64_t), cudaMemcpyDeviceToDevice, detail::stream().get()));
            numbers = std::make_unique<cudf::column>(std::move(copy), rmm::device_buffer{}, 0);
        } else {
            numbers = processor::sequenceColumn(static_cast<cudf::size_type>(out.numVertices));
        }
        owner->nodeIds = toInternalIds(numbers->view(), g.vertices);
        out.nodeIds = owner->nodeIds->view().data<int64_t>();
    }
    if (g.weights != nullptr) {
        owner->weights.emplace(detail::deviceVector<double>(static_cast<size_t>(out.numEdges)));
        const double* byEdgeId = g.weights;
        const int64_t* edgeIds = view.edgeIds;
        thrust::transform(detail::policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(out.numEdges), owner->weights->begin(),
            [=] __device__(int64_t i) -> double { return byEdgeId[edgeIds[i]]; });
        out.weights = owner->weights->data();
    }
    gpu::stream().sync();
    out.owner = std::move(owner);
    return out;
}

// Functions run for their effect return no rows; the planner needs a column, so they have one.
Schema resultSchema() {
    Schema s;
    s.add("result", TypeID::STRING);
    return s;
}

Chunk resultMessage(const std::string& text) {
    return processor::chunkFromRows(resultSchema(), {{Value(text)}});
}

// ------------------------------------------------------------------ indexes

// The CREATE call as stored in the catalog (IndexDefinition::options; SHOW_INDEXES shows it).
std::string quoteString(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'' || c == '\\') out += '\\';
        out += c;
    }
    return out + "'";
}

// `key := 'value'` in a stored CREATE call ("" if absent).
std::string optionValue(const std::string& options, const std::string& key) {
    auto at = options.find(key + " := '");
    if (at == std::string::npos) return "";
    std::string out;
    for (size_t i = at + key.size() + 5; i < options.size(); i++) {
        if (options[i] == '\\' && i + 1 < options.size()) {
            out += options[++i];
        } else if (options[i] == '\'') {
            break;
        } else {
            out += options[i];
        }
    }
    return out;
}

storage::Transaction& writeTransaction(processor::ExecContext& ec) {
    if (!ec.transaction) {
        throw RuntimeException("This function needs a write transaction.");
    }
    return *ec.transaction;
}

const catalog::IndexDefinition& findIndex(const catalog::Catalog& c, const std::string& table,
    const std::string& name, const char* type) {
    const auto& t = c.getTable(table);
    const auto* ix = c.findIndex(t.id, name);
    if (!ix || ix->indexType != type) {
        throw BinderException("Table " + t.name + " doesn't have an index with name " + name + ".");
    }
    return *ix;
}

template <typename Index>
struct IndexCache {
    struct Entry {
        std::string options;
        std::vector<std::weak_ptr<const void>> versions; // of the tables the index read
        std::shared_ptr<Index> index;
    };
    std::mutex mutex;
    std::map<std::pair<table_id_t, std::string>, Entry> entries;
};

// The cached index if every table it read is still at the same version, else a new one.
template <typename Index>
std::shared_ptr<Index> cachedIndex(IndexCache<Index>& cache, const GraphReader& r,
    const catalog::IndexDefinition& ix, const std::vector<table_id_t>& tables,
    const std::function<std::shared_ptr<Index>()>& build) {
    std::vector<std::shared_ptr<const void>> current;
    for (auto t : tables) current.push_back(r.tableVersion(t));
    auto key = std::make_pair(ix.table, upper(ix.name));
    {
        std::lock_guard lock(cache.mutex);
        auto it = cache.entries.find(key);
        if (it != cache.entries.end() && it->second.options == ix.options &&
            it->second.versions.size() == current.size()) {
            bool same = true;
            for (size_t i = 0; i < current.size(); i++) {
                auto v = it->second.versions[i].lock();
                same &= v != nullptr && v == current[i];
            }
            if (same) return it->second.index;
        }
    }
    std::shared_ptr<Index> index;
    {
        gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: the database's index, not the statement's memory
        index = build();
    }
    gpu::stream().sync(); // other connections read it on their own streams
    typename IndexCache<Index>::Entry e;
    e.options = ix.options;
    for (auto& v : current) e.versions.push_back(v);
    e.index = index;
    std::lock_guard lock(cache.mutex);
    cache.entries[key] = std::move(e);
    return index;
}

template <typename Index>
void dropCached(IndexCache<Index>& cache, table_id_t table, const std::string& name) {
    std::lock_guard lock(cache.mutex);
    cache.entries.erase({table, upper(name)});
}

processor::DatabaseState& databaseOf(const TableFunctionContext& ctx) {
    if (!ctx.database) {
        throw RuntimeException("Indexes need a database.");
    }
    return *ctx.database;
}

// ---- FTS

struct FtsSpec {
    std::string table;
    std::vector<std::string> columns;
    std::string stemmer;
    std::string stopwords; // node table, file, or "" for the built-in list
};

FtsSpec ftsSpec(const catalog::Catalog& c, const catalog::IndexDefinition& ix) {
    FtsSpec s;
    const auto& t = c.getTable(ix.table);
    s.table = t.name;
    for (auto p : ix.properties) s.columns.push_back(t.findProperty(p)->name);
    s.stemmer = optionValue(ix.options, "stemmer");
    s.stopwords = optionValue(ix.options, "stopwords");
    return s;
}

// Tables whose data an FTS index depends on.
std::vector<table_id_t> ftsTables(const catalog::Catalog& c, const FtsSpec& s) {
    std::vector<table_id_t> out{c.getTable(s.table).id};
    if (const auto* st = c.findTable(s.stopwords); st && st->isNode()) out.push_back(st->id);
    return out;
}

std::shared_ptr<FtsIndex> buildFts(const GraphReader& r, const FtsSpec& spec) {
    const auto& c = r.catalog();
    const auto& table = c.getTable(spec.table);
    auto live = liveRows(r, table.id);
    std::vector<std::unique_ptr<cudf::column>> texts;
    std::vector<cudf::column_view> views;
    for (const auto& col : spec.columns) {
        texts.push_back(propertyByOffset(r, table.id, table.getProperty(col).id, live.get()));
        views.push_back(texts.back()->view());
    }
    FtsBuildOptions o;
    o.stemmer = parseStemmer(spec.stemmer);
    std::unique_ptr<cudf::column> stop;
    if (!spec.stopwords.empty()) {
        if (const auto* st = c.findTable(spec.stopwords); st && st->isNode()) {
            const catalog::PropertyDefinition* p = nullptr;
            for (const auto& q : st->properties) {
                if (q.type.id() == TypeID::STRING) {
                    p = &q;
                    break;
                }
            }
            if (!p) throw BinderException("The stopwords table needs a STRING column.");
            auto sl = liveRows(r, st->id);
            stop = propertyByOffset(r, st->id, p->id, sl.get());
        } else {
            auto ro = cudf::io::csv_reader_options::builder(cudf::io::source_info{spec.stopwords})
                          .header(-1)
                          .dtypes(std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::STRING}})
                          .build();
            auto read = cudf::io::read_csv(ro, detail::stream(), gpu::memoryResource());
            stop = std::move(read.tbl->release()[0]);
        }
        o.stopwords = stop->view();
    }
    return std::make_shared<FtsIndex>(FtsIndex::build(views, o));
}

// ---- vector

struct VectorSpec {
    std::string table;
    std::string column;
    VectorMetric metric = VectorMetric::COSINE;
};

VectorMetric parseMetric(const std::string& name) {
    auto m = upper(name);
    if (m.empty() || m == "COSINE") return VectorMetric::COSINE;
    if (m == "L2") return VectorMetric::L2;
    if (m == "L2SQ") return VectorMetric::L2SQ;
    if (m == "DOTPRODUCT") return VectorMetric::DOT_PRODUCT;
    throw BinderException("Unknown metric " + name + ".");
}

VectorSpec vectorSpec(const catalog::Catalog& c, const catalog::IndexDefinition& ix) {
    VectorSpec s;
    const auto& t = c.getTable(ix.table);
    s.table = t.name;
    s.column = t.findProperty(ix.properties.at(0))->name;
    s.metric = parseMetric(optionValue(ix.options, "metric"));
    return s;
}

std::shared_ptr<VectorIndex> buildVector(const GraphReader& r, const VectorSpec& spec) {
    const auto& table = r.catalog().getTable(spec.table);
    auto live = liveRows(r, table.id);
    auto values = propertyByOffset(r, table.id, table.getProperty(spec.column).id, live.get());
    VectorIndexOptions o;
    o.metric = spec.metric;
    return std::make_shared<VectorIndex>(VectorIndex::build(values->view(), o));
}

// The vector index as one reader sees it (incremental maintenance, XT-34): the main index, built at some
// version of the table, plus what the reader's version changed since: an exact index over the rows
// inserted or rewritten (delta) and a mask of the main index's rows that were deleted or rewritten.
struct VectorView {
    std::shared_ptr<VectorIndex> base;
    std::shared_ptr<VectorIndex> delta;          // may be null
    std::shared_ptr<const cudf::column> removed; // BOOL8 per offset; may be null
};

// Per database. The main index is rebuilt (merged) when the changes since its build pass
// max(kVectorMergeRows, a eighth of its rows), or when the change log does not reach back to its version.
// A reader on a snapshot older than the main index gets an index of its own and leaves the cache alone;
// an index built inside a write transaction is provisional (the transaction may roll back): the first
// reader that cannot reach it replaces it.
constexpr int64_t kVectorMergeRows = 4096;

struct VectorCache {
    struct Entry {
        std::string options;
        uint64_t baseVersion = 0;
        bool provisional = false;
        std::shared_ptr<VectorIndex> base;
        std::vector<std::pair<uint64_t, std::shared_ptr<const VectorView>>> views; // newest last
    };
    std::mutex mutex;
    std::map<std::pair<table_id_t, std::string>, Entry> entries;
    // Candidate masks of time filters, by (table, table version, filter): agents repeat "before T".
    std::vector<std::pair<std::string, std::shared_ptr<const cudf::column>>> masks;
    // Counters (tests, the benchmark): full builds, delta views made, batched searches run.
    std::atomic<uint64_t> builds{0}, deltas{0}, searches{0};
};

// The delta view of `base` (built at a version `changes` lead back to) for this reader; nullptr when the
// changes are large enough to merge.
std::shared_ptr<const VectorView> deltaView(const GraphReader& r, const catalog::IndexDefinition& ix,
    const VectorSpec& spec, const std::shared_ptr<VectorIndex>& base, const GraphReader::RowChanges& changes) {
    const auto property = ix.properties.at(0);
    int64_t changed = 0;
    for (const auto& [from, to] : changes.inserted) changed += static_cast<int64_t>(to - from);
    for (const auto& d : changes.deleted) changed += d->size();
    bool rewritten = false;
    for (const auto& [p, rows] : changes.updated) {
        if (p == property) {
            changed += rows->size();
            rewritten = true;
        }
    }
    if (changed > std::max<int64_t>(kVectorMergeRows, base->size() / 8)) {
        return nullptr;
    }
    auto view = std::make_shared<VectorView>();
    view->base = base;
    if (changed == 0) {
        return view;
    }
    const auto n = static_cast<int64_t>(rowsInOneColumn(r.numOffsets(ix.table), "a per-row mask of a vector index"));
    auto removed = detail::deviceVector<uint8_t>(n);
    auto wanted = detail::deviceVector<uint8_t>(n); // 1: inserted or rewritten, 2: deleted
    GG_CUDA_CHECK(cudaMemsetAsync(removed.data(), 0, n, detail::stream().get()));
    GG_CUDA_CHECK(cudaMemsetAsync(wanted.data(), 0, n, detail::stream().get()));
    uint8_t* rp = removed.data();
    uint8_t* wp = wanted.data();
    // Changes come newest first; a deletion wins over whatever else happened to the row.
    for (const auto& [from, to] : changes.inserted) {
        const int64_t first = static_cast<int64_t>(from);
        thrust::for_each(detail::policy(), thrust::make_counting_iterator<int64_t>(first),
            thrust::make_counting_iterator<int64_t>(std::min<int64_t>(static_cast<int64_t>(to), n)),
            [=] __device__(int64_t o) { wp[o] |= 1; });
    }
    for (const auto& [p, rows] : changes.updated) {
        if (p != property) continue;
        const int64_t* op = rows->view().data<int64_t>();
        thrust::for_each(detail::policy(), op, op + rows->size(), [=] __device__(int64_t o) {
            if (o >= 0 && o < n) {
                wp[o] |= 1;
                rp[o] = 1;
            }
        });
    }
    for (const auto& d : changes.deleted) {
        const int64_t* op = d->view().data<int64_t>();
        thrust::for_each(detail::policy(), op, op + d->size(), [=] __device__(int64_t o) {
            if (o >= 0 && o < n) {
                wp[o] |= 2;
                rp[o] = 1;
            }
        });
    }
    auto nodes = detail::deviceVector<int64_t>(n);
    auto end = thrust::copy_if(detail::policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), nodes.begin(), [=] __device__(int64_t o) -> bool { return wp[o] == 1; });
    const auto count = static_cast<cudf::size_type>(end - nodes.begin());
    if (count > 0) {
        nodes.resize(static_cast<size_t>(count), detail::stream());
        auto nodeColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, count, nodes.release(),
            rmm::device_buffer{}, 0);
        auto values = std::move(r.gather(ix.table, nodeColumn->view(), {property}).table->release()[0]);
        VectorIndexOptions o;
        o.metric = spec.metric;
        o.exactThreshold = std::numeric_limits<int64_t>::max();
        view->delta = std::make_shared<VectorIndex>(VectorIndex::build(values->view(), nodeColumn->view(), o));
    }
    if (rewritten || !changes.deleted.empty()) {
        view->removed = boolColumn(std::move(removed));
    }
    return view;
}

std::shared_ptr<const VectorView> vectorView(VectorCache& cache, processor::ExecContext& ec,
    const catalog::IndexDefinition& ix) {
    const auto& r = *ec.reader;
    const auto spec = vectorSpec(r.catalog(), ix);
    const uint64_t version = r.tableVersionNumber(ix.table);
    const auto key = std::make_pair(ix.table, upper(ix.name));
    const bool writer = ec.transaction != nullptr && !ec.transaction->isReadOnly();
    std::shared_ptr<VectorIndex> base;
    uint64_t baseVersion = 0;
    if (version != 0) {
        std::lock_guard lock(cache.mutex);
        auto it = cache.entries.find(key);
        if (it != cache.entries.end() && it->second.options == ix.options) {
            for (const auto& [v, view] : it->second.views) {
                if (v == version) return view;
            }
            base = it->second.base;
            baseVersion = it->second.baseVersion;
        }
    }
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: the database's index, not the statement's memory
    auto remember = [&](VectorCache::Entry& e, std::shared_ptr<const VectorView> view) {
        e.views.emplace_back(version, std::move(view));
        if (e.views.size() > 4) e.views.erase(e.views.begin());
    };
    if (base) {
        if (auto changes = r.changesSince(ix.table, baseVersion)) {
            if (auto view = deltaView(r, ix, spec, base, *changes)) {
                gpu::stream().sync(); // other connections read it on their own streams
                cache.deltas++;
                std::lock_guard lock(cache.mutex);
                auto it = cache.entries.find(key);
                if (it != cache.entries.end() && it->second.base == base) remember(it->second, view);
                return view;
            }
        }
    }
    auto view = std::make_shared<VectorView>();
    view->base = buildVector(r, spec);
    gpu::stream().sync();
    cache.builds++;
    if (version != 0) {
        std::lock_guard lock(cache.mutex);
        auto it = cache.entries.find(key);
        const bool usable = it != cache.entries.end() && it->second.options == ix.options && it->second.base != nullptr;
        // Replace the main index when there is none, when the one there may belong to a transaction that
        // rolled back, or when this reader is newer and its data is committed.
        if (!usable || it->second.provisional || (!writer && version > it->second.baseVersion)) {
            VectorCache::Entry e;
            e.options = ix.options;
            e.baseVersion = version;
            e.provisional = writer;
            e.base = view->base;
            remember(e, view);
            cache.entries[key] = std::move(e);
        }
    }
    return view;
}

void dropVectorCached(VectorCache& cache, table_id_t table, const std::string& name) {
    std::lock_guard lock(cache.mutex);
    cache.entries.erase({table, upper(name)});
    cache.masks.clear();
}

// ---- retrieval restricted in time (aiwork): candidates are the rows of a time window, or the rows valid
// at a time, as a mask of the same GPU search. The window is a Cypher predicate over the table's own
// columns, evaluated like a projected graph's (the temporal tables' VALID TIME columns for valid_at).
struct TimeFilter {
    std::string predicate; // over n; empty: none
};

// A constant as Cypher text, read as the type of the column it is compared with.
std::string timeLiteral(const std::string& function, const LogicalType& column, const Value& v) {
    auto quoted = [](const std::string& s) {
        std::string out = "'";
        for (char c : s) {
            if (c == '\'' || c == '\\') out += '\\';
            out += c;
        }
        return out + "'";
    };
    switch (v.type().id()) {
    case TypeID::INT8: case TypeID::INT16: case TypeID::INT32: case TypeID::INT64:
    case TypeID::UINT8: case TypeID::UINT16: case TypeID::UINT32: case TypeID::UINT64:
    case TypeID::FLOAT: case TypeID::DOUBLE:
        return v.toString();
    case TypeID::DATE: return "date(" + quoted(v.toString()) + ")";
    case TypeID::STRING:
        if (column.id() == TypeID::DATE) return "date(" + quoted(v.str()) + ")";
        if (column.id() == TypeID::STRING) return quoted(v.str());
        return "timestamp(" + quoted(v.str()) + ")";
    default:
        if (v.type().toString().rfind("TIMESTAMP", 0) == 0) return "timestamp(" + quoted(v.toString()) + ")";
        throw BinderException(function + ": a time must be a number, a DATE, a TIMESTAMP or a STRING holding one.");
    }
}

const std::vector<std::string> kTimeArguments{"TIME", "AFTER", "BEFORE", "VALID_AT"};

// time := 'column', after := a, before := b: rows with a <= column < b (either bound may be left out;
// without time the table's EVENT TIME column).
// valid_at := t: rows of a table with VALID TIME whose period holds t (vf <= t < vt, an open end is NULL).
TimeFilter parseTimeFilter(const std::string& function, const Args& a, const catalog::TableEntry& table) {
    TimeFilter f;
    auto both = [&](const std::string& more) { f.predicate += (f.predicate.empty() ? "" : " AND ") + more; };
    const auto* after = a.named("AFTER");
    const auto* before = a.named("BEFORE");
    // The window is over the named column, or over the table's EVENT TIME column (guide/10 TD-01).
    auto column = a.text("TIME", "");
    if (column.empty() && (after || before) && table.temporal.hasEventTime()) {
        column = table.findProperty(table.temporal.eventTime)->name;
    }
    if ((after || before) && column.empty()) {
        throw BinderException(function + ": after / before need time := 'column' (" + table.name + " has no EVENT TIME).");
    }
    if (!column.empty()) {
        const auto& p = table.getProperty(column);
        if (after) both("n." + quoteName(p.name) + " >= " + timeLiteral(function, p.type, *after));
        if (before) both("n." + quoteName(p.name) + " < " + timeLiteral(function, p.type, *before));
    }
    if (const auto* at = a.named("VALID_AT")) {
        if (!table.temporal.hasValidTime()) {
            throw BinderException(function + ": valid_at needs a table with VALID TIME; " + table.name + " has none.");
        }
        const auto& from = *table.findProperty(table.temporal.validFrom);
        const auto& to = *table.findProperty(table.temporal.validTo);
        const auto t = timeLiteral(function, from.type, *at);
        both("n." + quoteName(from.name) + " <= " + t + " AND (n." + quoteName(to.name) + " IS NULL OR n." +
             quoteName(to.name) + " > " + t + ")");
    }
    return f;
}

std::shared_ptr<const cudf::column> timeMask(VectorCache& cache, processor::ExecContext& ec, table_id_t table,
    const TimeFilter& filter) {
    if (filter.predicate.empty()) {
        return nullptr;
    }
    const auto version = ec.reader->tableVersionNumber(table);
    const auto key = std::to_string(table) + '/' + std::to_string(version) + '/' + filter.predicate;
    if (version != 0) {
        std::lock_guard lock(cache.mutex);
        for (const auto& [k, mask] : cache.masks) {
            if (k == key) return mask;
        }
    }
    const auto& entry = ec.reader->catalog().getTable(table);
    auto predicate = bindTablePredicate(ec.reader->catalog(), entry, filter.predicate);
    std::shared_ptr<const cudf::column> mask;
    {
        gpu::QueryMemoryScope shared(nullptr);
        mask = evaluatePredicate(ec, &predicate, table);
        gpu::stream().sync();
    }
    if (version != 0) {
        std::lock_guard lock(cache.mutex);
        cache.masks.emplace_back(key, mask);
        if (cache.masks.size() > 8) cache.masks.erase(cache.masks.begin());
    }
    return mask;
}

// ---- retrieval calls: what QUERY_VECTOR_INDEX, QUERY_FTS_INDEX and QUERY_HYBRID_INDEX share, for one
// query, a list of queries in one statement, or the parameter sets of a batch.

// Query vectors flattened on the host (KERN-E7: taken from the Values once, at bind; a batch keeps these
// arrays instead of a copy of its list of Values).
struct HostVectors {
    std::vector<double> data;
    std::vector<int32_t> offsets{0};
};

HostVectors flattenVectors(const std::string& function, const std::vector<const Value*>& vectors) {
    HostVectors h;
    h.offsets.reserve(vectors.size() + 1);
    for (const auto* v : vectors) {
        if (v->isNull() || (v->type().id() != TypeID::LIST && v->type().id() != TypeID::ARRAY)) {
            throw BinderException(function + " expects a query vector.");
        }
        if (h.data.empty()) h.data.reserve(vectors.size() * v->children().size());
        for (const auto& c : v->children()) {
            if (c.isNull()) throw BinderException(function + ": a query vector has a NULL element.");
            h.data.push_back(numberOf(c));
        }
        if (h.data.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw BinderException(function + ": too many query vectors for one call.");
        }
        h.offsets.push_back(static_cast<int32_t>(h.data.size()));
    }
    return h;
}

// Query vectors as one LIST<FLOAT64> column, row i = vector i, in one copy to the device.
std::unique_ptr<cudf::column> vectorsColumn(const HostVectors& h) {
    const auto rows = static_cast<cudf::size_type>(h.offsets.size() - 1);
    auto mr = gpu::memoryResource();
    auto child = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::FLOAT64},
        static_cast<cudf::size_type>(h.data.size()),
        rmm::device_buffer(h.data.data(), h.data.size() * sizeof(double), detail::stream(), mr), rmm::device_buffer{}, 0);
    auto offsetColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, rows + 1,
        rmm::device_buffer(h.offsets.data(), h.offsets.size() * sizeof(int32_t), detail::stream(), mr), rmm::device_buffer{}, 0);
    return cudf::make_lists_column(rows, std::move(offsetColumn), std::move(child), 0, rmm::device_buffer{});
}

std::unique_ptr<cudf::column> vectorsColumn(const std::string& function, const std::vector<const Value*>& vectors) {
    return vectorsColumn(flattenVectors(function, vectors));
}

std::unique_ptr<cudf::column> textsColumn(const std::vector<std::string>& texts) {
    Schema qs;
    qs.add("q", TypeID::STRING);
    std::vector<std::vector<Value>> rows;
    for (const auto& t : texts) rows.push_back({Value(t)});
    return std::move(processor::chunkFromRows(qs, rows).table->release()[0]);
}

// The elements of a list argument (QUERY_*_BATCH).
std::vector<const Value*> listElements(const std::string& function, const Value& v, const char* what) {
    if (v.isNull() || (v.type().id() != TypeID::LIST && v.type().id() != TypeID::ARRAY)) {
        throw BinderException(function + " expects a list of " + what + ".");
    }
    std::vector<const Value*> out;
    for (const auto& c : v.children()) out.push_back(&c);
    return out;
}

struct VectorCall {
    catalog::IndexDefinition ix;
    int64_t k = 0;
    int64_t efs = 200;
    std::shared_ptr<const GraphSpec> graph;
    TimeFilter time;
    std::shared_ptr<VectorCache> cache;
};

// One batched GPU search for every query row: (query INT32, node INTERNAL_ID, distance), per query
// nearest first.
std::unique_ptr<cudf::table> runVector(processor::ExecContext& ec, const VectorCall& c, cudf::column_view queries) {
    auto view = vectorView(*c.cache, ec, c.ix);
    ec.checkInterrupt(); // G-5: building the index may have taken a while
    c.cache->searches++;
    const auto tableId = c.ix.table;
    std::unique_ptr<cudf::column> filter;
    if (c.graph) {
        auto it = c.graph->predicates.find(tableId);
        if (it != c.graph->predicates.end()) {
            filter = evaluatePredicate(ec, it->second.get(), tableId);
        }
    }
    const auto window = timeMask(*c.cache, ec, tableId, c.time);
    if (window && filter) {
        filter = cudf::binary_operation(filter->view(), window->view(), cudf::binary_operator::NULL_LOGICAL_AND,
            cudf::data_type{cudf::type_id::BOOL8}, detail::stream());
    }
    VectorIndex::SearchOptions o;
    if (filter) {
        o.filter = maskView(filter->view());
    } else if (window) {
        o.filter = maskView(window->view());
    }
    o.removed = view->removed ? maskView(view->removed->view()) : MaskView{};
    o.delta = view->delta.get();
    o.table = static_cast<int32_t>(tableId);
    o.efSearch = c.efs;
    o.deterministic = ec.deterministic;
    return runQuerySlices(ec, queries, RETRIEVAL_SLICE_ROWS,
        [&](cudf::column_view slice) { return view->base->search(slice, c.k, o); });
}

struct FtsCall {
    catalog::IndexDefinition ix;
    FtsQueryOptions options;
    std::shared_ptr<IndexCache<FtsIndex>> cache;
};

std::shared_ptr<FtsIndex> ftsIndexOf(processor::ExecContext& ec, const FtsCall& c) {
    const auto& catalog = ec.reader->catalog();
    auto spec = ftsSpec(catalog, c.ix);
    return cachedIndex<FtsIndex>(*c.cache, *ec.reader, c.ix, ftsTables(catalog, spec),
        [&] { return buildFts(*ec.reader, spec); });
}

// (query INT32, node INTERNAL_ID, score), per query best first.
std::unique_ptr<cudf::table> runFts(processor::ExecContext& ec, const FtsCall& c, cudf::column_view queries) {
    auto options = c.options;
    options.table = static_cast<int32_t>(c.ix.table);
    auto index = ftsIndexOf(ec, c);
    ec.checkInterrupt(); // G-5: building the index may have taken a while
    return runQuerySlices(ec, queries, RETRIEVAL_SLICE_ROWS,
        [&](cudf::column_view slice) { return index->query(slice, options); });
}

// How the query column of the hits leaves a retrieval function.
enum class QueryColumn { NONE, BATCH };

Chunk hitsChunk(std::unique_ptr<cudf::table> hits, const Schema& schema, QueryColumn mode) {
    auto columns = hits->release();
    std::vector<std::unique_ptr<cudf::column>> out;
    if (mode == QueryColumn::BATCH) {
        out.push_back(cudf::cast(columns[0]->view(), cudf::data_type{cudf::type_id::INT64}, detail::stream()));
    }
    out.push_back(std::move(columns[1]));
    out.push_back(std::move(columns[2]));
    Schema full;
    if (mode == QueryColumn::BATCH) {
        // The same function serves a batch (the planner's batch column) and a list of queries in one
        // statement (a `query` column the caller sees): the bound schema says which.
        full.add(schema.size() == 3 ? schema.names[0] : std::string(processor::BATCH_COLUMN), TypeID::INT64);
    }
    for (size_t i = schema.size() == 3 ? 1 : 0; i < schema.size(); i++) full.add(schema.names[i], schema.types[i]);
    return processor::makeChunk(std::make_unique<cudf::table>(std::move(out)), full);
}

// Reciprocal rank fusion of two hit lists on the device (RG-01 as one operation): a hit scores
// 1 / (c + rank) in each list it is in, rank() semantics (ties share the smaller rank); per query the
// `top` best sums of the k best of each list, ties by node. `candidates` (optional) drops keyword hits outside a time filter before they are
// ranked. Both inputs: (query INT32, node INT64, value), per query best first. Two waits.
std::unique_ptr<cudf::table> fuseRanks(cudf::table_view vectorHits, cudf::table_view keywordHits, int64_t k,
    int64_t top, double c, MaskView candidates) {
    const int64_t nv = vectorHits.num_rows(), nf = keywordHits.num_rows(), total = nv + nf;
    auto outQuery = detail::deviceVector<int32_t>(0);
    auto outNode = detail::deviceVector<int64_t>(0);
    auto outScore = detail::deviceVector<double>(0);
    if (total > 0 && k > 0) {
        auto query = detail::deviceVector<int32_t>(total);
        auto node = detail::deviceVector<int64_t>(total);
        auto score = detail::deviceVector<double>(total); // < 0: no row
        int32_t* qp = query.data();
        int64_t* np = node.data();
        double* sp = score.data();
        const int32_t* vq = vectorHits.column(0).data<int32_t>();
        const int64_t* vn = vectorHits.column(1).data<int64_t>();
        const double* vd = vectorHits.column(2).data<double>();
        const int32_t* fq = keywordHits.column(0).data<int32_t>();
        const int64_t* fn = keywordHits.column(1).data<int64_t>();
        const double* fs = keywordHits.column(2).data<double>();
        // Keyword hits inside the filter, counted along the list: a hit's rank only looks at those.
        auto passed = detail::deviceVector<int32_t>(nf + 1);
        int32_t* pp = passed.data();
        thrust::for_each(detail::policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(nf + 1), [=] __device__(int64_t i) {
                pp[i] = i < nf && candidates.test(internalIdOffset(fn[i])) ? 1 : 0;
            });
        thrust::exclusive_scan(detail::policy(), passed.begin(), passed.end(), passed.begin());
        thrust::for_each(detail::policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(total), [=] __device__(int64_t i) {
                if (i < nv) {
                    // At most k rows per query: look back for the first row of the tie.
                    int64_t first = i;
                    while (first > 0 && vq[first - 1] == vq[i] && vd[first - 1] == vd[i]) first--;
                    int64_t start = first;
                    while (start > 0 && vq[start - 1] == vq[i]) start--;
                    qp[i] = vq[i];
                    np[i] = vn[i];
                    sp[i] = 1.0 / (c + static_cast<double>(first - start + 1));
                    return;
                }
                const int64_t j = i - nv;
                qp[i] = fq[j];
                np[i] = fn[j];
                if (pp[j + 1] == pp[j]) {
                    sp[i] = -1.0; // outside the filter
                    return;
                }
                // The first row of this query: binary search on the query column (sorted).
                int64_t lo = 0, hi = j;
                while (lo < hi) {
                    const int64_t mid = (lo + hi) / 2;
                    if (fq[mid] < fq[j]) lo = mid + 1; else hi = mid;
                }
                int64_t first = j;
                while (first > lo && fs[first - 1] == fs[j]) first--;
                // Ties share the rank of their first row; the list is cut by position, after the filter.
                const int64_t before = pp[first] - pp[lo];
                sp[i] = pp[j] - pp[lo] < k ? 1.0 / (c + static_cast<double>(before + 1)) : -1.0;
            });
        // Rows of one (query, node) next to each other: at most one from each list.
        auto rows = thrust::make_zip_iterator(query.begin(), node.begin(), score.begin());
        thrust::sort(detail::policy(), rows, rows + total, [] __device__(const auto& x, const auto& y) -> bool {
            if (cuda::std::get<0>(x) != cuda::std::get<0>(y)) return cuda::std::get<0>(x) < cuda::std::get<0>(y);
            if (cuda::std::get<1>(x) != cuda::std::get<1>(y)) return cuda::std::get<1>(x) < cuda::std::get<1>(y);
            return cuda::std::get<2>(x) > cuda::std::get<2>(y); // a dropped row after a kept one
        });
        auto fused = detail::deviceVector<double>(total);
        double* fp = fused.data();
        thrust::for_each(detail::policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(total), [=] __device__(int64_t i) {
                const bool second = i > 0 && qp[i - 1] == qp[i] && np[i - 1] == np[i];
                if (second || sp[i] < 0) {
                    fp[i] = -1.0;
                    return;
                }
                const bool pair = i + 1 < total && qp[i + 1] == qp[i] && np[i + 1] == np[i] && sp[i + 1] >= 0;
                fp[i] = sp[i] + (pair ? sp[i + 1] : 0.0);
            });
        auto ranked = thrust::make_zip_iterator(query.begin(), fused.begin(), node.begin());
        thrust::sort(detail::policy(), ranked, ranked + total, [] __device__(const auto& x, const auto& y) -> bool {
            if (cuda::std::get<0>(x) != cuda::std::get<0>(y)) return cuda::std::get<0>(x) < cuda::std::get<0>(y);
            if (cuda::std::get<1>(x) != cuda::std::get<1>(y)) return cuda::std::get<1>(x) > cuda::std::get<1>(y);
            return cuda::std::get<2>(x) < cuda::std::get<2>(y);
        });
        auto position = detail::deviceVector<int32_t>(total);
        int32_t* op = position.data();
        thrust::for_each(detail::policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(total), [=] __device__(int64_t i) {
                int64_t lo = 0, hi = i;
                while (lo < hi) {
                    const int64_t mid = (lo + hi) / 2;
                    if (qp[mid] < qp[i]) lo = mid + 1; else hi = mid;
                }
                op[i] = fp[i] >= 0 && i - lo < top ? 1 : 0;
            });
        thrust::inclusive_scan(detail::policy(), position.begin(), position.end(), position.begin());
        int32_t kept = 0;
        GG_CUDA_CHECK(cudaMemcpyAsync(&kept, position.data() + (total - 1), sizeof(int32_t), cudaMemcpyDeviceToHost,
            detail::stream().get()));
        detail::stream().sync();
        outQuery = detail::deviceVector<int32_t>(kept);
        outNode = detail::deviceVector<int64_t>(kept);
        outScore = detail::deviceVector<double>(kept);
        int32_t* oq = outQuery.data();
        int64_t* on = outNode.data();
        double* os = outScore.data();
        thrust::for_each(detail::policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(total), [=] __device__(int64_t i) {
                const int32_t before = i > 0 ? op[i - 1] : 0;
                if (op[i] != before) {
                    oq[before] = qp[i];
                    on[before] = np[i];
                    os[before] = fp[i];
                }
            });
        detail::stream().sync(); // the inputs and work arrays are freed when this returns
    }
    auto column = [](auto&& v, cudf::type_id id) {
        const auto size = static_cast<cudf::size_type>(v.size());
        return std::make_unique<cudf::column>(cudf::data_type{id}, size, v.release(), rmm::device_buffer{}, 0);
    };
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(column(std::move(outQuery), cudf::type_id::INT32));
    cols.push_back(column(std::move(outNode), cudf::type_id::INT64));
    cols.push_back(column(std::move(outScore), cudf::type_id::FLOAT64));
    return std::make_unique<cudf::table>(std::move(cols));
}

// Arguments that must be the same in every parameter set of a batch for one piece of GPU work to answer
// all of them: every argument but those at `varying`.
bool sameBut(const std::vector<std::vector<Value>>& sets, const std::vector<size_t>& varying) {
    for (size_t s = 1; s < sets.size(); s++) {
        if (sets[s].size() != sets[0].size()) return false;
        for (size_t i = 0; i < sets[s].size(); i++) {
            if (std::find(varying.begin(), varying.end(), i) != varying.end()) continue;
            if (sets[s][i].isNull() != sets[0][i].isNull()) return false;
            if (!sets[s][i].isNull() && !(sets[s][i] == sets[0][i])) return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ registration

void registerGraphFunctions() {
    using processor::registerTableFunction;
    // TF-05: the graph is what the query returns, whenever an algorithm runs on it.
    registerTableFunction({"PROJECT_GRAPH_CYPHER", 2, 2,
        [](const std::vector<Value>& args, const TableFunctionContext& ctx) {
            if (args[0].type().id() != TypeID::STRING || args[1].type().id() != TypeID::STRING) {
                throw BinderException("PROJECT_GRAPH_CYPHER expects a graph name and a query.");
            }
            if (!ctx.graphs) {
                throw BinderException("Projected graphs are not available here.");
            }
            processor::ProjectedGraph g;
            g.name = args[0].str();
            g.cypher = args[1].str();
            auto bound = bindCypherProjection(*ctx.catalog, g.cypher);
            g.nodeTables = bound.nodeTables;
            g.relTables = bound.relTables;
            if (ctx.graphs->find(g.name)) {
                throw BinderException("Projected graph " + g.name + " already exists.");
            }
            auto* graphs = ctx.graphs;
            BoundTableFunction f;
            f.name = "PROJECT_GRAPH_CYPHER";
            f.estimatedRows = 0;
            f.produce = [graphs, g](processor::ExecContext&) {
                graphs->add(g);
                return Chunk{std::make_unique<cudf::table>(), {}, {}};
            };
            return f;
        }});

    // AP-10: the adjacency of a projected graph, see creekdb/graph_export.h.
    registerTableFunction({"GRAPH_EXPORT", 1, 2,
        [](const std::vector<Value>& args, const TableFunctionContext& ctx) {
            if (args[0].type().id() != TypeID::STRING ||
                (args.size() > 1 && args[1].type().id() != TypeID::STRING)) {
                throw BinderException("GRAPH_EXPORT expects a projected graph name and a weight property.");
            }
            auto spec = std::make_shared<const GraphSpec>(graphSpec(ctx, args[0].str()));
            const std::string weight = args.size() > 1 ? args[1].str() : "";
            Schema schema;
            schema.add("export_id", TypeID::INT64);
            schema.add("num_vertices", TypeID::INT64);
            schema.add("num_edges", TypeID::INT64);
            BoundTableFunction f;
            f.name = "GRAPH_EXPORT";
            f.schema = schema;
            f.estimatedRows = 1;
            f.produce = [spec, weight, schema](processor::ExecContext& ec) {
                GraphExport g = makeExport(resolve(ec, *spec, weight));
                const Value vertices(g.numVertices), edges(g.numEdges);
                const Value id(rememberExport(std::move(g)));
                return processor::chunkFromRows(schema, {{id, vertices, edges}});
            };
            return f;
        }});

    // XT-10 PAGE_RANK(graph, dampingFactor := 0.85, maxIterations := 20, tolerance := 1e-7,
    // normalizeInitial := true)
    registerAlgorithm({"PAGE_RANK", "PR"},
        {"DAMPINGFACTOR", "MAXITERATIONS", "TOLERANCE", "NORMALIZEINITIAL"},
        {{"rank", TypeID::DOUBLE}}, [](const AlgoGraph& g, const Args& a) {
            PageRankOptions o;
            o.dampingFactor = a.number("DAMPINGFACTOR", o.dampingFactor);
            o.maxIterations = a.integerIn("MAXITERATIONS", o.maxIterations, 0, limits::MAX_ALGORITHM_ITERATIONS);
            o.tolerance = a.number("TOLERANCE", o.tolerance);
            o.normalizeInitial = a.boolean("NORMALIZEINITIAL", o.normalizeInitial);
            return pageRank(g, o);
        });
    registerAlgorithm({"WEAKLY_CONNECTED_COMPONENTS", "WCC"}, {"MAXITERATIONS"},
        {{"group_id", TypeID::INT64}},
        [](const AlgoGraph& g, const Args&) { return weaklyConnectedComponents(g); });
    registerAlgorithm({"STRONGLY_CONNECTED_COMPONENTS", "SCC", "STRONGLY_CONNECTED_COMPONENTS_KOSARAJU",
                          "SCC_KO"},
        {"MAXITERATIONS"}, {{"group_id", TypeID::INT64}},
        [](const AlgoGraph& g, const Args&) { return stronglyConnectedComponents(g); });
    registerAlgorithm({"K_CORE_DECOMPOSITION", "KCORE"}, {}, {{"k_degree", TypeID::INT64}},
        [](const AlgoGraph& g, const Args&) { return kCoreDecomposition(g); });
    // LOUVAIN(graph, maxPhases := 20, maxIterations := 20)
    registerAlgorithm({"LOUVAIN"}, {"MAXPHASES", "MAXITERATIONS"}, {{"louvain_id", TypeID::INT64}},
        [](const AlgoGraph& g, const Args& a) {
            LouvainOptions o;
            o.maxLevels = a.integerIn("MAXPHASES", o.maxLevels, 0, limits::MAX_ALGORITHM_ITERATIONS);
            return louvain(g, o);
        });

    // XT-16 SPANNING_FOREST(graph, weightProperty := 'w', variant := 'min' | 'max')
    for (const char* name : {"SPANNING_FOREST", "SF"}) {
        registerTableFunction({name, 1, 3,
            [name](const std::vector<Value>& values, const TableFunctionContext& ctx) {
                Args a(upper(name), values, ctx, 1, {"WEIGHTPROPERTY", "VARIANT"});
                auto spec = std::make_shared<const GraphSpec>(
                    graphSpec(ctx, a.string(0, "a projected graph name")));
                std::string weight = a.text("WEIGHTPROPERTY", "");
                auto variant = upper(a.text("VARIANT", "MIN"));
                if (variant != "MIN" && variant != "MAX") {
                    throw BinderException("SPANNING_FOREST variant must be 'min' or 'max'.");
                }
                bool maximum = variant == "MAX";
                Schema s;
                s.add("src", TypeID::INTERNAL_ID);
                s.add("dst", TypeID::INTERNAL_ID);
                s.add("rel", TypeID::INTERNAL_ID);
                s.add("weight", TypeID::DOUBLE);
                s.add("forest_id", TypeID::INT64);
                BoundTableFunction b;
                b.name = upper(name);
                b.schema = s;
                b.nodeColumns["src"] = spec->graph.nodeTables;
                b.nodeColumns["dst"] = spec->graph.nodeTables;
                b.produce = [spec, weight, maximum, s](processor::ExecContext& ec) {
                    auto resolved = resolve(ec, *spec, weight);
                    auto t = spanningForest(resolved.graph, resolved.edges, maximum);
                    return processor::makeChunk(std::move(t), s);
                };
                return b;
            }});
    }

    // ---- full-text search
    // CREATE_FTS_INDEX(table, name, [columns], stemmer := 'english', stopwords := table | file)
    TableFunction createFts{"CREATE_FTS_INDEX", 3, 5,
        [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
            Args a("CREATE_FTS_INDEX", values, ctx, 3, {"STEMMER", "STOPWORDS"});
            auto tableName = a.string(0, "a table name");
            auto name = a.string(1, "an index name");
            auto columns = stringList(a.at(2), "column names");
            auto stemmer = a.text("STEMMER", "english");
            auto stopwords = a.text("STOPWORDS", "");
            parseStemmer(stemmer);
            const auto& t = ctx.catalog->getTable(tableName);
            if (!t.isNode()) throw BinderException("FTS indexes are on node tables.");
            if (ctx.catalog->findIndex(t.id, name)) {
                throw BinderException("Index " + name + " already exists in table " + t.name + ".");
            }
            catalog::IndexDefinition ix;
            ix.name = name;
            ix.table = t.id;
            ix.indexType = "FTS";
            std::string list;
            for (const auto& c : columns) {
                const auto& p = t.getProperty(c);
                if (p.type.id() != TypeID::STRING) {
                    throw BinderException(
                        "Full text search index can only be built on string properties.");
                }
                ix.properties.push_back(p.id);
                list += (list.empty() ? "" : ", ") + quoteString(p.name);
            }
            ix.options = "CALL CREATE_FTS_INDEX(" + quoteString(t.name) + ", " + quoteString(name) +
                         ", [" + list + "], stemmer := " + quoteString(stemmer) +
                         (stopwords.empty() ? "" : ", stopwords := " + quoteString(stopwords)) + ")";
            auto cache = databaseOf(ctx).get<IndexCache<FtsIndex>>("graph.fts");
            BoundTableFunction b;
            b.name = "CREATE_FTS_INDEX";
            b.schema = resultSchema();
            b.estimatedRows = 1;
            b.produce = [ix, cache](processor::ExecContext& ec) {
                writeTransaction(ec).catalogForWrite().createIndex(ix);
                const auto& c = ec.reader->catalog();
                auto spec = ftsSpec(c, ix);
                cachedIndex<FtsIndex>(*cache, *ec.reader, ix, ftsTables(c, spec),
                    [&] { return buildFts(*ec.reader, spec); });
                return resultMessage("Index " + ix.name + " has been created.");
            };
            return b;
        }};
    createFts.writes = true;
    registerTableFunction(std::move(createFts));
    // QUERY_FTS_INDEX(table, name, query, conjunctive := false, K := 1.2, B := 0.75, TOP := all)
    {
        static const std::vector<std::string> names{"CONJUNCTIVE", "K", "B", "TOP"};
        auto parse = [](const std::string& fn, const Args& a, const TableFunctionContext& ctx) {
            FtsCall c;
            c.options.conjunctive = a.boolean("CONJUNCTIVE", false);
            c.options.k = a.number("K", c.options.k);
            c.options.b = a.number("B", c.options.b);
            // BM25: K >= 0 and B in [0, 1], else scores can be NaN, infinite or negative.
            if (!std::isfinite(c.options.k) || !(c.options.k >= 0)) {
                throw BinderException(fn + ": K must be a finite number >= 0.");
            }
            if (!(c.options.b >= 0 && c.options.b <= 1)) {
                throw BinderException(fn + ": B must be between 0 and 1.");
            }
            c.options.top = static_cast<int64_t>(a.number("TOP", -1));
            c.ix = findIndex(*ctx.catalog, a.string(0, "a table name"), a.string(1, "an index name"), "FTS");
            c.cache = databaseOf(ctx).get<IndexCache<FtsIndex>>("graph.fts");
            return c;
        };
        auto bound = [](const char* fn, const FtsCall& c, bool queryColumn) {
            BoundTableFunction b;
            b.name = fn;
            if (queryColumn) b.schema.add("query", TypeID::INT64);
            b.schema.add("node", TypeID::INTERNAL_ID);
            b.schema.add("score", TypeID::DOUBLE);
            b.nodeColumns["node"] = {c.ix.table};
            if (c.options.top > 0) b.estimatedRows = static_cast<double>(c.options.top); // ml hook (RG-01)
            return b;
        };
        TableFunction one{"QUERY_FTS_INDEX", 3, 7,
            [parse, bound](const std::vector<Value>& values, const TableFunctionContext& ctx) {
                Args a("QUERY_FTS_INDEX", values, ctx, 3, names);
                // A parameter's value is not known at PREPARE (NULL here); execution binds again.
                auto query = ctx.deferred && a.at(2).isNull() ? std::string() : a.string(2, "a query string");
                auto call = parse("QUERY_FTS_INDEX", a, ctx);
                auto b = bound("QUERY_FTS_INDEX", call, false);
                if (ctx.deferred) {
                    // A batch that cannot bind as one fails here and runs set by set, each bound with its values.
                    b.produce = [](processor::ExecContext&) -> Chunk {
                        throw InternalException("QUERY_FTS_INDEX: executed without its parameters");
                    };
                    return b;
                }
                b.produce = [call, query, schema = b.schema](processor::ExecContext& ec) {
                    auto qc = textsColumn({query});
                    return hitsChunk(runFts(ec, call, qc->view()), schema, QueryColumn::NONE);
                };
                return b;
            }};
        // aiwork: the parameter sets of a batch differ in the query text only: one batched BM25 query.
        one.bindBatch = [parse, bound](const std::vector<std::vector<Value>>& sets,
                            const TableFunctionContext& ctx) -> std::optional<BoundTableFunction> {
            if (!sameBut(sets, {2})) return std::nullopt;
            Args a("QUERY_FTS_INDEX", sets.at(0), ctx, 3, names);
            auto call = parse("QUERY_FTS_INDEX", a, ctx);
            auto texts = std::make_shared<std::vector<std::string>>();
            for (const auto& set : sets) {
                Args each("QUERY_FTS_INDEX", set, ctx, 3, names);
                texts->push_back(each.string(2, "a query string"));
            }
            auto b = bound("QUERY_FTS_INDEX", call, false);
            b.produce = [call, texts, schema = b.schema](processor::ExecContext& ec) {
                auto qc = textsColumn(*texts);
                return hitsChunk(runFts(ec, call, qc->view()), schema, QueryColumn::BATCH);
            };
            return b;
        };
        registerTableFunction(std::move(one));
        // QUERY_FTS_INDEX_BATCH(table, name, [queries], ...): every query of the list in one batched BM25
        // query; `query` is the position in the list (from 0).
        registerTableFunction({"QUERY_FTS_INDEX_BATCH", 3, 7,
            [parse, bound](const std::vector<Value>& values, const TableFunctionContext& ctx) {
                Args a("QUERY_FTS_INDEX_BATCH", values, ctx, 3, names);
                auto call = parse("QUERY_FTS_INDEX_BATCH", a, ctx);
                auto b = bound("QUERY_FTS_INDEX_BATCH", call, true);
                if (ctx.deferred && a.at(2).isNull()) {
                    b.produce = [](processor::ExecContext&) -> Chunk {
                        throw InternalException("QUERY_FTS_INDEX_BATCH: executed without its parameters");
                    };
                    return b;
                }
                auto texts = std::make_shared<std::vector<std::string>>();
                for (const auto* v : listElements("QUERY_FTS_INDEX_BATCH", a.at(2), "query strings")) {
                    if (v->isNull() || v->type().id() != TypeID::STRING) {
                        throw BinderException("QUERY_FTS_INDEX_BATCH expects a list of query strings.");
                    }
                    texts->push_back(v->str());
                }
                if (b.estimatedRows > 0) b.estimatedRows *= static_cast<double>(std::max<size_t>(1, texts->size()));
                b.produce = [call, texts, schema = b.schema](processor::ExecContext& ec) {
                    auto qc = textsColumn(*texts);
                    return hitsChunk(runFts(ec, call, qc->view()), schema, QueryColumn::BATCH);
                };
                return b;
            }});
    }
    TableFunction dropFts{"DROP_FTS_INDEX", 2, 2,
        [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
            Args a("DROP_FTS_INDEX", values, ctx, 2, {});
            auto ix = findIndex(*ctx.catalog, a.string(0, "a table name"), a.string(1, "an index name"),
                "FTS");
            auto cache = databaseOf(ctx).get<IndexCache<FtsIndex>>("graph.fts");
            BoundTableFunction b;
            b.name = "DROP_FTS_INDEX";
            b.schema = resultSchema();
            b.estimatedRows = 1;
            b.produce = [ix, cache](processor::ExecContext& ec) {
                writeTransaction(ec).catalogForWrite().dropIndex(ix.table, ix.name);
                dropCached(*cache, ix.table, ix.name);
                return resultMessage("Index " + ix.name + " has been dropped.");
            };
            return b;
        }};
    dropFts.writes = true;
    registerTableFunction(std::move(dropFts));

    // ---- vector search
    // CREATE_VECTOR_INDEX(table, name, column, mu, ml, pu, metric := 'cosine', efc, cache_embeddings)
    TableFunction createVector{"CREATE_VECTOR_INDEX", 3, 9,
        [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
            Args a("CREATE_VECTOR_INDEX", values, ctx, 3,
                {"MU", "ML", "PU", "METRIC", "EFC", "CACHE_EMBEDDINGS"});
            auto tableName = a.string(0, "a table name");
            auto name = a.string(1, "an index name");
            auto column = a.string(2, "a column name");
            auto metric = a.text("METRIC", "cosine");
            parseMetric(metric);
            const auto& t = ctx.catalog->getTable(tableName);
            if (!t.isNode()) throw BinderException("Vector indexes are on node tables.");
            const auto& p = t.getProperty(column);
            auto child = (p.type.id() == TypeID::ARRAY || p.type.id() == TypeID::LIST)
                             ? p.type.childType().id()
                             : TypeID::ANY;
            if (child != TypeID::FLOAT && child != TypeID::DOUBLE) {
                throw BinderException("VECTOR_INDEX only supports FLOAT/DOUBLE ARRAY columns.");
            }
            if (ctx.catalog->findIndex(t.id, name)) {
                throw BinderException("Index " + name + " already exists in table " + t.name + ".");
            }
            catalog::IndexDefinition ix;
            ix.name = name;
            ix.table = t.id;
            ix.indexType = "HNSW";
            ix.properties = {p.id};
            ix.options = "CALL CREATE_VECTOR_INDEX(" + quoteString(t.name) + ", " + quoteString(name) +
                         ", " + quoteString(p.name) + ", metric := " + quoteString(metric) + ")";
            auto cache = databaseOf(ctx).get<VectorCache>("graph.vector");
            BoundTableFunction b;
            b.name = "CREATE_VECTOR_INDEX";
            b.schema = resultSchema();
            b.estimatedRows = 0;
            b.produce = [ix, cache](processor::ExecContext& ec) {
                writeTransaction(ec).catalogForWrite().createIndex(ix);
                vectorView(*cache, ec, ix);
                return processor::makeEmptyChunk(resultSchema());
            };
            return b;
        }};
    createVector.writes = true;
    registerTableFunction(std::move(createVector));
    {
        // QUERY_VECTOR_INDEX(table or projected graph, name, vector, K, efs := 200, time := 'column',
        // after := a, before := b, valid_at := t): with a projected graph, only its nodes (predicate) are
        // candidates (XT-33); the time arguments restrict the candidates to a window of a column, or to the
        // rows valid at a time (aiwork).
        static const std::vector<std::string> names{"EFS", "TIME", "AFTER", "BEFORE", "VALID_AT"};
        auto parse = [](const std::string& fn, const Args& a, const TableFunctionContext& ctx) {
            VectorCall c;
            auto first = a.string(0, "a table or projected graph name");
            auto name = a.string(1, "an index name");
            c.k = ctx.deferred && a.at(3).isNull() ? 0 : static_cast<int64_t>(numberOf(a.at(3)));
            c.efs = static_cast<int64_t>(a.number("EFS", 200));
            std::string tableName = first;
            if (ctx.graphs && ctx.graphs->find(first) && !ctx.catalog->findTable(first)) {
                c.graph = std::make_shared<const GraphSpec>(graphSpec(ctx, first));
                tableName.clear();
                for (auto t : c.graph->graph.nodeTables) {
                    if (ctx.catalog->findIndex(t, name)) tableName = ctx.catalog->getTable(t).name;
                }
                if (tableName.empty()) {
                    throw BinderException("Projected graph " + first + " has no index " + name + ".");
                }
            }
            c.ix = findIndex(*ctx.catalog, tableName, name, "HNSW");
            c.time = parseTimeFilter(fn, a, ctx.catalog->getTable(c.ix.table));
            c.cache = databaseOf(ctx).get<VectorCache>("graph.vector");
            return c;
        };
        auto bound = [](const char* fn, const VectorCall& c, bool queryColumn) {
            BoundTableFunction b;
            b.name = fn;
            if (queryColumn) b.schema.add("query", TypeID::INT64);
            b.schema.add("node", TypeID::INTERNAL_ID);
            b.schema.add("distance", TypeID::DOUBLE);
            b.nodeColumns["node"] = {c.ix.table};
            // ml hook (RG-01): at most K rows, so the planner starts patterns from the hits.
            if (c.k > 0) b.estimatedRows = static_cast<double>(c.k);
            return b;
        };
        auto checkVector = [](const char* fn, const Value& v) {
            if (v.isNull() || (v.type().id() != TypeID::LIST && v.type().id() != TypeID::ARRAY)) {
                throw BinderException(std::string(fn) + " expects a query vector.");
            }
        };
        TableFunction one{"QUERY_VECTOR_INDEX", 4, 9,
            [parse, bound, checkVector](const std::vector<Value>& values, const TableFunctionContext& ctx) {
                Args a("QUERY_VECTOR_INDEX", values, ctx, 4, names);
                // A parameter's value is not known at PREPARE (NULL here); execution binds again.
                const auto& vector = a.at(2);
                if (!(ctx.deferred && vector.isNull())) checkVector("QUERY_VECTOR_INDEX", vector);
                auto call = parse("QUERY_VECTOR_INDEX", a, ctx);
                auto b = bound("QUERY_VECTOR_INDEX", call, false);
                if (ctx.deferred) {
                    // A batch that cannot bind as one fails here and runs set by set, each bound with its values.
                    b.produce = [](processor::ExecContext&) -> Chunk {
                        throw InternalException("QUERY_VECTOR_INDEX: executed without its parameters");
                    };
                    return b;
                }
                b.produce = [call, query = vector, schema = b.schema](processor::ExecContext& ec) {
                    auto qc = vectorsColumn("QUERY_VECTOR_INDEX", {&query});
                    return hitsChunk(runVector(ec, call, qc->view()), schema, QueryColumn::NONE);
                };
                return b;
            }};
        // aiwork: the parameter sets of a batch differ in the query vector only: one batched GPU search.
        one.bindBatch = [parse, bound, checkVector](const std::vector<std::vector<Value>>& sets,
                            const TableFunctionContext& ctx) -> std::optional<BoundTableFunction> {
            if (!sameBut(sets, {2})) return std::nullopt;
            Args a("QUERY_VECTOR_INDEX", sets.at(0), ctx, 4, names);
            auto call = parse("QUERY_VECTOR_INDEX", a, ctx);
            std::vector<const Value*> each;
            for (const auto& set : sets) {
                checkVector("QUERY_VECTOR_INDEX", set.at(2));
                each.push_back(&set.at(2));
            }
            auto queries = std::make_shared<const HostVectors>(flattenVectors("QUERY_VECTOR_INDEX", each));
            auto b = bound("QUERY_VECTOR_INDEX", call, false);
            b.produce = [call, queries, schema = b.schema](processor::ExecContext& ec) {
                auto qc = vectorsColumn(*queries);
                return hitsChunk(runVector(ec, call, qc->view()), schema, QueryColumn::BATCH);
            };
            return b;
        };
        registerTableFunction(std::move(one));
        // QUERY_VECTOR_INDEX_BATCH(table or projected graph, name, [vectors], K, ...): every vector of the
        // list in one batched GPU search; `query` is the position in the list (from 0).
        registerTableFunction({"QUERY_VECTOR_INDEX_BATCH", 4, 9,
            [parse, bound](const std::vector<Value>& values, const TableFunctionContext& ctx) {
                Args a("QUERY_VECTOR_INDEX_BATCH", values, ctx, 4, names);
                auto call = parse("QUERY_VECTOR_INDEX_BATCH", a, ctx);
                auto b = bound("QUERY_VECTOR_INDEX_BATCH", call, true);
                if (ctx.deferred) {
                    b.produce = [](processor::ExecContext&) -> Chunk {
                        throw InternalException("QUERY_VECTOR_INDEX_BATCH: executed without its parameters");
                    };
                    return b;
                }
                auto vectors = listElements("QUERY_VECTOR_INDEX_BATCH", a.at(2), "query vectors");
                if (b.estimatedRows > 0) b.estimatedRows *= static_cast<double>(std::max<size_t>(1, vectors.size()));
                auto host = std::make_shared<const HostVectors>(flattenVectors("QUERY_VECTOR_INDEX_BATCH", vectors));
                b.produce = [call, host, schema = b.schema](processor::ExecContext& ec) {
                    auto qc = vectorsColumn(*host);
                    return hitsChunk(runVector(ec, call, qc->view()), schema, QueryColumn::BATCH);
                };
                return b;
            }});
    }
    {
        // aiwork (RG-01 as one operation): QUERY_HYBRID_INDEX(table, vector index, FTS index, vector, text,
        // K, efs := 200, rrf := 60, conjunctive := false, top := K, time := ..., after := ..., before := ...,
        // valid_at := ...): the K nearest vectors and the K best keyword matches, fused by reciprocal rank
        // (score = sum of 1 / (rrf + rank) over the lists a node is in), the `top` best (2 K gives every hit). One batched vector
        // search, one batched BM25 query and the fusion, all on the GPU.
        static const std::vector<std::string> names{"EFS", "RRF", "CONJUNCTIVE", "TOP", "TIME", "AFTER", "BEFORE", "VALID_AT"};
        struct HybridCall {
            VectorCall vector;
            FtsCall fts;
            double rrf = 60;
            int64_t top = 0; // fused rows per query; 0: K
        };
        auto parse = [](const std::string& fn, const Args& a, const TableFunctionContext& ctx) {
            HybridCall c;
            const auto table = a.string(0, "a table name");
            c.vector.ix = findIndex(*ctx.catalog, table, a.string(1, "a vector index name"), "HNSW");
            c.fts.ix = findIndex(*ctx.catalog, table, a.string(2, "a full-text index name"), "FTS");
            c.vector.k = ctx.deferred && a.at(5).isNull() ? 0 : static_cast<int64_t>(numberOf(a.at(5)));
            c.vector.efs = static_cast<int64_t>(a.number("EFS", 200));
            c.vector.time = parseTimeFilter(fn, a, ctx.catalog->getTable(c.vector.ix.table));
            c.vector.cache = databaseOf(ctx).get<VectorCache>("graph.vector");
            c.fts.options.conjunctive = a.boolean("CONJUNCTIVE", false);
            // Inside a time filter the keyword hits are cut after the filter.
            c.fts.options.top = c.vector.time.predicate.empty() ? c.vector.k : -1;
            c.fts.cache = databaseOf(ctx).get<IndexCache<FtsIndex>>("graph.fts");
            c.rrf = a.number("RRF", 60);
            c.top = static_cast<int64_t>(a.number("TOP", 0));
            if (!(c.rrf > 0)) throw BinderException(fn + ": rrf must be positive.");
            return c;
        };
        auto bound = [](const char* fn, const HybridCall& c, bool queryColumn) {
            BoundTableFunction b;
            b.name = fn;
            if (queryColumn) b.schema.add("query", TypeID::INT64);
            b.schema.add("node", TypeID::INTERNAL_ID);
            b.schema.add("score", TypeID::DOUBLE);
            b.nodeColumns["node"] = {c.vector.ix.table};
            if (c.vector.k > 0) b.estimatedRows = static_cast<double>(c.top > 0 ? c.top : c.vector.k);
            return b;
        };
        auto run = [](processor::ExecContext& ec, const HybridCall& c, cudf::column_view vectors, cudf::column_view texts) {
            if (c.vector.k <= 0) {
                throw RuntimeException("QUERY_HYBRID_INDEX: K must be positive.");
            }
            auto near = runVector(ec, c.vector, vectors);
            auto matched = runFts(ec, c.fts, texts);
            auto window = timeMask(*c.vector.cache, ec, c.vector.ix.table, c.vector.time);
            return fuseRanks(near->view(), matched->view(), c.vector.k, c.top > 0 ? c.top : c.vector.k, c.rrf,
                window ? maskView(window->view()) : MaskView{});
        };
        auto vectorOf = [](const char* fn, const Value& v) {
            if (v.isNull() || (v.type().id() != TypeID::LIST && v.type().id() != TypeID::ARRAY)) {
                throw BinderException(std::string(fn) + " expects a query vector.");
            }
        };
        auto textOf = [](const char* fn, const Value& v) {
            if (v.isNull() || v.type().id() != TypeID::STRING) {
                throw BinderException(std::string(fn) + " expects a query string.");
            }
            return v.str();
        };
        TableFunction one{"QUERY_HYBRID_INDEX", 6, 14,
            [parse, bound, run, vectorOf, textOf](const std::vector<Value>& values, const TableFunctionContext& ctx) {
                Args a("QUERY_HYBRID_INDEX", values, ctx, 6, names);
                auto call = parse("QUERY_HYBRID_INDEX", a, ctx);
                auto b = bound("QUERY_HYBRID_INDEX", call, false);
                if (ctx.deferred) {
                    b.produce = [](processor::ExecContext&) -> Chunk {
                        throw InternalException("QUERY_HYBRID_INDEX: executed without its parameters");
                    };
                    return b;
                }
                vectorOf("QUERY_HYBRID_INDEX", a.at(3));
                auto text = textOf("QUERY_HYBRID_INDEX", a.at(4));
                b.produce = [call, run, vector = a.at(3), text, schema = b.schema](processor::ExecContext& ec) {
                    auto vc = vectorsColumn("QUERY_HYBRID_INDEX", {&vector});
                    auto tc = textsColumn({text});
                    return hitsChunk(run(ec, call, vc->view(), tc->view()), schema, QueryColumn::NONE);
                };
                return b;
            }};
        one.bindBatch = [parse, bound, run, vectorOf, textOf](const std::vector<std::vector<Value>>& sets,
                            const TableFunctionContext& ctx) -> std::optional<BoundTableFunction> {
            if (!sameBut(sets, {3, 4})) return std::nullopt;
            Args a("QUERY_HYBRID_INDEX", sets.at(0), ctx, 6, names);
            auto call = parse("QUERY_HYBRID_INDEX", a, ctx);
            auto vectors = std::make_shared<std::vector<Value>>();
            auto texts = std::make_shared<std::vector<std::string>>();
            for (const auto& set : sets) {
                vectorOf("QUERY_HYBRID_INDEX", set.at(3));
                vectors->push_back(set.at(3));
                texts->push_back(textOf("QUERY_HYBRID_INDEX", set.at(4)));
            }
            auto b = bound("QUERY_HYBRID_INDEX", call, false);
            b.produce = [call, run, vectors, texts, schema = b.schema](processor::ExecContext& ec) {
                std::vector<const Value*> each;
                for (const auto& v : *vectors) each.push_back(&v);
                auto vc = vectorsColumn("QUERY_HYBRID_INDEX", each);
                auto tc = textsColumn(*texts);
                return hitsChunk(run(ec, call, vc->view(), tc->view()), schema, QueryColumn::BATCH);
            };
            return b;
        };
        registerTableFunction(std::move(one));
        // QUERY_HYBRID_INDEX_BATCH(table, vector index, FTS index, [vectors], [texts], K, ...): query i is
        // (vectors[i], texts[i]); `query` is the position in the lists (from 0).
        registerTableFunction({"QUERY_HYBRID_INDEX_BATCH", 6, 14,
            [parse, bound, run, textOf](const std::vector<Value>& values, const TableFunctionContext& ctx) {
                Args a("QUERY_HYBRID_INDEX_BATCH", values, ctx, 6, names);
                auto call = parse("QUERY_HYBRID_INDEX_BATCH", a, ctx);
                auto b = bound("QUERY_HYBRID_INDEX_BATCH", call, true);
                if (ctx.deferred) {
                    b.produce = [](processor::ExecContext&) -> Chunk {
                        throw InternalException("QUERY_HYBRID_INDEX_BATCH: executed without its parameters");
                    };
                    return b;
                }
                auto vectors = listElements("QUERY_HYBRID_INDEX_BATCH", a.at(3), "query vectors");
                auto texts = std::make_shared<std::vector<std::string>>();
                for (const auto* v : listElements("QUERY_HYBRID_INDEX_BATCH", a.at(4), "query strings")) {
                    texts->push_back(textOf("QUERY_HYBRID_INDEX_BATCH", *v));
                }
                if (texts->size() != vectors.size()) {
                    throw BinderException("QUERY_HYBRID_INDEX_BATCH: the lists of vectors and of texts differ in length.");
                }
                if (b.estimatedRows > 0) b.estimatedRows *= static_cast<double>(std::max<size_t>(1, vectors.size()));
                auto host = std::make_shared<const HostVectors>(flattenVectors("QUERY_HYBRID_INDEX_BATCH", vectors));
                b.produce = [call, run, host, texts, schema = b.schema](processor::ExecContext& ec) {
                    auto vc = vectorsColumn(*host);
                    auto tc = textsColumn(*texts);
                    return hitsChunk(run(ec, call, vc->view(), tc->view()), schema, QueryColumn::BATCH);
                };
                return b;
            }});
    }
    // VECTOR_INDEX_STATS(table, name): how the cached index is made up for this reader (aiwork; tests and
    // the benchmark read it): rows of the main index, rows of the delta, whether a removal mask applies,
    // and the database's counts of full builds, of delta views and of searches (one per batch).
    registerTableFunction({"VECTOR_INDEX_STATS", 2, 2,
        [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
            Args a("VECTOR_INDEX_STATS", values, ctx, 2, {});
            auto ix = findIndex(*ctx.catalog, a.string(0, "a table name"), a.string(1, "an index name"), "HNSW");
            auto cache = databaseOf(ctx).get<VectorCache>("graph.vector");
            BoundTableFunction b;
            b.name = "VECTOR_INDEX_STATS";
            b.schema.add("main_rows", TypeID::INT64);
            b.schema.add("delta_rows", TypeID::INT64);
            b.schema.add("removed", TypeID::BOOL);
            b.schema.add("builds", TypeID::INT64);
            b.schema.add("delta_views", TypeID::INT64);
            b.schema.add("searches", TypeID::INT64);
            b.estimatedRows = 1;
            b.produce = [ix, cache, schema = b.schema](processor::ExecContext& ec) {
                auto view = vectorView(*cache, ec, ix);
                return processor::chunkFromRows(schema,
                    {{Value(view->base->size()), Value(view->delta ? view->delta->size() : int64_t{0}),
                        Value(view->removed != nullptr), Value(static_cast<int64_t>(cache->builds.load())),
                        Value(static_cast<int64_t>(cache->deltas.load())),
                        Value(static_cast<int64_t>(cache->searches.load()))}});
            };
            return b;
        }});
    TableFunction dropVector{"DROP_VECTOR_INDEX", 2, 2,
        [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
            Args a("DROP_VECTOR_INDEX", values, ctx, 2, {});
            auto ix = findIndex(*ctx.catalog, a.string(0, "a table name"), a.string(1, "an index name"),
                "HNSW");
            auto cache = databaseOf(ctx).get<VectorCache>("graph.vector");
            BoundTableFunction b;
            b.name = "DROP_VECTOR_INDEX";
            b.schema = resultSchema();
            b.estimatedRows = 1;
            b.produce = [ix, cache](processor::ExecContext& ec) {
                writeTransaction(ec).catalogForWrite().dropIndex(ix.table, ix.name);
                dropVectorCached(*cache, ix.table, ix.name);
                return resultMessage("Index " + ix.name + " has been dropped.");
            };
            return b;
        }};
    dropVector.writes = true;
    registerTableFunction(std::move(dropVector));
}

[[maybe_unused]] const bool graphFunctionsRegistered = [] {
    registerGraphFunctions();
    return true;
}();

} // namespace

std::unique_ptr<cudf::table> runQuerySlices(processor::ExecContext& ec, cudf::column_view queries, int sliceRows,
    const std::function<std::unique_ptr<cudf::table>(cudf::column_view)>& run) {
    const cudf::size_type rows = queries.size();
    if (sliceRows <= 0 || rows <= sliceRows) {
        ec.checkInterrupt();
        return run(queries);
    }
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (cudf::size_type begin = 0; begin < rows; begin += sliceRows) {
        ec.checkInterrupt();
        const cudf::size_type end = std::min<cudf::size_type>(rows, begin + sliceRows);
        // A compact copy: the searches read the offsets of a list or strings column from row 0.
        auto slice = cudf::concatenate(std::vector<cudf::column_view>{cudf::slice(queries, {begin, end}).at(0)},
            detail::stream(), gpu::memoryResource());
        auto hits = run(slice->view());
        if (begin > 0) {
            auto columns = hits->release();
            columns[0] = cudf::binary_operation(columns[0]->view(), cudf::numeric_scalar<int32_t>(begin, true, detail::stream()),
                cudf::binary_operator::ADD, columns[0]->type(), detail::stream(), gpu::memoryResource());
            hits = std::make_unique<cudf::table>(std::move(columns));
        }
        parts.push_back(std::move(hits));
    }
    std::vector<cudf::table_view> views;
    for (const auto& p : parts) views.push_back(p->view());
    return cudf::concatenate(views, detail::stream(), gpu::memoryResource());
}

// ml hook: projected graphs for table functions of other modules (graph/projected_graph.h).
struct BoundProjection {
    GraphSpec spec;
};

std::shared_ptr<const BoundProjection> bindProjection(const TableFunctionContext& ctx,
    const std::string& name) {
    return std::make_shared<const BoundProjection>(BoundProjection{graphSpec(ctx, name)});
}

const processor::ProjectedGraph& projectionDefinition(const BoundProjection& projection) {
    return projection.spec.graph;
}

ResolvedProjection resolveProjection(processor::ExecContext& ctx, const BoundProjection& projection,
    const std::string& weightProperty) {
    auto resolved = resolve(ctx, projection.spec, weightProperty);
    ResolvedProjection out;
    out.edges = resolved.edges;
    out.algo = resolved.graph; // its arrays stay with the export's owner (shared and unique pointers move, data does not)
    out.graph = makeExport(std::move(resolved));
    return out;
}

} // namespace creekdb::graph

namespace creekdb {

GraphExport exportGraph(Connection& connection, const std::string& graphName, const std::string& weightProperty) {
    auto result = connection.query("CALL GRAPH_EXPORT(" + graph::quoteString(graphName) + ", " +
                                   graph::quoteString(weightProperty) + ") RETURN export_id");
    if (!result->isSuccess()) {
        throw RuntimeException(result->getErrorMessage());
    }
    const int64_t id = result->getValue(0, 0).get<int64_t>();
    std::lock_guard lock(graph::exportsMutex);
    auto it = graph::pendingExports.find(id);
    if (it == graph::pendingExports.end()) {
        throw RuntimeException("GRAPH_EXPORT: the export is gone (too many exports at once).");
    }
    GraphExport out = std::move(it->second);
    graph::pendingExports.erase(it);
    return out;
}

} // namespace creekdb

// ---- scalar functions (XT-25)
CREEKDB_REGISTER_FUNCTIONS(graphScalarFunctions) {
    using namespace creekdb;
    ScalarFunction stemFn;
    stemFn.name = "STEM";
    stemFn.params = {TypeID::STRING, TypeID::STRING};
    stemFn.result = TypeID::STRING;
    stemFn.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        if (!args[1].isConstant()) {
            throw RuntimeException("STEM expects a constant stemmer name.");
        }
        auto stemmer = graph::parseStemmer(args[1].value().str());
        return graph::stem(args[0].materialize(ec.numRows), stemmer);
    };
    stemFn.flags = FN_MAY_THROW;
    registry.addScalar(std::move(stemFn));

    ScalarFunction tokenizeFn;
    tokenizeFn.name = "TOKENIZE";
    tokenizeFn.params = {TypeID::STRING};
    tokenizeFn.bind = [](const std::vector<ExprPtr>&) {
        return BindResult{{LogicalType(TypeID::STRING)}, LogicalType::list(TypeID::STRING), nullptr};
    };
    tokenizeFn.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        return graph::tokenize(args[0].materialize(ec.numRows));
    };
    registry.addScalar(std::move(tokenizeFn));
}
