#include "processor/table_function.h"

#include "binder/binder.h"

#include "creekdb/diagnostics.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <memory>
#include <mutex>

#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/unary.hpp>

#include "common/gpu.h"
#include "processor/chunk_util.h"
#include "expression/function_registry.h"
#include "processor/graph_reader.h"
#include "storage/buffer_manager.h"
#include "storage/host_accounting.h"
#include "storage/memory_governor.h"
#include "storage/storage_manager.h"
#include "storage/transaction.h"
#include "storage/transfer.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

namespace {

std::string upper(std::string_view s) {
    std::string r(s);
    std::transform(r.begin(), r.end(), r.begin(), [](unsigned char c) { return std::toupper(c); });
    return r;
}

Value str(std::string s) {
    return Value(std::move(s));
}

std::string tableTypeName(const catalog::TableEntry& t) {
    return t.isNode() ? "NODE" : "REL";
}

const std::string DATABASE_NAME = "local(creekdb)";

const catalog::TableEntry& tableArg(const TableFunctionContext& ctx, const std::vector<Value>& args) {
    if (args.empty() || args[0].type().id() != TypeID::STRING) {
        throw BinderException("Expected a table name (STRING).");
    }
    return ctx.catalog->getTable(args[0].str());
}

std::string defaultText(const catalog::PropertyDefinition& p) {
    return p.defaultExpression.empty() ? "NULL" : p.defaultExpression;
}

void registerBuiltins(std::map<std::string, std::shared_ptr<const TableFunction>>& m) {
    // Catalog listings that read only the catalog and the connection's projected graphs.
    static const std::set<std::string> restrictedSafe{"SHOW_TABLES", "TABLE_INFO", "SHOW_CONNECTION",
        "SHOW_INDEXES", "SHOW_CONSTRAINTS", "SHOW_FUNCTIONS", "SHOW_PROJECTED_GRAPHS", "PROJECTED_GRAPH_INFO",
        "CATALOG_VERSION", "DB_VERSION", "SHOW_SEQUENCES", "SHOW_MACROS", "STATS_INFO", "STORAGE_INFO"};
    auto add = [&](TableFunction f) {
        auto name = f.name;
        f.restrictedSafe = f.restrictedSafe || restrictedSafe.count(name) > 0;
        m[name] = std::make_shared<const TableFunction>(std::move(f));
    };
    add({"SHOW_TABLES", 0, 0, [](const std::vector<Value>&, const TableFunctionContext& ctx) {
             Schema s;
             s.add("id", TypeID::INT64);
             s.add("name", TypeID::STRING);
             s.add("type", TypeID::STRING);
             s.add("database name", TypeID::STRING);
             s.add("comment", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             for (const auto* t : ctx.catalog->tables()) {
                 rows.push_back({Value(int64_t{t->id}), str(t->name), str(tableTypeName(*t)),
                     str(DATABASE_NAME), str(t->comment)});
             }
             // CFG-11: enable_internal_catalog also lists the storage tables of rel tables (one
             // per FROM-TO pair, the ids STORAGE_INFO and internal IDs use).
             if (ctx.setting && ctx.setting("enable_internal_catalog") == "true") {
                 for (const auto* t : ctx.catalog->tables()) {
                     if (!t->isRel()) {
                         continue;
                     }
                     for (const auto& c : t->connections) {
                         rows.push_back({Value(int64_t{c.id}),
                             str(t->name + "_" + ctx.catalog->getTable(c.src).name + "_" +
                                 ctx.catalog->getTable(c.dst).name),
                             str("INTERNAL"), str(DATABASE_NAME), str("")});
                     }
                 }
             }
             return constantTableFunction("SHOW_TABLES", std::move(s), std::move(rows));
         }});
    add({"TABLE_INFO", 1, 1, [](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             const auto& t = tableArg(ctx, args);
             Schema s;
             s.add("property id", TypeID::INT32);
             s.add("name", TypeID::STRING);
             s.add("type", TypeID::STRING);
             s.add("default expression", TypeID::STRING);
             s.add(t.isNode() ? "primary key" : "storage_direction",
                 t.isNode() ? LogicalType(TypeID::BOOL) : LogicalType(TypeID::STRING));
             // tstorage hook (TD-12): temporal tables also say which column plays which role, and
             // list the hidden columns of system versioning. Plain tables look as in the reference.
             const auto& tmp = t.temporal;
             if (tmp.isTemporal()) {
                 s.add("temporal", TypeID::STRING);
             }
             auto role = [&](catalog::property_id_t id) -> std::string {
                 if (id == tmp.eventTime) {
                     return "EVENT TIME";
                 }
                 if (id == tmp.validFrom) {
                     return "VALID FROM";
                 }
                 if (id == tmp.validTo) {
                     return "VALID TO";
                 }
                 return "";
             };
             std::vector<std::vector<Value>> rows;
             for (const auto& p : t.properties) {
                 rows.push_back({Value::fixed(LogicalType{TypeID::INT32}, static_cast<int32_t>(p.id)),
                     str(p.name), str(p.type.toString()), str(defaultText(p)),
                     t.isNode() ? Value(t.isPrimaryKeyColumn(p.id)) : str("both")});
                 if (tmp.isTemporal()) {
                     rows.back().push_back(str(role(p.id)));
                 }
             }
             if (tmp.systemVersioning) {
                 for (const char* hidden : {"_tx_from", "_tx_to"}) {
                     rows.push_back({Value::fixed(LogicalType{TypeID::INT32}, -1), str(hidden), str("TIMESTAMP"),
                         str("NULL"), t.isNode() ? Value(false) : str("both"),
                         str(hidden == std::string("_tx_from") ? "TX FROM" : "TX TO")});
                 }
             }
             return constantTableFunction("TABLE_INFO", std::move(s), std::move(rows));
         }});
    add({"SHOW_CONNECTION", 1, 1, [](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             const auto& t = tableArg(ctx, args);
             if (!t.isRel()) {
                 throw BinderException("Show connection can only be called on a rel table!");
             }
             Schema s;
             s.add("source table name", TypeID::STRING);
             s.add("destination table name", TypeID::STRING);
             s.add("source table primary key", TypeID::STRING);
             s.add("destination table primary key", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             for (const auto& c : t.connections) {
                 const auto& src = ctx.catalog->getTable(c.src);
                 const auto& dst = ctx.catalog->getTable(c.dst);
                 auto keyNames = [](const catalog::TableEntry& node) {
                     std::string names;
                     for (auto k : node.keyColumns()) {
                         names += (names.empty() ? "" : ", ") + node.findProperty(k)->name;
                     }
                     return names;
                 };
                 rows.push_back({str(src.name), str(dst.name), str(keyNames(src)), str(keyNames(dst))});
             }
             return constantTableFunction("SHOW_CONNECTION", std::move(s), std::move(rows));
         }});
    add({"SHOW_SEQUENCES", 0, 0, [](const std::vector<Value>&, const TableFunctionContext& ctx) {
             Schema s;
             s.add("name", TypeID::STRING);
             s.add("database name", TypeID::STRING);
             s.add("start value", TypeID::INT64);
             s.add("increment", TypeID::INT64);
             s.add("min value", TypeID::INT64);
             s.add("max value", TypeID::INT64);
             s.add("cycle", TypeID::BOOL);
             std::vector<std::vector<Value>> rows;
             for (const auto* q : ctx.catalog->sequences()) {
                 rows.push_back({str(q->name), str(DATABASE_NAME), Value(q->startValue),
                     Value(q->increment), Value(q->minValue), Value(q->maxValue), Value(q->cycle)});
             }
             return constantTableFunction("SHOW_SEQUENCES", std::move(s), std::move(rows));
         }});
    add({"SHOW_MACROS", 0, 0, [](const std::vector<Value>&, const TableFunctionContext& ctx) {
             Schema s;
             s.add("name", TypeID::STRING);
             s.add("parameters", TypeID::STRING);
             s.add("body", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             for (const auto* m : ctx.catalog->macros()) {
                 std::string params;
                 for (const auto& p : m->parameters) {
                     params += (params.empty() ? "" : ", ") + p;
                 }
                 for (const auto& [p, d] : m->defaultParameters) {
                     params += (params.empty() ? "" : ", ") + p + " := " + d;
                 }
                 rows.push_back({str(m->name), str(params), str(m->body)});
             }
             return constantTableFunction("SHOW_MACROS", std::move(s), std::move(rows));
         }});
    add({"SHOW_INDEXES", 0, 0, [](const std::vector<Value>&, const TableFunctionContext& ctx) {
             Schema s;
             s.add("table_name", TypeID::STRING);
             s.add("index_name", TypeID::STRING);
             s.add("index_type", TypeID::STRING);
             s.add("property_names", LogicalType::list(TypeID::STRING));
             s.add("extension_loaded", TypeID::BOOL);
             s.add("index_definition", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             for (const auto* ix : ctx.catalog->indexes()) {
                 const auto& t = ctx.catalog->getTable(ix->table);
                 std::vector<Value> props;
                 for (auto p : ix->properties) {
                     const auto* def = t.findProperty(p);
                     props.push_back(str(def ? def->name : "?"));
                 }
                 rows.push_back({str(t.name), str(ix->name), str(ix->indexType),
                     Value::nested(LogicalType::list(TypeID::STRING), std::move(props)),
                     // graph hook: FTS and vector (HNSW) indexes are built into the engine, and so are sorted ones.
                     Value(ix->indexType == "FTS" || ix->indexType == "HNSW" || ix->indexType == catalog::SORTED_INDEX_TYPE),
                     str(ix->indexType == catalog::SORTED_INDEX_TYPE ? binder::indexStatement(*ctx.catalog, *ix)
                                                                      : ix->options)});
             }
             return constantTableFunction("SHOW_INDEXES", std::move(s), std::move(rows));
         }});
    add({"SHOW_CONSTRAINTS", 0, 0, [](const std::vector<Value>&, const TableFunctionContext& ctx) { // CN-01..CN-03
             Schema s;
             s.add("table_name", TypeID::STRING);
             s.add("constraint_name", TypeID::STRING);
             s.add("constraint_type", TypeID::STRING);
             s.add("property_names", LogicalType::list(TypeID::STRING));
             s.add("definition", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             for (const auto* c : ctx.catalog->constraints()) {
                 const auto& t = ctx.catalog->getTable(c->table);
                 std::vector<Value> props;
                 for (auto p : c->properties) {
                     const auto* def = t.findProperty(p);
                     props.push_back(str(def ? def->name : "?"));
                 }
                 static const char* kinds[] = {"UNIQUE", "NOT NULL", "CHECK"};
                 rows.push_back({str(t.name), str(c->name), str(kinds[static_cast<int>(c->kind)]),
                     Value::nested(LogicalType::list(TypeID::STRING), std::move(props)),
                     str(binder::constraintStatement(*ctx.catalog, *c))});
             }
             return constantTableFunction("SHOW_CONSTRAINTS", std::move(s), std::move(rows));
         }});
    add({"SHOW_FUNCTIONS", 0, 0, [](const std::vector<Value>&, const TableFunctionContext&) {
             Schema s;
             s.add("name", TypeID::STRING);
             s.add("type", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             auto& registry = FunctionRegistry::instance();
             for (const auto& n : registry.scalarNames()) {
                 rows.push_back({str(n), str("SCALAR_FUNCTION")});
             }
             for (const auto& n : registry.aggregateNames()) {
                 rows.push_back({str(n), str("AGGREGATE_FUNCTION")});
             }
             for (const auto* f : tableFunctions()) {
                 rows.push_back({str(f->name), str("TABLE_FUNCTION")});
             }
             std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
                 return a[0].str() < b[0].str();
             });
             return constantTableFunction("SHOW_FUNCTIONS", std::move(s), std::move(rows));
         }});
    // TF-05: projected graphs (the side effects happen when the call runs).
    auto graphsOf = [](const TableFunctionContext& ctx) -> ProjectedGraphs& {
        if (!ctx.graphs) {
            throw BinderException("Projected graphs are not available here.");
        }
        return *ctx.graphs;
    };
    // A list of table names, or (graph hook) a {table: 'predicate'} map.
    auto tableList = [](const Value& v, const catalog::Catalog& c, bool node,
                         std::map<catalog::table_id_t, std::string>& predicates) {
        std::vector<catalog::table_id_t> ids;
        auto add = [&](const std::string& name) -> catalog::table_id_t {
            const auto& t = c.getTable(name);
            if (t.isNode() != node) {
                throw BinderException(t.name + " is not a " + (node ? "node" : "rel") + " table.");
            }
            ids.push_back(t.id);
            return t.id;
        };
        if (v.type().id() == TypeID::STRUCT) {
            const auto& fields = v.type().fields();
            for (size_t i = 0; i < fields.size(); i++) {
                auto id = add(fields[i].name);
                const auto& p = v.children()[i];
                if (!p.isNull()) {
                    if (p.type().id() != TypeID::STRING) {
                        throw BinderException("PROJECT_GRAPH predicates are strings.");
                    }
                    if (!p.str().empty()) {
                        predicates[id] = p.str();
                    }
                }
            }
            return ids;
        }
        if (v.type().id() != TypeID::LIST) {
            throw BinderException("PROJECT_GRAPH expects lists of table names.");
        }
        for (const auto& name : v.children()) {
            add(name.str());
        }
        return ids;
    };
    add({"PROJECT_GRAPH", 3, 4, [graphsOf, tableList](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             if (args[0].type().id() != TypeID::STRING) {
                 throw BinderException("PROJECT_GRAPH expects the graph name first.");
             }
             ProjectedGraph g;
             g.name = args[0].str();
             g.nodeTables = tableList(args[1], *ctx.catalog, true, g.predicates);
             g.relTables = tableList(args[2], *ctx.catalog, false, g.predicates);
             if (args.size() > 3) {
                 // graph hook (XT-17): direction := 'FORWARD' | 'BACKWARD' | 'BOTH'.
                 if (args[3].type().id() != TypeID::STRING) {
                     throw BinderException("PROJECT_GRAPH direction must be FORWARD, BACKWARD or BOTH.");
                 }
                 g.direction = upper(args[3].str());
                 if (g.direction != "FORWARD" && g.direction != "BACKWARD" && g.direction != "BOTH") {
                     throw BinderException("PROJECT_GRAPH direction must be FORWARD, BACKWARD or BOTH.");
                 }
             }
             for (auto r : g.relTables) {
                 for (const auto& c : ctx.catalog->getTable(r).connections) {
                     for (auto t : {c.src, c.dst}) {
                         if (std::find(g.nodeTables.begin(), g.nodeTables.end(), t) == g.nodeTables.end()) {
                             throw BinderException("Rel table " + ctx.catalog->getTable(r).name +
                                                   " connects " + ctx.catalog->getTable(t).name +
                                                   ", which is not in the projected graph.");
                         }
                     }
                 }
             }
             if (graphsOf(ctx).find(g.name)) {
                 throw BinderException("Projected graph " + g.name + " already exists.");
             }
             auto* graphs = &graphsOf(ctx);
             BoundTableFunction f;
             f.name = "PROJECT_GRAPH";
             f.estimatedRows = 0;
             f.produce = [graphs, g](ExecContext&) {
                 graphs->add(g);
                 return Chunk{std::make_unique<cudf::table>(), {}, {}};
             };
             return f;
         }});
    add({"DROP_PROJECTED_GRAPH", 1, 1, [graphsOf](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             auto* graphs = &graphsOf(ctx);
             auto name = args[0].toString();
             if (!graphs->find(name)) {
                 throw BinderException("Projected graph " + name + " does not exist.");
             }
             BoundTableFunction f;
             f.name = "DROP_PROJECTED_GRAPH";
             f.estimatedRows = 0;
             f.produce = [graphs, name](ExecContext&) {
                 graphs->drop(name);
                 return Chunk{std::make_unique<cudf::table>(), {}, {}};
             };
             return f;
         }});
    add({"SHOW_PROJECTED_GRAPHS", 0, 0, [graphsOf](const std::vector<Value>&, const TableFunctionContext& ctx) {
             Schema s;
             s.add("name", TypeID::STRING);
             s.add("type", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             for (const auto& g : graphsOf(ctx).all()) {
                 rows.push_back({str(g.name), str(g.cypher.empty() ? "NATIVE" : "CYPHER")});
             }
             return constantTableFunction("SHOW_PROJECTED_GRAPHS", std::move(s), std::move(rows));
         }});
    add({"PROJECTED_GRAPH_INFO", 1, 1, [graphsOf](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             const auto* g = graphsOf(ctx).find(args[0].toString());
             if (!g) {
                 throw BinderException("Projected graph " + args[0].toString() + " does not exist.");
             }
             Schema s;
             if (!g->cypher.empty()) {
                 s.add("cypher statement", TypeID::STRING);
                 return constantTableFunction("PROJECTED_GRAPH_INFO", std::move(s), {{str(g->cypher)}});
             }
             s.add("table type", TypeID::STRING);
             s.add("table name", TypeID::STRING);
             s.add("predicate", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             auto predicate = [&](catalog::table_id_t t) {
                 auto it = g->predicates.find(t);
                 return str(it == g->predicates.end() ? "" : it->second);
             };
             for (auto t : g->nodeTables) {
                 rows.push_back({str("NODE"), str(ctx.catalog->getTable(t).name), predicate(t)});
             }
             for (auto t : g->relTables) {
                 rows.push_back({str("REL"), str(ctx.catalog->getTable(t).name), predicate(t)});
             }
             return constantTableFunction("PROJECTED_GRAPH_INFO", std::move(s), std::move(rows));
         }});
    // TF-02: storage metadata (host side; read when the call runs).
    auto txnOf = [](ExecContext& ctx) -> storage::Transaction& {
        if (!ctx.transaction) {
            throw RuntimeException("No transaction.");
        }
        return *ctx.transaction;
    };
    auto storageIds = [](const catalog::TableEntry& t) {
        std::vector<catalog::table_id_t> ids;
        if (t.isNode()) {
            ids.push_back(t.id);
        } else {
            for (const auto& c : t.connections) {
                ids.push_back(c.id);
            }
        }
        return ids;
    };
    // storage hook (ST-17): one row per segment (node group) and column, in the reference's column
    // layout so queries over it carry over (rel columns appear once per direction, fwd_ / bwd_).
    add({"STORAGE_INFO", 1, 1, [txnOf, storageIds](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             const auto& t = tableArg(ctx, args);
             Schema s;
             s.add("table_type", TypeID::STRING);
             s.add("node_group_id", TypeID::INT64);
             s.add("node_chunk_id", TypeID::INT64);
             s.add("residency", TypeID::STRING);
             s.add("column_name", TypeID::STRING);
             s.add("data_type", TypeID::STRING);
             s.add("start_page_idx", TypeID::INT64);
             s.add("num_pages", TypeID::INT64);
             s.add("num_values", TypeID::INT64);
             s.add("min", TypeID::STRING);
             s.add("max", TypeID::STRING);
             s.add("compression", TypeID::STRING);
             BoundTableFunction f;
             f.name = "STORAGE_INFO";
             f.schema = s;
             auto entry = t;
             auto ids = storageIds(t);
             f.produce = [s, entry, ids, txnOf](ExecContext& ctx) {
                 auto& txn = txnOf(ctx);
                 // min / max as the reference prints them: floats with six decimals, booleans
                 // capitalized.
                 auto text = [](const Value& v) {
                     if (v.isNull()) {
                         return Value::null(TypeID::STRING);
                     }
                     switch (v.type().id()) {
                     case TypeID::FLOAT: return str(std::to_string(v.get<float>()));
                     case TypeID::DOUBLE: return str(std::to_string(v.get<double>()));
                     case TypeID::BOOL: return str(v.get<uint8_t>() ? "True" : "False");
                     default: return str(v.toString());
                     }
                 };
                 std::vector<std::vector<Value>> rows;
                 for (auto id : ids) {
                     std::map<std::pair<uint32_t, catalog::property_id_t>, storage::ChunkInfo> chunks;
                     for (const auto& c : txn.storageInfo(id)) {
                         chunks[{c.segment, c.column}] = c;
                     }
                     std::vector<std::string> prefixes{""};
                     if (entry.isRel()) {
                         prefixes = {"fwd_", "bwd_"};
                     }
                     for (const auto& prefix : prefixes) {
                         for (uint32_t seg = 0; seg < txn.numSegments(id); seg++) {
                             auto info = txn.segmentInfo(id, seg);
                             for (const auto& p : entry.properties) {
                                 auto st = txn.columnStats(id, seg, p.id, true); // shown: exact
                                 auto it = chunks.find({seg, p.id});
                                 bool inFile = it != chunks.end() && !it->second.file.empty();
                                 auto bytes = it != chunks.end() ? it->second.gpuBytes : 0;
                                 rows.push_back({str(entry.isRel() ? "REL" : "NODE"),
                                     Value(static_cast<int64_t>(seg)), Value(int64_t{0}),
                                     str(inFile ? "ON_DISK" : "IN_MEMORY"), str(prefix + p.name),
                                     str(p.type.toString()), Value(int64_t{4294967295}),
                                     Value(static_cast<int64_t>((bytes + 4095) / 4096)),
                                     Value(static_cast<int64_t>(info.numOffsets)), text(st.min),
                                     text(st.max),
                                     str(it != chunks.end() ? it->second.encoding : "UNCOMPRESSED")});
                             }
                         }
                     }
                 }
                 return chunkFromRows(s, rows);
             };
             return f;
         }});
    add({"STATS_INFO", 1, 1, [txnOf, storageIds](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             const auto& t = tableArg(ctx, args);
             // A node table: one row, cardinality and <property>_distinct_count (a NULL counts as a
             // value), as in the reference. Rel tables have one row per stored FROM-TO pair and column.
             if (t.isNode()) {
                 Schema s;
                 s.add("cardinality", TypeID::INT64);
                 for (const auto& p : t.properties) {
                     s.add(p.name + "_distinct_count", TypeID::INT64);
                 }
                 BoundTableFunction f;
                 f.name = "STATS_INFO";
                 f.schema = s;
                 auto entry = t;
                 f.produce = [s, entry, txnOf](ExecContext& ctx) {
                     auto& txn = txnOf(ctx);
                     auto stats = txn.statistics(entry.id);
                     std::vector<Value> row{Value(static_cast<int64_t>(stats.numRows))};
                     for (const auto& p : entry.properties) {
                         uint64_t distinct = 0;
                         for (const auto& [pid, cs] : stats.columns) {
                             if (pid == p.id) {
                                 distinct = cs.distinctCount + (cs.nullCount > 0 ? 1 : 0);
                             }
                         }
                         row.emplace_back(static_cast<int64_t>(distinct));
                     }
                     return chunkFromRows(s, {row});
                 };
                 return f;
             }
             Schema s;
             s.add("table name", TypeID::STRING);
             s.add("column name", TypeID::STRING);
             for (const char* c : {"num rows", "num offsets", "null count", "distinct count"}) {
                 s.add(c, TypeID::INT64);
             }
             BoundTableFunction f;
             f.name = "STATS_INFO";
             f.schema = s;
             auto entry = t;
             auto ids = storageIds(t);
             f.produce = [s, entry, ids, txnOf](ExecContext& ctx) {
                 auto& txn = txnOf(ctx);
                 std::vector<std::vector<Value>> rows;
                 for (auto id : ids) {
                     auto stats = txn.statistics(id);
                     for (const auto& p : entry.properties) {
                         uint64_t nulls = 0, distinct = 0;
                         for (const auto& [pid, cs] : stats.columns) {
                             if (pid == p.id) {
                                 nulls = cs.nullCount;
                                 distinct = cs.distinctCount;
                             }
                         }
                         rows.push_back({str(entry.name), str(p.name), Value(static_cast<int64_t>(stats.numRows)),
                             Value(static_cast<int64_t>(stats.numOffsets)), Value(static_cast<int64_t>(nulls)),
                             Value(static_cast<int64_t>(distinct))});
                     }
                 }
                 return chunkFromRows(s, rows);
             };
             return f;
         }});
    // storage hook (ST-02, ST-17): the free ranges of the page file, then, as one more range, the
    // pages of data files freed by checkpoints (dropped tables and columns).
    add({"FSM_INFO", 0, 0, [txnOf](const std::vector<Value>&, const TableFunctionContext&) {
             Schema s;
             s.add("start_page_idx", TypeID::INT64);
             s.add("num_pages", TypeID::INT64);
             BoundTableFunction f;
             f.name = "FSM_INFO";
             f.schema = s;
             f.produce = [s, txnOf](ExecContext& ctx) {
                 auto& m = txnOf(ctx).manager();
                 std::vector<std::vector<Value>> rows;
                 for (auto r : m.freePageRanges()) {
                     rows.push_back({Value(static_cast<int64_t>(r.start)), Value(static_cast<int64_t>(r.count))});
                 }
                 if (auto pages = m.freedPages(); pages > 0) {
                     // Bytes of data files freed: given back to the file system, listed past the
                     // page file's end.
                     rows.push_back({Value(static_cast<int64_t>(m.numPages())), Value(static_cast<int64_t>(pages))});
                 }
                 return chunkFromRows(s, rows);
             };
             return f;
         }});
    // storage hook (GM-14): where a table's segments are placed. gpu_devices has one card today.
    add({"GPU_PLACEMENT", 1, 1, [txnOf, storageIds](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             const auto& t = tableArg(ctx, args);
             Schema s;
             s.add("storage_id", TypeID::INT64);
             s.add("segment", TypeID::INT64);
             s.add("gpu", TypeID::INT64);
             BoundTableFunction f;
             f.name = "GPU_PLACEMENT";
             f.schema = s;
             auto ids = storageIds(t);
             f.produce = [s, ids, txnOf](ExecContext& ctx) {
                 auto& txn = txnOf(ctx);
                 std::vector<std::vector<Value>> rows;
                 for (auto id : ids) {
                     for (auto [segment, gpu] : txn.gpuPlacement(id, 1)) {
                         rows.push_back({Value(static_cast<int64_t>(id)), Value(static_cast<int64_t>(segment)),
                             Value(static_cast<int64_t>(gpu))});
                     }
                 }
                 return chunkFromRows(s, rows);
             };
             return f;
         }});
    add({"FILE_INFO", 0, 0, [txnOf](const std::vector<Value>&, const TableFunctionContext&) {
             Schema s;
             // One row. num_pages: of the database's page file; the others as text.
             s.add("num_pages", TypeID::INT64);
             for (const char* c : {"directory", "wal bytes", "last commit", "database id", "storage version", "created by", "written by", "read only",
                      "segment rows", "max db size", "disk bytes", "gpu direct storage", "page size", "pages",
                      "primary key index pages"}) {
                 s.add(c, TypeID::STRING);
             }
             BoundTableFunction f;
             f.name = "FILE_INFO";
             f.schema = s;
             f.produce = [s, txnOf](ExecContext& ctx) {
                 auto& m = txnOf(ctx).manager();
                 auto text = [](uint64_t v) { return str(std::to_string(v)); };
                 return chunkFromRows(s, {{Value(static_cast<int64_t>(m.numPages())),
                     str(m.inMemory() ? ":memory:" : m.config().path), text(m.walBytes()),
                     str(std::to_string(m.lastCommitTs())), str(m.databaseId().toString()), text(m.storageVersion()),
                     str(m.createdBy()), str(m.writtenBy()), str(m.config().readOnly ? "true" : "false"), text(uint64_t{1} << m.config().segmentSizeLog2),
                     text(m.config().maxDbBytes), text(m.diskBytes()),
                     str(storage::TransferEngine::instance().directStorageStatus()), text(storage::PAGE_SIZE),
                     text(m.numPages()), text(m.pkIndexPagesInUse())}});
             };
             return f;
         }});
    add({"BM_INFO", 0, 0, [txnOf](const std::vector<Value>&, const TableFunctionContext&) {
             Schema s;
             for (const char* c : {"gpu cache bytes", "gpu cache limit", "host cache bytes", "hits", "misses",
                      "evictions", "bytes loaded", "file loads", "gpu memory used", "gpu memory limit",
                      "host cache limit", "host loads", "compressed chunks", "compressed bytes",
                      "compressed plain bytes", "decodes", "spills", "zero copy reads", "transfer bytes",
                      "intermediate host peak", "statements running", "admission waits", "memory retries",
                      "allocation reliefs", "row version bytes", "direct storage bytes"}) {
                 s.add(c, TypeID::INT64);
             }
             s.add("transfer overlap", TypeID::DOUBLE);
             BoundTableFunction f;
             f.name = "BM_INFO";
             f.schema = s;
             f.produce = [s, txnOf](ExecContext& ctx) {
                 auto st = txnOf(ctx).manager().bufferManager().stats();
                 auto xfer = storage::TransferEngine::instance().stats();
                 auto governor = storage::MemoryGovernor::instance().stats();
                 auto i = [](uint64_t v) { return Value(static_cast<int64_t>(v)); };
                 return chunkFromRows(s, {{i(st.deviceBytes), i(st.deviceLimit), i(st.hostBytes), i(st.hits),
                                            i(st.misses), i(st.evictions), i(st.bytesLoaded), i(st.fileLoads),
                                            i(gpu::memoryUsed()), i(gpu::memoryLimit()), i(st.hostLimit),
                                            i(st.hostLoads), i(st.compressedChunks), i(st.compressedBytes),
                                            i(st.compressedPlainBytes), i(st.decodes), i(st.spills),
                                            i(st.zeroCopyReads), i(xfer.uploadBytes + xfer.downloadBytes),
                                            i(storage::intermediateHostPeak()), i(governor.running), i(governor.waits),
                                            i(governor.retries), i(governor.reliefs), i(storage::rowVersionBytes()), i(xfer.directBytes),
                                            Value(xfer.overlap())}});
             };
             return f;
         }});
    // TF-03: warnings of COPY with IGNORE_ERRORS.
    add({"SHOW_WARNINGS", 0, 0, [](const std::vector<Value>&, const TableFunctionContext& ctx) {
             Schema s;
             s.add("query_id", TypeID::INT64);
             s.add("message", TypeID::STRING);
             s.add("file_path", TypeID::STRING);
             s.add("line_number", TypeID::INT64);
             s.add("skipped_line_or_record", TypeID::STRING);
             std::vector<std::vector<Value>> rows;
             if (ctx.warnings) {
                 std::lock_guard lock(ctx.warnings->mutex);
                 for (const auto& w : ctx.warnings->rows) {
                     rows.push_back({Value(static_cast<int64_t>(w.queryId)), str(w.message), str(w.file),
                         Value(static_cast<int64_t>(w.line)), str(w.record)});
                 }
             }
             return constantTableFunction("SHOW_WARNINGS", std::move(s), std::move(rows));
         }});
    add({"CLEAR_WARNINGS", 0, 0, [](const std::vector<Value>&, const TableFunctionContext& ctx) {
             auto* warnings = ctx.warnings;
             BoundTableFunction f;
             f.name = "CLEAR_WARNINGS";
             f.estimatedRows = 0;
             f.produce = [warnings](ExecContext&) {
                 if (warnings) {
                     std::lock_guard lock(warnings->mutex);
                     warnings->rows.clear();
                 }
                 return Chunk{std::make_unique<cudf::table>(), {}, {}};
             };
             return f;
         }});
    // AP-23: the issue ledger of this process, latest entries (creekdb/diagnostics.h).
    add({"SHOW_ISSUES", 0, 0, [](const std::vector<Value>&, const TableFunctionContext&) {
             Schema s;
             for (const char* c : {"time", "kind", "location", "reason", "query", "parameters", "data"}) {
                 s.add(c, TypeID::STRING);
             }
             std::vector<std::vector<Value>> rows;
             for (const auto& issue : recentIssues()) {
                 rows.push_back({str(issue.time), str(issue.kind), str(issue.where), str(issue.reason), str(issue.query),
                     str(issue.parameters), str(issue.data)});
             }
             return constantTableFunction("SHOW_ISSUES", std::move(s), std::move(rows));
         }});
    add({"CLEAR_ISSUES", 0, 0, [](const std::vector<Value>&, const TableFunctionContext&) {
             BoundTableFunction f;
             f.name = "CLEAR_ISSUES";
             f.estimatedRows = 0;
             f.produce = [](ExecContext&) {
                 clearRecentIssues();
                 return Chunk{std::make_unique<cudf::table>(), {}, {}};
             };
             return f;
         }});
    // TF-08: keeps an ARRAY column of a table in the GPU cache (vector index builds read it).
    add({"_CACHE_ARRAY_COLUMN_LOCALLY", 2, 2, [](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             const auto& table = ctx.catalog->getTable(args[0].toString());
             const auto& property = table.getProperty(args[1].toString());
             if (property.type.id() != TypeID::ARRAY) {
                 throw BinderException("_CACHE_ARRAY_COLUMN_LOCALLY expects an ARRAY column, " + property.name +
                                       " is " + property.type.toString() + ".");
             }
             Schema s;
             s.add("num_rows", TypeID::INT64);
             BoundTableFunction f;
             f.name = "_CACHE_ARRAY_COLUMN_LOCALLY";
             f.schema = s;
             f.estimatedRows = 1;
             auto id = table.id;
             auto pid = property.id;
             f.produce = [s, id, pid](ExecContext& ec) {
                 int64_t rows = 0;
                 for (uint32_t segment = 0; segment < ec.reader->numSegments(id); segment++) {
                     rows += ec.reader->readSegment(id, segment, {pid}).numRows();
                 }
                 return chunkFromRows(s, {{Value(rows)}});
             };
             return f;
         }});
    // Internal, for IMPORT DATABASE: the last value a sequence handed out.
    {
        TableFunction setSequence{"_SET_SEQUENCE_VALUE", 2, 2,
            [txnOf](const std::vector<Value>& args, const TableFunctionContext& ctx) {
                const auto* q = ctx.catalog->findSequence(args[0].toString());
                if (!q) {
                    throw BinderException("Sequence " + args[0].toString() + " does not exist.");
                }
                auto id = q->id;
                auto value = args[1].get<int64_t>();
                BoundTableFunction f;
                f.name = "_SET_SEQUENCE_VALUE";
                f.estimatedRows = 0;
                f.produce = [txnOf, id, value](ExecContext& ec) {
                    txnOf(ec).setSequenceValue(id, value);
                    return Chunk{std::make_unique<cudf::table>(), {}, {}};
                };
                return f;
            }};
        setSequence.writes = true;
        add(std::move(setSequence));
    }
    add({"CATALOG_VERSION", 0, 0, [](const std::vector<Value>&, const TableFunctionContext& ctx) {
             Schema s;
             s.add("version", TypeID::INT64);
             return constantTableFunction("CATALOG_VERSION", std::move(s),
                 {{Value(static_cast<int64_t>(ctx.catalog->version()))}});
         }});
    add({"DB_VERSION", 0, 0, [](const std::vector<Value>&, const TableFunctionContext&) {
             Schema s;
             s.add("version", TypeID::STRING);
             return constantTableFunction("DB_VERSION", std::move(s), {{str("0.1.0")}});
         }});
    add({"CURRENT_SETTING", 1, 1, [](const std::vector<Value>& args, const TableFunctionContext& ctx) {
             if (args[0].type().id() != TypeID::STRING) {
                 throw BinderException("CURRENT_SETTING expects a setting name.");
             }
             Schema s;
             s.add(args[0].str(), TypeID::STRING);
             return constantTableFunction("CURRENT_SETTING", std::move(s),
                 {{str(ctx.setting(args[0].str()))}});
         }});
}

struct Registry {
    std::mutex mutex;
    std::map<std::string, std::shared_ptr<const TableFunction>> functions;
    Registry() { registerBuiltins(functions); }
};

Registry& registry() {
    static Registry r;
    return r;
}

} // namespace

// ---- projected graphs ------------------------------------------------------------------------

static std::string lowerName(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

void ProjectedGraphs::add(ProjectedGraph graph) {
    std::lock_guard lock(mutex_);
    auto key = lowerName(graph.name);
    if (graphs_.count(key)) {
        throw BinderException("Projected graph " + graph.name + " already exists.");
    }
    graphs_.emplace(key, std::move(graph));
}

void ProjectedGraphs::drop(const std::string& name) {
    std::lock_guard lock(mutex_);
    if (!graphs_.erase(lowerName(name))) {
        throw BinderException("Projected graph " + name + " does not exist.");
    }
}

const ProjectedGraph* ProjectedGraphs::find(const std::string& name) const {
    std::lock_guard lock(mutex_);
    auto it = graphs_.find(lowerName(name));
    return it == graphs_.end() ? nullptr : &it->second;
}

std::vector<ProjectedGraph> ProjectedGraphs::all() const {
    std::lock_guard lock(mutex_);
    std::vector<ProjectedGraph> out;
    for (const auto& [_, g] : graphs_) {
        out.push_back(g);
    }
    return out;
}

const TableFunction* findTableFunction(std::string_view name) {
    auto& r = registry();
    std::lock_guard lock(r.mutex);
    auto it = r.functions.find(upper(name));
    return it == r.functions.end() ? nullptr : it->second.get();
}

std::vector<const TableFunction*> tableFunctions() {
    auto& r = registry();
    std::lock_guard lock(r.mutex);
    std::vector<const TableFunction*> out;
    for (const auto& [_, f] : r.functions) {
        out.push_back(f.get());
    }
    return out;
}

void registerTableFunction(TableFunction function) {
    auto& r = registry();
    std::lock_guard lock(r.mutex);
    function.name = upper(function.name);
    auto name = function.name;
    r.functions[name] = std::make_shared<const TableFunction>(std::move(function));
}

Chunk chunkFromRows(const Schema& schema, const std::vector<std::vector<Value>>& rows) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (size_t c = 0; c < schema.size(); c++) {
        std::vector<Value> values;
        values.reserve(rows.size());
        for (const auto& r : rows) {
            values.push_back(r.at(c));
        }
        columns.push_back(makeColumn(values, schema.types[c]));
    }
    return Chunk{std::make_unique<cudf::table>(std::move(columns)), schema.names, schema.types};
}

namespace {

bool sameValue(const Value& a, const Value& b) {
    if (a.isNull() || b.isNull()) {
        return a.isNull() && b.isNull() && a.type() == b.type();
    }
    return a.type() == b.type() && a == b;
}

bool sameArgs(const std::vector<Value>& a, const std::vector<Value>& b, std::optional<size_t> skip = std::nullopt) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (i != skip && !sameValue(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

bool sameShape(const BoundTableFunction& a, const BoundTableFunction& b) {
    return a.schema.names == b.schema.names && a.schema.types == b.schema.types && a.nodeColumns == b.nodeColumns &&
           a.partialYield == b.partialYield;
}

Chunk produceOnce(const BoundTableFunction& f, ExecContext& ctx) {
    if (f.produce) {
        return f.produce(ctx);
    }
    return chunkFromRows(f.schema, f.hostRows ? *f.hostRows : std::vector<std::vector<Value>>{});
}

// The schema of a batched function's output: BATCH_COLUMN, then the function's columns.
Schema batchedSchema(const Schema& schema) {
    Schema full;
    full.add(BATCH_COLUMN, TypeID::INT64);
    for (size_t i = 0; i < schema.size(); i++) {
        full.add(schema.names[i], schema.types[i]);
    }
    return full;
}

} // namespace

TableFunctionBatchBind batchEachSet(TableFunctionBind bind) {
    return [bind](const std::vector<std::vector<Value>>& sets,
               const TableFunctionContext& ctx) -> std::optional<BoundTableFunction> {
        if (sets.empty()) {
            return std::nullopt;
        }
        // Equal argument lists share one binding and one produce() (agents repeat requests).
        std::vector<size_t> bindingOf(sets.size());
        std::vector<size_t> firstSet;
        auto bounds = std::make_shared<std::vector<BoundTableFunction>>();
        double rows = 0;
        for (size_t s = 0; s < sets.size(); s++) {
            size_t k = 0;
            while (k < firstSet.size() && !sameArgs(sets[firstSet[k]], sets[s])) {
                k++;
            }
            if (k == firstSet.size()) {
                firstSet.push_back(s);
                bounds->push_back(bind(sets[s], ctx));
                if (!sameShape(bounds->front(), bounds->back())) {
                    return std::nullopt;
                }
            }
            bindingOf[s] = k;
            const double e = (*bounds)[k].estimatedRows;
            rows = rows < 0 || e < 0 ? -1 : rows + e;
        }
        BoundTableFunction out;
        out.name = bounds->front().name;
        out.schema = bounds->front().schema;
        out.nodeColumns = bounds->front().nodeColumns;
        out.partialYield = bounds->front().partialYield;
        out.estimatedRows = rows;
        out.produce = [bounds, bindingOf, full = batchedSchema(out.schema)](ExecContext& ec) {
            std::vector<Chunk> chunks;
            for (const auto& b : *bounds) {
                ec.checkInterrupt();
                chunks.push_back(produceOnce(b, ec));
            }
            std::vector<std::unique_ptr<cudf::column>> tags;
            std::vector<cudf::table_view> views;
            for (size_t s = 0; s < bindingOf.size(); s++) {
                auto view = chunks[bindingOf[s]].table->view();
                if (view.num_rows() == 0) {
                    continue;
                }
                tags.push_back(constantColumn(Value(static_cast<int64_t>(s)), view.num_rows()));
                std::vector<cudf::column_view> columns{tags.back()->view()};
                for (cudf::size_type c = 0; c < view.num_columns(); c++) {
                    columns.push_back(view.column(c));
                }
                views.emplace_back(columns);
            }
            if (views.empty()) {
                return makeEmptyChunk(full);
            }
            return makeChunk(cudf::concatenate(views, gpu::stream()), full);
        };
        return out;
    };
}

TableFunctionBatchBind batchByConcatenation(TableFunctionBind bind,
    std::function<std::optional<size_t>(const TableFunctionContext&, size_t)> listArgument, std::string queryColumn) {
    return [bind, listArgument, queryColumn](const std::vector<std::vector<Value>>& sets,
               const TableFunctionContext& ctx) -> std::optional<BoundTableFunction> {
        if (sets.empty()) {
            return std::nullopt;
        }
        const auto index = listArgument(ctx, sets.front().size());
        if (!index || *index >= sets.front().size()) {
            return std::nullopt;
        }
        std::optional<LogicalType> listType;
        for (const auto& set : sets) {
            if (!sameArgs(set, sets.front(), *index)) {
                return std::nullopt;
            }
            const auto& list = set[*index];
            if (list.isNull() || list.type().id() != TypeID::LIST) {
                return std::nullopt; // a file name, NULL, ...: each set alone
            }
            if (!list.children().empty()) {
                if (listType && !(*listType == list.type())) {
                    return std::nullopt;
                }
                listType = list.type();
            }
        }
        // Each set alone first: what it rejects fails the batch here (set by set, each with its own error),
        // and the schema must be that of the combined call.
        std::optional<BoundTableFunction> first;
        for (size_t s = 0; s < sets.size(); s++) {
            bool seen = false;
            for (size_t t = 0; t < s && !seen; t++) {
                seen = sameValue(sets[t][*index], sets[s][*index]);
            }
            if (seen) {
                continue;
            }
            auto alone = bind(sets[s], ctx);
            if (!first) {
                first = std::move(alone);
            } else if (!sameShape(*first, alone)) {
                return std::nullopt;
            }
        }
        const int q = first->schema.indexOf(queryColumn);
        if (q < 0 || !(first->schema.types[q] == LogicalType(TypeID::INT64))) {
            return std::nullopt;
        }
        std::vector<Value> all;
        auto starts = std::make_shared<std::vector<int64_t>>();
        for (const auto& set : sets) {
            starts->push_back(static_cast<int64_t>(all.size()));
            const auto& items = set[*index].children();
            all.insert(all.end(), items.begin(), items.end());
        }
        auto args = sets.front();
        args[*index] = Value::nested(listType ? *listType : sets.front()[*index].type(), std::move(all));
        auto combined = bind(args, ctx);
        if (!sameShape(*first, combined)) {
            return std::nullopt;
        }
        BoundTableFunction out;
        out.name = combined.name;
        out.schema = combined.schema;
        out.nodeColumns = combined.nodeColumns;
        out.partialYield = combined.partialYield;
        out.estimatedRows = combined.estimatedRows;
        out.produce = [inner = std::move(combined), starts, column = static_cast<size_t>(q),
                          full = batchedSchema(first->schema)](ExecContext& ec) {
            auto chunk = produceOnce(inner, ec);
            auto columns = chunk.table->release();
            const auto stream = gpu::stream();
            std::vector<Value> startValues;
            for (auto v : *starts) {
                startValues.emplace_back(v);
            }
            auto startColumn = makeColumn(startValues, LogicalType(TypeID::INT64));
            // The set of a row: the last set whose list starts at or before the row's position.
            auto global = columns[column]->view();
            auto after = cudf::upper_bound(cudf::table_view({startColumn->view()}), cudf::table_view({global}),
                {cudf::order::ASCENDING}, {cudf::null_order::BEFORE}, stream);
            auto set = cudf::binary_operation(after->view(), cudf::numeric_scalar<cudf::size_type>(1, true, stream),
                cudf::binary_operator::SUB, cudf::data_type{cudf::type_id::INT32}, stream);
            auto start = cudf::gather(cudf::table_view({startColumn->view()}), set->view(),
                cudf::out_of_bounds_policy::DONT_CHECK, stream);
            auto local = cudf::binary_operation(global, start->view().column(0), cudf::binary_operator::SUB,
                cudf::data_type{cudf::type_id::INT64}, stream);
            columns[column] = std::move(local);
            columns.insert(columns.begin(), cudf::cast(set->view(), cudf::data_type{cudf::type_id::INT64}, stream));
            return makeChunk(std::make_unique<cudf::table>(std::move(columns)), full);
        };
        return out;
    };
}

BoundTableFunction constantTableFunction(std::string name, Schema schema,
    std::vector<std::vector<Value>> rows) {
    BoundTableFunction f;
    f.name = std::move(name);
    f.schema = schema;
    f.estimatedRows = static_cast<double>(rows.size());
    auto shared = std::make_shared<std::vector<std::vector<Value>>>(std::move(rows));
    f.produce = [schema, shared](ExecContext&) { return chunkFromRows(schema, *shared); };
    f.hostRows = shared;
    return f;
}

TableFunctionCall::TableFunctionCall(BoundTableFunction function)
    : PhysicalOperator(function.schema, {}), function_(std::move(function)) {}

std::optional<Chunk> TableFunctionCall::nextImpl(ExecContext& ctx) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    // G-5: one produce() call can run for as long as the function iterates. Its loops call
    // processor::checkStatement(), which reads this statement's interrupt flag and deadline; the
    // scope makes them visible on this thread whichever thread runs the operator.
    ctx.checkInterrupt();
    StatementScope statement({ctx.sharedInterruptState(), ctx.deadline()});
    auto chunk = function_.produce(ctx);
    return output(std::move(chunk.table));
}

} // namespace creekdb::processor
