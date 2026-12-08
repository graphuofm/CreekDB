// CALL PROJECT_TEMPORAL_GRAPH and the batched temporal table functions T_* (guide/01 §11,
// guide/07 CY-T1 / CY-T2, guide/09 XT-90), registered with the query engine's table-function
// registry. Each call is one batch: one query per seed (column q = position in the seed list).
// Every function is also reachable as TEMPORAL.<name>.
//
//   CALL PROJECT_TEMPORAL_GRAPH('TG', ['Account'], ['Transfer'], 'ts' [, weight := 'amount'])
//   CALL T_REACH('TG', seeds := [{v: 17, t0: 1000, deadline: 1500}, ...], mode := 'DEADLINE')
//   RETURN q, node.id, arrival, hops
//
// Seeds are a LIST of STRUCTs: v = primary key of the node (label = node table name when the graph
// has several), t0 = start time, any other field a per-query parameter (deadline, delta, window,
// rng_seed, ...) overriding the function argument of the same name. Unknown keys fail with the
// seed's position (EC-02). Times may be integers, TIMESTAMPs or DATEs (as the graph's time
// property); deadlines / windows also INTERVALs.

#include <algorithm>
#include <cctype>
#include <map>
#include <string>
#include <optional>
#include <vector>

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/unary.hpp>

#include "common/issue_ledger.h"
#include <limits>
#include "common/limits.h"
#include "creekdb/exception.h"
#include "graph/csr.h"
#include "processor/chunk_util.h"
#include "processor/graph_reader.h"
#include "processor/table_function.h"
#include "storage/file_reader.h"
#include "storage/transaction.h"
#include "temporal/shortcuts.h"
#include "temporal/learning.h"
#include "temporal/analytics.h"
#include "temporal/detail/device.cuh"
#include "temporal/paths.h"
#include "temporal/projection.h"
#include "temporal/queries.h"
#include "temporal/snapshots.h"
#include "temporal/table_functions.h"
#include "temporal/temporal_diff.h"
#include "temporal/temporal_paths.h"

namespace creekdb::temporal {

namespace {

using processor::BoundTableFunction;
using processor::Schema;
using processor::TableFunction;
using processor::TableFunctionContext;

std::string lower(std::string_view s) {
    std::string r(s);
    std::transform(r.begin(), r.end(), r.begin(), [](unsigned char c) { return std::tolower(c); });
    return r;
}
std::string upper(std::string_view s) {
    std::string r(s);
    std::transform(r.begin(), r.end(), r.begin(), [](unsigned char c) { return std::toupper(c); });
    return r;
}

// ---- Arguments --------------------------------------------------------------------------------

class Args {
public:
    Args(std::string fn, const std::vector<Value>& values, const TableFunctionContext& ctx,
        std::vector<std::string> allowed)
        : fn_(std::move(fn)), deferred_(ctx.deferred), restricted_(ctx.restricted) {
        for (size_t i = 0; i < values.size(); ++i) {
            const std::string name = i < ctx.argNames.size() ? lower(ctx.argNames[i]) : "";
            if (name.empty()) {
                if (!named_.empty()) {
                    throw BinderException(fn_ + ": positional arguments must come first.");
                }
                positional_.push_back(values[i]);
            } else {
                if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
                    throw BinderException(fn_ + ": unknown argument " + name + ".");
                }
                named_[name] = values[i];
            }
        }
    }

    const std::string& fn() const { return fn_; }
    // Arguments with parameters not known yet (PREPARE): only the schema is needed.
    bool deferred() const { return deferred_; }
    // The connection is restricted (main/restricted.h): no argument may name a file.
    bool restricted() const { return restricted_; }
    // Named argument `name`, else positional `pos` (when >= 0), else nullptr.
    const Value* get(const std::string& name, int pos = -1) const {
        if (auto it = named_.find(name); it != named_.end()) {
            return &it->second;
        }
        if (pos >= 0 && static_cast<size_t>(pos) < positional_.size()) {
            return &positional_[pos];
        }
        return nullptr;
    }
    const Value& require(const std::string& name, int pos = -1) const {
        const auto* v = get(name, pos);
        if (!v) {
            throw BinderException(fn_ + ": argument " + name + " is required.");
        }
        return *v;
    }
    std::string string(const std::string& name, int pos, const std::string& def) const {
        const auto* v = get(name, pos);
        if (!v || v->isNull()) {
            return def;
        }
        if (v->type().id() != TypeID::STRING) {
            throw BinderException(fn_ + ": " + name + " must be a STRING.");
        }
        return v->str();
    }
    int64_t integer(const std::string& name, int pos, int64_t def) const {
        const auto* v = get(name, pos);
        if (!v || v->isNull()) {
            return def;
        }
        if (!v->type().isInteger()) {
            throw BinderException(fn_ + ": " + name + " must be an integer.");
        }
        return timeOf(*v, LogicalType(TypeID::INT64), fn_ + " " + name);
    }
    // An integer within [lo, hi], compared as the INT64 it was given as (G-19): a value past the
    // 32 bits a kernel takes is refused, never cut.
    int64_t integerIn(const std::string& name, int pos, int64_t def, int64_t lo, int64_t hi) const {
        const int64_t v = integer(name, pos, def);
        if (v != def && (v < lo || v > hi)) {
            throw BinderException(fn_ + ": " + name + " must be in " + std::to_string(lo) + ".." + std::to_string(hi) +
                                  ", not " + std::to_string(v) + ".");
        }
        return v;
    }
    // For arguments a kernel takes as int32; the function's own checks (required, positive) follow.
    int64_t int32Arg(const std::string& name, int pos, int64_t def) const {
        return integerIn(name, pos, def, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max());
    }
    bool boolean(const std::string& name, bool def) const {
        const auto* v = get(name);
        if (!v || v->isNull()) {
            return def;
        }
        if (v->type().id() != TypeID::BOOL) {
            throw BinderException(fn_ + ": " + name + " must be a BOOLEAN.");
        }
        return v->get<bool>();
    }
    double real(const std::string& name, double def) const {
        const auto* v = get(name);
        if (!v || v->isNull()) {
            return def;
        }
        if (v->type().id() == TypeID::DOUBLE) {
            return v->get<double>();
        }
        if (v->type().id() == TypeID::FLOAT) {
            return v->get<float>();
        }
        return static_cast<double>(integer(name, -1, 0));
    }

private:
    std::string fn_;
    bool deferred_ = false;
    bool restricted_ = false;
    std::vector<Value> positional_;
    std::map<std::string, Value> named_;
};

TimeRule ruleOf(const std::string& mode, const std::string& fn) {
    const auto m = upper(mode);
    if (m == "FWD") return TimeRule::FWD;
    if (m == "DEADLINE") return TimeRule::DEADLINE;
    if (m == "WAIT") return TimeRule::WAIT;
    if (m == "BWD") return TimeRule::BWD;
    if (m == "BWD_WINDOW" || m == "WITHIN") return TimeRule::BWD_WINDOW;
    throw BinderException(fn + ": mode must be FWD, DEADLINE, WAIT, BWD or BWD_WINDOW, got " + mode + ".");
}

PathDirection dirOf(const std::string& dir, const std::string& fn) {
    const auto d = upper(dir);
    if (d == "OUT") return PathDirection::OUT;
    if (d == "IN") return PathDirection::IN;
    throw BinderException(fn + ": dir must be OUT or IN, got " + dir + ".");
}

Policy policyOf(const std::string& p, const std::string& fn) {
    const auto u = upper(p);
    if (u == "LAST") return Policy::LAST;
    if (u == "FIRST") return Policy::FIRST;
    if (u == "UNIFORM") return Policy::UNIFORM;
    if (u == "UNIFORM_NR") return Policy::UNIFORM_NR;
    if (u == "EXP") return Policy::EXP;
    throw BinderException(fn + ": policy must be LAST, FIRST, UNIFORM, UNIFORM_NR or EXP.");
}

const char* paramOf(TimeRule rule) {
    switch (rule) {
    case TimeRule::DEADLINE:
        return "deadline";
    case TimeRule::WAIT:
        return "delta";
    case TimeRule::BWD_WINDOW:
        return "window";
    default:
        return nullptr;
    }
}

// ---- Seeds ------------------------------------------------------------------------------------

// The seed list as written: one host struct per query; resolved against storage at execution.
struct SeedSpec {
    std::vector<Value> keys;
    std::vector<int> table; // node table index per seed
    std::vector<int64_t> tau;
    // Per-query int64 parameters (all seeds), by name.
    std::map<std::string, std::vector<int64_t>> params;
    // Parameters that are vertices (target, dst, other): keys resolved like v, per seed.
    std::map<std::string, std::vector<Value>> vertexParams;
};

bool isVertexParam(const std::string& name) {
    return name == "target" || name == "dst" || name == "other" || name == "first_dst" || name == "last_dst";
}

// A time-like parameter: read in the graph's time unit.
bool isTimeParam(const std::string& name) {
    return name == "deadline" || name == "delta" || name == "window" || name == "split";
}

// Struct fields of one seed by lower-case name.
std::map<std::string, Value> fieldsOf(const Value& seed, const std::string& fn, size_t i) {
    if (seed.isNull() || seed.type().id() != TypeID::STRUCT) {
        throw BinderException(fn + ": seed " + std::to_string(i) + " must be a STRUCT {v: ..., t0: ...}.");
    }
    std::map<std::string, Value> f;
    const auto& fields = seed.type().fields();
    for (size_t k = 0; k < fields.size(); ++k) {
        f[lower(fields[k].name)] = seed.children()[k];
    }
    return f;
}

// CY-T2: seeds := 'file.parquet' (or CSV with a header): one seed per row, the columns named like the
// struct fields. Read on the GPU; the seed table then lives on the host like a parameter list.
Value seedsFromFile(const std::string& path, const std::string& fn) {
    auto chunks = storage::readFile(path, storage::ReadOptions{}, nullptr);
    const auto& chunk = chunks.chunk;
    std::vector<StructField> fields;
    for (size_t i = 0; i < chunk.names.size(); ++i) {
        fields.emplace_back(chunk.names[i], chunk.types[i]);
    }
    const auto type = LogicalType::structOf(fields);
    const auto rows = processor::copyTableToHost(chunk.table->view(), chunk.types);
    if (!rows.empty()) {
        ledger::cpuFallback(fn + " seeds file", "the seed list is a host parameter table",
            {{"rows", std::to_string(rows.size())}});
    }
    std::vector<Value> seeds;
    seeds.reserve(rows.size());
    for (auto row : rows) {
        seeds.push_back(Value::nested(type, std::move(row)));
    }
    return Value::nested(LogicalType::list(type), std::move(seeds));
}

// Reads seeds := [...] (or builds them with build()), with the per-query parameters `params`
// taken from the seed fields or from the function argument of the same name.
SeedSpec parseSeeds(const Args& args, const ResolvedProjection& p, const std::vector<std::string>& params,
    const std::map<std::string, int64_t>& defaults = {}) {
    const auto& fn = args.fn();
    const Value& given = args.require("seeds", 1);
    if (given.type().id() == TypeID::STRING && args.restricted()) {
        // The only way a T_* function reaches outside the database; the value may come from a parameter.
        throw BinderException("Restricted connection: " + fn + " takes its seeds as a LIST here, not from a file.");
    }
    const Value list = given.type().id() == TypeID::STRING ? seedsFromFile(given.str(), fn) : given;
    if (list.isNull() || list.type().id() != TypeID::LIST) {
        throw BinderException(fn + ": seeds must be a LIST of STRUCTs or the path of a CSV / Parquet file.");
    }
    SeedSpec s;
    const auto& seeds = list.children();
    for (const auto& name : params) {
        if (isVertexParam(name)) {
            s.vertexParams[name];
        } else {
            s.params[name];
        }
    }
    for (size_t i = 0; i < seeds.size(); ++i) {
        auto f = fieldsOf(seeds[i], fn, i);
        auto v = f.find("v");
        if (v == f.end()) {
            throw BinderException(fn + ": seed " + std::to_string(i) + " has no field v.");
        }
        s.keys.push_back(v->second);
        int table = 0;
        if (auto l = f.find("label"); l != f.end()) {
            table = p.nodeIndex(l->second.str());
            if (table < 0) {
                throw BinderException(fn + ": seed " + std::to_string(i) + ": label " + l->second.str() +
                                      " is not a node table of the graph.");
            }
        } else if (p.nodes.size() > 1) {
            throw BinderException(fn + ": seed " + std::to_string(i) +
                                  " needs a label: the graph has several node tables.");
        }
        s.table.push_back(table);
        const Value* t0 = nullptr;
        for (const char* name : {"t0", "tau", "t", "time"}) {
            if (auto it = f.find(name); it != f.end()) {
                t0 = &it->second;
                break;
            }
        }
        s.tau.push_back(t0 ? timeOf(*t0, p.timeType, fn + " seed " + std::to_string(i) + " t0") : INT64_MIN);
        for (const auto& name : params) {
            const Value* x = nullptr;
            if (auto it = f.find(name); it != f.end()) {
                x = &it->second;
            } else {
                x = args.get(name);
            }
            if (isVertexParam(name)) {
                if (!x && defaults.count(name)) {
                    // Optional: left out for all the seeds or none (checked below).
                    continue;
                }
                if (!x) {
                    throw BinderException(fn + ": seed " + std::to_string(i) + " needs " + name + ".");
                }
                s.vertexParams[name].push_back(*x);
                continue;
            }
            if (!x || x->isNull()) {
                auto d = defaults.find(name);
                if (d == defaults.end()) {
                    throw BinderException(fn + ": seed " + std::to_string(i) + " needs " + name +
                                          " (a seed field or an argument " + name + " := ...).");
                }
                s.params[name].push_back(d->second);
                continue;
            }
            s.params[name].push_back(isTimeParam(name) ? timeOf(*x, p.timeType, fn + " " + name) :
                                                timeOf(*x, LogicalType(TypeID::INT64), fn + " " + name));
        }
    }
    for (const auto& [name, values] : s.vertexParams) {
        if (!values.empty() && values.size() != seeds.size()) {
            throw BinderException(fn + ": " + name + " must be given for all seeds or none.");
        }
    }
    return s;
}

// Offsets of the keys in node table `table`; EC-02 on a missing key.
std::vector<int64_t> lookupKeys(const std::vector<Value>& keys, const std::vector<size_t>& positions,
    const ResolvedProjection& p, int table, const processor::GraphReader& reader, const std::string& fn,
    const std::string& what) {
    if (positions.empty()) {
        return {};
    }
    std::vector<Value> vals;
    for (auto i : positions) {
        vals.push_back(keys[i]);
    }
    const LogicalType& keyType = p.nodeKeyTypes[table];
    std::unique_ptr<cudf::column> col;
    if (vals[0].type() == keyType || vals[0].isNull()) {
        col = processor::makeColumn(vals, keyType);
    } else if (vals[0].type().isInteger() && keyType.isInteger()) {
        std::vector<Value> as64;
        for (auto& v : vals) {
            as64.push_back(v.isNull() ? Value::null(TypeID::INT64) :
                                        Value(timeOf(v, LogicalType(TypeID::INT64), fn)));
        }
        auto c64 = processor::makeColumn(as64, LogicalType(TypeID::INT64));
        col = cudf::cast(c64->view(), toCudfType(keyType));
    } else {
        throw RuntimeException(fn + ": " + what + " " + std::to_string(positions[0]) + ": key " +
                               vals[0].toString() + " does not have the type of the primary key of " +
                               p.nodes[table].label + " (" + keyType.toString() + ").");
    }
    auto offsets = reader.lookupPrimaryKey(p.nodes[table].storageId, col->view());
    auto found = processor::copyColumnToHost(offsets->view(), LogicalType(TypeID::INT64));
    std::vector<int64_t> out;
    for (size_t k = 0; k < found.size(); ++k) {
        if (found[k].isNull()) {
            throw RuntimeException(fn + ": " + what + " " + std::to_string(positions[k]) + ": no " +
                                   p.nodes[table].label + " with primary key " + vals[k].toString() + ".");
        }
        out.push_back(found[k].get<int64_t>());
    }
    return out;
}

// Dense vertex numbers of keys (one per seed), each in its node table.
std::vector<int64_t> denseOf(const std::vector<Value>& keys, const std::vector<int>& table,
    const ResolvedProjection& p, const ProjectedGraph& g, const processor::GraphReader& reader,
    const std::string& fn, const std::string& what) {
    std::vector<int64_t> dense(keys.size());
    for (size_t t = 0; t < p.nodes.size(); ++t) {
        std::vector<size_t> pos;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (table[i] == static_cast<int>(t)) {
                pos.push_back(i);
            }
        }
        auto off = lookupKeys(keys, pos, p, static_cast<int>(t), reader, fn, what);
        if (t < g.representatives.size() && g.representatives[t] && !off.empty()) {
            // tstorage hook (TD-04): the key's vertex, not the version the index happened to give.
            std::vector<Value> offsets;
            for (auto o : off) {
                offsets.emplace_back(o);
            }
            auto column = processor::makeColumn(offsets, LogicalType(TypeID::INT64));
            auto rep = cudf::gather(cudf::table_view({g.representatives[t]->view()}), column->view());
            auto mapped = processor::copyColumnToHost(rep->view().column(0), LogicalType(TypeID::INT64));
            for (size_t k = 0; k < off.size(); ++k) {
                off[k] = mapped[k].template get<int64_t>();
            }
        }
        for (size_t k = 0; k < pos.size(); ++k) {
            dense[pos[k]] = g.base[t] + off[k];
        }
    }
    return dense;
}

DeviceSeeds deviceSeeds(const SeedSpec& s, const ResolvedProjection& p, const ProjectedGraph& g,
    const processor::GraphReader& reader, const std::string& fn) {
    SeedTable t;
    auto dense = denseOf(s.keys, s.table, p, g, reader, fn, "seed");
    for (size_t i = 0; i < dense.size(); ++i) {
        t.add(static_cast<int32_t>(dense[i]), s.tau[i]);
    }
    for (const auto& [name, values] : s.params) {
        t.setParam(name, values);
    }
    for (const auto& [name, keys] : s.vertexParams) {
        if (keys.empty() && s.table.size() > 0) {
            continue; // left out
        }
        auto v = denseOf(keys, s.table, p, g, reader, fn, name + " of seed");
        t.setParam(name, v);
    }
    return uploadSeeds(t, g.numVertices);
}

// ---- Results ----------------------------------------------------------------------------------

enum class Out : uint8_t { Q, NODE, TIME, INT, REL, DURATION, REAL };

struct OutCol {
    int source;  // column of the GPU result
    Out kind;
    std::string name;
};

Schema schemaOf(const std::vector<OutCol>& cols, const ResolvedProjection& p) {
    Schema s;
    for (const auto& c : cols) {
        switch (c.kind) {
        case Out::NODE:
            s.add(c.name, p.nodeType());
            break;
        case Out::REL:
            s.add(c.name, p.relType());
            break;
        case Out::TIME:
            s.add(c.name, p.timeType);
            break;
        case Out::REAL:
            s.add(c.name, TypeID::DOUBLE);
            break;
        default:
            s.add(c.name, TypeID::INT64);
        }
    }
    return s;
}

Chunk toChunk(TableResult& r, const std::vector<OutCol>& cols, const Schema& schema,
    const ResolvedProjection& p, const ProjectedGraph& g, const processor::GraphReader& reader) {
    auto view = r.table->view();
    std::vector<std::unique_ptr<cudf::column>> out;
    for (const auto& c : cols) {
        auto col = view.column(c.source);
        switch (c.kind) {
        case Out::Q:
        case Out::INT:
        case Out::DURATION:
            out.push_back(col.type().id() == cudf::type_id::INT64 ?
                              std::make_unique<cudf::column>(col) :
                              cudf::cast(col, cudf::data_type{cudf::type_id::INT64}));
            break;
        case Out::TIME:
            out.push_back(timeValues(col, p.timeType));
            break;
        case Out::REAL:
            out.push_back(std::make_unique<cudf::column>(col));
            break;
        case Out::NODE: {
            auto ids = denseToInternalId(p, g, col);
            out.push_back(entityValues(p.nodes, p.nodeFields, false, ids->view(), reader));
            break;
        }
        case Out::REL:
            out.push_back(entityValues(p.rels, p.relFields, true, col, reader));
            break;
        }
    }
    return processor::makeChunk(std::make_unique<cudf::table>(std::move(out)), schema);
}

// One T_* function: parses its arguments at bind time and runs on the GPU at execution.
struct Prepared {
    ResolvedProjection projection;
    std::vector<OutCol> cols;
    // Runs the GPU function on the graph and seeds of this execution.
    std::function<TableResult(const ProjectedGraph&, const processor::GraphReader&)> run;
};

BoundTableFunction bound(const std::string& fn, Prepared prep) {
    BoundTableFunction b;
    b.partialYield = true;
    b.name = fn;
    b.schema = schemaOf(prep.cols, prep.projection);
    auto shared = std::make_shared<Prepared>(std::move(prep));
    auto schema = b.schema;
    b.produce = [shared, schema, fn](processor::ExecContext& ctx) {
        if (!ctx.reader) {
            throw InternalException(fn + ": no storage reader");
        }
        auto graph = buildProjectedGraph(shared->projection, *ctx.reader);
        auto result = shared->run(graph, *ctx.reader);
        return toChunk(result, shared->cols, schema, shared->projection, graph, *ctx.reader);
    };
    return b;
}

// PREPARE with parameters: the schema only (bound again with the values at execution).
BoundTableFunction schemaOnly(const std::string& fn, const ResolvedProjection& p,
    const std::vector<OutCol>& cols) {
    BoundTableFunction b;
    b.partialYield = true;
    b.name = fn;
    b.schema = schemaOf(cols, p);
    b.produce = [fn](processor::ExecContext&) -> Chunk {
        throw InternalException(fn + ": executed without its parameters");
    };
    return b;
}

#define GG_TEMPORAL_DEFERRED(fn, p)                                                                \
    if (a.deferred()) {                                                                            \
        return schemaOnly(fn, (p).projection, (p).cols);                                           \
    }

const std::vector<OutCol> ARRIVAL_COLS{{0, Out::Q, "q"}, {1, Out::NODE, "node"},
    {2, Out::TIME, "arrival"}, {3, Out::INT, "hops"}};

std::vector<std::string> withCommon(std::vector<std::string> names) {
    for (const char* n : {"graph", "seeds", "mode", "dir", "strict", "deadline", "delta", "window", "max_expand_rows",
             "group_by_vertex", "share_time_series", "fuse_kernels"}) {
        names.emplace_back(n);
    }
    return names;
}

struct Common {
    TimeRule rule;
    PathDirection dir;
    bool strict;
    ExecOptions exec; // TM-11, TM-12
};

Common common(const Args& a, const std::string& defMode, const std::string& defDir) {
    ExecOptions exec;
    exec.maxExpandRows = a.integer("max_expand_rows", -1, 0);
    exec.groupByVertex = a.boolean("group_by_vertex", false);
    exec.shareTimeSeries = a.boolean("share_time_series", false);
    if (a.get("fuse_kernels")) { // TM-14: chosen when not asked for
        exec.fuse = a.boolean("fuse_kernels", false) ? FuseKernels::ON : FuseKernels::OFF;
    }
    return Common{ruleOf(a.string("mode", -1, defMode), a.fn()), dirOf(a.string("dir", -1, defDir), a.fn()),
        a.boolean("strict", true), exec};
}

std::vector<std::string> ruleParams(TimeRule rule) {
    if (const char* p = paramOf(rule)) {
        return {p};
    }
    return {};
}

ResolvedProjection projectionArg(const Args& a, const TableFunctionContext& ctx) {
    return resolveProjection(a.string("graph", 0, ""), *ctx.catalog, a.fn(), ctx.database);
}

// ---- The functions ----------------------------------------------------------------------------

BoundTableFunction bindKHop(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_KHOP", v, ctx, withCommon({"k"}));
    Prepared p{projectionArg(a, ctx), ARRIVAL_COLS, {}};
    GG_TEMPORAL_DEFERRED("T_KHOP", p)
    const auto c = common(a, "FWD", "OUT");
    const int64_t k = a.int32Arg("k", -1, -1);
    if (k < 0) {
        throw BinderException("T_KHOP: k must be given and >= 0.");
    }
    auto seeds = parseSeeds(a, p.projection, ruleParams(c.rule));
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        auto ds = deviceSeeds(seeds, proj, g, r, "T_KHOP");
        return tKHop(g.graph, ds, static_cast<int32_t>(k), PathOptions{c.rule, c.dir, c.strict, c.exec});
    };
    return bound("T_KHOP", std::move(p));
}

BoundTableFunction bindReach(const std::vector<Value>& v, const TableFunctionContext& ctx,
    const std::string& fn, const std::string& defMode) {
    Args a(fn, v, ctx, withCommon({"max_iter"}));
    Prepared p{projectionArg(a, ctx), ARRIVAL_COLS, {}};
    GG_TEMPORAL_DEFERRED(fn, p)
    const auto c = common(a, defMode, "OUT");
    auto seeds = parseSeeds(a, p.projection, ruleParams(c.rule));
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        auto ds = deviceSeeds(seeds, proj, g, r, fn);
        return tReach(g.graph, ds, PathOptions{c.rule, c.dir, c.strict, c.exec});
    };
    return bound(fn, std::move(p));
}

BoundTableFunction bindCycle(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_CYCLE", v, ctx, withCommon({"k"}));
    Prepared p{projectionArg(a, ctx), {{0, Out::Q, "q"}, {1, Out::TIME, "return_time"}, {2, Out::INT, "hops"}}, {}};
    GG_TEMPORAL_DEFERRED("T_CYCLE", p)
    const int64_t k = a.int32Arg("k", -1, -1);
    if (k < 1) {
        throw BinderException("T_CYCLE: k must be given and >= 1.");
    }
    const bool strict = a.boolean("strict", true);
    const auto exec = common(a, "DEADLINE", "OUT").exec;
    auto seeds = parseSeeds(a, p.projection, {"deadline"}, {{"deadline", INT64_MAX}});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        return tCycle(g.graph, deviceSeeds(seeds, proj, g, r, "T_CYCLE"), static_cast<int32_t>(k), strict, exec);
    };
    return bound("T_CYCLE", std::move(p));
}

BoundTableFunction bindSampleRecent(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_SAMPLE_RECENT", v, ctx, withCommon({"fanouts", "policy", "rng_seed", "lambda", "closed_form"}));
    Prepared p{projectionArg(a, ctx),
        {{0, Out::Q, "q"}, {1, Out::INT, "layer"}, {2, Out::NODE, "node"}, {3, Out::TIME, "tau"},
            {4, Out::NODE, "nbr"}, {5, Out::TIME, "t"}, {6, Out::REL, "rel"}},
        {}};
    GG_TEMPORAL_DEFERRED("T_SAMPLE_RECENT", p)
    const auto& f = a.require("fanouts");
    if (f.type().id() != TypeID::LIST) {
        throw BinderException("T_SAMPLE_RECENT: fanouts must be a LIST of integers.");
    }
    std::vector<int32_t> fanouts;
    for (const auto& x : f.children()) {
        const int64_t fanout = timeOf(x, LogicalType(TypeID::INT64), "T_SAMPLE_RECENT fanouts");
        if (fanout < std::numeric_limits<int32_t>::min() || fanout > std::numeric_limits<int32_t>::max()) {
            throw BinderException("T_SAMPLE_RECENT: fanout " + std::to_string(fanout) + " is out of range."); // G-19
        }
        fanouts.push_back(static_cast<int32_t>(fanout));
    }
    const auto dir = dirOf(a.string("dir", -1, "IN"), a.fn());
    const auto policy = policyOf(a.string("policy", -1, "LAST"), a.fn());
    const bool strict = a.boolean("strict", true);
    const double lambda = a.real("lambda", 0);
    if (!(lambda >= 0)) { // M8: a negative rate makes the weights grow without bound
        throw BinderException("T_SAMPLE_RECENT: lambda must be at least 0.");
    }
    const bool closedForm = a.boolean("closed_form", false); // TM-15
    const auto rule = ruleOf(a.string("mode", -1, "BWD"), a.fn());
    std::vector<std::string> params;
    if (policy == Policy::UNIFORM || policy == Policy::UNIFORM_NR || policy == Policy::EXP) {
        params.push_back("rng_seed");
    }
    if (const char* param = paramOf(rule)) {
        params.emplace_back(param);
    }
    auto seeds = parseSeeds(a, p.projection, params, {{"rng_seed", 0}});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        return tSampleRecent(g.graph, deviceSeeds(seeds, proj, g, r, "T_SAMPLE_RECENT"), fanouts, dir,
            policy, strict, lambda, closedForm, rule);
    };
    return bound("T_SAMPLE_RECENT", std::move(p));
}

BoundTableFunction bindWalk(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_WALK", v, ctx, withCommon({"length", "rng_seed"}));
    Prepared p{projectionArg(a, ctx),
        {{0, Out::Q, "q"}, {1, Out::INT, "step"}, {2, Out::NODE, "node"}, {3, Out::TIME, "t"},
            {4, Out::REL, "rel"}},
        {}};
    GG_TEMPORAL_DEFERRED("T_WALK", p)
    const int64_t length = a.int32Arg("length", -1, -1);
    if (length < 0) {
        throw BinderException("T_WALK: length must be given and >= 0.");
    }
    const auto c = common(a, "FWD", "OUT");
    auto params = ruleParams(c.rule);
    params.push_back("rng_seed");
    auto seeds = parseSeeds(a, p.projection, params, {{"rng_seed", 0}});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        return tWalk(g.graph, deviceSeeds(seeds, proj, g, r, "T_WALK"), static_cast<int32_t>(length),
            c.rule, c.dir, c.strict);
    };
    return bound("T_WALK", std::move(p));
}

BoundTableFunction bindReachSeries(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_REACH_SERIES", v, ctx, withCommon({"v", "times", "label"}));
    Prepared p{projectionArg(a, ctx), {{0, Out::Q, "q"}, {1, Out::INT, "count"}}, {}};
    GG_TEMPORAL_DEFERRED("T_REACH_SERIES", p)
    const Value key = a.require("v");
    const auto& times = a.require("times");
    if (times.type().id() != TypeID::LIST) {
        throw BinderException("T_REACH_SERIES: times must be a LIST.");
    }
    std::vector<int64_t> ts;
    for (const auto& t : times.children()) {
        ts.push_back(timeOf(t, p.projection.timeType, "T_REACH_SERIES times"));
    }
    const int64_t window = timeOf(a.require("window"), p.projection.timeType, "T_REACH_SERIES window");
    int table = 0;
    if (const auto* l = a.get("label")) {
        table = p.projection.nodeIndex(l->str());
    } else if (p.projection.nodes.size() > 1) {
        throw BinderException("T_REACH_SERIES: label is required: the graph has several node tables.");
    }
    if (table < 0) {
        throw BinderException("T_REACH_SERIES: label is not a node table of the graph.");
    }
    const auto dir = dirOf(a.string("dir", -1, "OUT"), a.fn());
    const bool strict = a.boolean("strict", true);
    const bool share = a.boolean("share_time_series", true); // PL-T13
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        auto dense = denseOf({key}, {table}, proj, g, r, "T_REACH_SERIES", "v");
        return tReachSeries(g.graph, static_cast<int32_t>(dense[0]), ts, window, dir, strict, share);
    };
    return bound("T_REACH_SERIES", std::move(p));
}

BoundTableFunction bindCountPaths(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_COUNT_PATHS", v, ctx, withCommon({"k"}));
    Prepared p{projectionArg(a, ctx), {{0, Out::Q, "q"}, {1, Out::NODE, "node"}, {2, Out::INT, "count"}}, {}};
    GG_TEMPORAL_DEFERRED("T_COUNT_PATHS", p)
    const auto c = common(a, "FWD", "OUT");
    const int64_t k = a.int32Arg("k", -1, -1);
    auto seeds = parseSeeds(a, p.projection, ruleParams(c.rule));
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        return tCountPaths(g.graph, deviceSeeds(seeds, proj, g, r, "T_COUNT_PATHS"),
            static_cast<int32_t>(k), PathOptions{c.rule, c.dir, c.strict, c.exec});
    };
    return bound("T_COUNT_PATHS", std::move(p));
}

BoundTableFunction bindTriangles(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_TRIANGLES", v, ctx, withCommon({}));
    Prepared p{projectionArg(a, ctx),
        {{0, Out::Q, "q"}, {1, Out::NODE, "b"}, {2, Out::NODE, "c"}, {3, Out::TIME, "t1"},
            {4, Out::TIME, "t2"}, {5, Out::TIME, "t3"}, {6, Out::REL, "r1"}, {7, Out::REL, "r2"},
            {8, Out::REL, "r3"}},
        {}};
    GG_TEMPORAL_DEFERRED("T_TRIANGLES", p)
    auto seeds = parseSeeds(a, p.projection, {"delta"});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        return tTriangles(g.graph, deviceSeeds(seeds, proj, g, r, "T_TRIANGLES"));
    };
    return bound("T_TRIANGLES", std::move(p));
}

BoundTableFunction bindAsOf(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_ASOF", v, ctx, withCommon({}));
    Prepared p{projectionArg(a, ctx),
        {{0, Out::Q, "q"}, {1, Out::NODE, "nbr"}, {2, Out::TIME, "t"}, {3, Out::REL, "rel"}}, {}};
    GG_TEMPORAL_DEFERRED("T_ASOF", p)
    const auto dir = dirOf(a.string("dir", -1, "IN"), a.fn());
    auto seeds = parseSeeds(a, p.projection, {"window"});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        return tAsOf(g.graph, deviceSeeds(seeds, proj, g, r, "T_ASOF"), dir);
    };
    return bound("T_ASOF", std::move(p));
}

// Path kinds of guide/10 §4 as calls (the TEMPORAL pattern forms map to the same operators).
BoundTableFunction bindPathKind(const std::vector<Value>& v, const TableFunctionContext& ctx,
    const std::string& fn, ParetoKind kind) {
    Args a(fn, v, ctx, withCommon({"weight"}));
    std::vector<OutCol> cols;
    switch (kind) {
    case ParetoKind::FASTEST:
        cols = {{0, Out::Q, "q"}, {1, Out::NODE, "node"}, {2, Out::DURATION, "duration"},
            {3, Out::TIME, "departure"}, {4, Out::TIME, "arrival"}, {5, Out::INT, "hops"}};
        break;
    case ParetoKind::CHEAPEST:
        cols = {{0, Out::Q, "q"}, {1, Out::NODE, "node"}, {2, Out::REAL, "cost"}, {3, Out::TIME, "arrival"},
            {4, Out::INT, "hops"}};
        break;
    default:
        cols = {{0, Out::Q, "q"}, {1, Out::NODE, "node"}, {2, Out::INT, "hops"}, {3, Out::TIME, "arrival"}};
    }
    ResolvedProjection proj = projectionArg(a, ctx);
    if (kind == ParetoKind::CHEAPEST) {
        if (const auto* w = a.get("weight")) {
            if (proj.name.empty() || !findProjection(proj.name, ctx.database)) {
                throw BinderException(fn + ": weight := needs a projected graph.");
            }
            auto def = *findProjection(proj.name, ctx.database);
            proj = resolveTables(def.nodeTables, def.relTables, def.timeProperty, w->str(), *ctx.catalog, fn);
            proj.name = def.name;
        }
    }
    Prepared p{proj, cols, {}};
    GG_TEMPORAL_DEFERRED(fn, p)
    const auto c = common(a, "FWD", "OUT");
    requireParetoLegal(c.rule); // TO-04
    auto seeds = parseSeeds(a, p.projection, ruleParams(c.rule));
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        auto ds = deviceSeeds(seeds, proj, g, r, fn);
        const PathOptions o{c.rule, c.dir, c.strict, c.exec};
        if (kind == ParetoKind::FASTEST) {
            return tFastest(g.graph, ds, o);
        }
        if (kind == ParetoKind::CHEAPEST) {
            return tCheapest(g.graph, ds, o);
        }
        return tFewestHops(g.graph, ds, o);
    };
    return bound(fn, std::move(p));
}

BoundTableFunction bindPaths(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_PATHS", v, ctx, withCommon({"min_hops", "max_hops", "semantics", "max_rows"}));
    Prepared p{projectionArg(a, ctx),
        {{0, Out::Q, "q"}, {1, Out::NODE, "node"}, {2, Out::TIME, "arrival"}, {3, Out::INT, "hops"}}, {}};
    GG_TEMPORAL_DEFERRED("T_PATHS", p)
    const auto c = common(a, "FWD", "OUT");
    const int64_t minHops = a.int32Arg("min_hops", -1, 1), maxHops = a.int32Arg("max_hops", -1, -1);
    if (maxHops < minHops || minHops < 0) {
        throw BinderException("T_PATHS: need 0 <= min_hops <= max_hops (max_hops is required).");
    }
    const auto sem = upper(a.string("semantics", -1, "WALK"));
    const PathSemantics s = sem == "TRAIL" ? PathSemantics::TRAIL : sem == "ACYCLIC" ? PathSemantics::ACYCLIC :
                            sem == "WALK" ? PathSemantics::WALK :
                                            throw BinderException("T_PATHS: semantics must be WALK, TRAIL or ACYCLIC.");
    const int64_t maxRows = a.integer("max_rows", -1, 0);
    auto seeds = parseSeeds(a, p.projection, ruleParams(c.rule));
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        auto ds = deviceSeeds(seeds, proj, g, r, "T_PATHS");
        return temporalPaths(g.graph, ds, queryStep(c.rule, c.dir, c.strict), static_cast<int32_t>(minHops),
            static_cast<int32_t>(maxHops), s, maxRows);
    };
    return bound("T_PATHS", std::move(p));
}

// ST-T2: the T-CSR of the graph, both directions, checked.
BoundTableFunction bindValidate(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_VALIDATE", v, ctx, {"graph"});
    auto proj = projectionArg(a, ctx);
    BoundTableFunction b;
    b.name = "T_VALIDATE";
    b.schema.add("direction", TypeID::STRING);
    b.schema.add("edges", TypeID::INT64);
    b.schema.add("valid", TypeID::BOOL);
    b.schema.add("problem", TypeID::STRING);
    b.estimatedRows = 2;
    b.produce = [proj, schema = b.schema](processor::ExecContext& ctx) {
        auto g = buildProjectedGraph(proj, *ctx.reader);
        std::vector<std::vector<Value>> rows;
        for (auto dir : {PathDirection::OUT, PathDirection::IN}) {
            const auto& csr = g.graph.get(dir);
            const auto problem = validate(csr);
            rows.push_back({Value(std::string(dir == PathDirection::OUT ? "OUT" : "IN")), Value(csr.numEdges()),
                Value(problem.empty()), problem.empty() ? Value::null(TypeID::STRING) : Value(problem)});
        }
        return processor::chunkFromRows(schema, rows);
    };
    return b;
}

// ST-T8: what the temporal cost model reads, as a table (one row per direction).
BoundTableFunction bindGraphStats(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_GRAPH_STATS", v, ctx, {"graph", "quantiles"});
    auto proj = projectionArg(a, ctx);
    // G-6: host and device memory grow with this number (one Value per quantile, twice).
    const int quantiles = static_cast<int>(a.integerIn("quantiles", 1, 65, 2, 4096));
    BoundTableFunction b;
    b.name = "T_GRAPH_STATS";
    const auto timeList = LogicalType::list(proj.timeType);
    const auto intList = LogicalType::list(TypeID::INT64);
    b.schema.add("direction", TypeID::STRING);
    b.schema.add("vertices", TypeID::INT64);
    b.schema.add("edges", TypeID::INT64);
    b.schema.add("min_time", proj.timeType);
    b.schema.add("max_time", proj.timeType);
    b.schema.add("quantiles", timeList);
    b.schema.add("degree_histogram", intList);
    b.estimatedRows = 2;
    b.produce = [=, schema = b.schema](processor::ExecContext& ctx) {
        auto g = buildProjectedGraph(proj, *ctx.reader);
        std::vector<std::vector<Value>> rows;
        auto timeValue = [&](int64_t t) {
            return proj.timeType.id() == TypeID::DATE || proj.timeType.id() == TypeID::INT32 ?
                       Value::fixed(proj.timeType, static_cast<int32_t>(t)) :
                       Value::fixed(proj.timeType, t);
        };
        for (auto dir : {PathDirection::OUT, PathDirection::IN}) {
            const auto stats = computeStats(g.graph.get(dir), quantiles);
            std::vector<Value> qs, hist;
            for (auto t : stats.quantiles) {
                qs.push_back(timeValue(t));
            }
            for (auto c : stats.degreeHistogram) {
                hist.emplace_back(c);
            }
            const bool none = stats.numEdges == 0;
            rows.push_back({Value(std::string(dir == PathDirection::OUT ? "OUT" : "IN")),
                Value(int64_t{g.numVertices}), Value(stats.numEdges),
                none ? Value::null(proj.timeType) : timeValue(stats.minTime),
                none ? Value::null(proj.timeType) : timeValue(stats.maxTime),
                Value::nested(timeList, std::move(qs)), Value::nested(intList, std::move(hist))});
        }
        return processor::chunkFromRows(schema, rows);
    };
    return b;
}

// TL-04 / TL-05: point-in-time features of (entity, time) pairs: never looks at the future.
BoundTableFunction bindDegree(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_DEGREE", v, ctx, withCommon({"lambda"}));
    Prepared p{projectionArg(a, ctx),
        {{0, Out::Q, "q"}, {1, Out::INT, "degree"}, {2, Out::REAL, "decayed"}, {3, Out::TIME, "last"}}, {}};
    GG_TEMPORAL_DEFERRED("T_DEGREE", p)
    const auto dir = dirOf(a.string("dir", -1, "OUT"), a.fn());
    const double lambda = a.real("lambda", 0);
    if (!(lambda >= 0)) {
        throw BinderException("T_DEGREE: lambda must be at least 0.");
    }
    // Per query parameter: window (optional); INT64_MAX = all of the past.
    auto seeds = parseSeeds(a, p.projection, {"window"}, {{"window", INT64_MAX}});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        TableResult out;
        out.table = temporalDegree(g.graph, deviceSeeds(seeds, proj, g, r, "T_DEGREE"), dir, lambda);
        return out;
    };
    return bound("T_DEGREE", std::move(p));
}

BoundTableFunction bindCommonNeighbors(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_COMMON_NEIGHBORS", v, ctx, withCommon({}));
    Prepared p{projectionArg(a, ctx), {{0, Out::Q, "q"}, {1, Out::INT, "count"}}, {}};
    GG_TEMPORAL_DEFERRED("T_COMMON_NEIGHBORS", p)
    const auto dir = dirOf(a.string("dir", -1, "OUT"), a.fn());
    auto seeds = parseSeeds(a, p.projection, {"other", "window"}, {{"window", INT64_MAX}});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        TableResult out;
        out.table = temporalCommonNeighbors(g.graph, deviceSeeds(seeds, proj, g, r, "T_COMMON_NEIGHBORS"), dir);
        return out;
    };
    return bound("T_COMMON_NEIGHBORS", std::move(p));
}

// TL-03: seeds {v: source, t0: time, dst: true destination, split: end of training}.
BoundTableFunction bindNegatives(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_NEGATIVE_SAMPLES", v, ctx, withCommon({"kind", "k", "rng_seed", "split", "first_dst", "last_dst", "hist_ratio"}));
    Prepared p{projectionArg(a, ctx), {{0, Out::Q, "q"}, {1, Out::INT, "j"}, {2, Out::NODE, "neg"}}, {}};
    GG_TEMPORAL_DEFERRED("T_NEGATIVE_SAMPLES", p)
    // TGB_RND and TGB_HIST_RND are TGB's own names for RANDOM and HISTORICAL.
    const auto kindName = upper(a.string("kind", -1, "RANDOM"));
    const NegativeKind kind = kindName == "RANDOM" || kindName == "TGB_RND"          ? NegativeKind::RANDOM :
                              kindName == "HISTORICAL" || kindName == "TGB_HIST_RND" ? NegativeKind::HISTORICAL :
                              kindName == "INDUCTIVE"                                ? NegativeKind::INDUCTIVE :
                                  throw BinderException("T_NEGATIVE_SAMPLES: kind must be RANDOM, HISTORICAL, INDUCTIVE, TGB_RND or TGB_HIST_RND.");
    const double histRatio = a.real("hist_ratio", 0.5);
    const int64_t k = a.int32Arg("k", -1, 1);
    if (k < 1) {
        throw BinderException("T_NEGATIVE_SAMPLES: k must be at least 1.");
    }
    // first_dst and last_dst left out: the range of the data's destinations.
    auto seeds = parseSeeds(a, p.projection, {"dst", "rng_seed", "split", "first_dst", "last_dst"},
        {{"rng_seed", 0}, {"split", INT64_MAX}, {"first_dst", -1}, {"last_dst", -1}});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        TableResult out;
        auto ds = deviceSeeds(seeds, proj, g, r, "T_NEGATIVE_SAMPLES");
        out.table = negativeSamples(g.graph, ds, kind, static_cast<int32_t>(k), histRatio);
        return out;
    };
    return bound("T_NEGATIVE_SAMPLES", std::move(p));
}

// ---- Snapshot sequences (TA-06, TL-05, TN-01, TN-07) --------------------------------------------

std::vector<int64_t> timesArg(const Args& a, const LogicalType& timeType) {
    const auto& times = a.require("times", 1);
    if (times.isNull() || times.type().id() != TypeID::LIST) {
        throw BinderException(a.fn() + ": times must be a LIST.");
    }
    std::vector<int64_t> out;
    for (const auto& t : times.children()) {
        out.push_back(timeOf(t, timeType, a.fn() + " times"));
    }
    return out;
}

std::optional<int64_t> windowArg(const Args& a, const LogicalType& timeType) {
    const auto* w = a.get("window");
    if (!w || w->isNull()) {
        return std::nullopt;
    }
    return timeOf(*w, timeType, a.fn() + " window");
}

// The column of times from the query numbers of a result.
std::unique_ptr<cudf::column> timesOfQueries(cudf::column_view q, const std::vector<int64_t>& times, const LogicalType& type) {
    auto d = detail::toDevice(times.data(), times.size());
    auto out = detail::deviceVector<int64_t>(q.size());
    const int32_t* qp = q.data<int32_t>();
    const int64_t* t = d.data();
    int64_t* o = out.data();
    thrust::for_each_n(detail::policy(), thrust::make_counting_iterator<int64_t>(0), q.size(),
        [=] __device__(int64_t i) { o[i] = t[qp[i]]; });
    gpu::stream().sync();
    const auto n = static_cast<cudf::size_type>(q.size());
    auto c = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, n, out.release(), rmm::device_buffer{}, 0);
    return timeValues(c->view(), type);
}

BoundTableFunction bindEvolution(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_EVOLUTION", v, ctx, {"graph", "times", "window"});
    auto proj = resolveSnapshotGraph(a.string("graph", 0, ""), *ctx.catalog, a.fn(), ctx.database);
    BoundTableFunction b;
    b.name = a.fn();
    b.schema.add("t", proj.timeType);
    b.schema.add("nodes", TypeID::INT64);
    b.schema.add("edges", TypeID::INT64);
    b.schema.add("density", TypeID::DOUBLE);
    b.schema.add("avg_degree", TypeID::DOUBLE);
    b.schema.add("max_degree", TypeID::INT64);
    b.schema.add("components", TypeID::INT64);
    if (a.deferred()) {
        return b;
    }
    const auto times = timesArg(a, proj.timeType);
    const auto window = windowArg(a, proj.timeType);
    b.estimatedRows = static_cast<double>(times.size());
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) {
        auto source = loadSnapshotSource(proj, *ec.reader, window);
        auto r = snapshotEvolution(source, times);
        auto cols = r->release();
        cols[0] = timesOfQueries(cols[0]->view(), times, proj.timeType);
        return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
    };
    return b;
}

BoundTableFunction bindSnapshotAlgorithm(const std::vector<Value>& v, const TableFunctionContext& ctx, const std::string& fn,
    SnapshotAlgorithm algorithm, const char* valueName, TypeID valueType) {
    Args a(fn, v, ctx, {"graph", "times", "window", "damping", "max_iterations", "tolerance", "incremental", "warm_start"});
    auto proj = resolveSnapshotGraph(a.string("graph", 0, ""), *ctx.catalog, a.fn(), ctx.database);
    BoundTableFunction b;
    b.name = fn;
    b.schema.add("t", proj.timeType);
    b.schema.add("node", proj.nodeType());
    b.schema.add(valueName, valueType);
    if (a.deferred()) {
        return b;
    }
    const auto times = timesArg(a, proj.timeType);
    const auto window = windowArg(a, proj.timeType);
    SnapshotAlgorithmOptions options;
    options.damping = a.real("damping", options.damping);
    options.maxIterations = a.integerIn("max_iterations", -1, options.maxIterations, 0, limits::MAX_ALGORITHM_ITERATIONS); // G-5
    options.tolerance = a.real("tolerance", options.tolerance);
    const bool exact = algorithm == SnapshotAlgorithm::WCC || algorithm == SnapshotAlgorithm::SCC || algorithm == SnapshotAlgorithm::KCORE;
    if (a.get("incremental")) {
        if (!exact) {
            throw BinderException(fn + ": incremental applies to WCC, SCC and KCORE; PAGERANK and LOUVAIN take warm_start.");
        }
        options.incremental = a.boolean("incremental", false);
    }
    if (a.get("warm_start")) {
        if (exact) {
            throw BinderException(fn + ": warm_start applies to PAGERANK and LOUVAIN; WCC, SCC and KCORE take incremental.");
        }
        options.warmStart = a.boolean("warm_start", false);
    }
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) mutable {
        auto source = loadSnapshotSource(proj, *ec.reader, window);
        options.reader = ec.reader;
        auto r = snapshotAlgorithm(source, times, algorithm, options);
        auto cols = r->release();
        // Dense vertices -> NODE values.
        ProjectedGraph g;
        g.base = source.base;
        g.numVertices = source.numVertices;
        auto dense = cudf::cast(cols[1]->view(), cudf::data_type{cudf::type_id::INT32});
        auto ids = denseToInternalId(proj, g, dense->view());
        cols[1] = entityValues(proj.nodes, proj.nodeFields, false, ids->view(), *ec.reader);
        cols[0] = timesOfQueries(cols[0]->view(), times, proj.timeType);
        return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
    };
    return b;
}

BoundTableFunction bindCommunityEvolution(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_COMMUNITY_EVOLUTION", v, ctx, {"graph", "times", "window", "threshold"});
    auto proj = resolveSnapshotGraph(a.string("graph", 0, ""), *ctx.catalog, a.fn(), ctx.database);
    BoundTableFunction b;
    b.name = a.fn();
    b.schema.add("t", proj.timeType);
    b.schema.add("event", TypeID::STRING);
    b.schema.add("community", TypeID::INT64);
    b.schema.add("size", TypeID::INT64);
    b.schema.add("related", LogicalType::list(TypeID::INT64));
    if (a.deferred()) {
        return b;
    }
    const auto times = timesArg(a, proj.timeType);
    const auto window = windowArg(a, proj.timeType);
    const double threshold = a.real("threshold", 0.5);
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) {
        auto source = loadSnapshotSource(proj, *ec.reader, window);
        auto r = communityEvolution(source, times, threshold);
        auto cols = r->release();
        auto q32 = cudf::cast(cols[0]->view(), cudf::data_type{cudf::type_id::INT32});
        cols[0] = timesOfQueries(q32->view(), times, proj.timeType);
        return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
    };
    return b;
}

// ---- Temporal analytics (TN-02, TN-03, TN-04, TN-06) ----------------------------------------------

TemporalMeasure measureOf(const std::string& mode, const std::string& fn) {
    const auto m = upper(mode);
    if (m == "EARLIEST") return TemporalMeasure::EARLIEST;
    if (m == "FASTEST") return TemporalMeasure::FASTEST;
    if (m == "SHORTEST") return TemporalMeasure::SHORTEST;
    throw BinderException(fn + ": mode must be EARLIEST, FASTEST or SHORTEST.");
}

// Every live vertex at time t0: one seed each (q = position), with their INTERNAL_IDs.
struct AllSeeds {
    DeviceSeeds seeds;
    std::unique_ptr<cudf::column> ids;
};
AllSeeds allVertexSeeds(const ResolvedProjection& p, const ProjectedGraph& g, const processor::GraphReader& reader, int64_t t0) {
    std::vector<std::unique_ptr<cudf::column>> parts;
    for (size_t t = 0; t < p.nodes.size(); ++t) {
        for (uint32_t s = 0; s < reader.numSegments(p.nodes[t].storageId); ++s) {
            auto c = reader.readSegment(p.nodes[t].storageId, s, {processor::ID_COLUMN});
            if (c.numRows() > 0) {
                parts.push_back(std::move(c.table->release()[0]));
            }
        }
    }
    std::vector<cudf::column_view> views;
    for (const auto& c : parts) {
        views.push_back(c->view());
    }
    AllSeeds out;
    out.ids = views.empty() ? cudf::make_empty_column(cudf::type_id::INT64) : cudf::concatenate(views);
    const auto n = out.ids->size();
    out.seeds.numQueries = n;
    out.seeds.v = detail::deviceVector<int32_t>(n);
    out.seeds.tau = detail::deviceVector<int64_t>(n);
    // Dense numbers from table + offset.
    std::vector<int64_t> tables, bases;
    for (size_t t = 0; t < p.nodes.size(); ++t) {
        tables.push_back(p.nodes[t].storageId);
        bases.push_back(g.base[t]);
    }
    auto dTables = detail::toDevice(tables.data(), tables.size());
    auto dBases = detail::toDevice(bases.data(), bases.size());
    const int64_t* tp = dTables.data();
    const int64_t* bp = dBases.data();
    const int64_t k = static_cast<int64_t>(tables.size());
    const int64_t* ids = out.ids->view().data<int64_t>();
    int32_t* vo = out.seeds.v.data();
    int64_t* to = out.seeds.tau.data();
    thrust::for_each_n(detail::policy(), thrust::make_counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        int64_t base = 0;
        for (int64_t j = 0; j < k; ++j) {
            base = tp[j] == graph::internalIdTable(ids[i]) ? bp[j] : base;
        }
        vo[i] = static_cast<int32_t>(base + graph::internalIdOffset(ids[i]));
        to[i] = t0;
    });
    gpu::stream().sync();
    return out;
}

Chunk nodeValueChunk(const ResolvedProjection& p, const ProjectedGraph& g, const processor::GraphReader& r, const Schema& schema,
    cudf::column_view dense, std::vector<std::unique_ptr<cudf::column>> rest) {
    auto ids = denseToInternalId(p, g, dense);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(entityValues(p.nodes, p.nodeFields, false, ids->view(), r));
    for (auto& c : rest) {
        cols.push_back(std::move(c));
    }
    return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
}

BoundTableFunction bindTemporalPageRank(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_PAGERANK", v, ctx, {"graph", "alpha", "beta"});
    auto proj = projectionArg(a, ctx);
    BoundTableFunction b;
    b.name = a.fn();
    b.schema.add("node", proj.nodeType());
    b.schema.add("rank", TypeID::DOUBLE);
    if (a.deferred()) {
        return b;
    }
    const double alpha = a.real("alpha", 0.85), beta = a.real("beta", 0.5);
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) {
        auto g = buildProjectedGraph(proj, *ec.reader);
        auto r = temporalPageRank(g.graph, alpha, beta)->release();
        std::vector<std::unique_ptr<cudf::column>> rest;
        rest.push_back(std::move(r[1]));
        return nodeValueChunk(proj, g, *ec.reader, schema, r[0]->view(), std::move(rest));
    };
    return b;
}

BoundTableFunction bindCloseness(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_CLOSENESS", v, ctx, {"graph", "t0", "mode", "dir"});
    auto proj = projectionArg(a, ctx);
    BoundTableFunction b;
    b.name = a.fn();
    b.schema.add("node", proj.nodeType());
    b.schema.add("closeness", TypeID::DOUBLE);
    b.schema.add("reached", TypeID::INT64);
    if (a.deferred()) {
        return b;
    }
    const int64_t t0 = timeOf(a.require("t0", 1), proj.timeType, "T_CLOSENESS t0");
    const auto measure = measureOf(a.string("mode", -1, "EARLIEST"), a.fn());
    const auto dir = dirOf(a.string("dir", -1, "OUT"), a.fn());
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) {
        auto g = buildProjectedGraph(proj, *ec.reader);
        auto all = allVertexSeeds(proj, g, *ec.reader, t0);
        auto r = temporalCloseness(g.graph, all.seeds, measure, dir)->release();
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(entityValues(proj.nodes, proj.nodeFields, false, all.ids->view(), *ec.reader));
        cols.push_back(std::move(r[1]));
        cols.push_back(std::move(r[2]));
        return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
    };
    return b;
}

BoundTableFunction bindBetweenness(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_BETWEENNESS", v, ctx, {"graph", "t0", "max_hops", "mode", "max_rows"});
    auto proj = projectionArg(a, ctx);
    BoundTableFunction b;
    b.name = a.fn();
    b.schema.add("node", proj.nodeType());
    b.schema.add("betweenness", TypeID::DOUBLE);
    if (a.deferred()) {
        return b;
    }
    const int64_t t0 = timeOf(a.require("t0", 1), proj.timeType, "T_BETWEENNESS t0");
    const int64_t maxHops = a.int32Arg("max_hops", 2, -1);
    if (maxHops < 1) {
        throw BinderException("T_BETWEENNESS: max_hops must be given and >= 1 (every path up to it is enumerated).");
    }
    const auto measure = measureOf(a.string("mode", -1, "SHORTEST"), a.fn());
    const int64_t maxRows = a.integer("max_rows", -1, 0);
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) {
        auto g = buildProjectedGraph(proj, *ec.reader);
        auto all = allVertexSeeds(proj, g, *ec.reader, t0);
        auto r = temporalBetweenness(g.graph, all.seeds, measure, static_cast<int32_t>(maxHops), maxRows)->release();
        std::vector<std::unique_ptr<cudf::column>> rest;
        rest.push_back(std::move(r[1]));
        return nodeValueChunk(proj, g, *ec.reader, schema, r[0]->view(), std::move(rest));
    };
    return b;
}

// TM-14: T_REACH both ways, with the device memory traffic of the kernels.
BoundTableFunction bindKernelTraffic(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_KERNEL_TRAFFIC", v, ctx, {"graph", "seeds", "mode", "dir", "strict", "deadline", "delta", "window"});
    auto proj = projectionArg(a, ctx);
    BoundTableFunction b;
    b.name = a.fn();
    b.schema.add("kernels", TypeID::STRING);
    b.schema.add("bytes_read", TypeID::INT64);
    b.schema.add("bytes_written", TypeID::INT64);
    b.schema.add("rows", TypeID::INT64);
    b.schema.add("rounds", TypeID::INT64);
    b.schema.add("ms", TypeID::DOUBLE);
    b.schema.add("same_result", TypeID::BOOL);
    if (a.deferred()) {
        return b;
    }
    const auto c = common(a, "FWD", "OUT");
    if (!isMonotoneRule(c.rule)) {
        throw BinderException("T_KERNEL_TRAFFIC: the mode must be monotone (FWD, DEADLINE, BWD): only those run fused.");
    }
    auto seeds = parseSeeds(a, proj, ruleParams(c.rule));
    b.estimatedRows = 2;
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) {
        auto g = buildProjectedGraph(proj, *ec.reader);
        auto ds = deviceSeeds(seeds, proj, g, *ec.reader, "T_KERNEL_TRAFFIC");
        std::vector<std::vector<Value>> rows;
        for (const auto& k : reachKernelTraffic(g.graph, ds, PathOptions{c.rule, c.dir, c.strict, c.exec})) {
            rows.push_back({Value(k.kernels), Value(k.bytesRead), Value(k.bytesWritten), Value(k.rows), Value(static_cast<int64_t>(k.rounds)), Value(k.ms),
                Value(k.sameResult)});
        }
        return processor::chunkFromRows(schema, rows);
    };
    return b;
}

BoundTableFunction bindMotifs(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_MOTIFS", v, ctx, {"graph", "delta", "edges", "max_nodes"});
    auto proj = projectionArg(a, ctx);
    BoundTableFunction b;
    b.name = a.fn();
    b.schema.add("motif", TypeID::STRING);
    b.schema.add("count", TypeID::INT64);
    if (a.deferred()) {
        return b;
    }
    const int64_t delta = timeOf(a.require("delta", 1), proj.timeType, "T_MOTIFS delta");
    const int32_t edges = static_cast<int32_t>(a.int32Arg("edges", -1, 3));
    const int32_t maxNodes = static_cast<int32_t>(a.int32Arg("max_nodes", -1, 3));
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) {
        auto g = buildProjectedGraph(proj, *ec.reader);
        std::vector<std::vector<Value>> rows;
        for (const auto& [motif, count] : temporalMotifs(g.graph, delta, edges, maxNodes)) {
            rows.push_back({Value(motif), Value(count)});
        }
        return processor::chunkFromRows(schema, rows);
    };
    return b;
}

BoundTableFunction bindInfluence(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_INFLUENCE", v, ctx, withCommon({"prob", "runs", "rng_seed"}));
    Prepared p{projectionArg(a, ctx), {{0, Out::Q, "q"}, {1, Out::REAL, "mean"}, {2, Out::REAL, "stddev"}}, {}};
    GG_TEMPORAL_DEFERRED("T_INFLUENCE", p)
    const double prob = a.real("prob", -1);
    const int64_t runs = a.integerIn("runs", -1, 100, std::numeric_limits<int32_t>::min(), limits::MAX_ALGORITHM_ITERATIONS);
    const int64_t rngSeed = a.integer("rng_seed", -1, 0);
    auto seeds = parseSeeds(a, p.projection, {});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        TableResult out;
        out.table = temporalInfluence(g.graph, deviceSeeds(seeds, proj, g, r, "T_INFLUENCE"), prob, static_cast<int32_t>(runs), rngSeed);
        return out;
    };
    return bound("T_INFLUENCE", std::move(p));
}

// TQ-11: CALL TEMPORAL_DIFF(['Person'], ['Knows'], t1, t2).
BoundTableFunction bindDiff(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("TEMPORAL_DIFF", v, ctx, {"nodes", "rels", "t1", "t2"});
    BoundTableFunction b;
    b.name = a.fn();
    b.schema = temporalDiffSchema();
    if (a.deferred()) {
        return b;
    }
    auto names = [&](const char* name, int pos) {
        const auto& l = a.require(name, pos);
        std::vector<std::string> out;
        if (l.isNull()) {
            return out;
        }
        if (l.type().id() == TypeID::STRING) {
            out.push_back(l.str());
            return out;
        }
        if (l.type().id() != TypeID::LIST) {
            throw BinderException("TEMPORAL_DIFF: " + std::string(name) + " must be a LIST of table names.");
        }
        for (const auto& x : l.children()) {
            out.push_back(x.str());
        }
        return out;
    };
    TemporalDiffRequest request;
    request.nodeTables = names("nodes", 0);
    request.relTables = names("rels", 1);
    request.t1 = a.require("t1", 2);
    request.t2 = a.require("t2", 3);
    b.produce = [request](processor::ExecContext& ec) { return temporalDiffTable(request, *ec.reader); };
    return b;
}

// TQ-12: CALL CHANGES('Account', t1, t2): the commits in (t1, t2]: op (insert, update, delete),
// commit_time, txn (the commit time is the transaction's number, TV-01), entity (the row's INTERNAL_ID),
// then the row's properties (an update: the new values).
BoundTableFunction bindChanges(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("CHANGES", v, ctx, {"table", "t1", "t2"});
    const auto name = a.string("table", 0, "");
    const auto* entry = ctx.catalog->findTable(name);
    if (!entry) {
        throw BinderException("CHANGES: there is no table " + name + ".");
    }
    if (!entry->temporal.systemVersioning) {
        throw BinderException("CHANGES: " + name + " is not system-versioned.");
    }
    BoundTableFunction b;
    b.name = a.fn();
    b.schema.add("op", TypeID::STRING);
    b.schema.add("commit_time", TypeID::TIMESTAMP);
    b.schema.add("txn", TypeID::INT64);
    b.schema.add("entity", TypeID::INTERNAL_ID);
    std::vector<catalog::property_id_t> props;
    for (const auto& p : entry->properties) {
        b.schema.add(p.name, p.type);
        props.push_back(p.id);
    }
    if (a.deferred()) {
        return b;
    }
    const LogicalType ts(TypeID::TIMESTAMP);
    const int64_t t1 = timeOf(a.require("t1", 1), ts, "CHANGES t1");
    const int64_t t2 = timeOf(a.require("t2", 2), ts, "CHANGES t2");
    std::vector<catalog::table_id_t> tables;
    if (entry->isNode()) {
        tables.push_back(entry->id);
    } else {
        for (const auto& c : entry->connections) {
            tables.push_back(c.id);
        }
    }
    b.produce = [=, schema = b.schema](processor::ExecContext& ec) {
        std::vector<std::unique_ptr<cudf::table>> parts;
        std::vector<cudf::table_view> views;
        for (auto table : tables) {
            auto chunk = ec.reader->changesBetween(table, props, t1, t2);
            if (chunk.numRows() == 0) {
                continue;
            }
            auto cols = chunk.table->release();
            const size_t n = props.size();
            std::vector<std::unique_ptr<cudf::column>> out;
            out.push_back(std::move(cols[n])); // _CHANGE
            auto commit = std::move(cols[n + 1]);
            out.push_back(timeValues(commit->view(), ts));
            out.push_back(std::move(commit));
            cudf::numeric_scalar<int64_t> tag(static_cast<int64_t>(table) << 48, true, gpu::stream());
            out.push_back(cudf::binary_operation(cols[n + 2]->view(), tag, cudf::binary_operator::BITWISE_OR,
                cudf::data_type{cudf::type_id::INT64}, gpu::stream()));
            for (size_t c = 0; c < n; ++c) {
                out.push_back(std::move(cols[c]));
            }
            parts.push_back(std::make_unique<cudf::table>(std::move(out)));
            views.push_back(parts.back()->view());
        }
        if (views.empty()) {
            return processor::chunkFromRows(schema, {});
        }
        auto all = views.size() == 1 ? std::move(parts[0]) : cudf::concatenate(views, gpu::stream());
        return processor::makeChunk(std::move(all), schema);
    };
    return b;
}

BoundTableFunction bindNode2Vec(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_NODE2VEC", v, ctx, withCommon({"length", "p", "q", "rng_seed"}));
    Prepared p{projectionArg(a, ctx),
        {{0, Out::Q, "q"}, {1, Out::INT, "step"}, {2, Out::NODE, "node"}, {3, Out::TIME, "t"}, {4, Out::REL, "rel"}}, {}};
    GG_TEMPORAL_DEFERRED("T_NODE2VEC", p)
    const int64_t length = a.int32Arg("length", -1, -1);
    if (length < 0) {
        throw BinderException("T_NODE2VEC: length must be given and >= 0.");
    }
    const double pp = a.real("p", 1), qq = a.real("q", 1);
    const int64_t rngSeed = a.integer("rng_seed", -1, 0);
    auto seeds = parseSeeds(a, p.projection, {});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        TableResult out;
        out.table = temporalNode2Vec(g.graph, deviceSeeds(seeds, proj, g, r, "T_NODE2VEC"), static_cast<int32_t>(length), pp, qq, rngSeed);
        return out;
    };
    return bound("T_NODE2VEC", std::move(p));
}

// TE-11: what edges later than `since` add: the step of a continuous query, new edges as seeds.
BoundTableFunction bindNewPaths(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_NEW_PATHS", v, ctx, {"graph", "since", "min_hops", "max_hops", "window", "cycles"});
    Prepared p{projectionArg(a, ctx),
        {{0, Out::NODE, "first"}, {1, Out::NODE, "last"}, {2, Out::REL, "closing"}, {3, Out::TIME, "first_time"},
            {4, Out::TIME, "last_time"}, {5, Out::INT, "hops"}},
        {}};
    GG_TEMPORAL_DEFERRED("T_NEW_PATHS", p)
    const int64_t since = timeOf(a.require("since", 1), p.projection.timeType, "T_NEW_PATHS since");
    const int64_t minHops = a.int32Arg("min_hops", -1, 1), maxHops = a.int32Arg("max_hops", -1, -1);
    const auto* w = a.get("window");
    const int64_t window = w && !w->isNull() ? timeOf(*w, p.projection.timeType, "T_NEW_PATHS window") : -1;
    const bool cycles = a.boolean("cycles", false);
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader&) {
        TableResult out;
        out.table = temporalNewPaths(g.graph, since, static_cast<int32_t>(minHops), static_cast<int32_t>(maxHops), window, cycles);
        return out;
    };
    return bound("T_NEW_PATHS", std::move(p));
}

BoundTableFunction bindProject(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("PROJECT_TEMPORAL_GRAPH", v, ctx, {"name", "nodes", "rels", "time", "weight"});
    ProjectionDefinition def;
    def.name = a.string("name", 0, "");
    if (def.name.empty()) {
        throw BinderException("PROJECT_TEMPORAL_GRAPH: the graph needs a name.");
    }
    auto strings = [&](const std::string& name, int pos) {
        const auto& l = a.require(name, pos);
        std::vector<std::string> out;
        if (l.type().id() == TypeID::STRING) {
            out.push_back(l.str());
            return out;
        }
        if (l.type().id() != TypeID::LIST) {
            throw BinderException("PROJECT_TEMPORAL_GRAPH: " + name + " must be a LIST of table names.");
        }
        for (const auto& x : l.children()) {
            out.push_back(x.str());
        }
        return out;
    };
    def.nodeTables = strings("nodes", 1);
    def.relTables = strings("rels", 2);
    def.timeProperty = a.string("time", 3, "");
    def.weightProperty = a.string("weight", 4, "");
    if (def.timeProperty.empty()) {
        throw BinderException("PROJECT_TEMPORAL_GRAPH: the time property is required.");
    }
    // Validate now; define when the statement runs.
    resolveTables(def.nodeTables, def.relTables, def.timeProperty, def.weightProperty, *ctx.catalog,
        "PROJECT_TEMPORAL_GRAPH");
    BoundTableFunction b;
    b.name = "PROJECT_TEMPORAL_GRAPH";
    b.schema.add("name", TypeID::STRING);
    b.estimatedRows = 1;
    b.produce = [def, schema = b.schema, scope = ctx.database](processor::ExecContext&) {
        defineProjection(def, scope);
        return processor::chunkFromRows(schema, {{Value(def.name)}});
    };
    return b;
}

// CALL DROP_TEMPORAL_GRAPH(name): forgets a projection of this database (G-12).
BoundTableFunction bindDropProject(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("DROP_TEMPORAL_GRAPH", v, ctx, {"name"});
    const std::string name = a.string("name", 0, "");
    if (!ctx.deferred && !findProjection(name, ctx.database)) {
        throw BinderException("DROP_TEMPORAL_GRAPH: temporal projection " + name + " does not exist.");
    }
    BoundTableFunction b;
    b.name = "DROP_TEMPORAL_GRAPH";
    b.schema.add("name", TypeID::STRING);
    b.estimatedRows = 1;
    b.produce = [name, schema = b.schema, scope = ctx.database](processor::ExecContext&) {
        dropProjection(name, scope);
        return processor::chunkFromRows(schema, {{Value(name)}});
    };
    return b;
}

// ---- temporal shortcut index (IX-T1..IX-T4; owner: tstorage) --------------------------------------

const std::vector<OutCol> EARLIEST_COLS{{0, Out::Q, "q"}, {1, Out::NODE, "node"}, {2, Out::TIME, "arrival"},
    {3, Out::INT, "rounds"}, {4, Out::INT, "relaxations"}};

// T_EARLIEST(graph, seeds := ..., use_index := true): earliest arrival (FWD, strict). Shortcuts are used
// when the graph is one rel pair with an index; the rounds and work are reported in every row.
BoundTableFunction bindEarliest(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_EARLIEST", v, ctx, withCommon({"use_index"}));
    Prepared p{projectionArg(a, ctx), EARLIEST_COLS, {}};
    GG_TEMPORAL_DEFERRED("T_EARLIEST", p)
    auto seeds = parseSeeds(a, p.projection, {});
    const bool useIndex = a.boolean("use_index", true);
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        auto ds = deviceSeeds(seeds, proj, g, r, "T_EARLIEST");
        std::shared_ptr<const ShortcutTable> table;
        if (useIndex && proj.parts.size() == 1 && proj.nodes.size() == 1 && !g.representatives[0]) {
            table = r.temporalShortcuts(proj.parts[0].connection);
        }
        auto run = tEarliest(g.graph, ds, table.get());
        TableResult out;
        out.table = std::move(run.table);
        return out;
    };
    return bound("T_EARLIEST", std::move(p));
}

// T_TIME_EXPANDED_REACH(graph, seeds := ...): the same through a static time-expanded graph.
BoundTableFunction bindTimeExpanded(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    Args a("T_TIME_EXPANDED_REACH", v, ctx, withCommon({}));
    Prepared p{projectionArg(a, ctx), EARLIEST_COLS, {}};
    GG_TEMPORAL_DEFERRED("T_TIME_EXPANDED_REACH", p)
    auto seeds = parseSeeds(a, p.projection, {});
    auto proj = p.projection;
    p.run = [=](const ProjectedGraph& g, const processor::GraphReader& r) {
        auto ds = deviceSeeds(seeds, proj, g, r, "T_TIME_EXPANDED_REACH");
        auto run = tTimeExpandedReach(g.graph, ds);
        TableResult out;
        out.table = std::move(run.table);
        return out;
    };
    return bound("T_TIME_EXPANDED_REACH", std::move(p));
}

// CREATE_TEMPORAL_SHORTCUTS(rel table, min_degree := d, stride := s): without both, the density the cost
// model picks on the current graph (IX-T3).
BoundTableFunction bindCreateShortcuts(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    if (v.empty() || v[0].isNull() || v[0].type().id() != TypeID::STRING) {
        throw BinderException("CREATE_TEMPORAL_SHORTCUTS needs the name of a rel table.");
    }
    const auto* t = ctx.catalog->findTable(v[0].str());
    if (!t || !t->isRel() || !t->temporal.hasEventTime()) {
        throw BinderException("CREATE_TEMPORAL_SHORTCUTS needs a rel table with EVENT TIME.");
    }
    if (t->connections.size() != 1 || t->connections[0].src != t->connections[0].dst) {
        throw BinderException("CREATE_TEMPORAL_SHORTCUTS needs one FROM-TO pair over one node table.");
    }
    int64_t minDegree = -1, stride = -1;
    for (size_t i = 1; i < v.size() && i < ctx.argNames.size(); i++) {
        std::string name = upper(ctx.argNames[i]);
        // G-7: get<int64_t>() does not look at the type; a DOUBLE or a STRING gave its bits.
        if ((name == "MIN_DEGREE" || name == "STRIDE") && (v[i].isNull() || !v[i].type().isInteger())) {
            throw BinderException("CREATE_TEMPORAL_SHORTCUTS: " + ctx.argNames[i] + " must be an integer.");
        }
        if (name == "MIN_DEGREE") {
            minDegree = timeOf(v[i], LogicalType(TypeID::INT64), "CREATE_TEMPORAL_SHORTCUTS min_degree");
        } else if (name == "STRIDE") {
            stride = timeOf(v[i], LogicalType(TypeID::INT64), "CREATE_TEMPORAL_SHORTCUTS stride");
        } else {
            throw BinderException("CREATE_TEMPORAL_SHORTCUTS has no argument " + ctx.argNames[i] + ".");
        }
    }
    if ((minDegree < 0) != (stride < 0) || stride == 0) {
        throw BinderException("CREATE_TEMPORAL_SHORTCUTS: give both min_degree and a positive stride, or neither.");
    }
    // G-7: checked as 64 bits, before the stride is stored as 32 (2^32 used to become 0: a loop
    // that never ends, kept in the catalog).
    if (stride > std::numeric_limits<int32_t>::max()) {
        throw BinderException("CREATE_TEMPORAL_SHORTCUTS: stride must be at most 2147483647.");
    }
    if (ctx.catalog->findIndex(t->id, SHORTCUT_INDEX_NAME)) {
        throw BinderException("Table " + t->name + " already has temporal shortcuts.");
    }
    BoundTableFunction b;
    b.name = "CREATE_TEMPORAL_SHORTCUTS";
    b.schema.add("min_degree", TypeID::INT64);
    b.schema.add("stride", TypeID::INT64);
    auto schema = b.schema;
    auto table = t->id;
    auto connection = t->connections[0].id;
    auto time = t->temporal.eventTime;
    b.produce = [=](processor::ExecContext& ec) {
        ShortcutConfig config{minDegree, static_cast<int32_t>(stride)};
        if (minDegree < 0) {
            auto graph = ec.transaction->temporalGraph(connection);
            if (!graph) {
                throw RuntimeException("CREATE_TEMPORAL_SHORTCUTS: the time column has an unsupported type.");
            }
            config = chooseShortcutDensity(*graph);
        }
        catalog::IndexDefinition ix;
        ix.name = SHORTCUT_INDEX_NAME;
        ix.table = table;
        ix.indexType = SHORTCUT_INDEX_TYPE;
        ix.properties = {time};
        ix.options = shortcutOptions(config);
        ec.transaction->catalogForWrite().createIndex(ix);
        return processor::chunkFromRows(schema, {{Value(config.minDegree), Value(static_cast<int64_t>(config.stride))}});
    };
    return b;
}

BoundTableFunction bindDropShortcuts(const std::vector<Value>& v, const TableFunctionContext& ctx) {
    if (v.empty() || v[0].isNull() || v[0].type().id() != TypeID::STRING) {
        throw BinderException("DROP_TEMPORAL_SHORTCUTS needs the name of a rel table.");
    }
    const auto& t = ctx.catalog->getTable(v[0].str());
    if (!ctx.catalog->findIndex(t.id, SHORTCUT_INDEX_NAME)) {
        throw BinderException("Table " + t.name + " has no temporal shortcuts.");
    }
    BoundTableFunction b;
    b.name = "DROP_TEMPORAL_SHORTCUTS";
    b.schema.add("result", TypeID::STRING);
    auto schema = b.schema;
    auto table = t.id;
    auto name = t.name;
    b.produce = [=](processor::ExecContext& ec) {
        ec.transaction->catalogForWrite().dropIndex(table, SHORTCUT_INDEX_NAME);
        return processor::chunkFromRows(schema, {{Value("Temporal shortcuts of " + name + " dropped.")}});
    };
    return b;
}

// ARCH-R4: where the seed list is: seeds := ..., else the second positional argument.
std::optional<size_t> seedsArgument(const TableFunctionContext& ctx, size_t args) {
    for (size_t i = 0; i < args && i < ctx.argNames.size(); i++) {
        if (lower(ctx.argNames[i]) == "seeds") {
            return i;
        }
    }
    if (args > 1 && (ctx.argNames.size() < 2 || ctx.argNames[1].empty())) {
        return 1;
    }
    return std::nullopt;
}

// How a function takes part in a batch of parameter sets (ARCH-R4).
enum class Batch {
    NONE,  // set by set (no bindBatch)
    SEEDS, // the sets' seed lists in one call: queries per seed do not affect each other
    EACH,  // each set bound and run alone in one operator (random draws keyed by position, per-call counters)
};

// What a restricted connection may call (main/restricted.h; pinned by test/c_api/restricted_registry_test):
// functions that read the tables of a rel table or temporal projection and compute on the GPU, nothing
// else. Their one way out, seeds := 'file', is refused in parseSeeds. Reviewed 2026-12-08 (bind functions
// here and the kernels they call: no files, network, clock, settings, session, catalog or process state;
// random draws are counter-based on rng_seed). Left out on purpose:
//   PROJECT_TEMPORAL_GRAPH, DROP_TEMPORAL_GRAPH      change the database's projections
//   CREATE_ / DROP_TEMPORAL_SHORTCUTS                write the catalog
//   CHANGES                                          transaction time (system-versioned tables)
//   T_KERNEL_TRAFFIC, T_TIME_EXPANDED_REACH          diagnostics / the reference form of T_EARLIEST
//   T_SAMPLE_RECENT, T_WALK, T_NODE2VEC, T_NEGATIVE_SAMPLES, T_INFLUENCE
//                                                    sampling for graph learning: pure, but not asked for yet
//   TEMPORAL.<name>                                  qualified names are refused in restricted mode anyway
bool restrictedSafeTemporal(std::string_view name) {
    static const char* const SAFE[] = {"T_KHOP", "T_REACH", "T_REACH_WAIT", "T_EARLIEST", "T_REACH_SERIES",
        "T_FASTEST", "T_SHORTEST", "T_WSHORTEST", "T_PATHS", "T_COUNT_PATHS", "T_NEW_PATHS", "T_CYCLE",
        "T_TRIANGLES", "T_MOTIFS", "T_ASOF", "T_DEGREE", "T_COMMON_NEIGHBORS", "T_PAGERANK", "T_CLOSENESS",
        "T_BETWEENNESS", "T_SNAPSHOT_WCC", "T_SNAPSHOT_SCC", "T_SNAPSHOT_KCORE", "T_SNAPSHOT_PAGERANK",
        "T_SNAPSHOT_LOUVAIN", "T_EVOLUTION", "T_COMMUNITY_EVOLUTION", "TEMPORAL_DIFF", "T_GRAPH_STATS",
        "T_VALIDATE"};
    return std::find_if(std::begin(SAFE), std::end(SAFE), [&](const char* s) { return name == s; }) != std::end(SAFE);
}

void registerAll() {
    auto add = [](const char* name, size_t maxArgs,
                   std::function<BoundTableFunction(const std::vector<Value>&, const TableFunctionContext&)> bind,
                   Batch batch = Batch::NONE) {
        TableFunction f{name, 1, maxArgs, bind};
        if (batch == Batch::SEEDS) {
            f.bindBatch = processor::batchByConcatenation(bind, seedsArgument, "q");
        } else if (batch == Batch::EACH) {
            f.bindBatch = processor::batchEachSet(bind);
        }
        f.restrictedSafe = restrictedSafeTemporal(name);
        processor::registerTableFunction(f);
        f.restrictedSafe = false;
        f.name = std::string("TEMPORAL.") + name;
        processor::registerTableFunction(std::move(f));
    };
    const auto S = Batch::SEEDS, E = Batch::EACH;
    add("PROJECT_TEMPORAL_GRAPH", 5, bindProject);
    add("DROP_TEMPORAL_GRAPH", 1, bindDropProject);
    add("T_KHOP", 16, bindKHop, S);
    add("T_REACH", 17, [](const auto& v, const auto& c) { return bindReach(v, c, "T_REACH", "FWD"); }, S);
    add("T_REACH_WAIT", 17, [](const auto& v, const auto& c) { return bindReach(v, c, "T_REACH_WAIT", "WAIT"); }, S);
    add("T_CYCLE", 16, bindCycle, S);
    add("T_SAMPLE_RECENT", 18, bindSampleRecent, E);
    add("T_WALK", 16, bindWalk, E);
    add("T_REACH_SERIES", 16, bindReachSeries, E);
    add("T_COUNT_PATHS", 16, bindCountPaths, S);
    add("T_TRIANGLES", 16, bindTriangles, S);
    add("T_ASOF", 16, bindAsOf, S);
    add("T_FASTEST", 12, [](const auto& v, const auto& c) { return bindPathKind(v, c, "T_FASTEST", ParetoKind::FASTEST); }, S);
    add("T_SHORTEST", 12, [](const auto& v, const auto& c) { return bindPathKind(v, c, "T_SHORTEST", ParetoKind::FEWEST); }, S);
    add("T_WSHORTEST", 12, [](const auto& v, const auto& c) { return bindPathKind(v, c, "T_WSHORTEST", ParetoKind::CHEAPEST); }, S);
    add("T_PATHS", 14, bindPaths, S);
    add("T_EARLIEST", 12, bindEarliest, E);
    add("T_TIME_EXPANDED_REACH", 12, bindTimeExpanded, E);
    TableFunction createShortcuts{"CREATE_TEMPORAL_SHORTCUTS", 1, 3, bindCreateShortcuts};
    createShortcuts.writes = true;
    processor::registerTableFunction(std::move(createShortcuts));
    TableFunction dropShortcuts{"DROP_TEMPORAL_SHORTCUTS", 1, 1, bindDropShortcuts};
    dropShortcuts.writes = true;
    processor::registerTableFunction(std::move(dropShortcuts));
    add("T_VALIDATE", 1, bindValidate);
    add("T_GRAPH_STATS", 2, bindGraphStats);
    add("T_DEGREE", 12, bindDegree, S);
    add("T_COMMON_NEIGHBORS", 12, bindCommonNeighbors, S);
    add("T_NEGATIVE_SAMPLES", 14, bindNegatives, E);
    add("T_EVOLUTION", 3, bindEvolution);
    using A = SnapshotAlgorithm;
    add("T_SNAPSHOT_WCC", 8, [](const auto& v, const auto& c) { return bindSnapshotAlgorithm(v, c, "T_SNAPSHOT_WCC", A::WCC, "group_id", TypeID::INT64); });
    add("T_SNAPSHOT_SCC", 8, [](const auto& v, const auto& c) { return bindSnapshotAlgorithm(v, c, "T_SNAPSHOT_SCC", A::SCC, "group_id", TypeID::INT64); });
    add("T_SNAPSHOT_KCORE", 8, [](const auto& v, const auto& c) { return bindSnapshotAlgorithm(v, c, "T_SNAPSHOT_KCORE", A::KCORE, "k_degree", TypeID::INT64); });
    add("T_SNAPSHOT_PAGERANK", 8, [](const auto& v, const auto& c) { return bindSnapshotAlgorithm(v, c, "T_SNAPSHOT_PAGERANK", A::PAGERANK, "rank", TypeID::DOUBLE); });
    add("T_SNAPSHOT_LOUVAIN", 8, [](const auto& v, const auto& c) { return bindSnapshotAlgorithm(v, c, "T_SNAPSHOT_LOUVAIN", A::LOUVAIN, "louvain_id", TypeID::INT64); });
    add("T_COMMUNITY_EVOLUTION", 4, bindCommunityEvolution);
    add("TEMPORAL_DIFF", 4, bindDiff);
    add("CHANGES", 3, bindChanges);
    add("T_NODE2VEC", 16, bindNode2Vec);
    add("T_NEW_PATHS", 6, bindNewPaths);
    add("T_PAGERANK", 3, bindTemporalPageRank);
    add("T_CLOSENESS", 4, bindCloseness);
    add("T_BETWEENNESS", 5, bindBetweenness);
    add("T_MOTIFS", 4, bindMotifs);
    add("T_KERNEL_TRAFFIC", 8, bindKernelTraffic);
    add("T_INFLUENCE", 14, bindInfluence);
}

[[maybe_unused]] const bool registered = [] {
    registerAll();
    return true;
}();

} // namespace

} // namespace creekdb::temporal
