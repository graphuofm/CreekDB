#include "temporal/projection.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <mutex>

#include <thrust/binary_search.h>
#include <thrust/for_each.h>
#include <thrust/logical.h>
#include <thrust/iterator/counting_iterator.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/utilities/bit.hpp>

#include "creekdb/exception.h"
#include "graph/csr.h"
#include "processor/chunk_util.h"
#include "processor/graph_reader.h"
#include "processor/table_function.h"
#include "temporal/detail/device.cuh"

namespace creekdb::temporal {

using catalog::INVALID_PROPERTY_ID;
using catalog::property_id_t;
using catalog::table_id_t;
using detail::deviceVector;
using detail::policy;

namespace {

std::string upper(std::string_view s) {
    std::string r(s);
    std::transform(r.begin(), r.end(), r.begin(), [](unsigned char c) { return std::toupper(c); });
    return r;
}

struct Registry {
    std::mutex mutex;
    std::map<std::string, ProjectionDefinition> defs;
};

Registry& registry(processor::DatabaseState* scope) {
    static Registry r;
    return scope ? *scope->get<Registry>("temporal_projections") : r;
}

bool isTimeType(TypeID t) {
    return t == TypeID::INT64 || t == TypeID::INT32 || t == TypeID::INT16 || t == TypeID::INT8 ||
           t == TypeID::TIMESTAMP || t == TypeID::DATE;
}

// Merges `entry`'s properties into fields (by name; equal names must have equal types).
void mergeFields(const catalog::TableEntry& entry,
    std::vector<StructField>& fields, std::string_view function) {
    for (const auto& p : entry.properties) {
        bool found = false;
        for (const auto& f : fields) {
            if (f.name == p.name) {
                if (*f.type != p.type) {
                    throw BinderException(std::string(function) + ": property " + p.name +
                                          " has different types in the projected tables.");
                }
                found = true;
            }
        }
        if (!found) {
            fields.emplace_back(p.name, p.type);
        }
    }
}

std::vector<property_id_t> fieldIds(const catalog::TableEntry& entry,
    const std::vector<StructField>& fields) {
    std::vector<property_id_t> ids;
    for (const auto& f : fields) {
        const auto* p = entry.findProperty(f.name);
        ids.push_back(p ? p->id : INVALID_PROPERTY_ID);
    }
    return ids;
}

} // namespace

void defineProjection(ProjectionDefinition definition, processor::DatabaseState* scope) {
    auto& r = registry(scope);
    std::lock_guard lock(r.mutex);
    const auto key = upper(definition.name);
    if (r.defs.size() >= MAX_PROJECTIONS && !r.defs.count(key)) {
        throw RuntimeException("PROJECT_TEMPORAL_GRAPH: this database already has " + std::to_string(MAX_PROJECTIONS) +
                               " temporal projections; drop one with CALL DROP_TEMPORAL_GRAPH(name).");
    }
    r.defs[key] = std::move(definition);
}

std::optional<ProjectionDefinition> findProjection(std::string_view name, processor::DatabaseState* scope) {
    auto& r = registry(scope);
    std::lock_guard lock(r.mutex);
    auto it = r.defs.find(upper(name));
    if (it == r.defs.end()) {
        return std::nullopt;
    }
    return it->second;
}

bool dropProjection(std::string_view name, processor::DatabaseState* scope) {
    auto& r = registry(scope);
    std::lock_guard lock(r.mutex);
    return r.defs.erase(upper(name)) > 0;
}

int ResolvedProjection::nodeIndex(std::string_view label) const {
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (upper(nodes[i].label) == upper(label)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

ResolvedProjection resolveTables(const std::vector<std::string>& nodeTables,
    const std::vector<std::string>& relTables, const std::string& timeProperty,
    const std::string& weightProperty, const catalog::Catalog& catalog, std::string_view function) {
    const std::string fn(function);
    ResolvedProjection p;
    std::vector<const catalog::TableEntry*> nodes;
    for (const auto& n : nodeTables) {
        const auto& e = catalog.getTable(n);
        if (!e.isNode()) {
            throw BinderException(fn + ": " + n + " is not a node table.");
        }
        nodes.push_back(&e);
    }
    std::vector<const catalog::TableEntry*> rels;
    for (const auto& r : relTables) {
        const auto& e = catalog.getTable(r);
        if (!e.isRel()) {
            throw BinderException(fn + ": " + r + " is not a rel table.");
        }
        rels.push_back(&e);
        if (nodeTables.empty()) {
            for (const auto& c : e.connections) {
                for (auto t : {c.src, c.dst}) {
                    const auto& n = catalog.getTable(t);
                    if (std::find(nodes.begin(), nodes.end(), &n) == nodes.end()) {
                        nodes.push_back(&n);
                    }
                }
            }
        }
    }
    if (nodes.empty() || rels.empty()) {
        throw BinderException(fn + ": a temporal graph needs node and rel tables.");
    }
    for (const auto* n : nodes) {
        mergeFields(*n, p.nodeFields, fn);
    }
    for (const auto* n : nodes) {
        p.nodes.push_back(EntitySource{n->id, n->name, fieldIds(*n, p.nodeFields)});
        p.nodeKeyTypes.push_back(n->primaryKeyProperty().type);
    }
    for (const auto* r : rels) {
        mergeFields(*r, p.relFields, fn);
    }
    bool haveTime = false;
    for (const auto* r : rels) {
        const auto* t = r->findProperty(timeProperty);
        if (!t) {
            throw BinderException(fn + ": rel table " + r->name + " has no property " + timeProperty +
                                  ".");
        }
        if (!isTimeType(t->type.id())) {
            throw BinderException(fn + ": the time property must be an integer, TIMESTAMP or DATE, " +
                                  r->name + "." + timeProperty + " is " + t->type.toString() + ".");
        }
        if (haveTime && t->type != p.timeType) {
            throw BinderException(fn + ": the time properties of the rel tables differ in type.");
        }
        p.timeType = t->type;
        haveTime = true;
        property_id_t weight = INVALID_PROPERTY_ID;
        if (!weightProperty.empty()) {
            const auto* w = r->findProperty(weightProperty);
            if (!w || !w->type.isNumeric()) {
                throw BinderException(fn + ": rel table " + r->name + " has no numeric property " +
                                      weightProperty + ".");
            }
            weight = w->id;
            p.weighted = true;
        }
        for (const auto& c : r->connections) {
            int s = -1, d = -1;
            for (size_t i = 0; i < nodes.size(); ++i) {
                s = nodes[i]->id == c.src ? static_cast<int>(i) : s;
                d = nodes[i]->id == c.dst ? static_cast<int>(i) : d;
            }
            if (s < 0 || d < 0) {
                continue;
            }
            p.parts.push_back({c.id, s, d, t->id, weight});
            p.rels.push_back(EntitySource{c.id, r->name, fieldIds(*r, p.relFields)});
        }
    }
    if (p.parts.empty()) {
        throw BinderException(fn + ": no rel table connects the projected node tables.");
    }
    return p;
}

ResolvedProjection resolveProjection(std::string_view graph, const catalog::Catalog& catalog,
    std::string_view function, processor::DatabaseState* scope) {
    if (auto def = findProjection(graph, scope)) {
        auto p = resolveTables(def->nodeTables, def->relTables, def->timeProperty,
            def->weightProperty, catalog, function);
        p.name = def->name;
        return p;
    }
    if (const auto* e = catalog.findTable(graph); e && e->isRel() && e->temporal.hasEventTime()) {
        const auto* t = e->findProperty(e->temporal.eventTime);
        auto p = resolveTables({}, {e->name}, t->name, "", catalog, function);
        p.name = e->name;
        return p;
    }
    throw BinderException(std::string(function) + ": temporal graph " + std::string(graph) +
                          " does not exist (CALL PROJECT_TEMPORAL_GRAPH first, or name a rel "
                          "table with EVENT TIME).");
}

// ---- Building the T-CSR ---------------------------------------------------------------------

namespace {

// Reads an integer-like column (INT8..INT64, TIMESTAMP, DATE) as int64.
struct IntReader {
    const void* data;
    int width;
    __device__ int64_t operator()(int64_t i) const {
        switch (width) {
        case 1:
            return static_cast<const int8_t*>(data)[i];
        case 2:
            return static_cast<const int16_t*>(data)[i];
        case 4:
            return static_cast<const int32_t*>(data)[i];
        default:
            return static_cast<const int64_t*>(data)[i];
        }
    }
};

IntReader intReader(cudf::column_view c) {
    const int width = static_cast<int>(cudf::size_of(c.type()));
    return IntReader{static_cast<const char*>(c.head()) + c.offset() * width, width};
}

struct FloatReader {
    const void* data;
    cudf::type_id type;
    __device__ float operator()(int64_t i) const {
        switch (type) {
        case cudf::type_id::FLOAT64:
            return static_cast<float>(static_cast<const double*>(data)[i]);
        case cudf::type_id::FLOAT32:
            return static_cast<const float*>(data)[i];
        case cudf::type_id::INT64:
            return static_cast<float>(static_cast<const int64_t*>(data)[i]);
        case cudf::type_id::INT32:
            return static_cast<float>(static_cast<const int32_t*>(data)[i]);
        default:
            return 1.0f;
        }
    }
};

} // namespace

ProjectedGraph buildProjectedGraph(const ResolvedProjection& p, const processor::GraphReader& reader) {
    ProjectedGraph out;
    int64_t total = 0;
    for (const auto& n : p.nodes) {
        out.base.push_back(total);
        total += static_cast<int64_t>(reader.numOffsets(n.storageId));
    }
    if (total >= INT32_MAX) {
        throw RuntimeException("temporal graph " + p.name + ": more than 2^31 vertices");
    }
    out.numVertices = static_cast<int32_t>(total);
    bool anyKeyed = false;
    for (const auto& n : p.nodes) {
        out.representatives.push_back(reader.versionRepresentatives(n.storageId));
        anyKeyed = anyKeyed || out.representatives.back();
    }
    // tstorage hook (TK-01, ST-T6): one rel pair over one node table is storage's T-CSR of this
    // snapshot, built once per table version.
    if (p.parts.size() == 1 && p.nodes.size() == 1 && !anyKeyed) {
        const auto& part = p.parts[0];
        if (auto cached = reader.temporalGraph(part.connection, part.time, part.weight)) {
            out.graph = std::move(cached);
            return out;
        }
    }
    // Rel rows of every part, segment by segment.
    std::vector<Chunk> chunks;
    std::vector<int> chunkPart;
    int64_t m = 0;
    for (size_t pi = 0; pi < p.parts.size(); ++pi) {
        const auto& part = p.parts[pi];
        std::vector<property_id_t> cols{processor::SRC_COLUMN, processor::DST_COLUMN,
            processor::ID_COLUMN, part.time};
        if (part.weight != INVALID_PROPERTY_ID) {
            cols.push_back(part.weight);
        }
        const uint32_t segs = reader.numSegments(part.connection);
        for (uint32_t s = 0; s < segs; ++s) {
            auto c = reader.readSegment(part.connection, s, cols);
            if (c.numRows() > 0) {
                m += c.numRows();
                chunks.push_back(std::move(c));
                chunkPart.push_back(static_cast<int>(pi));
            }
        }
    }
    auto src = deviceVector<int32_t>(m), dst = deviceVector<int32_t>(m);
    auto ts = deviceVector<int64_t>(m), eid = deviceVector<int64_t>(m);
    auto w = deviceVector<float>(p.weighted ? m : 0);
    auto keep = deviceVector<uint8_t>(m);
    int64_t at = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto& part = p.parts[chunkPart[ci]];
        const auto view = chunks[ci].table->view();
        const int64_t n = view.num_rows();
        const int64_t* cs = view.column(0).data<int64_t>();
        const int64_t* cd = view.column(1).data<int64_t>();
        const int64_t* ci64 = view.column(2).data<int64_t>();
        const auto timeCol = view.column(3);
        const IntReader time = intReader(timeCol);
        const cudf::bitmask_type* timeMask = timeCol.nullable() ? timeCol.null_mask() : nullptr;
        const auto timeOff = timeCol.offset();
        const bool hasW = part.weight != INVALID_PROPERTY_ID;
        const FloatReader weight = hasW ? FloatReader{static_cast<const char*>(view.column(4).head()) +
                                                          view.column(4).offset() *
                                                              cudf::size_of(view.column(4).type()),
                                              view.column(4).type().id()} :
                                          FloatReader{nullptr, cudf::type_id::EMPTY};
        const int64_t sb = out.base[part.srcNode], db = out.base[part.dstNode];
        const int64_t* srcRep = out.representatives[part.srcNode] ? out.representatives[part.srcNode]->view().data<int64_t>() : nullptr;
        const int64_t* dstRep = out.representatives[part.dstNode] ? out.representatives[part.dstNode]->view().data<int64_t>() : nullptr;
        int32_t* so = src.data() + at;
        int32_t* dout = dst.data() + at;
        int64_t* to = ts.data() + at;
        int64_t* eo = eid.data() + at;
        float* wo = p.weighted ? w.data() + at : nullptr;
        uint8_t* ko = keep.data() + at;
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
            [=] __device__(int64_t i) {
                const int64_t sOff = graph::internalIdOffset(cs[i]);
                const int64_t dOff = graph::internalIdOffset(cd[i]);
                so[i] = static_cast<int32_t>(sb + (srcRep ? srcRep[sOff] : sOff));
                dout[i] = static_cast<int32_t>(db + (dstRep ? dstRep[dOff] : dOff));
                to[i] = time(i);
                eo[i] = ci64[i];
                if (wo) {
                    wo[i] = hasW ? weight(i) : 1.0f;
                }
                ko[i] = !timeMask || cudf::bit_is_set(timeMask, timeOff + static_cast<cudf::size_type>(i));
            });
        at += n;
    }
    // Rels without a time are not events.
    auto kept = detail::keptPositions(keep);
    if (static_cast<int64_t>(kept.size()) != m) {
        src = detail::gather(src.data(), kept);
        dst = detail::gather(dst.data(), kept);
        ts = detail::gather(ts.data(), kept);
        eid = detail::gather(eid.data(), kept);
        if (p.weighted) {
            w = detail::gather(w.data(), kept);
        }
    }
    TemporalEdgeListView edges{src.data(), dst.data(), ts.data(), eid.data(),
        p.weighted ? w.data() : nullptr, static_cast<int64_t>(src.size())};
    out.graph = buildTemporalGraph(edges, out.numVertices);
    return out;
}

std::unique_ptr<cudf::column> denseToInternalId(const ResolvedProjection& p,
    const ProjectedGraph& g, cudf::column_view dense) {
    std::vector<int64_t> tables;
    for (const auto& n : p.nodes) {
        tables.push_back(n.storageId);
    }
    auto base = detail::toDevice(g.base.data(), g.base.size());
    auto tab = detail::toDevice(tables.data(), tables.size());
    const auto n = dense.size();
    auto out = deviceVector<int64_t>(n);
    const int32_t* v = dense.data<int32_t>();
    const int64_t* b = base.data();
    const int64_t* t = tab.data();
    const int64_t k = static_cast<int64_t>(tables.size());
    int64_t* o = out.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
        [=] __device__(int64_t i) {
            int64_t lo = 0, hi = k; // last table whose base <= v
            while (hi - lo > 1) {
                const int64_t mid = (lo + hi) / 2;
                if (b[mid] <= v[i]) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            o[i] = graph::makeInternalId(static_cast<uint32_t>(t[lo]), v[i] - b[lo]);
        });
    gpu::stream().sync();
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, n, out.release(),
        rmm::device_buffer{}, 0);
}

std::unique_ptr<cudf::column> entityValues(const std::vector<EntitySource>& sources,
    const std::vector<StructField>& fields, bool rel, cudf::column_view ids,
    const processor::GraphReader& reader) {
    const auto n = ids.size();
    // Child types in order: [_SRC, _DST,] _ID, _LABEL, properties.
    std::vector<LogicalType> types;
    if (rel) {
        types.emplace_back(TypeID::INTERNAL_ID);
        types.emplace_back(TypeID::INTERNAL_ID);
    }
    types.emplace_back(TypeID::INTERNAL_ID);
    types.emplace_back(TypeID::STRING);
    for (const auto& f : fields) {
        types.push_back(*f.type);
    }
    const size_t idPos = rel ? 2 : 0;
    // One table: gather directly. Several: gather per table and scatter into NULL columns.
    std::vector<std::unique_ptr<cudf::column>> children;
    for (size_t c = 0; c < types.size(); ++c) {
        if (c == idPos) {
            children.push_back(std::make_unique<cudf::column>(ids));
        } else {
            children.push_back(processor::constantColumn(Value::null(types[c]), n));
        }
    }
    for (const auto& s : sources) {
        // Rows of this table and its columns to fetch.
        auto keep = deviceVector<uint8_t>(n);
        const int64_t* id = ids.data<int64_t>();
        uint8_t* kp = keep.data();
        const auto table = s.storageId;
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
            [=] __device__(int64_t i) { kp[i] = graph::internalIdTable(id[i]) == table; });
        auto pos = detail::keptPositions(keep);
        if (pos.size() == 0) {
            continue;
        }
        auto subIds = detail::gather(id, pos);
        cudf::column_view subView(cudf::data_type{cudf::type_id::INT64},
            static_cast<cudf::size_type>(subIds.size()), subIds.data(), nullptr, 0);
        std::vector<property_id_t> cols;
        std::vector<size_t> targets;
        if (rel) {
            cols.push_back(processor::SRC_COLUMN);
            targets.push_back(0);
            cols.push_back(processor::DST_COLUMN);
            targets.push_back(1);
        }
        for (size_t f = 0; f < fields.size(); ++f) {
            if (s.properties[f] != INVALID_PROPERTY_ID) {
                cols.push_back(s.properties[f]);
                targets.push_back(idPos + 2 + f);
            }
        }
        auto chunk = reader.gather(table, subView, cols);
        auto label = processor::constantColumn(Value(s.label), static_cast<cudf::size_type>(pos.size()));
        std::vector<cudf::column_view> srcCols;
        std::vector<cudf::column_view> dstCols;
        std::vector<size_t> dstIdx;
        for (size_t c = 0; c < cols.size(); ++c) {
            srcCols.push_back(chunk.table->view().column(static_cast<cudf::size_type>(c)));
            dstIdx.push_back(targets[c]);
        }
        srcCols.push_back(label->view());
        dstIdx.push_back(idPos + 1);
        for (auto d : dstIdx) {
            dstCols.push_back(children[d]->view());
        }
        if (static_cast<cudf::size_type>(pos.size()) == n) {
            // Every row is from this table: take the gathered columns as they are.
            auto released = chunk.table->release();
            for (size_t c = 0; c < cols.size(); ++c) {
                children[targets[c]] = std::move(released[c]);
            }
            children[idPos + 1] = std::move(label);
            continue;
        }
        auto map = deviceVector<int32_t>(pos.size());
        thrust::transform(policy(), pos.begin(), pos.end(), map.begin(),
            [] __device__(int64_t x) { return static_cast<int32_t>(x); });
        cudf::column_view mapView(cudf::data_type{cudf::type_id::INT32},
            static_cast<cudf::size_type>(map.size()), map.data(), nullptr, 0);
        auto scattered = cudf::scatter(cudf::table_view(srcCols), mapView, cudf::table_view(dstCols));
        auto released = scattered->release();
        for (size_t c = 0; c < dstIdx.size(); ++c) {
            children[dstIdx[c]] = std::move(released[c]);
        }
    }
    gpu::stream().sync();
    return cudf::make_structs_column(n, std::move(children), 0, {});
}

std::unique_ptr<cudf::column> timeValues(cudf::column_view times, const LogicalType& timeType) {
    const auto n = times.size();
    const int64_t* t = times.data<int64_t>();
    switch (timeType.id()) {
    case TypeID::TIMESTAMP:
    case TypeID::INT64: {
        auto out = deviceVector<int64_t>(n);
        if (n) {
            GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), t, n * 8, cudaMemcpyDeviceToDevice,
                detail::rawStream()));
        }
        return std::make_unique<cudf::column>(toCudfType(timeType), n, out.release(),
            times.nullable() ? cudf::copy_bitmask(times) : rmm::device_buffer{}, times.null_count());
    }
    default: {
        // DATE (days) and narrower integers.
        const auto type = toCudfType(timeType);
        const int width = static_cast<int>(cudf::size_of(type));
        rmm::device_buffer buf(static_cast<size_t>(n) * width, gpu::stream(), gpu::memoryResource());
        char* o = static_cast<char*>(buf.data());
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
            [=] __device__(int64_t i) {
                switch (width) {
                case 1:
                    reinterpret_cast<int8_t*>(o)[i] = static_cast<int8_t>(t[i]);
                    break;
                case 2:
                    reinterpret_cast<int16_t*>(o)[i] = static_cast<int16_t>(t[i]);
                    break;
                default:
                    reinterpret_cast<int32_t*>(o)[i] = static_cast<int32_t>(t[i]);
                }
            });
        return std::make_unique<cudf::column>(type, n, std::move(buf), rmm::device_buffer{}, 0);
    }
    }
}

int64_t timeOf(const Value& v, const LogicalType& timeType, std::string_view what) {
    constexpr int64_t DAY = 86'400'000'000;
    if (v.isNull()) {
        throw BinderException(std::string(what) + " must not be NULL.");
    }
    const TypeID t = v.type().id();
    switch (t) {
    case TypeID::INT8:
        return v.get<int8_t>();
    case TypeID::INT16:
        return v.get<int16_t>();
    case TypeID::INT32:
        return v.get<int32_t>();
    case TypeID::INT64:
        return v.get<int64_t>();
    case TypeID::UINT8:
        return v.get<uint8_t>();
    case TypeID::UINT16:
        return v.get<uint16_t>();
    case TypeID::UINT32:
        return v.get<uint32_t>();
    case TypeID::UINT64:
        return static_cast<int64_t>(v.get<uint64_t>());
    case TypeID::TIMESTAMP: {
        const int64_t us = v.get<int64_t>();
        if (timeType.id() == TypeID::DATE) {
            return us >= 0 ? us / DAY : -((-us + DAY - 1) / DAY);
        }
        return us;
    }
    case TypeID::DATE: {
        const int64_t days = v.get<int32_t>();
        return timeType.id() == TypeID::TIMESTAMP ? days * DAY : days;
    }
    case TypeID::INTERVAL: {
        const auto& c = v.children();
        const int32_t months = c[0].get<int32_t>();
        const int32_t days = c[1].get<int32_t>();
        const int64_t micros = c[2].get<int64_t>();
        if (months != 0) {
            throw BinderException(std::string(what) + ": an interval with months has no fixed length.");
        }
        if (timeType.id() == TypeID::TIMESTAMP) {
            return days * DAY + micros;
        }
        if (timeType.id() == TypeID::DATE) {
            return days + micros / DAY;
        }
        throw BinderException(std::string(what) + ": an INTERVAL needs TIMESTAMP or DATE times.");
    }
    default:
        throw BinderException(std::string(what) + " must be an integer, TIMESTAMP, DATE or INTERVAL, got " +
                              v.type().toString() + ".");
    }
}

namespace {
constexpr int64_t MICROS_PER_DAY_ = 86'400'000'000;
}

// A per-row parameter column in the time unit of the graph (TIMESTAMP: microseconds, DATE: days,
// integers as they are); INTERVALs as lengths. NULL rows get `nullValue`.
rmm::device_uvector<int64_t> timeUnits(cudf::column_view c, const LogicalType& timeType, int64_t nullValue) {
    const auto n = c.size();
    auto out = deviceVector<int64_t>(n);
    const cudf::bitmask_type* mask = c.nullable() ? c.null_mask() : nullptr;
    const auto off = c.offset();
    const bool dateTime = timeType.id() == TypeID::DATE;
    const bool tsTime = timeType.id() == TypeID::TIMESTAMP;
    int64_t* o = out.data();
    const auto id = c.type().id();
    if (id == cudf::type_id::STRUCT) { // INTERVAL (months, days, micros)
        cudf::structs_column_view sv(c);
        const int32_t* months = sv.child(0).data<int32_t>() + off;
        const bool hasMonths = thrust::any_of(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t i) {
                return (!mask || cudf::bit_is_set(mask, off + static_cast<cudf::size_type>(i))) && months[i] != 0;
            });
        if (hasMonths) { // M9: a month has no fixed length in time units
            throw BinderException("An INTERVAL with months cannot be a time length here; use days, hours or smaller units.");
        }
        const int32_t* days = sv.child(1).data<int32_t>() + off;
        const int64_t* micros = sv.child(2).data<int64_t>() + off;
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
            const bool valid = !mask || cudf::bit_is_set(mask, off + static_cast<cudf::size_type>(i));
            o[i] = !valid ? nullValue : dateTime ? days[i] + micros[i] / MICROS_PER_DAY_ :
                                                   days[i] * MICROS_PER_DAY_ + micros[i];
        });
        return out;
    }
    const int width = static_cast<int>(cudf::size_of(c.type()));
    const char* data = static_cast<const char*>(c.head()) + off * width;
    const bool daysColumn = id == cudf::type_id::TIMESTAMP_DAYS;
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const bool valid = !mask || cudf::bit_is_set(mask, off + static_cast<cudf::size_type>(i));
        int64_t x = width == 8 ? reinterpret_cast<const int64_t*>(data)[i] :
                    width == 4 ? reinterpret_cast<const int32_t*>(data)[i] :
                    width == 2 ? reinterpret_cast<const int16_t*>(data)[i] :
                                 reinterpret_cast<const int8_t*>(data)[i];
        if (daysColumn && tsTime) {
            x *= MICROS_PER_DAY_;
        }
        o[i] = valid ? x : nullValue;
    });
    return out;
}

} // namespace creekdb::temporal
