#include "temporal/snapshots.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include <thrust/binary_search.h>
#include <thrust/logical.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/aggregation.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>

#include "common/issue_ledger.h"
#include "creekdb/exception.h"
#include "graph/algorithms.h"
#include "processor/chunk_util.h"
#include "processor/graph_reader.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/period_columns.cuh"
#include "temporal/valid_time.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
using namespace detail::periods;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

template<typename T>
std::unique_ptr<cudf::column> columnOf(cudf::type_id id, rmm::device_uvector<T> v) {
    const auto n = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{id}, n, v.release(), rmm::device_buffer{}, 0);
}

// A PERIOD view of two int64 arrays (no copy).
cudf::column_view periodsView(const rmm::device_uvector<int64_t>& s, const rmm::device_uvector<int64_t>& e) {
    const auto n = static_cast<cudf::size_type>(s.size());
    std::vector<cudf::column_view> children{
        cudf::column_view(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, n, s.data(), nullptr, 0),
        cudf::column_view(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, n, e.data(), nullptr, 0)};
    return cudf::column_view(cudf::data_type{cudf::type_id::STRUCT}, n, nullptr, nullptr, 0, 0, children);
}

} // namespace

SnapshotSource::SnapshotSource()
    : src(deviceVector<int32_t>(0)), dst(deviceVector<int32_t>(0)), start(deviceVector<int64_t>(0)),
      end(deviceVector<int64_t>(0)), eid(deviceVector<int64_t>(0)), nodeStart(deviceVector<int64_t>(0)),
      nodeEnd(deviceVector<int64_t>(0)) {}

SnapshotUnion::SnapshotUnion()
    : vertexKey(deviceVector<int64_t>(0)), edgeSrc(deviceVector<int64_t>(0)), edgeDst(deviceVector<int64_t>(0)),
      edgeQuery(deviceVector<int32_t>(0)) {}

ResolvedProjection resolveSnapshotGraph(std::string_view graph, const catalog::Catalog& catalog, std::string_view fn,
    processor::DatabaseState* scope) {
    if (findProjection(graph, scope)) {
        return resolveProjection(graph, catalog, fn, scope);
    }
    const auto* entry = catalog.findTable(graph);
    if (entry && entry->isRel() && entry->temporal.hasValidTime()) {
        auto p = resolveTables({}, {std::string(graph)}, entry->findProperty(entry->temporal.validFrom)->name, "", catalog, fn);
        p.name = std::string(graph);
        return p;
    }
    return resolveProjection(graph, catalog, fn, scope);
}

SnapshotSource loadSnapshotSource(const ResolvedProjection& p, const processor::GraphReader& reader,
    std::optional<int64_t> window) {
    const auto& catalog = reader.catalog();
    SnapshotSource out;
    out.projection = p;
    out.timeType = p.timeType;
    out.windowed = window.has_value();
    int64_t total = 0;
    for (const auto& n : p.nodes) {
        out.base.push_back(total);
        total += static_cast<int64_t>(reader.numOffsets(n.storageId));
    }
    if (total >= INT32_MAX) {
        throw RuntimeException("snapshots: more than 2^31 vertices");
    }
    out.numVertices = static_cast<int32_t>(total);
    // Vertices: live rows only; [vf, vt) with VALID TIME, always otherwise.
    out.nodeStart = deviceVector<int64_t>(total);
    out.nodeEnd = deviceVector<int64_t>(total);
    thrust::fill(policy(), out.nodeStart.begin(), out.nodeStart.end(), INT64_MAX);
    thrust::fill(policy(), out.nodeEnd.begin(), out.nodeEnd.end(), INT64_MAX);
    for (size_t t = 0; t < p.nodes.size(); ++t) {
        const auto& entry = catalog.getTable(p.nodes[t].storageId);
        const bool valid = entry.temporal.hasValidTime();
        std::vector<catalog::property_id_t> cols{processor::ID_COLUMN};
        if (valid) {
            cols.push_back(entry.temporal.validFrom);
            cols.push_back(entry.temporal.validTo);
        }
        const LogicalType vfType = valid ? entry.findProperty(entry.temporal.validFrom)->type : LogicalType(TypeID::INT64);
        for (uint32_t s = 0; s < reader.numSegments(p.nodes[t].storageId); ++s) {
            auto c = reader.readSegment(p.nodes[t].storageId, s, cols);
            const auto view = c.table->view();
            const int64_t n = view.num_rows();
            if (n == 0) {
                continue;
            }
            const int64_t* ids = view.column(0).data<int64_t>();
            auto from = valid ? timeUnits(view.column(1), vfType, INT64_MAX) : deviceVector<int64_t>(0);
            auto to = valid ? timeUnits(view.column(2), vfType, INT64_MAX) : deviceVector<int64_t>(0);
            const int64_t* fp = from.data();
            const int64_t* tp = to.data();
            int64_t* ns = out.nodeStart.data();
            int64_t* ne = out.nodeEnd.data();
            const int64_t base = out.base[t];
            thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
                const int64_t v = base + graph::internalIdOffset(ids[i]);
                ns[v] = valid ? fp[i] : INT64_MIN;
                ne[v] = valid ? tp[i] : INT64_MAX;
            });
            gpu::stream().sync();
        }
    }
    // Rels.
    std::vector<Chunk> chunks;
    std::vector<int> chunkPart;
    std::vector<bool> chunkValid;
    int64_t m = 0;
    for (size_t pi = 0; pi < p.parts.size(); ++pi) {
        const auto& part = p.parts[pi];
        const auto* owner = catalog.findRelTableOfConnection(part.connection);
        const bool valid = owner->temporal.hasValidTime() && owner->temporal.validFrom == part.time;
        std::vector<catalog::property_id_t> cols{processor::SRC_COLUMN, processor::DST_COLUMN, processor::ID_COLUMN, part.time};
        if (valid) {
            cols.push_back(owner->temporal.validTo);
        }
        for (uint32_t s = 0; s < reader.numSegments(part.connection); ++s) {
            auto c = reader.readSegment(part.connection, s, cols);
            if (c.numRows() > 0) {
                m += c.numRows();
                chunks.push_back(std::move(c));
                chunkPart.push_back(static_cast<int>(pi));
                chunkValid.push_back(valid);
            }
        }
    }
    out.src = deviceVector<int32_t>(m);
    out.dst = deviceVector<int32_t>(m);
    out.start = deviceVector<int64_t>(m);
    out.end = deviceVector<int64_t>(m);
    out.eid = deviceVector<int64_t>(m);
    const int64_t width = window.value_or(-1);
    int64_t at = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto& part = p.parts[chunkPart[ci]];
        const bool valid = chunkValid[ci];
        const auto v = chunks[ci].table->view();
        const int64_t n = v.num_rows();
        auto from = timeUnits(v.column(3), p.timeType, INT64_MAX);
        auto to = valid ? timeUnits(v.column(4), p.timeType, INT64_MAX) : deviceVector<int64_t>(0);
        const int64_t* fp = from.data();
        const int64_t* tp = to.data();
        const int64_t* cs = v.column(0).data<int64_t>();
        const int64_t* cd = v.column(1).data<int64_t>();
        const int64_t* ce = v.column(2).data<int64_t>();
        const int64_t sb = out.base[part.srcNode], db = out.base[part.dstNode];
        int32_t* so = out.src.data() + at;
        int32_t* dout = out.dst.data() + at;
        int64_t* st = out.start.data() + at;
        int64_t* en = out.end.data() + at;
        int64_t* eo = out.eid.data() + at;
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            so[i] = static_cast<int32_t>(sb + graph::internalIdOffset(cs[i]));
            dout[i] = static_cast<int32_t>(db + graph::internalIdOffset(cd[i]));
            st[i] = fp[i];
            if (valid) {
                en[i] = tp[i];
            } else {
                const bool bounded = width >= 0 && fp[i] < INT64_MAX - width;
                en[i] = bounded ? fp[i] + width : INT64_MAX;
            }
            eo[i] = ce[i];
        });
        gpu::stream().sync();
        at += n;
    }
    return out;
}

SnapshotUnion buildSnapshotUnion(const SnapshotSource& s, const std::vector<int64_t>& times) {
    SnapshotUnion u;
    u.numQueries = static_cast<int64_t>(times.size());
    const int64_t V = std::max<int64_t>(1, s.numVertices);
    u.denseVertices = V;
    auto dTimes = detail::toDevice(times.data(), times.size());
    cudf::column_view timeView(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(times.size()),
        dTimes.data(), nullptr, 0);
    // Vertices (q, v) valid at t_q.
    auto vertexPairs = snapshotJoin(periodsView(s.nodeStart, s.nodeEnd), timeView);
    const auto nv = vertexPairs->num_rows();
    u.vertexKey = deviceVector<int64_t>(nv);
    {
        const int32_t* q = vertexPairs->view().column(0).data<int32_t>();
        const int64_t* v = vertexPairs->view().column(1).data<int64_t>();
        int64_t* k = u.vertexKey.data();
        thrust::for_each_n(policy(), counting(), nv, [=] __device__(int64_t i) { k[i] = q[i] * V + v[i]; });
    }
    thrust::sort(policy(), u.vertexKey.begin(), u.vertexKey.end());
    // Rels (q, row) visible at t_q with both ends visible.
    auto edgePairs = snapshotJoin(periodsView(s.start, s.end), timeView);
    const auto ne = edgePairs->num_rows();
    auto keep = deviceVector<uint8_t>(ne);
    auto keyS = deviceVector<int64_t>(ne), keyD = deviceVector<int64_t>(ne);
    {
        const int32_t* q = edgePairs->view().column(0).data<int32_t>();
        const int64_t* row = edgePairs->view().column(1).data<int64_t>();
        const int32_t* src = s.src.data();
        const int32_t* dst = s.dst.data();
        const int64_t* ns = s.nodeStart.data();
        const int64_t* ne2 = s.nodeEnd.data();
        const int64_t* t = dTimes.data();
        uint8_t* kp = keep.data();
        int64_t* ks = keyS.data();
        int64_t* kd = keyD.data();
        thrust::for_each_n(policy(), counting(), ne, [=] __device__(int64_t i) {
            const int64_t a = src[row[i]], b = dst[row[i]];
            const int64_t when = t[q[i]];
            kp[i] = ns[a] <= when && when < ne2[a] && ns[b] <= when && when < ne2[b];
            ks[i] = q[i] * V + a;
            kd[i] = q[i] * V + b;
        });
    }
    auto pos = detail::keptPositions(keep);
    const int64_t kept = static_cast<int64_t>(pos.size());
    auto ks2 = detail::gather(keyS.data(), pos);
    auto kd2 = detail::gather(keyD.data(), pos);
    u.edgeSrc = deviceVector<int64_t>(kept);
    u.edgeDst = deviceVector<int64_t>(kept);
    u.edgeQuery = deviceVector<int32_t>(kept);
    thrust::lower_bound(policy(), u.vertexKey.begin(), u.vertexKey.end(), ks2.begin(), ks2.end(), u.edgeSrc.begin());
    thrust::lower_bound(policy(), u.vertexKey.begin(), u.vertexKey.end(), kd2.begin(), kd2.end(), u.edgeDst.begin());
    {
        const int64_t* k = ks2.data();
        int32_t* eq = u.edgeQuery.data();
        thrust::for_each_n(policy(), counting(), kept, [=] __device__(int64_t i) { eq[i] = static_cast<int32_t>(k[i] / V); });
    }
    graph::EdgeListView list;
    list.src = u.edgeSrc.data();
    list.dst = u.edgeDst.data();
    list.numEdges = kept;
    gpu::stream().sync();
    u.topology = graph::buildTopology(list, u.numVertices(), u.numVertices());
    return u;
}

namespace {

graph::AlgoGraph algoOf(const SnapshotUnion& u) {
    graph::AlgoGraph g;
    g.forward = u.topology.forward.view();
    g.backward = u.topology.backward.view();
    return g;
}

// Number of keys per query (keys sorted, query = key / V).
rmm::device_uvector<int64_t> perQueryOffsets(const rmm::device_uvector<int64_t>& keys, int64_t V, int64_t Q) {
    auto bounds = deviceVector<int64_t>(Q + 1);
    int64_t* b = bounds.data();
    thrust::for_each_n(policy(), counting(), Q + 1, [=] __device__(int64_t q) { b[q] = q * V; });
    auto offsets = deviceVector<int64_t>(Q + 1);
    thrust::lower_bound(policy(), keys.begin(), keys.end(), bounds.begin(), bounds.end(), offsets.begin());
    return offsets;
}

} // namespace

std::unique_ptr<cudf::table> snapshotEvolution(const SnapshotSource& source, const std::vector<int64_t>& times) {
    auto u = buildSnapshotUnion(source, times);
    const int64_t Q = u.numQueries, V = u.denseVertices;
    auto offsets = perQueryOffsets(u.vertexKey, V, Q);
    const int64_t* off = offsets.data();
    auto groups = graph::weaklyConnectedComponents(algoOf(u));
    const int64_t* group = groups->view().column(1).data<int64_t>();
    const auto fwd = u.topology.forward.view();
    const auto bwd = u.topology.backward.view();
    auto q = deviceVector<int32_t>(Q);
    auto nodes = deviceVector<int64_t>(Q), edges = deviceVector<int64_t>(Q), maxDegree = deviceVector<int64_t>(Q),
         components = deviceVector<int64_t>(Q);
    auto density = deviceVector<double>(Q), avgDegree = deviceVector<double>(Q);
    auto edgeCount = deviceVector<int64_t>(Q);
    thrust::fill(policy(), edgeCount.begin(), edgeCount.end(), 0);
    {
        const int32_t* eq = u.edgeQuery.data();
        int64_t* ec = edgeCount.data();
        thrust::for_each_n(policy(), counting(), u.numEdges(), [=] __device__(int64_t i) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&ec[eq[i]]), 1ULL);
        });
    }
    int32_t* qo = q.data();
    int64_t* no = nodes.data();
    int64_t* eo = edges.data();
    int64_t* mo = maxDegree.data();
    int64_t* co = components.data();
    double* de = density.data();
    double* av = avgDegree.data();
    const int64_t* ec = edgeCount.data();
    thrust::for_each_n(policy(), counting(), Q, [=] __device__(int64_t k) {
        const int64_t a = off[k], b = off[k + 1];
        const int64_t n = b - a;
        const int64_t m = ec[k];
        int64_t largest = 0, comps = 0;
        for (int64_t v = a; v < b; ++v) {
            const int64_t d = fwd.degree(v) + bwd.degree(v);
            largest = d > largest ? d : largest;
            comps += group[v] == v;
        }
        qo[k] = static_cast<int32_t>(k);
        no[k] = n;
        eo[k] = m;
        mo[k] = largest;
        co[k] = comps;
        de[k] = n > 1 ? static_cast<double>(m) / (static_cast<double>(n) * static_cast<double>(n - 1)) : 0;
        av[k] = n > 0 ? static_cast<double>(m) / static_cast<double>(n) : 0;
    });
    gpu::stream().sync();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(q)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(nodes)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(edges)));
    cols.push_back(columnOf(cudf::type_id::FLOAT64, std::move(density)));
    cols.push_back(columnOf(cudf::type_id::FLOAT64, std::move(avgDegree)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(maxDegree)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(components)));
    return std::make_unique<cudf::table>(std::move(cols));
}

namespace {

// (q, node, value) of a union run: node = dense vertex; group-like values mapped to dense vertices.
std::unique_ptr<cudf::table> unionResult(const SnapshotUnion& u, const cudf::table_view& result, bool groupValue) {
    const int64_t n = u.numVertices();
    const int64_t V = u.denseVertices;
    const int64_t* k = u.vertexKey.data();
    auto q = deviceVector<int32_t>(n);
    auto node = deviceVector<int64_t>(n);
    int32_t* qo = q.data();
    int64_t* no = node.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        qo[i] = static_cast<int32_t>(k[i] / V);
        no[i] = k[i] % V;
    });
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(columnOf(cudf::type_id::INT32, std::move(q)));
    cols.push_back(columnOf(cudf::type_id::INT64, std::move(node)));
    if (groupValue) {
        auto value = deviceVector<int64_t>(n);
        const int64_t* g = result.column(1).data<int64_t>();
        int64_t* vo = value.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) { vo[i] = k[g[i]] % V; });
        cols.push_back(columnOf(cudf::type_id::INT64, std::move(value)));
    } else {
        cols.push_back(std::make_unique<cudf::column>(result.column(1), gpu::stream(), gpu::memoryResource()));
    }
    gpu::stream().sync();
    return std::make_unique<cudf::table>(std::move(cols));
}

} // namespace

bool nodesUnchanged(const SnapshotSource& source, int64_t from, int64_t to) {
    const int64_t* ns = source.nodeStart.data();
    const int64_t* ne = source.nodeEnd.data();
    return !thrust::any_of(policy(), counting(), counting(source.numVertices), [=] __device__(int64_t v) {
        return (ns[v] > from && ns[v] <= to) || (ne[v] > from && ne[v] <= to);
    });
}

std::unique_ptr<cudf::table> snapshotAlgorithm(const SnapshotSource& source, const std::vector<int64_t>& times,
    SnapshotAlgorithm algorithm, const SnapshotAlgorithmOptions& options, SnapshotRunStats* stats) {
    using A = SnapshotAlgorithm;
    if (algorithm == A::WCC || algorithm == A::SCC || algorithm == A::KCORE) {
        if (options.incremental.value_or(false) || (!options.incremental && incrementalPays(source, times, algorithm))) {
            return incrementalSnapshots(source, times, algorithm, options, stats);
        }
        if (stats) {
            *stats = SnapshotRunStats{};
            stats->fullRuns = 1;
        }
        try {
            auto u = buildSnapshotUnion(source, times);
            auto g = algoOf(u);
            auto r = algorithm == A::WCC ? graph::weaklyConnectedComponents(g) :
                     algorithm == A::SCC ? graph::stronglyConnectedComponents(g) :
                                           graph::kCoreDecomposition(g);
            return unionResult(u, r->view(), algorithm != A::KCORE);
        } catch (const std::bad_alloc&) {
            if (options.incremental) {
                throw;
            }
            // All snapshots at once do not fit: one at a time.
            return incrementalSnapshots(source, times, algorithm, options, stats);
        }
    }
    return perSnapshotRuns(source, times, algorithm, options, stats);
}

namespace {

std::unique_ptr<cudf::column> groupCount(const cudf::table_view& keys, std::unique_ptr<cudf::table>& groupedKeys, cudf::column_view any) {
    cudf::groupby::groupby gb(keys);
    std::vector<cudf::groupby::aggregation_request> req(1);
    req[0].values = any;
    req[0].aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
    auto [k, r] = gb.aggregate(req);
    groupedKeys = std::move(k);
    return std::move(r[0].results[0]);
}

std::vector<int64_t> hostInt64(cudf::column_view c) {
    auto wide = cudf::cast(c, cudf::data_type{cudf::type_id::INT64}, gpu::stream());
    const auto values = processor::copyColumnToHost(wide->view(), LogicalType(TypeID::INT64));
    std::vector<int64_t> out;
    out.reserve(values.size());
    for (const auto& v : values) {
        out.push_back(v.get<int64_t>());
    }
    return out;
}

} // namespace

std::unique_ptr<cudf::table> communityEvolution(const SnapshotSource& source, const std::vector<int64_t>& times,
    double threshold) {
    auto labels = snapshotAlgorithm(source, times, SnapshotAlgorithm::LOUVAIN);
    auto lv = labels->view();
    // Vertices with an edge in a community (-1: no edge, no community).
    std::vector<std::vector<Value>> rows; // q, event, community, size, related
    const LogicalType relatedType = LogicalType::list(TypeID::INT64);
    auto of = [&](size_t q) {
        cudf::numeric_scalar<int32_t> at(static_cast<int32_t>(q), true, gpu::stream());
        auto same = cudf::binary_operation(lv.column(0), at, cudf::binary_operator::EQUAL,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
        cudf::numeric_scalar<int64_t> none(0, true, gpu::stream());
        auto member = cudf::binary_operation(lv.column(2), none, cudf::binary_operator::GREATER_EQUAL,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
        auto both = cudf::binary_operation(same->view(), member->view(), cudf::binary_operator::LOGICAL_AND,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
        return cudf::apply_boolean_mask(lv.select({1, 2}), both->view(), gpu::stream());
    };
    auto sizes = [&](const cudf::table_view& t) {
        std::unique_ptr<cudf::table> k;
        auto c = groupCount(t.select({1}), k, t.column(1));
        std::map<int64_t, int64_t> m;
        const auto ids = hostInt64(k->view().column(0));
        const auto cnt = hostInt64(c->view());
        for (size_t i = 0; i < ids.size(); ++i) {
            m[ids[i]] = cnt[i];
        }
        return m;
    };
    if (!times.empty()) {
        ledger::cpuFallback("T_COMMUNITY_EVOLUTION", "classifying the matches of communities on the host",
            {{"times", std::to_string(times.size())}});
    }
    for (size_t q = 1; q < times.size(); ++q) {
        auto before = of(q - 1), after = of(q);
        const auto sizeBefore = sizes(before->view()), sizeAfter = sizes(after->view());
        // Shared vertices of every pair of communities.
        cudf::hash_join join(after->view().select({0}), cudf::null_equality::UNEQUAL, gpu::stream());
        auto [probeIdx, buildIdx] = join.inner_join(before->view().select({0}), {}, gpu::stream());
        cudf::column_view probeMap(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(probeIdx->size()),
            probeIdx->data(), nullptr, 0);
        cudf::column_view buildMap(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(buildIdx->size()),
            buildIdx->data(), nullptr, 0);
        auto a = cudf::gather(before->view().select({1}), probeMap, cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
        auto b = cudf::gather(after->view().select({1}), buildMap, cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
        std::map<int64_t, std::vector<int64_t>> forward, backward;
        if (a->num_rows() > 0) {
            std::unique_ptr<cudf::table> pair;
            auto shared = groupCount(cudf::table_view({a->view().column(0), b->view().column(0)}), pair, a->view().column(0));
            const auto as = hostInt64(pair->view().column(0)), bs = hostInt64(pair->view().column(1));
            const auto counts = hostInt64(shared->view());
            for (size_t i = 0; i < as.size(); ++i) {
                const double smaller = static_cast<double>(std::min(sizeBefore.at(as[i]), sizeAfter.at(bs[i])));
                if (static_cast<double>(counts[i]) >= threshold * smaller) {
                    forward[as[i]].push_back(bs[i]);
                    backward[bs[i]].push_back(as[i]);
                }
            }
        }
        auto add = [&](const char* event, int64_t community, int64_t size, std::vector<int64_t> related) {
            std::sort(related.begin(), related.end());
            std::vector<Value> values;
            for (auto x : related) {
                values.emplace_back(x);
            }
            rows.push_back({Value(static_cast<int64_t>(q)), Value(std::string(event)), Value(community), Value(size),
                Value::nested(relatedType, std::move(values))});
        };
        for (const auto& [community, size] : sizeBefore) {
            auto it = forward.find(community);
            if (it == forward.end()) {
                add("DEATH", community, size, {});
            } else if (it->second.size() > 1) {
                add("SPLIT", community, size, it->second);
            }
        }
        for (const auto& [community, size] : sizeAfter) {
            auto it = backward.find(community);
            if (it == backward.end()) {
                add("BIRTH", community, size, {});
            } else if (it->second.size() > 1) {
                add("MERGE", community, size, it->second);
            } else if (forward.at(it->second[0]).size() == 1) {
                add("CONTINUE", community, size, it->second);
            }
        }
    }
    processor::Schema schema;
    schema.add("q", TypeID::INT64);
    schema.add("event", TypeID::STRING);
    schema.add("community", TypeID::INT64);
    schema.add("size", TypeID::INT64);
    schema.add("related", relatedType);
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (size_t c = 0; c < schema.size(); ++c) {
        std::vector<Value> values;
        for (const auto& r : rows) {
            values.push_back(r[c]);
        }
        cols.push_back(processor::makeColumn(values, schema.types[c]));
    }
    return std::make_unique<cudf::table>(std::move(cols));
}

} // namespace creekdb::temporal
