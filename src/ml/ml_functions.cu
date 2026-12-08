// The ml module's functions as seen from Cypher (guide/11 §2, §3):
//   GNN_SAMPLE(graph, seeds, fanouts, batch_size, replace, weight, rng_seed)     ML-01
// More functions of the module register in their own files (ml/*.cu) through registerMlFunction.
//
// Graphs are the connection's projected graphs (PROJECT_GRAPH / PROJECT_GRAPH_CYPHER), resolved
// per execution through graph/projected_graph.h: local vertex numbers, masks applied.

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>
#include <thrust/binary_search.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/logical.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include "common/cudf_types.h"
#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"
#include "graph/projected_graph.h"
#include "ml/args.h"
#include "ml/ml_common.h"
#include "ml/sampling.h"
#include "processor/chunk_util.h"
#include "processor/table_function.h"

namespace creekdb::ml {

using graph::detail::deviceVector;
using graph::detail::policy;
using graph::detail::stream;

std::unique_ptr<cudf::column> int64Column(rmm::device_uvector<int64_t>&& v) {
    return std::make_unique<cudf::column>(std::move(v), rmm::device_buffer{}, 0);
}

std::unique_ptr<cudf::column> int64ColumnOf(const rmm::device_uvector<int32_t>& v) {
    auto out = deviceVector<int64_t>(v.size());
    thrust::transform(policy(), v.begin(), v.end(), out.begin(), [] __device__(int32_t x) { return int64_t{x}; });
    return int64Column(std::move(out));
}

std::unique_ptr<cudf::column> gatherNodeIds(const GraphExport& g, const rmm::device_uvector<int64_t>& vertices) {
    auto out = deviceVector<int64_t>(vertices.size());
    thrust::gather(policy(), vertices.begin(), vertices.end(), g.nodeIds, out.begin());
    return int64Column(std::move(out));
}

SeedList parseSeeds(const Value& v, const std::string& what) {
    if (v.isNull() || (v.type().id() != TypeID::LIST && v.type().id() != TypeID::ARRAY)) {
        throw BinderException(what + " must be a list of node IDs or vertex numbers.");
    }
    SeedList out;
    bool first = true;
    for (const auto& c : v.children()) {
        if (c.isNull()) throw BinderException(what + " must not contain NULL.");
        bool internal = false;
        int64_t value = 0;
        if (c.type().id() == TypeID::INTERNAL_ID) {
            internal = true;
            value = c.get<int64_t>();
        } else if (c.type().id() == TypeID::NODE) {
            internal = true;
            bool found = false;
            for (const auto& f : c.children()) {
                if (f.type().id() == TypeID::INTERNAL_ID && !f.isNull()) {
                    value = f.get<int64_t>();
                    found = true;
                    break;
                }
            }
            if (!found) throw BinderException(what + ": a node without an ID.");
        } else {
            value = integerOf(c, what);
        }
        if (!first && internal != out.internalIds) {
            throw BinderException(what + " mixes node IDs and vertex numbers.");
        }
        out.internalIds = internal;
        first = false;
        out.values.push_back(value);
    }
    return out;
}

rmm::device_uvector<int64_t> seedVertices(const GraphExport& g, const SeedList& seeds) {
    const int64_t n = static_cast<int64_t>(seeds.values.size());
    auto out = deviceVector<int64_t>(n);
    if (n == 0) return out;
    GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), seeds.values.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice,
        stream().get()));
    const int64_t V = g.numVertices;
    if (!seeds.internalIds) {
        // Vertex numbers index the graph's arrays (and are cut to 32 bits by the link-feature kernels):
        // one outside [0, V) would read device memory outside them.
        if (thrust::any_of(policy(), out.begin(), out.end(), [V] __device__(int64_t x) { return x < 0 || x >= V; })) {
            throw RuntimeException("A seed is not a vertex of the projected graph: vertex numbers are 0.." +
                                   std::to_string(V - 1) + ".");
        }
        return out;
    }
    auto ids = deviceVector<int64_t>(V);
    auto local = deviceVector<int64_t>(V);
    if (V > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(ids.data(), g.nodeIds, V * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
    }
    thrust::sequence(policy(), local.begin(), local.end());
    thrust::sort_by_key(policy(), ids.begin(), ids.end(), local.begin());
    const int64_t* ip = ids.data();
    const int64_t* lp = local.data();
    thrust::transform(policy(), out.begin(), out.end(), out.begin(), [=] __device__(int64_t id) -> int64_t {
        const int64_t* at = thrust::lower_bound(thrust::seq, ip, ip + V, id);
        return at != ip + V && *at == id ? lp[at - ip] : int64_t{-1};
    });
    if (thrust::any_of(policy(), out.begin(), out.end(), [] __device__(int64_t x) { return x < 0; })) {
        throw RuntimeException("A seed node is not a vertex of the projected graph.");
    }
    return out;
}

graph::CsrView csrOf(const GraphExport& g) {
    graph::CsrView v;
    v.numSources = g.numVertices;
    v.numTargets = g.numVertices;
    v.numEdges = g.numEdges;
    v.offsets = g.offsets;
    v.indices = g.indices;
    v.edgeIds = g.edgeIds;
    return v;
}

std::unique_ptr<cudf::column> relIds(const graph::ResolvedProjection& r, const rmm::device_uvector<int64_t>& positions) {
    auto ids = deviceVector<int64_t>(positions.size());
    thrust::gather(policy(), positions.begin(), positions.end(), r.graph.edgeIds, ids.begin());
    auto local = int64Column(std::move(ids));
    return graph::toInternalIds(local->view(), r.edges);
}

namespace {

using processor::BoundTableFunction;
using processor::Schema;
using processor::TableFunction;
using processor::TableFunctionContext;

// ML-01 GNN_SAMPLE(graph, seeds, fanouts, batch_size := 0, replace := false, weight := '',
// rng_seed := 0): one row per sampled edge (batch, hop, major, minor, rel, major_local,
// minor_local), see ml/sampling.h. seeds: node IDs, or vertex numbers of the graph (for one node
// table without a predicate: the node offsets). batch_size > 0 cuts the seeds into minibatches of
// that many seeds, in order; 0: one minibatch.
void registerGnnSample() {
    TableFunction f;
    f.name = "GNN_SAMPLE";
    f.minArgs = 3;
    f.maxArgs = 7;
    f.bind = [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a("GNN_SAMPLE", values, ctx, 3, {"BATCH_SIZE", "REPLACE", "WEIGHT", "RNG_SEED"});
        auto projection = graph::bindProjection(ctx, a.string(0, "a projected graph name"));
        auto seeds = std::make_shared<SeedList>(
            ctx.deferred && a.at(1).isNull() ? SeedList{} : parseSeeds(a.at(1), "GNN_SAMPLE seeds"));
        SampleOptions o;
        if (!(ctx.deferred && a.at(2).isNull())) {
            for (int64_t k : integerList(a.at(2), "GNN_SAMPLE fanouts")) {
                // Not cut to 32 bits: 4294967298 was a fanout of 2, 3000000000 meant "all".
                if (k > std::numeric_limits<int32_t>::max() || k < std::numeric_limits<int32_t>::min()) {
                    throw BinderException("GNN_SAMPLE: a fanout of " + std::to_string(k) +
                                          " is out of range; use -1 for every neighbour.");
                }
                o.fanouts.push_back(static_cast<int32_t>(k));
            }
        }
        o.replace = a.boolean("REPLACE", false);
        o.rngSeed = static_cast<uint64_t>(a.integer("RNG_SEED", 0));
        const int64_t batchSize = a.integer("BATCH_SIZE", 0);
        if (batchSize < 0) throw BinderException("GNN_SAMPLE: batch_size must be >= 0.");
        const std::string weight = a.text("WEIGHT", "");
        Schema schema;
        schema.add("batch", TypeID::INT64);
        schema.add("hop", TypeID::INT64);
        schema.add("major", TypeID::INTERNAL_ID);
        schema.add("minor", TypeID::INTERNAL_ID);
        schema.add("rel", TypeID::INTERNAL_ID);
        schema.add("major_local", TypeID::INT64);
        schema.add("minor_local", TypeID::INT64);
        BoundTableFunction b;
        b.name = "GNN_SAMPLE";
        b.schema = schema;
        b.nodeColumns["major"] = graph::projectionDefinition(*projection).nodeTables;
        b.nodeColumns["minor"] = graph::projectionDefinition(*projection).nodeTables;
        b.partialYield = true;
        b.produce = [projection, seeds, o, batchSize, weight, schema](processor::ExecContext& ec) {
            auto resolved = graph::resolveProjection(ec, *projection, weight);
            const auto& g = resolved.graph;
            auto vertices = seedVertices(g, *seeds);
            const int64_t n = static_cast<int64_t>(vertices.size());
            auto batches = deviceVector<int32_t>(n);
            const int64_t per = batchSize > 0 ? batchSize : (n > 0 ? n : 1);
            thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(n), batches.begin(),
                [per] __device__(int64_t i) { return static_cast<int32_t>(i / per); });
            auto options = o;
            options.weights = g.weights;
            auto s = sampleNeighbors(csrOf(g), vertices.data(), batches.data(), n, options);
            std::vector<std::unique_ptr<cudf::column>> cols;
            cols.push_back(int64ColumnOf(s.batch));
            cols.push_back(int64ColumnOf(s.hop));
            cols.push_back(gatherNodeIds(g, s.major));
            cols.push_back(gatherNodeIds(g, s.minor));
            cols.push_back(relIds(resolved, s.position));
            cols.push_back(int64Column(std::move(s.majorLocal)));
            cols.push_back(int64Column(std::move(s.minorLocal)));
            return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

[[maybe_unused]] const bool registered = [] {
    registerGnnSample();
    return true;
}();

} // namespace

} // namespace creekdb::ml
