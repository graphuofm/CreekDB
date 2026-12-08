// ML-05: link-prediction and node-classification features and negative sampling on non-temporal
// graphs, by the temporal learning kernels (TL-03, TL-04, TL-05 in temporal/learning.h): a
// projected graph becomes a T-CSR whose edges all have time 0 (temporal::fromCsr), and every query
// asks at time 1 for "edges strictly before" (all of them) or at time 0 for "edges at the query's
// time" (all of them, the forbidden set of negative sampling). SPEC_DECISIONS M4.
//
//   LINK_FEATURES(graph, pairs, direction := 'OUT')
//       -> src, dst (nodes), common_neighbors, jaccard, preferential_attachment, degree_src, degree_dst
//   LINK_NEGATIVE_SAMPLES(graph, pairs, k, rng_seed := 0)
//       -> pair, j, src, neg (nodes): k negatives per positive pair (src, dst)
//   NODE_DEGREE_FEATURES(graph [, nodes]) -> node, out_degree, in_degree, neighbors

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/transform.h>
#include <thrust/extrema.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"
#include "graph/projected_graph.h"
#include "ml/args.h"
#include "ml/ml_common.h"
#include "processor/chunk_util.h"
#include "processor/table_function.h"
#include "temporal/frontier.h"
#include "temporal/learning.h"
#include "temporal/tcsr.h"

namespace creekdb::ml {

using graph::detail::deviceVector;
using graph::detail::policy;
using graph::detail::readValue;
using graph::detail::stream;

namespace {

template <typename T>
using DVec = rmm::device_uvector<T>;

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

// The projected graph as a T-CSR with every edge at time 0, both directions.
temporal::TemporalGraph timelessGraph(const GraphExport& g) {
    if (g.numVertices >= (int64_t{1} << 31)) {
        throw RuntimeException("Link features need fewer than 2^31 vertices.");
    }
    const auto csr = csrOf(g);
    const int64_t E = g.numEdges;
    const int64_t maxId = E > 0 ? readValue(thrust::max_element(policy(), g.edgeIds, g.edgeIds + E)) : -1;
    auto zeros = deviceVector<int64_t>(maxId + 1);
    GG_CUDA_CHECK(cudaMemsetAsync(zeros.data(), 0, zeros.size() * sizeof(int64_t), stream().get()));
    temporal::TemporalGraph t;
    t.out = temporal::fromCsr(csr, zeros.data(), nullptr, maxId + 1);
    // The reverse direction: the CSC of the same edges.
    auto src = deviceVector<int64_t>(E);
    if (E > 0) {
        thrust::upper_bound(policy(), g.offsets + 1, g.offsets + g.numVertices + 1, counting(0), counting(E), src.begin());
    }
    graph::EdgeListView edges{src.data(), g.indices, g.edgeIds, E};
    auto csc = graph::buildCsr(edges, g.numVertices, g.numVertices, true);
    t.in = temporal::fromCsr(csc.view(), zeros.data(), nullptr, maxId + 1);
    return t;
}

// Seeds (v, tau) with named parameter columns, on the device.
temporal::DeviceSeeds seedsOf(const DVec<int64_t>& v, int64_t tau,
    std::vector<std::pair<std::string, const DVec<int64_t>*>> params = {}) {
    temporal::DeviceSeeds s;
    const int64_t n = static_cast<int64_t>(v.size());
    s.numQueries = n;
    s.v = deviceVector<int32_t>(n);
    s.tau = deviceVector<int64_t>(n);
    thrust::transform(policy(), v.begin(), v.end(), s.v.begin(), [] __device__(int64_t x) { return static_cast<int32_t>(x); });
    thrust::fill(policy(), s.tau.begin(), s.tau.end(), tau);
    for (auto& [name, values] : params) {
        s.names.push_back(name);
        auto copy = deviceVector<int64_t>(n);
        if (n > 0) {
            GG_CUDA_CHECK(cudaMemcpyAsync(copy.data(), values->data(), n * sizeof(int64_t), cudaMemcpyDeviceToDevice,
                stream().get()));
        }
        s.params.push_back(std::move(copy));
    }
    return s;
}

DVec<int64_t> int64Of(const cudf::column_view& c) {
    auto out = deviceVector<int64_t>(c.size());
    if (c.size() > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), c.data<int64_t>(), c.size() * sizeof(int64_t), cudaMemcpyDeviceToDevice,
            stream().get()));
    }
    return out;
}

// Degree (with multiplicity) of every vertex of `v` in direction dir: TL-04 at time 1.
DVec<int64_t> degrees(const temporal::TemporalGraph& t, const DVec<int64_t>& v, temporal::PathDirection dir) {
    auto table = temporal::temporalDegree(t, seedsOf(v, 1), dir, 0.0);
    return int64Of(table->view().column(1));
}

// Distinct common neighbours of (u[i], w[i]): TL-05 at time 1.
DVec<int64_t> commonNeighbors(const temporal::TemporalGraph& t, const DVec<int64_t>& u, const DVec<int64_t>& w,
    temporal::PathDirection dir) {
    auto table = temporal::temporalCommonNeighbors(t, seedsOf(u, 1, {{"other", &w}}), dir);
    return int64Of(table->view().column(1));
}

temporal::PathDirection directionOf(const std::string& text, const std::string& function) {
    const auto d = upperCase(text);
    if (d == "OUT") return temporal::PathDirection::OUT;
    if (d == "IN") return temporal::PathDirection::IN;
    throw BinderException(function + ": direction must be 'OUT' or 'IN' (project the graph with direction := 'BOTH' "
                                     "for undirected neighbourhoods).");
}

// pairs: a list of [src, dst] (node IDs or vertex numbers).
std::pair<SeedList, SeedList> parsePairs(const Value& v, const std::string& what) {
    if (v.isNull() || (v.type().id() != TypeID::LIST && v.type().id() != TypeID::ARRAY)) {
        throw BinderException(what + " must be a list of [source, destination] pairs.");
    }
    std::vector<Value> firsts, seconds;
    for (const auto& p : v.children()) {
        if (p.isNull() || (p.type().id() != TypeID::LIST && p.type().id() != TypeID::ARRAY) || p.children().size() != 2) {
            throw BinderException(what + " must be a list of [source, destination] pairs.");
        }
        firsts.push_back(p.children()[0]);
        seconds.push_back(p.children()[1]);
    }
    const auto type = v.children().empty() ? LogicalType(TypeID::INT64) : v.children()[0].children()[0].type();
    return {parseSeeds(Value::nested(LogicalType::list(type), firsts), what),
        parseSeeds(Value::nested(LogicalType::list(type), seconds), what)};
}

using processor::BoundTableFunction;
using processor::Schema;
using processor::TableFunction;
using processor::TableFunctionContext;

void registerLinkFeatures() {
    TableFunction f;
    f.name = "LINK_FEATURES";
    f.minArgs = 2;
    f.maxArgs = 3;
    f.bind = [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a("LINK_FEATURES", values, ctx, 2, {"DIRECTION"});
        auto projection = graph::bindProjection(ctx, a.string(0, "a projected graph name"));
        auto pairs = std::make_shared<std::pair<SeedList, SeedList>>(
            ctx.deferred && a.at(1).isNull() ? std::pair<SeedList, SeedList>{} : parsePairs(a.at(1), "LINK_FEATURES pairs"));
        const auto dir = directionOf(a.text("DIRECTION", "OUT"), "LINK_FEATURES");
        Schema schema;
        schema.add("src", TypeID::INTERNAL_ID);
        schema.add("dst", TypeID::INTERNAL_ID);
        schema.add("common_neighbors", TypeID::INT64);
        schema.add("jaccard", TypeID::DOUBLE);
        schema.add("preferential_attachment", TypeID::INT64);
        schema.add("degree_src", TypeID::INT64);
        schema.add("degree_dst", TypeID::INT64);
        BoundTableFunction b;
        b.name = "LINK_FEATURES";
        b.schema = schema;
        b.partialYield = true;
        b.nodeColumns["src"] = graph::projectionDefinition(*projection).nodeTables;
        b.nodeColumns["dst"] = graph::projectionDefinition(*projection).nodeTables;
        b.estimatedRows = static_cast<double>(pairs->first.values.size());
        b.produce = [projection, pairs, dir, schema](processor::ExecContext& ec) {
            auto resolved = graph::resolveProjection(ec, *projection);
            const auto& g = resolved.graph;
            auto u = seedVertices(g, pairs->first);
            auto w = seedVertices(g, pairs->second);
            const int64_t n = static_cast<int64_t>(u.size());
            // No pairs: no rows (the kernels take their seeds as parameter columns, and the column of an
            // empty device vector is a null pointer they refuse).
            if (n == 0) return processor::makeEmptyChunk(schema);
            auto t = timelessGraph(g);
            auto cn = commonNeighbors(t, u, w, dir);
            auto nu = commonNeighbors(t, u, u, dir); // distinct neighbours of u
            auto nw = commonNeighbors(t, w, w, dir);
            auto du = degrees(t, u, dir);
            auto dw = degrees(t, w, dir);
            auto jaccard = deviceVector<double>(n);
            auto pa = deviceVector<int64_t>(n);
            const int64_t* cnp = cn.data();
            const int64_t* nup = nu.data();
            const int64_t* nwp = nw.data();
            const int64_t* dup = du.data();
            const int64_t* dwp = dw.data();
            double* jp = jaccard.data();
            int64_t* pp = pa.data();
            thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
                const int64_t uni = nup[i] + nwp[i] - cnp[i];
                jp[i] = uni > 0 ? static_cast<double>(cnp[i]) / static_cast<double>(uni) : 0.0;
                pp[i] = dup[i] * dwp[i];
            });
            std::vector<std::unique_ptr<cudf::column>> cols;
            cols.push_back(gatherNodeIds(g, u));
            cols.push_back(gatherNodeIds(g, w));
            cols.push_back(int64Column(std::move(cn)));
            cols.push_back(std::make_unique<cudf::column>(std::move(jaccard), rmm::device_buffer{}, 0));
            cols.push_back(int64Column(std::move(pa)));
            cols.push_back(int64Column(std::move(du)));
            cols.push_back(int64Column(std::move(dw)));
            return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
        };
        return b;
    };
    f.bindBatch = processor::batchEachSet(f.bind); // ARCH-R4: pairs := $pairs in a batch
    processor::registerTableFunction(std::move(f));
}

void registerNegativeSamples() {
    TableFunction f;
    f.name = "LINK_NEGATIVE_SAMPLES";
    f.minArgs = 3;
    f.maxArgs = 4;
    f.bind = [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a("LINK_NEGATIVE_SAMPLES", values, ctx, 3, {"RNG_SEED"});
        auto projection = graph::bindProjection(ctx, a.string(0, "a projected graph name"));
        auto pairs = std::make_shared<std::pair<SeedList, SeedList>>(ctx.deferred && a.at(1).isNull()
                ? std::pair<SeedList, SeedList>{}
                : parsePairs(a.at(1), "LINK_NEGATIVE_SAMPLES pairs"));
        const int64_t k = ctx.deferred && a.at(2).isNull() ? 1 : integerOf(a.at(2), "LINK_NEGATIVE_SAMPLES k");
        if (k <= 0 || k > (int64_t{1} << 20)) throw BinderException("LINK_NEGATIVE_SAMPLES: k must be in 1..2^20.");
        const int64_t rngSeed = a.integer("RNG_SEED", 0);
        Schema schema;
        schema.add("pair", TypeID::INT64);
        schema.add("j", TypeID::INT64);
        schema.add("src", TypeID::INTERNAL_ID);
        schema.add("neg", TypeID::INTERNAL_ID);
        BoundTableFunction b;
        b.name = "LINK_NEGATIVE_SAMPLES";
        b.schema = schema;
        b.partialYield = true;
        b.nodeColumns["src"] = graph::projectionDefinition(*projection).nodeTables;
        b.nodeColumns["neg"] = graph::projectionDefinition(*projection).nodeTables;
        b.produce = [projection, pairs, k, rngSeed, schema](processor::ExecContext& ec) {
            auto resolved = graph::resolveProjection(ec, *projection);
            const auto& g = resolved.graph;
            auto u = seedVertices(g, pairs->first);
            auto w = seedVertices(g, pairs->second);
            const int64_t n = static_cast<int64_t>(u.size());
            if (n == 0) return processor::makeEmptyChunk(schema);
            auto t = timelessGraph(g);
            // TL-03 RANDOM at time 0: every out-neighbour of the source is "a destination at this time",
            // so forbidden, as is dst; the range is all vertices. One extra draw stands in for the source
            // itself, which is dropped (no self-pairs).
            auto rng = deviceVector<int64_t>(n);
            auto first = deviceVector<int64_t>(n);
            auto last = deviceVector<int64_t>(n);
            thrust::fill(policy(), rng.begin(), rng.end(), rngSeed);
            thrust::fill(policy(), first.begin(), first.end(), int64_t{0});
            thrust::fill(policy(), last.begin(), last.end(), g.numVertices - 1);
            auto seeds = seedsOf(u, 0, {{"dst", &w}, {"rng_seed", &rng}, {"first_dst", &first}, {"last_dst", &last}});
            auto table = temporal::negativeSamples(t, seeds, temporal::NegativeKind::RANDOM, static_cast<int32_t>(k + 1));
            auto q = table->view().column(0);
            auto neg = table->view().column(2);
            const int64_t rows = q.size();
            // Keep draws that are not the source, the first k of each pair, renumbered j = 0..
            auto keep = deviceVector<int64_t>(rows);
            const int32_t* qp = q.data<int32_t>();
            const int32_t* np = neg.data<int32_t>();
            const int64_t* up = u.data();
            const int32_t* jq = table->view().column(1).data<int32_t>();
            // Where the source was drawn in each pair (draws are distinct, so at most once).
            auto sourceAt = deviceVector<int64_t>(n);
            thrust::fill(policy(), sourceAt.begin(), sourceAt.end(), INT64_MAX);
            int64_t* sap = sourceAt.data();
            thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t x) {
                if (np[x] == up[qp[x]]) sap[qp[x]] = jq[x];
            });
            auto rank = deviceVector<int64_t>(rows);
            int64_t* rp = rank.data();
            thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t x) {
                rp[x] = np[x] == up[qp[x]] ? -1 : jq[x] - (sap[qp[x]] < jq[x] ? 1 : 0);
            });
            const int64_t* rankp = rank.data();
            const int64_t kept = thrust::copy_if(policy(), counting(), counting(rows), keep.begin(),
                                     [=] __device__(int64_t x) { return rankp[x] >= 0 && rankp[x] < k; }) -
                                 keep.begin();
            auto pair = deviceVector<int64_t>(kept);
            auto j = deviceVector<int64_t>(kept);
            auto srcV = deviceVector<int64_t>(kept);
            auto negV = deviceVector<int64_t>(kept);
            const int64_t* kp = keep.data();
            int64_t* pp = pair.data();
            int64_t* jp = j.data();
            int64_t* sp = srcV.data();
            int64_t* ngp = negV.data();
            thrust::for_each_n(policy(), counting(), kept, [=] __device__(int64_t x) {
                const int64_t row = kp[x];
                pp[x] = qp[row];
                jp[x] = rankp[row];
                sp[x] = up[qp[row]];
                ngp[x] = np[row];
            });
            std::vector<std::unique_ptr<cudf::column>> cols;
            cols.push_back(int64Column(std::move(pair)));
            cols.push_back(int64Column(std::move(j)));
            cols.push_back(gatherNodeIds(g, srcV));
            cols.push_back(gatherNodeIds(g, negV));
            return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

void registerNodeDegreeFeatures() {
    TableFunction f;
    f.name = "NODE_DEGREE_FEATURES";
    f.minArgs = 1;
    f.maxArgs = 2;
    f.bind = [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a("NODE_DEGREE_FEATURES", values, ctx, 1, {"NODES"});
        auto projection = graph::bindProjection(ctx, a.string(0, "a projected graph name"));
        std::shared_ptr<SeedList> nodes;
        if (const auto* v = a.named("NODES")) nodes = std::make_shared<SeedList>(parseSeeds(*v, "NODE_DEGREE_FEATURES nodes"));
        Schema schema;
        schema.add("node", TypeID::INTERNAL_ID);
        schema.add("out_degree", TypeID::INT64);
        schema.add("in_degree", TypeID::INT64);
        schema.add("neighbors", TypeID::INT64);
        BoundTableFunction b;
        b.name = "NODE_DEGREE_FEATURES";
        b.schema = schema;
        b.partialYield = true;
        b.nodeColumns["node"] = graph::projectionDefinition(*projection).nodeTables;
        b.produce = [projection, nodes, schema](processor::ExecContext& ec) {
            auto resolved = graph::resolveProjection(ec, *projection);
            const auto& g = resolved.graph;
            DVec<int64_t> v = deviceVector<int64_t>(0);
            if (nodes) {
                v = seedVertices(g, *nodes);
            } else {
                v = deviceVector<int64_t>(g.numVertices);
                thrust::sequence(policy(), v.begin(), v.end());
            }
            if (v.size() == 0) return processor::makeEmptyChunk(schema); // nodes := [], or a graph without vertices
            auto t = timelessGraph(g);
            auto out = degrees(t, v, temporal::PathDirection::OUT);
            auto in = degrees(t, v, temporal::PathDirection::IN);
            auto distinct = commonNeighbors(t, v, v, temporal::PathDirection::OUT);
            std::vector<std::unique_ptr<cudf::column>> cols;
            cols.push_back(gatherNodeIds(g, v));
            cols.push_back(int64Column(std::move(out)));
            cols.push_back(int64Column(std::move(in)));
            cols.push_back(int64Column(std::move(distinct)));
            return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

[[maybe_unused]] const bool registered = [] {
    registerLinkFeatures();
    registerNegativeSamples();
    registerNodeDegreeFeatures();
    return true;
}();

} // namespace

} // namespace creekdb::ml
