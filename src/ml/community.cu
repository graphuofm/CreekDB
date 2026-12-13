// RG-03: community-summary GraphRAG (SPEC_DECISIONS M9).
//
//   COMMUNITY_SUMMARIES(graph, text_property, max_members := 5, max_words := 120,
//                       resolution := 1.0, rng_seed := 42)
//     -> community INT64, size INT64, summary STRING, members LIST(INTERNAL_ID)
//
// Communities are Leiden's (graph/algorithms.h, our own kernels) on the projected graph; vertices without
// edges belong to none and are left out. Members are ordered by PageRank (most central first) and
// the summary is extractive: the text property of the first max_members members joined by " | ",
// cut to max_words words. All on the GPU. The rows feed a summary table in Cypher:
//
//   CALL COMMUNITY_SUMMARIES('G', 'text') WITH community, size, summary, members
//   CREATE (c:Community {id: community, size: size, summary: summary})
//   WITH c, members UNWIND members AS m MATCH (n:Chunk) WHERE id(n) = m CREATE (n)-[:InCommunity]->(c)
//
// then embeddings of the summaries (CREATE_EMBEDDING), a vector index on them, and retrieval by
// community: QUERY_VECTOR_INDEX over Community, expanded to the members (see the RG-03 test).

#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/extract.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/table/table.hpp>
#include <thrust/binary_search.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/copy.h>
#include <thrust/scan.h>

#include "creekdb/exception.h"
#include "graph/algorithms.h"
#include "graph/detail/device_utils.cuh"
#include "graph/projected_graph.h"
#include "ml/args.h"
#include "ml/ml_common.h"
#include "ml/text.h"
#include "processor/chunk_util.h"
#include "processor/exec_context.h"
#include "processor/graph_reader.h"
#include "processor/table_function.h"

namespace creekdb::ml {

using graph::detail::deviceVector;
using graph::detail::policy;
using graph::detail::readValue;
using graph::detail::stream;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

std::unique_ptr<cudf::column> boolColumn(rmm::device_uvector<uint8_t>&& v) {
    const auto n = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, n, v.release(), rmm::device_buffer{}, 0);
}

// The STRING property of every node (INTERNAL_IDs), from whichever node table each belongs to.
std::unique_ptr<cudf::column> nodeTexts(const processor::GraphReader& r, const cudf::column_view& ids,
    const std::vector<catalog::table_id_t>& tables, const std::string& property) {
    const auto n = ids.size();
    auto out = cudf::make_column_from_scalar(cudf::string_scalar("", false, stream()), n, stream(), gpu::memoryResource());
    const int64_t* ip = ids.data<int64_t>();
    for (auto t : tables) {
        const auto& entry = r.catalog().getTable(t);
        const auto* p = entry.findProperty(property);
        if (!p) continue;
        if (p->type.id() != TypeID::STRING) {
            throw RuntimeException("COMMUNITY_SUMMARIES: " + entry.name + "." + property + " is not a STRING.");
        }
        auto in = deviceVector<uint8_t>(n);
        uint8_t* inp = in.data();
        thrust::transform(policy(), ip, ip + n, inp, [t] __device__(int64_t id) -> uint8_t { return graph::internalIdTable(id) == t; });
        auto mask = boolColumn(std::move(in));
        auto positions = cudf::apply_boolean_mask(cudf::table_view({processor::sequenceColumn(n)->view()}), mask->view(),
            stream(), gpu::memoryResource());
        const auto m = positions->num_rows();
        if (m == 0) continue;
        auto offsets = deviceVector<int64_t>(m);
        const int64_t* pp = positions->view().column(0).data<int64_t>();
        thrust::transform(policy(), pp, pp + m, offsets.begin(), [ip] __device__(int64_t i) { return graph::internalIdOffset(ip[i]); });
        auto offsetColumn = int64Column(std::move(offsets));
        auto texts = r.gather(t, offsetColumn->view(), {p->id});
        auto scattered = cudf::scatter(cudf::table_view({texts.table->view().column(0)}), positions->view().column(0),
            cudf::table_view({out->view()}), stream(), gpu::memoryResource());
        out = std::move(scattered->release()[0]);
    }
    return out;
}

using processor::BoundTableFunction;
using processor::Schema;
using processor::TableFunction;
using processor::TableFunctionContext;

void registerCommunitySummaries() {
    TableFunction f;
    f.name = "COMMUNITY_SUMMARIES";
    f.minArgs = 2;
    f.maxArgs = 6;
    f.bind = [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a("COMMUNITY_SUMMARIES", values, ctx, 2, {"MAX_MEMBERS", "MAX_WORDS", "RESOLUTION", "RNG_SEED"});
        auto projection = graph::bindProjection(ctx, a.string(0, "a projected graph name"));
        const std::string property = a.string(1, "a text property name");
        const int64_t maxMembers = a.integer("MAX_MEMBERS", 5);
        const int64_t maxWords = a.integer("MAX_WORDS", 120);
        const double resolution = a.number("RESOLUTION", 1.0);
        const auto seed = static_cast<uint64_t>(a.integer("RNG_SEED", 42));
        if (maxMembers < 1 || maxWords < 1) throw BinderException("COMMUNITY_SUMMARIES: max_members and max_words must be >= 1.");
        const auto& tables = graph::projectionDefinition(*projection).nodeTables;
        bool any = false;
        for (auto t : tables) any |= ctx.catalog->getTable(t).findProperty(property) != nullptr;
        if (!any) throw BinderException("COMMUNITY_SUMMARIES: no node table of the graph has a property " + property + ".");
        Schema schema;
        schema.add("community", TypeID::INT64);
        schema.add("size", TypeID::INT64);
        schema.add("summary", TypeID::STRING);
        schema.add("members", LogicalType::list(LogicalType(TypeID::INTERNAL_ID)));
        BoundTableFunction b;
        b.name = "COMMUNITY_SUMMARIES";
        b.schema = schema;
        b.partialYield = true;
        b.produce = [projection, property, maxMembers, maxWords, resolution, seed, schema, tables](processor::ExecContext& ec) {
            auto resolved = graph::resolveProjection(ec, *projection);
            graph::LouvainOptions lo;
            lo.resolution = resolution;
            auto communities = graph::leiden(resolved.algo, lo, nullptr, seed);
            auto ranks = graph::pageRank(resolved.algo);
            // Rows: (node, community, rank) of vertices in a community, by (community, rank desc, node).
            auto ids = communities->view().column(0);
            auto comm = communities->view().column(1);
            auto rank = ranks->view().column(1);
            auto keep = deviceVector<uint8_t>(comm.size());
            const int64_t* cp = comm.data<int64_t>();
            thrust::transform(policy(), cp, cp + comm.size(), keep.begin(), [] __device__(int64_t c) -> uint8_t { return c >= 0; });
            auto keepColumn = boolColumn(std::move(keep));
            auto rows = cudf::apply_boolean_mask(cudf::table_view({ids, comm, rank}), keepColumn->view(), stream(),
                gpu::memoryResource());
            auto sorted = cudf::sort_by_key(rows->view(), cudf::table_view({rows->view().column(1), rows->view().column(2),
                                                                             rows->view().column(0)}),
                {cudf::order::ASCENDING, cudf::order::DESCENDING, cudf::order::ASCENDING}, {}, stream(), gpu::memoryResource());
            const auto n = sorted->num_rows();
            auto sc = sorted->view().column(1);
            const int64_t* scp = sc.data<int64_t>();
            // Communities and their offsets in the sorted rows.
            auto starts = deviceVector<int32_t>(n);
            const int64_t numComm = thrust::copy_if(policy(), counting(0), counting(n), starts.begin(),
                                        [scp] __device__(int64_t i) { return i == 0 || scp[i] != scp[i - 1]; }) -
                                    starts.begin();
            auto offsets = deviceVector<int32_t>(numComm + 1);
            GG_CUDA_CHECK(cudaMemcpyAsync(offsets.data(), starts.data(), numComm * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                stream().get()));
            const int32_t total = static_cast<int32_t>(n);
            GG_CUDA_CHECK(cudaMemcpyAsync(offsets.data() + numComm, &total, sizeof(int32_t), cudaMemcpyHostToDevice,
                stream().get()));
            auto community = deviceVector<int64_t>(numComm);
            auto size = deviceVector<int64_t>(numComm);
            auto topOffsets = deviceVector<int32_t>(numComm + 1);
            const int32_t* op = offsets.data();
            int64_t* comp = community.data();
            int64_t* szp = size.data();
            int32_t* top = topOffsets.data();
            const int64_t k = maxMembers;
            thrust::for_each_n(policy(), counting(), numComm, [=] __device__(int64_t c) {
                comp[c] = scp[op[c]];
                szp[c] = op[c + 1] - op[c];
            });
            // The first k members of each community (rank order) for the summary.
            auto inTop = deviceVector<uint8_t>(n);
            uint8_t* itp = inTop.data();
            thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
                const int32_t* at = thrust::upper_bound(thrust::seq, op, op + numComm + 1, static_cast<int32_t>(i)) - 1;
                itp[i] = i - *at < k;
            });
            {
                // topOffsets = exclusive scan of min(size, k).
                auto counts = deviceVector<int32_t>(numComm);
                thrust::transform(policy(), szp, szp + numComm, counts.begin(),
                    [k] __device__(int64_t s) { return static_cast<int32_t>(s < k ? s : k); });
                GG_CUDA_CHECK(cudaMemsetAsync(top, 0, sizeof(int32_t), stream().get()));
                thrust::inclusive_scan(policy(), counts.begin(), counts.end(), top + 1);
            }
            auto memberIds = std::make_unique<cudf::column>(sorted->view().column(0));
            auto inTopColumn = boolColumn(std::move(inTop));
            auto topIds = cudf::apply_boolean_mask(cudf::table_view({sorted->view().column(0)}), inTopColumn->view(),
                stream(), gpu::memoryResource());
            auto texts = nodeTexts(*ec.reader, topIds->view().column(0), tables, property);
            auto textLists = cudf::make_lists_column(static_cast<cudf::size_type>(numComm),
                std::make_unique<cudf::column>(std::move(topOffsets), rmm::device_buffer{}, 0), std::move(texts), 0,
                rmm::device_buffer{0, stream(), gpu::memoryResource()});
            auto joined = cudf::strings::join_list_elements(cudf::lists_column_view(textLists->view()),
                cudf::string_scalar(" | ", true, stream()), cudf::string_scalar("", true, stream()),
                cudf::strings::separator_on_nulls::NO, cudf::strings::output_if_empty_list::EMPTY_STRING, stream(),
                gpu::memoryResource());
            auto chunks = chunkText(joined->view(), maxWords, 0);
            auto summary = cudf::lists::extract_list_element(cudf::lists_column_view(chunks->view()), 0, stream(),
                gpu::memoryResource());
            auto members = cudf::make_lists_column(static_cast<cudf::size_type>(numComm),
                std::make_unique<cudf::column>(std::move(offsets), rmm::device_buffer{}, 0), std::move(memberIds), 0,
                rmm::device_buffer{0, stream(), gpu::memoryResource()});
            std::vector<std::unique_ptr<cudf::column>> cols;
            cols.push_back(int64Column(std::move(community)));
            cols.push_back(int64Column(std::move(size)));
            cols.push_back(std::move(summary));
            cols.push_back(std::move(members));
            return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

[[maybe_unused]] const bool registered = [] {
    registerCommunitySummaries();
    return true;
}();

} // namespace

} // namespace creekdb::ml
