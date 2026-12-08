#include "temporal/temporal_extend.h"

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/bit.hpp>

#include "creekdb/exception.h"
#include "graph/csr.h"
#include "processor/chunk_util.h"
#include "processor/graph_reader.h"
#include "temporal/detail/device.cuh"
#include "temporal/paths.h"
#include "temporal/projection.h"
#include "temporal/queries.h"
#include "temporal/table_functions.h"

namespace creekdb::temporal {

using binder::TemporalPathMode;
using detail::deviceVector;
using detail::policy;

namespace {

const char* modeName(TemporalPathMode m) {
    switch (m) {
    case TemporalPathMode::REACH: return "REACH";
    case TemporalPathMode::EARLIEST: return "EARLIEST";
    case TemporalPathMode::LATEST: return "LATEST";
    case TemporalPathMode::FASTEST: return "FASTEST";
    case TemporalPathMode::SHORTEST: return "SHORTEST";
    case TemporalPathMode::WSHORTEST: return "WSHORTEST";
    case TemporalPathMode::INTERVAL: return "INTERVAL";
    }
    return "?";
}

// GPU results in one shape: per row q (input row), dense node, hops, and the time columns.
struct Results {
    std::unique_ptr<cudf::table> table; // keeps the columns alive
    int q = 0, node = 1, hops = -1, arrival = -1, departure = -1, travel = -1, cost = -1, nodes = -1, rels = -1;
};

int indexOf(const TableResult& r, const char* name) {
    for (size_t i = 0; i < r.names.size(); ++i) {
        if (r.names[i] == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

Results fromTable(TableResult r) {
    Results out;
    out.q = indexOf(r, "q");
    out.node = indexOf(r, "node");
    out.hops = indexOf(r, "hops");
    out.arrival = indexOf(r, "arrival");
    out.departure = indexOf(r, "departure");
    out.travel = indexOf(r, "duration");
    out.cost = indexOf(r, "cost");
    out.nodes = indexOf(r, "nodes");
    out.rels = indexOf(r, "rels");
    out.table = std::move(r.table);
    return out;
}

// Path vertices (LIST<INT32> dense, seed first, destination last) -> the path's intermediate nodes as
// LIST<INTERNAL_ID>, the layout of a variable-length rel's value.
std::unique_ptr<cudf::column> intermediateNodes(cudf::column_view lists, const ResolvedProjection& p,
    const ProjectedGraph& g) {
    cudf::lists_column_view lv(lists);
    const auto rows = lists.size();
    const int32_t* off = lv.offsets().data<int32_t>() + lv.offset();
    auto ids = denseToInternalId(p, g, lv.child());
    auto offsets = deviceVector<int32_t>(rows + 1);
    int32_t* oo = offsets.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), rows + 1, [=] __device__(int64_t i) {
        oo[i] = i < rows && off[i + 1] - off[i] > 2 ? off[i + 1] - off[i] - 2 : 0;
    });
    thrust::exclusive_scan(policy(), offsets.begin(), offsets.end(), offsets.begin());
    const int32_t total = detail::readValue(oo + rows);
    auto child = deviceVector<int64_t>(total);
    const int64_t* src = ids->view().data<int64_t>();
    int64_t* co = child.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), rows, [=] __device__(int64_t i) {
        for (int32_t j = off[i] + 1; j + 1 < off[i + 1]; ++j) {
            co[oo[i] + (j - off[i] - 1)] = src[j];
        }
    });
    gpu::stream().sync();
    auto offsetColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, rows + 1,
        offsets.release(), rmm::device_buffer{}, 0);
    auto childColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, total, child.release(),
        rmm::device_buffer{}, 0);
    return cudf::make_lists_column(rows, std::move(offsetColumn), std::move(childColumn), 0, rmm::device_buffer{});
}

std::vector<int64_t> nodeBases(const ResolvedProjection& p, const processor::GraphReader& reader,
    int32_t& numVertices) {
    std::vector<int64_t> base;
    int64_t total = 0;
    for (const auto& n : p.nodes) {
        base.push_back(total);
        total += static_cast<int64_t>(reader.numOffsets(n.storageId));
    }
    if (total >= INT32_MAX) {
        throw RuntimeException("temporal path: more than 2^31 vertices");
    }
    numVertices = static_cast<int32_t>(total);
    return base;
}

// The rule of one step from the pattern's parameters (the seed columns they are read from:
// window, delta, deadline).
Step stepOf(const TemporalExtendSpec& spec) {
    Step step;
    step.dir = spec.dir;
    step.strict = spec.strict;
    if (spec.paramColumns.count("within")) {
        step.rule = TimeRule::BWD_WINDOW;
        step.param = Param::query("window");
    } else if (spec.paramColumns.count("wait")) {
        step.rule = TimeRule::WAIT;
        step.param = Param::query("delta");
    } else if (spec.paramColumns.count("deadline")) {
        step.rule = TimeRule::DEADLINE;
        step.param = Param::query("deadline");
    } else {
        step.rule = TimeRule::FWD;
    }
    return step;
}

// EARLIEST: written in the always-legal final-only form (PL-T12: layers merged on (q, v, tau)),
// a WAIT pattern's DEADLINE as a select after the loop; then the planner rewrites of guide/04 §6.2
// apply: the deadline is pushed into every step (PL-T11) and, for monotone rules, layers merge on
// (q, v) early (PL-T10).
Plan earliestPlan(const TemporalExtendSpec& spec) {
    const Step step = stepOf(spec);
    const bool forward = isForwardRule(step.rule);
    Plan plan;
    plan.ops = {layered({expand(step)}, MergeSpec{KEY_Q | KEY_V | KEY_TAU, Agg::ANY}, Operand::constant(spec.upper))};
    if (step.rule == TimeRule::WAIT && spec.paramColumns.count("deadline")) {
        plan.ops.push_back(select({cmp(Operand::row(Col::TAU), CmpOp::LE, Operand::query("deadline"))}));
    }
    plan.ops.push_back(select({cmp(Operand::row(Col::HOP), CmpOp::GE, Operand::constant(spec.lower))}));
    plan.ops.push_back(merge(KEY_Q | KEY_V, forward ? Agg::MIN_T : Agg::MAX_T));
    pushDeadline(plan);
    earlyMerge(plan);
    return plan;
}

// INTERVAL mode: availability [vf, vt) of every rel, duration from a property or a constant.
IntervalGraph intervalGraph(const ResolvedProjection& p, const TemporalExtendSpec& spec,
    const processor::GraphReader& reader, const std::vector<int64_t>& base, int32_t numVertices,
    int64_t constantDuration) {
    const auto& catalog = reader.catalog();
    std::vector<Chunk> chunks;
    std::vector<int> chunkPart;
    for (size_t pi = 0; pi < p.parts.size(); ++pi) {
        const auto& part = p.parts[pi];
        const auto* owner = catalog.findRelTableOfConnection(part.connection);
        std::vector<catalog::property_id_t> cols{processor::SRC_COLUMN, processor::DST_COLUMN,
            processor::ID_COLUMN, owner->getProperty(spec.validFrom).id, owner->getProperty(spec.validTo).id};
        if (!spec.durationProperty.empty()) {
            cols.push_back(owner->getProperty(spec.durationProperty).id);
        }
        for (uint32_t s = 0; s < reader.numSegments(part.connection); ++s) {
            auto c = reader.readSegment(part.connection, s, cols);
            if (c.numRows() > 0) {
                chunks.push_back(std::move(c));
                chunkPart.push_back(static_cast<int>(pi));
            }
        }
    }
    int64_t m = 0;
    for (auto& c : chunks) {
        m += c.numRows();
    }
    auto src = deviceVector<int32_t>(m), dst = deviceVector<int32_t>(m);
    auto st = deviceVector<int64_t>(m), en = deviceVector<int64_t>(m), du = deviceVector<int64_t>(m);
    auto eid = deviceVector<int64_t>(m);
    int64_t at = 0;
    const bool reverse = spec.dir == PathDirection::IN;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const auto& part = p.parts[chunkPart[ci]];
        const auto v = chunks[ci].table->view();
        const auto rows = v.num_rows();
        auto from = timeUnits(v.column(3), spec.timeType, INT64_MIN);
        auto to = timeUnits(v.column(4), spec.timeType, INT64_MAX); // NULL vt = +infinity
        rmm::device_uvector<int64_t> dur = spec.durationProperty.empty() ?
                                               deviceVector<int64_t>(0) :
                                               timeUnits(v.column(5), LogicalType(TypeID::INT64), 0);
        const int64_t* cs = v.column(0).data<int64_t>();
        const int64_t* cd = v.column(1).data<int64_t>();
        const int64_t* ce = v.column(2).data<int64_t>();
        const int64_t* fp = from.data();
        const int64_t* tp = to.data();
        const int64_t* dp = spec.durationProperty.empty() ? nullptr : dur.data();
        const int64_t sb = base[part.srcNode], db = base[part.dstNode];
        // tstorage hook (TD-04): the rows of a WITHOUT OVERLAPS key are one vertex.
        auto srcReps = reader.versionRepresentatives(p.nodes[part.srcNode].storageId);
        auto dstReps = reader.versionRepresentatives(p.nodes[part.dstNode].storageId);
        const int64_t* srcRep = srcReps ? srcReps->view().data<int64_t>() : nullptr;
        const int64_t* dstRep = dstReps ? dstReps->view().data<int64_t>() : nullptr;
        int32_t* so = src.data() + at;
        int32_t* dout = dst.data() + at;
        int64_t* sto = st.data() + at;
        int64_t* eno = en.data() + at;
        int64_t* duo = du.data() + at;
        int64_t* eo = eid.data() + at;
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), rows, [=] __device__(int64_t i) {
            const int64_t ao = graph::internalIdOffset(cs[i]);
            const int64_t bo = graph::internalIdOffset(cd[i]);
            const int32_t a = static_cast<int32_t>(sb + (srcRep ? srcRep[ao] : ao));
            const int32_t b = static_cast<int32_t>(db + (dstRep ? dstRep[bo] : bo));
            so[i] = reverse ? b : a;
            dout[i] = reverse ? a : b;
            sto[i] = fp[i];
            eno[i] = tp[i];
            duo[i] = dp ? dp[i] : constantDuration;
            eo[i] = ce[i];
        });
        gpu::stream().sync();
        at += rows;
    }
    return buildIntervalGraph(src.data(), dst.data(), st.data(), en.data(), du.data(), eid.data(), m,
        numVertices);
}

} // namespace

TemporalExtend::TemporalExtend(processor::OperatorPtr child, TemporalExtendSpec spec)
    : PhysicalOperator(processor::children(std::move(child))), spec_(std::move(spec)) {
    schema_ = this->child().schema();
    schema_.add(spec_.dstColumn, TypeID::INTERNAL_ID);
    schema_.add(spec_.lengthColumn, TypeID::INT64);
    if (!spec_.arrivalColumn.empty()) {
        schema_.add(spec_.arrivalColumn, spec_.timeType);
    }
    if (!spec_.departureColumn.empty()) {
        schema_.add(spec_.departureColumn, spec_.timeType);
    }
    if (!spec_.travelColumn.empty()) {
        schema_.add(spec_.travelColumn, TypeID::INT64);
    }
    if (!spec_.costColumn.empty()) {
        schema_.add(spec_.costColumn, TypeID::DOUBLE);
    }
    if (!spec_.nodesColumn.empty()) {
        schema_.add(spec_.nodesColumn, LogicalType::list(TypeID::INTERNAL_ID));
        schema_.add(spec_.relsColumn, LogicalType::list(TypeID::INTERNAL_ID));
    }
}

std::string TemporalExtend::details() const {
    std::string rels;
    for (const auto& r : spec_.relTables) {
        rels += (rels.empty() ? "" : "|") + r;
    }
    std::string d = std::string(modeName(spec_.mode)) + " " + rels + " " +
                    (spec_.dir == PathDirection::OUT ? "OUT" : "IN") + " " + std::to_string(spec_.lower) + ".." +
                    std::to_string(spec_.upper);
    if (spec_.mode == TemporalPathMode::EARLIEST) {
        d += " plan: " + toString(earliestPlan(spec_));
    }
    return d;
}

void TemporalExtend::openImpl(processor::ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
}

namespace {

// The work of TemporalExtend::nextImpl (a free function: CUDA lambdas cannot live in protected
// members). Returns the output columns, or nothing when there is no result row.
std::optional<std::vector<std::unique_ptr<cudf::column>>> runTemporalExtend(const TemporalExtendSpec& spec_,
    Chunk& in, processor::ExecContext& ctx) {
    const auto n = in.numRows();
    if (n == 0 || !ctx.reader) {
        return std::nullopt;
    }
    const auto& reader = *ctx.reader;
    const bool interval = spec_.mode == TemporalPathMode::INTERVAL;
    const auto p = resolveTables(spec_.nodeTables, spec_.relTables,
        interval ? spec_.validFrom : spec_.timeProperty, spec_.weightProperty, reader.catalog(),
        "TEMPORAL path");
    int32_t numVertices = 0;
    const auto base = nodeBases(p, reader, numVertices);
    // Seeds: one query per input row with a source node in the projection.
    const auto view = in.table->view();
    const auto srcCol = view.column(processor::columnIndex(in, spec_.srcColumn));
    std::vector<int64_t> tables;
    for (const auto& node : p.nodes) {
        tables.push_back(node.storageId);
    }
    auto dTables = detail::toDevice(tables.data(), tables.size());
    auto dBase = detail::toDevice(base.data(), base.size());
    // tstorage hook (TD-04): the rows of a WITHOUT OVERLAPS key are one vertex.
    std::vector<std::shared_ptr<const cudf::column>> representatives;
    std::vector<int64_t> repPointers;
    for (const auto& node : p.nodes) {
        representatives.push_back(reader.versionRepresentatives(node.storageId));
        repPointers.push_back(representatives.back()
                                  ? static_cast<int64_t>(reinterpret_cast<intptr_t>(representatives.back()->view().data<int64_t>()))
                                  : 0);
    }
    auto dReps = detail::toDevice(repPointers.data(), repPointers.size());
    auto dense = deviceVector<int32_t>(n);
    auto keep = deviceVector<uint8_t>(n);
    {
        const int64_t* ids = srcCol.data<int64_t>();
        const cudf::bitmask_type* mask = srcCol.nullable() ? srcCol.null_mask() : nullptr;
        const auto off = srcCol.offset();
        const int64_t* tp = dTables.data();
        const int64_t* bp = dBase.data();
        const int64_t* rp = dReps.data();
        const int64_t k = static_cast<int64_t>(tables.size());
        int32_t* dp = dense.data();
        uint8_t* kp = keep.data();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
            const bool valid = !mask || cudf::bit_is_set(mask, off + static_cast<cudf::size_type>(i));
            int64_t idx = -1;
            for (int64_t j = 0; valid && j < k; ++j) {
                idx = tp[j] == graph::internalIdTable(ids[i]) ? j : idx;
            }
            kp[i] = idx >= 0;
            int64_t offset = graph::internalIdOffset(ids[i]);
            if (idx >= 0 && rp[idx] != 0) {
                offset = reinterpret_cast<const int64_t*>(static_cast<intptr_t>(rp[idx]))[offset];
            }
            dp[i] = idx >= 0 ? static_cast<int32_t>(bp[idx] + offset) : 0;
        });
    }
    auto rows = detail::keptPositions(keep); // input row of each query
    const int64_t numQ = static_cast<int64_t>(rows.size());
    DeviceSeeds seeds;
    seeds.numQueries = numQ;
    seeds.v = detail::gather(dense.data(), rows);
    auto param = [&](const char* name, int64_t nullValue) -> std::optional<rmm::device_uvector<int64_t>> {
        auto it = spec_.paramColumns.find(name);
        if (it == spec_.paramColumns.end()) {
            return std::nullopt;
        }
        auto all = timeUnits(view.column(processor::columnIndex(in, it->second)), spec_.timeType, nullValue);
        return detail::gather(all.data(), rows);
    };
    auto from = param("from", INT64_MIN);
    seeds.tau = from ? std::move(*from) : deviceVector<int64_t>(numQ);
    if (!spec_.paramColumns.count("from")) {
        thrust::fill(policy(), seeds.tau.begin(), seeds.tau.end(), INT64_MIN);
    }
    // Time rule of one step and its per-query parameters.
    const Step step = stepOf(spec_);
    auto addSeedParam = [&](const char* seedName, std::optional<rmm::device_uvector<int64_t>> v) {
        seeds.names.push_back(seedName);
        seeds.params.push_back(std::move(*v));
    };
    if (auto w = param("within", 0)) {
        addSeedParam("window", std::move(w));
    }
    if (auto d = param("wait", 0)) {
        addSeedParam("delta", std::move(d));
    }
    if (auto dl = param("deadline", INT64_MAX)) {
        addSeedParam("deadline", std::move(dl));
    }
    Step clipped = step; // REACH and the path kinds: a WAIT pattern's DEADLINE bounds every step
    if (step.rule == TimeRule::WAIT && spec_.paramColumns.count("deadline")) {
        clipped.clip = Param::query("deadline");
    }
    const PathOptions opts{step.rule, step.dir, step.strict};
    Results res;
    ProjectedGraph g;
    if (interval) {
        int64_t constantDuration = 0;
        if (auto d = param("duration", 0); d && numQ > 0) {
            constantDuration = detail::readValue(d->data());
        }
        auto ig = intervalGraph(p, spec_, reader, base, numVertices, constantDuration);
        g.base = base;
        g.numVertices = numVertices;
        res = fromTable(tIntervalEarliest(ig, seeds));
    } else {
        g = buildProjectedGraph(p, reader);
        switch (spec_.mode) {
        case TemporalPathMode::REACH:
            res = fromTable(temporalPaths(g.graph, seeds, clipped, static_cast<int32_t>(spec_.lower),
                static_cast<int32_t>(spec_.upper), spec_.semantics));
            break;
        case TemporalPathMode::EARLIEST: {
            // TM-14: from zero or one hop on, one relaxation kernel per round when that moves less.
            if (spec_.lower <= 1 && fusedApplies(g.graph, seeds, opts)) {
                requireLegal(earliestPlan(spec_), seeds.schema());
                res = fromTable(tReachFused(g.graph, seeds, opts, static_cast<int32_t>(std::min<int64_t>(spec_.upper, INT32_MAX)), spec_.lower == 1));
                break;
            }
            Frontier f = execute(earliestPlan(spec_), g.graph, seeds); // checked (PL-T1..T6)
            std::vector<std::unique_ptr<cudf::column>> cols;
            auto col = [](auto& v, cudf::type_id t) {
                const auto size = static_cast<cudf::size_type>(v.size());
                return std::make_unique<cudf::column>(cudf::data_type{t}, size, v.release(), rmm::device_buffer{}, 0);
            };
            cols.push_back(col(f.q, cudf::type_id::INT32));
            cols.push_back(col(f.v, cudf::type_id::INT32));
            cols.push_back(col(f.hop, cudf::type_id::INT32));
            cols.push_back(col(f.tau, cudf::type_id::INT64));
            res.table = std::make_unique<cudf::table>(std::move(cols));
            res.q = 0;
            res.node = 1;
            res.hops = 2;
            res.arrival = 3;
            break;
        }
        case TemporalPathMode::LATEST: {
            // Arrive before BY (strict) or at BY at the latest (NONSTRICT).
            auto by = param("by", INT64_MAX);
            if (spec_.strict) {
                thrust::transform(policy(), by->begin(), by->end(), by->begin(),
                    [] __device__(int64_t x) { return x == INT64_MIN ? x : x - 1; });
            }
            seeds.names.push_back("deadline");
            seeds.params.push_back(std::move(*by));
            res = fromTable(tLatestDeparture(g.graph, seeds, PathOptions{TimeRule::DEADLINE, step.dir, step.strict}));
            break;
        }
        case TemporalPathMode::FASTEST:
            res = fromTable(tFastest(g.graph, seeds, opts));
            break;
        case TemporalPathMode::SHORTEST:
            res = fromTable(tFewestHops(g.graph, seeds, opts));
            break;
        case TemporalPathMode::WSHORTEST:
            res = fromTable(tCheapest(g.graph, seeds, opts));
            break;
        default:
            break;
        }
    }
    // Keep results with hops in [lower, upper] whose destination is an allowed table.
    auto rv = res.table->view();
    const auto m = rv.num_rows();
    auto dstIds = denseToInternalId(p, g, rv.column(res.node));
    auto ok = deviceVector<uint8_t>(m);
    {
        std::vector<int64_t> allowed(spec_.dstTables.begin(), spec_.dstTables.end());
        auto dAllowed = detail::toDevice(allowed.data(), allowed.size());
        const int64_t* al = dAllowed.data();
        const int64_t na = static_cast<int64_t>(allowed.size());
        const int64_t* d = dstIds->view().data<int64_t>();
        const int32_t* h = rv.column(res.hops).data<int32_t>();
        const int64_t lo = spec_.lower, hi = spec_.upper;
        const bool hopFilter = spec_.mode != TemporalPathMode::REACH && spec_.mode != TemporalPathMode::EARLIEST;
        uint8_t* op = ok.data();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), m, [=] __device__(int64_t i) {
            bool in = na == 0;
            for (int64_t j = 0; j < na; ++j) {
                in = in || al[j] == static_cast<int64_t>(graph::internalIdTable(d[i]));
            }
            if (hopFilter) {
                in = in && h[i] >= lo && h[i] <= hi;
            }
            op[i] = in;
        });
    }
    auto pos = detail::keptPositions(ok);
    if (pos.size() == 0) {
        return std::nullopt;
    }
    auto toMap = [&](const rmm::device_uvector<int64_t>& p32) {
        auto v = deviceVector<int32_t>(p32.size());
        thrust::transform(policy(), p32.begin(), p32.end(), v.begin(),
            [] __device__(int64_t x) { return static_cast<int32_t>(x); });
        return v;
    };
    auto posMap = toMap(pos);
    cudf::column_view posView(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(posMap.size()),
        posMap.data(), nullptr, 0);
    auto kept = cudf::gather(rv, posView);
    auto keptDst = cudf::gather(cudf::table_view({dstIds->view()}), posView);
    const auto kv = kept->view();
    // Input row of each result: rows[q].
    auto inputRow = deviceVector<int32_t>(kv.num_rows());
    {
        const int32_t* q = kv.column(res.q).data<int32_t>();
        const int64_t* r = rows.data();
        int32_t* o = inputRow.data();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), kv.num_rows(),
            [=] __device__(int64_t i) { o[i] = static_cast<int32_t>(r[q[i]]); });
    }
    cudf::column_view rowView(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(inputRow.size()),
        inputRow.data(), nullptr, 0);
    auto out = cudf::gather(view, rowView)->release();
    out.push_back(std::move(keptDst->release()[0]));
    out.push_back(cudf::cast(kv.column(res.hops), cudf::data_type{cudf::type_id::INT64}));
    if (!spec_.arrivalColumn.empty()) {
        out.push_back(timeValues(kv.column(res.arrival), spec_.timeType));
    }
    if (!spec_.departureColumn.empty()) {
        out.push_back(timeValues(kv.column(res.departure), spec_.timeType));
    }
    if (!spec_.travelColumn.empty()) {
        out.push_back(std::make_unique<cudf::column>(kv.column(res.travel)));
    }
    if (!spec_.costColumn.empty()) {
        out.push_back(std::make_unique<cudf::column>(kv.column(res.cost)));
    }
    if (!spec_.nodesColumn.empty()) {
        out.push_back(intermediateNodes(kv.column(res.nodes), p, g));
        out.push_back(std::make_unique<cudf::column>(kv.column(res.rels)));
    }
    gpu::stream().sync();
    return out;
}

} // namespace

std::optional<Chunk> TemporalExtend::nextImpl(processor::ExecContext& ctx) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    Chunk in = drainChild(0, ctx);
    auto cols = runTemporalExtend(spec_, in, ctx);
    if (!cols) {
        return std::nullopt;
    }
    return output(std::make_unique<cudf::table>(std::move(*cols)));
}

} // namespace creekdb::temporal
