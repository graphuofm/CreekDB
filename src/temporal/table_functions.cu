#include "temporal/table_functions.h"

#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <cudf/types.hpp>

#include "temporal/detail/device.cuh"
#include "temporal/queries.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;

namespace {

template<typename T>
std::unique_ptr<cudf::column> take(rmm::device_uvector<T>& v, cudf::type_id type) {
    const auto n = static_cast<cudf::size_type>(v.size());
    auto moved = std::move(v);
    v = deviceVector<T>(0);
    return std::make_unique<cudf::column>(cudf::data_type{type}, n, moved.release(),
        rmm::device_buffer{}, 0);
}

// Picks frontier columns into a table. Each spec is (column, output name).
struct Pick {
    Col col;
    const char* name;
};

TableResult toResult(Frontier f, const std::vector<Pick>& picks, ExecStats stats) {
    TableResult r;
    const int64_t n = f.size();
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (auto& p : picks) {
        switch (p.col) {
        case Col::Q:
            cols.push_back(take(f.q, cudf::type_id::INT32));
            break;
        case Col::V:
            cols.push_back(take(f.v, cudf::type_id::INT32));
            break;
        case Col::TAU:
            cols.push_back(take(f.tau, cudf::type_id::INT64));
            break;
        case Col::HOP:
            cols.push_back(take(f.hop, cudf::type_id::INT32));
            break;
        case Col::E:
            cols.push_back(take(f.e, cudf::type_id::INT64));
            break;
        case Col::A:
            cols.push_back(take(f.a, cudf::type_id::INT64));
            break;
        case Col::PV:
            cols.push_back(take(f.pv, cudf::type_id::INT32));
            break;
        case Col::PTAU:
            cols.push_back(take(f.ptau, cudf::type_id::INT64));
            break;
        default: {
            const int s = static_cast<int>(p.col) - static_cast<int>(Col::SLOT0);
            // p2 (b) and p3 (c) are vertices.
            if (s == 1 || s == 2) {
                auto narrow = deviceVector<int32_t>(n);
                thrust::transform(policy(), f.slot[s].begin(), f.slot[s].end(), narrow.begin(),
                    [] __device__(int64_t x) { return static_cast<int32_t>(x); });
                cols.push_back(take(narrow, cudf::type_id::INT32));
            } else {
                cols.push_back(take(f.slot[s], cudf::type_id::INT64));
            }
        }
        }
        r.names.push_back(p.name);
    }
    r.table = std::make_unique<cudf::table>(std::move(cols));
    r.saturated = stats.saturated;
    r.stats = std::move(stats);
    return r;
}

TableResult run(const Plan& plan, const TemporalGraph& g, const DeviceSeeds& seeds,
    const ExecOptions& exec, const std::vector<Pick>& picks) {
    ExecStats stats;
    Frontier f = execute(plan, g, seeds, exec, &stats);
    return toResult(std::move(f), picks, std::move(stats));
}

const std::vector<Pick> ARRIVAL{{Col::Q, "q"}, {Col::V, "node"}, {Col::TAU, "arrival"},
    {Col::HOP, "hops"}};

} // namespace

TableResult tKHop(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t k, PathOptions o) {
    const Plan plan = planKHop(o.rule, o.dir, k, o.strict);
    if (fusedApplies(g, seeds, o)) {
        requireLegal(plan, seeds.schema()); // parameter completeness (PL-T6), as for the plan it stands for
        return tReachFused(g, seeds, o, k);
    }
    return run(plan, g, seeds, o.exec, ARRIVAL);
}

TableResult tReach(const TemporalGraph& g, const DeviceSeeds& seeds, PathOptions o) {
    if (fusedApplies(g, seeds, o)) {
        // Parameter completeness (PL-T6) as for the plan it stands for.
        requireLegal(planReach(o.rule, o.dir, o.strict), seeds.schema());
        return tReachFused(g, seeds, o);
    }
    const Plan p = isMonotoneRule(o.rule) ? planReach(o.rule, o.dir, o.strict) :
                                            planReachWait(o.rule, o.dir, o.strict);
    return run(p, g, seeds, o.exec, ARRIVAL);
}

TableResult tReachWait(const TemporalGraph& g, const DeviceSeeds& seeds, PathDirection dir,
    bool strict, ExecOptions exec) {
    return run(planReachWait(TimeRule::WAIT, dir, strict), g, seeds, exec, ARRIVAL);
}

TableResult tCycle(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t k, bool strict,
    ExecOptions exec) {
    const Plan plan = planCycle(k, strict);
    if (fusedApplies(g, seeds, PathOptions{TimeRule::DEADLINE, PathDirection::OUT, strict, exec})) {
        requireLegal(plan, seeds.schema());
        return tCycleFused(g, seeds, k, strict);
    }
    return run(plan, g, seeds, exec, {{Col::Q, "q"}, {Col::TAU, "return_time"}, {Col::HOP, "hops"}});
}

TableResult tSampleRecent(const TemporalGraph& g, const DeviceSeeds& seeds,
    const std::vector<int32_t>& fanouts, PathDirection dir, Policy policy, bool strict,
    double lambda, bool closedForm, TimeRule rule) {
    Plan p = planSampleRecent(fanouts, dir, rule, strict, policy);
    for (auto& op : std::get<LayeredOp>(p.ops[0].node).body) {
        if (auto* s = std::get_if<SampleOp>(&op.node)) {
            s->lambda = lambda;
            s->closedForm = closedForm;
        }
    }
    return run(p, g, seeds, {},
        {{Col::Q, "q"}, {Col::HOP, "layer"}, {Col::PV, "node"}, {Col::PTAU, "tau"},
            {Col::V, "nbr"}, {Col::TAU, "t"}, {Col::E, "rel"}});
}

TableResult tWalk(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t length, TimeRule rule,
    PathDirection dir, bool strict) {
    return run(planWalk(length, rule, dir, strict), g, seeds, {},
        {{Col::Q, "q"}, {Col::HOP, "step"}, {Col::V, "node"}, {Col::TAU, "t"}, {Col::E, "rel"}});
}

TableResult tReachSeries(const TemporalGraph& g, int32_t v, const std::vector<int64_t>& times,
    int64_t window, PathDirection dir, bool strict, bool share) {
    const Plan plan = planReachSeries(dir, strict);
    if (share && mergedExpansionLegal(plan).empty()) { // PL-T13
        return tReachSeriesMerged(g, v, times, window, dir, strict);
    }
    auto seeds = uploadSeeds(seriesSeeds(v, times, window), g.numVertices());
    return run(plan, g, seeds, ExecOptions{}, {{Col::Q, "q"}, {Col::A, "count"}});
}

TableResult tCountPaths(const TemporalGraph& g, const DeviceSeeds& seeds, int32_t k,
    PathOptions o) {
    return run(planCountPaths(o.rule, o.dir, k, o.strict), g, seeds, o.exec,
        {{Col::Q, "q"}, {Col::V, "node"}, {Col::A, "count"}});
}

TableResult tTriangles(const TemporalGraph& g, const DeviceSeeds& seeds) {
    return run(planTriangles(), g, seeds, {},
        {{Col::Q, "q"}, {Col::SLOT1, "b"}, {Col::SLOT2, "c"}, {Col::SLOT0, "t1"},
            {Col::SLOT3, "t2"}, {Col::TAU, "t3"}, {Col::SLOT4, "e1"}, {Col::SLOT5, "e2"},
            {Col::E, "e3"}});
}

TableResult tAsOf(const TemporalGraph& g, const DeviceSeeds& seeds, PathDirection dir) {
    return run(planAsOf(dir), g, seeds, {},
        {{Col::Q, "q"}, {Col::V, "nbr"}, {Col::TAU, "t"}, {Col::E, "rel"}});
}

std::unique_ptr<cudf::column> temporalReachable(const TemporalGraph& g, const DeviceSeeds& seeds,
    PathDirection dir, bool strict) {
    Plan p = planReach(TimeRule::DEADLINE, dir, strict);
    p.ops.push_back(select({cmp(Operand::row(Col::V), CmpOp::EQ, Operand::query("target"))}));
    auto out = deviceVector<bool>(seeds.numQueries);
    thrust::fill(policy(), out.begin(), out.end(), false);
    bool* o = out.data();
    const PathOptions fused{TimeRule::DEADLINE, dir, strict, {}};
    if (fusedApplies(g, seeds, fused)) { // TM-14
        requireLegal(p, seeds.schema());
        auto r = tReachFused(g, seeds, fused);
        const int64_t* target = seeds.param("target");
        const auto rows = r.table->view();
        const int32_t* q = rows.column(0).data<int32_t>();
        const int32_t* v = rows.column(1).data<int32_t>();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), rows.num_rows(),
            [o, q, v, target] __device__(int64_t i) {
                if (v[i] == target[q[i]]) {
                    o[q[i]] = true;
                }
            });
        gpu::stream().sync();
    } else {
        Frontier f = execute(p, g, seeds);
        const int32_t* q = f.q.data();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), f.size(),
            [o, q] __device__(int64_t i) { o[q[i]] = true; });
        gpu::stream().sync();
    }
    const auto n = static_cast<cudf::size_type>(out.size());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, n, out.release(),
        rmm::device_buffer{}, 0);
}

} // namespace creekdb::temporal
