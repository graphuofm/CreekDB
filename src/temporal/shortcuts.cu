#include "temporal/shortcuts.h"
#include "processor/exec_context.h"

#include <algorithm>
#include <random>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/search.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/logical.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>

#include "common/gpu.h"
#include "common/issue_ledger.h"
#include "creekdb/exception.h"
#include "temporal/table_functions.h"
#include "temporal/time_rule.h"

namespace creekdb::temporal {

namespace {

auto policy() {
    return rmm::exec_policy(cudf::get_default_stream());
}

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

template<typename T>
rmm::device_uvector<T> devVector(size_t n) {
    return rmm::device_uvector<T>(n, cudf::get_default_stream(), mr());
}

// A column view of a device array.
template<typename T>
cudf::column_view viewOf(const T* data, int64_t n, cudf::type_id id) {
    return cudf::column_view(cudf::data_type{id}, static_cast<cudf::size_type>(n), data, nullptr, 0);
}

std::unique_ptr<cudf::column> columnOf(const std::vector<int64_t>& host) {
    auto col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
        static_cast<cudf::size_type>(host.size()), cudf::mask_state::UNALLOCATED, gpu::stream(), mr());
    if (!host.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(col->mutable_view().data<int64_t>(), host.data(), host.size() * sizeof(int64_t),
            cudaMemcpyHostToDevice, gpu::stream().get()));
        gpu::stream().sync();
    }
    return col;
}

// (u, w, dep, arr) sorted by (u, w, dep): one row per (u, w, dep), the smallest arr, and only rows no
// later departure of the same (u, w) matches or beats.
std::unique_ptr<cudf::table> compress(cudf::table_view rows) {
    if (rows.num_rows() == 0) {
        return std::make_unique<cudf::table>(rows, gpu::stream(), mr());
    }
    auto sorted = cudf::sort(rows, {}, {}, gpu::stream(), mr());
    auto first = cudf::stable_distinct(sorted->view(), {0, 1, 2}, cudf::duplicate_keep_option::KEEP_FIRST,
        cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
    auto v = first->view();
    const int64_t n = v.num_rows();
    const int32_t* u = v.column(0).data<int32_t>();
    const int32_t* w = v.column(1).data<int32_t>();
    const int64_t* arr = v.column(3).data<int64_t>();
    // Group starts, then each group scanned from its last departure.
    auto isStart = devVector<uint8_t>(static_cast<size_t>(n));
    uint8_t* starts = isStart.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        starts[i] = i == 0 || u[i] != u[i - 1] || w[i] != w[i - 1];
    });
    auto keepMask = cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8}, static_cast<cudf::size_type>(n),
        cudf::mask_state::UNALLOCATED, gpu::stream(), mr());
    auto* keep = keepMask->mutable_view().data<bool>();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        if (starts[i] == 0) {
            return;
        }
        int64_t end = i + 1;
        while (end < n && starts[end] == 0) {
            end++;
        }
        int64_t best = INT64_MAX;
        for (int64_t k = end - 1; k >= i; k--) {
            keep[k] = arr[k] < best;
            if (arr[k] < best) {
                best = arr[k];
            }
        }
    });
    gpu::stream().sync();
    return cudf::apply_boolean_mask(v, keepMask->view(), gpu::stream(), mr());
}

std::map<int32_t, int64_t> hubsOf(const std::vector<int64_t>& rowPtr, int64_t minDegree) {
    std::map<int32_t, int64_t> hubs;
    for (size_t v = 0; v + 1 < rowPtr.size(); v++) {
        auto degree = rowPtr[v + 1] - rowPtr[v];
        if (degree >= minDegree && degree > 0) {
            hubs[static_cast<int32_t>(v)] = degree;
        }
    }
    return hubs;
}

// The rows of departures (positions of out-edges of hubs in `graph`), through the T_REACH plan.
std::unique_ptr<cudf::table> reachFromDepartures(const TemporalGraph& graph, const std::vector<int32_t>& hubs,
    const std::vector<int64_t>& positions) {
    std::vector<std::unique_ptr<cudf::table>> parts;
    const size_t batch = 4096;
    const auto csr = graph.out.view();
    auto positionColumn = columnOf(positions);
    auto timesT = positions.empty()
                      ? std::unique_ptr<cudf::table>()
                      : cudf::gather(cudf::table_view({viewOf(csr.ts, csr.numEdges, cudf::type_id::INT64)}),
                            positionColumn->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    std::vector<int64_t> times(positions.size());
    if (!positions.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(times.data(), timesT->view().column(0).data<int64_t>(), times.size() * sizeof(int64_t),
            cudaMemcpyDeviceToHost, gpu::stream().get()));
        gpu::stream().sync();
    }
    for (size_t at = 0; at < positions.size(); at += batch) {
        const size_t end = std::min(at + batch, positions.size());
        SeedTable table;
        std::vector<int64_t> us, deps;
        for (size_t i = at; i < end; i++) {
            table.add(hubs[i], times[i] - 1);
            us.push_back(hubs[i]);
            deps.push_back(times[i]);
        }
        auto seeds = uploadSeeds(table, graph.numVertices());
        auto reached = tReach(graph, seeds);
        auto v = reached.table->view();
        // q -> (u, dep); keep u, w, dep, arr.
        auto uColumn = columnOf(us);
        auto depColumn = columnOf(deps);
        auto byQ = cudf::gather(cudf::table_view({uColumn->view(), depColumn->view()}), v.column(0),
            cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
        auto uNarrow = cudf::cast(byQ->view().column(0), cudf::data_type{cudf::type_id::INT32}, gpu::stream(), mr());
        std::vector<cudf::column_view> cols{uNarrow->view(), v.column(1), byQ->view().column(1), v.column(2)};
        parts.push_back(std::make_unique<cudf::table>(cudf::table_view(cols), gpu::stream(), mr()));
    }
    if (parts.empty()) {
        std::vector<std::unique_ptr<cudf::column>> empty;
        for (auto id : {cudf::type_id::INT32, cudf::type_id::INT32, cudf::type_id::INT64, cudf::type_id::INT64}) {
            empty.push_back(cudf::make_empty_column(id));
        }
        return std::make_unique<cudf::table>(std::move(empty));
    }
    if (parts.size() == 1) {
        return std::move(parts[0]);
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    return cudf::concatenate(views, gpu::stream(), mr());
}

int64_t maxTime(const TemporalGraph& graph) {
    const auto csr = graph.out.view();
    if (csr.numEdges == 0) {
        return INT64_MIN;
    }
    const int64_t* ts = csr.ts;
    return thrust::reduce(policy(), ts, ts + csr.numEdges, INT64_MIN,
        [] __device__(int64_t a, int64_t b) -> int64_t { return a > b ? a : b; });
}

} // namespace

namespace {

struct GroupIndex {
    rmm::device_uvector<int64_t> vertexGroups, groupRows;
    rmm::device_uvector<int32_t> groupTargets;
};

// Groups (u, w) of rows sorted by (u, w, dep): where each starts, and each vertex's first group.
GroupIndex buildGroupIndex(const cudf::table& rows, int32_t numV) {
    GroupIndex out{devVector<int64_t>(static_cast<size_t>(numV) + 1), devVector<int64_t>(1), devVector<int32_t>(0)};
    const int64_t n = rows.num_rows();
    auto v = rows.view();
    const int32_t* u = v.column(0).data<int32_t>();
    const int32_t* w = v.column(1).data<int32_t>();
    auto startFlags = devVector<int64_t>(static_cast<size_t>(n));
    int64_t* flags = startFlags.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        flags[i] = i == 0 || u[i] != u[i - 1] || w[i] != w[i - 1] ? 1 : 0;
    });
    const int64_t groups = thrust::reduce(policy(), flags, flags + n, int64_t{0});
    out.groupRows = devVector<int64_t>(static_cast<size_t>(groups) + 1);
    out.groupTargets = devVector<int32_t>(static_cast<size_t>(groups));
    auto index = devVector<int64_t>(static_cast<size_t>(n));
    thrust::exclusive_scan(policy(), flags, flags + n, index.begin(), int64_t{0});
    int64_t* gr = out.groupRows.data();
    int32_t* gt = out.groupTargets.data();
    const int64_t* idx = index.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        if (flags[i] != 0) {
            gr[idx[i]] = i;
            gt[idx[i]] = w[i];
        }
    });
    thrust::fill_n(policy(), gr + groups, 1, n);
    int64_t* vg = out.vertexGroups.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), numV + 1, [=] __device__(int32_t x) {
        int64_t lo = 0, hi = groups;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (u[gr[mid]] < x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        vg[x] = lo;
    });
    gpu::stream().sync();
    return out;
}

} // namespace

ShortcutTable::ShortcutTable(ShortcutConfig config, std::unique_ptr<cudf::table> rows, int32_t numVertices,
    std::map<int32_t, int64_t> hubDegrees, int64_t watermark)
    : config_(config), rows_(std::move(rows)), numVertices_(numVertices), hubDegrees_(std::move(hubDegrees)),
      watermark_(watermark), vertexGroups_(devVector<int64_t>(1)), groupRows_(devVector<int64_t>(1)),
      groupTargets_(devVector<int32_t>(0)) {
    auto index = buildGroupIndex(*rows_, numVertices_);
    vertexGroups_ = std::move(index.vertexGroups);
    groupRows_ = std::move(index.groupRows);
    groupTargets_ = std::move(index.groupTargets);
}

std::shared_ptr<const ShortcutTable> buildShortcuts(const TemporalGraph& graph, ShortcutConfig config) {
    ledger::cpuFallback("temporal shortcuts", "hubs and departures are listed from the offsets on the host");
    auto rowPtr = graph.out.hostRowPtr();
    if (config.stride <= 0) { // G-7: whatever the caller built the config from
        throw RuntimeException("Temporal shortcuts need a positive stride.");
    }
    auto hubs = hubsOf(rowPtr, config.minDegree);
    std::vector<int32_t> seedHubs;
    std::vector<int64_t> positions;
    for (auto& [u, degree] : hubs) {
        for (int64_t k = 0; k < degree; k += config.stride) {
            seedHubs.push_back(u);
            positions.push_back(rowPtr[static_cast<size_t>(u)] + k);
        }
    }
    auto rows = reachFromDepartures(graph, seedHubs, positions);
    return std::make_shared<ShortcutTable>(config, compress(rows->view()), graph.numVertices(), std::move(hubs), maxTime(graph));
}

std::shared_ptr<const ShortcutTable> extendShortcuts(const ShortcutTable& old, const TemporalGraph& graph,
    const cudf::column_view& src, const cudf::column_view& dst, const cudf::column_view& ts) {
    auto config = old.config();
    ledger::cpuFallback("temporal shortcuts", "hubs and departures are listed from the offsets on the host");
    if (config.stride <= 0) {
        throw RuntimeException("Temporal shortcuts need a positive stride.");
    }
    auto rowPtr = graph.out.hostRowPtr();
    auto hubs = hubsOf(rowPtr, config.minDegree);
    // New departures: hubs that were not hubs yet, and the ranks an old hub's new edges added.
    std::vector<int32_t> seedHubs;
    std::vector<int64_t> positions;
    for (auto& [u, degree] : hubs) {
        int64_t from = 0;
        if (auto it = old.hubDegrees().find(u); it != old.hubDegrees().end()) {
            from = (it->second + config.stride - 1) / config.stride * config.stride;
        }
        for (int64_t k = from; k < degree; k += config.stride) {
            seedHubs.push_back(u);
            positions.push_back(rowPtr[static_cast<size_t>(u)] + k);
        }
    }
    auto fresh = reachFromDepartures(graph, seedHubs, positions);
    // Old departures: paths through a new event only. New events go after every old arrival, so a
    // frontier of rows meets the events of its w.
    auto sortedEvents = cudf::sort(cudf::table_view({src, dst, ts}), {}, {}, gpu::stream(), mr());
    auto ev = sortedEvents->view();
    std::vector<std::unique_ptr<cudf::table>> found;
    std::unique_ptr<cudf::table> frontier = std::make_unique<cudf::table>(old.rows().view(), gpu::stream(), mr());
    // The best known so far per (u, w, dep), for the improvement test.
    std::unique_ptr<cudf::table> current = std::make_unique<cudf::table>(old.rows().view(), gpu::stream(), mr());
    while (frontier->num_rows() > 0 && ev.num_rows() > 0) {
        processor::checkStatement(); // G-5
        auto f = frontier->view();
        auto lb = cudf::lower_bound(cudf::table_view({ev.column(0)}), cudf::table_view({f.column(1)}),
            {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
        auto ub = cudf::upper_bound(cudf::table_view({ev.column(0)}), cudf::table_view({f.column(1)}),
            {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
        auto counts = cudf::binary_operation(ub->view(), lb->view(), cudf::binary_operator::SUB,
            cudf::data_type{cudf::type_id::INT32}, gpu::stream(), mr());
        auto repeated = cudf::repeat(cudf::table_view({f.column(0), f.column(2), f.column(3), lb->view()}), counts->view(),
            gpu::stream(), mr());
        const int64_t m = repeated->num_rows();
        if (m == 0) {
            break;
        }
        // Position of each repeated row among the events of its w: rows of one frontier row are consecutive.
        auto r = repeated->view();
        auto rowOf = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(m),
            cudf::mask_state::UNALLOCATED, gpu::stream(), mr());
        auto* positionsOut = rowOf->mutable_view().data<int64_t>();
        // Count which copy this is by running over the input frontier's counts.
        auto wide = cudf::cast(counts->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
        auto startOf = devVector<int64_t>(static_cast<size_t>(f.num_rows()));
        {
            const int64_t* c = wide->view().data<int64_t>();
            thrust::exclusive_scan(policy(), c, c + f.num_rows(), startOf.begin(), int64_t{0});
            const int64_t* so = startOf.data();
            const int32_t* lowest = lb->view().data<int32_t>();
            thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), f.num_rows(), [=] __device__(int64_t i) {
                for (int64_t k = 0; k < c[i]; k++) {
                    positionsOut[so[i] + k] = static_cast<int64_t>(lowest[i]) + k;
                }
            });
        }
        auto events = cudf::gather(ev, rowOf->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
        // Strictly after the arrival.
        auto later = cudf::binary_operation(r.column(2), events->view().column(2), cudf::binary_operator::LESS,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
        auto cand = cudf::apply_boolean_mask(
            cudf::table_view({r.column(0), events->view().column(1), r.column(1), events->view().column(2)}), later->view(),
            gpu::stream(), mr());
        if (cand->num_rows() == 0) {
            break;
        }
        // Against what is known: only new or better rows go on. Old rows sort first on a tie.
        cudf::numeric_scalar<int8_t> oldFlag(0, true, gpu::stream(), mr());
        cudf::numeric_scalar<int8_t> newFlag(1, true, gpu::stream(), mr());
        auto oldCol = cudf::make_column_from_scalar(oldFlag, current->num_rows(), gpu::stream(), mr());
        auto newCol = cudf::make_column_from_scalar(newFlag, cand->num_rows(), gpu::stream(), mr());
        auto cv = current->view();
        auto dv = cand->view();
        auto both = cudf::concatenate(std::vector<cudf::table_view>{
                                          cudf::table_view({cv.column(0), cv.column(1), cv.column(2), cv.column(3), oldCol->view()}),
                                          cudf::table_view({dv.column(0), dv.column(1), dv.column(2), dv.column(3), newCol->view()})},
            gpu::stream(), mr());
        auto ordered = cudf::sort(both->view(), {}, {}, gpu::stream(), mr());
        auto unique = cudf::stable_distinct(ordered->view(), {0, 1, 2}, cudf::duplicate_keep_option::KEEP_FIRST,
            cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
        auto u = unique->view();
        auto isNew = cudf::binary_operation(u.column(4), newFlag, cudf::binary_operator::EQUAL,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
        auto nextFrontier = cudf::apply_boolean_mask(u.select(std::vector<int>{0, 1, 2, 3}), isNew->view(), gpu::stream(), mr());
        current = std::make_unique<cudf::table>(u.select(std::vector<int>{0, 1, 2, 3}), gpu::stream(), mr());
        frontier = std::move(nextFrontier);
    }
    auto all = cudf::concatenate(std::vector<cudf::table_view>{current->view(), fresh->view()}, gpu::stream(), mr());
    return std::make_shared<ShortcutTable>(config, compress(all->view()), graph.numVertices(), std::move(hubs), maxTime(graph));
}

EarliestResult tEarliest(const TemporalGraph& graph, const DeviceSeeds& seeds, const ShortcutTable* shortcuts) {
    EarliestResult result;
    const auto csr = graph.out.view();
    const int64_t numV = csr.numVertices;
    const int64_t numQ = seeds.numQueries;
    // The dense state of one group of queries stays bounded.
    const int64_t perChunk = std::max<int64_t>(1, std::min<int64_t>(numQ, (int64_t{1} << 25) / std::max<int64_t>(numV, 1)));
    std::vector<std::unique_ptr<cudf::table>> parts;
    const int32_t* seedV = seeds.v.data();
    const int64_t* seedTau = seeds.tau.data();
    const int64_t* vertexGroups = shortcuts ? shortcuts->vertexGroups() : nullptr;
    const int64_t* groupRows = shortcuts ? shortcuts->groupRows() : nullptr;
    const int32_t* groupTargets = shortcuts ? shortcuts->groupTargets() : nullptr;
    const int64_t* scDep = shortcuts ? shortcuts->rows().view().column(2).data<int64_t>() : nullptr;
    const int64_t* scArr = shortcuts ? shortcuts->rows().view().column(3).data<int64_t>() : nullptr;
    for (int64_t q0 = 0; q0 < numQ; q0 += perChunk) {
        const int64_t qn = std::min(perChunk, numQ - q0);
        const int64_t cells = qn * numV;
        auto bestV = devVector<int64_t>(static_cast<size_t>(cells));
        auto changedV = devVector<uint8_t>(static_cast<size_t>(cells));
        int64_t* best = bestV.data();
        uint8_t* changed = changedV.data();
        thrust::fill_n(policy(), best, cells, INT64_MAX);
        thrust::fill_n(policy(), changed, cells, uint8_t{0});
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), qn, [=] __device__(int64_t i) {
            const int64_t c = i * numV + seedV[q0 + i];
            best[c] = seedTau[q0 + i];
            changed[c] = 1;
        });
        int64_t rounds = 0, relaxations = 0;
        while (true) {
            processor::checkStatement(); // G-5
            // This round's frontier: cells that improved, with the arrival they start from.
            auto positions = devVector<int64_t>(static_cast<size_t>(cells));
            auto* endPositions = thrust::copy_if(policy(), thrust::counting_iterator<int64_t>(0),
                thrust::counting_iterator<int64_t>(cells), positions.data(), [=] __device__(int64_t c) -> bool { return changed[c] != 0; });
            const int64_t n = endPositions - positions.data();
            if (n == 0) {
                break;
            }
            rounds++;
            auto tausV = devVector<int64_t>(static_cast<size_t>(n));
            int64_t* taus = tausV.data();
            const int64_t* pos = positions.data();
            thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
                taus[i] = best[pos[i]];
                changed[pos[i]] = 0;
            });
            auto work = devVector<int64_t>(static_cast<size_t>(n));
            int64_t* workOut = work.data();
            thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
                const int64_t q = pos[i] / numV;
                const int32_t v = static_cast<int32_t>(pos[i] % numV);
                const int64_t base = q * numV;
                auto relax = [&](int32_t to, int64_t t) {
                    auto* cell = reinterpret_cast<long long*>(best + base + to);
                    const long long before = atomicMin(cell, static_cast<long long>(t));
                    if (before > t) {
                        changed[base + to] = 1;
                    }
                };
                int64_t lo, hi;
                csr.range(v, timeRuleWindow(TimeRule::FWD, true, 0, taus[i]), lo, hi);
                for (int64_t p = lo; p < hi; p++) {
                    relax(csr.nbr[p], csr.ts[p]);
                }
                int64_t done = hi - lo;
                if (vertexGroups != nullptr) {
                    for (int64_t g = vertexGroups[v]; g < vertexGroups[v + 1]; g++) {
                        const int32_t w = groupTargets[g];
                        done++;
                        if (w == v) {
                            continue;
                        }
                        // The first departure after the arrival: the earliest arrival at w from here.
                        int64_t a = groupRows[g], b = groupRows[g + 1];
                        while (a < b) {
                            const int64_t mid = a + (b - a) / 2;
                            if (scDep[mid] > taus[i]) {
                                b = mid;
                            } else {
                                a = mid + 1;
                            }
                        }
                        if (a < groupRows[g + 1]) {
                            relax(w, scArr[a]);
                        }
                    }
                }
                workOut[i] = done;
            });
            relaxations += thrust::reduce(policy(), workOut, workOut + n, int64_t{0});
        }
        result.rounds = std::max(result.rounds, rounds);
        result.relaxations += relaxations;
        // Reached cells -> rows.
        auto cellsOut = devVector<int64_t>(static_cast<size_t>(cells));
        auto* endCells = thrust::copy_if(policy(), thrust::counting_iterator<int64_t>(0), thrust::counting_iterator<int64_t>(cells),
            cellsOut.data(), [=] __device__(int64_t c) -> bool { return best[c] != INT64_MAX; });
        const int64_t m = endCells - cellsOut.data();
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(m),
            cudf::mask_state::UNALLOCATED, gpu::stream(), mr()));
        cols.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(m),
            cudf::mask_state::UNALLOCATED, gpu::stream(), mr()));
        cols.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(m),
            cudf::mask_state::UNALLOCATED, gpu::stream(), mr()));
        auto* qo = cols[0]->mutable_view().data<int32_t>();
        auto* vo = cols[1]->mutable_view().data<int32_t>();
        auto* ao = cols[2]->mutable_view().data<int64_t>();
        const int64_t* co = cellsOut.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), m, [=] __device__(int64_t i) {
            qo[i] = static_cast<int32_t>(q0 + co[i] / numV);
            vo[i] = static_cast<int32_t>(co[i] % numV);
            ao[i] = best[co[i]];
        });
        gpu::stream().sync();
        parts.push_back(std::make_unique<cudf::table>(std::move(cols)));
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    std::unique_ptr<cudf::table> all;
    if (views.empty()) {
        std::vector<std::unique_ptr<cudf::column>> empty;
        empty.push_back(cudf::make_empty_column(cudf::type_id::INT32));
        empty.push_back(cudf::make_empty_column(cudf::type_id::INT32));
        empty.push_back(cudf::make_empty_column(cudf::type_id::INT64));
        all = std::make_unique<cudf::table>(std::move(empty));
    } else if (views.size() == 1) {
        all = std::move(parts[0]);
    } else {
        all = cudf::concatenate(views, gpu::stream(), mr());
    }
    cudf::numeric_scalar<int64_t> rounds(result.rounds, true, gpu::stream(), mr());
    cudf::numeric_scalar<int64_t> relax(result.relaxations, true, gpu::stream(), mr());
    auto columns = all->release();
    auto n = columns[0]->size();
    columns.push_back(cudf::make_column_from_scalar(rounds, n, gpu::stream(), mr()));
    columns.push_back(cudf::make_column_from_scalar(relax, n, gpu::stream(), mr()));
    result.table = std::make_unique<cudf::table>(std::move(columns));
    return result;
}

EarliestResult tTimeExpandedReach(const TemporalGraph& graph, const DeviceSeeds& seeds) {
    EarliestResult result;
    const auto csr = graph.out.view();
    const int64_t numV = csr.numVertices;
    const int64_t numE = csr.numEdges;
    const int64_t numQ = seeds.numQueries;
    // The static graph: departure i -> i + 1 of its vertex (wait), -> the first departure at the
    // other end strictly after it (transit).
    auto waitV = devVector<int64_t>(static_cast<size_t>(numE));
    auto transitV = devVector<int64_t>(static_cast<size_t>(numE));
    auto ownerV = devVector<int32_t>(static_cast<size_t>(numE));
    int64_t* wait = waitV.data();
    int64_t* transit = transitV.data();
    int32_t* owner = ownerV.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), csr.numVertices, [=] __device__(int32_t v) {
        for (int64_t p = csr.rowPtr[v]; p < csr.rowPtr[v + 1]; p++) {
            owner[p] = v;
            wait[p] = p + 1 < csr.rowPtr[v + 1] ? p + 1 : -1;
        }
    });
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), numE, [=] __device__(int64_t p) {
        int64_t lo, hi;
        csr.range(csr.nbr[p], timeRuleWindow(TimeRule::FWD, true, 0, csr.ts[p]), lo, hi);
        transit[p] = lo < hi ? lo : -1;
    });
    const int32_t* seedV = seeds.v.data();
    const int64_t* seedTau = seeds.tau.data();
    const int64_t perChunk = std::max<int64_t>(1, std::min<int64_t>(numQ, (int64_t{1} << 26) / std::max<int64_t>(numE + numV, 1)));
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (int64_t q0 = 0; q0 < numQ; q0 += perChunk) {
        const int64_t qn = std::min(perChunk, numQ - q0);
        const int64_t cells = qn * numE;
        auto reachedV = devVector<uint8_t>(static_cast<size_t>(std::max<int64_t>(cells, 1)));
        auto nextV = devVector<uint8_t>(static_cast<size_t>(std::max<int64_t>(cells, 1)));
        uint8_t* reached = reachedV.data();
        uint8_t* next = nextV.data();
        thrust::fill_n(policy(), reached, cells, uint8_t{0});
        thrust::fill_n(policy(), next, cells, uint8_t{0});
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), qn, [=] __device__(int64_t i) {
            int64_t lo, hi;
            csr.range(seedV[q0 + i], timeRuleWindow(TimeRule::FWD, true, 0, seedTau[q0 + i]), lo, hi);
            if (lo < hi) {
                next[i * numE + lo] = 1;
            }
        });
        int64_t rounds = 0, relaxations = 0;
        while (cells > 0) {
            auto positions = devVector<int64_t>(static_cast<size_t>(cells));
            auto* endPositions = thrust::copy_if(policy(), thrust::counting_iterator<int64_t>(0),
                thrust::counting_iterator<int64_t>(cells), positions.data(),
                [=] __device__(int64_t c) -> bool { return next[c] != 0 && reached[c] == 0; });
            const int64_t n = endPositions - positions.data();
            if (n == 0) {
                break;
            }
            rounds++;
            relaxations += 2 * n;
            const int64_t* pos = positions.data();
            thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
                reached[pos[i]] = 1;
                next[pos[i]] = 0;
            });
            thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
                const int64_t base = pos[i] / numE * numE;
                const int64_t p = pos[i] - base;
                if (wait[p] >= 0) {
                    next[base + wait[p]] = 1;
                }
                if (transit[p] >= 0) {
                    next[base + transit[p]] = 1;
                }
            });
        }
        result.rounds = std::max(result.rounds, rounds);
        result.relaxations += relaxations;
        // Arrival at a vertex: the earliest reached departure into it; a seed arrives at its own time.
        auto bestV = devVector<int64_t>(static_cast<size_t>(qn * numV));
        int64_t* best = bestV.data();
        thrust::fill_n(policy(), best, qn * numV, INT64_MAX);
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), cells, [=] __device__(int64_t c) {
            if (reached[c] != 0) {
                const int64_t p = c % numE;
                auto* cell = reinterpret_cast<long long*>(best + (c / numE) * numV + csr.nbr[p]);
                atomicMin(cell, static_cast<long long>(csr.ts[p]));
            }
        });
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), qn, [=] __device__(int64_t i) {
            best[i * numV + seedV[q0 + i]] = seedTau[q0 + i];
        });
        auto cellsOut = devVector<int64_t>(static_cast<size_t>(qn * numV));
        auto* endCells = thrust::copy_if(policy(), thrust::counting_iterator<int64_t>(0),
            thrust::counting_iterator<int64_t>(qn * numV), cellsOut.data(), [=] __device__(int64_t c) -> bool { return best[c] != INT64_MAX; });
        const int64_t m = endCells - cellsOut.data();
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(m),
            cudf::mask_state::UNALLOCATED, gpu::stream(), mr()));
        cols.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(m),
            cudf::mask_state::UNALLOCATED, gpu::stream(), mr()));
        cols.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(m),
            cudf::mask_state::UNALLOCATED, gpu::stream(), mr()));
        auto* qo = cols[0]->mutable_view().data<int32_t>();
        auto* vo = cols[1]->mutable_view().data<int32_t>();
        auto* ao = cols[2]->mutable_view().data<int64_t>();
        const int64_t* co = cellsOut.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), m, [=] __device__(int64_t i) {
            qo[i] = static_cast<int32_t>(q0 + co[i] / numV);
            vo[i] = static_cast<int32_t>(co[i] % numV);
            ao[i] = best[co[i]];
        });
        gpu::stream().sync();
        parts.push_back(std::make_unique<cudf::table>(std::move(cols)));
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    std::unique_ptr<cudf::table> all;
    if (views.empty()) {
        std::vector<std::unique_ptr<cudf::column>> empty;
        empty.push_back(cudf::make_empty_column(cudf::type_id::INT32));
        empty.push_back(cudf::make_empty_column(cudf::type_id::INT32));
        empty.push_back(cudf::make_empty_column(cudf::type_id::INT64));
        all = std::make_unique<cudf::table>(std::move(empty));
    } else if (views.size() == 1) {
        all = std::move(parts[0]);
    } else {
        all = cudf::concatenate(views, gpu::stream(), mr());
    }
    cudf::numeric_scalar<int64_t> rounds(result.rounds, true, gpu::stream(), mr());
    cudf::numeric_scalar<int64_t> relax(result.relaxations, true, gpu::stream(), mr());
    auto columns = all->release();
    auto n = columns[0]->size();
    columns.push_back(cudf::make_column_from_scalar(rounds, n, gpu::stream(), mr()));
    columns.push_back(cudf::make_column_from_scalar(relax, n, gpu::stream(), mr()));
    result.table = std::make_unique<cudf::table>(std::move(columns));
    return result;
}

std::string shortcutOptions(ShortcutConfig config) {
    return std::to_string(config.minDegree) + " " + std::to_string(config.stride);
}

ShortcutConfig parseShortcutOptions(const std::string& options) {
    ShortcutConfig config;
    auto space = options.find(' ');
    if (space != std::string::npos) {
        // G-7: the definition comes from the catalog. A stride of 0 or below would make the
        // build loop endless (or walk backwards), on every query that uses the index.
        try {
            config.minDegree = std::stoll(options.substr(0, space));
            config.stride = std::stoi(options.substr(space + 1));
        } catch (const std::exception&) {
            config.stride = 0;
        }
        if (config.stride <= 0 || config.minDegree < 0) {
            throw RuntimeException("The temporal shortcuts have an invalid definition (" + options.substr(0, 64) +
                                   "): drop them and create them again.");
        }
    }
    return config;
}

double shortcutCost(int64_t rounds, int64_t relaxations, int64_t tableRows) {
    // Fixed per round: launching the kernels and scanning the state, in edges of relaxation work.
    constexpr double ROUND = 200000;
    // Each row a query pays for keeping it in GPU memory, a small share of its reads.
    constexpr double ROW = 0.05;
    return static_cast<double>(rounds) * ROUND + static_cast<double>(relaxations) + static_cast<double>(tableRows) * ROW;
}

ShortcutConfig chooseShortcutDensity(const TemporalGraph& graph) {
    ledger::cpuFallback("temporal shortcuts", "the density model reads degrees and sample times on the host");
    auto rowPtr = graph.out.hostRowPtr();
    std::vector<int64_t> degrees;
    for (size_t v = 0; v + 1 < rowPtr.size(); v++) {
        degrees.push_back(rowPtr[v + 1] - rowPtr[v]);
    }
    if (degrees.empty() || graph.numEdges() == 0) {
        return ShortcutConfig{};
    }
    std::vector<int64_t> sorted = degrees;
    std::sort(sorted.rbegin(), sorted.rend());
    // Hub thresholds: the top 1, 0.5%, 2%, 10% of the vertices, at least degree 2.
    std::vector<int64_t> thresholds;
    for (double share : {0.0, 0.005, 0.02, 0.1}) {
        auto index = std::min(sorted.size() - 1, static_cast<size_t>(share * static_cast<double>(sorted.size())));
        thresholds.push_back(std::max<int64_t>(sorted[index], 2));
    }
    std::sort(thresholds.begin(), thresholds.end());
    thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
    // A sample of queries: departures from random vertices with edges, before their first edge.
    std::mt19937_64 rng(12345);
    SeedTable sample;
    std::vector<int32_t> withEdges;
    for (size_t v = 0; v < degrees.size(); v++) {
        if (degrees[v] > 0) {
            withEdges.push_back(static_cast<int32_t>(v));
        }
    }
    auto ts = graph.out.hostTs();
    for (int i = 0; i < 32; i++) {
        auto v = withEdges[rng() % withEdges.size()];
        auto first = rowPtr[static_cast<size_t>(v)];
        auto degree = degrees[static_cast<size_t>(v)];
        sample.add(v, ts[static_cast<size_t>(first + static_cast<int64_t>(rng() % static_cast<uint64_t>(degree)))] - 1);
    }
    auto seeds = uploadSeeds(sample, graph.numVertices());
    ShortcutConfig best;
    double bestCost = -1;
    for (auto minDegree : thresholds) {
        for (int32_t stride : {1, 4, 16, 64}) {
            // More departures than this batch cost more to build than any query saves.
            int64_t departures = 0;
            for (auto d : degrees) {
                if (d >= minDegree) {
                    departures += (d + stride - 1) / stride;
                }
            }
            if (departures > 20000) {
                continue;
            }
            ShortcutConfig candidate{minDegree, stride};
            auto table = buildShortcuts(graph, candidate);
            auto run = tEarliest(graph, seeds, table.get());
            auto cost = shortcutCost(run.rounds, run.relaxations, table->numRows());
            if (bestCost < 0 || cost < bestCost) {
                bestCost = cost;
                best = candidate;
            }
        }
    }
    return best;
}

} // namespace creekdb::temporal
