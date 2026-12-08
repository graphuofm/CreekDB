#include "temporal/temporal_paths.h"

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>

#include <cudf/column/column_factories.hpp>

#include "creekdb/exception.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/period_columns.cuh"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
using namespace detail::periods;

namespace {

struct Layer {
    Frontier f;                           // slot 0: this row's index once it is a parent
    rmm::device_uvector<int64_t> parent;  // row index in the previous layer (-1 for seeds)
};

// Pointers to the columns of every layer, for walking parents on the device.
struct LayerPtrs {
    rmm::device_uvector<const int32_t*> v;
    rmm::device_uvector<const int64_t*> e;
    rmm::device_uvector<const int64_t*> tau;
    rmm::device_uvector<const int64_t*> parent;
};

LayerPtrs pointersOf(const std::vector<Layer>& layers) {
    std::vector<const int32_t*> v;
    std::vector<const int64_t*> e, tau, parent;
    for (auto& l : layers) {
        v.push_back(l.f.v.data());
        e.push_back(l.f.e.data());
        tau.push_back(l.f.tau.data());
        parent.push_back(l.parent.data());
    }
    return LayerPtrs{detail::toDevice(v.data(), v.size()), detail::toDevice(e.data(), e.size()),
        detail::toDevice(tau.data(), tau.size()), detail::toDevice(parent.data(), parent.size())};
}

} // namespace

TableResult temporalPaths(const TemporalGraph& g, const DeviceSeeds& seeds, const Step& step,
    int32_t minHops, int32_t maxHops, PathSemantics semantics, int64_t maxRows) {
    if (minHops < 0 || maxHops < minHops) {
        throw RuntimeException("temporal path: need 0 <= minHops <= maxHops");
    }
    {
        Plan p;
        p.ops = {expand(step)};
        requireLegal(p, seeds.schema()); // parameter completeness (PL-T6)
    }
    const FrontierLayout layout{false, false, 0b1};
    OpContext ctx{&g, &seeds, false, nullptr};
    std::vector<Layer> layers;
    {
        Layer l0{seedFrontier(seeds, layout), deviceVector<int64_t>(seeds.numQueries)};
        thrust::fill(policy(), l0.parent.begin(), l0.parent.end(), int64_t{-1});
        layers.push_back(std::move(l0));
    }
    int64_t held = seeds.numQueries;
    const ExpandOp ex{step, false, std::nullopt};
    for (int32_t hop = 1; hop <= maxHops; ++hop) {
        Frontier& prev = layers.back().f;
        if (prev.empty()) {
            break;
        }
        thrust::sequence(policy(), prev.slot[0].begin(), prev.slot[0].end()); // row index
        Frontier next = expandOp(prev, ex, ctx);
        if (semantics != PathSemantics::WALK && !next.empty()) {
            auto ptrs = pointersOf(layers);
            const int32_t* const* vp = ptrs.v.data();
            const int64_t* const* ep = ptrs.e.data();
            const int64_t* const* pp = ptrs.parent.data();
            const int32_t* nv = next.v.data();
            const int64_t* ne = next.e.data();
            const int64_t* np = next.slot[0].data();
            const bool acyclic = semantics == PathSemantics::ACYCLIC;
            const int32_t top = hop - 1;
            auto keep = deviceVector<uint8_t>(next.size());
            uint8_t* kp = keep.data();
            thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), next.size(),
                [=] __device__(int64_t j) {
                    bool ok = true;
                    int64_t r = np[j];
                    for (int32_t level = top; level >= 0 && ok; --level) {
                        ok = acyclic ? vp[level][r] != nv[j] : (level == 0 || ep[level][r] != ne[j]);
                        r = pp[level][r];
                    }
                    kp[j] = ok;
                });
            next = next.gather(detail::keptPositions(keep));
        }
        held += next.size();
        if (maxRows > 0 && held > maxRows) {
            throw RuntimeException("temporal path enumeration exceeds " + std::to_string(maxRows) +
                                   " rows");
        }
        Layer l{std::move(next), deviceVector<int64_t>(0)};
        l.parent = deviceVector<int64_t>(l.f.size());
        if (l.f.size()) {
            GG_CUDA_CHECK(cudaMemcpyAsync(l.parent.data(), l.f.slot[0].data(),
                l.f.size() * sizeof(int64_t), cudaMemcpyDeviceToDevice, detail::rawStream()));
        }
        layers.push_back(std::move(l));
    }
    // Materialise paths of minHops..maxHops edges.
    int64_t rows = 0, nodeElems = 0, relElems = 0;
    for (int32_t h = minHops; h < static_cast<int32_t>(layers.size()); ++h) {
        const int64_t n = layers[h].f.size();
        rows += n;
        nodeElems += n * (h + 1);
        relElems += n * h;
    }
    if (nodeElems > INT32_MAX) {
        throw RuntimeException("temporal path enumeration: more than 2^31 list elements");
    }
    auto ptrs = pointersOf(layers);
    auto q = deviceVector<int32_t>(rows);
    auto node = deviceVector<int32_t>(rows);
    auto arrival = deviceVector<int64_t>(rows);
    auto hops = deviceVector<int32_t>(rows);
    auto nodeOff = deviceVector<int32_t>(rows + 1);
    auto relOff = deviceVector<int32_t>(rows + 1);
    auto nodes = deviceVector<int32_t>(nodeElems);
    auto rels = deviceVector<int64_t>(relElems);
    auto times = deviceVector<int64_t>(relElems);
    int64_t base = 0, nodeBase = 0, relBase = 0;
    for (int32_t h = minHops; h < static_cast<int32_t>(layers.size()); ++h) {
        const Frontier& f = layers[h].f;
        const int64_t n = f.size();
        const int32_t* const* vp = ptrs.v.data();
        const int64_t* const* ep = ptrs.e.data();
        const int64_t* const* tp = ptrs.tau.data();
        const int64_t* const* pp = ptrs.parent.data();
        const int32_t* fq = f.q.data();
        int32_t* oq = q.data();
        int32_t* on = node.data();
        int64_t* oa = arrival.data();
        int32_t* oh = hops.data();
        int32_t* nOff = nodeOff.data();
        int32_t* rOff = relOff.data();
        int32_t* nd = nodes.data();
        int64_t* rd = rels.data();
        int64_t* td = times.data();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n,
            [=] __device__(int64_t j) {
                const int64_t row = base + j;
                const int64_t no = nodeBase + j * (h + 1);
                const int64_t ro = relBase + j * h;
                oq[row] = fq[j];
                on[row] = vp[h][j];
                oa[row] = tp[h][j];
                oh[row] = h;
                nOff[row] = static_cast<int32_t>(no);
                rOff[row] = static_cast<int32_t>(ro);
                int64_t r = j;
                for (int32_t level = h; level >= 0; --level) {
                    nd[no + level] = vp[level][r];
                    if (level > 0) {
                        rd[ro + level - 1] = ep[level][r];
                        td[ro + level - 1] = tp[level][r];
                    }
                    r = pp[level][r];
                }
            });
        base += n;
        nodeBase += n * (h + 1);
        relBase += n * h;
    }
    const int32_t lastNode = static_cast<int32_t>(nodeElems), lastRel = static_cast<int32_t>(relElems);
    GG_CUDA_CHECK(cudaMemcpyAsync(nodeOff.data() + rows, &lastNode, sizeof(int32_t),
        cudaMemcpyHostToDevice, detail::rawStream()));
    GG_CUDA_CHECK(cudaMemcpyAsync(relOff.data() + rows, &lastRel, sizeof(int32_t),
        cudaMemcpyHostToDevice, detail::rawStream()));
    gpu::stream().sync();
    const auto nr = static_cast<cudf::size_type>(rows);
    auto relOff2 = deviceVector<int32_t>(rows + 1);
    GG_CUDA_CHECK(cudaMemcpyAsync(relOff2.data(), relOff.data(), (rows + 1) * sizeof(int32_t),
        cudaMemcpyDeviceToDevice, detail::rawStream()));
    auto list = [&](rmm::device_uvector<int32_t> off, std::unique_ptr<cudf::column> child) {
        return cudf::make_lists_column(nr,
            fixedColumn(cudf::type_id::INT32, off.release(), nr + 1, {}), std::move(child), 0, {});
    };
    const auto nn = static_cast<cudf::size_type>(nodeElems);
    const auto nrel = static_cast<cudf::size_type>(relElems);
    TableResult r;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(fixedColumn(cudf::type_id::INT32, q.release(), nr, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT32, node.release(), nr, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT64, arrival.release(), nr, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT32, hops.release(), nr, {}));
    cols.push_back(list(std::move(nodeOff), fixedColumn(cudf::type_id::INT32, nodes.release(), nn, {})));
    cols.push_back(list(std::move(relOff), fixedColumn(cudf::type_id::INT64, rels.release(), nrel, {})));
    cols.push_back(list(std::move(relOff2), fixedColumn(cudf::type_id::INT64, times.release(), nrel, {})));
    r.table = std::make_unique<cudf::table>(std::move(cols));
    r.names = {"q", "node", "arrival", "hops", "nodes", "rels", "times"};
    r.stats.iterations = static_cast<int32_t>(layers.size()) - 1;
    return r;
}

} // namespace creekdb::temporal
