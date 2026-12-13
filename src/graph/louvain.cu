#include "graph/detail/louvain.cuh"

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"
#include "graph/detail/pair_table.cuh"

namespace creekdb::graph::detail {

namespace {

// out[k] = the sum of values[i] with keys[i] == k, in the order of the sorted values: the same bits
// every run, unlike atomic additions (gpu_deterministic, CFG-35).
void canonicalSums(double* out, int64_t outSize, const int64_t* keys, const double* values, int64_t n) {
    auto sortedKeys = deviceVector<int64_t>(n);
    auto sortedValues = deviceVector<double>(n);
    thrust::copy(policy(), keys, keys + n, sortedKeys.begin());
    thrust::copy(policy(), values, values + n, sortedValues.begin());
    auto pairs = thrust::make_zip_iterator(sortedKeys.begin(), sortedValues.begin());
    thrust::sort(policy(), pairs, pairs + n);
    auto groupKeys = deviceVector<int64_t>(n);
    auto groupSums = deviceVector<double>(n);
    auto ends = thrust::reduce_by_key(policy(), sortedKeys.begin(), sortedKeys.end(), sortedValues.begin(),
        groupKeys.begin(), groupSums.begin());
    int64_t groups = ends.first - groupKeys.begin();
    thrust::fill(policy(), out, out + outSize, 0.0);
    const int64_t* gk = groupKeys.data();
    const double* gs = groupSums.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(groups), [=] __device__(int64_t i) { out[gk[i]] = gs[i]; });
}

__device__ __forceinline__ bool higherPriority(uint64_t pa, int64_t a, uint64_t pb, int64_t b) {
    return pa > pb || (pa == pb && a > b);
}

// Jones-Plassmann coloring; returns the number of colors.
int32_t colorGraph(const LevelGraph& g, rmm::device_uvector<int32_t>& color, uint64_t seed) {
    color = deviceVector<int32_t>(g.n);
    thrust::fill(policy(), color.begin(), color.end(), -1);
    CsrView v = g.csr.view();
    int32_t* c = color.data();
    int64_t remaining = g.n;
    int32_t round = 0;
    while (remaining > 0) {
        int32_t r = round;
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(g.n), [=] __device__(int64_t x) {
                if (c[x] != -1) return;
                uint64_t px = mix64(static_cast<uint64_t>(x) ^ seed);
                for (int64_t p = v.offsets[x]; p < v.offsets[x + 1]; p++) {
                    int64_t u = v.indices[p];
                    int32_t cu = c[u];
                    if (u == x || (cu != -1 && cu != r)) continue;
                    if (higherPriority(mix64(static_cast<uint64_t>(u) ^ seed), u, px, x)) return;
                }
                c[x] = r;
            });
        remaining = thrust::count(policy(), color.begin(), color.end(), -1);
        round++;
    }
    return round;
}

double modularity(const LevelGraph& g, const int64_t* comm, const double* tot,
    const int64_t* rows, double m2, double resolution) {
    if (m2 <= 0) return 0;
    CsrView v = g.csr.view();
    const double* w = g.weight.data();
    const double* sw = g.selfWeight.data();
    double inside = thrust::transform_reduce(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(v.numEdges),
        [=] __device__(int64_t p) -> double {
            return comm[rows[p]] == comm[v.indices[p]] ? w[p] : 0.0;
        },
        0.0, thrust::plus<double>());
    inside += thrust::reduce(policy(), sw, sw + g.n, 0.0);
    double squares = thrust::transform_reduce(policy(), tot, tot + g.n,
        [=] __device__(double t) -> double { return (t / m2) * (t / m2); }, 0.0,
        thrust::plus<double>());
    return inside / m2 - resolution * squares;
}

struct MoveCandidate {
    int64_t member; // index within the color class
    int64_t community;
};

// One level of colored local moving. Returns whether any vertex moved; comm / tot updated.
bool localMoving(const LevelGraph& g, rmm::device_uvector<int64_t>& comm,
    rmm::device_uvector<double>& tot, const rmm::device_uvector<double>& k, double m2,
    double threshold, double resolution, uint64_t seed, bool deterministic) {
    rmm::device_uvector<int32_t> color = deviceVector<int32_t>(0);
    int32_t numColors = colorGraph(g, color, seed);
    // Vertices grouped by color.
    auto byColor = deviceVector<int64_t>(g.n);
    thrust::sequence(policy(), byColor.begin(), byColor.end(), int64_t{0});
    {
        auto keys = deviceVector<int32_t>(g.n);
        thrust::copy(policy(), color.begin(), color.end(), keys.begin());
        thrust::stable_sort_by_key(policy(), keys.begin(), keys.end(), byColor.begin());
        color = std::move(keys); // sorted colors
    }
    std::vector<int64_t> classStart(numColors + 1);
    {
        auto starts = deviceVector<int64_t>(numColors + 1);
        auto ids = thrust::make_counting_iterator<int32_t>(0);
        thrust::lower_bound(policy(), color.begin(), color.end(), ids, ids + numColors + 1,
            starts.begin());
        GG_CUDA_CHECK(cudaMemcpyAsync(classStart.data(), starts.data(),
            (numColors + 1) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream().get()));
        stream().sync();
    }
    auto rows = csrSources(g.csr.view());
    CsrView v = g.csr.view();
    const double* w = g.weight.data();
    const double* kp = k.data();
    int64_t* cm = comm.data();
    double* tt = tot.data();
    bool movedAny = false;
    double q = modularity(g, cm, tt, rows.data(), m2, resolution);
    for (int pass = 0; pass < 100; pass++) {
        int64_t movedThisPass = 0;
        for (int32_t cls = 0; cls < numColors; cls++) {
            int64_t begin = classStart[cls], end = classStart[cls + 1];
            int64_t members = end - begin;
            if (members == 0) continue;
            const int64_t* mem = byColor.data() + begin;
            // (member, neighbor community, weight) for every adjacency entry of the class.
            auto degree = deviceVector<int64_t>(members);
            thrust::transform(policy(), mem, mem + members, degree.begin(),
                [=] __device__(int64_t x) -> int64_t { return v.degree(x); });
            auto prefix = deviceVector<int64_t>(members + 1);
            int64_t entries = exclusiveScanWithTotal(degree.data(), prefix.data(), members);
            auto keyMember = deviceVector<int64_t>(entries);
            auto keyComm = deviceVector<int64_t>(entries);
            auto entryWeight = deviceVector<double>(entries);
            {
                int64_t* km = keyMember.data();
                int64_t* kc = keyComm.data();
                double* ew = entryWeight.data();
                auto writer = [=] __device__(int64_t item, int64_t m, int64_t rank) {
                    int64_t p = v.offsets[mem[m]] + rank;
                    km[item] = m;
                    kc[item] = cm[v.indices[p]];
                    ew[item] = w[p];
                };
                forEachSegmentItem(prefix.data(), members, 0, entries, writer);
            }
            auto keys = thrust::make_zip_iterator(keyMember.begin(), keyComm.begin());
            thrust::sort_by_key(policy(), keys, keys + entries, entryWeight.begin());
            auto outMember = deviceVector<int64_t>(entries);
            auto outComm = deviceVector<int64_t>(entries);
            auto outWeight = deviceVector<double>(entries);
            auto outKeys = thrust::make_zip_iterator(outMember.begin(), outComm.begin());
            auto ends = thrust::reduce_by_key(policy(), keys, keys + entries,
                entryWeight.begin(), outKeys, outWeight.begin());
            int64_t pairs = ends.second - outWeight.begin();
            // Per member: its segment of (community, weight) pairs.
            auto pairStart = deviceVector<int64_t>(members + 1);
            {
                auto ids = thrust::make_counting_iterator<int64_t>(0);
                thrust::lower_bound(policy(), outMember.begin(), outMember.begin() + pairs, ids,
                    ids + members + 1, pairStart.begin());
            }
            auto target = deviceVector<int64_t>(members);
            {
                const int64_t* om = outComm.data();
                const double* ow = outWeight.data();
                const int64_t* ps = pairStart.data();
                int64_t* tg = target.data();
                double res = resolution;
                thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                    thrust::make_counting_iterator<int64_t>(members), [=] __device__(int64_t m) {
                        int64_t x = mem[m];
                        int64_t a = cm[x];
                        double kx = kp[x];
                        double toA = 0;
                        for (int64_t i = ps[m]; i < ps[m + 1]; i++) {
                            if (om[i] == a) toA = ow[i];
                        }
                        double best = toA - res * (tt[a] - kx) * kx / m2;
                        int64_t bestComm = a;
                        for (int64_t i = ps[m]; i < ps[m + 1]; i++) {
                            int64_t c = om[i];
                            if (c == a) continue;
                            double score = ow[i] - res * tt[c] * kx / m2;
                            if (score > best + 1e-12 ||
                                (score > best - 1e-12 && bestComm != a && c < bestComm)) {
                                best = score;
                                bestComm = c;
                            }
                        }
                        tg[m] = bestComm;
                    });
            }
            // Apply the moves.
            const int64_t* tg = target.data();
            int64_t moved = thrust::count_if(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(members),
                [=] __device__(int64_t m) -> bool { return tg[m] != cm[mem[m]]; });
            if (moved > 0) {
                if (deterministic) {
                    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                        thrust::make_counting_iterator<int64_t>(members),
                        [=] __device__(int64_t m) { cm[mem[m]] = tg[m]; });
                    canonicalSums(tt, g.n, cm, kp, g.n);
                } else {
                    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                        thrust::make_counting_iterator<int64_t>(members), [=] __device__(int64_t m) {
                            int64_t x = mem[m];
                            int64_t a = cm[x];
                            int64_t b = tg[m];
                            if (a == b) return;
                            atomicAddDouble(&tt[a], -kp[x]);
                            atomicAddDouble(&tt[b], kp[x]);
                            cm[x] = b;
                        });
                }
                movedThisPass += moved;
            }
        }
        if (movedThisPass == 0) break;
        movedAny = true;
        double next = modularity(g, cm, tt, rows.data(), m2, resolution);
        bool done = next - q < threshold;
        q = next;
        if (done) break;
    }
    return movedAny;
}

} // namespace

bool louvainLocalMoving(const LevelGraph& g, rmm::device_uvector<int64_t>& comm, rmm::device_uvector<double>& tot,
    const rmm::device_uvector<double>& k, double m2, double threshold, double resolution, uint64_t seed,
    bool deterministic) {
    return localMoving(g, comm, tot, k, m2, threshold, resolution, seed, deterministic);
}

void louvainCanonicalSums(double* out, int64_t outSize, const int64_t* keys, const double* values, int64_t n) {
    canonicalSums(out, outSize, keys, values, n);
}

LouvainResult gpuLouvain(const CsrView& graph, const double* weights, int64_t maxLevels,
    double threshold, double resolution, bool deterministic, const int64_t* initial) {
    int64_t n0 = graph.numSources;
    LouvainResult result;
    result.community = deviceVector<int64_t>(n0);
    thrust::sequence(policy(), result.community.begin(), result.community.end(), int64_t{0});
    // Level 0 graph: a copy (we own and contract it).
    LevelGraph g;
    g.n = n0;
    g.csr = Csr(n0, n0, graph.numEdges);
    GG_CUDA_CHECK(cudaMemcpyAsync(g.csr.offsets().data(), graph.offsets, (n0 + 1) * sizeof(int64_t),
        cudaMemcpyDeviceToDevice, stream().get()));
    if (graph.numEdges > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(g.csr.indices().data(), graph.indices,
            graph.numEdges * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
    }
    thrust::sequence(policy(), g.csr.edgeIds().begin(), g.csr.edgeIds().end(), int64_t{0});
    g.weight = deviceVector<double>(graph.numEdges);
    if (graph.numEdges > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(g.weight.data(), weights, graph.numEdges * sizeof(double),
            cudaMemcpyDeviceToDevice, stream().get()));
    }
    g.selfWeight = deviceVector<double>(n0);
    thrust::fill(policy(), g.selfWeight.begin(), g.selfWeight.end(), 0.0);
    double m2 = thrust::reduce(policy(), g.weight.begin(), g.weight.end(), 0.0);
    if (m2 <= 0 || n0 == 0) {
        return result;
    }
    for (int64_t level = 0; level < maxLevels; level++) {
        // Weighted degrees and community totals.
        auto k = deviceVector<double>(g.n);
        {
            CsrView v = g.csr.view();
            const double* w = g.weight.data();
            const double* sw = g.selfWeight.data();
            thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(g.n), k.begin(),
                [=] __device__(int64_t x) -> double {
                    double s = sw[x];
                    for (int64_t p = v.offsets[x]; p < v.offsets[x + 1]; p++) s += w[p];
                    return s;
                });
        }
        auto comm = deviceVector<int64_t>(g.n);
        thrust::sequence(policy(), comm.begin(), comm.end(), int64_t{0});
        auto tot = deviceVector<double>(g.n);
        thrust::copy(policy(), k.begin(), k.end(), tot.begin());
        const bool warm = initial && level == 0; // temporal hook (TN-01): start from these communities
        if (warm) {
            thrust::copy(policy(), initial, initial + g.n, comm.begin());
            thrust::fill(policy(), tot.begin(), tot.end(), 0.0);
            canonicalSums(tot.data(), g.n, comm.data(), k.data(), g.n);
        }
        bool moved = localMoving(g, comm, tot, k, m2, threshold, resolution,
            0x9e3779b97f4a7c15ull * (level + 1), deterministic);
        if (!moved && !warm) break;
        result.levels = level + 1;
        // Renumber communities 0..c-1.
        auto used = deviceVector<int64_t>(g.n);
        thrust::fill(policy(), used.begin(), used.end(), int64_t{0});
        {
            int64_t* u = used.data();
            const int64_t* cm = comm.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(g.n),
                [=] __device__(int64_t x) { u[cm[x]] = 1; });
        }
        auto newId = deviceVector<int64_t>(g.n + 1);
        int64_t numComm = exclusiveScanWithTotal(used.data(), newId.data(), g.n);
        {
            const int64_t* ni = newId.data();
            const int64_t* cm = comm.data();
            int64_t* lab = result.community.data();
            thrust::for_each(policy(), lab, lab + n0,
                [=] __device__(int64_t& l) { l = ni[cm[l]]; });
        }
        // Contract.
        CsrView v = g.csr.view();
        auto rows = csrSources(v);
        int64_t e = v.numEdges;
        auto selfWeight = deviceVector<double>(numComm);
        thrust::fill(policy(), selfWeight.begin(), selfWeight.end(), 0.0);
        auto src = deviceVector<int64_t>(e);
        auto dst = deviceVector<int64_t>(e);
        auto keep = deviceVector<uint8_t>(e);
        {
            const int64_t* ni = newId.data();
            const int64_t* cm = comm.data();
            const int64_t* rp = rows.data();
            const double* w = g.weight.data();
            double* sw = selfWeight.data();
            int64_t* so = src.data();
            int64_t* dout = dst.data();
            uint8_t* kp = keep.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(e), [=] __device__(int64_t p) {
                    int64_t a = ni[cm[rp[p]]], b = ni[cm[v.indices[p]]];
                    so[p] = a;
                    dout[p] = b;
                    kp[p] = a != b;
                    if (a == b && !deterministic) atomicAddDouble(&sw[a], w[p]);
                });
            const double* oldSelf = g.selfWeight.data();
            if (deterministic) {
                // The self weights: every internal edge and every old self weight.
                auto keys = deviceVector<int64_t>(e + g.n);
                auto values = deviceVector<double>(e + g.n);
                int64_t* ky = keys.data();
                double* vl = values.data();
                thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                    thrust::make_counting_iterator<int64_t>(e), [=] __device__(int64_t p) {
                        ky[p] = so[p];
                        vl[p] = kp[p] ? 0.0 : w[p];
                    });
                thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                    thrust::make_counting_iterator<int64_t>(g.n), [=] __device__(int64_t x) {
                        ky[e + x] = ni[cm[x]];
                        vl[e + x] = oldSelf[x];
                    });
                canonicalSums(sw, numComm, ky, vl, e + g.n);
            } else {
                thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                    thrust::make_counting_iterator<int64_t>(g.n),
                    [=] __device__(int64_t x) { atomicAddDouble(&sw[ni[cm[x]]], oldSelf[x]); });
            }
        }
        // Coarse edges (between communities), parallel edges summed.
        auto positions = deviceVector<int64_t>(e);
        const uint8_t* kp = keep.data();
        auto pend = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(e), positions.begin(),
            [=] __device__(int64_t p) -> bool { return kp[p] != 0; });
        int64_t m = pend - positions.begin();
        auto s2 = deviceVector<int64_t>(m);
        auto d2 = deviceVector<int64_t>(m);
        thrust::gather(policy(), positions.begin(), positions.begin() + m, src.begin(), s2.begin());
        thrust::gather(policy(), positions.begin(), positions.begin() + m, dst.begin(), d2.begin());
        auto sorted = buildCsr(EdgeListView{s2.data(), d2.data(), positions.data(), m}, numComm,
            numComm);
        auto sortedRows = csrSources(sorted.view());
        auto sortedWeight = deviceVector<double>(m);
        thrust::gather(policy(), sorted.edgeIds().begin(), sorted.edgeIds().end(),
            g.weight.begin(), sortedWeight.begin());
        auto uRows = deviceVector<int64_t>(m);
        auto uCols = deviceVector<int64_t>(m);
        auto uWeight = deviceVector<double>(m);
        auto keysIn = thrust::make_zip_iterator(sortedRows.begin(), sorted.indices().begin());
        auto keysOut = thrust::make_zip_iterator(uRows.begin(), uCols.begin());
        auto ends = thrust::reduce_by_key(policy(), keysIn, keysIn + m, sortedWeight.begin(),
            keysOut, uWeight.begin());
        int64_t coarseEdges = ends.second - uWeight.begin();
        LevelGraph next;
        next.n = numComm;
        next.csr = buildCsr(EdgeListView{uRows.data(), uCols.data(), nullptr, coarseEdges},
            numComm, numComm);
        next.weight = deviceVector<double>(coarseEdges);
        thrust::gather(policy(), next.csr.edgeIds().begin(), next.csr.edgeIds().end(),
            uWeight.begin(), next.weight.begin());
        next.selfWeight = std::move(selfWeight);
        g = std::move(next);
        if (numComm <= 1) break;
    }
    // Final modularity on the level-0 graph.
    {
        LevelGraph base;
        base.n = n0;
        base.csr = Csr(n0, n0, graph.numEdges);
        GG_CUDA_CHECK(cudaMemcpyAsync(base.csr.offsets().data(), graph.offsets,
            (n0 + 1) * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(base.csr.indices().data(), graph.indices,
            graph.numEdges * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
        base.weight = deviceVector<double>(graph.numEdges);
        GG_CUDA_CHECK(cudaMemcpyAsync(base.weight.data(), weights,
            graph.numEdges * sizeof(double), cudaMemcpyDeviceToDevice, stream().get()));
        base.selfWeight = deviceVector<double>(n0);
        thrust::fill(policy(), base.selfWeight.begin(), base.selfWeight.end(), 0.0);
        auto tot = deviceVector<double>(n0);
        thrust::fill(policy(), tot.begin(), tot.end(), 0.0);
        CsrView v = base.csr.view();
        const double* w = base.weight.data();
        const int64_t* cm = result.community.data();
        double* tt = tot.data();
        if (deterministic) {
            auto strength = deviceVector<double>(n0);
            double* st = strength.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(n0), [=] __device__(int64_t x) {
                    double s = 0;
                    for (int64_t p = v.offsets[x]; p < v.offsets[x + 1]; p++) s += w[p];
                    st[x] = s;
                });
            canonicalSums(tt, n0, cm, st, n0);
        } else {
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(n0), [=] __device__(int64_t x) {
                    double s = 0;
                    for (int64_t p = v.offsets[x]; p < v.offsets[x + 1]; p++) s += w[p];
                    atomicAddDouble(&tt[cm[x]], s);
                });
        }
        auto rows = csrSources(v);
        result.modularity = modularity(base, cm, tt, rows.data(), m2, resolution);
    }
    return result;
}

} // namespace creekdb::graph::detail
