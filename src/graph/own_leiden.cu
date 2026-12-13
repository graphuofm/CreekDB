// Leiden on the GPU (own_leiden.h). Per level: local moving (detail/louvain.cuh) -> partition P;
// refinement -> R (each community of R inside one of P and connected); aggregation by R, with P as the
// next level's start. Refinement moves one color class at a time (vertices of a class are never
// adjacent), and only vertices that are still alone: a vertex joins the subcommunity of a neighbour,
// which does not lose a member in the same round (a lone neighbour is in another class), so every
// subcommunity stays connected.

#include "graph/own_leiden.h"

#include <vector>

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
#include "graph/detail/louvain.cuh"
#include "graph/detail/pair_table.cuh"
#include "processor/exec_context.h"

namespace creekdb::graph::own {

using namespace detail;

namespace {

constexpr int64_t kNone = INT64_MAX; // an edge to another community

uint64_t hostMix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

// Vertices grouped by Jones-Plassmann color: byColor and the start of each class (host).
void colorClasses(const LevelGraph& g, uint64_t seed, rmm::device_uvector<int64_t>& byColor,
    std::vector<int64_t>& classStart) {
    auto color = deviceVector<int32_t>(g.n);
    thrust::fill(policy(), color.begin(), color.end(), -1);
    CsrView v = g.csr.view();
    int32_t* c = color.data();
    int64_t remaining = g.n;
    int32_t round = 0;
    while (remaining > 0) {
        const int32_t r = round;
        thrust::for_each(policy(), counting(), counting(g.n), [=] __device__(int64_t x) {
            if (c[x] != -1) return;
            const uint64_t px = mix64(static_cast<uint64_t>(x) ^ seed);
            for (int64_t p = v.offsets[x]; p < v.offsets[x + 1]; p++) {
                const int64_t u = v.indices[p];
                const int32_t cu = c[u];
                if (u == x || (cu != -1 && cu != r)) continue;
                const uint64_t pu = mix64(static_cast<uint64_t>(u) ^ seed);
                if (pu > px || (pu == px && u > x)) return;
            }
            c[x] = r;
        });
        remaining = thrust::count(policy(), color.begin(), color.end(), -1);
        round++;
    }
    byColor = deviceVector<int64_t>(g.n);
    thrust::sequence(policy(), byColor.begin(), byColor.end(), int64_t{0});
    thrust::stable_sort_by_key(policy(), color.begin(), color.end(), byColor.begin());
    auto starts = deviceVector<int64_t>(round + 1);
    auto ids = thrust::make_counting_iterator<int32_t>(0);
    thrust::lower_bound(policy(), color.begin(), color.end(), ids, ids + round + 1, starts.begin());
    classStart.resize(round + 1);
    GG_CUDA_CHECK(cudaMemcpyAsync(classStart.data(), starts.data(), (round + 1) * sizeof(int64_t),
        cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
}

// Weighted degrees (self weight included).
rmm::device_uvector<double> degrees(const LevelGraph& g) {
    auto k = deviceVector<double>(g.n);
    CsrView v = g.csr.view();
    const double* w = g.weight.data();
    const double* sw = g.selfWeight.data();
    thrust::transform(policy(), counting(), counting(g.n), k.begin(), [=] __device__(int64_t x) -> double {
        double s = sw[x];
        for (int64_t p = v.offsets[x]; p < v.offsets[x + 1]; p++) s += w[p];
        return s;
    });
    return k;
}

// sums[c] = sum of values[x] over x with labels[x] == c (sums sized n, zeroed here). deterministic: in a
// fixed order (gpu_deterministic, CFG-35), else with atomics.
void sumByLabel(const int64_t* labels, const double* values, int64_t n, double* sums, bool deterministic) {
    if (deterministic) {
        louvainCanonicalSums(sums, n, labels, values, n);
        return;
    }
    thrust::fill(policy(), sums, sums + n, 0.0);
    thrust::for_each(policy(), counting(), counting(n),
        [=] __device__(int64_t x) { atomicAddDouble(&sums[labels[x]], values[x]); });
}

// target[k] += the sum of values[i] with keys[i] == k (keys < 0 skipped), in a fixed order.
void addByKey(double* target, const int64_t* keys, const double* values, int64_t count) {
    auto k = deviceVector<int64_t>(count);
    auto v = deviceVector<double>(count);
    thrust::copy(policy(), keys, keys + count, k.begin());
    thrust::copy(policy(), values, values + count, v.begin());
    auto pairs = thrust::make_zip_iterator(k.begin(), v.begin());
    thrust::sort(policy(), pairs, pairs + count);
    auto groupKeys = deviceVector<int64_t>(count);
    auto groupSums = deviceVector<double>(count);
    auto ends = thrust::reduce_by_key(policy(), k.begin(), k.end(), v.begin(), groupKeys.begin(), groupSums.begin());
    const int64_t groups = ends.first - groupKeys.begin();
    const int64_t* gk = groupKeys.data();
    const double* gs = groupSums.data();
    thrust::for_each(policy(), counting(), counting(groups), [=] __device__(int64_t i) {
        if (gk[i] >= 0) target[gk[i]] += gs[i];
    });
}

// Refinement of the partition comm (P) of g: returns R.
rmm::device_uvector<int64_t> refine(const LevelGraph& g, const rmm::device_uvector<int64_t>& comm,
    const rmm::device_uvector<double>& k, double m2, double resolution, uint64_t seed, bool deterministic) {
    const int64_t n = g.n;
    CsrView v = g.csr.view();
    const double* w = g.weight.data();
    const int64_t* P = comm.data();
    const double* kp = k.data();
    auto totP = deviceVector<double>(n);
    sumByLabel(P, kp, n, totP.data(), deterministic);
    const double* KS = totP.data();
    // Weight from each vertex to the rest of its community.
    auto inner = deviceVector<double>(n);
    double* in = inner.data();
    thrust::for_each(policy(), counting(), counting(n), [=] __device__(int64_t x) {
        double s = 0;
        for (int64_t p = v.offsets[x]; p < v.offsets[x + 1]; p++) {
            if (P[v.indices[p]] == P[x]) s += w[p];
        }
        in[x] = s;
    });
    auto R = deviceVector<int64_t>(n);
    thrust::sequence(policy(), R.begin(), R.end(), int64_t{0});
    auto totR = deviceVector<double>(n);
    thrust::copy(policy(), k.begin(), k.end(), totR.begin());
    auto extR = deviceVector<double>(n); // weight from the subcommunity to the rest of its community
    thrust::copy(policy(), inner.begin(), inner.end(), extR.begin());
    auto sizeR = deviceVector<int64_t>(n);
    thrust::fill(policy(), sizeR.begin(), sizeR.end(), int64_t{1});
    int64_t* r = R.data();
    double* tr = totR.data();
    double* er = extR.data();
    int64_t* sr = sizeR.data();
    const double res = resolution;
    rmm::device_uvector<int64_t> byColor = deviceVector<int64_t>(0);
    std::vector<int64_t> classStart;
    colorClasses(g, seed, byColor, classStart);
    for (size_t cls = 0; cls + 1 < classStart.size(); cls++) {
        const int64_t begin = classStart[cls], members = classStart[cls + 1] - begin;
        if (members == 0) continue;
        const int64_t* mem = byColor.data() + begin;
        // Candidates: vertices alone and well connected to their community.
        auto degree = deviceVector<int64_t>(members);
        thrust::transform(policy(), mem, mem + members, degree.begin(), [=] __device__(int64_t x) -> int64_t {
            const bool alone = r[x] == x && sr[x] == 1;
            const bool wellConnected = in[x] >= res * kp[x] * (KS[P[x]] - kp[x]) / m2;
            return alone && wellConnected ? v.degree(x) : 0;
        });
        auto prefix = deviceVector<int64_t>(members + 1);
        const int64_t entries = exclusiveScanWithTotal(degree.data(), prefix.data(), members);
        if (entries == 0) continue;
        auto keyMember = deviceVector<int64_t>(entries);
        auto keyComm = deviceVector<int64_t>(entries);
        auto entryWeight = deviceVector<double>(entries);
        {
            int64_t* km = keyMember.data();
            int64_t* kc = keyComm.data();
            double* ew = entryWeight.data();
            const int64_t* pre = prefix.data();
            forEachSegmentItem(pre, members, 0, entries, [=] __device__(int64_t item, int64_t m, int64_t rank) {
                const int64_t x = mem[m];
                const int64_t p = v.offsets[x] + rank;
                const int64_t u = v.indices[p];
                km[item] = m;
                kc[item] = P[u] == P[x] ? r[u] : kNone;
                ew[item] = w[p];
            });
        }
        auto keys = thrust::make_zip_iterator(keyMember.begin(), keyComm.begin());
        thrust::sort_by_key(policy(), keys, keys + entries, entryWeight.begin());
        auto outMember = deviceVector<int64_t>(entries);
        auto outComm = deviceVector<int64_t>(entries);
        auto outWeight = deviceVector<double>(entries);
        auto outKeys = thrust::make_zip_iterator(outMember.begin(), outComm.begin());
        auto ends = thrust::reduce_by_key(policy(), keys, keys + entries, entryWeight.begin(), outKeys, outWeight.begin());
        const int64_t pairs = ends.second - outWeight.begin();
        auto pairStart = deviceVector<int64_t>(members + 1);
        thrust::lower_bound(policy(), outMember.begin(), outMember.begin() + pairs, counting(), counting(members + 1),
            pairStart.begin());
        auto target = deviceVector<int64_t>(members);
        auto targetWeight = deviceVector<double>(members);
        {
            const int64_t* om = outComm.data();
            const double* ow = outWeight.data();
            const int64_t* ps = pairStart.data();
            int64_t* tg = target.data();
            double* tw = targetWeight.data();
            thrust::for_each(policy(), counting(), counting(members), [=] __device__(int64_t m) {
                const int64_t x = mem[m];
                int64_t best = -1;
                double bestGain = 0, bestWeight = 0;
                for (int64_t i = ps[m]; i < ps[m + 1]; i++) {
                    const int64_t c = om[i];
                    if (c == kNone || c == x) continue;
                    const double kc = tr[c];
                    if (er[c] < res * kc * (KS[P[x]] - kc) / m2) continue; // not well connected
                    const double gain = ow[i] - res * kp[x] * kc / m2;
                    if (!(gain > 0)) continue;
                    if (best < 0 || gain > bestGain + 1e-12 || (gain > bestGain - 1e-12 && c < best)) {
                        best = c;
                        bestGain = gain;
                        bestWeight = ow[i];
                    }
                }
                tg[m] = best;
                tw[m] = bestWeight;
            });
        }
        const int64_t* tg = target.data();
        const double* tw = targetWeight.data();
        const bool atomics = !deterministic;
        thrust::for_each(policy(), counting(), counting(members), [=] __device__(int64_t m) {
            const int64_t c = tg[m];
            if (c < 0) return;
            const int64_t x = mem[m];
            r[x] = c;
            sr[x] = 0;
            atomicAdd(reinterpret_cast<unsigned long long*>(&sr[c]), 1ull);
            if (atomics) {
                atomicAddDouble(&tr[c], kp[x]);
                atomicAddDouble(&er[c], in[x] - 2.0 * tw[m]);
            }
        });
        if (deterministic) {
            auto add = deviceVector<double>(members);
            double* ad = add.data();
            thrust::for_each(policy(), counting(), counting(members), [=] __device__(int64_t m) { ad[m] = kp[mem[m]]; });
            addByKey(tr, tg, ad, members);
            thrust::for_each(policy(), counting(), counting(members),
                [=] __device__(int64_t m) { ad[m] = in[mem[m]] - 2.0 * tw[m]; });
            addByKey(er, tg, ad, members);
        }
    }
    return R;
}

// Labels -> 0..c-1 (into newId, sized n + 1); returns c.
int64_t compactLabels(const int64_t* labels, int64_t n, rmm::device_uvector<int64_t>& newId) {
    auto used = deviceVector<int64_t>(n);
    thrust::fill(policy(), used.begin(), used.end(), int64_t{0});
    int64_t* u = used.data();
    thrust::for_each(policy(), counting(), counting(n), [=] __device__(int64_t x) { u[labels[x]] = 1; });
    newId = deviceVector<int64_t>(n + 1);
    return exclusiveScanWithTotal(used.data(), newId.data(), n);
}

// g contracted by labels (compacted through newId into c vertices): internal weight becomes self weight.
LevelGraph aggregate(const LevelGraph& g, const int64_t* labels, const int64_t* newId, int64_t c, bool deterministic) {
    CsrView v = g.csr.view();
    auto rows = csrSources(v);
    const int64_t e = v.numEdges;
    LevelGraph next;
    next.n = c;
    next.selfWeight = deviceVector<double>(c);
    thrust::fill(policy(), next.selfWeight.begin(), next.selfWeight.end(), 0.0);
    auto src = deviceVector<int64_t>(e);
    auto dst = deviceVector<int64_t>(e);
    auto keep = deviceVector<uint8_t>(e);
    {
        const int64_t* rp = rows.data();
        const double* w = g.weight.data();
        double* sw = next.selfWeight.data();
        int64_t* so = src.data();
        int64_t* dout = dst.data();
        uint8_t* kp = keep.data();
        thrust::for_each(policy(), counting(), counting(e), [=] __device__(int64_t p) {
            const int64_t a = newId[labels[rp[p]]], b = newId[labels[v.indices[p]]];
            so[p] = a;
            dout[p] = b;
            kp[p] = a != b;
            if (a == b && !deterministic) atomicAddDouble(&sw[a], w[p]);
        });
        const double* oldSelf = g.selfWeight.data();
        if (deterministic) {
            // Every internal position and every old self weight, summed in a fixed order.
            auto keys = deviceVector<int64_t>(e + g.n);
            auto values = deviceVector<double>(e + g.n);
            int64_t* ky = keys.data();
            double* vl = values.data();
            thrust::for_each(policy(), counting(), counting(e), [=] __device__(int64_t p) {
                ky[p] = so[p];
                vl[p] = kp[p] ? 0.0 : w[p];
            });
            thrust::for_each(policy(), counting(), counting(g.n), [=] __device__(int64_t x) {
                ky[e + x] = newId[labels[x]];
                vl[e + x] = oldSelf[x];
            });
            louvainCanonicalSums(sw, c, ky, vl, e + g.n);
        } else {
            thrust::for_each(policy(), counting(), counting(g.n),
                [=] __device__(int64_t x) { atomicAddDouble(&sw[newId[labels[x]]], oldSelf[x]); });
        }
    }
    auto positions = deviceVector<int64_t>(e);
    const uint8_t* kp = keep.data();
    auto pend = thrust::copy_if(policy(), counting(), counting(e), positions.begin(),
        [=] __device__(int64_t p) -> bool { return kp[p] != 0; });
    const int64_t m = pend - positions.begin();
    auto s2 = deviceVector<int64_t>(m);
    auto d2 = deviceVector<int64_t>(m);
    thrust::gather(policy(), positions.begin(), positions.begin() + m, src.begin(), s2.begin());
    thrust::gather(policy(), positions.begin(), positions.begin() + m, dst.begin(), d2.begin());
    auto sorted = buildCsr(EdgeListView{s2.data(), d2.data(), positions.data(), m}, c, c);
    auto sortedRows = csrSources(sorted.view());
    auto sortedWeight = deviceVector<double>(m);
    thrust::gather(policy(), sorted.edgeIds().begin(), sorted.edgeIds().end(), g.weight.begin(), sortedWeight.begin());
    auto uRows = deviceVector<int64_t>(m);
    auto uCols = deviceVector<int64_t>(m);
    auto uWeight = deviceVector<double>(m);
    auto keysIn = thrust::make_zip_iterator(sortedRows.begin(), sorted.indices().begin());
    auto keysOut = thrust::make_zip_iterator(uRows.begin(), uCols.begin());
    auto ends = thrust::reduce_by_key(policy(), keysIn, keysIn + m, sortedWeight.begin(), keysOut, uWeight.begin());
    const int64_t coarse = ends.second - uWeight.begin();
    next.csr = buildCsr(EdgeListView{uRows.data(), uCols.data(), nullptr, coarse}, c, c);
    next.weight = deviceVector<double>(coarse);
    thrust::gather(policy(), next.csr.edgeIds().begin(), next.csr.edgeIds().end(), uWeight.begin(), next.weight.begin());
    return next;
}

// labels[v] := the smallest vertex of v's connected part within its community (min-label propagation
// with pointer jumping over the edges inside communities).
void splitIntoConnectedParts(const CsrView& v, int64_t* labels, int64_t n) {
    auto comm = deviceVector<int64_t>(n);
    thrust::copy(policy(), labels, labels + n, comm.begin());
    const int64_t* cm = comm.data();
    thrust::sequence(policy(), labels, labels + n, int64_t{0});
    auto rows = csrSources(v);
    const int64_t* rp = rows.data();
    auto changed = deviceVector<int>(1);
    int* ch = changed.data();
    for (;;) {
        GG_CUDA_CHECK(cudaMemsetAsync(ch, 0, sizeof(int), stream().get()));
        thrust::for_each(policy(), counting(), counting(v.numEdges), [=] __device__(int64_t p) {
            const int64_t a = rp[p], b = v.indices[p];
            if (cm[a] != cm[b]) return;
            const int64_t la = labels[a], lb = labels[b];
            if (lb < la) {
                atomicMin(reinterpret_cast<unsigned long long*>(&labels[la]), static_cast<unsigned long long>(lb));
                atomicMin(reinterpret_cast<unsigned long long*>(&labels[a]), static_cast<unsigned long long>(lb));
                *ch = 1;
            }
        });
        // Pointer jumping: a label is a vertex of the same part with a label no larger.
        for (int i = 0; i < 4; i++) {
            thrust::for_each(policy(), counting(), counting(n), [=] __device__(int64_t x) {
                const int64_t l = labels[x];
                const int64_t ll = labels[l];
                if (ll < l) labels[x] = ll;
            });
        }
        if (readValue(ch) == 0) break;
    }
}

double modularityOf(const CsrView& v, const double* w, const int64_t* labels, double m2, double resolution,
    bool deterministic) {
    const int64_t n = v.numSources;
    auto rows = csrSources(v);
    const int64_t* rp = rows.data();
    const double inside = thrust::transform_reduce(policy(), counting(), counting(v.numEdges),
        [=] __device__(int64_t p) -> double { return labels[rp[p]] == labels[v.indices[p]] ? w[p] : 0.0; }, 0.0,
        thrust::plus<double>());
    auto strength = deviceVector<double>(n);
    double* st = strength.data();
    thrust::for_each(policy(), counting(), counting(n), [=] __device__(int64_t x) {
        double s = 0;
        for (int64_t p = v.offsets[x]; p < v.offsets[x + 1]; p++) s += w[p];
        st[x] = s;
    });
    auto tot = deviceVector<double>(n);
    sumByLabel(labels, st, n, tot.data(), deterministic);
    const double squares = thrust::transform_reduce(policy(), tot.begin(), tot.end(),
        [=] __device__(double t) -> double { return (t / m2) * (t / m2); }, 0.0, thrust::plus<double>());
    return inside / m2 - resolution * squares;
}

} // namespace

double leiden(const CsrView& graph, const double* weights, int64_t* clustering, int64_t maxLevels, double threshold,
    double resolution, double /*theta*/, uint64_t seed, bool deterministic) {
    const int64_t n0 = graph.numSources;
    if (n0 == 0) return 0.0;
    thrust::sequence(policy(), clustering, clustering + n0, int64_t{0});
    const double m2 = graph.numEdges > 0 ? thrust::reduce(policy(), weights, weights + graph.numEdges, 0.0) : 0.0;
    if (!(m2 > 0)) return 0.0;
    // Level 0: a copy of the input.
    LevelGraph g;
    g.n = n0;
    g.csr = Csr(n0, n0, graph.numEdges);
    GG_CUDA_CHECK(cudaMemcpyAsync(g.csr.offsets().data(), graph.offsets, (n0 + 1) * sizeof(int64_t),
        cudaMemcpyDeviceToDevice, stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(g.csr.indices().data(), graph.indices, graph.numEdges * sizeof(int64_t),
        cudaMemcpyDeviceToDevice, stream().get()));
    thrust::sequence(policy(), g.csr.edgeIds().begin(), g.csr.edgeIds().end(), int64_t{0});
    g.weight = deviceVector<double>(graph.numEdges);
    GG_CUDA_CHECK(cudaMemcpyAsync(g.weight.data(), weights, graph.numEdges * sizeof(double), cudaMemcpyDeviceToDevice,
        stream().get()));
    g.selfWeight = deviceVector<double>(n0);
    thrust::fill(policy(), g.selfWeight.begin(), g.selfWeight.end(), 0.0);
    // membership: original vertex -> vertex of the current level; P: the current level's partition.
    auto membership = deviceVector<int64_t>(n0);
    thrust::sequence(policy(), membership.begin(), membership.end(), int64_t{0});
    auto P = deviceVector<int64_t>(n0);
    thrust::sequence(policy(), P.begin(), P.end(), int64_t{0});
    const uint64_t base = hostMix(seed ^ 0x6c656964656e0000ull);
    for (int64_t level = 0; level < maxLevels; level++) {
        processor::checkStatement();
        auto k = degrees(g);
        auto tot = deviceVector<double>(g.n);
        sumByLabel(P.data(), k.data(), g.n, tot.data(), deterministic);
        louvainLocalMoving(g, P, tot, k, m2, threshold, resolution, base + 0x9e3779b97f4a7c15ull * (2 * level + 1),
            deterministic);
        rmm::device_uvector<int64_t> pId = deviceVector<int64_t>(0);
        const int64_t numP = compactLabels(P.data(), g.n, pId);
        if (numP == g.n) break; // every vertex its own community: nothing to aggregate
        auto R = refine(g, P, k, m2, resolution, base + 0x9e3779b97f4a7c15ull * (2 * level + 2), deterministic);
        rmm::device_uvector<int64_t> rId = deviceVector<int64_t>(0);
        const int64_t numR = compactLabels(R.data(), g.n, rId);
        if (numR == g.n) break; // refinement merged nothing: the graph would not shrink
        // The next level starts from P: each subcommunity in the community of its members.
        auto nextP = deviceVector<int64_t>(numR);
        {
            const int64_t* rp = R.data();
            const int64_t* ri = rId.data();
            const int64_t* pp = P.data();
            const int64_t* pi = pId.data();
            int64_t* np = nextP.data();
            thrust::for_each(policy(), counting(), counting(g.n),
                [=] __device__(int64_t x) { np[ri[rp[x]]] = pi[pp[x]]; });
            int64_t* mb = membership.data();
            thrust::for_each(policy(), mb, mb + n0, [=] __device__(int64_t& x) { x = ri[rp[x]]; });
        }
        g = aggregate(g, R.data(), rId.data(), numR, deterministic);
        P = std::move(nextP);
    }
    {
        const int64_t* mb = membership.data();
        const int64_t* pp = P.data();
        thrust::for_each(policy(), counting(), counting(n0), [=] __device__(int64_t x) { clustering[x] = pp[mb[x]]; });
    }
    splitIntoConnectedParts(graph, clustering, n0);
    return modularityOf(graph, weights, clustering, m2, resolution, deterministic);
}

} // namespace creekdb::graph::own
