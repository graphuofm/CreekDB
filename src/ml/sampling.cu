// ML-01: GNN neighbour sampling, see sampling.h. One thread per frontier vertex draws its
// sample; the bookkeeping (merging duplicates, renumbering, the CSR) is sorts, merges and binary
// searches on the device. Nothing about the rows goes through the host: only sizes are read back.

#include "ml/sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/tuple.h>
#include <thrust/copy.h>
#include <thrust/extrema.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/logical.h>
#include <thrust/merge.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"
#include "temporal/counter_rng.h"

namespace creekdb::ml {

namespace {

using graph::CsrView;
using graph::detail::checkLaunch;
using graph::detail::deviceVector;
using graph::detail::gridFor;
using graph::detail::kBlock;
using graph::detail::policy;
using graph::detail::readValue;
using graph::detail::stream;

template <typename T>
using DVec = rmm::device_uvector<T>;

__device__ uint64_t drawKey(uint64_t seed, int32_t batch, int32_t hop, int64_t v, int64_t j) {
    return temporal::counterHash(static_cast<int64_t>(seed), batch, hop, v, j);
}

__device__ int64_t pickIndex(uint64_t u, int64_t n) {
    if (n < (int64_t{1} << 32)) {
        return temporal::pick(u, static_cast<uint32_t>(n));
    }
    return static_cast<int64_t>(u % static_cast<uint64_t>(n));
}

// Index of (b, v) in arrays sorted by (b, v), or -1.
__device__ int64_t findNode(const int32_t* kb, const int64_t* kv, int64_t n, int32_t b, int64_t v) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (kb[mid] < b || (kb[mid] == b && kv[mid] < v)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < n && kb[lo] == b && kv[lo] == v ? lo : -1;
}

// First index of value b in the sorted array a[0, n).
__device__ int64_t firstOf(const int32_t* a, int64_t n, int32_t b) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (a[mid] < b) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ int64_t positiveCount(const double* w, int64_t s, int64_t e) {
    int64_t c = 0;
    for (int64_t x = s; x < e; ++x) {
        c += w[x] > 0;
    }
    return c;
}

__global__ void countSamples(CsrView csr, const double* w, const double* prefix, const int64_t* fv, int64_t n,
    int32_t k, bool replace, int64_t* counts) {
    GG_GRID_STRIDE(i, n) {
        const int64_t v = fv[i];
        const int64_t s = csr.offsets[v], e = csr.offsets[v + 1], d = e - s;
        int64_t c;
        if (w == nullptr) {
            c = k < 0 ? d : replace ? (d > 0 ? k : 0) : (d < k ? d : k);
        } else if (replace && k >= 0) {
            c = d > 0 && prefix[e - 1] > 0 ? k : 0;
        } else {
            const int64_t p = positiveCount(w, s, e);
            c = k < 0 ? p : (p < k ? p : k);
        }
        counts[i] = c;
    }
}

// Sorts out[0, c) ascending (insertion sort; c is a fanout).
__device__ void sortPositions(int64_t* out, int64_t c) {
    for (int64_t a = 1; a < c; ++a) {
        const int64_t x = out[a];
        int64_t b = a - 1;
        while (b >= 0 && out[b] > x) {
            out[b + 1] = out[b];
            --b;
        }
        out[b + 1] = x;
    }
}

struct FillArgs {
    CsrView csr;
    const double* w;
    const double* prefix; // segmented inclusive prefix sums of w (weighted, with replacement)
    const int32_t* fb;
    const int64_t* fv;
    const int64_t* fl;
    int64_t n;
    int32_t k;
    bool replace;
    uint64_t seed;
    int32_t hop;
    const int64_t* offs; // n + 1
    int64_t* pos;
    double* keys; // weighted without replacement: one key per output slot
    int32_t* ob;
    int64_t* omaj;
    int64_t* omajl;
    int64_t* ominor;
};

__global__ void fillSamples(FillArgs a) {
    GG_GRID_STRIDE(i, a.n) {
        const int64_t v = a.fv[i];
        const int32_t bt = a.fb[i];
        const int64_t s = a.csr.offsets[v], e = a.csr.offsets[v + 1], d = e - s;
        const int64_t base = a.offs[i], c = a.offs[i + 1] - base;
        if (c == 0) {
            continue;
        }
        int64_t* out = a.pos + base;
        const bool all = a.k < 0 || (!a.replace && (a.w == nullptr ? c == d : c == positiveCount(a.w, s, e)));
        if (all) {
            int64_t t = 0;
            for (int64_t x = s; x < e; ++x) {
                if (a.w == nullptr || a.w[x] > 0) {
                    out[t++] = x;
                }
            }
        } else if (!a.replace && a.w == nullptr) {
            // Floyd: a uniform c-subset of [0, d).
            for (int64_t t = 0; t < c; ++t) {
                const int64_t j = d - c + t;
                const int64_t r = s + pickIndex(drawKey(a.seed, bt, a.hop, v, j), j + 1);
                bool seen = false;
                for (int64_t q = 0; q < t && !seen; ++q) {
                    seen = out[q] == r;
                }
                out[t] = seen ? s + j : r;
            }
            sortPositions(out, c);
        } else if (!a.replace) {
            // Efraimidis-Spirakis: the c smallest of -log(1 - u) / w over the positive weights.
            double* keys = a.keys + base;
            int64_t filled = 0;
            for (int64_t x = s; x < e; ++x) {
                const double wx = a.w[x];
                if (!(wx > 0)) {
                    continue;
                }
                const double u = temporal::uniform01(drawKey(a.seed, bt, a.hop, v, x - s));
                const double key = -log1p(-u) / wx;
                if (filled == c && !(key < keys[c - 1])) {
                    continue;
                }
                int64_t p = filled < c ? filled++ : c - 1;
                while (p > 0 && keys[p - 1] > key) {
                    keys[p] = keys[p - 1];
                    out[p] = out[p - 1];
                    --p;
                }
                keys[p] = key;
                out[p] = x;
            }
            sortPositions(out, c);
        } else if (a.w == nullptr) {
            for (int64_t t = 0; t < c; ++t) {
                out[t] = s + pickIndex(drawKey(a.seed, bt, a.hop, v, t), d);
            }
            sortPositions(out, c);
        } else {
            const double total = a.prefix[e - 1];
            for (int64_t t = 0; t < c; ++t) {
                const double target = temporal::uniform01(drawKey(a.seed, bt, a.hop, v, t)) * total;
                int64_t lo = s, hi = e - 1; // first x with prefix[x] > target
                while (lo < hi) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (a.prefix[mid] > target) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                out[t] = lo;
            }
            sortPositions(out, c);
        }
        for (int64_t t = 0; t < c; ++t) {
            a.ob[base + t] = bt;
            a.omaj[base + t] = v;
            a.omajl[base + t] = a.fl[i];
            a.ominor[base + t] = a.csr.indices[out[t]];
        }
    }
}

struct LessBV {
    template <typename A, typename B>
    __host__ __device__ bool operator()(const A& x, const B& y) const {
        return thrust::get<0>(x) < thrust::get<0>(y) ||
               (thrust::get<0>(x) == thrust::get<0>(y) && thrust::get<1>(x) < thrust::get<1>(y));
    }
};

struct EqualBV {
    template <typename A, typename B>
    __host__ __device__ bool operator()(const A& x, const B& y) const {
        return thrust::get<0>(x) == thrust::get<0>(y) && thrust::get<1>(x) == thrust::get<1>(y);
    }
};

// Vertices known in each minibatch, sorted by (batch, vertex).
struct Known {
    DVec<int32_t> b = deviceVector<int32_t>(0);
    DVec<int64_t> v = deviceVector<int64_t>(0);
    DVec<int64_t> local = deviceVector<int64_t>(0);
    DVec<int32_t> level = deviceVector<int32_t>(0);
    int64_t size() const { return static_cast<int64_t>(b.size()); }
};

struct Frontier {
    DVec<int32_t> b = deviceVector<int32_t>(0);
    DVec<int64_t> v = deviceVector<int64_t>(0);
    DVec<int64_t> local = deviceVector<int64_t>(0);
    int64_t size() const { return static_cast<int64_t>(b.size()); }
};

struct HopEdges {
    DVec<int64_t> pos = deviceVector<int64_t>(0);
    DVec<int32_t> b = deviceVector<int32_t>(0);
    DVec<int64_t> major = deviceVector<int64_t>(0);
    DVec<int64_t> majorLocal = deviceVector<int64_t>(0);
    DVec<int64_t> minor = deviceVector<int64_t>(0);
    DVec<int64_t> minorLocal = deviceVector<int64_t>(0);
};

template <typename T>
DVec<T> concat(std::vector<DVec<T>>& parts) {
    size_t n = 0;
    for (auto& p : parts) n += p.size();
    auto out = deviceVector<T>(n);
    size_t at = 0;
    for (auto& p : parts) {
        if (p.size() > 0) {
            GG_CUDA_CHECK(cudaMemcpyAsync(out.data() + at, p.data(), p.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                stream().get()));
        }
        at += p.size();
    }
    return out;
}

template <typename T>
DVec<T> gatherBy(const DVec<int64_t>& perm, const DVec<T>& src) {
    auto out = deviceVector<T>(perm.size());
    thrust::gather(policy(), perm.begin(), perm.end(), src.begin(), out.begin());
    return out;
}

// Exclusive scan of n values into n + 1.
DVec<int64_t> offsetsOf(const DVec<int64_t>& counts) {
    auto out = deviceVector<int64_t>(counts.size() + 1);
    GG_CUDA_CHECK(cudaMemsetAsync(out.data(), 0, sizeof(int64_t), stream().get()));
    thrust::inclusive_scan(policy(), counts.begin(), counts.end(), out.begin() + 1);
    return out;
}

} // namespace

SampleResult sampleNeighbors(const CsrView& csr, const int64_t* seeds, const int32_t* seedBatch, int64_t numSeeds,
    const SampleOptions& o) {
    const int32_t H = static_cast<int32_t>(o.fanouts.size());
    const int64_t V = csr.numSources;
    if (csr.numTargets != V) {
        throw RuntimeException("GNN sampling needs one vertex set (a projected graph's CSR).");
    }
    SampleResult result;
    result.numHops = H;

    // ---- seeds: check, merge duplicates per minibatch, number them in order
    auto sb = deviceVector<int32_t>(numSeeds);
    auto sv = deviceVector<int64_t>(numSeeds);
    auto si = deviceVector<int64_t>(numSeeds);
    if (numSeeds > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(sv.data(), seeds, numSeeds * sizeof(int64_t), cudaMemcpyDefault, stream().get()));
        if (seedBatch) {
            GG_CUDA_CHECK(cudaMemcpyAsync(sb.data(), seedBatch, numSeeds * sizeof(int32_t), cudaMemcpyDefault,
                stream().get()));
        } else {
            GG_CUDA_CHECK(cudaMemsetAsync(sb.data(), 0, numSeeds * sizeof(int32_t), stream().get()));
        }
    }
    thrust::sequence(policy(), si.begin(), si.end());
    if (thrust::any_of(policy(), sv.begin(), sv.end(), [V] __device__(int64_t v) { return v < 0 || v >= V; })) {
        throw RuntimeException("GNN sampling: a seed is not a vertex of the graph (vertex numbers are 0.." +
                               std::to_string(V - 1) + ").");
    }
    if (thrust::any_of(policy(), sb.begin(), sb.end(), [] __device__(int32_t b) { return b < 0; })) {
        throw RuntimeException("GNN sampling: minibatch numbers must be >= 0.");
    }
    // The bookkeeping and the result hold one entry per minibatch number up to the largest (times hops + 1
    // for the levels): the numbers are bounded by the seeds, so memory is too. There are never more
    // minibatches with a seed than seeds; a larger number only adds empty ones (and 2^31 - 1 overflowed B).
    const int64_t limit = std::min<int64_t>(numSeeds, std::numeric_limits<int32_t>::max());
    if (thrust::any_of(policy(), sb.begin(), sb.end(), [limit] __device__(int32_t b) { return b >= limit; })) {
        throw RuntimeException("GNN sampling: a minibatch number must be below the number of seeds (" +
                               std::to_string(numSeeds) + "); number the minibatches from 0 without large gaps.");
    }
    if (o.weights && csr.numEdges > 0 &&
        thrust::any_of(policy(), o.weights, o.weights + csr.numEdges,
            [] __device__(double x) { return !(x >= 0) || isinf(x); })) {
        throw RuntimeException("GNN sampling: weights must be finite and non-negative.");
    }
    // Finite weights whose sum is not (3 x 1e308): the prefix sums of a vertex are inf from some edge on,
    // and a weighted draw with replacement always takes the last one.
    if (o.weights && csr.numEdges > 0 &&
        !std::isfinite(thrust::reduce(policy(), o.weights, o.weights + csr.numEdges, 0.0))) {
        throw RuntimeException("GNN sampling: the weights are too large, their sum is not finite.");
    }
    for (int32_t k : o.fanouts) {
        if (k == 0) {
            throw RuntimeException("GNN sampling: a fanout of 0 samples nothing; use a positive number or -1 for all.");
        }
    }
    const int32_t B = numSeeds == 0 ? 0 : thrust::reduce(policy(), sb.begin(), sb.end(), 0, thrust::maximum<int32_t>()) + 1;
    result.numBatches = B;

    auto zs = thrust::make_zip_iterator(thrust::make_tuple(sb.begin(), sv.begin(), si.begin()));
    thrust::sort(policy(), zs, zs + numSeeds);
    const int64_t nu = thrust::unique(policy(), zs, zs + numSeeds, EqualBV()) - zs;
    Known known;
    known.b = deviceVector<int32_t>(nu);
    known.v = deviceVector<int64_t>(nu);
    known.local = deviceVector<int64_t>(nu);
    known.level = deviceVector<int32_t>(nu);
    GG_CUDA_CHECK(cudaMemcpyAsync(known.b.data(), sb.data(), nu * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(known.v.data(), sv.data(), nu * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
    GG_CUDA_CHECK(cudaMemsetAsync(known.level.data(), 0, nu * sizeof(int32_t), stream().get()));
    auto nodeCount = deviceVector<int64_t>(B);
    GG_CUDA_CHECK(cudaMemsetAsync(nodeCount.data(), 0, B * sizeof(int64_t), stream().get()));
    Frontier frontier;
    {
        // Order the merged seeds by (batch, first index): that order is their local numbering.
        auto ob = deviceVector<int32_t>(nu);
        auto oi = deviceVector<int64_t>(nu);
        auto ok = deviceVector<int64_t>(nu); // index into known
        GG_CUDA_CHECK(cudaMemcpyAsync(ob.data(), sb.data(), nu * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(oi.data(), si.data(), nu * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
        thrust::sequence(policy(), ok.begin(), ok.end());
        auto zo = thrust::make_zip_iterator(thrust::make_tuple(ob.begin(), oi.begin(), ok.begin()));
        thrust::sort(policy(), zo, zo + nu);
        frontier.b = deviceVector<int32_t>(nu);
        frontier.v = deviceVector<int64_t>(nu);
        frontier.local = deviceVector<int64_t>(nu);
        const int32_t* obp = ob.data();
        const int64_t* okp = ok.data();
        int64_t* klp = known.local.data();
        const int64_t* kvp = known.v.data();
        int32_t* fbp = frontier.b.data();
        int64_t* fvp = frontier.v.data();
        int64_t* flp = frontier.local.data();
        unsigned long long* ncp = reinterpret_cast<unsigned long long*>(nodeCount.data());
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(nu),
            [=] __device__(int64_t p) {
                const int64_t local = p - firstOf(obp, nu, obp[p]);
                klp[okp[p]] = local;
                fbp[p] = obp[p];
                fvp[p] = kvp[okp[p]];
                flp[p] = local;
                atomicAdd(ncp + obp[p], 1ull);
            });
    }

    // Segmented prefix sums for weighted sampling with replacement.
    std::optional<DVec<double>> prefix;
    if (o.weights && o.replace && csr.numEdges > 0) {
        auto seg = deviceVector<int64_t>(csr.numEdges);
        thrust::upper_bound(policy(), csr.offsets + 1, csr.offsets + V + 1, thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(csr.numEdges), seg.begin());
        prefix.emplace(deviceVector<double>(csr.numEdges));
        thrust::inclusive_scan_by_key(policy(), seg.begin(), seg.end(), o.weights, prefix->begin());
    }

    std::vector<HopEdges> hops;
    for (int32_t h = 0; h < H; ++h) {
        const int64_t nf = frontier.size();
        HopEdges out;
        if (nf == 0) {
            hops.push_back(std::move(out));
            continue;
        }
        const int32_t k = o.fanouts[h];
        auto counts = deviceVector<int64_t>(nf);
        countSamples<<<gridFor(nf), kBlock, 0, stream().get()>>>(csr, o.weights, prefix ? prefix->data() : nullptr,
            frontier.v.data(), nf, k, o.replace, counts.data());
        checkLaunch();
        auto offs = offsetsOf(counts);
        const int64_t m = readValue(offs.data() + nf);
        out.pos = deviceVector<int64_t>(m);
        out.b = deviceVector<int32_t>(m);
        out.major = deviceVector<int64_t>(m);
        out.majorLocal = deviceVector<int64_t>(m);
        out.minor = deviceVector<int64_t>(m);
        out.minorLocal = deviceVector<int64_t>(m);
        auto keys = deviceVector<double>(o.weights && !o.replace ? m : 0);
        FillArgs fa{csr, o.weights, prefix ? prefix->data() : nullptr, frontier.b.data(), frontier.v.data(),
            frontier.local.data(), nf, k, o.replace, o.rngSeed, h, offs.data(), out.pos.data(), keys.data(),
            out.b.data(), out.major.data(), out.majorLocal.data(), out.minor.data()};
        fillSamples<<<gridFor(nf), kBlock, 0, stream().get()>>>(fa);
        checkLaunch();

        // Vertices reached for the first time: unique (batch, vertex) not yet known.
        auto cb = deviceVector<int32_t>(m);
        auto cv = deviceVector<int64_t>(m);
        GG_CUDA_CHECK(cudaMemcpyAsync(cb.data(), out.b.data(), m * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(cv.data(), out.minor.data(), m * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
        auto zc = thrust::make_zip_iterator(thrust::make_tuple(cb.begin(), cv.begin()));
        thrust::sort(policy(), zc, zc + m);
        const int64_t nc = thrust::unique(policy(), zc, zc + m, EqualBV()) - zc;
        const int64_t nk = known.size();
        const int32_t* kbp = known.b.data();
        const int64_t* kvp = known.v.data();
        auto nb = deviceVector<int32_t>(nc);
        auto nv = deviceVector<int64_t>(nc);
        auto zn = thrust::make_zip_iterator(thrust::make_tuple(nb.begin(), nv.begin()));
        const int64_t nn = thrust::copy_if(policy(), zc, zc + nc, zn,
                               [=] __device__(const thrust::tuple<int32_t, int64_t>& c) {
                                   return findNode(kbp, kvp, nk, thrust::get<0>(c), thrust::get<1>(c)) < 0;
                               }) -
                           zn;
        Frontier next;
        next.b = deviceVector<int32_t>(nn);
        next.v = deviceVector<int64_t>(nn);
        next.local = deviceVector<int64_t>(nn);
        auto nlev = deviceVector<int32_t>(nn);
        {
            const int32_t* nbp = nb.data();
            const int64_t* nvp = nv.data();
            const int64_t* ncp = nodeCount.data();
            int32_t* xb = next.b.data();
            int64_t* xv = next.v.data();
            int64_t* xl = next.local.data();
            int32_t* xlev = nlev.data();
            const int32_t level = h + 1;
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(nn), [=] __device__(int64_t j) {
                    xb[j] = nbp[j];
                    xv[j] = nvp[j];
                    xl[j] = ncp[nbp[j]] + (j - firstOf(nbp, nn, nbp[j]));
                    xlev[j] = level;
                });
            unsigned long long* nca = reinterpret_cast<unsigned long long*>(nodeCount.data());
            thrust::for_each(policy(), nb.begin(), nb.begin() + nn,
                [=] __device__(int32_t b) { atomicAdd(nca + b, 1ull); });
        }
        Known merged;
        merged.b = deviceVector<int32_t>(nk + nn);
        merged.v = deviceVector<int64_t>(nk + nn);
        merged.local = deviceVector<int64_t>(nk + nn);
        merged.level = deviceVector<int32_t>(nk + nn);
        auto zk = thrust::make_zip_iterator(
            thrust::make_tuple(known.b.begin(), known.v.begin(), known.local.begin(), known.level.begin()));
        auto zx = thrust::make_zip_iterator(
            thrust::make_tuple(next.b.begin(), next.v.begin(), next.local.begin(), nlev.begin()));
        auto zm = thrust::make_zip_iterator(
            thrust::make_tuple(merged.b.begin(), merged.v.begin(), merged.local.begin(), merged.level.begin()));
        thrust::merge(policy(), zk, zk + nk, zx, zx + nn, zm, LessBV());
        known = std::move(merged);
        {
            const int32_t* mb = known.b.data();
            const int64_t* mv = known.v.data();
            const int64_t* ml = known.local.data();
            const int64_t mk = known.size();
            const int32_t* ob = out.b.data();
            const int64_t* om = out.minor.data();
            int64_t* oml = out.minorLocal.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(m),
                [=] __device__(int64_t e) { oml[e] = ml[findNode(mb, mv, mk, ob[e], om[e])]; });
        }
        frontier = std::move(next);
        hops.push_back(std::move(out));
    }

    // ---- edges: all hops, ordered by (batch, hop, major's local number, position)
    {
        std::vector<DVec<int64_t>> pos, maj, majl, min, minl;
        std::vector<DVec<int32_t>> bt, hp;
        for (int32_t h = 0; h < static_cast<int32_t>(hops.size()); ++h) {
            auto& x = hops[h];
            auto hv = deviceVector<int32_t>(x.pos.size());
            thrust::fill(policy(), hv.begin(), hv.end(), h);
            hp.push_back(std::move(hv));
            pos.push_back(std::move(x.pos));
            bt.push_back(std::move(x.b));
            maj.push_back(std::move(x.major));
            majl.push_back(std::move(x.majorLocal));
            min.push_back(std::move(x.minor));
            minl.push_back(std::move(x.minorLocal));
        }
        auto allB = concat(bt);
        const int64_t M = static_cast<int64_t>(allB.size());
        auto perm = deviceVector<int64_t>(M);
        thrust::sequence(policy(), perm.begin(), perm.end());
        thrust::stable_sort_by_key(policy(), allB.begin(), allB.end(), perm.begin());
        result.batch = std::move(allB);
        result.position = gatherBy(perm, concat(pos));
        result.hop = gatherBy(perm, concat(hp));
        result.major = gatherBy(perm, concat(maj));
        result.majorLocal = gatherBy(perm, concat(majl));
        result.minor = gatherBy(perm, concat(min));
        result.minorLocal = gatherBy(perm, concat(minl));
    }

    // ---- renumber map, levels, CSR over the sampled vertices
    result.nodeOffsets = offsetsOf(nodeCount);
    const int64_t N = known.size();
    result.nodes = deviceVector<int64_t>(N);
    const int64_t L = H + 1;
    auto levelCount = deviceVector<int64_t>(static_cast<size_t>(B) * L);
    GG_CUDA_CHECK(cudaMemsetAsync(levelCount.data(), 0, levelCount.size() * sizeof(int64_t), stream().get()));
    {
        const int32_t* kb = known.b.data();
        const int64_t* kv = known.v.data();
        const int64_t* kl = known.local.data();
        const int32_t* klev = known.level.data();
        const int64_t* no = result.nodeOffsets.data();
        int64_t* nodes = result.nodes.data();
        unsigned long long* lc = reinterpret_cast<unsigned long long*>(levelCount.data());
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(N),
            [=] __device__(int64_t x) {
                nodes[no[kb[x]] + kl[x]] = kv[x];
                atomicAdd(lc + static_cast<int64_t>(kb[x]) * L + klev[x], 1ull);
            });
    }
    result.levelOffsets = offsetsOf(levelCount);
    const int64_t M = result.numEdges();
    auto rowOf = deviceVector<int64_t>(M);
    {
        const int32_t* eb = result.batch.data();
        const int64_t* el = result.majorLocal.data();
        const int64_t* no = result.nodeOffsets.data();
        int64_t* r = rowOf.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(M),
            [=] __device__(int64_t e) { r[e] = no[eb[e]] + el[e]; });
    }
    result.majorOffsets = deviceVector<int64_t>(N + 1);
    thrust::lower_bound(policy(), rowOf.begin(), rowOf.end(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(N + 1), result.majorOffsets.begin());
    return result;
}

} // namespace creekdb::ml
