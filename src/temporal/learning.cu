#include "temporal/learning.h"

#include <cmath>

#include <thrust/copy.h>
#include <thrust/extrema.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/unique.h>

#include <cudf/types.hpp>

#include "creekdb/exception.h"
#include "temporal/counter_rng.h"
#include "temporal/detail/device.cuh"
#include "temporal/detail/period_columns.cuh"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
using namespace detail::periods;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

// Edges strictly before tau, and at or after tau - window when window is given.
__device__ TimeWindow pastWindow(int64_t tau, const int64_t* window, int64_t q) {
    return window ? timeRuleWindow(TimeRule::BWD_WINDOW, true, window[q], tau) :
                    timeRuleWindow(TimeRule::BWD, true, 0, tau);
}

} // namespace

std::unique_ptr<cudf::table> temporalDegree(const TemporalGraph& g, const DeviceSeeds& seeds,
    PathDirection dir, double lambda) {
    const int64_t n = seeds.numQueries;
    const TcsrView c = g.get(dir).view();
    const int32_t* v = seeds.v.data();
    const int64_t* tau = seeds.tau.data();
    const int64_t* window = seeds.param("window");
    auto q = deviceVector<int32_t>(n);
    auto count = deviceVector<int64_t>(n);
    auto decayed = deviceVector<double>(n);
    auto last = deviceVector<int64_t>(n);
    auto lastValid = deviceVector<bool>(n);
    int32_t* qp = q.data();
    int64_t* cp = count.data();
    double* dp = decayed.data();
    int64_t* lp = last.data();
    bool* lv = lastValid.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        int64_t lo = 0, hi = 0;
        c.range(v[i], pastWindow(tau[i], window, i), lo, hi);
        double d = 0;
        for (int64_t k = lo; k < hi; ++k) {
            d += exp(-lambda * (static_cast<double>(tau[i]) - static_cast<double>(c.ts[k])));
        }
        qp[i] = static_cast<int32_t>(i);
        cp[i] = hi - lo;
        dp[i] = d;
        lp[i] = hi > lo ? c.ts[hi - 1] : 0;
        lv[i] = hi > lo;
    });
    const auto rows = static_cast<cudf::size_type>(n);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(fixedColumn(cudf::type_id::INT32, q.release(), rows, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT64, count.release(), rows, {}));
    cols.push_back(fixedColumn(cudf::type_id::FLOAT64, decayed.release(), rows, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT64, last.release(), rows, maskFromBools(lastValid)));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::unique_ptr<cudf::table> temporalCommonNeighbors(const TemporalGraph& g,
    const DeviceSeeds& seeds, PathDirection dir) {
    const int64_t* other = seeds.param("other");
    // No seeds: no rows (the empty column uploads as a null pointer; no query reads it).
    if (!other && seeds.numQueries > 0) {
        throw RuntimeException("common neighbours need a seed column 'other'");
    }
    const int64_t n = seeds.numQueries;
    const TcsrView c = g.get(dir).view();
    const int32_t* v = seeds.v.data();
    const int64_t* tau = seeds.tau.data();
    const int64_t* window = seeds.param("window");
    const int32_t numVertices = g.numVertices();
    auto q = deviceVector<int32_t>(n);
    auto count = deviceVector<int64_t>(n);
    auto bad = deviceVector<int32_t>(1);
    GG_CUDA_CHECK(cudaMemsetAsync(bad.data(), 0, sizeof(int32_t), detail::rawStream()));
    int32_t* qp = q.data();
    int64_t* cp = count.data();
    int32_t* bp = bad.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        qp[i] = static_cast<int32_t>(i);
        cp[i] = 0;
        if (other[i] < 0 || other[i] >= numVertices) {
            *bp = 1;
            return;
        }
        const TimeWindow w = pastWindow(tau[i], window, i);
        int64_t ua = 0, ub = 0, va = 0, vb = 0;
        c.range(v[i], w, ua, ub);
        c.range(static_cast<int32_t>(other[i]), w, va, vb);
        int64_t common = 0;
        for (int64_t a = ua; a < ub; ++a) {
            const int32_t x = c.nbr[a];
            bool seen = false;
            for (int64_t b = ua; b < a && !seen; ++b) {
                seen = c.nbr[b] == x;
            }
            if (seen) {
                continue;
            }
            for (int64_t b = va; b < vb; ++b) {
                if (c.nbr[b] == x) {
                    ++common;
                    break;
                }
            }
        }
        cp[i] = common;
    });
    if (detail::readValue(bad.data())) {
        throw RuntimeException("common neighbours: 'other' is not a vertex of the graph");
    }
    const auto rows = static_cast<cudf::size_type>(n);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(fixedColumn(cudf::type_id::INT32, q.release(), rows, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT64, count.release(), rows, {}));
    return std::make_unique<cudf::table>(std::move(cols));
}

namespace {

// A keyed permutation of [0, size): a Feistel network over the next even number of bits, cycle-walking.
// Four rounds, and 24 on domains of at most 256 values: with halves of 2 to 4 bits a round function is one
// of very few, and four of them do not make every order equally likely (6 vertices, 4 candidates, 6000 draws:
// 1610 / 1578 / 1483 / 1329, chi-square 31.8 at 3 degrees of freedom; review 3, B-M8).
__device__ uint64_t keyedPermutation(uint64_t x, uint64_t size, int halfBits, uint64_t key) {
    const uint64_t mask = (uint64_t{1} << halfBits) - 1;
    const uint64_t rounds = halfBits <= 4 ? 24 : 4;
    do {
        uint64_t l = x >> halfBits, r = x & mask;
        for (uint64_t round = 0; round < rounds; ++round) {
            const uint64_t f = splitmix64(key ^ (round << 56) ^ r) & mask;
            const uint64_t next = l ^ f;
            l = r;
            r = next;
        }
        x = (l << halfBits) | r;
    } while (x >= size);
    return x;
}

__device__ int halfBitsOf(uint64_t size) {
    int bits = 2;
    while (bits < 62 && (uint64_t{1} << bits) < size) {
        bits += 2;
    }
    return bits / 2;
}

// First position in sorted[0, n) of a value >= x.
__device__ int64_t lowerBound(const uint64_t* sorted, int64_t n, uint64_t x) {
    int64_t a = 0, b = n;
    while (a < b) {
        const int64_t m = (a + b) / 2;
        if (sorted[m] < x) {
            a = m + 1;
        } else {
            b = m;
        }
    }
    return a;
}

} // namespace

std::unique_ptr<cudf::table> negativeSamples(const TemporalGraph& g, const DeviceSeeds& seeds, NegativeKind kind, int32_t k,
    double histRatio) {
    const int64_t* dst = seeds.param("dst");
    const int64_t* rng = seeds.param("rng_seed");
    const int64_t* first = seeds.param("first_dst");
    const int64_t* last = seeds.param("last_dst");
    const int64_t* split = seeds.param("split");
    if (!dst || !rng) {
        throw RuntimeException("negative sampling needs seed columns 'dst' and 'rng_seed'");
    }
    if (kind == NegativeKind::INDUCTIVE && !split) {
        throw RuntimeException("inductive negative sampling needs seed column 'split'");
    }
    const int64_t queries = seeds.numQueries;
    const int64_t total = queries * k;
    const TcsrView c = g.out.view();
    const int32_t* src = seeds.v.data();
    const int64_t* tau = seeds.tau.data();
    // The default range of destinations, like TGB's: from the smallest to the largest of the data.
    int64_t lowest = 0, highest = -1;
    if (c.numEdges > 0) {
        const auto bounds = thrust::minmax_element(policy(), c.nbr, c.nbr + c.numEdges);
        lowest = detail::readValue(bounds.first);
        highest = detail::readValue(bounds.second);
    }
    // What each source of a query has as destinations: distinct (source, destination) pairs, sorted, with
    // the time of the pair's first edge. A vertex's edges are in time order and the sort is stable.
    auto pairs = deviceVector<uint64_t>(0);
    auto firstTimes = deviceVector<int64_t>(0);
    int64_t numPairs = 0;
    if (kind != NegativeKind::RANDOM && queries > 0) {
        const int64_t numVertices = g.numVertices();
        auto wanted = deviceVector<int8_t>(numVertices);
        int8_t* wantedPtr = wanted.data();
        thrust::fill(policy(), wanted.begin(), wanted.end(), int8_t{0});
        thrust::for_each_n(policy(), counting(), queries, [=] __device__(int64_t i) { wantedPtr[src[i]] = 1; });
        auto counts = deviceVector<int64_t>(numVertices + 1);
        int64_t* countsPtr = counts.data();
        thrust::for_each_n(policy(), counting(), numVertices + 1, [=] __device__(int64_t v) {
            countsPtr[v] = v < numVertices && wantedPtr[v] ? c.end(static_cast<int32_t>(v)) - c.begin(static_cast<int32_t>(v)) : 0;
        });
        thrust::exclusive_scan(policy(), countsPtr, countsPtr + numVertices + 1, countsPtr, int64_t{0});
        const int64_t edges = detail::readValue(countsPtr + numVertices);
        pairs = deviceVector<uint64_t>(edges);
        firstTimes = deviceVector<int64_t>(edges);
        uint64_t* pairsPtr = pairs.data();
        int64_t* timesPtr = firstTimes.data();
        thrust::for_each_n(policy(), counting(), numVertices, [=] __device__(int64_t v) {
            if (!wantedPtr[v]) {
                return;
            }
            const int64_t begin = c.begin(static_cast<int32_t>(v));
            for (int64_t e = begin; e < c.end(static_cast<int32_t>(v)); ++e) {
                pairsPtr[countsPtr[v] + e - begin] = (static_cast<uint64_t>(v) << 32) | static_cast<uint32_t>(c.nbr[e]);
                timesPtr[countsPtr[v] + e - begin] = c.ts[e];
            }
        });
        thrust::stable_sort_by_key(policy(), pairs.begin(), pairs.end(), firstTimes.begin());
        numPairs = thrust::unique_by_key(policy(), pairs.begin(), pairs.end(), firstTimes.begin()).first - pairs.begin();
    }
    const uint64_t* pairPtr = pairs.data();
    const int64_t* timePtr = firstTimes.data();
    const int64_t pairCount = numPairs;
    const bool historical = kind == NegativeKind::HISTORICAL;
    // How many negatives come from the source's own destinations.
    const int64_t poolTarget = historical ? static_cast<int64_t>(k * histRatio) : kind == NegativeKind::INDUCTIVE ? k : 0;
    auto q = deviceVector<int32_t>(total);
    auto j = deviceVector<int32_t>(total);
    auto neg = deviceVector<int32_t>(total);
    int32_t* qp = q.data();
    int32_t* jp = j.data();
    int32_t* np = neg.data();
    thrust::for_each_n(policy(), counting(), queries, [=] __device__(int64_t i) {
        // Destinations of src at exactly this time (the positives of this instant) and dst are forbidden.
        int64_t posLo = 0, posHi = 0;
        c.range(src[i], TimeWindow{tau[i], tau[i]}, posLo, posHi);
        const auto forbidden = [&](int32_t x) {
            if (x == dst[i]) {
                return true;
            }
            for (int64_t e = posLo; e < posHi; ++e) {
                if (c.nbr[e] == x) {
                    return true;
                }
            }
            return false;
        };
        const uint64_t base = static_cast<uint64_t>(src[i]) << 32;
        const int64_t pairLo = pairCount ? lowerBound(pairPtr, pairCount, base) : 0;
        const int64_t pairHi = pairCount ? lowerBound(pairPtr, pairCount, base + (uint64_t{1} << 32)) : 0;
        // HISTORICAL: first seen before the split and before t, so the future stays out. INDUCTIVE: first
        // seen at or after the split.
        const int64_t before = split && split[i] < tau[i] ? split[i] : tau[i];
        const int64_t after = split ? split[i] : INT64_MAX;
        const auto inPool = [&](int64_t at) { return historical ? timePtr[at] < before : timePtr[at] >= after; };
        const auto isPooled = [&](int32_t x) {
            const uint64_t key = base | static_cast<uint32_t>(x);
            const int64_t at = pairLo + lowerBound(pairPtr + pairLo, pairHi - pairLo, key);
            return at < pairHi && pairPtr[at] == key && inPool(at);
        };
        int64_t out = 0;
        const auto emit = [&](int32_t x) {
            const int64_t slot = i * k + out;
            qp[slot] = static_cast<int32_t>(i);
            jp[slot] = static_cast<int32_t>(out);
            np[slot] = x;
            ++out;
        };
        const int64_t numSource = pairHi - pairLo;
        if (poolTarget > 0 && numSource > 0) {
            const int half = halfBitsOf(static_cast<uint64_t>(numSource));
            const uint64_t key = sampleKey(rng[i], i, 1, src[i], tau[i], 0);
            for (int64_t x = 0; x < numSource && out < poolTarget; ++x) {
                const int64_t at = pairLo + static_cast<int64_t>(keyedPermutation(static_cast<uint64_t>(x), static_cast<uint64_t>(numSource), half, key));
                const auto candidate = static_cast<int32_t>(pairPtr[at] & 0xFFFFFFFFull);
                if (inPool(at) && !forbidden(candidate)) {
                    emit(candidate);
                }
            }
        }
        const int64_t from = first && first[i] >= 0 ? first[i] : lowest;
        const int64_t range = (last && last[i] >= 0 ? last[i] : highest) - from + 1;
        if (range > 0) {
            const int half = halfBitsOf(static_cast<uint64_t>(range));
            const uint64_t key = sampleKey(rng[i], i, 0, src[i], tau[i], 0);
            for (int64_t x = 0; x < range && out < k; ++x) {
                const auto candidate = static_cast<int32_t>(from +
                    static_cast<int64_t>(keyedPermutation(static_cast<uint64_t>(x), static_cast<uint64_t>(range), half, key)));
                if (!forbidden(candidate) && !isPooled(candidate)) {
                    emit(candidate);
                }
            }
        }
        for (int64_t slot = out; slot < k; ++slot) {
            qp[i * k + slot] = -1; // no such draw: removed below
        }
    });
    gpu::stream().sync();
    // Queries short of k negatives leave holes: gather the rows with q >= 0.
    auto keep = deviceVector<int64_t>(total);
    int64_t* keepPtr = keep.data();
    const int64_t kept = thrust::copy_if(policy(), counting(), counting(total), keepPtr, [=] __device__(int64_t x) -> bool { return qp[x] >= 0; }) - keepPtr;
    auto q2 = deviceVector<int32_t>(kept);
    auto j2 = deviceVector<int32_t>(kept);
    auto neg2 = deviceVector<int32_t>(kept);
    int32_t* q2p = q2.data();
    int32_t* j2p = j2.data();
    int32_t* n2p = neg2.data();
    thrust::for_each_n(policy(), counting(), kept, [=] __device__(int64_t x) {
        q2p[x] = qp[keepPtr[x]];
        j2p[x] = jp[keepPtr[x]];
        n2p[x] = np[keepPtr[x]];
    });
    const auto rows = static_cast<cudf::size_type>(kept);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(fixedColumn(cudf::type_id::INT32, q2.release(), rows, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT32, j2.release(), rows, {}));
    cols.push_back(fixedColumn(cudf::type_id::INT32, neg2.release(), rows, {}));
    return std::make_unique<cudf::table>(std::move(cols));
}

namespace {

// Device version of TemporalStats::fraction.
struct Fraction {
    const int64_t* qs;
    int q;

    __device__ double cdf(int64_t x) const {
        if (x < qs[0]) {
            return 0;
        }
        if (x >= qs[q - 1]) {
            return 1;
        }
        int a = 0, b = q;
        while (a < b) { // upper_bound
            const int m = (a + b) / 2;
            if (qs[m] <= x) {
                a = m + 1;
            } else {
                b = m;
            }
        }
        const int j = a - 1;
        const double span = static_cast<double>(qs[j + 1]) - static_cast<double>(qs[j]);
        double frac = span > 0 ? (static_cast<double>(x) - static_cast<double>(qs[j]) + 1) / span : 1;
        frac = frac < 1 ? frac : 1;
        const double r = (j + frac) / (q - 1);
        return r < 1 ? r : 1;
    }
    __device__ double operator()(int64_t lo, int64_t hi) const {
        if (lo > hi) {
            return 0;
        }
        const double lower = lo == INT64_MIN ? 0 : cdf(lo - 1);
        const double f = cdf(hi) - lower;
        return f > 0 ? f : 0;
    }
};

} // namespace

double estimateExpandRows(const TemporalGraph& g, const TemporalStats& stats, const Frontier& f,
    const Step& step, const DeviceSeeds& seeds) {
    const int64_t n = f.size();
    if (n == 0 || stats.quantiles.size() < 2) {
        return 0;
    }
    auto lo = deviceVector<int64_t>(n);
    auto hi = deviceVector<int64_t>(n);
    OpContext ctx{&g, &seeds, false, nullptr};
    stepWindows(f, step, ctx, lo.data(), hi.data());
    auto qs = detail::toDevice(stats.quantiles.data(), stats.quantiles.size());
    const Fraction frac{qs.data(), static_cast<int>(stats.quantiles.size())};
    const int64_t* rowPtr = g.get(step.dir).view().rowPtr;
    const int32_t* v = f.v.data();
    const int64_t* lp = lo.data();
    const int64_t* hp = hi.data();
    const double est = thrust::transform_reduce(policy(), counting(), counting(n),
        [=] __device__(int64_t i) -> double {
            const double deg = static_cast<double>(rowPtr[v[i] + 1] - rowPtr[v[i]]);
            return deg * frac(lp[i], hp[i]);
        },
        0.0, thrust::plus<double>());
    return est;
}

} // namespace creekdb::temporal
