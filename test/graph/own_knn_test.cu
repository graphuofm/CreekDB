// Our brute-force k-NN (graph/own_knn.h) against cuVS's brute force (through the cuVS plug-in, when it is
// built) and against a host reference: the three metrics, with and without a filter, k edge cases, ties, zero
// and NaN vectors, and a small workspace (several query batches and row chunks). Timing on request:
// CREEKDB_OWNKNN_TIMING=1.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <set>

#include <thrust/for_each.h>

#include "graph/detail/device_utils.cuh"
#include "graph/own_knn.h"
#include "plugins/loader.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

class OwnKnnTest : public GraphTest {};

bool havePlugin() {
    static const bool have = plugins::available("cuvs");
    return have;
}

creekdb_plugin_stream pluginStream() {
    return static_cast<creekdb_plugin_stream>(gpu::stream().get());
}

int pluginMetric(KnnMetric m) {
    return m == KnnMetric::COSINE ? CREEKDB_VECTOR_COSINE
         : m == KnnMetric::INNER_PRODUCT ? CREEKDB_VECTOR_INNER_PRODUCT
                                         : CREEKDB_VECTOR_L2;
}

const char* name(KnnMetric m) {
    return m == KnnMetric::COSINE ? "cosine" : m == KnnMetric::INNER_PRODUCT ? "inner product" : "L2";
}

// The ranking distance in double (smaller is nearer), as own_knn.h defines it.
double distance(const std::vector<float>& a, int64_t qa, const std::vector<float>& b, int64_t rb, int64_t dim,
    KnnMetric m) {
    double dot = 0, na = 0, nb = 0, sq = 0;
    for (int64_t j = 0; j < dim; j++) {
        double x = a[qa * dim + j], y = b[rb * dim + j];
        dot += x * y;
        na += x * x;
        nb += y * y;
        sq += (x - y) * (x - y);
    }
    switch (m) {
    case KnnMetric::L2: return sq;
    case KnnMetric::INNER_PRODUCT: return -dot;
    default: {
        double denom = std::sqrt(na) * std::sqrt(nb);
        return denom > 0 ? 1 - dot / denom : 1.0;
    }
    }
}

struct Set {
    int64_t n = 0, dim = 0;
    std::vector<float> data;
    rmm::device_uvector<float> device = detail::deviceVector<float>(0);
    rmm::device_uvector<float> norms = detail::deviceVector<float>(0);
};

Set makeSet(std::vector<float> host, int64_t dim) {
    Set s;
    s.dim = dim;
    s.n = static_cast<int64_t>(host.size()) / dim;
    s.data = std::move(host);
    s.device = toDevice(s.data);
    s.norms = knnSquaredNorms(s.device.data(), s.n, dim);
    return s;
}

std::vector<float> randomRows(std::mt19937& rng, int64_t rows, int64_t dim) {
    std::normal_distribution<float> normal;
    std::vector<float> v(rows * dim);
    for (auto& x : v) x = normal(rng);
    return v;
}

// Bitset over n rows from a keep vector.
std::vector<uint32_t> bitset(const std::vector<uint8_t>& keep) {
    std::vector<uint32_t> bits((keep.size() + 31) / 32, 0);
    for (size_t i = 0; i < keep.size(); i++)
        if (keep[i]) bits[i / 32] |= 1u << (i % 32);
    return bits;
}

std::vector<int64_t> own(const Set& s, KnnMetric m, const std::vector<float>& queries, int64_t k,
    const std::vector<uint32_t>* filter, int64_t workspace = int64_t{128} << 20) {
    const int64_t numQueries = static_cast<int64_t>(queries.size()) / s.dim;
    auto q = toDevice(queries);
    auto bits = toDevice(filter ? *filter : std::vector<uint32_t>{});
    auto out = detail::deviceVector<int64_t>(numQueries * k);
    bruteForceKnn(s.device.data(), s.norms.data(), s.n, s.dim, m, q.data(), numQueries, k,
        filter ? bits.data() : nullptr, out.data(), workspace);
    return toHost(out.data(), out.size());
}

std::vector<int64_t> cuvs(const Set& s, KnnMetric m, const std::vector<float>& queries, int64_t k,
    const std::vector<uint32_t>* filter) {
    const auto& api = plugins::cuvs("own_knn_test");
    const int64_t numQueries = static_cast<int64_t>(queries.size()) / s.dim;
    auto q = toDevice(queries);
    auto bits = toDevice(filter ? *filter : std::vector<uint32_t>{});
    auto out = detail::deviceVector<int64_t>(numQueries * k);
    void* index = nullptr;
    plugins::Error error;
    plugins::check(api.brute_force_build(pluginStream(), s.device.data(), s.n, s.dim, pluginMetric(m), &index,
                       error.get()),
        error, "build");
    plugins::check(api.search(pluginStream(), index, q.data(), numQueries, s.dim, k, filter ? bits.data() : nullptr,
                       0, 0, out.data(), error.get()),
        error, "search");
    api.destroy(index);
    auto host = toHost(out.data(), out.size());
    // cuVS may fill the slots past the rows that pass with anything: they are no answer.
    for (auto& r : host) {
        if (r < 0 || r >= s.n || (filter && !(((*filter)[r / 32] >> (r % 32)) & 1u))) r = -1;
    }
    return host;
}

// The k exact nearest of every query on the host: distance in double, ties by row; -1 past the rows that pass.
std::vector<int64_t> reference(const Set& s, KnnMetric m, const std::vector<float>& queries, int64_t k,
    const std::vector<uint32_t>* filter) {
    const int64_t numQueries = static_cast<int64_t>(queries.size()) / s.dim;
    std::vector<int64_t> out(numQueries * k, -1);
    for (int64_t q = 0; q < numQueries; q++) {
        std::vector<std::pair<double, int64_t>> all;
        for (int64_t r = 0; r < s.n; r++) {
            if (filter && !(((*filter)[r / 32] >> (r % 32)) & 1u)) continue;
            double d = distance(queries, q, s.data, r, s.dim, m);
            all.push_back({std::isnan(d) ? std::numeric_limits<double>::max() : d, r});
        }
        std::sort(all.begin(), all.end());
        for (int64_t j = 0; j < k && j < int64_t(all.size()); j++) out[q * k + j] = all[j].second;
    }
    return out;
}

// Same answer per query: as many rows, and the same sorted exact distances (float rounding may pick a different
// row among near-ties at the k-th place, never a farther one). The rows we return are distinct and pass.
void expectSame(const Set& s, KnnMetric m, const std::vector<float>& queries, int64_t k,
    const std::vector<uint32_t>* filter, const std::vector<int64_t>& got, const std::vector<int64_t>& want,
    const std::string& what) {
    SCOPED_TRACE(what);
    const int64_t numQueries = static_cast<int64_t>(queries.size()) / s.dim;
    ASSERT_EQ(got.size(), size_t(numQueries * k));
    ASSERT_EQ(want.size(), got.size());
    int64_t reported = 0;
    for (int64_t q = 0; q < numQueries; q++) {
        std::vector<double> dg, dw;
        std::set<int64_t> seen;
        for (int64_t j = 0; j < k; j++) {
            int64_t r = got[q * k + j];
            if (r >= 0) {
                ASSERT_LT(r, s.n);
                EXPECT_TRUE(seen.insert(r).second) << "row " << r << " twice, query " << q;
                if (filter) EXPECT_TRUE(((*filter)[r / 32] >> (r % 32)) & 1u) << "row " << r << " is filtered out";
                dg.push_back(distance(queries, q, s.data, r, s.dim, m));
            }
            if (want[q * k + j] >= 0) dw.push_back(distance(queries, q, s.data, want[q * k + j], s.dim, m));
        }
        ASSERT_EQ(dg.size(), dw.size()) << "query " << q;
        std::sort(dg.begin(), dg.end());
        std::sort(dw.begin(), dw.end());
        for (size_t j = 0; j < dg.size(); j++) {
            const double tolerance = 1e-4 * std::max(1.0, std::abs(dw[j]));
            if (std::abs(dg[j] - dw[j]) > tolerance && reported++ < 5) {
                ADD_FAILURE() << "query " << q << " rank " << j << ": " << dg[j] << " vs " << dw[j];
            }
        }
    }
    EXPECT_EQ(reported, 0);
}

// Uniform rows in [-0.5, 0.5) generated on the GPU (no 512 MB host copy).
rmm::device_uvector<float> deviceRandomRows(int64_t n, int64_t dim) {
    auto data = detail::deviceVector<float>(n * dim);
    float* p = data.data();
    thrust::for_each(detail::policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n * dim), [p] __device__(int64_t i) {
            uint64_t x = (static_cast<uint64_t>(i) + 1) * 0x9E3779B97F4A7C15ull;
            x ^= x >> 31;
            x *= 0xBF58476D1CE4E5B9ull;
            x ^= x >> 29;
            p[i] = static_cast<float>(x & 0xFFFFFF) / float(0x1000000) - 0.5f;
        });
    return data;
}

} // namespace

// Random sets, all three metrics, with and without filters, against cuVS's brute force and the host.
TEST_F(OwnKnnTest, MatchesCuvsAndHost) {
    if (!havePlugin()) std::printf("  (cuVS plug-in not built: host reference only)\n");
    std::mt19937 rng(11);
    struct Case {
        int64_t n, dim, queries;
    };
    for (Case c : {Case{1000, 16, 7}, Case{5000, 13, 33}, Case{20000, 128, 5}, Case{9000, 3, 130}}) {
        Set s = makeSet(randomRows(rng, c.n, c.dim), c.dim);
        auto queries = randomRows(rng, c.queries, c.dim);
        std::vector<uint8_t> third(c.n), few(c.n, 0), none(c.n, 0);
        for (auto& x : third) x = rng() % 3 != 0;
        for (int i = 0; i < 5; i++) few[rng() % c.n] = 1;
        const auto bitsThird = bitset(third), bitsFew = bitset(few), bitsNone = bitset(none);
        for (KnnMetric m : {KnnMetric::L2, KnnMetric::INNER_PRODUCT, KnnMetric::COSINE}) {
            for (const std::vector<uint32_t>* filter : {(const std::vector<uint32_t>*)nullptr, &bitsThird, &bitsFew,
                     &bitsNone}) {
                for (int64_t k : {int64_t{1}, int64_t{10}, int64_t{100}}) {
                    const std::string what = std::string(name(m)) + " n " + std::to_string(c.n) + " dim " +
                                             std::to_string(c.dim) + " k " + std::to_string(k) + " filter " +
                                             (filter == nullptr ? "none" : filter == &bitsThird ? "2/3"
                                                                       : filter == &bitsFew     ? "5 rows"
                                                                                                : "empty");
                    auto got = own(s, m, queries, k, filter);
                    auto host = reference(s, m, queries, k, filter);
                    expectSame(s, m, queries, k, filter, got, host, what + " vs host");
                    if (havePlugin() && filter != &bitsNone && !(filter == &bitsFew && k > 1)) {
                        // cuVS 26.10's brute force, given a filter that passes fewer rows than k, returns fewer of
                        // them than pass, the other slots index 0 at distance 0 (often none of them: called
                        // directly in cuvs_filter_repro.cu): the case is checked against the host only.
                        expectSame(s, m, queries, k, filter, got, cuvs(s, m, queries, k, filter), what + " vs cuVS");
                    }
                }
            }
        }
    }
}

// k equal to n, k above n (slots past the rows are -1), a k large enough for the reduction rounds out of shared
// memory, and a workspace so small that queries go in several batches and rows in several chunks: the same
// rows as with the default workspace.
TEST_F(OwnKnnTest, KEdgeCasesAndSmallWorkspace) {
    std::mt19937 rng(12);
    const int64_t n = 20000, dim = 24;
    Set s = makeSet(randomRows(rng, n, dim), dim);
    auto queries = randomRows(rng, 9, dim);
    std::vector<uint8_t> keep(n);
    for (auto& x : keep) x = rng() % 2;
    const auto bits = bitset(keep);
    for (KnnMetric m : {KnnMetric::L2, KnnMetric::INNER_PRODUCT, KnnMetric::COSINE}) {
        for (int64_t k : {int64_t{2049}, int64_t{3000}, n, n + 7}) {
            for (const std::vector<uint32_t>* filter : {(const std::vector<uint32_t>*)nullptr, &bits}) {
                const std::string what = std::string(name(m)) + " k " + std::to_string(k) + (filter ? " filtered" : "");
                auto got = own(s, m, queries, k, filter);
                expectSame(s, m, queries, k, filter, got, reference(s, m, queries, k, filter), what);
                if (havePlugin() && k <= n && k <= 2049) {
                    expectSame(s, m, queries, k, filter, got, cuvs(s, m, queries, k, filter), what + " vs cuVS");
                }
            }
        }
        for (int64_t k : {int64_t{1}, int64_t{10}, int64_t{700}}) {
            auto small = own(s, m, queries, k, &bits, int64_t{256} << 10);
            auto normal = own(s, m, queries, k, &bits);
            for (size_t q = 0; q < 9; q++) {
                std::set<int64_t> a(small.begin() + q * k, small.begin() + (q + 1) * k);
                std::set<int64_t> b(normal.begin() + q * k, normal.begin() + (q + 1) * k);
                EXPECT_EQ(a, b) << name(m) << " k " << k << " query " << q;
            }
        }
    }
    // Nothing indexed, and a k above a tiny n.
    Set tiny = makeSet({1, 0, 0, 1}, 2);
    auto r = own(tiny, KnnMetric::L2, {1, 0}, 5, nullptr);
    std::multiset<int64_t> got(r.begin(), r.end());
    EXPECT_EQ(got, (std::multiset<int64_t>{-1, -1, -1, 0, 1}));
}

// Equal distances go to the lower row; zero vectors have cosine similarity 0 (distance 1), NaN rows rank after
// every number (cosine: a NaN norm counts as a zero vector, as the exact re-score does).
TEST_F(OwnKnnTest, TiesZeroAndNaN) {
    const int64_t dim = 4;
    // 10 000 equal rows (several segments) and one nearer row in the middle (by L2 and by inner product).
    std::vector<float> rows;
    for (int i = 0; i < 10000; i++) rows.insert(rows.end(), {2, 2, 2, 2});
    for (int j = 0; j < 4; j++) rows[5000 * dim + j] = float(j + 1);
    Set equal = makeSet(rows, dim);
    std::vector<uint8_t> keep(10000, 1);
    for (int i = 0; i < 100; i += 2) keep[i] = 0;
    const auto bits = bitset(keep);
    for (KnnMetric m : {KnnMetric::L2, KnnMetric::INNER_PRODUCT}) {
        auto r = own(equal, m, {1, 2, 3, 4}, 6, nullptr);
        std::sort(r.begin(), r.end());
        EXPECT_EQ(r, (std::vector<int64_t>{0, 1, 2, 3, 4, 5000})) << name(m);
        r = own(equal, m, {1, 2, 3, 4}, 4, &bits);
        std::sort(r.begin(), r.end());
        EXPECT_EQ(r, (std::vector<int64_t>{1, 3, 5, 5000})) << name(m);
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Set odd = makeSet({0, 0, 0, 0, /**/ nan, 1, 1, 1, /**/ 1, 1, 1, 1, /**/ -1, -1, -1, -1, /**/ 2, 0, 0, 0}, dim);
    // Cosine: row 2 (similarity 1), row 4 (0.5), rows 0 and 1 (zero, NaN: distance 1), row 3 last.
    auto r = own(odd, KnnMetric::COSINE, {1, 1, 1, 1}, 5, nullptr);
    std::vector<int64_t> four(r.begin(), r.end());
    std::sort(four.begin(), four.end());
    EXPECT_EQ(four, (std::vector<int64_t>{0, 1, 2, 3, 4}));
    r = own(odd, KnnMetric::COSINE, {1, 1, 1, 1}, 4, nullptr);
    std::sort(r.begin(), r.end());
    EXPECT_EQ(r, (std::vector<int64_t>{0, 1, 2, 4}));
    // A zero query: every row at distance 1; the lowest rows win the tie.
    r = own(odd, KnnMetric::COSINE, {0, 0, 0, 0}, 2, nullptr);
    std::sort(r.begin(), r.end());
    EXPECT_EQ(r, (std::vector<int64_t>{0, 1}));
    // L2 and inner product: the NaN row comes last, after every number.
    for (KnnMetric m : {KnnMetric::L2, KnnMetric::INNER_PRODUCT}) {
        r = own(odd, m, {1, 1, 1, 1}, 4, nullptr);
        EXPECT_EQ(std::count(r.begin(), r.end(), 1), 0) << name(m);
        r = own(odd, m, {1, 1, 1, 1}, 5, nullptr);
        EXPECT_EQ(std::count(r.begin(), r.end(), 1), 1) << name(m);
    }
}

// Review ownknn #1: L2 in the expanded form |q|^2 + |x|^2 - 2 q.x lost every near neighbour of a large vector
// (all five keys below were 0 in float, and row 0 came back). Computed directly, row 4 is found.
TEST_F(OwnKnnTest, L2NearNeighboursOfLargeVectors) {
    Set s = makeSet({10000, 0, 10000.25f, 0, 10000.5f, 0, 10000.75f, 0, 10001, 0}, 2);
    EXPECT_EQ(own(s, KnnMetric::L2, {10001, 0}, 1, nullptr), (std::vector<int64_t>{4}));
    auto two = own(s, KnnMetric::L2, {10000.3f, 0}, 2, nullptr);
    std::sort(two.begin(), two.end());
    EXPECT_EQ(two, (std::vector<int64_t>{1, 2}));
}

// Review ownknn #2: the rows of a query do not depend on the other queries of the call or on the workspace. Every
// row is a permutation of the same 64 values, so against a constant query all distances are equal in exact
// arithmetic and float rounding alone orders them: a kernel that summed in another order would pick other rows.
TEST_F(OwnKnnTest, SameRowsWhateverTheBatchOrWorkspace) {
    std::mt19937 rng(21);
    const int64_t n = 3000, dim = 64, k = 10;
    std::normal_distribution<float> normal;
    std::vector<float> values(dim), rows;
    for (auto& v : values) v = normal(rng);
    for (int64_t r = 0; r < n; r++) {
        std::shuffle(values.begin(), values.end(), rng);
        rows.insert(rows.end(), values.begin(), values.end());
    }
    Set s = makeSet(rows, dim);
    std::vector<float> probe(dim, 0.37f);
    {
        // The test can see a change of order: the 10 nearest by float L2 summed in order differ from those summed
        // as the old few-query kernel did (32 strided partial sums, then a butterfly).
        auto top = [&](bool strided) {
            std::vector<std::pair<float, int64_t>> d;
            for (int64_t r = 0; r < n; r++) {
                float part[32] = {0};
                float seq = 0;
                for (int64_t j = 0; j < dim; j++) {
                    const float diff = probe[j] - rows[r * dim + j];
                    seq = std::fma(diff, diff, seq);
                    part[j % 32] = std::fma(diff, diff, part[j % 32]);
                }
                for (int o = 16; o > 0; o >>= 1)
                    for (int l = 0; l < o; l++) part[l] += part[l + o];
                d.push_back({strided ? part[0] : seq, r});
            }
            std::sort(d.begin(), d.end());
            std::set<int64_t> out;
            for (int64_t j = 0; j < k; j++) out.insert(d[j].second);
            return out;
        };
        ASSERT_NE(top(false), top(true)) << "the data does not tell summation orders apart";
    }
    auto others = randomRows(rng, 19, dim);
    for (KnnMetric m : {KnnMetric::L2, KnnMetric::INNER_PRODUCT, KnnMetric::COSINE}) {
        auto alone = own(s, m, probe, k, nullptr);
        std::sort(alone.begin(), alone.end());
        for (int64_t batch : {int64_t{2}, int64_t{5}, int64_t{20}}) {
            for (int64_t at : {int64_t{0}, batch - 1}) {
                std::vector<float> queries;
                for (int64_t i = 0, o = 0; i < batch; i++) {
                    if (i == at) {
                        queries.insert(queries.end(), probe.begin(), probe.end());
                    } else {
                        queries.insert(queries.end(), others.begin() + o * dim, others.begin() + (o + 1) * dim);
                        o++;
                    }
                }
                for (int64_t workspace : {int64_t{128} << 20, int64_t{64} << 10}) {
                    auto all = own(s, m, queries, k, nullptr, workspace);
                    std::vector<int64_t> got(all.begin() + at * k, all.begin() + (at + 1) * k);
                    std::sort(got.begin(), got.end());
                    EXPECT_EQ(got, alone) << name(m) << " batch " << batch << " at " << at << " workspace " << workspace;
                }
            }
        }
    }
}

// Review ownknn #3: the workspace stays within its bound for a large k over many rows (it used to grow with
// the number of segments: about 180 MB for 30M rows and k 2048, in chunks of 4096 rows).
TEST_F(OwnKnnTest, WorkspaceStaysBounded) {
    const int64_t limit = int64_t{128} << 20;
    for (int64_t n : {int64_t{1000}, int64_t{1000000}, int64_t{30000000}, int64_t{2000000000}}) {
        for (int64_t queries : {int64_t{1}, int64_t{100}, int64_t{100000}}) {
            for (int64_t k : {int64_t{1}, int64_t{10}, int64_t{100}, int64_t{2048}, int64_t{2049}, int64_t{100000}}) {
                const KnnPlan p = knnPlan(n, queries, k, limit);
                SCOPED_TRACE(testing::Message() << "n " << n << " queries " << queries << " k " << k);
                EXPECT_LE(p.bytes, limit);
                EXPECT_EQ(p.chunk % p.segLen, 0);
                EXPECT_GE(p.batch, 1);
                if (k <= 2048 && n >= 1000000 && queries == 1) EXPECT_GE(p.chunk, 1000000) << "chunks too short";
            }
        }
    }
    const KnnPlan p = knnPlan(30000000, 1, 2048, limit);
    EXPECT_GE(p.chunk, int64_t{10} << 20);
}

// Review ownknn #5: several merge rounds after a chunk (k = 100 over 200,000 rows: 49 segments' winners, 4,900
// candidates, more than one segment of 4,096), against the host and cuVS.
TEST_F(OwnKnnTest, SeveralMergeRounds) {
    std::mt19937 rng(22);
    const int64_t n = 200000, dim = 8, k = 100;
    const KnnPlan plan = knnPlan(n, 3, k);
    ASSERT_GE(plan.rounds, 2);
    ASSERT_GE(plan.chunk, n);
    Set s = makeSet(randomRows(rng, n, dim), dim);
    auto queries = randomRows(rng, 3, dim);
    std::vector<uint8_t> keep(n);
    for (auto& x : keep) x = rng() % 4 != 0;
    const auto bits = bitset(keep);
    for (KnnMetric m : {KnnMetric::L2, KnnMetric::INNER_PRODUCT, KnnMetric::COSINE}) {
        for (const std::vector<uint32_t>* filter : {(const std::vector<uint32_t>*)nullptr, &bits}) {
            const std::string what = std::string(name(m)) + (filter ? " filtered" : "");
            auto got = own(s, m, queries, k, filter);
            expectSame(s, m, queries, k, filter, got, reference(s, m, queries, k, filter), what + " vs host");
            if (havePlugin()) expectSame(s, m, queries, k, filter, got, cuvs(s, m, queries, k, filter), what + " vs cuVS");
        }
    }
}

// CREEKDB_OWNKNN_TIMING=1: n = 1,000,000 (or CREEKDB_OWNKNN_N) x 128 floats, k = 10, against cuVS's brute force.
TEST_F(OwnKnnTest, Timing) {
    const char* on = std::getenv("CREEKDB_OWNKNN_TIMING");
    if (on == nullptr || std::string(on) != "1") GTEST_SKIP() << "set CREEKDB_OWNKNN_TIMING=1";
    const char* nEnv = std::getenv("CREEKDB_OWNKNN_N");
    const int64_t n = nEnv ? std::atoll(nEnv) : 1000000, dim = 128, k = 10;
    auto data = deviceRandomRows(n, dim);
    auto norms = knnSquaredNorms(data.data(), n, dim);
    std::mt19937 rng(13);
    auto timeIt = [&](auto&& f) {
        f();
        gpu::stream().sync();
        const int reps = 5;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; i++) f();
        gpu::stream().sync();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    void* index = nullptr;
    const creekdb_cuvs_api* api = havePlugin() ? &plugins::cuvs("own_knn_test") : nullptr;
    for (KnnMetric m : {KnnMetric::L2, KnnMetric::COSINE}) {
        if (api) {
            plugins::Error error;
            plugins::check(api->brute_force_build(pluginStream(), data.data(), n, dim, pluginMetric(m), &index, error.get()),
                error, "build");
        }
        for (int64_t numQueries : {int64_t{1}, int64_t{10}, int64_t{100}, int64_t{1000}}) {
            auto queries = toDevice(randomRows(rng, numQueries, dim));
            auto a = detail::deviceVector<int64_t>(numQueries * k);
            auto b = detail::deviceVector<int64_t>(numQueries * k);
            double ownMs = timeIt([&] {
                bruteForceKnn(data.data(), norms.data(), n, dim, m, queries.data(), numQueries, k, nullptr, a.data());
            });
            double theirMs = -1;
            int64_t same = 0;
            if (api) {
                theirMs = timeIt([&] {
                    plugins::Error error;
                    plugins::check(api->search(pluginStream(), index, queries.data(), numQueries, dim, k, nullptr, 0, 0,
                                       b.data(), error.get()),
                        error, "search");
                });
                auto ha = toHost(a.data(), a.size()), hb = toHost(b.data(), b.size());
                for (int64_t q = 0; q < numQueries; q++) {
                    std::set<int64_t> x(ha.begin() + q * k, ha.begin() + (q + 1) * k);
                    for (int64_t j = 0; j < k; j++) same += x.count(hb[q * k + j]);
                }
            }
            std::printf("  n %lld dim %lld k %lld %-7s queries %5lld: own %9.3f ms   cuVS %9.3f ms   ratio %.2f   "
                        "same rows %.4f\n",
                (long long)n, (long long)dim, (long long)k, name(m), (long long)numQueries, ownMs, theirMs,
                theirMs > 0 ? ownMs / theirMs : 0.0, api ? double(same) / double(numQueries * k) : 0.0);
        }
        if (api) {
            api->destroy(index);
            index = nullptr;
        }
    }
}
