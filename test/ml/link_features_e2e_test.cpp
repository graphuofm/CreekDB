// ML-05 end to end: LINK_FEATURES, LINK_NEGATIVE_SAMPLES and NODE_DEGREE_FEATURES on a
// non-temporal projected graph, against a brute-force host reference.

#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "ml_util.h"

using namespace creekdb;
using creekdb::mltest::asDouble;
using creekdb::mltest::asInt;

namespace {

class LinkFeaturesE2E : public mltest::MlE2E {
protected:
    static constexpr int N = 60;
    std::vector<std::pair<int, int>> edges_;

    void SetUp() override {
        mltest::MlE2E::SetUp();
        run("CREATE NODE TABLE V(id INT64, PRIMARY KEY(id)); CREATE REL TABLE E(FROM V TO V);");
        run("UNWIND range(0, " + std::to_string(N - 1) + ") AS i CREATE (:V {id: i});");
        std::mt19937 rng(17);
        std::set<std::pair<int, int>> seen;
        while (edges_.size() < 300) {
            int a = static_cast<int>(rng() % N), b = static_cast<int>(rng() % N);
            if (a == b || !seen.insert({a, b}).second) continue;
            edges_.push_back({a, b});
        }
        edges_.push_back(edges_[0]); // one parallel edge: degrees count it, neighbour sets do not
        std::string list;
        for (auto [a, b] : edges_) list += (list.empty() ? "" : ", ") + ("[" + std::to_string(a) + ", " + std::to_string(b) + "]");
        run("UNWIND [" + list + "] AS e MATCH (a:V {id: e[1]}), (b:V {id: e[2]}) CREATE (a)-[:E]->(b);");
        run("CALL PROJECT_GRAPH('G', ['V'], ['E']);");
    }
    std::map<int, std::multiset<int>> out() const {
        std::map<int, std::multiset<int>> m;
        for (auto [a, b] : edges_) m[a].insert(b);
        return m;
    }
    std::map<int, std::multiset<int>> in() const {
        std::map<int, std::multiset<int>> m;
        for (auto [a, b] : edges_) m[b].insert(a);
        return m;
    }
};

TEST_F(LinkFeaturesE2E, FeaturesMatchBruteForce) {
    // Node offsets are the ids (created in order), so pairs can be given as vertex numbers.
    std::vector<std::pair<int, int>> pairs;
    std::mt19937 rng(5);
    for (int i = 0; i < 80; ++i) pairs.push_back({static_cast<int>(rng() % N), static_cast<int>(rng() % N)});
    pairs.push_back({edges_[0].first, edges_[0].first});
    std::string list;
    for (auto [a, b] : pairs) list += (list.empty() ? "" : ", ") + ("[" + std::to_string(a) + ", " + std::to_string(b) + "]");
    for (const std::string dir : {"OUT", "IN"}) {
        auto adj = dir == "OUT" ? out() : in();
        auto rows = values("CALL LINK_FEATURES('G', [" + list + "], direction := '" + dir +
                           "') RETURN src.id, dst.id, common_neighbors, jaccard, preferential_attachment, degree_src, degree_dst");
        ASSERT_EQ(rows.size(), pairs.size());
        for (size_t i = 0; i < pairs.size(); ++i) {
            auto [u, w] = pairs[i];
            std::set<int> nu(adj[u].begin(), adj[u].end()), nw(adj[w].begin(), adj[w].end());
            int64_t common = 0;
            for (int x : nu) common += nw.count(x);
            const int64_t uni = static_cast<int64_t>(nu.size() + nw.size()) - common;
            const auto du = static_cast<int64_t>(adj[u].size()), dw = static_cast<int64_t>(adj[w].size());
            EXPECT_EQ(asInt(rows[i][0]), u);
            EXPECT_EQ(asInt(rows[i][1]), w);
            EXPECT_EQ(asInt(rows[i][2]), common) << dir << " pair " << i;
            EXPECT_NEAR(asDouble(rows[i][3]), uni ? double(common) / double(uni) : 0.0, 1e-12) << dir << " pair " << i;
            EXPECT_EQ(asInt(rows[i][4]), du * dw);
            EXPECT_EQ(asInt(rows[i][5]), du);
            EXPECT_EQ(asInt(rows[i][6]), dw);
        }
    }
    // Per node: degrees with multiplicity, distinct out-neighbours.
    auto o = out(), n = in();
    auto rows = values("CALL NODE_DEGREE_FEATURES('G') RETURN node.id, out_degree, in_degree, neighbors ORDER BY node.id");
    ASSERT_EQ(rows.size(), static_cast<size_t>(N));
    for (int v = 0; v < N; ++v) {
        EXPECT_EQ(asInt(rows[v][1]), static_cast<int64_t>(o[v].size()));
        EXPECT_EQ(asInt(rows[v][2]), static_cast<int64_t>(n[v].size()));
        EXPECT_EQ(asInt(rows[v][3]), static_cast<int64_t>(std::set<int>(o[v].begin(), o[v].end()).size()));
    }
}

TEST_F(LinkFeaturesE2E, NegativeSamplesAreNonEdgesUniformly) {
    auto adj = out();
    // The positives: every edge of a few sources, each asking for 5 negatives.
    std::vector<std::pair<int, int>> pairs;
    for (auto [a, b] : edges_) {
        if (a < 6) pairs.push_back({a, b});
    }
    std::string list;
    for (auto [a, b] : pairs) list += (list.empty() ? "" : ", ") + ("[" + std::to_string(a) + ", " + std::to_string(b) + "]");
    const int k = 5;
    auto rows = values("CALL LINK_NEGATIVE_SAMPLES('G', [" + list + "], " + std::to_string(k) +
                       ", rng_seed := 3) RETURN pair, j, src.id, neg.id ORDER BY pair, j");
    std::map<int64_t, std::vector<int64_t>> negs;
    for (auto& r : rows) {
        const int64_t p = asInt(r[0]), j = asInt(r[1]), s = asInt(r[2]), x = asInt(r[3]);
        ASSERT_LT(p, static_cast<int64_t>(pairs.size()));
        EXPECT_EQ(j, static_cast<int64_t>(negs[p].size())) << "j counts 0, 1, ...";
        EXPECT_EQ(s, pairs[p].first);
        EXPECT_NE(x, s) << "no self-pairs";
        EXPECT_EQ(adj[static_cast<int>(s)].count(static_cast<int>(x)), 0u) << "a negative is not an edge";
        EXPECT_GE(x, 0);
        EXPECT_LT(x, N);
        negs[p].push_back(x);
    }
    ASSERT_EQ(negs.size(), pairs.size());
    for (auto& [p, xs] : negs) {
        EXPECT_EQ(xs.size(), static_cast<size_t>(k));
        EXPECT_EQ(std::set<int64_t>(xs.begin(), xs.end()).size(), xs.size()) << "distinct per pair";
    }
    // Uniform over the allowed vertices: many draws for one source, counts within a chi-square bound.
    const int src = 0;
    std::set<int> allowed;
    for (int v = 0; v < N; ++v) {
        if (v != src && !adj[src].count(v)) allowed.insert(v);
    }
    std::map<int64_t, int64_t> counts;
    const int trials = 400;
    for (int t = 0; t < trials; ++t) {
        int dst = *adj[src].begin();
        for (auto& r : values("CALL LINK_NEGATIVE_SAMPLES('G', [[" + std::to_string(src) + ", " + std::to_string(dst) +
                              "]], 3, rng_seed := " + std::to_string(1000 + t) + ") RETURN neg.id")) {
            counts[asInt(r[0])]++;
        }
    }
    double chi = 0;
    const double expected = trials * 3.0 / static_cast<double>(allowed.size());
    for (int v : allowed) chi += (counts[v] - expected) * (counts[v] - expected) / expected;
    for (auto& [v, c] : counts) EXPECT_TRUE(allowed.count(static_cast<int>(v))) << v;
    const double dof = static_cast<double>(allowed.size()) - 1;
    // Upper 0.1% point (Wilson-Hilferty).
    const double crit = dof * std::pow(1 - 2 / (9 * dof) + 3.09 * std::sqrt(2 / (9 * dof)), 3);
    EXPECT_LT(chi, crit);
}

// Review 3, B-H3: vertex numbers were handed to the kernels as given (and cut to 32 bits on the way): a source
// outside the graph indexed the CSR out of range, and LINK_NEGATIVE_SAMPLES took a destination that is no vertex.
TEST_F(LinkFeaturesE2E, VertexNumbersOutsideTheGraphAreRefused) {
    const std::string refused = "not a vertex of the projected graph";
    // First the numbers that read nothing out of range even without the check: one past the end (the offsets
    // array has that entry) and 2^32 + 1 (vertex 1 after a cut to 32 bits).
    for (const char* bad : {"60", "4294967297", "-1"}) {
        const std::string b = bad;
        ASSERT_NE(error("CALL LINK_FEATURES('G', [[" + b + ", 0]]) RETURN *").find(refused), std::string::npos) << b;
        ASSERT_NE(error("CALL LINK_NEGATIVE_SAMPLES('G', [[" + b + ", 0]], 2) RETURN *").find(refused), std::string::npos) << b;
        ASSERT_NE(error("CALL NODE_DEGREE_FEATURES('G', nodes := [0, " + b + "]) RETURN *").find(refused), std::string::npos) << b;
        ASSERT_NE(error("CALL GNN_SAMPLE('G', [" + b + "], [2]) RETURN *"), "") << b;
        // The destination as well.
        EXPECT_NE(error("CALL LINK_FEATURES('G', [[0, " + b + "]]) RETURN *").find(refused), std::string::npos) << b;
        EXPECT_NE(error("CALL LINK_NEGATIVE_SAMPLES('G', [[0, " + b + "]], 2) RETURN *").find(refused), std::string::npos) << b;
    }
    // Far outside: refused before any kernel runs, and the statements after it work.
    for (const char* bad : {"1000000000", "9223372036854775807", "-9223372036854775807"}) {
        const std::string b = bad;
        EXPECT_NE(error("CALL LINK_NEGATIVE_SAMPLES('G', [[" + b + ", 0]], 1) RETURN *").find(refused), std::string::npos) << b;
        EXPECT_NE(error("CALL LINK_FEATURES('G', [[1, 2], [" + b + ", 0]]) RETURN *").find(refused), std::string::npos) << b;
        EXPECT_NE(error("CALL NODE_DEGREE_FEATURES('G', nodes := [" + b + "]) RETURN *").find(refused), std::string::npos) << b;
    }
    EXPECT_EQ(values("CALL LINK_FEATURES('G', [[0, 59], [59, 0]]) RETURN *").size(), 2u);
    EXPECT_EQ(values("CALL NODE_DEGREE_FEATURES('G', nodes := [59]) RETURN node.id")[0][0].toString(), "59");
    // A node of another table is not a vertex either.
    run("CREATE NODE TABLE W(id INT64, PRIMARY KEY(id)); CREATE (:W {id: 1});");
    EXPECT_NE(error("MATCH (w:W) WITH collect(w) AS ws CALL NODE_DEGREE_FEATURES('G', nodes := ws) RETURN *"), "");
}

// Review 3, B-M1: zero pairs, nodes := [] and a graph without vertices were an error with an unrelated message
// ("common neighbours need a seed column 'other'") instead of zero rows, as FASTRP and GNN_SAMPLE answer.
TEST_F(LinkFeaturesE2E, EmptyInputGivesNoRows) {
    EXPECT_EQ(values("CALL LINK_FEATURES('G', []) RETURN *").size(), 0u);
    EXPECT_EQ(values("CALL LINK_NEGATIVE_SAMPLES('G', [], 3) RETURN *").size(), 0u);
    EXPECT_EQ(values("CALL NODE_DEGREE_FEATURES('G', nodes := []) RETURN *").size(), 0u);
    run("CREATE NODE TABLE Z(id INT64, PRIMARY KEY(id)); CREATE REL TABLE ZZ(FROM Z TO Z);"
        "CALL PROJECT_GRAPH('GE', ['Z'], ['ZZ']);");
    EXPECT_EQ(values("CALL NODE_DEGREE_FEATURES('GE') RETURN *").size(), 0u);
    EXPECT_EQ(values("CALL LINK_FEATURES('GE', []) RETURN src, dst, jaccard").size(), 0u);
    // The columns are there for what follows the call.
    EXPECT_EQ(values("CALL LINK_FEATURES('G', []) RETURN count(*), sum(common_neighbors)")[0][0].toString(), "0");
}

// Review 3, B-M8: on a tiny vertex set the negatives were not uniform (6 vertices, 4 candidates, 6000 draws:
// 1610 / 1578 / 1483 / 1329): the keyed permutation was a 4-round Feistel network over 16 values.
TEST_F(LinkFeaturesE2E, NegativesAreUniformOnATinyGraph) {
    run("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id)); CREATE REL TABLE K(FROM P TO P);");
    run("UNWIND range(0, 5) AS i CREATE (:P {id: i});");
    run("UNWIND [[0, 1], [0, 2], [0, 3], [1, 2], [2, 0], [3, 3], [4, 0]] AS e MATCH (a:P {id: e[1]}), (b:P {id: e[2]}) "
        "CREATE (a)-[:K]->(b);");
    run("CALL PROJECT_GRAPH('Tiny', ['P'], ['K']);");
    // 6000 pairs (1, 2), one negative each: the candidates are 0, 3, 4, 5 (not 1, not its neighbour 2).
    const int trials = 6000;
    std::string pairs = "[";
    for (int i = 0; i < trials; ++i) pairs += std::string(i ? ", " : "") + "[1, 2]";
    pairs += "]";
    for (int seed : {1, 2, 3, 77}) {
        std::map<int64_t, double> count;
        for (auto& r : values("CALL LINK_NEGATIVE_SAMPLES('Tiny', " + pairs + ", 1, rng_seed := " + std::to_string(seed) + ") RETURN neg.id")) {
            count[asInt(r[0])]++;
        }
        EXPECT_EQ(count.count(1) + count.count(2), 0u);
        double chi = 0;
        for (int v : {0, 3, 4, 5}) chi += (count[v] - trials / 4.0) * (count[v] - trials / 4.0) / (trials / 4.0);
        EXPECT_LT(chi, 16.27) << "rng_seed " << seed; // the 0.1% point at 3 degrees of freedom; it was 28 to 64
    }
}

} // namespace
