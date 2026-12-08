// ML-04 / ML-06 end to end: FASTRP and NODE2VEC over a planted-partition graph, compared with host
// reference implementations (FastRP: the same algorithm and random projection, value by value;
// node2vec: DeepWalk-style walks and word2vec skip-gram on the host, compared by downstream node
// classification accuracy), and the *_WRITE functions writing embeddings back as an indexed
// property inside the statement's transaction.

#include <algorithm>
#include <chrono>
#include <iostream>
#include <cmath>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "ml_util.h"
#include "temporal/counter_rng.h"

using namespace creekdb;
using creekdb::mltest::asDoubles;
using creekdb::mltest::asInt;

namespace {

constexpr int kCommunities = 4, kPerCommunity = 80, N = kCommunities * kPerCommunity;

class EmbeddingsE2E : public mltest::MlE2E {
protected:
    std::vector<std::vector<int>> adj_; // undirected, with multiplicity

    void SetUp() override {
        mltest::MlE2E::SetUp();
        run("CREATE NODE TABLE V(id INT64, PRIMARY KEY(id)); CREATE REL TABLE E(FROM V TO V);");
        run("UNWIND range(0, " + std::to_string(N - 1) + ") AS i CREATE (:V {id: i});");
        std::mt19937_64 rng(11);
        std::uniform_real_distribution<double> unit(0, 1);
        adj_.assign(N, {});
        std::string list;
        for (int a = 0; a < N; ++a) {
            for (int b = a + 1; b < N; ++b) {
                const double p = a / kPerCommunity == b / kPerCommunity ? 0.1 : 0.03;
                if (unit(rng) < p) {
                    list += (list.empty() ? "" : ", ") + ("[" + std::to_string(a) + ", " + std::to_string(b) + "]");
                    adj_[a].push_back(b);
                    adj_[b].push_back(a);
                }
            }
        }
        run("UNWIND [" + list + "] AS e MATCH (a:V {id: e[1]}), (b:V {id: e[2]}) CREATE (a)-[:E]->(b);");
        run("CALL PROJECT_GRAPH('G', ['V'], ['E'], direction := 'BOTH');");
    }

    std::vector<std::vector<double>> embeddings(const std::string& call) {
        std::vector<std::vector<double>> out(N);
        auto rows = values(call + " RETURN node.id, embedding");
        EXPECT_EQ(rows.size(), static_cast<size_t>(N)) << call;
        for (auto& r : rows) out[asInt(r[0])] = asDoubles(r[1]);
        return out;
    }

    // Nearest-centroid (cosine) accuracy: train on even ids, test on odd ids.
    static double accuracy(const std::vector<std::vector<double>>& e) {
        const size_t d = e[0].size();
        std::vector<std::vector<double>> centroid(kCommunities, std::vector<double>(d, 0));
        auto unit = [](std::vector<double> x) {
            double n = 0;
            for (double v : x) n += v * v;
            n = std::sqrt(n);
            if (n > 0) for (double& v : x) v /= n;
            return x;
        };
        for (int v = 0; v < N; v += 2) {
            auto x = unit(e[v]);
            for (size_t j = 0; j < d; ++j) centroid[v / kPerCommunity][j] += x[j];
        }
        for (auto& c : centroid) c = unit(c);
        int right = 0, total = 0;
        for (int v = 1; v < N; v += 2) {
            auto x = unit(e[v]);
            int best = 0;
            double bestSim = -2;
            for (int c = 0; c < kCommunities; ++c) {
                double s = 0;
                for (size_t j = 0; j < d; ++j) s += x[j] * centroid[c][j];
                if (s > bestSim) {
                    bestSim = s;
                    best = c;
                }
            }
            right += best == v / kPerCommunity;
            ++total;
        }
        return static_cast<double>(right) / total;
    }

    // FastRP on the host, the definition of ml/embeddings.h.
    std::vector<std::vector<double>> fastRpReference(int d, const std::vector<double>& weights, double beta,
        double self, double s, uint64_t seed) const {
        std::vector<std::vector<float>> x(N, std::vector<float>(d)), result(N, std::vector<float>(d));
        const float scale = static_cast<float>(std::sqrt(s));
        for (int v = 0; v < N; ++v) {
            for (int j = 0; j < d; ++j) {
                const double u = temporal::uniform01(temporal::counterHash(static_cast<int64_t>(seed), int64_t{v}, int64_t{j}));
                float r = u < 0.5 / s ? scale : u < 1.0 / s ? -scale : 0.0f;
                const double deg = static_cast<double>(adj_[v].size());
                if (beta != 0) r *= deg > 0 ? static_cast<float>(std::pow(deg, beta)) : 0.0f;
                x[v][j] = r;
                result[v][j] = static_cast<float>(self) * r;
            }
        }
        for (double w : weights) {
            std::vector<std::vector<float>> y(N, std::vector<float>(d, 0));
            for (int v = 0; v < N; ++v) {
                if (adj_[v].empty()) continue;
                for (int j = 0; j < d; ++j) {
                    float acc = 0;
                    for (int u : adj_[v]) acc += x[u][j];
                    y[v][j] = acc / static_cast<float>(adj_[v].size());
                }
                float norm = 0;
                for (int j = 0; j < d; ++j) norm += y[v][j] * y[v][j];
                if (norm > 0) for (int j = 0; j < d; ++j) y[v][j] /= std::sqrt(norm);
            }
            for (int v = 0; v < N; ++v) for (int j = 0; j < d; ++j) result[v][j] += static_cast<float>(w) * y[v][j];
            x = y;
        }
        std::vector<std::vector<double>> out(N);
        for (int v = 0; v < N; ++v) out[v].assign(result[v].begin(), result[v].end());
        return out;
    }

    // DeepWalk walks (node2vec with p = q = 1) and word2vec skip-gram with negative sampling, on the host.
    std::vector<std::vector<double>> node2vecReference(int d, int walkLength, int walksPerNode, int window, int negatives,
        double lr0, uint64_t seed) const {
        std::mt19937_64 rng(seed);
        std::vector<std::vector<int>> walks;
        for (int r = 0; r < walksPerNode; ++r) {
            for (int v = 0; v < N; ++v) {
                std::vector<int> walk{v};
                for (int s = 0; s < walkLength && !adj_[walk.back()].empty(); ++s) {
                    const auto& nb = adj_[walk.back()];
                    walk.push_back(nb[rng() % nb.size()]);
                }
                walks.push_back(walk);
            }
        }
        std::vector<double> freq(N, 1.0);
        for (auto& w : walks) for (int v : w) freq[v] += 1;
        std::vector<double> cdf(N);
        double run = 0;
        for (int v = 0; v < N; ++v) cdf[v] = run += std::pow(freq[v], 0.75);
        std::uniform_real_distribution<double> unit(0, 1);
        std::vector<std::vector<float>> in(N, std::vector<float>(d)), out(N, std::vector<float>(d, 0));
        for (auto& row : in) for (float& x : row) x = static_cast<float>((unit(rng) - 0.5) / d);
        std::vector<float> grad(d);
        for (size_t w = 0; w < walks.size(); ++w) {
            const float lr = static_cast<float>(lr0 * std::max(1e-4, 1.0 - static_cast<double>(w) / walks.size()));
            const auto& walk = walks[w];
            for (int i = 0; i < static_cast<int>(walk.size()); ++i) {
                for (int off = -window; off <= window; ++off) {
                    const int p = i + off;
                    if (off == 0 || p < 0 || p >= static_cast<int>(walk.size())) continue;
                    std::fill(grad.begin(), grad.end(), 0.0f);
                    for (int t = 0; t <= negatives; ++t) {
                        int target = walk[p];
                        float label = 1;
                        if (t > 0) {
                            target = static_cast<int>(std::upper_bound(cdf.begin(), cdf.end(), unit(rng) * cdf.back()) - cdf.begin());
                            target = std::min(target, N - 1);
                            label = 0;
                            if (target == walk[p]) continue;
                        }
                        float f = 0;
                        for (int j = 0; j < d; ++j) f += in[walk[i]][j] * out[target][j];
                        const float sig = f > 6 ? 1 : f < -6 ? 0 : 1 / (1 + std::exp(-f));
                        const float g = (label - sig) * lr;
                        for (int j = 0; j < d; ++j) {
                            grad[j] += g * out[target][j];
                            out[target][j] += g * in[walk[i]][j];
                        }
                    }
                    for (int j = 0; j < d; ++j) in[walk[i]][j] += grad[j];
                }
            }
        }
        std::vector<std::vector<double>> res(N);
        for (int v = 0; v < N; ++v) res[v].assign(in[v].begin(), in[v].end());
        return res;
    }
};

TEST_F(EmbeddingsE2E, FastRpEqualsTheReferenceAndSeparatesCommunities) {
    const std::vector<double> weights{0.0, 1.0, 1.0};
    auto gpu = embeddings("CALL FASTRP('G', dimension := 32, iteration_weights := [0.0, 1.0, 1.0], rng_seed := 7)");
    auto ref = fastRpReference(32, weights, 0.0, 0.0, 3.0, 7);
    double maxDiff = 0;
    for (int v = 0; v < N; ++v) {
        ASSERT_EQ(gpu[v].size(), 32u);
        for (int j = 0; j < 32; ++j) maxDiff = std::max(maxDiff, std::abs(gpu[v][j] - ref[v][j]));
    }
    EXPECT_LT(maxDiff, 1e-5);
    const double acc = accuracy(gpu);
    std::cout << "FastRP nearest-centroid accuracy: GPU " << acc << ", host reference " << accuracy(ref) << std::endl;
    EXPECT_GT(acc, 0.6) << "FastRP accuracy (chance is 0.25)";
    EXPECT_NEAR(acc, accuracy(ref), 0.02);
    // Degree normalisation and self influence follow the same definition.
    gpu = embeddings("CALL FASTRP('G', dimension := 16, iteration_weights := [1.0, 0.5], normalization_strength := -0.5, "
                     "self_influence := 0.3, sparsity := 2.0, rng_seed := 3)");
    ref = fastRpReference(16, {1.0, 0.5}, -0.5, 0.3, 2.0, 3);
    maxDiff = 0;
    for (int v = 0; v < N; ++v) for (int j = 0; j < 16; ++j) maxDiff = std::max(maxDiff, std::abs(gpu[v][j] - ref[v][j]));
    EXPECT_LT(maxDiff, 1e-5);
}

TEST_F(EmbeddingsE2E, Node2VecMatchesReferenceDownstream) {
    // Accuracy of one run varies with its walks and negatives (about +-0.04 on 160 test nodes): compare means
    // over three seeds.
    double accGpu = 0, accRef = 0;
    for (int seed : {5, 6, 7}) {
        accGpu += accuracy(embeddings("CALL NODE2VEC('G', dimension := 32, walk_length := 20, walks_per_node := 10, "
                                      "window := 5, negatives := 5, learning_rate := 0.025, rng_seed := " +
                                      std::to_string(seed) + ")")) / 3;
        accRef += accuracy(node2vecReference(32, 20, 10, 5, 5, 0.025, seed)) / 3;
    }
    std::cout << "node2vec nearest-centroid accuracy (mean of 3): GPU " << accGpu << ", host reference " << accRef
              << std::endl;
    EXPECT_GT(accRef, 0.6) << "reference accuracy (chance is 0.25)";
    EXPECT_GT(accGpu, accRef - 0.08) << "GPU " << accGpu << " vs reference " << accRef;
    // Biased walks run as well.
    auto biased = embeddings("CALL NODE2VEC('G', dimension := 16, p := 0.5, q := 2.0, walks_per_node := 4, epochs := 2)");
    EXPECT_GT(accuracy(biased), 0.5);
}

TEST_F(EmbeddingsE2E, WriteBackIsQueryableIndexedAndTransactional) {
    run("ALTER TABLE V ADD emb FLOAT[16];");
    run("CALL CREATE_VECTOR_INDEX('V', 'v_emb', 'emb');");
    auto written = values("CALL FASTRP_WRITE('G', 'emb', dimension := 16, rng_seed := 9, batch_rows := 50) RETURN *");
    ASSERT_EQ(written.size(), 1u);
    EXPECT_EQ(written[0][0].toString(), "V");
    EXPECT_EQ(asInt(written[0][1]), N);
    // The property holds what FASTRP streams with the same options.
    auto streamed = embeddings("CALL FASTRP('G', dimension := 16, rng_seed := 9)");
    auto rows = values("MATCH (v:V) RETURN v.id, v.emb");
    ASSERT_EQ(rows.size(), static_cast<size_t>(N));
    for (auto& r : rows) EXPECT_EQ(asDoubles(r[1]), streamed[asInt(r[0])]);
    // The vector index follows: the nearest neighbours of a node are mostly in its community.
    std::string q = "[";
    for (int j = 0; j < 16; ++j) q += (j ? ", " : "") + std::to_string(streamed[0][j]);
    q += "]";
    auto hits = values("CALL QUERY_VECTOR_INDEX('V', 'v_emb', " + q + ", 10) RETURN node.id, distance");
    ASSERT_EQ(hits.size(), 10u);
    EXPECT_EQ(asInt(hits[0][0]), 0);
    int same = 0;
    for (auto& h : hits) same += asInt(h[0]) / kPerCommunity == 0;
    EXPECT_GE(same, 5); // chance: 2.5
    // A new property is added; rolled back, it and its values are gone.
    run("BEGIN TRANSACTION;");
    run("CALL NODE2VEC_WRITE('G', 'n2v', dimension := 8, walks_per_node := 2) RETURN *;");
    EXPECT_EQ(values("MATCH (v:V) WHERE v.n2v IS NOT NULL RETURN count(*)")[0][0].toString(), std::to_string(N));
    run("ROLLBACK;");
    bool listed = false;
    for (auto& r : values("CALL TABLE_INFO('V') RETURN name")) listed |= r[0].toString() == "n2v";
    EXPECT_FALSE(listed);
    // A property of another type is refused before anything runs.
    run("ALTER TABLE V ADD score DOUBLE;");
    EXPECT_NE(error("CALL FASTRP_WRITE('G', 'score', dimension := 4) RETURN *"), "");
}

// Review 3, B-H1: the skip-gram kernel looped over 2 * window + 1 offsets for every position of every walk,
// whatever the walk's length (window 3e7 on 6 vertices: 5.7 s), and at window 2^31 - 1 its counter overflowed
// and the kernel never ended. The window is cut to the walk now, the other options are bounded, and an
// epoch is where the statement's timeout and interrupts are seen.
TEST_F(EmbeddingsE2E, Node2VecWindowIsCutToTheWalk) {
    run("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id)); CREATE REL TABLE TE(FROM T TO T);");
    run("UNWIND range(0, 5) AS i CREATE (:T {id: i});");
    run("MATCH (a:T), (b:T) WHERE b.id = (a.id + 1) % 6 CREATE (a)-[:TE]->(b);");
    run("CALL PROJECT_GRAPH('Tiny', ['T'], ['TE']);");
    const std::string call = "CALL NODE2VEC('Tiny', dimension := 4, walk_length := 3, walks_per_node := 2, window := ";
    const auto timed = [&](const std::string& window) {
        const auto start = std::chrono::steady_clock::now();
        auto rows = values(call + window + ") RETURN node.id, embedding");
        EXPECT_EQ(rows.size(), 6u);
        for (auto& row : rows) for (double x : asDoubles(row[1])) EXPECT_TRUE(std::isfinite(x));
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    timed("3"); // warm-up
    const double small = timed("3");
    const double large = timed("30000000");
    std::cout << "node2vec, walks of 4: window 3: " << small << " s, window 3e7: " << large << " s" << std::endl;
    // Before the fix 5.7 s against 0.002 s. Only when this holds is the largest window safe to run.
    ASSERT_LT(large, 0.5 + 20 * small);
    timed("2147483647");
    // Past 32 bits the option is refused, not cut (4294967299 was window 3).
    EXPECT_NE(error(call + "4294967299) RETURN *").find("window must be in"), std::string::npos);
    EXPECT_NE(error(call + "0) RETURN *").find("window must be in"), std::string::npos);
    const std::string base = "CALL NODE2VEC('Tiny', dimension := 4, walk_length := 3, walks_per_node := 2, ";
    EXPECT_NE(error(base + "epochs := 4294967297) RETURN *").find("epochs must be in 1..100000"), std::string::npos);
    EXPECT_NE(error(base + "negatives := 1001) RETURN *").find("negatives must be in 0..1000"), std::string::npos);
    EXPECT_NE(error("CALL NODE2VEC('Tiny', walk_length := 10001) RETURN *").find("walk_length must be in"), std::string::npos);
    EXPECT_NE(error("CALL NODE2VEC('Tiny', walks_per_node := 4294967297) RETURN *").find("walks_per_node must be in"), std::string::npos);
    EXPECT_NE(error("CALL NODE2VEC('Tiny', dimension := 4294967300) RETURN *").find("dimension must be in 1..1024"), std::string::npos);
    EXPECT_NE(error("CALL FASTRP('Tiny', dimension := 4294967300) RETURN *").find("dimension must be in 1..4096"), std::string::npos);
    // The timeout is looked at after every epoch: 100000 epochs do not run to their end.
    conn_->setQueryTimeout(200);
    const auto start = std::chrono::steady_clock::now();
    const std::string e = error("CALL NODE2VEC('G', dimension := 32, epochs := 100000) RETURN *");
    conn_->setQueryTimeout(0);
    EXPECT_NE(e.find("timeout"), std::string::npos) << e;
    EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 5.0);
}

// Review 3, B-M3 / B-M4 / B-M5: weights the embeddings did not check (negative, above FLT_MAX, a sum that is
// not finite), a normalization_strength and a learning rate that give NaN or inf: rows of NaN were returned.
TEST_F(EmbeddingsE2E, NoEmbeddingThatIsNotFinite) {
    run("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id)); CREATE REL TABLE TE(FROM T TO T, w DOUBLE);");
    run("UNWIND range(0, 5) AS i CREATE (:T {id: i});");
    run("MATCH (a:T), (b:T) WHERE b.id = (a.id + 1) % 6 OR b.id = (a.id + 2) % 6 CREATE (a)-[:TE {w: 1.0}]->(b);");
    run("CALL PROJECT_GRAPH('Tiny', ['T'], ['TE']);");
    const std::string fastrp = "CALL FASTRP('Tiny', dimension := 4, weight := 'w') RETURN node.id, embedding";
    const std::string node2vec = "CALL NODE2VEC('Tiny', dimension := 4, walk_length := 3, walks_per_node := 2, weight := 'w') RETURN *";
    const std::string sample = "CALL GNN_SAMPLE('Tiny', [0], [1], weight := 'w', replace := true) RETURN *";
    EXPECT_EQ(values(fastrp).size(), 6u);
    EXPECT_EQ(values(node2vec).size(), 6u);
    run("MATCH (:T {id: 0})-[e:TE]->(:T {id: 1}) SET e.w = 1e39;"); // above FLT_MAX
    EXPECT_NE(error(fastrp).find("not finite"), std::string::npos);
    run("MATCH (:T {id: 0})-[e:TE]->(:T {id: 1}) SET e.w = -4.0;");
    EXPECT_NE(error(fastrp).find("non-negative"), std::string::npos);
    EXPECT_NE(error(node2vec).find("non-negative"), std::string::npos);
    run("MATCH ()-[e:TE]->() SET e.w = 1e308;"); // finite, their sum is not
    EXPECT_NE(error(fastrp).find("sum is not finite"), std::string::npos);
    EXPECT_NE(error(node2vec).find("sum is not finite"), std::string::npos);
    EXPECT_NE(error(sample).find("sum is not finite"), std::string::npos);
    EXPECT_NE(error("CALL FASTRP('Tiny', dimension := 4, normalization_strength := 200.0) RETURN *").find("not finite"), std::string::npos);
    // Two vertices, every block on the same two rows: at learning rate 1 the training diverges.
    run("CREATE NODE TABLE One(id INT64, PRIMARY KEY(id)); CREATE REL TABLE OO(FROM One TO One);"
        "CREATE (:One {id: 0}); CREATE (:One {id: 1});"
        "MATCH (a:One {id: 0}), (b:One {id: 1}) CREATE (a)-[:OO]->(b);"
        "CALL PROJECT_GRAPH('G1', ['One'], ['OO'], direction := 'BOTH');");
    EXPECT_NE(error("CALL NODE2VEC('G1', dimension := 4, epochs := 50, learning_rate := 1.0, walks_per_node := 100) RETURN *")
                  .find("use a smaller learning_rate"), std::string::npos);
    EXPECT_NE(error("CALL NODE2VEC('G1', learning_rate := 0.0) RETURN *").find("learning_rate must be"), std::string::npos);
    EXPECT_EQ(values("CALL NODE2VEC('G1', dimension := 4, epochs := 20, walks_per_node := 100) RETURN *").size(), 2u);
}

} // namespace

