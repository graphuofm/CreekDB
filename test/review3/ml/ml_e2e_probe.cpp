// Review 3, ML-04 / ML-05 / ML-06 / RG-02 through creekdb::Connection: what the ml functions answer for inputs
// the module's own tests do not cover. Tests named B_* assert a defect as it is today and flip when it is
// fixed; the others assert behaviour that was verified sound.

#include <chrono>
#include <cmath>
#include <iostream>
#include <set>

#include "ml_util.h"

using namespace creekdb;
using mltest::asDouble;
using mltest::asDoubles;
using mltest::asInt;

namespace {

class Review3Ml : public mltest::MlE2E {
protected:
    // 0 -> 1 (twice), 2, 3; 1 -> 2; 2 -> 0; 3 -> 3; 4 -> 0 (weight 0); 5 isolated.
    void tiny() {
        run("CREATE NODE TABLE P(id INT64, t STRING, PRIMARY KEY(id));"
            "CREATE REL TABLE K(FROM P TO P, w DOUBLE);");
        for (int i = 0; i < 6; ++i) run("CREATE (:P {id: " + std::to_string(i) + ", t: 'text of " + std::to_string(i) + "'});");
        for (auto [a, b, w] : std::vector<std::tuple<int, int, double>>{
                 {0, 1, 1}, {0, 1, 2}, {0, 2, 1}, {0, 3, 1}, {1, 2, 1}, {2, 0, 1}, {3, 3, 1}, {4, 0, 0}}) {
            run("MATCH (a:P {id: " + std::to_string(a) + "}), (b:P {id: " + std::to_string(b) + "}) CREATE (a)-[:K {w: " +
                std::to_string(w) + "}]->(b);");
        }
        run("CALL PROJECT_GRAPH('G', ['P'], ['K']);");
    }
    // n vertices on a ring with chords, as V / E, projected as `name`.
    void ring(int n, const std::string& direction = "FORWARD") {
        run("CREATE NODE TABLE V(id INT64, PRIMARY KEY(id)); CREATE REL TABLE E(FROM V TO V);");
        std::string nodes = "UNWIND range(0, " + std::to_string(n - 1) + ") AS i CREATE (:V {id: i});";
        run(nodes);
        for (int j : {1, 3}) {
            run("MATCH (a:V), (b:V) WHERE b.id = (a.id + " + std::to_string(j) + ") % " + std::to_string(n) +
                " CREATE (a)-[:E]->(b);");
        }
        run("CALL PROJECT_GRAPH('R', ['V'], ['E'], direction := '" + direction + "');");
    }
    bool allFinite(const std::vector<std::vector<Value>>& rows, size_t column) {
        bool ok = true;
        for (auto& r : rows) {
            for (double x : asDoubles(r[column])) ok &= std::isfinite(x);
        }
        return ok;
    }
    double seconds(const std::string& q, std::vector<std::vector<Value>>* out = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        auto rows = values(q);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (out) *out = std::move(rows);
        return s;
    }
};

// ---- ML-05

// B-M: zero pairs (or a graph without vertices) is an error with an unrelated message, not zero rows:
// DeviceSeeds::param() returns the data pointer of an empty device vector, which is null.
TEST_F(Review3Ml, EmptyInputIsZeroRows) { // B-M1, fixed
    tiny();
    EXPECT_EQ(values("CALL LINK_FEATURES('G', []) RETURN *").size(), 0u);
    EXPECT_EQ(values("CALL LINK_NEGATIVE_SAMPLES('G', [], 3) RETURN *").size(), 0u);
    EXPECT_EQ(values("CALL NODE_DEGREE_FEATURES('G', nodes := []) RETURN *").size(), 0u);
    run("CREATE NODE TABLE Z(id INT64, PRIMARY KEY(id)); CREATE REL TABLE ZZ(FROM Z TO Z);"
        "CALL PROJECT_GRAPH('GE', ['Z'], ['ZZ']);");
    EXPECT_EQ(values("CALL NODE_DEGREE_FEATURES('GE') RETURN *").size(), 0u);
    // The other functions answer zero rows for the same graph.
    EXPECT_EQ(values("CALL FASTRP('GE', dimension := 4) RETURN *").size(), 0u);
    EXPECT_EQ(values("CALL GNN_SAMPLE('GE', [], [2]) RETURN *").size(), 0u);
}

// B-H3, fixed: LINK_NEGATIVE_SAMPLES took a destination that is not a vertex (LINK_FEATURES refused it), and no
// function range-checked the source before the kernels indexed the T-CSR with it. seedVertices checks now.
TEST_F(Review3Ml, VertexNumbersOutsideTheGraphAreRefused) {
    tiny();
    EXPECT_NE(error("CALL LINK_FEATURES('G', [[0, 99]]) RETURN *").find("not a vertex"), std::string::npos);
    EXPECT_NE(error("CALL LINK_NEGATIVE_SAMPLES('G', [[0, 99]], 3) RETURN pair, j").find("not a vertex"), std::string::npos);
    EXPECT_NE(error("CALL LINK_NEGATIVE_SAMPLES('G', [[0, -7]], 3) RETURN pair, j").find("not a vertex"), std::string::npos);
    EXPECT_NE(error("CALL LINK_NEGATIVE_SAMPLES('G', [[99, 0]], 3) RETURN pair, j").find("not a vertex"), std::string::npos);
}

// Sound: features equal a brute-force count on a graph with parallel edges, a self loop and an isolated
// vertex; negatives are never a neighbour, the source or dst, and end when fewer than k candidates exist.
// B-M: on a tiny vertex set the negatives are not uniform: the keyed permutation of temporal/learning.cu is a
// 4-round Feistel network over 16 values here, which does not give every order with the same probability
// (4 candidates, expected 1500 each: about 1610, 1600, 1400, 1350 for every rng_seed).
TEST_F(Review3Ml, NegativeSamplesAreUniformOnATinyGraphAndFeaturesMatchBruteForce) {
    tiny();
    // Brute force for G, by hand: out-neighbours N(0) = {1, 2, 3}, N(1) = {2}, N(2) = {0}, N(3) = {3}, N(4) = {0}.
    auto f = rows("CALL LINK_FEATURES('G', [[0, 1], [3, 3], [4, 2], [5, 5], [0, 0]]) RETURN common_neighbors, jaccard, "
                  "preferential_attachment, degree_src, degree_dst");
    ASSERT_EQ(f.size(), 5u);
    EXPECT_EQ(f[0], (std::vector<std::string>{"1", "0.3333333333333333", "4", "4", "1"}));
    EXPECT_EQ(f[1], (std::vector<std::string>{"1", "1.0", "1", "1", "1"}));
    EXPECT_EQ(f[2], (std::vector<std::string>{"1", "1.0", "1", "1", "1"}));
    EXPECT_EQ(f[3], (std::vector<std::string>{"0", "0.0", "0", "0", "0"}));
    EXPECT_EQ(f[4], (std::vector<std::string>{"3", "1.0", "16", "4", "4"}));
    auto d = rows("CALL NODE_DEGREE_FEATURES('G') RETURN node.id, out_degree, in_degree, neighbors ORDER BY node.id");
    EXPECT_EQ(d[0], (std::vector<std::string>{"0", "4", "2", "3"}));
    EXPECT_EQ(d[3], (std::vector<std::string>{"3", "1", "2", "1"}));
    EXPECT_EQ(d[5], (std::vector<std::string>{"5", "0", "0", "0"}));
    // Fewer candidates than k: every candidate once, and it ends.
    auto few = rows("CALL LINK_NEGATIVE_SAMPLES('G', [[0, 1]], 1000000) RETURN neg.id ORDER BY neg.id");
    EXPECT_EQ(few, (std::vector<std::vector<std::string>>{{"4"}, {"5"}}));
    // Uniformity: 6000 pairs (1, 2), one negative each: candidates 0, 3, 4, 5 (not 1, not N(1) = {2}).
    std::string pairs = "[";
    const int trials = 6000;
    for (int i = 0; i < trials; ++i) pairs += std::string(i ? ", " : "") + "[1, 2]";
    pairs += "]";
    auto neg = values("CALL LINK_NEGATIVE_SAMPLES('G', " + pairs + ", 1, rng_seed := 77) RETURN neg.id");
    ASSERT_EQ(neg.size(), static_cast<size_t>(trials));
    std::map<int64_t, double> count;
    for (auto& r : neg) count[asInt(r[0])]++;
    EXPECT_EQ(count.count(1) + count.count(2), 0u);
    double chi2 = 0;
    for (int v : {0, 3, 4, 5}) chi2 += (count[v] - trials / 4.0) * (count[v] - trials / 4.0) / (trials / 4.0);
    std::cout << "negative samples of (1, 2), 6000 draws over 4 candidates: counts 0: " << count[0] << ", 3: " << count[3]
              << ", 4: " << count[4] << ", 5: " << count[5] << ", chi2 (3 df) " << chi2 << std::endl;
    for (int seed : {1, 2, 3}) {
        auto more = values("CALL LINK_NEGATIVE_SAMPLES('G', " + pairs + ", 1, rng_seed := " + std::to_string(seed) + ") RETURN neg.id");
        std::map<int64_t, double> c2;
        for (auto& r : more) c2[asInt(r[0])]++;
        double x = 0;
        for (int v : {0, 3, 4, 5}) x += (c2[v] - trials / 4.0) * (c2[v] - trials / 4.0) / (trials / 4.0);
        std::cout << "  rng_seed " << seed << ": counts " << c2[0] << " " << c2[3] << " " << c2[4] << " " << c2[5] << ", chi2 " << x << std::endl;
        EXPECT_LT(x, 16.27); // 0.1% point, 3 df (B-M8, fixed: 24 rounds on tiny domains)
    }
}

// Sound: on 40 vertices the same sampler passes a chi-square test over its 37 candidates.
TEST_F(Review3Ml, NegativeSamplesAreUniformOnALargerGraph) {
    for (int n : {40}) {
        ring(n);
        std::string pairs = "[";
        const int trials = 37 * 400;
        for (int i = 0; i < trials; ++i) pairs += std::string(i ? ", " : "") + "[0, 1]";
        pairs += "]";
        for (int seed : {1, 2}) {
            auto neg = values("CALL LINK_NEGATIVE_SAMPLES('R', " + pairs + ", 1, rng_seed := " + std::to_string(seed) + ") RETURN neg.id");
            ASSERT_EQ(neg.size(), static_cast<size_t>(trials));
            std::map<int64_t, double> count;
            for (auto& r : neg) count[asInt(r[0])]++;
            EXPECT_EQ(count.count(0) + count.count(1) + count.count(3), 0u);
            double chi2 = 0;
            for (int v = 0; v < n; ++v) {
                if (v == 0 || v == 1 || v == 3) continue;
                chi2 += (count[v] - 400.0) * (count[v] - 400.0) / 400.0;
            }
            std::cout << "ring of " << n << ", negatives of (0, 1), " << trials << " draws over 37 candidates, rng_seed " << seed
                      << ": chi2 (36 df) " << chi2 << std::endl;
            EXPECT_LT(chi2, 67.99); // 0.1% point, 36 df
        }
    }
}

// ---- ML-01 through Cypher

// B-M2, fixed: a fanout was cut to 32 bits without a check: 2^32 + 2 sampled 2 neighbours, 3e9 became negative
// (all). Now refused, as the integer options of the embeddings are.
TEST_F(Review3Ml, GnnSampleFanoutIsNotTruncatedTo32Bits) {
    tiny();
    EXPECT_NE(error("CALL GNN_SAMPLE('G', [0], [4294967298]) RETURN minor").find("out of range"), std::string::npos);
    EXPECT_NE(error("CALL GNN_SAMPLE('G', [0], [3000000000]) RETURN minor").find("out of range"), std::string::npos);
    EXPECT_NE(error("CALL GNN_SAMPLE('G', [0], [3000000000], replace := true) RETURN minor").find("out of range"), std::string::npos);
    EXPECT_EQ(values("CALL GNN_SAMPLE('G', [0], [-1]) RETURN minor").size(), 4u);
    EXPECT_NE(error("CALL FASTRP('G', dimension := 4294967300) RETURN size(embedding) LIMIT 1").find("dimension must be in"), std::string::npos);
}

// Sound: the same rng_seed gives the same rows, another seed other rows; duplicates in the seeds merge.
TEST_F(Review3Ml, GnnSampleIsDeterministicForASeed) {
    ring(60);
    const std::string q = "CALL GNN_SAMPLE('R', [0, 7, 7, 30, 31], [1, 1], batch_size := 2, rng_seed := ";
    const std::string ret = ") RETURN batch, hop, major.id, minor.id, major_local, minor_local";
    auto a = rows(q + "5" + ret), b = rows(q + "5" + ret), c = rows(q + "6" + ret);
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
    // Minibatch 1 is the seeds 7, 30 (7 once): 2 edges at hop 0.
    int hop0 = 0;
    for (auto& r : a) hop0 += r[0] == "1" && r[1] == "0";
    EXPECT_EQ(hop0, 2);
}

// ---- prepared statements and batches

// B-W1: Connection::executeBatch runs the plan that was bound at PREPARE, when the parameters were not known
// (TableFunctionContext::deferred, arguments passed as NULL). The ml functions bind that case to "no seeds" or
// to the default of the option and do not refuse to run, so a batch silently answers something else than
// execute() does with the same parameters: GNN_SAMPLE gives no rows, NODE_DEGREE_FEATURES every vertex,
// FASTRP the default dimension, LINK_NEGATIVE_SAMPLES k = 1, FEATURE_CHUNK the whole table. (LINK_FEATURES
// and LINK_NEGATIVE_SAMPLES with $pairs are right only because their kernels throw for zero pairs, which
// makes the batch run set by set; QUERY_VECTOR_INDEX throws on purpose for the same reason.)
// B-W1, fixed: a plan bound without its parameters refuses to run (binder.cpp bindTableFunction), so the batch
// runs set by set and answers what execute() answers.
TEST_F(Review3Ml, BatchExecutionAppliesParameterArguments) {
    tiny();
    const auto list = [](std::vector<int64_t> v) {
        std::vector<Value> e;
        for (auto x : v) e.push_back(Value(x));
        return Value::nested(LogicalType::list(LogicalType(TypeID::INT64)), e);
    };
    const auto pairs = [&](std::vector<std::vector<int64_t>> v) {
        std::vector<Value> e;
        for (auto& x : v) e.push_back(list(x));
        return Value::nested(LogicalType::list(LogicalType::list(LogicalType(TypeID::INT64))), e);
    };
    struct Answer {
        std::vector<std::string> single; // per set: rows of execute(), then the first value
        std::vector<std::string> batch;  // per set: rows of the set in executeBatch(), then the first value
    };
    const auto both = [&](const std::string& text, const std::vector<Parameters>& sets) {
        Answer out;
        auto p = conn_->prepare(text);
        EXPECT_TRUE(p->isSuccess()) << text << "\n" << p->getErrorMessage();
        for (const auto& set : sets) {
            auto r = conn_->execute(p.get(), set);
            EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
            out.single.push_back(std::to_string(r->getNumRows()) + " rows, first " +
                                 (r->getNumRows() ? r->getValue(0, 0).toString() : std::string("-")));
        }
        auto b = conn_->executeBatch(p.get(), sets);
        EXPECT_TRUE(b->isSuccess()) << text << "\n" << b->getErrorMessage();
        EXPECT_EQ(b->getBatchErrors().size(), 0u);
        std::map<int64_t, int> count;
        std::map<int64_t, std::string> first;
        for (uint64_t i = 0; i < b->getNumRows(); ++i) {
            const int64_t q = asInt(b->getValue(i, 0));
            if (count[q]++ == 0) first[q] = b->getValue(i, 1).toString();
        }
        for (size_t i = 0; i < sets.size(); ++i) {
            const auto q = static_cast<int64_t>(i);
            out.batch.push_back(std::to_string(count[q]) + " rows, first " + (count[q] ? first[q] : std::string("-")));
        }
        std::cout << text << "\n";
        for (size_t i = 0; i < sets.size(); ++i) {
            std::cout << "   set " << i << ": execute " << out.single[i] << " | executeBatch " << out.batch[i] << "\n";
        }
        return out;
    };
    using V = std::vector<std::string>;
    auto sample = both("CALL GNN_SAMPLE('G', $seeds, $fanouts) RETURN hop",
        {{{"seeds", list({0})}, {"fanouts", list({-1})}}, {{"seeds", list({0, 1})}, {"fanouts", list({-1, -1})}}});
    EXPECT_EQ(sample.single, (V{"4 rows, first 0", "7 rows, first 0"}));
    EXPECT_EQ(sample.batch, sample.single);

    auto degrees = both("CALL NODE_DEGREE_FEATURES('G', nodes := $nodes) RETURN out_degree",
        {{{"nodes", list({1})}}, {{"nodes", list({0, 1, 2})}}});
    EXPECT_EQ(degrees.single, (V{"1 rows, first 1", "3 rows, first 4"}));
    EXPECT_EQ(degrees.batch, degrees.single);

    auto fastrp = both("CALL FASTRP('G', dimension := $d) RETURN size(embedding)",
        {{{"d", Value(int64_t{4})}}, {{"d", Value(int64_t{8})}}});
    EXPECT_EQ(fastrp.single, (V{"6 rows, first 4", "6 rows, first 8"}));
    EXPECT_EQ(fastrp.batch, fastrp.single);

    auto negatives = both("CALL LINK_NEGATIVE_SAMPLES('G', [[1, 2], [5, 0]], $k) RETURN j",
        {{{"k", Value(int64_t{3})}}, {{"k", Value(int64_t{2})}}});
    EXPECT_EQ(negatives.single, (V{"6 rows, first 0", "4 rows, first 0"}));
    EXPECT_EQ(negatives.batch, negatives.single);

    auto chunk = both("CALL FEATURE_CHUNK('P', ['id'], start := $s, count := $c) RETURN offset",
        {{{"s", Value(int64_t{2})}, {"c", Value(int64_t{3})}}, {{"s", Value(int64_t{5})}, {"c", Value(int64_t{1})}}});
    EXPECT_EQ(chunk.single, (V{"3 rows, first 2", "1 rows, first 5"}));
    EXPECT_EQ(chunk.batch, chunk.single);

    // Right, through the fallback to one set at a time.
    auto features = both("CALL LINK_FEATURES('G', $pairs) RETURN common_neighbors",
        {{{"pairs", pairs({{0, 1}})}}, {{"pairs", pairs({{0, 1}, {3, 3}})}}});
    EXPECT_EQ(features.single, features.batch);
}

// ---- ML-04

// Sound: FastRP is a function of its seed; zero-degree rows and negative beta stay finite.
TEST_F(Review3Ml, FastRpIsDeterministicAndFiniteForOrdinaryOptions) {
    tiny();
    const std::string q = "CALL FASTRP('G', dimension := 16, normalization_strength := -0.5, self_influence := 0.5, rng_seed := ";
    auto a = rows(q + "3) RETURN node.id, embedding ORDER BY node.id");
    auto b = rows(q + "3) RETURN node.id, embedding ORDER BY node.id");
    auto c = rows(q + "4) RETURN node.id, embedding ORDER BY node.id");
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
    auto v = values(q + "3) RETURN node.id, embedding ORDER BY node.id");
    ASSERT_EQ(v.size(), 6u);
    EXPECT_TRUE(allFinite(v, 1));
    for (double x : asDoubles(v[5][1])) EXPECT_EQ(x, 0.0); // the isolated vertex: degree 0, beta < 0
}

// B-M4, fixed: FASTRP did not check its weights (GNN_SAMPLE refuses negative and non-finite ones): a weight above
// FLT_MAX or a large normalization_strength gave NaN rows, negative weights a "mean" with a negative or zero
// denominator. Now errors.
TEST_F(Review3Ml, FastRpRefusesWeightsAndOptionsThatGiveNoFiniteEmbedding) {
    tiny();
    EXPECT_NE(error("CALL GNN_SAMPLE('G', [0], [2], weight := 'w') RETURN *"), "x"); // fine: w >= 0 so far
    run("MATCH (a:P {id: 0})-[k:K]->(b:P {id: 2}) SET k.w = 1e39;");
    EXPECT_NE(error("CALL FASTRP('G', dimension := 4, weight := 'w') RETURN node.id, embedding ORDER BY node.id").find("not finite"),
        std::string::npos);
    run("MATCH (a:P {id: 0})-[k:K]->(b:P {id: 2}) SET k.w = -4.0;");
    EXPECT_NE(error("CALL GNN_SAMPLE('G', [0], [2], weight := 'w') RETURN *").find("non-negative"), std::string::npos);
    EXPECT_NE(error("CALL FASTRP('G', dimension := 4, weight := 'w') RETURN node.id, embedding ORDER BY node.id").find("non-negative"),
        std::string::npos);
    EXPECT_NE(error("CALL FASTRP('G', dimension := 4, normalization_strength := 100.0) RETURN node.id, embedding").find("not finite"),
        std::string::npos);
}

// Sound at the defaults: node2vec stays finite on tiny vertex sets (1 vertex without an edge, 2 vertices, a
// walk shorter than the window, an isolated vertex), also with many walks per vertex.
TEST_F(Review3Ml, Node2VecStaysFiniteOnTinyGraphsAtTheDefaultLearningRate) {
    tiny();
    auto g = values("CALL NODE2VEC('G', dimension := 8, walk_length := 2, window := 10, walks_per_node := 200, epochs := 5) "
                    "RETURN node.id, embedding ORDER BY node.id");
    ASSERT_EQ(g.size(), 6u);
    EXPECT_TRUE(allFinite(g, 1));
    run("CREATE NODE TABLE One(id INT64, PRIMARY KEY(id)); CREATE REL TABLE OO(FROM One TO One);"
        "CREATE (:One {id: 0});"
        "CALL PROJECT_GRAPH('G1', ['One'], ['OO'], direction := 'BOTH');");
    auto one = values("CALL NODE2VEC('G1', dimension := 8, walks_per_node := 500, epochs := 5) RETURN node.id, embedding");
    ASSERT_EQ(one.size(), 1u);
    EXPECT_TRUE(allFinite(one, 1));
    run("CREATE (:One {id: 1}); MATCH (a:One {id: 0}), (b:One {id: 1}) CREATE (a)-[:OO]->(b);");
    auto two = values("CALL NODE2VEC('G1', dimension := 8, walks_per_node := 500, epochs := 20) RETURN node.id, embedding");
    ASSERT_EQ(two.size(), 2u);
    EXPECT_TRUE(allFinite(two, 1));
    double largest = 0;
    for (auto& r : two) for (double x : asDoubles(r[1])) largest = std::max(largest, std::abs(x));
    std::cout << "node2vec, 2 vertices, 1000 walks, 20 epochs, default learning rate: largest |value| " << largest << std::endl;
}

// B-M5, fixed: with 2 vertices every block updates the same two rows; the summed stale gradients diverge at a
// learning rate a user may well try (1.0 here; 0.025 is the default): NaN embeddings were returned, now an error.
TEST_F(Review3Ml, Node2VecThatDivergesIsAnError) {
    run("CREATE NODE TABLE One(id INT64, PRIMARY KEY(id)); CREATE REL TABLE OO(FROM One TO One);"
        "CREATE (:One {id: 0}); CREATE (:One {id: 1});"
        "MATCH (a:One {id: 0}), (b:One {id: 1}) CREATE (a)-[:OO]->(b);"
        "CALL PROJECT_GRAPH('G1', ['One'], ['OO'], direction := 'BOTH');");
    EXPECT_NE(error("CALL NODE2VEC('G1', dimension := 4, epochs := 50, learning_rate := 1.0, walks_per_node := 100) "
                    "RETURN node.id, embedding").find("use a smaller learning_rate"), std::string::npos);
}

// B-H1, fixed: window was not clamped to the walk: the kernel looped over 2 * window + 1 offsets for every
// position, whatever the walk length (measured for the review: window 3: 0.002 s, 3e6: 0.60 s, 3e7: 5.66 s;
// window 2^31 - 1 would not have ended). Now cut to the walk in skipGram.
TEST_F(Review3Ml, Node2VecWindowIsClampedToTheWalk) {
    tiny();
    const std::string q = "CALL NODE2VEC('G', dimension := 4, walk_length := 3, walks_per_node := 2, window := ";
    std::vector<std::vector<Value>> large;
    seconds(q + "3) RETURN node.id, embedding ORDER BY node.id"); // warm-up
    const double tSmall = seconds(q + "3) RETURN node.id, embedding ORDER BY node.id");
    const double tMid = seconds(q + "300000) RETURN node.id, embedding ORDER BY node.id");
    const double tLarge = seconds(q + "3000000) RETURN node.id, embedding ORDER BY node.id", &large);
    std::cout << "node2vec on 6 vertices, walks of 4: window 3: " << tSmall << " s, window 3e5: " << tMid
              << " s, window 3e6: " << tLarge << " s" << std::endl;
    EXPECT_TRUE(allFinite(large, 1));
    EXPECT_LT(tLarge, 0.3 + 20 * tSmall);
}

// ---- ML-06

// Sound: FASTRP_WRITE on a table with deleted rows, on a filtered projection, twice with a vector index.
TEST_F(Review3Ml, FastRpWriteWithDeletedRowsAFilterAndAVectorIndex) {
    ring(40, "BOTH");
    run("MATCH (v:V) WHERE v.id IN [5, 6, 39] DETACH DELETE v;");
    auto w = rows("CALL FASTRP_WRITE('R', 'emb', dimension := 8, rng_seed := 1) RETURN *");
    EXPECT_EQ(w, (std::vector<std::vector<std::string>>{{"V", "37"}}));
    EXPECT_EQ(rows("MATCH (v:V) WHERE v.emb IS NOT NULL RETURN count(*)")[0][0], "37");
    auto streamed = values("CALL FASTRP('R', dimension := 8, rng_seed := 1) RETURN node.id, embedding ORDER BY node.id");
    auto stored = values("MATCH (v:V) RETURN v.id, v.emb ORDER BY v.id");
    ASSERT_EQ(streamed.size(), stored.size());
    for (size_t i = 0; i < stored.size(); ++i) {
        EXPECT_EQ(asInt(streamed[i][0]), asInt(stored[i][0]));
        EXPECT_EQ(asDoubles(streamed[i][1]), asDoubles(stored[i][1]));
    }
    // A vector index on the property follows a second write (other seed) and a filtered projection writes
    // only its vertices.
    run("CALL CREATE_VECTOR_INDEX('V', 'v_emb', 'emb');");
    auto before = values("MATCH (v:V {id: 20}) RETURN v.emb");
    std::string q0 = "[";
    for (double x : asDoubles(before[0][0])) q0 += (q0.size() > 1 ? ", " : "") + std::to_string(x);
    q0 += "]";
    EXPECT_EQ(rows("CALL QUERY_VECTOR_INDEX('V', 'v_emb', " + q0 + ", 1) RETURN node.id")[0][0], "20");
    run("CALL PROJECT_GRAPH('RF', {'V': 'n.id < 10'}, ['E'], direction := 'BOTH');");
    auto wf = rows("CALL FASTRP_WRITE('RF', 'emb', dimension := 8, rng_seed := 2) RETURN *");
    EXPECT_EQ(wf, (std::vector<std::vector<std::string>>{{"V", "8"}})); // 0..9 without 5, 6
    EXPECT_EQ(asDoubles(values("MATCH (v:V {id: 20}) RETURN v.emb")[0][0]), asDoubles(before[0][0]));
    auto v3 = values("MATCH (v:V {id: 4}) RETURN v.emb"); // 4 is the only vertex with the neighbours {1, 3, 7}
    std::string q3 = "[";
    for (double x : asDoubles(v3[0][0])) q3 += (q3.size() > 1 ? ", " : "") + std::to_string(x);
    q3 += "]";
    auto hit = values("CALL QUERY_VECTOR_INDEX('V', 'v_emb', " + q3 + ", 1) RETURN node.id, distance");
    ASSERT_EQ(hit.size(), 1u);
    EXPECT_EQ(asInt(hit[0][0]), 4);
    EXPECT_LT(asDouble(hit[0][1]), 1e-5);
    // Another dimension for the same property is refused; a rolled-back write leaves the old values.
    EXPECT_NE(error("CALL FASTRP_WRITE('R', 'emb', dimension := 4) RETURN *"), "");
    run("BEGIN TRANSACTION;");
    run("CALL FASTRP_WRITE('R', 'emb', dimension := 8, rng_seed := 99) RETURN *;");
    EXPECT_NE(asDoubles(values("MATCH (v:V {id: 20}) RETURN v.emb")[0][0]), asDoubles(before[0][0]));
    run("ROLLBACK;");
    EXPECT_EQ(asDoubles(values("MATCH (v:V {id: 20}) RETURN v.emb")[0][0]), asDoubles(before[0][0]));
    EXPECT_EQ(rows("CALL QUERY_VECTOR_INDEX('V', 'v_emb', " + q0 + ", 1) RETURN node.id")[0][0], "20");
}

// ---- RG-02 text

// B-M6, fixed: only ASCII white space separated words: U+00A0, U+3000 and U+2003 did not (CJK text typed with
// full-width spaces stayed one "word", so one chunk whatever the size).
TEST_F(Review3Ml, ChunkTextSplitsAtUnicodeSpaces) {
    auto r = rows("RETURN CHUNK_TEXT('a b　c d e', 1), CHUNK_TEXT('今天　天气　很好', 1)");
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0][0], "[a, b, c, d, e]");
    EXPECT_EQ(r[0][1], "[今天, 天气, 很好]");
    // Sound: multi-byte words are never cut inside a code point; overlap and the last chunk.
    EXPECT_EQ(rows("RETURN CHUNK_TEXT('héllo wörld 中文 文本 x', 2, 1)")[0][0],
        "[héllo wörld, wörld 中文, 中文 文本, 文本 x]");
}

// B-M7, fixed: the local embedder answered NULL for a text WITH words when the signed hashes cancel (M8 promises
// NULL only for no words): 'almonds' and 'board' fall on the same of the 256 default dimensions with opposite
// signs; such a text gets the unsigned counts now. Also sound: lower-casing of non-ASCII letters, determinism.
TEST_F(Review3Ml, HashEmbeddingIsNotNullWhenTheWordsCancel) {
    run("LOAD llm;");
    auto r = values("RETURN CREATE_EMBEDDING('almonds board', 'local', 'hash'), CREATE_EMBEDDING('almonds', 'local', 'hash'), "
                    "CREATE_EMBEDDING('abaci arrears', 'local', 'hash')");
    ASSERT_EQ(r.size(), 1u);
    EXPECT_FALSE(r[0][0].isNull());
    EXPECT_FALSE(r[0][1].isNull());
    EXPECT_FALSE(r[0][2].isNull());
    auto c = rows("RETURN CREATE_EMBEDDING('ÉCOLE Straße', 'local', 'hash', 16) = CREATE_EMBEDDING('école straße', 'local', 'hash', 16), "
                  "CREATE_EMBEDDING('hello world', 'local', 'hash', 16) = CREATE_EMBEDDING('World, HELLO!', 'local', 'hash', 16)");
    EXPECT_EQ(c[0][0], "true");
    EXPECT_EQ(c[0][1], "true");
}

} // namespace
