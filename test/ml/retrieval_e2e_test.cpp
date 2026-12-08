// RG-01 end to end: vector search, full-text search, graph expansion and reranking in one Cypher
// query, checked against the parts run on their own and a host computation of the fusion.

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "ml_util.h"

using namespace creekdb;
using creekdb::mltest::asDouble;
using creekdb::mltest::asInt;

namespace {

class RetrievalE2E : public mltest::MlE2E {
protected:
    void corpus() {
        run("CREATE NODE TABLE Chunk(id INT64, text STRING, emb FLOAT[4], PRIMARY KEY(id));"
            "CREATE NODE TABLE Entity(name STRING, PRIMARY KEY(name));"
            "CREATE REL TABLE Mentions(FROM Chunk TO Entity);");
        const char* texts[] = {
            "gpu graph databases run queries on the gpu",
            "graph neural networks sample neighbours on the gpu",
            "a recipe for tomato pasta",
            "vector search finds nearest embeddings",
            "cypher queries match graph patterns",
            "pasta and pizza from naples",
            "cuda kernels for sparse graphs",
            "full text search ranks documents with bm25",
        };
        const double embs[8][4] = {{1, 0.1, 0, 0}, {0.9, 0.3, 0, 0.1}, {0, 0, 1, 0.2}, {0.2, 1, 0, 0},
            {0.6, 0.4, 0, 0}, {0, 0.1, 0.9, 0.4}, {0.95, 0, 0.1, 0}, {0.1, 0.8, 0.1, 0}};
        const char* ents[8][2] = {{"GPU", "Graph"}, {"GPU", "GNN"}, {"Pasta", ""}, {"Vector", ""},
            {"Cypher", "Graph"}, {"Pasta", "Pizza"}, {"CUDA", "Graph"}, {"BM25", ""}};
        std::set<std::string> names;
        for (auto& e : ents) for (auto* n : e) if (*n) names.insert(n);
        for (auto& n : names) run("CREATE (:Entity {name: '" + n + "'});");
        for (int i = 0; i < 8; ++i) {
            std::string emb = "[";
            for (int j = 0; j < 4; ++j) emb += (j ? ", " : "") + std::to_string(embs[i][j]);
            emb += "]";
            run("CREATE (:Chunk {id: " + std::to_string(i) + ", text: '" + texts[i] + "', emb: " + emb + "});");
            for (auto* n : ents[i]) {
                if (*n) {
                    run("MATCH (c:Chunk {id: " + std::to_string(i) + "}), (e:Entity {name: '" + n +
                        "'}) CREATE (c)-[:Mentions]->(e);");
                }
            }
            for (int j = 0; j < 4; ++j) emb_[i][j] = embs[i][j];
        }
        run("CALL CREATE_VECTOR_INDEX('Chunk', 'chunk_emb', 'emb');");
        run("CALL CREATE_FTS_INDEX('Chunk', 'chunk_text', ['text']);");
    }
    double emb_[8][4];
};

double cosine(const double* a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (int j = 0; j < 4; ++j) {
        ab += a[j] * b[j];
        aa += a[j] * a[j];
        bb += b[j] * b[j];
    }
    return ab / std::sqrt(aa * bb);
}

TEST_F(RetrievalE2E, HybridRetrievalExpansionAndRerankInOneQuery) {
    corpus();
    const std::vector<double> qv{1, 0.2, 0, 0};
    const std::string qvec = "[1.0, 0.2, 0.0, 0.0]";
    // The parts on their own: vector hits (ranked by distance) and text hits (ranked by score).
    auto vec = values("CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', " + qvec + ", 3) RETURN node.id, distance");
    auto fts = values("CALL QUERY_FTS_INDEX('Chunk', 'chunk_text', 'gpu graph') RETURN node.id, score ORDER BY score DESC");
    ASSERT_EQ(vec.size(), 3u);
    ASSERT_FALSE(fts.empty());
    // Brute force for the vector part: the 3 most similar chunks.
    std::vector<std::pair<double, int64_t>> sims;
    for (int i = 0; i < 8; ++i) sims.push_back({1 - cosine(emb_[i], qv), i});
    std::sort(sims.begin(), sims.end());
    for (int r = 0; r < 3; ++r) EXPECT_EQ(asInt(vec[r][0]), sims[r].second);
    // Reciprocal rank fusion by hand.
    std::map<int64_t, double> rrf;
    for (size_t r = 0; r < vec.size(); ++r) rrf[asInt(vec[r][0])] += 1.0 / (60 + r + 1);
    for (size_t r = 0; r < fts.size(); ++r) rrf[asInt(fts[r][0])] += 1.0 / (60 + r + 1);
    // Expansion: chunks sharing an entity with a fused hit get the hit's score once per shared
    // entity; rerank adds 0.01 x cosine similarity to the query.
    std::map<int64_t, std::vector<std::string>> mentions;
    for (auto& r : values("MATCH (c:Chunk)-[:Mentions]->(e:Entity) RETURN c.id, e.name")) {
        mentions[asInt(r[0])].push_back(r[1].toString());
    }
    std::map<int64_t, double> support;
    for (auto& [hit, score] : rrf) {
        for (auto& e : mentions[hit]) {
            for (auto& [c, es] : mentions) {
                if (std::count(es.begin(), es.end(), e)) support[c] += score;
            }
        }
    }
    std::vector<std::pair<double, int64_t>> expected;
    for (auto& [c, s] : support) expected.push_back({s + 0.01 * cosine(emb_[c], qv), c});
    std::sort(expected.rbegin(), expected.rend());
    expected.resize(std::min<size_t>(expected.size(), 4));

    const std::string hybrid =
        "CALL { "
        "  CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', " + qvec + ", 3) YIELD node, distance "
        "  RETURN node AS hit, 1.0 / (60 + rank() OVER (ORDER BY distance)) AS s "
        "  UNION ALL "
        "  CALL QUERY_FTS_INDEX('Chunk', 'chunk_text', 'gpu graph') YIELD node, score "
        "  RETURN node AS hit, 1.0 / (60 + rank() OVER (ORDER BY score DESC)) AS s "
        "} "
        "WITH hit, sum(s) AS rrf "
        "MATCH (hit)-[:Mentions]->(e:Entity)<-[:Mentions]-(c:Chunk) "
        "WITH c, sum(rrf) AS support "
        "RETURN c.id, support + 0.01 * array_cosine_similarity(c.emb, " + qvec + ") AS final "
        "ORDER BY final DESC LIMIT 4";
    auto got = values(hybrid);
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < got.size(); ++i) {
        EXPECT_EQ(asInt(got[i][0]), expected[i].second) << "rank " << i;
        EXPECT_NEAR(asDouble(got[i][1]), expected[i].first, 1e-6) << "rank " << i;
    }
    // The plan starts the expansion from the retrieval rows (no scan of Chunk joined to them).
    auto plan = rows("EXPLAIN " + hybrid);
    ASSERT_FALSE(plan.empty());
    const std::string text = plan[0].back();
    EXPECT_NE(text.find("TableFunctionCall"), std::string::npos);
    EXPECT_EQ(text.find("ScanTable"), std::string::npos) << text;
}

} // namespace
