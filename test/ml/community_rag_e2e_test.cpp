// RG-03 end to end: community-summary GraphRAG. Leiden communities with extractive summaries
// (COMMUNITY_SUMMARIES), a summary table and membership rels built in Cypher, summary embeddings
// (local provider) in a vector index, and retrieval by community.

#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "ml_util.h"

using namespace creekdb;
using creekdb::mltest::asDouble;
using creekdb::mltest::asInt;

namespace {

const std::vector<std::vector<std::string>> kTopics = {
    {"gpu kernels run thousands of threads", "cuda streams overlap copies and kernels",
     "graph frontiers expand on the gpu", "device memory holds the csr topology", "warps execute in lockstep on the gpu",
     "pagerank iterates sparse matrix products on cuda"},
    {"simmer the tomato sauce with garlic", "boil the pasta in salted water", "olive oil and basil finish the dish",
     "bake the bread until the crust is brown", "knead the dough and let it rise", "grate parmesan over the pasta"},
    {"telescopes observe distant galaxies", "planets orbit the sun in ellipses", "the moon reflects sunlight",
     "a comet has a bright tail near the sun", "astronomers measure the redshift of galaxies",
     "jupiter is the largest planet in orbit"},
};

std::vector<std::string> words(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

class CommunityRagE2E : public mltest::MlE2E {
protected:
    void SetUp() override {
        mltest::MlE2E::SetUp();
        run("LOAD llm;");
        run("CREATE NODE TABLE Chunk(id INT64, topic INT64, text STRING, PRIMARY KEY(id));"
            "CREATE REL TABLE Related(FROM Chunk TO Chunk);");
        for (size_t t = 0; t < kTopics.size(); ++t) {
            for (size_t i = 0; i < kTopics[t].size(); ++i) {
                run("CREATE (:Chunk {id: " + std::to_string(t * 10 + i) + ", topic: " + std::to_string(t) + ", text: '" +
                    kTopics[t][i] + "'});");
            }
        }
        // Dense within a topic, one rel between topics.
        run("MATCH (a:Chunk), (b:Chunk) WHERE a.topic = b.topic AND a.id < b.id CREATE (a)-[:Related]->(b);");
        run("MATCH (a:Chunk {id: 0}), (b:Chunk {id: 10}) CREATE (a)-[:Related]->(b);");
        run("MATCH (a:Chunk {id: 15}), (b:Chunk {id: 25}) CREATE (a)-[:Related]->(b);");
        run("CALL PROJECT_GRAPH('G', ['Chunk'], ['Related'], direction := 'BOTH');");
    }
};

TEST_F(CommunityRagE2E, SummariesTableAndRetrievalByCommunity) {
    // PageRank decides the order of members, and so the summary.
    std::map<int64_t, double> rank;
    for (auto& r : values("CALL PAGE_RANK('G') RETURN node.id, rank")) rank[asInt(r[0])] = asDouble(r[1]);
    std::map<int64_t, std::string> text;
    std::map<int64_t, int64_t> topicOf;
    for (auto& r : values("MATCH (c:Chunk) RETURN c.id, c.text, c.topic")) {
        text[asInt(r[0])] = r[1].toString();
        topicOf[asInt(r[0])] = asInt(r[2]);
    }
    auto rows = values("CALL COMMUNITY_SUMMARIES('G', 'text', max_members := 3, max_words := 14) "
                       "RETURN community, size, summary, members ORDER BY community");
    ASSERT_EQ(rows.size(), kTopics.size()) << "one community per topic";
    std::set<int64_t> topicsSeen;
    for (auto& r : rows) {
        std::vector<int64_t> members;
        for (const auto& m : r[3].children()) members.push_back(m.get<int64_t>());
        ASSERT_EQ(static_cast<size_t>(asInt(r[1])), members.size());
        // Member IDs -> chunk ids through the query engine.
        std::vector<int64_t> ids;
        for (auto m : members) {
            auto x = values("MATCH (c:Chunk) WHERE id(c) = $m RETURN c.id",
                {{"m", Value::fixed(LogicalType(TypeID::INTERNAL_ID), m)}});
            ASSERT_EQ(x.size(), 1u);
            ids.push_back(asInt(x[0][0]));
        }
        // All of one topic, and all of it.
        const int64_t topic = topicOf[ids[0]];
        for (auto id : ids) EXPECT_EQ(topicOf[id], topic);
        EXPECT_EQ(ids.size(), kTopics[topic].size());
        topicsSeen.insert(topic);
        // Ordered by rank (ties by node), and the summary is the first three texts cut to 14 words.
        for (size_t i = 1; i < ids.size(); ++i) EXPECT_GE(rank[ids[i - 1]], rank[ids[i]] - 1e-12);
        std::string joined = text[ids[0]] + " | " + text[ids[1]] + " | " + text[ids[2]];
        auto w = words(joined);
        w.resize(std::min<size_t>(w.size(), 14));
        std::string expected;
        for (size_t i = 0; i < w.size(); ++i) expected += (i ? " " : "") + w[i];
        EXPECT_EQ(r[2].toString(), expected);
    }
    EXPECT_EQ(topicsSeen.size(), kTopics.size());

    // The summary table, its membership rels, embeddings and index: all in Cypher.
    run("CREATE NODE TABLE Community(id INT64, size INT64, summary STRING, emb FLOAT[256], PRIMARY KEY(id));"
        "CREATE REL TABLE InCommunity(FROM Chunk TO Community);");
    run("CALL COMMUNITY_SUMMARIES('G', 'text', max_members := 3, max_words := 14) "
        "WITH community, size, summary, members "
        "CREATE (c:Community {id: community, size: size, summary: summary}) "
        "WITH c, members UNWIND members AS m MATCH (n:Chunk) WHERE id(n) = m CREATE (n)-[:InCommunity]->(c);");
    EXPECT_EQ(asInt(values("MATCH ()-[r:InCommunity]->() RETURN count(r)")[0][0]), 18);
    run("MATCH (c:Community) SET c.emb = CAST(CREATE_EMBEDDING(c.summary, 'local', 'hash', 256) AS FLOAT[256]);");
    run("CALL CREATE_VECTOR_INDEX('Community', 'community_emb', 'emb');");
    // Retrieval by community: the nearest summary to a question, then its members' texts. The local embedder
    // measures shared words, so each question takes three words of one community's summary, in another order.
    std::map<std::string, int64_t> questions;
    for (auto& r : values("MATCH (n:Chunk)-[:InCommunity]->(c:Community) RETURN DISTINCT c.summary, n.topic")) {
        auto w = words(r[0].toString());
        std::vector<std::string> picked;
        for (auto it = w.rbegin(); it != w.rend() && picked.size() < 3; ++it) {
            if (it->size() > 3 && *it != "|") picked.push_back(*it);
        }
        std::string q;
        for (auto& x : picked) q += (q.empty() ? "" : " ") + x;
        questions[q] = asInt(r[1]);
    }
    ASSERT_EQ(questions.size(), kTopics.size());
    for (const auto& [question, topic] : questions) {
        auto hits = values(
            "CALL QUERY_VECTOR_INDEX('Community', 'community_emb', CAST(CREATE_EMBEDDING('" + question +
            "', 'local', 'hash', 256) AS FLOAT[256]), 1) WITH node AS c, distance "
            "MATCH (n:Chunk)-[:InCommunity]->(c) RETURN c.id, n.topic, n.text ORDER BY n.id");
        ASSERT_EQ(hits.size(), kTopics[topic].size()) << question;
        for (auto& h : hits) EXPECT_EQ(asInt(h[1]), topic) << question << ": " << h[2].toString();
    }
}

} // namespace
