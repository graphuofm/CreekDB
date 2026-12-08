// Review 3 exploration: prints what the ml functions answer for edge-case inputs (no assertions here; the
// confirmed findings are asserted in the other files of this directory).

#include <iostream>

#include "ml_util.h"

using namespace creekdb;

namespace {

class Explore : public mltest::MlE2E {
protected:
    void show(const std::string& q, size_t maxRows = 40) {
        auto r = conn_->query(q);
        std::cout << "Q: " << q << "\n";
        for (QueryResult* x = r.get(); x; x = x->getNextResult()) {
            if (!x->isSuccess()) {
                std::cout << "   ERROR: " << x->getErrorMessage() << "\n";
                continue;
            }
            if (x->getNextResult()) continue;
            std::cout << "   rows=" << x->getNumRows() << "\n";
            for (uint64_t i = 0; i < x->getNumRows() && i < maxRows; i++) {
                std::cout << "   ";
                for (uint64_t c = 0; c < x->getNumColumns(); c++) std::cout << (c ? " | " : "") << x->getValue(i, c).toString();
                std::cout << "\n";
            }
        }
        std::cout << std::flush;
    }
    void tiny() {
        run("CREATE NODE TABLE P(id INT64, t STRING, PRIMARY KEY(id));"
            "CREATE REL TABLE K(FROM P TO P, w DOUBLE);");
        for (int i = 0; i < 6; ++i) {
            run("CREATE (:P {id: " + std::to_string(i) + ", t: 'text of " + std::to_string(i) + "'});");
        }
        for (auto [a, b, w] : std::vector<std::tuple<int, int, double>>{
                 {0, 1, 1}, {0, 1, 2}, {0, 2, 1}, {0, 3, 1}, {1, 2, 1}, {2, 0, 1}, {3, 3, 1}, {4, 0, 0}}) {
            run("MATCH (a:P {id: " + std::to_string(a) + "}), (b:P {id: " + std::to_string(b) + "}) CREATE (a)-[:K {w: " +
                std::to_string(w) + "}]->(b);");
        }
        run("CALL PROJECT_GRAPH('G', ['P'], ['K']);");
    }
};

TEST_F(Explore, GnnSample) {
    tiny();
    const std::string ret = " RETURN batch, hop, major.id, minor.id, major_local, minor_local";
    show("CALL GNN_SAMPLE('G', [0], [0])" + ret);
    show("CALL GNN_SAMPLE('G', [0], [])" + ret);
    show("CALL GNN_SAMPLE('G', [0], [4294967298])" + ret);
    show("CALL GNN_SAMPLE('G', [0], [3000000000])" + ret);
    show("CALL GNN_SAMPLE('G', [0], [-5])" + ret);
    show("CALL GNN_SAMPLE('G', [], [2])" + ret);
    show("CALL GNN_SAMPLE('G', [5], [2])" + ret);
    show("CALL GNN_SAMPLE('G', [0, 0, 0], [2])" + ret);
    show("CALL GNN_SAMPLE('G', [6], [2])" + ret);
    show("CALL GNN_SAMPLE('G', [-1], [2])" + ret);
    show("CALL GNN_SAMPLE('G', [0], [2], batch_size := -1)" + ret);
    show("CALL GNN_SAMPLE('G', [0, 1, 2], [9], batch_size := 1)" + ret);
    show("CALL GNN_SAMPLE('G', [0], [3], replace := true, rng_seed := -1)" + ret);
    show("CALL GNN_SAMPLE('G', [0], [-1], replace := true)" + ret);
    show("CALL GNN_SAMPLE('G', [4], [2], weight := 'w')" + ret);
    show("CALL GNN_SAMPLE('G', [4], [2], weight := 'w', replace := true)" + ret);
    show("CALL GNN_SAMPLE('G', [0], [2], weight := 'nope')" + ret);
    show("CALL GNN_SAMPLE('G', [0], [2], weight := 't')" + ret);
    show("CALL GNN_SAMPLE('G', [0], [2, 2, 2, 2])" + ret);
    show("CALL GNN_SAMPLE('G', NULL, [2])" + ret);
    show("CALL GNN_SAMPLE('G', [0, NULL], [2])" + ret);
    show("CALL GNN_SAMPLE('G', [0.5], [2])" + ret);
    show("CALL GNN_SAMPLE('G', [0], [2.5])" + ret);
    run("MATCH (a:P {id: 4})-[k:K]->() SET k.w = -1.0;");
    show("CALL GNN_SAMPLE('G', [0], [2], weight := 'w')" + ret);
}

TEST_F(Explore, FastRp) {
    tiny();
    show("CALL FASTRP('G', dimension := 4) RETURN node.id, embedding ORDER BY node.id");
    show("CALL FASTRP('G', dimension := 4, normalization_strength := -0.5) RETURN node.id, embedding ORDER BY node.id");
    show("CALL FASTRP('G', dimension := 4, normalization_strength := 100.0) RETURN node.id, embedding ORDER BY node.id");
    show("CALL FASTRP('G', dimension := 4, normalization_strength := -100.0) RETURN node.id, embedding ORDER BY node.id");
    show("CALL FASTRP('G', dimension := 4, iteration_weights := []) RETURN node.id, embedding ORDER BY node.id");
    show("CALL FASTRP('G', dimension := 0) RETURN node.id, embedding ORDER BY node.id");
    show("CALL FASTRP('G', dimension := 4, sparsity := 0.5) RETURN node.id, embedding ORDER BY node.id");
    show("CALL FASTRP('G', dimension := 4, weight := 'w') RETURN node.id, embedding ORDER BY node.id");
    run("MATCH (a:P {id: 0})-[k:K]->(b:P {id: 2}) SET k.w = 1e39;");
    show("CALL FASTRP('G', dimension := 4, weight := 'w') RETURN node.id, embedding ORDER BY node.id");
    run("MATCH (a:P {id: 0})-[k:K]->(b:P {id: 2}) SET k.w = -4.0;");
    show("MATCH (a:P {id: 0})-[k:K]->(b) RETURN b.id, k.w");
    show("CALL FASTRP('G', dimension := 4, weight := 'w') RETURN node.id, embedding ORDER BY node.id");
    // An empty graph.
    run("CREATE NODE TABLE E(id INT64, PRIMARY KEY(id)); CREATE REL TABLE EE(FROM E TO E);");
    run("CALL PROJECT_GRAPH('GE', ['E'], ['EE']);");
    show("CALL FASTRP('GE', dimension := 4) RETURN node.id, embedding");
    show("CALL NODE2VEC('GE', dimension := 4) RETURN node.id, embedding");
    show("CALL GNN_SAMPLE('GE', [], [2]) RETURN *");
    show("CALL NODE_DEGREE_FEATURES('GE') RETURN *");
    show("CALL LINK_FEATURES('GE', []) RETURN *");
    show("CALL LINK_NEGATIVE_SAMPLES('GE', [], 3) RETURN *");
    show("CALL COMMUNITY_SUMMARIES('GE', 'id') RETURN *");
}

TEST_F(Explore, Node2Vec) {
    tiny();
    show("CALL NODE2VEC('G', dimension := 4, walk_length := 3, window := 10) RETURN node.id, embedding ORDER BY node.id");
    show("CALL NODE2VEC('G', dimension := 4, learning_rate := 50.0, epochs := 5) RETURN node.id, embedding ORDER BY node.id");
    show("CALL NODE2VEC('G', dimension := 4, negatives := 0) RETURN node.id, embedding ORDER BY node.id");
    show("CALL NODE2VEC('G', dimension := 4, walk_length := 0) RETURN node.id, embedding ORDER BY node.id");
    show("CALL NODE2VEC('G', dimension := 4, p := 0.0) RETURN node.id, embedding ORDER BY node.id");
    // One vertex, no edge; two vertices, one edge.
    run("CREATE NODE TABLE One(id INT64, PRIMARY KEY(id)); CREATE REL TABLE OO(FROM One TO One);");
    run("CREATE (:One {id: 0});");
    run("CALL PROJECT_GRAPH('G1', ['One'], ['OO']);");
    show("CALL NODE2VEC('G1', dimension := 4) RETURN node.id, embedding");
    show("CALL FASTRP('G1', dimension := 4, normalization_strength := -1.0, self_influence := 1.0) RETURN node.id, embedding");
    run("CREATE (:One {id: 1});");
    run("MATCH (a:One {id: 0}), (b:One {id: 1}) CREATE (a)-[:OO]->(b);");
    show("CALL NODE2VEC('G1', dimension := 4, epochs := 20, learning_rate := 1.0) RETURN node.id, embedding ORDER BY node.id");
    run("CALL PROJECT_GRAPH('G1B', ['One'], ['OO'], direction := 'BOTH');");
    show("CALL NODE2VEC('G1B', dimension := 4, epochs := 50, learning_rate := 1.0, walks_per_node := 100) RETURN node.id, embedding ORDER BY node.id");
}

TEST_F(Explore, Link) {
    tiny();
    show("CALL LINK_FEATURES('G', [[0, 1], [0, 2], [1, 2], [3, 3], [5, 0], [5, 5], [4, 2], [0, 0]]) "
         "RETURN src.id, dst.id, common_neighbors, jaccard, preferential_attachment, degree_src, degree_dst");
    show("CALL LINK_FEATURES('G', [[0, 1], [0, 2], [1, 2], [3, 3], [5, 0], [5, 5], [4, 2], [0, 0]], direction := 'IN') "
         "RETURN src.id, dst.id, common_neighbors, jaccard, preferential_attachment, degree_src, degree_dst");
    show("CALL NODE_DEGREE_FEATURES('G') RETURN node.id, out_degree, in_degree, neighbors ORDER BY node.id");
    show("CALL NODE_DEGREE_FEATURES('G', nodes := [3, 3, 5]) RETURN node.id, out_degree, in_degree, neighbors");
    show("CALL LINK_NEGATIVE_SAMPLES('G', [[0, 1]], 10) RETURN pair, j, src.id, neg.id ORDER BY pair, j");
    show("CALL LINK_NEGATIVE_SAMPLES('G', [[0, 1], [5, 0], [3, 3]], 1000000) RETURN pair, j, src.id, neg.id ORDER BY pair, j");
    show("CALL LINK_NEGATIVE_SAMPLES('G', [[0, 1]], 0) RETURN pair, j, src.id, neg.id");
    show("CALL LINK_NEGATIVE_SAMPLES('G', [[0, 1]], 1048577) RETURN pair, j, src.id, neg.id");
    show("CALL LINK_FEATURES('G', [[0, 6]]) RETURN *");
    show("CALL LINK_FEATURES('G', [[0]]) RETURN *");
    show("CALL LINK_FEATURES('G', [[0, 1, 2]]) RETURN *");
    show("CALL LINK_FEATURES('G', [[0, 1]], direction := 'BOTH') RETURN *");
    // A source that is a vertex only after the cut to 32 bits (2^32 + 1 -> 1): no array is indexed out of range.
    show("CALL LINK_FEATURES('G', [[4294967297, 0]]) RETURN *");
    show("CALL NODE_DEGREE_FEATURES('G', nodes := [4294967297]) RETURN *");
    show("CALL FASTRP('G', dimension := 4294967300) RETURN size(embedding) LIMIT 1");
    show("CALL NODE2VEC('G', dimension := 4294967300, epochs := 4294967297) RETURN size(embedding) LIMIT 1");
    // NULL weights.
    run("MATCH (a:P {id: 1})-[k:K]->() SET k.w = NULL;");
    show("CALL GNN_SAMPLE('G', [0, 1], [2], weight := 'w') RETURN major.id, minor.id");
    show("CALL FASTRP('G', dimension := 4, weight := 'w') RETURN node.id, embedding ORDER BY node.id");
}

TEST_F(Explore, Community) {
    tiny();
    run("CALL PROJECT_GRAPH('GB', ['P'], ['K'], direction := 'BOTH');");
    show("CALL COMMUNITY_SUMMARIES('GB', 't') RETURN community, size, summary, members");
    show("CALL COMMUNITY_SUMMARIES('G', 't') RETURN community, size, summary, members");
    show("CALL COMMUNITY_SUMMARIES('GB', 't', max_words := 0) RETURN community, size, summary");
    show("CALL COMMUNITY_SUMMARIES('GB', 't', max_words := 2, max_members := 1) RETURN community, size, summary");
    show("CALL COMMUNITY_SUMMARIES('GB', 'id') RETURN community, size, summary");
    show("CALL COMMUNITY_SUMMARIES('GB', 'nope') RETURN community, size, summary");
    run("MATCH (p:P) SET p.t = NULL;");
    show("CALL COMMUNITY_SUMMARIES('GB', 't') RETURN community, size, summary, members");
    run("MATCH (p:P) SET p.t = '';");
    show("CALL COMMUNITY_SUMMARIES('GB', 't') RETURN community, size, summary, members");
    run("MATCH ()-[k:K]->() DELETE k;");
    show("CALL COMMUNITY_SUMMARIES('GB', 't') RETURN community, size, summary, members");
}

TEST_F(Explore, Text) {
    show("RETURN CHUNK_TEXT('a b c d e', 2), CHUNK_TEXT('a b c d e', 3, 1), CHUNK_TEXT('a b c d e', 3, 2), CHUNK_TEXT('', 3), CHUNK_TEXT('   ', 3)");
    show("RETURN CHUNK_TEXT('a b c', 0)");
    show("RETURN CHUNK_TEXT('a b c', 2, 2)");
    show("RETURN CHUNK_TEXT('a b c', 2, -1)");
    show("RETURN CHUNK_TEXT(NULL, 2)");
    show("RETURN CHUNK_TEXT('a b c', NULL)");
    show("RETURN CHUNK_TEXT('héllo wörld 中文 文本', 1)");
    show("RETURN CHUNK_TEXT('a b　c d e', 1)");
    show("RETURN CHUNK_TEXT('今天天气很好我们去公园散步', 2)");
    show("RETURN CHUNK_TEXT('a\tb\nc\r\nd\u000be', 1)");
    show("UNWIND ['a b c', NULL, '', 'd e f g'] AS t RETURN t, CHUNK_TEXT(t, 2, 1)");
    show("LOAD llm;");
    show("RETURN CREATE_EMBEDDING('hello', 'local', 'hash', 8)");
    show("RETURN CREATE_EMBEDDING('HELLO', 'local', 'hash', 8), CREATE_EMBEDDING('Hello!!', 'local', 'hash', 8)");
    show("RETURN CREATE_EMBEDDING('ÉCOLE', 'local', 'hash', 8), CREATE_EMBEDDING('école', 'local', 'hash', 8)");
    show("RETURN CREATE_EMBEDDING('İstanbul', 'local', 'hash', 8), CREATE_EMBEDDING('istanbul', 'local', 'hash', 8)");
    show("RETURN CREATE_EMBEDDING('中文', 'local', 'hash', 8), CREATE_EMBEDDING('...', 'local', 'hash', 8), CREATE_EMBEDDING('', 'local', 'hash', 8)");
    show("RETURN CREATE_EMBEDDING('hello', 'local', 'hash', 0)");
    show("RETURN CREATE_EMBEDDING('hello', 'local', 'hash', 65537)");
    show("RETURN CREATE_EMBEDDING('hello', 'local', 'nope', 8)");
    show("RETURN CREATE_EMBEDDING('hello world', 'local', 'hash', 1)");
    show("RETURN CREATE_EMBEDDING('a b', 'local', 'hash', 1), CREATE_EMBEDDING('a c', 'local', 'hash', 1), CREATE_EMBEDDING('a d', 'local', 'hash', 1), CREATE_EMBEDDING('a e', 'local', 'hash', 1)");
}

} // namespace
