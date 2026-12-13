// End-to-end tests of the graph module's features through the client API (creekdb::Connection):
// recursive patterns, the algo extension, full-text and vector search. Expected answers are
// Kuzu 0.11.3's on the same data (probed with the reference shell).

#include <cmath>
#include <filesystem>
#include <set>
#include <unistd.h>
#include <sstream>

#include <gtest/gtest.h>

#include "creekdb/creekdb.h"
#include "graph/recursive.h"

using namespace creekdb;

namespace {

class GraphE2ETest : public ::testing::Test {
protected:
    void SetUp() override {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        db_ = std::make_unique<Database>(":memory:", config);
        conn_ = std::make_unique<Connection>(db_.get());
    }

    // Runs every statement; the last result's rows, each value printed with Value::toString().
    std::vector<std::vector<std::string>> rows(const std::string& query) {
        auto r = conn_->query(query);
        QueryResult* last = nullptr;
        for (QueryResult* x = r.get(); x; x = x->getNextResult()) {
            EXPECT_TRUE(x->isSuccess()) << query << "\n" << x->getErrorMessage();
            if (!x->isSuccess()) return {{"ERROR", x->getErrorMessage()}};
            last = x;
        }
        std::vector<std::vector<std::string>> out;
        for (uint64_t i = 0; last && i < last->getNumRows(); i++) {
            std::vector<std::string> row;
            for (uint64_t c = 0; c < last->getNumColumns(); c++) {
                row.push_back(last->getValue(i, c).toString());
            }
            out.push_back(row);
        }
        return out;
    }
    void run(const std::string& query) { rows(query); }

    // Compares rows with expected text rows ("1|0.25|x"): numbers within 1e-6, the rest exactly.
    void expectRows(const std::string& query, const std::vector<std::string>& expected) {
        auto got = rows(query);
        ASSERT_EQ(got.size(), expected.size()) << query;
        for (size_t i = 0; i < got.size(); i++) {
            std::vector<std::string> want;
            std::stringstream ss(expected[i]);
            std::string f;
            while (std::getline(ss, f, '|')) want.push_back(f);
            if (!expected[i].empty() && expected[i].back() == '|') want.push_back("");
            ASSERT_EQ(got[i].size(), want.size()) << query << " row " << i;
            for (size_t c = 0; c < want.size(); c++) {
                char* end = nullptr;
                double w = std::strtod(want[c].c_str(), &end);
                bool numeric = end && *end == '\0' && !want[c].empty();
                if (numeric) {
                    EXPECT_NEAR(std::strtod(got[i][c].c_str(), nullptr), w, 1e-6)
                        << query << " row " << i << " column " << c;
                } else {
                    EXPECT_EQ(got[i][c], want[c]) << query << " row " << i << " column " << c;
                }
            }
        }
    }

    // Kuzu probe graph: 0->1, 1->2, 2->0, 2->3, 3->4, 4->3, 1->1 (all w 1.0); 5 isolated.
    void probeGraph() {
        run("CREATE NODE TABLE N(id INT64, name STRING, PRIMARY KEY(id));"
            "CREATE REL TABLE E(FROM N TO N, w DOUBLE);");
        run("CREATE (:N {id: 0, name: 'a'}), (:N {id: 1, name: 'b'}), (:N {id: 2, name: 'c'}), "
            "(:N {id: 3, name: 'd'}), (:N {id: 4, name: 'e'}), (:N {id: 5, name: 'f'});");
        for (auto [a, b] :
            std::vector<std::pair<int, int>>{{0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 3}, {1, 1}}) {
            run("MATCH (a:N {id: " + std::to_string(a) + "}), (b:N {id: " + std::to_string(b) +
                "}) CREATE (a)-[:E {w: 1.0}]->(b);");
        }
    }

    std::unique_ptr<Database> db_;
    std::unique_ptr<Connection> conn_;
};

} // namespace

// OP-20a..e through MATCH (the query engine plans them onto graph::recursiveExtend).
TEST_F(GraphE2ETest, RecursivePatternsMatchKuzu) {
    probeGraph();
    expectRows("MATCH (a:N {id: 0})-[e:E*1..3]->(b) RETURN b.id, length(e), count(*) "
               "ORDER BY b.id, length(e);",
        {"0|3|1", "1|1|1", "1|2|1", "1|3|1", "2|2|1", "2|3|1", "3|3|1"});
    expectRows("MATCH (a:N {id: 0})-[e:E* TRAIL 1..4]->(b) RETURN count(*);", {"9"});
    expectRows("MATCH (a:N {id: 1})-[e:E* TRAIL 1..2]-(b) RETURN count(*);", {"11"});
    expectRows("MATCH (a:N {id: 0})-[e:E* SHORTEST 1..4]->(b) RETURN b.id, length(e) ORDER BY b.id;",
        {"1|1", "2|2", "3|3", "4|4"});
    expectRows("MATCH (a:N {id: 0})-[e:E* ALL SHORTEST 1..4]-(b) RETURN b.id, length(e), count(*) "
               "ORDER BY b.id;",
        {"1|1|1", "2|1|1", "3|2|1", "4|3|2"});
    expectRows("MATCH (a:N {id: 0})-[e:E* ALL WSHORTEST(w)]->(b) RETURN b.id, count(*) ORDER BY b.id;",
        {"1|1", "2|1", "3|1", "4|1"});
    expectRows("MATCH p = (a:N {id: 0})-[e:E*1..2]->(b) RETURN length(p) ORDER BY length(p);",
        {"1", "2", "2"});
    expectRows("MATCH (a:N {id: 0})-[e:E* WSHORTEST(w) 1..4]->(b) RETURN b.id ORDER BY b.id;",
        {"1", "2", "3", "4"});
}

// OP-20b: ACYCLIC never repeats a node except closing at the source (Kuzu 0.11.3 also returns
// paths repeating intermediate nodes; see recursive.h).
TEST_F(GraphE2ETest, AcyclicPaths) {
    probeGraph();
    // 0->1, 0->1->2, 0->1->2->0 (closes), 0->1->2->3, 0->1->2->3->4.
    expectRows("MATCH (a:N {id: 0})-[e:E* ACYCLIC 1..4]->(b) RETURN b.id, length(e) "
               "ORDER BY length(e), b.id;",
        {"1|1", "2|2", "0|3", "3|3", "4|4"});
}

// XT-10..16 through CALL on a projected graph; values are Kuzu's.
TEST_F(GraphE2ETest, AlgorithmsMatchKuzu) {
    probeGraph();
    run("CALL PROJECT_GRAPH('G', ['N'], ['E']);");
    expectRows("CALL page_rank('G') RETURN node.id, rank ORDER BY node.id;",
        {"0|0.059400", "1|0.131405", "2|0.080887", "3|0.291611", "4|0.270030", "5|0.025000"});
    // dampingFactor 0.5, maxIterations 100, tolerance 1e-7, normalizeInitial false.
    expectRows("CALL pr('G', 0.5, 100, 0.0000001, false) RETURN node.id, rank ORDER BY node.id;",
        {"0|0.695652", "1|1.130435", "2|0.782609", "3|1.260870", "4|1.130435", "5|0.500000"});
    expectRows("CALL page_rank('G', normalizeInitial := false, dampingFactor := 0.5, "
               "maxIterations := 100) RETURN node.id, rank ORDER BY node.id;",
        {"0|0.695652", "1|1.130435", "2|0.782609", "3|1.260870", "4|1.130435", "5|0.500000"});
    EXPECT_FALSE(conn_->query("CALL page_rank('G', damping := 0.5) RETURN *;")->isSuccess());
    expectRows("CALL weakly_connected_components('G') RETURN node.id, group_id ORDER BY node.id;",
        {"0|0", "1|0", "2|0", "3|0", "4|0", "5|5"});
    expectRows("CALL scc('G') RETURN node.id, group_id ORDER BY node.id;",
        {"0|0", "1|0", "2|0", "3|3", "4|3", "5|5"});
    expectRows("CALL strongly_connected_components_kosaraju('G') RETURN node.id, group_id ORDER BY node.id;",
        {"0|0", "1|0", "2|0", "3|3", "4|3", "5|5"});
    expectRows("CALL k_core_decomposition('G') RETURN node.id, k_degree ORDER BY node.id;",
        {"0|2", "1|2", "2|2", "3|2", "4|2", "5|0"});
    expectRows("CALL louvain('G') RETURN node.id, louvain_id ORDER BY node.id;",
        {"0|0", "1|0", "2|0", "3|1", "4|1", "5|-1"});
    // `node` is the whole node, as in Kuzu.
    expectRows("CALL wcc('G') RETURN node, group_id ORDER BY node.id LIMIT 1;",
        {"{_ID: 0:0, _LABEL: N, id: 0, name: a}|0"});
    expectRows("CALL SHOW_PROJECTED_GRAPHS() RETURN *;", {"G|NATIVE"});
    expectRows("CALL PROJECTED_GRAPH_INFO('G') RETURN *;", {"NODE|N|", "REL|E|"});
    // Spanning forest (XT-16): one tree over 0..4 (4 edges), 5 alone.
    expectRows("CALL spanning_forest('G', 'w') RETURN count(*), sum(weight);", {"4|4.0"});
    expectRows("CALL sf('G', weightProperty := 'w', variant := 'max') RETURN count(*), "
               "min(src.id);",
        {"4|0"});
    // Deleted nodes are not part of the graph (Kuzu 0.11.3 still returns them).
    run("MATCH (n:N {id: 5}) DETACH DELETE n;");
    expectRows("CALL page_rank('G') RETURN count(*), max(node.id);", {"5|4"});
    expectRows("CALL wcc('G') RETURN count(DISTINCT group_id);", {"1"});
    run("CALL DROP_PROJECTED_GRAPH('G');");
    auto r = conn_->query("CALL page_rank('G') RETURN *;");
    EXPECT_FALSE(r->isSuccess());
}

// Kuzu probe graph 2 (multi-edges, self-loops): k-core and Louvain.
TEST_F(GraphE2ETest, CoresAndCommunitiesOnMultigraph) {
    run("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id)); CREATE REL TABLE E(FROM N TO N);");
    run("UNWIND range(0, 6) AS i CREATE (:N {id: i});");
    for (auto [a, b] : std::vector<std::pair<int, int>>{
             {0, 1}, {0, 1}, {1, 0}, {2, 2}, {2, 3}, {3, 4}, {4, 2}, {5, 5}}) {
        run("MATCH (a:N {id: " + std::to_string(a) + "}), (b:N {id: " + std::to_string(b) +
            "}) CREATE (a)-[:E]->(b);");
    }
    run("CALL PROJECT_GRAPH('H', ['N'], ['E']);");
    expectRows("CALL kcore('H') RETURN node.id, k_degree ORDER BY node.id;",
        {"0|3", "1|3", "2|2", "3|2", "4|2", "5|2", "6|0"});
    expectRows("CALL louvain('H') RETURN node.id, louvain_id ORDER BY node.id;",
        {"0|0", "1|0", "2|1", "3|1", "4|1", "5|2", "6|-1"});
    expectRows("CALL wcc('H') RETURN node.id, group_id ORDER BY node.id;",
        {"0|0", "1|0", "2|2", "3|2", "4|2", "5|5", "6|6"});
    expectRows("CALL page_rank('H') RETURN node.id, rank ORDER BY node.id;",
        {"0|0.142857", "1|0.142857", "2|0.205738", "3|0.108870", "4|0.113964", "5|0.142857",
            "6|0.021429"});
}

// The query text and the vector are parameters of a prepared statement. A batch runs set by set, so it
// answers what each set answers alone (the ledger's entry was that they were refused).
TEST_F(GraphE2ETest, IndexQueriesTakeParameters) {
    run("CREATE NODE TABLE D(id INT64, body STRING, emb FLOAT[2], PRIMARY KEY(id));");
    run("CREATE (:D {id: 0, body: 'graph kernels', emb: [1.0, 0.0]}), (:D {id: 1, body: 'river boats', emb: [0.0, 1.0]}), "
        "(:D {id: 2, body: 'graph boats', emb: [0.7, 0.7]});");
    run("CALL CREATE_FTS_INDEX('D', 'words', ['body']);");
    run("CALL CREATE_VECTOR_INDEX('D', 'near', 'emb');");
    Connection conn(db_.get());
    const auto answers = [](QueryResult& r, uint64_t from = 0) {
        std::vector<std::string> out;
        for (uint64_t i = 0; i < r.getNumRows(); i++) {
            std::string s;
            for (uint64_t c = from; c < r.getNumColumns(); c++) {
                s += (c > from ? "|" : "") + r.getValue(i, c).toString();
            }
            out.push_back(s);
        }
        std::sort(out.begin(), out.end());
        return out;
    };
    const auto vec = [](float a, float b) { return Value::nested(LogicalType::list(TypeID::FLOAT), {Value::fixed(TypeID::FLOAT, a), Value::fixed(TypeID::FLOAT, b)}); };
    struct Case {
        std::string query;
        std::vector<Parameters> sets;
    };
    const std::vector<Case> cases = {
        {"CALL QUERY_FTS_INDEX('D', 'words', $q) RETURN node.id, score",
            {{{"q", Value(std::string("kernels"))}}, {{"q", Value(std::string("boats"))}}, {{"q", Value(std::string("nothing"))}}}},
        {"CALL QUERY_VECTOR_INDEX('D', 'near', $v, $k) RETURN node.id, distance",
            {{{"v", vec(1.0f, 0.0f)}, {"k", Value(int64_t{1})}}, {{"v", vec(0.0f, 1.0f)}, {"k", Value(int64_t{2})}}}},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.query);
        auto stmt = conn.prepare(c.query);
        ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
        std::vector<std::string> expected;
        for (size_t i = 0; i < c.sets.size(); i++) {
            // The same as the query written out, and each row of the batch under its set.
            auto one = conn.execute(stmt.get(), c.sets[i]);
            ASSERT_TRUE(one->isSuccess()) << one->getErrorMessage();
            for (const auto& row : answers(*one)) {
                expected.push_back(std::to_string(i) + "|" + row);
            }
        }
        std::sort(expected.begin(), expected.end());
        EXPECT_FALSE(expected.empty());
        auto batch = conn.executeBatch(stmt.get(), c.sets);
        ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
        EXPECT_EQ(answers(*batch), expected);
    }
    auto words = conn.prepare("CALL QUERY_FTS_INDEX('D', 'words', $q) RETURN node.id");
    auto one = conn.execute(words.get(), {{"q", Value(std::string("kernels"))}});
    ASSERT_TRUE(one->isSuccess()) << one->getErrorMessage();
    EXPECT_EQ(answers(*one), std::vector<std::string>{"0"});
    expectRows("CALL QUERY_FTS_INDEX('D', 'words', 'kernels') RETURN node.id;", {"0"});
    auto nearest = conn.prepare("CALL QUERY_VECTOR_INDEX('D', 'near', $v, 1) RETURN node.id");
    auto closest = conn.execute(nearest.get(), {{"v", vec(0.0f, 1.0f)}});
    ASSERT_TRUE(closest->isSuccess()) << closest->getErrorMessage();
    EXPECT_EQ(answers(*closest), std::vector<std::string>{"1"});
    // A missing vector is an error for its set.
    EXPECT_FALSE(conn.execute(nearest.get(), {{"v", Value::null(TypeID::ANY)}})->isSuccess());
}

// XT-20..25: scores, conjunctive / K / B / TOP, STEM, TOKENIZE; values are Kuzu's.
TEST_F(GraphE2ETest, FullTextSearchMatchesKuzu) {
    run("CREATE NODE TABLE D(id INT64, title STRING, body STRING, PRIMARY KEY(id));");
    run("CREATE (:D {id: 0, title: 'graph databases', body: 'Graph databases store nodes and "
        "edges. Edges connect nodes.'}), (:D {id: 1, title: 'GPU computing', body: 'GPUs run many "
        "threads; graph algorithms run fast on GPUs.'}), (:D {id: 2, title: 'cooking', body: 'The "
        "art of cooking pasta and the running of kitchens.'}), (:D {id: 3, title: 'the the', body: "
        "'a an the of'});");
    expectRows("CALL CREATE_FTS_INDEX('D', 'idx', ['title', 'body']);",
        {"Index idx has been created."});
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx', 'graph') RETURN node.id, score ORDER BY score DESC;",
        {"0|0.269024", "1|0.192034"});
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx', 'graph GPUs running') RETURN node.id, score "
               "ORDER BY score DESC;",
        {"1|1.022473", "0|0.269024", "2|0.233513"});
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx', 'graph GPUs', conjunctive := true) RETURN node.id, score;",
        {"1|0.753449"});
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx', 'graph nodes', K := 2.0, B := 0.5) RETURN node.id, score "
               "ORDER BY score DESC;",
        {"0|0.910128", "1|0.194163"});
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx', 'graph nodes edges run', TOP := 2) RETURN node.id, score "
               "ORDER BY score DESC;",
        {"0|1.391855", "1|0.461058"});
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx', 'the') RETURN node.id;", {});
    expectRows("RETURN stem('running', 'english'), stem('generously', 'porter'), "
               "stem('caresses', 'english');",
        {"run|gener|caress"});
    expectRows("RETURN tokenize('Hello, World! GPU-based');", {"[hello, world, gpu, based]"});
    // XT-21: other Snowball languages (Kuzu's results).
    expectRows("RETURN stem('kategorierne', 'danish'), stem('gebouwen', 'dutch'), "
               "stem('continuellement', 'french'), stem('aufeinanderfolgenden', 'german'), "
               "stem('abbandonata', 'italian'), stem('havneområdene', 'norwegian'), "
               "stem('quilométricas', 'portuguese'), stem('cantaríamos', 'spanish'), "
               "stem('ögonblickets', 'swedish');",
        {"kategori|gebouw|continuel|aufeinanderfolg|abbandon|havneområd|quilométr|cant|ögonblicket"});
    expectRows("CALL DROP_FTS_INDEX('D', 'idx');", {"Index idx has been dropped."});
    EXPECT_FALSE(conn_->query("CALL QUERY_FTS_INDEX('D', 'idx', 'graph') RETURN *;")->isSuccess());
    // Stopwords from a node table.
    run("CREATE NODE TABLE S(w STRING, PRIMARY KEY(w)); CREATE (:S {w: 'graph'});");
    run("CALL CREATE_FTS_INDEX('D', 'idx2', ['title'], stemmer := 'porter', stopwords := 'S');");
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx2', 'graph') RETURN node.id;", {});
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx2', 'databases') RETURN node.id;", {"0"});
    // Stopwords from a file (one per line).
    auto path = std::string(::testing::TempDir()) + "creekdb_stopwords.csv";
    FILE* f = fopen(path.c_str(), "w");
    fputs("cooking\ncomputing\n", f);
    fclose(f);
    run("CALL CREATE_FTS_INDEX('D', 'idx3', ['title'], stopwords := '" + path + "');");
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx3', 'cooking') RETURN node.id;", {});
    expectRows("CALL QUERY_FTS_INDEX('D', 'idx3', 'gpu') RETURN node.id;", {"1"});
}

// Found by BM-09 on a real corpus: four words were missing from the stopword list, which shifts every
// score through the average document length, and a disjunctive query must keep its stopwords. The
// expected rows are Kuzu 0.11.3's.
TEST_F(GraphE2ETest, FullTextStopwordsMatchKuzu) {
    run("CREATE NODE TABLE L(id INT64, body STRING, PRIMARY KEY(id));");
    run("CREATE (:L {id: 1, body: 'apple anyways'}), (:L {id: 2, body: 'apple anyway'}), "
        "(:L {id: 3, body: 'apple pie pie'}), (:L {id: 4, body: 'apple'});");
    run("CALL CREATE_FTS_INDEX('L', 'ix', ['body'], stemmer := 'porter');");
    expectRows("CALL QUERY_FTS_INDEX('L', 'ix', 'apple', top := 10) RETURN node.id, round(score, 6) ORDER BY node.id;",
        {"1|0.052982", "2|0.052982", "3|0.032473", "4|0.052982"});
    run("CREATE NODE TABLE Q(id INT64, body STRING, PRIMARY KEY(id));");
    run("CREATE (:Q {id: 1, body: 'whats up doc'}), (:Q {id: 2, body: 'ons offer apple'}), "
        "(:Q {id: 3, body: 'apple pie'}), (:Q {id: 4, body: 'whats apple'});");
    run("CALL CREATE_FTS_INDEX('Q', 'ix', ['body'], stemmer := 'porter');");
    // 'what' is a stopword, and the stem of 'whats'.
    expectRows("CALL QUERY_FTS_INDEX('Q', 'ix', 'what', top := 10) RETURN node.id, round(score, 6) ORDER BY node.id;",
        {"1|0.315365", "4|0.315365"});
    expectRows("CALL QUERY_FTS_INDEX('Q', 'ix', 'what apple', top := 10) RETURN node.id, round(score, 6) ORDER BY node.id;",
        {"1|0.315365", "2|0.136314", "3|0.162278", "4|0.477643"});
    expectRows("CALL QUERY_FTS_INDEX('Q', 'ix', 'what apple', conjunctive := true, top := 10) RETURN node.id, round(score, 6) ORDER BY node.id;",
        {"2|0.136314", "3|0.162278", "4|0.162278"});
    expectRows("CALL QUERY_FTS_INDEX('Q', 'ix', 'what', conjunctive := true, top := 10) RETURN node.id;", {});
}

// XT-30..32: Kuzu's distances for every metric.
TEST_F(GraphE2ETest, VectorSearchMatchesKuzu) {
    run("CREATE NODE TABLE V(id INT64, emb FLOAT[3], PRIMARY KEY(id));");
    run("CREATE (:V {id: 0, emb: [1.0, 0.0, 0.0]}), (:V {id: 1, emb: [0.0, 1.0, 0.0]}), "
        "(:V {id: 2, emb: [1.0, 1.0, 0.0]}), (:V {id: 3, emb: [-1.0, 0.5, 2.0]}), "
        "(:V {id: 4, emb: [2.0, 2.0, 2.0]});");
    run("CALL CREATE_VECTOR_INDEX('V', 'idx_cos', 'emb');");
    run("CALL CREATE_VECTOR_INDEX('V', 'idx_l2', 'emb', metric := 'l2');");
    run("CALL CREATE_VECTOR_INDEX('V', 'idx_l2sq', 'emb', metric := 'l2sq');");
    run("CALL CREATE_VECTOR_INDEX('V', 'idx_dot', 'emb', metric := 'dotproduct');");
    expectRows("CALL QUERY_VECTOR_INDEX('V', 'idx_cos', [1.0, 0.5, 0.0], 3) RETURN node.id, distance "
               "ORDER BY distance;",
        {"2|0.051317", "0|0.105573", "4|0.225403"});
    expectRows("CALL QUERY_VECTOR_INDEX('V', 'idx_l2', [1.0, 0.5, 0.0], 3) RETURN node.id, distance "
               "ORDER BY distance, node.id;",
        {"0|0.5", "2|0.5", "1|1.118034"});
    expectRows("CALL QUERY_VECTOR_INDEX('V', 'idx_l2sq', [1.0, 0.5, 0.0], 3) RETURN node.id, distance "
               "ORDER BY distance, node.id;",
        {"0|0.25", "2|0.25", "1|1.25"});
    expectRows("CALL QUERY_VECTOR_INDEX('V', 'idx_dot', [1.0, 0.5, 0.0], 3) RETURN node.id, distance "
               "ORDER BY distance;",
        {"3|-0.75", "1|0.5", "0|1.0"});
    expectRows("CALL DROP_VECTOR_INDEX('V', 'idx_cos');", {"Index idx_cos has been dropped."});
    EXPECT_FALSE(conn_->query(
        "CALL QUERY_VECTOR_INDEX('V', 'idx_cos', [1.0, 0.5, 0.0], 3) RETURN *;")->isSuccess());
}


// PROJECT_GRAPH with node / rel predicates (XT-11.., TF-05 hook); values are Kuzu's.
TEST_F(GraphE2ETest, ProjectedGraphPredicatesMatchKuzu) {
    probeGraph();
    run("MATCH (a:N {id: 3})-[e:E]->(b:N {id: 4}) SET e.w = 3.0;");
    run("CALL PROJECT_GRAPH('H', {'N': 'n.id <> 2'}, ['E']);");
    expectRows("CALL page_rank('H') RETURN node.id, rank ORDER BY node.id;",
        {"0|0.03", "1|0.37", "3|0.2", "4|0.2", "5|0.03"});
    expectRows("CALL wcc('H') RETURN node.id, group_id ORDER BY node.id;",
        {"0|0", "1|0", "3|3", "4|3", "5|5"});
    run("CALL PROJECT_GRAPH('R', ['N'], {'E': 'r.w < 2.0'});");
    expectRows("CALL page_rank('R') RETURN node.id, rank ORDER BY node.id;",
        {"0|0.059400", "1|0.131405", "2|0.080887", "3|0.080650", "4|0.025000", "5|0.025000"});
    expectRows("CALL k_core_decomposition('R') RETURN node.id, k_degree ORDER BY node.id;",
        {"0|2", "1|2", "2|2", "3|1", "4|1", "5|0"});
    run("CALL PROJECT_GRAPH('B', {'N': 'n.name <> \\'c\\''}, {'E': 'r.w > 2.0'});");
    expectRows("CALL wcc('B') RETURN node.id, group_id ORDER BY node.id;",
        {"0|0", "1|1", "3|3", "4|3", "5|5"});
    expectRows("CALL PROJECTED_GRAPH_INFO('B') RETURN *;",
        {"NODE|N|n.name <> 'c'", "REL|E|r.w > 2.0"});
}

// XT-17: direction := 'BACKWARD' equals the algorithm on the reversed rels, 'BOTH' on both.
TEST_F(GraphE2ETest, ProjectedGraphDirection) {
    probeGraph();
    run("CREATE REL TABLE Rev(FROM N TO N, w DOUBLE);");
    run("MATCH (a:N)-[e:E]->(b:N) CREATE (b)-[:Rev {w: e.w}]->(a);");
    run("CALL PROJECT_GRAPH('Back', ['N'], ['E'], 'backward');");
    run("CALL PROJECT_GRAPH('Reversed', ['N'], ['Rev']);");
    auto back = rows("CALL page_rank('Back') RETURN node.id, rank ORDER BY node.id;");
    auto reversed = rows("CALL page_rank('Reversed') RETURN node.id, rank ORDER BY node.id;");
    EXPECT_EQ(back, reversed);
    run("CALL PROJECT_GRAPH('Both', ['N'], ['E'], direction := 'both');");
    run("CALL PROJECT_GRAPH('Union', ['N'], ['E', 'Rev']);");
    EXPECT_EQ(rows("CALL page_rank('Both') RETURN node.id, rank ORDER BY node.id;"),
        rows("CALL page_rank('Union') RETURN node.id, rank ORDER BY node.id;"));
    EXPECT_FALSE(conn_->query("CALL PROJECT_GRAPH('X', ['N'], ['E'], 'sideways');")->isSuccess());
}

// XT-33: a projected graph's node predicate restricts the vector search; Kuzu's values.
TEST_F(GraphE2ETest, VectorSearchThroughProjectedGraph) {
    run("CREATE NODE TABLE V(id INT64, emb FLOAT[3], PRIMARY KEY(id));");
    run("CREATE (:V {id: 0, emb: [1.0, 0.0, 0.0]}), (:V {id: 1, emb: [0.0, 1.0, 0.0]}), "
        "(:V {id: 2, emb: [1.0, 1.0, 0.0]}), (:V {id: 3, emb: [-1.0, 0.5, 2.0]}), "
        "(:V {id: 4, emb: [2.0, 2.0, 2.0]});");
    run("CALL CREATE_VECTOR_INDEX('V', 'idx_cos', 'emb');");
    run("CALL PROJECT_GRAPH('PG', {'V': 'n.id <> 2'}, []);");
    expectRows("CALL QUERY_VECTOR_INDEX('PG', 'idx_cos', [1.0, 0.5, 0.0], 3) RETURN node.id, distance "
               "ORDER BY distance;",
        {"0|0.105573", "4|0.225403", "1|0.552786"});
}

// XT-20 / XT-24 / XT-30 / XT-34: indexes are catalog entries (SHOW_INDEXES, persistence) and
// follow later writes.
TEST_F(GraphE2ETest, IndexesPersistAndFollowWrites) {
    auto dir = std::string(::testing::TempDir()) + "creekdb_graph_index_" + std::to_string(getpid());
    std::filesystem::remove_all(dir);
    {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        Database db(dir, config);
        Connection conn(&db);
        auto q = [&](const std::string& text) {
            auto r = conn.query(text);
            EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
            return r->isSuccess() ? r->toString() : r->getErrorMessage();
        };
        q("CREATE NODE TABLE D(id INT64, body STRING, emb FLOAT[2], PRIMARY KEY(id));");
        q("CREATE (:D {id: 0, body: 'graph databases', emb: [1.0, 0.0]}), "
          "(:D {id: 1, body: 'gpu kernels', emb: [0.0, 1.0]});");
        EXPECT_EQ(q("CALL CREATE_FTS_INDEX('D', 'f', ['body'], stemmer := 'porter');"),
            "Index f has been created.");
        q("CALL CREATE_VECTOR_INDEX('D', 'v', 'emb', metric := 'l2');");
        EXPECT_EQ(q("CALL QUERY_FTS_INDEX('D', 'f', 'kernel') RETURN node.id;"), "1");
        // Writes after the index was built are seen by the next query.
        q("CREATE (:D {id: 2, body: 'more gpu kernels', emb: [0.1, 0.9]});");
        EXPECT_EQ(q("CALL QUERY_FTS_INDEX('D', 'f', 'kernels') RETURN node.id ORDER BY node.id;"),
            "1\n2");
        q("MATCH (d:D {id: 1}) SET d.body = 'nothing here';");
        EXPECT_EQ(q("CALL QUERY_FTS_INDEX('D', 'f', 'kernels') RETURN node.id ORDER BY node.id;"), "2");
        EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('D', 'v', [0.0, 1.0], 1) RETURN node.id;"), "1");
        q("MATCH (d:D {id: 1}) DELETE d;");
        EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('D', 'v', [0.0, 1.0], 1) RETURN node.id;"), "2");
        EXPECT_EQ(q("CALL SHOW_INDEXES() RETURN index_name, index_type, extension_loaded "
                    "ORDER BY index_name;"),
            "f|FTS|true\nv|HNSW|true");
    }
    {
        // After reopening: the definitions come back from the catalog, the GPU indexes are rebuilt.
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        Database db(dir, config);
        Connection conn(&db);
        auto r = conn.query("CALL QUERY_FTS_INDEX('D', 'f', 'kernels') RETURN node.id;");
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        EXPECT_EQ(r->toString(), "2");
        r = conn.query("CALL SHOW_INDEXES() RETURN index_name, index_definition ORDER BY index_name;");
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        EXPECT_EQ(r->toString(),
            "f|CALL CREATE_FTS_INDEX('D', 'f', ['body'], stemmer := 'porter')\n"
            "v|CALL CREATE_VECTOR_INDEX('D', 'v', 'emb', metric := 'l2')");
        r = conn.query("CALL DROP_FTS_INDEX('D', 'f');");
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        r = conn.query("CALL SHOW_INDEXES() RETURN index_name;");
        EXPECT_EQ(r->toString(), "v");
    }
    std::filesystem::remove_all(dir);
}

// Review 3, X-C1: CREATE_FTS_INDEX on a table without rows ended the process (SIGSEGV in normalize():
// an empty strings column has no offsets child). Schema and indexes first, data later is the usual order.
TEST_F(GraphE2ETest, FtsIndexOnAnEmptyTable) {
    run("CREATE NODE TABLE D(id INT64, title STRING, body STRING, PRIMARY KEY(id));");
    expectRows("CALL CREATE_FTS_INDEX('D', 'words', ['title', 'body']);", {"Index words has been created."});
    expectRows("CALL QUERY_FTS_INDEX('D', 'words', 'kernels') RETURN node.id, score;", {});
    expectRows("CALL QUERY_FTS_INDEX('D', 'words', 'gpu kernels', conjunctive := true, TOP := 3) RETURN node.id;", {});
    auto prepared = conn_->prepare("CALL QUERY_FTS_INDEX('D', 'words', $q) RETURN node.id");
    ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
    auto batch = conn_->executeBatch(prepared.get(), {{{"q", Value(std::string("kernels"))}}, {{"q", Value(std::string("gpu"))}}});
    ASSERT_TRUE(batch->isSuccess()) << batch->getErrorMessage();
    EXPECT_EQ(batch->getNumRows(), 0u);
    // The index follows the rows that arrive afterwards, and an emptied table is empty again.
    run("CREATE (:D {id: 0, title: 'one', body: 'gpu kernels'}), (:D {id: 1, title: 'two', body: 'graph databases'});");
    expectRows("CALL QUERY_FTS_INDEX('D', 'words', 'kernels') RETURN node.id;", {"0"});
    expectRows("CALL QUERY_FTS_INDEX('D', 'words', 'two graph') RETURN node.id ORDER BY node.id;", {"1"});
    run("MATCH (d:D) DELETE d;");
    expectRows("CALL QUERY_FTS_INDEX('D', 'words', 'kernels') RETURN node.id;", {});
    // Rows whose text is all NULL, and a second index built on them.
    run("CREATE (:D {id: 5}), (:D {id: 6});");
    expectRows("CALL CREATE_FTS_INDEX('D', 'nulls', ['body']);", {"Index nulls has been created."});
    expectRows("CALL QUERY_FTS_INDEX('D', 'nulls', 'kernels') RETURN node.id;", {});
}

// OP-20e: WSHORTEST / ALL WSHORTEST with COST(e) and path values; values are Kuzu's.
TEST_F(GraphE2ETest, WeightedShortestPathsMatchKuzu) {
    run("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id)); CREATE REL TABLE E(FROM N TO N, w DOUBLE);");
    run("UNWIND range(0, 4) AS i CREATE (:N {id: i});");
    for (auto [a, b, w] : std::vector<std::tuple<int, int, double>>{
             {0, 1, 1}, {1, 2, 1}, {2, 3, 1}, {0, 3, 10}, {0, 2, 2}, {3, 4, 0}}) {
        run("MATCH (a:N {id: " + std::to_string(a) + "}), (b:N {id: " + std::to_string(b) +
            "}) CREATE (a)-[:E {w: " + std::to_string(w) + "}]->(b);");
    }
    expectRows("MATCH (a:N {id: 0})-[e:E* WSHORTEST(w)]->(b) RETURN b.id, length(e), cost(e), "
               "properties(nodes(e), 'id') ORDER BY b.id;",
        {"1|1|1.0|[]", "2|1|2.0|[]", "3|2|3.0|[2]", "4|3|3.0|[2, 3]"});
    expectRows("MATCH (a:N {id: 0})-[e:E* ALL WSHORTEST(w)]->(b) RETURN b.id, length(e), cost(e) "
               "ORDER BY b.id, length(e);",
        {"1|1|1.0", "2|1|2.0", "2|2|2.0", "3|2|3.0", "3|3|3.0", "4|3|3.0", "4|4|3.0"});
    expectRows("MATCH p = (a:N {id: 0})-[e:E* WSHORTEST(w)]->(b:N {id: 4}) RETURN cost(p), "
               "properties(nodes(p), 'id');",
        {"3.0|[0, 2, 3, 4]"});
    EXPECT_FALSE(conn_->query("MATCH (a:N)-[e:E*1..2]->(b) RETURN cost(e);")->isSuccess());
}

TEST_F(GraphE2ETest, NamedPathValues) {
    probeGraph();
    expectRows("MATCH p = (a:N {id: 0})-[e:E*1..2]->(b) RETURN properties(nodes(p), 'id') "
               "ORDER BY length(p), b.id;",
        {"[0, 1]", "[0, 1, 1]", "[0, 1, 2]"});
}

// OP-20f / OP-21: recursive filters on rels and intermediate nodes, properties of path elements;
// Kuzu's answers on its probe graph.
TEST_F(GraphE2ETest, RecursiveFiltersAndPathProperties) {
    run("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id)); CREATE REL TABLE E(FROM N TO N, w DOUBLE);");
    run("UNWIND range(0, 4) AS i CREATE (:N {id: i});");
    for (auto [a, b, w] : std::vector<std::tuple<int, int, double>>{
             {0, 1, 1}, {1, 2, 1}, {2, 3, 1}, {0, 3, 10}, {0, 2, 2}, {3, 4, 0}}) {
        run("MATCH (a:N {id: " + std::to_string(a) + "}), (b:N {id: " + std::to_string(b) +
            "}) CREATE (a)-[:E {w: " + std::to_string(w) + "}]->(b);");
    }
    expectRows("MATCH (a:N {id: 0})-[e:E* 1..2 (r, n | WHERE r.w < 5.0 AND n.id <> 1)]->(b) "
               "RETURN b.id, length(e), properties(nodes(e), 'id') ORDER BY b.id;",
        {"1|1|[]", "2|1|[]", "3|2|[2]"});
    expectRows("MATCH (a:N {id: 0})-[e:E* SHORTEST 1..3 (r, n | WHERE n.id <> 2)]->(b) "
               "RETURN b.id, length(e), properties(nodes(e), 'id') ORDER BY b.id;",
        {"1|1|[]", "2|1|[]", "3|1|[]", "4|2|[3]"});
    expectRows("MATCH (a:N {id: 0})-[e:E*2..2]->(b:N {id: 3}) RETURN properties(rels(e), 'w') "
               "ORDER BY properties(rels(e), 'w');",
        {"[2.0, 1.0]"});
}

// KERN-E10: LIMIT goes into the variable-length search (it stops once enough paths are known), and
// the partial / materialized paths of one search are capped (pathBudget): past it the operator
// splits the work by first hop once, and a class that still does not fit runs without the cap
// (pinned host memory takes the overflow, as before).
TEST_F(GraphE2ETest, LimitStopsVariableLengthSearch) {
    auto complete = [&](int n) {
        run("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id)); CREATE REL TABLE E(FROM N TO N);");
        run("UNWIND range(0, " + std::to_string(n - 1) + ") AS i CREATE (:N {id: i});");
        run("MATCH (a:N), (b:N) WHERE a.id <> b.id CREATE (a)-[:E]->(b);");
    };
    // Dense: 20 nodes, 380 rels. From one node there are 19^12 walks of length 12 and about 10^13
    // acyclic paths, far beyond 1 GiB (and host memory): only LIMIT makes these answerable.
    complete(20);
    for (const std::string sem : {"", " TRAIL", " ACYCLIC"}) {
        const std::string pattern = "MATCH p = (a:N {id: 0})-[:E*" + sem + " 1..12]->(b) ";
        auto got = rows(pattern + "RETURN p LIMIT 5;");
        EXPECT_EQ(got.size(), 5u) << sem;
        EXPECT_EQ(rows(pattern + "RETURN length(p), b.id SKIP 3 LIMIT 2;"),
            (std::vector<std::vector<std::string>>{{"1", "4"}, {"1", "5"}})) << sem;
        // Longer paths only: the search goes down to level 4 and stops in it.
        EXPECT_EQ(rows("MATCH p = (a:N {id: 0})-[:E*" + sem + " 4..12]->(b) RETURN length(p) LIMIT 3;"),
            (std::vector<std::vector<std::string>>(3, {"4"}))) << sem;
    }
    run("DROP TABLE E; DROP TABLE N;");

    // Small: the limited rows are the first rows of the unlimited result (one source: by length,
    // then discovery order), with SKIP and lower bounds 0 and 2; with a filter on the destination
    // (no push-down) and several sources the rows are rows of the full result.
    complete(6);
    for (const std::string sem : {"", " TRAIL", " ACYCLIC"}) {
        for (const std::string bounds : {"1..4", "0..3", "2..4"}) {
            const std::string q = "MATCH p = (a:N {id: 0})-[:E*" + sem + " " + bounds + "]->(b) RETURN length(p), b.id, p";
            auto full = rows(q + ";");
            ASSERT_GT(full.size(), 40u) << q;
            for (int k : {1, 7, 40}) {
                auto got = rows(q + " LIMIT " + std::to_string(k) + ";");
                EXPECT_EQ(got, std::vector<std::vector<std::string>>(full.begin(), full.begin() + k)) << q << " " << k;
                got = rows(q + " SKIP 5 LIMIT " + std::to_string(k) + ";");
                EXPECT_EQ(got, std::vector<std::vector<std::string>>(full.begin() + 5, full.begin() + 5 + k))
                    << q << " SKIP 5 " << k;
            }
            const std::string filtered = "MATCH p = (a:N {id: 0})-[:E*" + sem + " " + bounds +
                                         "]->(b) WHERE b.id = 3 RETURN length(p), b.id, p";
            auto fullFiltered = rows(filtered + ";");
            auto gotFiltered = rows(filtered + " LIMIT 4;");
            EXPECT_EQ(gotFiltered, std::vector<std::vector<std::string>>(fullFiltered.begin(), fullFiltered.begin() + 4));
            const std::string multi = "MATCH (a:N) WHERE a.id < 3 MATCH p = (a)-[:E*" + sem + " " + bounds +
                                      "]->(b) RETURN a.id, length(p), b.id, p";
            auto fullMulti = rows(multi + ";");
            std::multiset<std::vector<std::string>> all(fullMulti.begin(), fullMulti.end());
            auto gotMulti = rows(multi + " LIMIT 30;");
            EXPECT_EQ(gotMulti.size(), 30u) << multi;
            for (const auto& r : gotMulti) {
                auto it = all.find(r);
                ASSERT_NE(it, all.end()) << multi;
                all.erase(it);
            }
        }
    }

    // Counted walks (no path variable): rows stand for several walks; LIMIT bounds their expansion too.
    const auto walks = rows("MATCH (a:N {id: 0})-[:E*1..4]->(b) RETURN b.id;");
    ASSERT_GT(walks.size(), 23u);
    EXPECT_EQ(rows("MATCH (a:N {id: 0})-[:E*1..4]->(b) RETURN b.id SKIP 20 LIMIT 3;"),
        std::vector<std::vector<std::string>>(walks.begin() + 20, walks.begin() + 23));
    // A budget smaller than one source's paths: split by first hop, every path still comes out; with a
    // budget below a single first hop's paths too (20), those classes run without it.
    // From node 0 of K6 with 1..4: 205 acyclic paths, 780 walks; per first hop 41 and 156.
    for (const std::string sem : {"", " ACYCLIC"}) {
        const std::string q = "MATCH p = (a:N {id: 0})-[:E*" + sem + " 1..4]->(b) RETURN p";
        auto full = rows(q + ";");
        setenv("GG_RECURSIVE_PATH_BUDGET", "200", 1);
        auto split = rows(q + ";");
        auto count = rows("MATCH p = (a:N {id: 0})-[:E*" + sem + " 1..4]->(b) RETURN count(*);");
        setenv("GG_RECURSIVE_PATH_BUDGET", "20", 1);
        auto over = rows(q + ";");
        auto overCount = rows("MATCH p = (a:N {id: 0})-[:E*" + sem + " 1..4]->(b) RETURN count(*);");
        auto many = rows("MATCH (a:N) MATCH p = (a)-[:E*" + sem + " 1..4]->(b) RETURN count(*);");
        unsetenv("GG_RECURSIVE_PATH_BUDGET");
        std::sort(full.begin(), full.end());
        std::sort(split.begin(), split.end());
        std::sort(over.begin(), over.end());
        EXPECT_EQ(split, full) << sem;
        EXPECT_EQ(over, full) << sem;
        EXPECT_EQ(count, (std::vector<std::vector<std::string>>{{std::to_string(full.size())}})) << sem;
        EXPECT_EQ(overCount, count) << sem;
        EXPECT_EQ(many, (std::vector<std::vector<std::string>>{{std::to_string(6 * full.size())}})) << sem;
    }
}

// KERN-O17: recursive node / rel predicates are evaluated for the nodes and rels the search reaches
// (lazy masks), and a multi-table topology is built once per set of table versions. The answers
// equal the whole-table masks' (GG_RECURSIVE_LAZY_MASKS=0) for node and rel predicates, rel groups
// over several tables, parameters, NULL properties, LABEL, every mode, and a frontier big enough to
// fall back to the whole mask.
TEST_F(GraphE2ETest, LazyPathPredicatesMatchWholeTableMasks) {
    run("CREATE NODE TABLE N(id INT64, x INT64, PRIMARY KEY(id)); CREATE NODE TABLE M(id INT64, x INT64, PRIMARY KEY(id));"
        "CREATE REL TABLE E(FROM N TO N, w INT64); CREATE REL TABLE F(FROM N TO M, w INT64);"
        "CREATE REL TABLE G(FROM M TO N, w DOUBLE);");
    run("UNWIND range(0, 299) AS i CREATE (:N {id: i, x: CASE WHEN i % 7 = 0 THEN NULL ELSE i % 5 END});");
    run("UNWIND range(0, 99) AS i CREATE (:M {id: i, x: CASE WHEN i % 4 = 0 THEN NULL ELSE i % 3 END});");
    run("UNWIND range(0, 2399) AS i MATCH (a:N {id: (i * 37) % 300}), (b:N {id: (i * 101 + 7) % 300}) "
        "CREATE (a)-[:E {w: CASE WHEN i % 11 = 0 THEN NULL ELSE i % 97 END}]->(b);");
    run("UNWIND range(0, 599) AS i MATCH (a:N {id: (i * 13) % 300}), (b:M {id: (i * 29 + 3) % 100}) "
        "CREATE (a)-[:F {w: i % 53}]->(b);");
    run("UNWIND range(0, 599) AS i MATCH (a:M {id: (i * 17) % 100}), (b:N {id: (i * 43 + 1) % 300}) "
        "CREATE (a)-[:G {w: CASE WHEN i % 9 = 0 THEN NULL ELSE (i % 23) * 1.5 END}]->(b);");
    auto sorted = [&](const std::string& q) {
        auto r = rows(q);
        std::sort(r.begin(), r.end());
        return r;
    };
    const std::vector<std::string> queries = {
        "MATCH (a:N {id: 0})-[e:E*1..3 (r, n | WHERE r.w > 20 AND n.x <> 3)]->(b) RETURN b.id, length(e), count(*);",
        "MATCH (a:N {id: 0})-[e:E*1..3 (r, n | WHERE (r.w IS NULL OR r.w > 50) AND (n.x IS NULL OR n.x = 1))]->(b) RETURN b.id, length(e), count(*);",
        "MATCH (a:N {id: 5})-[e:E|F|G*1..3 (r, n | WHERE r.w <> 6 AND n.x IS NOT NULL)]->(b) "
        "RETURN label(b), b.id, length(e), count(*);",
        "MATCH (a:N {id: 5})-[e:E|F|G*1..3 (r, n | WHERE label(n) = 'M' OR n.x > 1)]->(b) RETURN label(b), b.id, count(*);",
        "MATCH (a:N {id: 9})-[e:E*1..2 (r, n | WHERE r.w < 50 AND n.x >= 1)]-(b) RETURN b.id, count(*);",
        "MATCH (a:N {id: 9})-[e:E|F|G* TRAIL 1..3 (r, n | WHERE r.w > 5)]-(b) RETURN label(b), b.id, length(e), count(*);",
        "MATCH (a:N {id: 0})-[e:E* SHORTEST 1..6 (r, n | WHERE r.w > 10 AND n.x <> 2)]->(b) RETURN b.id, length(e);",
        "MATCH (a:N {id: 0})-[e:E|F|G* ALL SHORTEST 1..6 (r, n | WHERE n.x IS NOT NULL)]->(b) RETURN label(b), b.id, length(e), count(*);",
        "MATCH (a:N {id: 0})-[e:G|F* WSHORTEST(w) 1..6 (r, n | WHERE r.w > 3)]->(b) RETURN label(b), b.id, length(e), cost(e);",
        "MATCH p = (a:N {id: 3})-[e:E*1..3 (r, n | WHERE r.w > 30)]->(b) RETURN p;",
        // Many sources: the frontier is most of the table, the whole mask is computed once.
        "MATCH (a:N) WHERE a.id < 250 MATCH (a)-[e:E*1..2 (r, n | WHERE n.x > 2 AND r.w > 40)]->(b) RETURN count(*);",
        "MATCH (a:N) MATCH (a)-[e:E|F|G*1..2 (r, n | WHERE r.w > 40)]->(b) RETURN label(b), count(*);",
    };
    for (const auto& q : queries) {
        setenv("GG_RECURSIVE_LAZY_MASKS", "0", 1);
        auto whole = sorted(q);
        setenv("GG_RECURSIVE_LAZY_MASKS", "1", 1); // these tables are below the size lazy masks start at
        auto lazy = sorted(q);
        unsetenv("GG_RECURSIVE_LAZY_MASKS");
        EXPECT_EQ(lazy, whole) << q;
        EXPECT_FALSE(whole.empty()) << q;
    }
    // w is INT64 in E and F, DOUBLE in G: the predicate reads DOUBLE everywhere (whole-table masks
    // read the INT64 bits as doubles and let nothing through).
    for (const char* lazySetting : {"0", "1"}) {
        setenv("GG_RECURSIVE_LAZY_MASKS", lazySetting, 1);
        EXPECT_EQ(rows("MATCH (a:N)-[e:E|F|G*1..1 (r, n | WHERE r.w > 40)]->(b) RETURN count(*);"),
            rows("MATCH (a:N)-[r:E|F|G]->(b) WHERE r.w > 40 RETURN count(*);")) << lazySetting;
    }
    unsetenv("GG_RECURSIVE_LAZY_MASKS");
    // Parameters: a prepared statement (cached plan) run with several values equals the literal query.
    const std::string withParams =
        "MATCH (a:N {id: $s})-[e:E|F|G*1..3 (r, n | WHERE r.w > $w AND (n.x IS NULL OR n.x <> $x))]->(b) "
        "RETURN label(b), b.id, length(e), count(*) ORDER BY label(b), b.id, length(e);";
    auto prepared = conn_->prepare(withParams);
    setenv("GG_RECURSIVE_LAZY_MASKS", "1", 1);
    for (auto [src, w, x] : std::vector<std::tuple<int64_t, int64_t, int64_t>>{{0, 10, 2}, {5, 40, 1}, {0, 0, 4}}) {
        auto r = conn_->execute(prepared.get(), {{"s", Value(src)}, {"w", Value(w)}, {"x", Value(x)}});
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        std::vector<std::vector<std::string>> got;
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            std::vector<std::string> row;
            for (uint64_t c = 0; c < r->getNumColumns(); c++) row.push_back(r->getValue(i, c).toString());
            got.push_back(row);
        }
        std::string literal = withParams;
        for (auto [name, v] : std::vector<std::pair<std::string, int64_t>>{{"$s", src}, {"$w", w}, {"$x", x}}) {
            literal.replace(literal.find(name), name.size(), std::to_string(v));
        }
        setenv("GG_RECURSIVE_LAZY_MASKS", "0", 1);
        auto whole = rows(literal);
        setenv("GG_RECURSIVE_LAZY_MASKS", "1", 1);
        EXPECT_EQ(got, whole) << src << " " << w << " " << x;
    }
    unsetenv("GG_RECURSIVE_LAZY_MASKS");
    // The multi-table topology of E|F|G is built once while the tables stay the same, again after a write.
    const std::string multi = "MATCH (a:N {id: 1})-[e:E|F|G*1..2]->(b) RETURN count(*);";
    auto first = rows(multi);
    const auto built = graph::unifiedTopologyBuilds();
    EXPECT_EQ(rows(multi), first);
    EXPECT_EQ(rows("MATCH (a:N {id: 2})-[e:E|F|G*1..2]->(b) RETURN count(*);").size(), 1u);
    EXPECT_EQ(graph::unifiedTopologyBuilds(), built);
    run("MATCH (a:N {id: 1}), (b:M {id: 0}) CREATE (a)-[:F {w: 1}]->(b);");
    auto after = rows(multi);
    EXPECT_EQ(graph::unifiedTopologyBuilds(), built + 1);
    EXPECT_GT(std::stoll(after[0][0]), std::stoll(first[0][0])) << "a rel more from node 1";
}

// owngraph2: with gpu_deterministic (CFG-35) our Leiden gives the same communities every run (COMMUNITY_SUMMARIES is
// its Cypher entry; betweenness has none, its deterministic mode is checked in own_graph2_test).
TEST_F(GraphE2ETest, DeterministicLeidenCommunities) {
    run("CREATE NODE TABLE D(id INT64, txt STRING, PRIMARY KEY(id)); CREATE REL TABLE DE(FROM D TO D);");
    run("UNWIND range(0, 399) AS i CREATE (:D {id: i, txt: 'w' + CAST(i % 37 AS STRING) + ' v' + CAST(i % 11 AS STRING)});");
    // Blocks of 20 joined densely inside, sparsely across.
    run("MATCH (a:D), (b:D) WHERE a.id < b.id AND ((a.id / 20 = b.id / 20 AND (a.id * 7 + b.id * 3) % 4 <> 0) OR "
        "(a.id * 31 + b.id * 17) % 997 = 0) CREATE (a)-[:DE]->(b);");
    run("CALL PROJECT_GRAPH('DG', ['D'], ['DE'], direction := 'BOTH');");
    run("CALL gpu_deterministic = true;");
    const std::string query = "CALL COMMUNITY_SUMMARIES('DG', 'txt') RETURN community, size, summary, members "
                              "ORDER BY community;";
    auto first = rows(query);
    EXPECT_GT(first.size(), 5u);
    EXPECT_EQ(rows(query), first);
}
