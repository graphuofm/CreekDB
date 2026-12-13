// light: the base library without its plug-ins (src/plugins). CREEKDB_PLUGIN_PATH points at an empty
// directory, as on an install without creekdb[vector] or the connectors: ordinary queries and every graph
// algorithm run (all are our own kernels; no Cypher statement needs cuGraph), vector indexes are searched
// exactly by our own kernels (graph/own_knn.h; CAGRA needs the cuVS plug-in), and neither libcugraph nor libcuvs
// (nor the CUDA math libraries they bring) is ever loaded. The same for the connector extensions and their client libraries.
// Its own binary: a process loads a plug-in once, so this must run before anything else could.
#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

#include <unistd.h>

#include "creekdb/creekdb.h"

using namespace creekdb;

namespace {

std::string emptyDir;

class PluginAbsentTest : public ::testing::Test {
protected:
    void SetUp() override {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        db_ = std::make_unique<Database>(":memory:", config);
        conn_ = std::make_unique<Connection>(db_.get());
    }
    // The last result's text, or "ERROR <message>".
    std::string q(const std::string& query) {
        auto r = conn_->query(query);
        QueryResult* last = r.get();
        for (QueryResult* x = r.get(); x; x = x->getNextResult()) {
            last = x;
            if (!x->isSuccess()) break;
        }
        return last->isSuccess() ? last->toString() : "ERROR " + last->getErrorMessage();
    }
    void graph() {
        ASSERT_EQ(q("CREATE NODE TABLE N(id INT64, emb FLOAT[3], PRIMARY KEY(id));").rfind("ERROR", 0), std::string::npos);
        ASSERT_EQ(q("CREATE REL TABLE E(FROM N TO N);").rfind("ERROR", 0), std::string::npos);
        ASSERT_EQ(q("UNWIND range(0, 9) AS i CREATE (:N {id: i, emb: [i * 1.0, 1.0, 0.0]});").rfind("ERROR", 0),
            std::string::npos);
        ASSERT_EQ(q("MATCH (a:N), (b:N) WHERE b.id = a.id + 1 OR (a.id = 9 AND b.id = 0) CREATE (a)-[:E]->(b);")
                      .rfind("ERROR", 0),
            std::string::npos);
        ASSERT_EQ(q("CALL PROJECT_GRAPH('G', ['N'], ['E']);").rfind("ERROR", 0), std::string::npos);
    }
    std::unique_ptr<Database> db_;
    std::unique_ptr<Connection> conn_;
};

bool mapped(const std::string& name) {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find(name) != std::string::npos) return true;
    }
    return false;
}

TEST_F(PluginAbsentTest, CoreRunsQueriesAndOwnAlgorithms) {
    graph();
    EXPECT_EQ(q("MATCH (a:N)-[:E]->(b:N)-[:E]->(c:N) RETURN count(*);"), "10");
    EXPECT_EQ(q("MATCH (n:N) RETURN n.id % 2 AS k, count(*) AS c ORDER BY k;"), "0|5\n1|5");
    // Every graph algorithm is our own kernel, none cuGraph's (NODE2VEC and Leiden: below).
    EXPECT_EQ(q("CALL page_rank('G') RETURN count(*);"), "10");
    EXPECT_EQ(q("CALL louvain('G') RETURN count(*);"), "10");
    EXPECT_EQ(q("CALL wcc('G') RETURN count(DISTINCT group_id);"), "1"); // the graph is one 10-cycle
    EXPECT_EQ(q("CALL scc('G') RETURN count(DISTINCT group_id);"), "1");
    EXPECT_FALSE(mapped("libcugraph")) << "the base library loaded libcugraph";
    EXPECT_FALSE(mapped("libcuvs"));
    EXPECT_FALSE(mapped("libcublas"));
    EXPECT_FALSE(mapped("libcusolver"));
}

// ownknn: vector search needs no plug-in. Exact search is our own brute force at every size: a table above
// the CAGRA threshold (50 000 vectors) is searched exactly when the cuVS plug-in is not installed.
TEST_F(PluginAbsentTest, VectorSearchNeedsNoPlugin) {
    graph();
    EXPECT_EQ(q("CALL CREATE_VECTOR_INDEX('N', 'v', 'emb');").rfind("ERROR", 0), std::string::npos);
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('N', 'v', [3.1, 1.0, 0.0], 2) RETURN node.id ORDER BY distance;"), "3\n4");
    EXPECT_EQ(q("CALL CREATE_VECTOR_INDEX('N', 'l', 'emb', metric := 'l2');").rfind("ERROR", 0), std::string::npos);
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('N', 'l', [3.1, 1.0, 0.0], 3) RETURN node.id ORDER BY distance;"),
        "3\n4\n2");
    // Above the threshold.
    ASSERT_EQ(q("CREATE NODE TABLE V(id INT64, emb FLOAT[3], PRIMARY KEY(id));").rfind("ERROR", 0), std::string::npos);
    ASSERT_EQ(q("UNWIND range(0, 59999) AS i CREATE (:V {id: i, emb: [(i % 300) * 1.0, (i / 300) * 1.0, 1.0]});").rfind("ERROR", 0),
        std::string::npos);
    EXPECT_EQ(q("CALL CREATE_VECTOR_INDEX('V', 'v', 'emb', metric := 'l2');").rfind("ERROR", 0), std::string::npos);
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('V', 'v', [234.2, 137.3, 1.0], 3) RETURN node.id ORDER BY distance;"),
        "41334\n41634\n41335");
    // Row-wise distances are our own kernels.
    EXPECT_EQ(q("RETURN round(array_distance([0.0, 3.0], [4.0, 0.0]), 6) AS d;"), "5.0");
    EXPECT_FALSE(mapped("libcreekdb_cuvs"));
    EXPECT_FALSE(mapped("libcuvs"));
    EXPECT_FALSE(mapped("libcublas"));
}

TEST_F(PluginAbsentTest, ConnectorNamesTheExtra) {
    // The connectors (LOAD duckdb, sqlite, postgres, httpfs, llm) are plug-ins too: libcreekdb links none of
    // DuckDB, libpq, SQLite, libcurl.
    EXPECT_EQ(q("MATCH (n) RETURN count(*);"), "0");
    for (const char* name : {"duckdb", "sqlite", "postgres", "httpfs", "llm"}) {
        const std::string r = q(std::string("LOAD ") + name + ";");
        EXPECT_NE(r.find(std::string("LOAD ") + name + ": needs the "), std::string::npos) << r;
        EXPECT_NE(r.find("pip install 'creekdb[connectors]'"), std::string::npos) << r;
    }
    const std::string r = q("LOAD FROM 'https://127.0.0.1:1/x.csv' RETURN *;");
    EXPECT_NE(r.find("LOAD httpfs"), std::string::npos) << r;
    // (libcurl itself may be mapped: libkvikio, which libcudf needs, links it in a conda env.)
    for (const char* library : {"libduckdb", "libpq.", "libsqlite3"}) {
        EXPECT_FALSE(mapped(library)) << library;
    }
}

// NODE2VEC's walks and COMMUNITY_SUMMARIES' Leiden are our own kernels too (owngraph2): they were the last
// statements that needed the cuGraph plug-in.
TEST_F(PluginAbsentTest, Node2VecAndLeidenNeedNoPlugin) {
    graph();
    EXPECT_EQ(q("CALL NODE2VEC('G', dimension := 4, walk_length := 5, walks_per_node := 2, p := 0.5, q := 2.0) "
                "RETURN count(*);"),
        "10");
    // Two 4-cliques joined by one edge: two communities.
    ASSERT_EQ(q("CREATE NODE TABLE T(id INT64, txt STRING, PRIMARY KEY(id));").rfind("ERROR", 0), std::string::npos);
    ASSERT_EQ(q("CREATE REL TABLE TE(FROM T TO T);").rfind("ERROR", 0), std::string::npos);
    ASSERT_EQ(q("UNWIND range(0, 7) AS i CREATE (:T {id: i, txt: 'word' + CAST(i AS STRING)});").rfind("ERROR", 0),
        std::string::npos);
    ASSERT_EQ(q("MATCH (a:T), (b:T) WHERE a.id < b.id AND (a.id / 4 = b.id / 4 OR (a.id = 3 AND b.id = 4)) "
                "CREATE (a)-[:TE]->(b);")
                  .rfind("ERROR", 0),
        std::string::npos);
    ASSERT_EQ(q("CALL PROJECT_GRAPH('H', ['T'], ['TE']);").rfind("ERROR", 0), std::string::npos);
    EXPECT_EQ(q("CALL COMMUNITY_SUMMARIES('H', 'txt') RETURN community, size ORDER BY community;"), "0|4\n1|4");
    EXPECT_FALSE(mapped("libcreekdb_cugraph"));
    EXPECT_FALSE(mapped("libcugraph"));
}

} // namespace

int main(int argc, char** argv) {
    char pattern[] = "/tmp/creekdb_plugin_absent_XXXXXX";
    const char* dir = mkdtemp(pattern);
    if (dir == nullptr) return 2;
    emptyDir = dir;
    setenv("CREEKDB_PLUGIN_PATH", dir, 1);
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    rmdir(dir);
    return result;
}
