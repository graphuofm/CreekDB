// light: the base library without its plug-ins (src/plugins). CREEKDB_PLUGIN_PATH points at an empty
// directory, as on an install without creekdb[graph] / creekdb[vector]: ordinary queries and the algorithms
// that are our own kernels run, cuGraph algorithms and vector indexes fail with a message naming what to
// install, and neither libcugraph nor libcuvs (nor the CUDA math libraries they bring) is ever loaded.
// The same for the connector extensions and their client libraries.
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
    // PageRank and Louvain are our own kernels, not cuGraph's.
    EXPECT_EQ(q("CALL page_rank('G') RETURN count(*);"), "10");
    EXPECT_EQ(q("CALL louvain('G') RETURN count(*);"), "10");
    EXPECT_FALSE(mapped("libcugraph")) << "the base library loaded libcugraph";
    EXPECT_FALSE(mapped("libcuvs"));
    EXPECT_FALSE(mapped("libcublas"));
    EXPECT_FALSE(mapped("libcusolver"));
}

TEST_F(PluginAbsentTest, CugraphAlgorithmNamesTheExtra) {
    graph();
    const std::string r = q("CALL wcc('G') RETURN count(*);");
    EXPECT_NE(r.find("CALL weakly_connected_components: needs the cuGraph plug-in"), std::string::npos) << r;
    EXPECT_NE(r.find("pip install 'creekdb[graph]'"), std::string::npos) << r;
    EXPECT_NE(r.find(emptyDir), std::string::npos) << r;
    // The connection still works afterwards.
    EXPECT_EQ(q("MATCH (n:N) RETURN count(*);"), "10");
    EXPECT_FALSE(mapped("libcugraph"));
}

TEST_F(PluginAbsentTest, VectorIndexNamesTheExtra) {
    graph();
    const std::string r = q("CALL CREATE_VECTOR_INDEX('N', 'v', 'emb');");
    EXPECT_NE(r.find("vector index: needs the cuVS plug-in"), std::string::npos) << r;
    EXPECT_NE(r.find("pip install 'creekdb[vector]'"), std::string::npos) << r;
    // Row-wise distances are our own kernels.
    EXPECT_EQ(q("RETURN round(array_distance([0.0, 3.0], [4.0, 0.0]), 6) AS d;"), "5.0");
    EXPECT_FALSE(mapped("libcuvs"));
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
