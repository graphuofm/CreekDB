// Cross-check against the reference Kuzu shell (black box) on LDBC SF0.1's knows graph: the
// algorithms of the algo extension and recursive patterns from a batch of sources. Skipped when
// the shell or the dataset is not available (GG_KUZU_SHELL, GG_LDBC_SF01 override the paths).

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

#include "graph/algorithms.h"
#include "graph/recursive.h"
#include "ref_corpus.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

std::string env(const char* name, const char* fallback) {
    const char* v = getenv(name);
    return v ? v : fallback;
}

std::vector<std::vector<std::string>> readPipeCsv(const std::string& path) {
    std::ifstream in(path);
    std::vector<std::vector<std::string>> rows;
    std::string line;
    std::getline(in, line); // header
    while (std::getline(in, line)) {
        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string f;
        while (std::getline(ss, f, '|')) fields.push_back(f);
        rows.push_back(fields);
    }
    return rows;
}

// Lines of the shell's CSV output, keyed by their first field (the query tag).
std::map<std::string, std::vector<std::vector<std::string>>> runKuzu(const std::string& shell,
    const std::string& script) {
    auto dir = std::filesystem::temp_directory_path() /
               ("creekdb_ldbc_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    auto scriptPath = dir / "script.cypher";
    std::ofstream(scriptPath) << script;
    std::string cmd = shell + " -s -b -m csv < " + scriptPath.string() + " 2>&1";
    std::map<std::string, std::vector<std::vector<std::string>>> out;
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return out;
    char buf[4096];
    while (fgets(buf, sizeof buf, pipe)) {
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string f;
        while (std::getline(ss, f, ',')) fields.push_back(f);
        if (fields.size() >= 2 && !fields[1].empty() && (isdigit(fields[1][0]) || fields[1][0] == '-')) {
            out[fields[0]].push_back(std::vector<std::string>(fields.begin() + 1, fields.end()));
        }
    }
    pclose(pipe);
    std::filesystem::remove_all(dir);
    return out;
}

double modularity(int64_t n, const std::vector<HostEdge>& edges, const std::vector<int64_t>& c) {
    // Undirected multigraph, self-loops ignored (as our Louvain).
    std::vector<double> degree(n, 0);
    double m = 0;
    std::map<int64_t, double> inside, total;
    for (auto& e : edges) {
        if (e.src == e.dst) continue;
        degree[e.src] += 1;
        degree[e.dst] += 1;
        m += 1;
        if (c[e.src] == c[e.dst]) inside[c[e.src]] += 2;
    }
    for (int64_t v = 0; v < n; v++) total[c[v]] += degree[v];
    double q = 0;
    for (auto& [k, t] : total) q += inside[k] / (2 * m) - (t / (2 * m)) * (t / (2 * m));
    return q;
}

// Same partition up to renaming the labels.
bool samePartition(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    if (a.size() != b.size()) return false;
    std::map<int64_t, int64_t> ab, ba;
    for (size_t i = 0; i < a.size(); i++) {
        auto [x, newX] = ab.emplace(a[i], b[i]);
        auto [y, newY] = ba.emplace(b[i], a[i]);
        if (x->second != b[i] || y->second != a[i]) return false;
    }
    return true;
}

} // namespace

class LdbcTest : public GraphTest {};

TEST_F(LdbcTest, KnowsGraphMatchesKuzu) {
    std::string shell = env("GG_KUZU_SHELL", refcorpus::kuzuShell().c_str());
    std::string data = env("GG_LDBC_SF01", (refcorpus::ladybugDataset() + "ldbc-sf01").c_str());
    if (!std::filesystem::exists(shell) || !std::filesystem::exists(data + "/Person.csv")) {
        GTEST_SKIP() << "Kuzu shell or LDBC SF0.1 not available";
    }
    // Our graph: offsets in file order (as Kuzu's COPY).
    auto persons = readPipeCsv(data + "/Person.csv");
    std::unordered_map<int64_t, int64_t> offsetOf;
    std::vector<int64_t> idOf;
    for (auto& p : persons) {
        offsetOf[std::stoll(p[0])] = idOf.size();
        idOf.push_back(std::stoll(p[0]));
    }
    HostGraph g;
    g.numFrom = g.numTo = idOf.size();
    for (auto file : {"/Person_knows_Person.csv", "/Person_knows_Person_1.csv"}) {
        for (auto& r : readPipeCsv(data + file)) {
            g.edges.push_back({offsetOf.at(std::stoll(r[0])), offsetOf.at(std::stoll(r[1])),
                int64_t(g.edges.size())});
        }
    }
    auto t = deviceTopology(g);
    std::vector<int64_t> sources(idOf.begin(), idOf.begin() + 10);
    std::string list;
    for (auto s : sources) list += (list.empty() ? "" : ",") + std::to_string(s);
    std::string script =
        "CREATE NODE TABLE Person (id INT64, firstName STRING, lastName STRING, gender STRING, "
        "birthday INT64, creationDate INT64, locationIP STRING, browserUsed STRING, PRIMARY KEY "
        "(id));\n"
        "CREATE REL TABLE knows (FROM Person TO Person, creationDate INT64);\n"
        "COPY Person FROM \"" + data + "/Person.csv\" (header=true, delim='|');\n"
        "COPY knows FROM \"" + data + "/Person_knows_Person.csv\" (header=true, delim='|');\n"
        "COPY knows FROM \"" + data + "/Person_knows_Person_1.csv\" (header=true, delim='|');\n"
        "CALL PROJECT_GRAPH('G', ['Person'], ['knows']);\n"
        "CALL weakly_connected_components('G') RETURN 'wcc', node.id, group_id;\n"
        // Kuzu 0.11.3's BFS-based strongly_connected_components returns -1 for most nodes of
        // this graph; its Kosaraju variant gives the right components.
        "CALL strongly_connected_components_kosaraju('G') RETURN 'scc', node.id, group_id;\n"
        "CALL k_core_decomposition('G') RETURN 'kcore', node.id, k_degree;\n"
        "CALL page_rank('G') RETURN 'pr', node.id, rank * 1000000000.0;\n"
        "CALL louvain('G') RETURN 'louvain', node.id, louvain_id;\n"
        "MATCH (a:Person)-[e:knows* SHORTEST 1..30]->(b:Person) WHERE a.id IN [" + list +
        "] RETURN 'sp', a.id, b.id, length(e);\n"
        "MATCH (a:Person)-[e:knows* SHORTEST 1..30]-(b:Person) WHERE a.id IN [" + list +
        "] RETURN 'spu', a.id, b.id, length(e);\n"
        "MATCH (a:Person)-[e:knows* ALL SHORTEST 1..30]->(b:Person) WHERE a.id IN [" + list +
        "] RETURN 'asp', a.id, b.id, length(e), count(*);\n"
        "MATCH (a:Person)-[e:knows*1..3]->(b:Person) WHERE a.id IN [" + list +
        "] RETURN 'walk', a.id, b.id, length(e), count(*);\n"
        "MATCH (a:Person)-[e:knows* TRAIL 1..3]-(b:Person) WHERE a.id IN [" + list +
        "] RETURN 'trailu', a.id, b.id, length(e), count(*);\n";
    auto kuzu = runKuzu(shell, script);
    ASSERT_EQ(kuzu["wcc"].size(), idOf.size()) << "the Kuzu shell did not produce results";

    AlgoGraph ag;
    ag.forward = t.forward.view();
    ag.backward = t.backward.view();
    auto perNode = [&](const std::string& tag) {
        std::vector<std::string> v(idOf.size());
        for (auto& r : kuzu[tag]) v[offsetOf.at(std::stoll(r[0]))] = r[1];
        return v;
    };
    auto toInts = [](const std::vector<std::string>& v) {
        std::vector<int64_t> out;
        for (auto& s : v) out.push_back(std::stoll(s));
        return out;
    };
    auto col = [](const cudf::table& tb, int c) { return columnToHost<int64_t>(tb.view().column(c)); };
    // Component numbers may differ (XT-11: renaming allowed); the partitions must not.
    EXPECT_TRUE(samePartition(col(*weaklyConnectedComponents(ag), 1), toInts(perNode("wcc"))));
    EXPECT_TRUE(samePartition(col(*stronglyConnectedComponents(ag), 1), toInts(perNode("scc"))));
    EXPECT_EQ(col(*kCoreDecomposition(ag), 1), toInts(perNode("kcore")));
    auto pr = columnToHost<double>(pageRank(ag)->view().column(1));
    auto kpr = perNode("pr");
    for (size_t v = 0; v < pr.size(); v++) {
        double k = std::stod(kpr[v]);
        EXPECT_NEAR(pr[v] * 1e9, k, std::max(1e-3, 1e-6 * k)) << v;
    }
    // Louvain: modularity within 1% of Kuzu's (XT-15).
    auto ours = col(*louvain(ag), 1);
    auto theirs = toInts(perNode("louvain"));
    double qOurs = modularity(g.numFrom, g.edges, ours);
    double qKuzu = modularity(g.numFrom, g.edges, theirs);
    EXPECT_GE(qOurs, qKuzu * 0.99) << qOurs << " vs " << qKuzu;

    // Recursive patterns from the 10 sources in one batch.
    std::vector<int64_t> srcOffsets;
    for (auto s : sources) srcOffsets.push_back(offsetOf.at(s));
    auto src = toColumn(srcOffsets);
    RecursiveGraph rg;
    rg.forward = t.forward.view();
    rg.backward = t.backward.view();
    using Key = std::tuple<int64_t, int64_t, int64_t>; // source id, destination id, length
    auto ourCounts = [&](RecursiveOptions o) {
        auto r = recursiveExtend(rg, src->view(), o);
        auto row = columnToHost<int32_t>(r->view().column(0));
        auto dst = columnToHost<int64_t>(r->view().column(1));
        auto len = columnToHost<int64_t>(r->view().column(2));
        auto mult = columnToHost<int64_t>(r->view().column(3));
        std::map<Key, int64_t> m;
        for (size_t i = 0; i < row.size(); i++) m[{sources[row[i]], idOf[dst[i]], len[i]}] += mult[i];
        return m;
    };
    auto kuzuCounts = [&](const std::string& tag, bool counted) {
        std::map<Key, int64_t> m;
        for (auto& r : kuzu[tag]) {
            m[{std::stoll(r[0]), std::stoll(r[1]), std::stoll(r[2])}] += counted ? std::stoll(r[3]) : 1;
        }
        return m;
    };
    RecursiveOptions o;
    o.mode = RecursiveMode::SHORTEST;
    EXPECT_EQ(ourCounts(o), kuzuCounts("sp", false));
    o.direction = Direction::BOTH;
    EXPECT_EQ(ourCounts(o), kuzuCounts("spu", false));
    o = RecursiveOptions{};
    o.mode = RecursiveMode::ALL_SHORTEST;
    EXPECT_EQ(ourCounts(o), kuzuCounts("asp", true));
    o = RecursiveOptions{};
    o.upperBound = 3;
    EXPECT_EQ(ourCounts(o), kuzuCounts("walk", true));
    o.semantic = PathSemantic::TRAIL;
    o.direction = Direction::BOTH;
    EXPECT_EQ(ourCounts(o), kuzuCounts("trailu", true));
    EXPECT_FALSE(kuzu["trailu"].empty());
}
