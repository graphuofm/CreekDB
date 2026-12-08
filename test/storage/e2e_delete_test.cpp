// KERN-B7: deleting nodes finds their rels without reading every rel segment (relsTouching), and the
// semantics of DELETE / DETACH DELETE stay as they were.
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "creekdb/creekdb.h"
#include "storage/table_ops.h"

using namespace creekdb;

namespace {

SystemConfig config() {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    c.segmentSizeLog2 = 10; // many small segments
    return c;
}

std::string run(Connection& conn, const std::string& text) {
    auto r = conn.query(text);
    EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    return r->isSuccess() ? r->toString() : "";
}

std::string fail(Connection& conn, const std::string& text) {
    auto r = conn.query(text);
    EXPECT_FALSE(r->isSuccess()) << text;
    return r->getErrorMessage();
}

struct TempDir {
    std::string path;
    explicit TempDir(const std::string& name)
        : path((std::filesystem::temp_directory_path() / ("creekdb_delete_" + name + "_" + std::to_string(::getpid())))
                   .string()) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

// Rels of the model: (table, from label, from id, to label, to id). Labels 'A', 'B'.
using Rel = std::tuple<std::string, char, int, char, int>;

struct Model {
    std::vector<Rel> rels;
    std::set<std::pair<char, int>> deleted;
    int64_t count(const std::string& table) const {
        int64_t n = 0;
        for (auto& [t, fl, f, tl, to] : rels) {
            n += t == table && !deleted.count({fl, f}) && !deleted.count({tl, to});
        }
        return n;
    }
};

void writeCsv(const std::string& path, const std::vector<std::pair<int, int>>& rows) {
    std::ofstream out(path);
    for (auto& [a, b] : rows) {
        out << a << "," << b << "\n";
    }
}

constexpr int NUM_A = 3000;
constexpr int NUM_B = 1000;

// A(3000), B(1000); R1 A->A with self-loops, R2 A->B, R3 B->A, G a group of A->A and A->B.
Model build(Connection& c, const std::string& dir) {
    Model m;
    std::vector<std::pair<int, int>> r1, r2, r3;
    for (int i = 0; i < NUM_A; i++) {
        r1.push_back({i, (i + 1) % NUM_A});
        r1.push_back({i, (i * 7 + 3) % NUM_A});
        if (i % 50 == 0) {
            r1.push_back({i, i});
        }
        r2.push_back({i, i % NUM_B});
    }
    for (int j = 0; j < NUM_B; j++) {
        r3.push_back({j, (j * 3) % NUM_A});
        r3.push_back({j, (j * 3 + 1) % NUM_A});
    }
    for (auto& [a, b] : r1) m.rels.push_back({"R1", 'A', a, 'A', b});
    for (auto& [a, b] : r2) m.rels.push_back({"R2", 'A', a, 'B', b});
    for (auto& [a, b] : r3) m.rels.push_back({"R3", 'B', a, 'A', b});
    for (int i = 0; i < NUM_A; i += 3) m.rels.push_back({"G", 'A', i, 'B', i % NUM_B});
    for (int i = 0; i < NUM_A; i += 2) m.rels.push_back({"G", 'A', i, 'A', (i + 10) % NUM_A});
    writeCsv(dir + "/r1.csv", r1);
    writeCsv(dir + "/r2.csv", r2);
    writeCsv(dir + "/r3.csv", r3);
    run(c, "CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE NODE TABLE B(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE R1(FROM A TO A)");
    run(c, "CREATE REL TABLE R2(FROM A TO B)");
    run(c, "CREATE REL TABLE R3(FROM B TO A)");
    run(c, "CREATE REL TABLE G(FROM A TO B, FROM A TO A)");
    run(c, "UNWIND range(0, " + std::to_string(NUM_A - 1) + ") AS i CREATE (:A {id: i})");
    run(c, "UNWIND range(0, " + std::to_string(NUM_B - 1) + ") AS i CREATE (:B {id: i})");
    run(c, "COPY R1 FROM '" + dir + "/r1.csv'");
    run(c, "COPY R2 FROM '" + dir + "/r2.csv'");
    run(c, "COPY R3 FROM '" + dir + "/r3.csv'");
    run(c, "MATCH (a:A), (b:B) WHERE a.id % 3 = 0 AND b.id = a.id % " + std::to_string(NUM_B) + " CREATE (a)-[:G]->(b)");
    run(c, "MATCH (a:A), (b:A) WHERE a.id % 2 = 0 AND b.id = (a.id + 10) % " + std::to_string(NUM_A) +
               " CREATE (a)-[:G]->(b)");
    return m;
}

std::string counts(Connection& c) {
    std::string s;
    for (auto t : {"R1", "R2", "R3", "G"}) {
        s += run(c, std::string("MATCH ()-[r:") + t + "]->() RETURN count(*)") + " ";
    }
    return s + run(c, "MATCH (a:A) RETURN count(*)") + " " + run(c, "MATCH (b:B) RETURN count(*)");
}

std::string expected(const Model& m) {
    std::string s;
    for (auto t : {"R1", "R2", "R3", "G"}) {
        s += std::to_string(m.count(t)) + " ";
    }
    int64_t a = 0, b = 0;
    for (auto& [label, id] : m.deleted) {
        (label == 'A' ? a : b)++;
    }
    return s + std::to_string(NUM_A - a) + " " + std::to_string(NUM_B - b);
}

} // namespace

// (a) DETACH DELETE removes exactly the rels of the deleted nodes: both directions, self-loops, a rel
// group with two pairs, rels whose other end is in another node table; by a scan (nothing cached), by a
// topology a read cached, and by the topology the deletes carried (TableData::incidence).
// (b) DELETE without DETACH still refuses a node with rels, in any direction, and deletes one without.
TEST(StorageDelete, DetachDeleteRemovesExactlyTheIncidentRels) {
    TempDir dir("exact");
    Database db(":memory:", config());
    Connection c(&db);
    auto m = build(c, dir.path);
    EXPECT_EQ(counts(c), expected(m));

    // R1-R3 by the topologies COPY cached; G (made by CREATE) by a scan of its segments.
    run(c, "MATCH (a:A) WHERE a.id IN [0, 7, 50] DETACH DELETE a");
    run(c, "MATCH (b:B {id: 3}) DETACH DELETE b");
    m.deleted.insert({{'A', 0}, {'A', 7}, {'A', 50}, {'B', 3}});
    EXPECT_EQ(counts(c), expected(m));

    // Topologies cached by reads of this version.
    run(c, "MATCH (a:A {id: 1})-[r]-() RETURN count(*)");
    run(c, "MATCH (b:B {id: 1})-[r]-() RETURN count(*)");
    auto before = storage::relSegmentsScanned();
    run(c, "MATCH (a:A) WHERE a.id IN [100, 1500, 1001] DETACH DELETE a");
    m.deleted.insert({{'A', 100}, {'A', 1500}, {'A', 1001}});
    EXPECT_EQ(storage::relSegmentsScanned(), before);
    EXPECT_EQ(counts(c), expected(m));

    // The deletes carried the topology to the versions they made.
    before = storage::relSegmentsScanned();
    run(c, "MATCH (a:A {id: 2999}) DETACH DELETE a");
    run(c, "MATCH (b:B {id: 999}) DETACH DELETE b");
    m.deleted.insert({{'A', 2999}, {'B', 999}});
    EXPECT_EQ(storage::relSegmentsScanned(), before);
    EXPECT_EQ(counts(c), expected(m));

    // (b) Plain DELETE: refused while a rel is attached (outgoing, incoming, in a rel group).
    EXPECT_NE(fail(c, "MATCH (a:A {id: 200}) DELETE a").find("has connected edges"), std::string::npos);
    EXPECT_NE(fail(c, "MATCH (b:B {id: 5}) DELETE b").find("has connected edges"), std::string::npos);
    // B 6: only the incoming R2 rels from A 6, 1006, 2006 and an R3 out; remove them, then it goes.
    run(c, "MATCH (:A)-[r:R2]->(b:B {id: 6}) DELETE r");
    run(c, "MATCH (b:B {id: 6})-[r:R3]->(:A) DELETE r");
    EXPECT_NE(fail(c, "MATCH (b:B {id: 6}) DELETE b").find("has connected edges in table G"), std::string::npos);
    run(c, "MATCH (:A)-[r:G]->(b:B {id: 6}) DELETE r");
    run(c, "MATCH (b:B {id: 6}) DELETE b");
    for (auto it = m.rels.begin(); it != m.rels.end();) {
        auto& [t, fl, f, tl, to] = *it;
        bool touches = (fl == 'B' && f == 6) || (tl == 'B' && to == 6);
        it = touches ? m.rels.erase(it) : it + 1;
    }
    m.deleted.insert({'B', 6});
    run(c, "CREATE (:A {id: 5000})");
    run(c, "MATCH (a:A {id: 5000}) DELETE a");
    EXPECT_EQ(counts(c), expected(m));

    // Rels added after the topology was built: a new version, found again.
    run(c, "MATCH (a:A {id: 10}), (b:A {id: 11}) CREATE (a)-[:R1]->(b), (b)-[:R1]->(a), (a)-[:R1]->(a)");
    m.rels.push_back({"R1", 'A', 10, 'A', 11});
    m.rels.push_back({"R1", 'A', 11, 'A', 10});
    m.rels.push_back({"R1", 'A', 10, 'A', 10});
    run(c, "MATCH (a:A {id: 10}) DETACH DELETE a");
    m.deleted.insert({'A', 10});
    EXPECT_EQ(counts(c), expected(m));
    int64_t of11 = 0;
    for (auto& [t, fl, f, tl, to] : m.rels) {
        of11 += t == "R1" && (f == 11 || to == 11) && !m.deleted.count({fl, f}) && !m.deleted.count({tl, to});
    }
    EXPECT_EQ(run(c, "MATCH (a:A {id: 11})-[r:R1]-(b) RETURN count(*)"), std::to_string(of11));
}

// (c) A rollback restores the nodes and their rels; a snapshot opened before a DETACH DELETE commits
// keeps seeing them.
TEST(StorageDelete, RollbackAndSnapshotsKeepTheRels) {
    TempDir dir("rollback");
    Database db(":memory:", config());
    Connection c(&db);
    auto m = build(c, dir.path);
    const auto all = expected(m);
    EXPECT_EQ(counts(c), all);
    run(c, "MATCH (a:A)-[:R1]->(b:A) RETURN count(*)"); // one pair with a cached topology, the others scanned
    const auto rels300 = run(c, "MATCH (a:A {id: 300})-[r]-() RETURN count(*)");
    const auto rels400 = run(c, "MATCH (a:A {id: 400})-[r]-() RETURN count(*)");
    EXPECT_NE(rels300, "0");

    run(c, "BEGIN TRANSACTION");
    run(c, "MATCH (a:A) WHERE a.id IN [0, 300] DETACH DELETE a");
    run(c, "MATCH (a:A {id: 301}) DETACH DELETE a"); // after a delete in the same transaction
    auto inside = m;
    inside.deleted.insert({{'A', 0}, {'A', 300}, {'A', 301}});
    EXPECT_EQ(counts(c), expected(inside));
    run(c, "ROLLBACK");
    EXPECT_EQ(counts(c), all);
    EXPECT_EQ(run(c, "MATCH (a:A {id: 300})-[r]-() RETURN count(*)"), rels300);

    Connection reader(&db);
    run(reader, "BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(counts(reader), all);
    run(c, "MATCH (a:A {id: 400}) DETACH DELETE a");
    m.deleted.insert({'A', 400});
    EXPECT_EQ(counts(reader), all);
    EXPECT_EQ(run(reader, "MATCH (a:A {id: 400})-[r]-() RETURN count(*)"), rels400);
    run(reader, "COMMIT");
    EXPECT_EQ(counts(reader), expected(m));
    EXPECT_EQ(counts(c), expected(m));
}

// (d) Without a topology, only the rel segments whose SRC / DST zone map may hold a deleted node are
// read; a scan that would read many rels builds the topology, and later deletes read no segment.
TEST(StorageDelete, UntouchedRelSegmentsAreSkipped) {
    TempDir dir("segments");
    // N: a chain in offset order, rel i is (i) -> (i + 1): 20000 rels in 20 segments of 1024.
    // W: 80000 rels whose segments all span the whole node range (79 segments).
    constexpr int CHAIN = 20000;
    constexpr int WIDE = 80000;
    std::vector<std::pair<int, int>> chain, wide;
    for (int i = 0; i < CHAIN; i++) {
        chain.push_back({i, i + 1});
    }
    for (int i = 0; i < WIDE; i++) {
        wide.push_back({static_cast<int>((int64_t{i} * 7919) % CHAIN), static_cast<int>((int64_t{i} * 104729 + 1) % CHAIN)});
    }
    writeCsv(dir.path + "/chain.csv", chain);
    writeCsv(dir.path + "/wide.csv", wide);
    auto remaining = [](const std::vector<std::pair<int, int>>& rels, const std::set<int>& gone) {
        int64_t n = 0;
        for (auto& [a, b] : rels) {
            n += !gone.count(a) && !gone.count(b);
        }
        return std::to_string(n);
    };
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE C(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE N(FROM C TO C)");
    run(c, "CREATE REL TABLE W(FROM C TO C)");
    run(c, "UNWIND range(0, " + std::to_string(CHAIN) + ") AS i CREATE (:C {id: i})");
    run(c, "COPY N FROM '" + dir.path + "/chain.csv'");
    run(c, "COPY W FROM '" + dir.path + "/wide.csv'");
    // COPY caches the topology; one more rel each makes versions without one.
    run(c, "MATCH (a:C {id: 20000}), (b:C {id: 0}) CREATE (a)-[:N]->(b), (a)-[:W]->(b)");
    chain.push_back({20000, 0});
    wide.push_back({20000, 0});
    auto before = storage::relSegmentsScanned();
    run(c, "MATCH (n:C {id: 10000}) DETACH DELETE n");
    auto scanned = storage::relSegmentsScanned() - before;
    // N: rels 9999 and 10000, at most two segments per side of the 20. W: would read all of its 79
    // segments per side, so it builds the topology and reads none.
    EXPECT_GE(scanned, 1u);
    EXPECT_LE(scanned, 4u);
    std::set<int> gone{10000};
    EXPECT_EQ(run(c, "MATCH ()-[r:N]->() RETURN count(*)"), remaining(chain, gone));
    EXPECT_EQ(run(c, "MATCH ()-[r:W]->() RETURN count(*)"), remaining(wide, gone));
    EXPECT_EQ(run(c, "MATCH (a:C {id: 9999})-[r:N]-() RETURN count(*)"), "1");
    EXPECT_EQ(run(c, "MATCH (a:C {id: 10001})-[r:N]-() RETURN count(*)"), "1");

    // W from the topology the delete built and carried; N at most two segments per side and node.
    before = storage::relSegmentsScanned();
    run(c, "MATCH (n:C) WHERE n.id IN [6, 7, 19999] DETACH DELETE n");
    EXPECT_LE(storage::relSegmentsScanned() - before, 12u);
    gone.insert({6, 7, 19999});
    EXPECT_EQ(run(c, "MATCH ()-[r:N]->() RETURN count(*)"), remaining(chain, gone));
    EXPECT_EQ(run(c, "MATCH ()-[r:W]->() RETURN count(*)"), remaining(wide, gone));
    // A rel added between deletes (an append: the topology is carried, the new rel's segment scanned):
    // no rebuild.
    const auto builds = storage::relTopologyBuilds();
    for (int round = 0; round < 3; round++) {
        const int a = 100 + round, b = 200 + round;
        run(c, "MATCH (a:C {id: " + std::to_string(a) + "}), (b:C {id: " + std::to_string(b) + "}) CREATE (a)-[:W]->(b)");
        wide.push_back({a, b});
        before = storage::relSegmentsScanned();
        run(c, "MATCH (n:C {id: " + std::to_string(a) + "}) DETACH DELETE n");
        EXPECT_LE(storage::relSegmentsScanned() - before, 6u);
        gone.insert(a);
    }
    EXPECT_EQ(storage::relTopologyBuilds(), builds);
    EXPECT_EQ(run(c, "MATCH ()-[r:W]->() RETURN count(*)"), remaining(wide, gone));
    EXPECT_EQ(run(c, "MATCH ()-[r:N]->() RETURN count(*)"), remaining(chain, gone));
    // A checkpoint keeps it so.
    run(c, "CHECKPOINT");
    EXPECT_EQ(run(c, "MATCH ()-[r:W]->() RETURN count(*)"), remaining(wide, gone));
}

// relsTouching gives each rel once even when a node appears several times in its input: the ONE check
// of a VALID TIME rel table (onePerInstant) passes every inserted rel's node, and saw the node's stored
// rel twice, overlapping itself ("more than one neighbour at the same valid time").
TEST(StorageDelete, RelsOfRepeatedNodesComeOnce) {
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE Boss(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt), MANY_ONE)");
    run(c, "UNWIND range(1, 5) AS i CREATE (:P {id: i})");
    run(c, "MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:Boss {w: 0}]->(b) VALID FROM 0 TO 10");
    // Three rels of node 1 in one statement, disjoint from each other and from the stored one.
    run(c, "MATCH (a:P {id: 1}), (b:P) WHERE b.id >= 3 CREATE (a)-[:Boss {w: b.id, vf: b.id * 10, vt: b.id * 10 + 5}]->(b)");
    // A split leaves two pieces of the stored rel: two rels of node 1 inserted together.
    run(c, "MATCH (:P {id: 1})-[b:Boss]->(:P {id: 2}) DELETE b FOR PORTION OF VALID TIME FROM 3 TO 5");
    auto r = c.query("MATCH (:P {id: 1})-[b:Boss]->(c) FOR ALL VERSIONS RETURN b.vf, b.vt, c.id ORDER BY b.vf");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "0|3|2\n5|10|2\n30|35|3\n40|45|4\n50|55|5");
    // Overlap is still refused.
    EXPECT_NE(fail(c, "MATCH (a:P {id: 1}), (b:P {id: 3}) CREATE (a)-[:Boss {w: 9}]->(b) VALID FROM 6 TO 7")
                  .find("more than one neighbour"),
        std::string::npos);
}
