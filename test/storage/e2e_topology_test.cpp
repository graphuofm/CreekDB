// KERN-B2 / GPU-A5: after small rel writes the next traversal merges the carried topology with the rels
// appended since (and drops the deleted ones) instead of sorting every rel. Differential test: two databases
// get the same statements; one reads through merged topologies, the other with merging switched off (every
// topology built from all rels). Every traversal must give the same rows.
#include <algorithm>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "storage/storage_manager.h"
#include "storage/table_ops.h"

using namespace creekdb;

namespace {

SystemConfig config() {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    c.segmentSizeLog2 = 12; // several segments; appends cross segment boundaries
    return c;
}

// Rows of a result, sorted (the queries' row order is not part of what is compared).
std::string sortedRows(QueryResult& r) {
    std::istringstream in(r.toString());
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        lines.push_back(line);
    }
    std::sort(lines.begin(), lines.end());
    std::string out;
    for (auto& l : lines) {
        out += l + "\n";
    }
    return out;
}

constexpr int NUM_N = 600;
constexpr int NUM_M = 150;

struct Pair {
    Database merged{":memory:", config()};
    Database built{":memory:", config()};
    Connection m{&merged};
    Connection b{&built};

    // Runs on both; the results (or errors) must agree. Returns the merged side's rows.
    std::string both(const std::string& text) { return both(m, b, text); }
    std::string both(Connection& cm, Connection& cb, const std::string& text) {
        storage::setTopologyMergeEnabled(true);
        auto rm = cm.query(text);
        storage::setTopologyMergeEnabled(false);
        auto rb = cb.query(text);
        storage::setTopologyMergeEnabled(true);
        EXPECT_EQ(rm->isSuccess(), rb->isSuccess()) << text << "\n" << rm->getErrorMessage() << "\n" << rb->getErrorMessage();
        if (!rm->isSuccess() || !rb->isSuccess()) {
            EXPECT_EQ(rm->getErrorMessage(), rb->getErrorMessage()) << text;
            return "";
        }
        auto sm = sortedRows(*rm), sb = sortedRows(*rb);
        EXPECT_EQ(sm, sb) << text;
        return sm;
    }
};

} // namespace

TEST(StorageTopology, MergedTopologiesGiveTheRowsOfAFullBuild) {
    Pair p;
    std::mt19937 rng(20261122);
    auto rnd = [&](int n) { return static_cast<int>(rng() % static_cast<uint32_t>(n)); };
    auto s = [](int v) { return std::to_string(v); };
    p.both("CALL delta_merge_interval_ms = 0");
    p.both("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    p.both("CREATE NODE TABLE M(id INT64, PRIMARY KEY(id))");
    p.both("CREATE REL TABLE R(FROM N TO N, w INT64) WITH SYSTEM VERSIONING");
    p.both("CREATE REL TABLE S(FROM N TO M, w INT64)");
    p.both("CREATE REL TABLE G(FROM N TO N, FROM N TO M, w INT64)");
    p.both("UNWIND range(0, " + s(NUM_N - 1) + ") AS i CREATE (:N {id: i})");
    p.both("UNWIND range(0, " + s(NUM_M - 1) + ") AS i CREATE (:M {id: i})");
    // R: two out-edges per node plus self-loops on every 20th; S, G sparser. Parallel edges from the formulas.
    p.both("MATCH (a:N), (b:N) WHERE b.id = (a.id * 7 + 3) % " + s(NUM_N) + " OR b.id = (a.id + 1) % " + s(NUM_N) +
           " OR (a.id % 20 = 0 AND b.id = a.id) CREATE (a)-[:R {w: a.id % 5}]->(b)");
    p.both("MATCH (a:N), (b:M) WHERE b.id = a.id % " + s(NUM_M) + " CREATE (a)-[:S {w: 1}]->(b)");
    p.both("MATCH (a:N), (b:N) WHERE a.id % 3 = 0 AND b.id = (a.id + 10) % " + s(NUM_N) + " CREATE (a)-[:G {w: 2}]->(b)");
    p.both("MATCH (a:N), (b:M) WHERE a.id % 4 = 0 AND b.id = a.id % " + s(NUM_M) + " CREATE (a)-[:G {w: 3}]->(b)");

    auto traverse = [&](Connection& cm, Connection& cb) {
        const auto x = s(rnd(NUM_N)), y = s(rnd(NUM_M));
        for (const auto& q : std::vector<std::string>{
                 "MATCH (a:N)-[r:R]->(b:N) WHERE a.id < 120 RETURN a.id, b.id, r.w",
                 "MATCH (a:N)<-[r:R]-(b:N) WHERE a.id >= 480 RETURN a.id, b.id, r.w",
                 "MATCH (a:N {id: " + x + "})-[r:R]-(b:N) RETURN b.id, r.w",
                 "MATCH (a:N)-[r:R]->(b:N) RETURN count(*), sum(r.w)",
                 "MATCH (a:N {id: " + x + "})-[:R*1..3]->(b:N) RETURN b.id, count(*)",
                 "MATCH (a:N {id: " + x + "})<-[:R*2..3]-(b:N) RETURN b.id, count(*)",
                 "MATCH p = (a:N {id: " + x + "})-[:R* SHORTEST 1..8]-(b:N) RETURN b.id, length(p)",
                 "MATCH (m:M {id: " + y + "})<-[r:S]-(n:N) RETURN n.id, r.w",
                 "MATCH (a:N)-[r:G]->(b) WHERE a.id < 90 RETURN a.id, b.id, r.w",
                 "MATCH (a:N {id: " + x + "})-[:G|R*1..2]-(b) RETURN b.id, count(*)",
                 "MATCH (a:N)-[:R]->(b:N)-[:S]->(c:M) WHERE a.id < 40 RETURN a.id, c.id",
             }) {
            p.both(cm, cb, q);
        }
    };

    Connection rm{&p.merged}, rb{&p.built}; // open read-only snapshots
    std::string atM, atB;                   // AS OF SYSTEM TIME, one per database
    const auto mergesBefore = storage::relTopologyMerges();
    traverse(p.m, p.b);
    for (int step = 0; step < 50; step++) {
        SCOPED_TRACE("step " + s(step));
        const auto a = s(rnd(NUM_N)), b = s(rnd(NUM_N)), mm = s(rnd(NUM_M)), w = s(rnd(5));
        switch (rnd(9)) {
        case 0: // one rel, CPU path (found by key)
            p.both("MATCH (a:N {id: " + a + "}), (b:N {id: " + b + "}) CREATE (a)-[:R {w: " + w + "}]->(b)");
            break;
        case 1: // a self-loop and a parallel pair
            p.both("MATCH (a:N {id: " + a + "}) CREATE (a)-[:R {w: 9}]->(a)");
            p.both("MATCH (a:N {id: " + a + "}), (b:N {id: " + b + "}) CREATE (a)-[:R {w: 1}]->(b), (a)-[:R {w: 2}]->(b)");
            break;
        case 2: // a batch on the GPU path
            p.both("MATCH (a:N), (b:N) WHERE a.id % 97 = " + s(rnd(97)) + " AND b.id = (a.id * 13) % " + s(NUM_N) +
                   " CREATE (a)-[:R {w: 4}]->(b)");
            break;
        case 3: // delete some rels
            p.both("MATCH (a:N {id: " + a + "})-[r:R]-() WHERE r.w % 2 = " + s(rnd(2)) + " DELETE r");
            break;
        case 4: // a node and its rels
            p.both("MATCH (a:N {id: " + a + "}) DETACH DELETE a");
            p.both("CREATE (:N {id: " + s(NUM_N + step) + "})");
            break;
        case 5: // the rel group and S
            p.both("MATCH (a:N {id: " + a + "}), (c:M {id: " + mm + "}) CREATE (a)-[:G {w: 5}]->(c), (a)-[:S {w: 6}]->(c)");
            p.both("MATCH (a:N {id: " + b + "})-[r:G]->() DELETE r");
            break;
        case 6: // a property update (the carried topology stays)
            p.both("MATCH (a:N {id: " + a + "})-[r:R]->() SET r.w = r.w + 1");
            p.both("MATCH (a:N {id: " + a + "}), (b:N {id: " + b + "}) CREATE (a)-[:R {w: 0}]->(b)");
            break;
        case 7: { // the writer's own rels inside a transaction, then commit or roll back
            p.both("BEGIN TRANSACTION");
            p.both("MATCH (a:N {id: " + a + "}), (b:N {id: " + b + "}) CREATE (a)-[:R {w: 3}]->(b), (b)-[:R {w: 3}]->(a)");
            p.both("MATCH (a:N {id: " + a + "})-[r:R]-(b:N) RETURN b.id, r.w");
            p.both("MATCH (a:N {id: " + a + "})-[:R*1..2]->(b:N) RETURN b.id, count(*)");
            p.both("MATCH (a:N {id: " + b + "})-[r:R]->() WHERE r.w = 3 DELETE r");
            p.both("MATCH (a:N {id: " + a + "})-[r:R]-(b:N) RETURN b.id, r.w");
            traverse(p.m, p.b);
            p.both(rnd(2) ? "COMMIT" : "ROLLBACK");
            break;
        }
        default: { // a snapshot opened before writes keeps its rels
            p.both(rm, rb, "BEGIN TRANSACTION READ ONLY");
            traverse(rm, rb);
            atM = std::to_string(p.merged.impl().storage().lastCommitTs());
            atB = std::to_string(p.built.impl().storage().lastCommitTs());
            p.both("MATCH (a:N {id: " + a + "}), (b:N {id: " + b + "}) CREATE (a)-[:R {w: 1}]->(b)");
            p.both("MATCH (a:N {id: " + b + "})-[r:R]-() DELETE r");
            traverse(p.m, p.b);
            traverse(rm, rb);
            p.both(rm, rb, "COMMIT");
            break;
        }
        }
        traverse(p.m, p.b);
        if (!atM.empty() && step % 5 == 0) {
            storage::setTopologyMergeEnabled(true);
            auto qm = p.m.query("MATCH (a:N)-[r:R]->(b:N) AS OF SYSTEM TIME " + atM + " RETURN a.id, b.id, r.w");
            storage::setTopologyMergeEnabled(false);
            auto qb = p.b.query("MATCH (a:N)-[r:R]->(b:N) AS OF SYSTEM TIME " + atB + " RETURN a.id, b.id, r.w");
            storage::setTopologyMergeEnabled(true);
            ASSERT_TRUE(qm->isSuccess()) << qm->getErrorMessage();
            ASSERT_TRUE(qb->isSuccess()) << qb->getErrorMessage();
            EXPECT_EQ(sortedRows(*qm), sortedRows(*qb));
        }
    }
    // The merged side did read through merged topologies (the counter fails against the old code: it is new).
    EXPECT_GT(storage::relTopologyMerges() - mergesBefore, 50u);
    p.both("CHECKPOINT");
    traverse(p.m, p.b);
}

// After one rel insert the next traversal merges: no build from all rels.
TEST(StorageTopology, OneInsertMergesInsteadOfBuilding) {
    Database db(":memory:", config());
    Connection c(&db);
    auto run = [&](const std::string& q) {
        auto r = c.query(q);
        EXPECT_TRUE(r->isSuccess()) << q << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "";
    };
    run("CALL delta_merge_interval_ms = 0");
    run("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE R(FROM N TO N)");
    run("UNWIND range(0, 9999) AS i CREATE (:N {id: i})");
    run("MATCH (a:N), (b:N) WHERE b.id = (a.id * 31 + 7) % 10000 OR b.id = (a.id + 1) % 10000 CREATE (a)-[:R]->(b)");
    EXPECT_EQ(run("MATCH (a:N {id: 5})-[:R]->(b:N) RETURN count(*)"), "2");
    for (int i = 0; i < 5; i++) {
        const auto builds = storage::relTopologyFullBuilds(), merges = storage::relTopologyMerges();
        run("MATCH (a:N {id: 5}), (b:N {id: " + std::to_string(100 + i) + "}) CREATE (a)-[:R]->(b)");
        EXPECT_EQ(run("MATCH (a:N {id: 5})-[:R]->(b:N) RETURN count(*)"), std::to_string(3 + i));
        EXPECT_EQ(storage::relTopologyFullBuilds(), builds) << "insert " << i;
        EXPECT_GT(storage::relTopologyMerges(), merges) << "insert " << i;
    }
    const auto builds = storage::relTopologyFullBuilds();
    run("MATCH (a:N {id: 5})-[r:R]->(b:N {id: 100}) DELETE r");
    EXPECT_EQ(run("MATCH (a:N {id: 5})-[:R]->(b:N) RETURN count(*)"), "6");
    EXPECT_EQ(run("MATCH (a:N {id: 101})<-[:R]-(b:N) RETURN b.id ORDER BY b.id"), "5\n100\n3874");
    EXPECT_EQ(storage::relTopologyFullBuilds(), builds);
}
