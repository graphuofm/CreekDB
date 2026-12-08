// ML-01 end to end through creekdb::Connection: CALL GNN_SAMPLE over a projected graph.

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "ml_util.h"

using namespace creekdb;
using creekdb::mltest::asDouble;
using creekdb::mltest::asDoubles;
using creekdb::mltest::asInt;

namespace {

class MlE2E : public mltest::MlE2E {
protected:
    // 40 people in a ring with chords; w = 0 on the chords, 1 on the ring.
    void ringGraph() {
        run("CREATE NODE TABLE Person(id INT64, PRIMARY KEY(id));"
            "CREATE REL TABLE Knows(FROM Person TO Person, w DOUBLE);");
        run("UNWIND range(0, 39) AS i CREATE (:Person {id: i});");
        run("MATCH (a:Person), (b:Person) WHERE b.id = (a.id + 1) % 40 CREATE (a)-[:Knows {w: 1.0}]->(b);");
        run("MATCH (a:Person), (b:Person) WHERE b.id = (a.id + 7) % 40 CREATE (a)-[:Knows {w: 0.0}]->(b);");
        run("MATCH (a:Person), (b:Person) WHERE b.id = (a.id + 13) % 40 CREATE (a)-[:Knows {w: 2.0}]->(b);");
        run("CALL PROJECT_GRAPH('G', ['Person'], ['Knows']);");
    }
};

TEST_F(MlE2E, GnnSampleIsMinibatchesOfRealEdges) {
    ringGraph();
    std::set<std::pair<int64_t, int64_t>> edges;
    for (auto& r : values("MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id, b.id")) {
        edges.insert({asInt(r[0]), asInt(r[1])});
    }
    ASSERT_EQ(edges.size(), 120u);
    const std::string q =
        "CALL GNN_SAMPLE('G', [0, 5, 10, 15, 20, 25], [2, 2], batch_size := 2, rng_seed := 7) "
        "RETURN batch, hop, major.id, minor.id, major_local, minor_local ORDER BY batch, major_local, minor.id";
    auto rows = values(q);
    // Per minibatch of 2 seeds: hop 0 has 2 x 2 edges, hop 1 two edges per new vertex.
    std::map<int64_t, std::map<int64_t, int64_t>> perHop;
    std::map<std::pair<int64_t, int64_t>, int64_t> localOf; // (batch, id) -> local
    for (auto& r : rows) {
        const int64_t b = asInt(r[0]), h = asInt(r[1]), major = asInt(r[2]), minor = asInt(r[3]);
        EXPECT_TRUE(edges.count({major, minor})) << major << "->" << minor;
        perHop[b][h]++;
        auto check = [&](int64_t id, int64_t local) {
            auto [it, inserted] = localOf.emplace(std::make_pair(b, id), local);
            EXPECT_EQ(it->second, local) << "one local number per vertex and minibatch";
        };
        check(major, asInt(r[4]));
        check(minor, asInt(r[5]));
    }
    ASSERT_EQ(perHop.size(), 3u);
    for (auto& [b, hops] : perHop) {
        EXPECT_EQ(hops[0], 4) << "batch " << b;
        EXPECT_GT(hops[1], 0) << "batch " << b;
        // The seeds are local 0 and 1, in order.
        EXPECT_EQ(localOf[std::make_pair(b, b * 10)], 0);
        EXPECT_EQ(localOf[std::make_pair(b, b * 10 + 5)], 1);
    }
    // Same seed, same sample.
    auto again = values(q);
    ASSERT_EQ(again.size(), rows.size());
    for (size_t i = 0; i < rows.size(); ++i) EXPECT_EQ(again[i][3].toString(), rows[i][3].toString());
}

TEST_F(MlE2E, GnnSampleWeightedSkipsZeroWeightAndTakesNodeIds) {
    ringGraph();
    // Seeds as node IDs from a parameter.
    std::vector<Value> ids;
    for (auto& r : values("MATCH (p:Person) WHERE p.id < 20 RETURN id(p) ORDER BY p.id")) ids.push_back(r[0]);
    Value seeds = Value::nested(LogicalType::list(LogicalType(TypeID::INTERNAL_ID)), ids);
    auto rows = values(
        "CALL GNN_SAMPLE('G', $s, [3], weight := 'w', rng_seed := 3) RETURN major.id, minor.id", {{"s", seeds}});
    // Out-degree 3 but one edge has weight 0: exactly the two positive edges per seed.
    ASSERT_EQ(rows.size(), 40u);
    for (auto& r : rows) {
        const int64_t a = asInt(r[0]), b = asInt(r[1]);
        EXPECT_NE(b, (a + 7) % 40) << "zero-weight edge sampled";
    }
    // With replacement, three draws per seed.
    rows = values("CALL GNN_SAMPLE('G', $s, [3], weight := 'w', replace := true) RETURN major.id, minor.id",
        {{"s", seeds}});
    EXPECT_EQ(rows.size(), 60u);
    EXPECT_NE(error("CALL GNN_SAMPLE('G', [400], [2]) RETURN *"), "");
    EXPECT_NE(error("CALL GNN_SAMPLE('nope', [1], [2]) RETURN *"), "");
    // Review 3, B-M2: a fanout past 32 bits was cut (4294967298 sampled 2 neighbours, 3000000000 all of them).
    EXPECT_NE(error("CALL GNN_SAMPLE('G', [0], [4294967298]) RETURN *").find("out of range"), std::string::npos);
    EXPECT_NE(error("CALL GNN_SAMPLE('G', [0], [3000000000]) RETURN *").find("out of range"), std::string::npos);
}

// Review 3, B-W1: executeBatch ran the plan PREPARE had bound with the parameters as NULL, so the ml table
// functions answered for "no seeds" or the option's default. Each set now answers what execute() answers.
TEST_F(MlE2E, BatchExecutionAppliesParameterArguments) {
    ringGraph();
    const auto list = [](std::vector<int64_t> v) {
        std::vector<Value> e;
        for (auto x : v) e.push_back(Value(x));
        return Value::nested(LogicalType::list(LogicalType(TypeID::INT64)), e);
    };
    // Per set: the rows of execute(), and of that set in executeBatch(), as text.
    const auto both = [&](const std::string& text, const std::vector<Parameters>& sets) {
        auto p = conn_->prepare(text);
        EXPECT_TRUE(p->isSuccess()) << text << "\n" << p->getErrorMessage();
        std::vector<std::string> single(sets.size()), batch(sets.size());
        for (size_t i = 0; i < sets.size(); ++i) {
            auto r = conn_->execute(p.get(), sets[i]);
            EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
            for (uint64_t row = 0; row < r->getNumRows(); ++row) single[i] += r->getValue(row, 0).toString() + ";";
        }
        auto b = conn_->executeBatch(p.get(), sets);
        EXPECT_TRUE(b->isSuccess()) << text << "\n" << b->getErrorMessage();
        EXPECT_TRUE(b->getBatchErrors().empty()) << text;
        for (uint64_t row = 0; row < b->getNumRows(); ++row) {
            batch[static_cast<size_t>(asInt(b->getValue(row, 0)))] += b->getValue(row, 1).toString() + ";";
        }
        EXPECT_EQ(batch, single) << text;
        return single;
    };
    auto sample = both("CALL GNN_SAMPLE('G', $seeds, $fanouts, rng_seed := 3) RETURN minor.id ORDER BY batch, hop, major_local, minor.id",
        {{{"seeds", list({0})}, {"fanouts", list({-1})}}, {{"seeds", list({0, 1})}, {"fanouts", list({-1, 1})}}});
    EXPECT_EQ(sample[0], "1;7;13;");
    EXPECT_GT(sample[1].size(), sample[0].size());
    auto dimension = both("CALL FASTRP('G', dimension := $d) RETURN size(embedding) LIMIT 1",
        {{{"d", Value(int64_t{4})}}, {{"d", Value(int64_t{8})}}});
    EXPECT_EQ(dimension, (std::vector<std::string>{"4;", "8;"}));
    auto chunk = both("CALL FEATURE_CHUNK('Person', ['id'], start := $s, count := $c) RETURN offset ORDER BY offset",
        {{{"s", Value(int64_t{2})}, {"c", Value(int64_t{3})}}, {{"s", Value(int64_t{39})}, {"c", Value(int64_t{5})}}});
    EXPECT_EQ(chunk, (std::vector<std::string>{"2;3;4;", "39;"}));
    auto degrees = both("CALL NODE_DEGREE_FEATURES('G', nodes := $nodes) RETURN node.id ORDER BY node.id",
        {{{"nodes", list({1})}}, {{"nodes", list({0, 1, 2})}}});
    EXPECT_EQ(degrees, (std::vector<std::string>{"1;", "0;1;2;"}));
    // One set alone, and a function of another module with a parameter for an option.
    both("CALL GNN_SAMPLE('G', $seeds, [2]) RETURN minor.id ORDER BY minor.id", {{{"seeds", list({5})}}});
    both("CALL PAGE_RANK('G', maxIterations := $n) RETURN round(rank, 4) ORDER BY node.id LIMIT 3",
        {{{"n", Value(int64_t{1})}}, {{"n", Value(int64_t{20})}}});
    // A set whose value the function refuses fails alone.
    auto p = conn_->prepare("CALL FASTRP('G', dimension := $d) RETURN size(embedding) LIMIT 1");
    auto b = conn_->executeBatch(p.get(), {{{"d", Value(int64_t{4})}}, {{"d", Value(int64_t{0})}}});
    ASSERT_TRUE(b->isSuccess()) << b->getErrorMessage();
    ASSERT_EQ(b->getBatchErrors().size(), 1u);
    EXPECT_EQ(b->getBatchErrors().begin()->first, 1);
    EXPECT_EQ(b->getNumRows(), 1u);
}

} // namespace
