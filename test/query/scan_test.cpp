#include <gtest/gtest.h>

#include "memory_graph.h"
#include "processor/operator/extend.h"
#include "processor/operator/scan.h"

using namespace creekdb;
using namespace creekdb::qtest;
using V = std::vector<std::string>;

class ScanTest : public ::testing::Test {
protected:
    void SetUp() override {
        initGpu();
        person = g.addNodeTable("Person", {{"id", TypeID::INT64, {I(10), I(11), I(12), I(13)}},
                                              {"name", TypeID::STRING, {S("a"), S("b"), S("c"), S("d")}}});
        city = g.addNodeTable("City", {{"name", TypeID::STRING, {S("x"), S("y")}}});
        knows = g.addRelTable("Knows", "Person", "Person", {0, 0, 1, 3}, {1, 2, 2, 0},
            {{"since", TypeID::INT64, {I(2000), I(2001), I(2002), I(2003)}}});
        ctx.reader = &g;
    }
    property_id_t prop(table_id_t t, const char* name) {
        return g.cat.getTable(t).getProperty(name).id;
    }

    MemoryGraph g;
    table_id_t person = 0, city = 0, knows = 0;
    processor::ExecContext ctx;
};

TEST_F(ScanTest, ScanSegmentsOfSeveralTables) {
    // (n:Person:City): name exists in both, id only in Person.
    ScanTable scan({person, city}, "n._ID",
        {{"n.name", TypeID::STRING, {prop(person, "name"), prop(city, "name")}},
            {"n.id", TypeID::INT64, {prop(person, "id"), catalog::INVALID_PROPERTY_ID}}},
        "Person, City");
    EXPECT_EQ(run(scan, ctx), (V{"0:0|a|10", "0:1|b|11", "0:2|c|12", "0:3|d|13", "1:0|x|NULL",
                                  "1:1|y|NULL"}));
    EXPECT_EQ(scan.stats().chunksOut, 3u); // segments of 3 rows
}

TEST_F(ScanTest, GatherAcrossTablesKeepsNulls) {
    auto ids = [&](std::vector<std::pair<table_id_t, int64_t>> v) {
        std::vector<Value> out;
        for (auto [t, o] : v) {
            out.push_back(o < 0 ? Value::null(TypeID::INTERNAL_ID)
                                : Value::fixed(LogicalType{TypeID::INTERNAL_ID}, processor::internalID(t, o)));
        }
        return out;
    };
    auto src = source({{"n", TypeID::INTERNAL_ID, ids({{city, 1}, {person, 2}, {person, -1}, {person, 0}})}});
    GatherProperties gp(std::move(src), "n", {person, city},
        {{"n.name", TypeID::STRING, {prop(person, "name"), prop(city, "name")}},
            {"n.id", TypeID::INT64, {prop(person, "id"), catalog::INVALID_PROPERTY_ID}}});
    EXPECT_EQ(run(gp, ctx), (V{"1:1|y|NULL", "0:2|c|12", "NULL|NULL|NULL", "0:0|a|10"}));
}

TEST_F(ScanTest, OneHopByHand) {
    // MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name, k.since, b.name
    auto topo = g.topology(knows);
    auto scan = std::make_unique<ScanTable>(std::vector<table_id_t>{person}, "a._ID",
        std::vector<ScanColumn>{{"a.name", TypeID::STRING, {prop(person, "name")}}}, "Person");
    auto ext = std::make_unique<Extend>(std::move(scan), "a._ID",
        std::vector<AdjacencyView>{{topo->forward.view(), person, person, knows}}, "b._ID", "k._ID");
    auto relProps = std::make_unique<GatherProperties>(std::move(ext), "k._ID",
        std::vector<table_id_t>{knows},
        std::vector<ScanColumn>{{"k.since", TypeID::INT64, {prop(knows, "since")}}});
    GatherProperties dst(std::move(relProps), "b._ID", {person},
        {{"b.name", TypeID::STRING, {prop(person, "name")}}});
    auto rows = run(dst, ctx);
    EXPECT_EQ(sorted(rows), sorted(V{"0:0|a|0:1|2:0|2000|b", "0:0|a|0:2|2:1|2001|c",
                                "0:1|b|0:2|2:2|2002|c", "0:3|d|0:0|2:3|2003|a"}));
}
