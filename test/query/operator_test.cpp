#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <map>
#include <thread>

#include "common/fast_column.h"
#include "common/issue_ledger.h"
#include "creekdb/diagnostics.h"
#include "graph/csr.h"
#include "processor/operator/aggregate.h"
#include "processor/operator/extend.h"
#include "processor/operator/filter.h"
#include "processor/operator/hash_join.h"
#include "processor/operator/order_by.h"
#include "processor/operator/projection.h"
#include "processor/operator/unwind.h"
#include "processor/spill.h"
#include "processor/transfer.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::qtest;
using V = std::vector<std::string>;

class OperatorTest : public ::testing::Test {
protected:
    void SetUp() override { initGpu(); }
};

static std::vector<Col> people() {
    return {{"id", TypeID::INT64, {I(1), I(2), I(3), I(4), I(5)}},
        {"name", TypeID::STRING, {S("a"), S("b"), S("c"), N(TypeID::STRING), S("e")}},
        {"age", TypeID::INT64, {I(30), N(), I(20), I(30), I(40)}}};
}

TEST_F(OperatorTest, TableSourceChunks) {
    auto src = source(people());
    ExecContext ctx;
    ctx.chunkRows = 2;
    EXPECT_EQ(run(*src, ctx), (V{"1|a|30", "2|b|NULL", "3|c|20", "4|NULL|30", "5|e|40"}));
    EXPECT_EQ(src->stats().chunksOut, 3u);
}

TEST_F(OperatorTest, ProjectionMovesAndEvaluates) {
    Projection p(source(people()),
        {columnRef("age", TypeID::INT64), columnRef("id", TypeID::INT64), literal(Value("x")),
            columnRef("id", TypeID::INT64)},
        {"a", "i", "lit", "i2"});
    EXPECT_EQ(run(p), (V{"30|1|x|1", "NULL|2|x|2", "20|3|x|3", "30|4|x|4", "40|5|x|5"}));
    EXPECT_EQ(p.schema().names, (std::vector<std::string>{"a", "i", "lit", "i2"}));
}

TEST_F(OperatorTest, FilterNullIsFalse) {
    Filter f(source(people()), cmp("age", cudf::binary_operator::GREATER_EQUAL, 30, ">="));
    EXPECT_EQ(run(f), (V{"1|a|30", "4|NULL|30", "5|e|40"}));
    Filter none(source(people()), literal(Value::null(TypeID::BOOL)));
    EXPECT_TRUE(run(none).empty());
    Filter all(source(people()), literal(Value(true)));
    EXPECT_EQ(run(all).size(), 5u);
}

TEST_F(OperatorTest, FilterEmptyInputKeepsSchema) {
    Filter f(source(people()), cmp("age", cudf::binary_operator::GREATER, 100, ">"));
    ExecContext ctx;
    auto result = collectResult(f, ctx);
    EXPECT_EQ(result.numRows(), 0);
    EXPECT_EQ(result.numColumns(), 3);
    EXPECT_EQ(result.types[1], LogicalType(TypeID::STRING));
}

static std::vector<Col> orders() {
    return {{"pid", TypeID::INT64, {I(1), I(1), I(3), N(), I(9)}},
        {"item", TypeID::STRING, {S("x"), S("y"), S("z"), S("n"), S("w")}}};
}

TEST_F(OperatorTest, HashJoinInner) {
    HashJoin j(JoinType::INNER, source(people()), source(orders()), {"id"}, {"pid"}, {"item"});
    EXPECT_EQ(sorted(run(j)), (V{"1|a|30|x", "1|a|30|y", "3|c|20|z"}));
}

TEST_F(OperatorTest, HashJoinLeft) {
    HashJoin j(JoinType::LEFT, source(people()), source(orders()), {"id"}, {"pid"}, {"item"});
    EXPECT_EQ(sorted(run(j)), sorted(V{"1|a|30|x", "1|a|30|y", "2|b|NULL|NULL", "3|c|20|z",
                                  "4|NULL|30|NULL", "5|e|40|NULL"}));
}

TEST_F(OperatorTest, HashJoinNullKeysNeverMatch) {
    // The probe side has a NULL key; the build side has a NULL key too.
    HashJoin j(JoinType::LEFT, source(orders()), source(orders()), {"pid"}, {"pid"}, {"item"});
    auto rows = sorted(run(j));
    EXPECT_EQ(rows, sorted(V{"1|x|x", "1|x|y", "1|y|x", "1|y|y", "3|z|z", "NULL|n|NULL", "9|w|w"}));
}

TEST_F(OperatorTest, HashJoinSemiAntiMark) {
    HashJoin semi(JoinType::SEMI, source(people()), source(orders()), {"id"}, {"pid"}, {});
    EXPECT_EQ(sorted(run(semi)), (V{"1|a|30", "3|c|20"}));
    HashJoin anti(JoinType::ANTI, source(people()), source(orders()), {"id"}, {"pid"}, {});
    EXPECT_EQ(sorted(run(anti)), (V{"2|b|NULL", "4|NULL|30", "5|e|40"}));
    HashJoin mark(JoinType::MARK, source(people()), source(orders()), {"id"}, {"pid"}, {}, "m");
    EXPECT_EQ(sorted(run(mark)),
        (V{"1|a|30|true", "2|b|NULL|false", "3|c|20|true", "4|NULL|30|false", "5|e|40|false"}));
}

TEST_F(OperatorTest, HashJoinEmptySides) {
    auto emptyOrders = [] {
        return std::make_unique<Filter>(source(orders()), literal(Value(false)));
    };
    HashJoin inner(JoinType::INNER, source(people()), emptyOrders(), {"id"}, {"pid"}, {"item"});
    EXPECT_TRUE(run(inner).empty());
    HashJoin left(JoinType::LEFT, source(people()), emptyOrders(), {"id"}, {"pid"}, {"item"});
    EXPECT_EQ(sorted(run(left)), (V{"1|a|30|NULL", "2|b|NULL|NULL", "3|c|20|NULL", "4|NULL|30|NULL",
                                     "5|e|40|NULL"}));
    HashJoin anti(JoinType::ANTI, source(people()), emptyOrders(), {"id"}, {"pid"}, {});
    EXPECT_EQ(run(anti).size(), 5u);
    HashJoin mark(JoinType::MARK, source(people()), emptyOrders(), {"id"}, {"pid"}, {}, "m");
    EXPECT_EQ(run(mark)[0], "1|a|30|false");
    HashJoin emptyProbe(JoinType::INNER, emptyOrders(), source(people()), {"pid"}, {"id"}, {"name"});
    EXPECT_TRUE(run(emptyProbe).empty());
}

TEST_F(OperatorTest, CrossProductInPieces) {
    CrossProduct x(source({{"a", TypeID::INT64, {I(1), I(2), I(3)}}}),
        source({{"b", TypeID::STRING, {S("p"), S("q")}}}));
    ExecContext ctx;
    ctx.chunkRows = 2; // one left row per piece
    EXPECT_EQ(run(x, ctx), (V{"1|p", "1|q", "2|p", "2|q", "3|p", "3|q"}));
    EXPECT_EQ(x.stats().chunksOut, 3u);
}

TEST_F(OperatorTest, AggregateGrouped) {
    std::vector<AggregateSpec> aggs{
        {AggKind::COUNT_STAR, "", false, "cnt", TypeID::INT64},
        {AggKind::COUNT, "name", false, "cname", TypeID::INT64},
        {AggKind::SUM, "id", false, "sum", TypeID::INT64},
        {AggKind::MIN, "name", false, "min", TypeID::STRING},
        {AggKind::COLLECT, "id", false, "ids", LogicalType::list(TypeID::INT64)},
    };
    HashAggregate a(source(people()), {"age"}, aggs);
    // NULL keys form a group.
    EXPECT_EQ(sorted(run(a)), sorted(V{"30|2|1|5|a|[1, 4]", "NULL|1|1|2|b|[2]", "20|1|1|3|c|[3]",
                                  "40|1|1|5|e|[5]"}));
}

TEST_F(OperatorTest, AggregateDistinct) {
    auto input = [] {
        return source({{"k", TypeID::INT64, {I(1), I(1), I(1), I(2), I(2)}},
            {"v", TypeID::INT64, {I(5), I(5), I(7), N(), I(3)}}});
    };
    std::vector<AggregateSpec> aggs{
        {AggKind::COUNT, "v", true, "cd", TypeID::INT64},
        {AggKind::SUM, "v", true, "sd", TypeID::INT64},
        {AggKind::SUM, "v", false, "s", TypeID::INT64},
        {AggKind::AVG, "v", true, "ad", TypeID::DOUBLE},
        {AggKind::COLLECT, "v", true, "set", LogicalType::list(TypeID::INT64)},
    };
    HashAggregate a(input(), {"k"}, aggs);
    auto rows = sorted(run(a));
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0].substr(0, 16), "1|2|12|17|6.0|[5");
    EXPECT_EQ(rows[1], "2|1|3|3|3.0|[3]");
}

TEST_F(OperatorTest, AggregateGlobalEmptyInput) {
    std::vector<AggregateSpec> aggs{
        {AggKind::COUNT_STAR, "", false, "cnt", TypeID::INT64},
        {AggKind::SUM, "id", false, "sum", TypeID::INT64},
        {AggKind::AVG, "id", false, "avg", TypeID::DOUBLE},
        {AggKind::COLLECT, "id", false, "ids", LogicalType::list(TypeID::INT64)},
    };
    HashAggregate empty(std::make_unique<Filter>(source(people()), literal(Value(false))), {}, aggs);
    EXPECT_EQ(run(empty), (V{"0|NULL|NULL|NULL"}));
    HashAggregate all(source(people()), {}, aggs);
    EXPECT_EQ(run(all), (V{"5|15|3.0|[1, 2, 3, 4, 5]"}));
}

TEST_F(OperatorTest, AggregateBatchedGlobalHasOneRowPerQuery) {
    // Queries 0..3; query 2 has no rows.
    auto input = source({{BATCH_COLUMN, TypeID::INT64, {I(3), I(0), I(3), I(1), I(0)}},
        {"v", TypeID::INT64, {I(1), I(2), I(3), N(), I(5)}}});
    std::vector<AggregateSpec> aggs{
        {AggKind::COUNT_STAR, "", false, "cnt", TypeID::INT64},
        {AggKind::COUNT, "v", false, "c", TypeID::INT64},
        {AggKind::SUM, "v", false, "s", TypeID::INT64},
    };
    HashAggregate a(std::move(input), {BATCH_COLUMN}, aggs, 4);
    EXPECT_EQ(run(a), (V{"0|2|2|7", "1|1|0|NULL", "2|0|0|NULL", "3|2|2|4"}));
}

TEST_F(OperatorTest, OrderByNullsLargest) {
    OrderBy asc(source(people()), {{"age", true}, {"id", false}});
    EXPECT_EQ(run(asc), (V{"3|c|20", "4|NULL|30", "1|a|30", "5|e|40", "2|b|NULL"}));
    OrderBy desc(source(people()), {{"age", false}, {"id", true}});
    EXPECT_EQ(run(desc), (V{"2|b|NULL", "5|e|40", "1|a|30", "4|NULL|30", "3|c|20"}));
    OrderBy byName(source(people()), {{"name", true}});
    EXPECT_EQ(run(byName).back(), "4|NULL|30");
}

TEST_F(OperatorTest, TopKAcrossChunks) {
    std::vector<Value> vals;
    for (int64_t i = 0; i < 100; i++) {
        vals.push_back(I((i * 37) % 100));
    }
    OrderBy top(source({{"x", TypeID::INT64, vals}}), {{"x", false}}, 2, 3);
    ExecContext ctx;
    ctx.chunkRows = 7;
    EXPECT_EQ(run(top, ctx), (V{"97", "96", "95"}));
}

TEST_F(OperatorTest, TopKPerQuery) {
    auto input = source({{BATCH_COLUMN, TypeID::INT64, {I(1), I(0), I(1), I(0), I(1), I(0)}},
        {"x", TypeID::INT64, {I(5), I(1), I(6), I(2), I(7), I(3)}}});
    OrderBy top(std::move(input), {{BATCH_COLUMN, true}, {"x", false}}, 1, 1, true);
    EXPECT_EQ(run(top), (V{"0|2", "1|6"}));
}

TEST_F(OperatorTest, LimitStopsEarly) {
    std::vector<Value> vals;
    for (int64_t i = 0; i < 50; i++) {
        vals.push_back(I(i));
    }
    auto src = source({{"x", TypeID::INT64, vals}});
    auto* srcPtr = src.get();
    Limit l(std::move(src), 3, 4);
    ExecContext ctx;
    ctx.chunkRows = 5;
    EXPECT_EQ(run(l, ctx), (V{"3", "4", "5", "6"}));
    EXPECT_EQ(srcPtr->stats().chunksOut, 2u); // did not read the remaining 8 chunks
}

TEST_F(OperatorTest, LimitPerQueryAcrossChunks) {
    auto input = source({{BATCH_COLUMN, TypeID::INT64, {I(0), I(1), I(0), I(0), I(1), I(0), I(2)}},
        {"x", TypeID::INT64, {I(1), I(2), I(3), I(4), I(5), I(6), I(7)}}});
    Limit l(std::move(input), 1, 2, true);
    ExecContext ctx;
    ctx.batchSize = 3;
    ctx.chunkRows = 2;
    EXPECT_EQ(sorted(run(l, ctx)), (V{"0|3", "0|4", "1|5"}));
}

TEST_F(OperatorTest, DistinctAndUnion) {
    auto a = source({{"x", TypeID::INT64, {I(1), N(), I(1), I(2)}}});
    auto b = source({{"y", TypeID::INT64, {I(2), N(), I(3)}}});
    std::vector<OperatorPtr> inputs;
    inputs.push_back(std::move(a));
    inputs.push_back(std::move(b));
    auto u = std::make_unique<UnionAll>(std::move(inputs), std::vector<std::string>{"z"});
    EXPECT_EQ(u->schema().names[0], "z");
    Distinct d(std::move(u));
    EXPECT_EQ(sorted(run(d)), (V{"1", "2", "3", "NULL"}));
}

TEST_F(OperatorTest, UnwindSkipsNullAndEmptyLists) {
    auto listType = LogicalType::list(TypeID::INT64);
    auto in = source({{"k", TypeID::INT64, {I(1), I(2), I(3), I(4)}},
        {"l", listType,
            {Value::nested(listType, {I(10), I(11)}), Value::nested(listType, {}),
                Value::null(listType), Value::nested(listType, {N(), I(12)})}}});
    Unwind u(std::move(in), columnRef("l", listType), "x");
    EXPECT_EQ(run(u), (V{"1|[10, 11]|10", "1|[10, 11]|11", "4|[, 12]|NULL", "4|[, 12]|12"}));
}

TEST_F(OperatorTest, UnwindConstantList) {
    auto listType = LogicalType::list(TypeID::STRING);
    Unwind u(std::make_unique<SingleRowSource>(),
        literal(Value::nested(listType, {S("a"), S("b")})), "x");
    EXPECT_EQ(run(u), (V{"0|a", "0|b"}));
}

TEST_F(OperatorTest, ExtendOverCsr) {
    // Graph on node table 1: 0->1, 0->2, 1->2, 3->0 via rel table 7.
    auto src = makeColumn({I(0), I(0), I(1), I(3)}, TypeID::INT64);
    auto dst = makeColumn({I(1), I(2), I(2), I(0)}, TypeID::INT64);
    auto topo = graph::buildTopology(src->view(), dst->view(), std::nullopt, 4, 4);
    AdjacencyView fwd{topo.forward.view(), 1, 1, 7};
    AdjacencyView bwd{topo.backward.view(), 1, 1, 7};
    auto ids = [](std::vector<int64_t> offs, uint16_t table = 1) {
        std::vector<Value> v;
        for (auto o : offs) {
            v.push_back(o < 0 ? Value::null(TypeID::INTERNAL_ID)
                              : Value::fixed(LogicalType{TypeID::INTERNAL_ID}, internalID(table, o)));
        }
        return v;
    };
    // Row 2 is NULL, row 3 is in another table (no adjacency).
    auto input = [&] {
        auto v = ids({0, 3, -1});
        v.push_back(Value::fixed(LogicalType{TypeID::INTERNAL_ID}, internalID(2, 0)));
        return source({{"a", TypeID::INTERNAL_ID, v}});
    };
    Extend out(input(), "a", {fwd}, "b", "r");
    ExecContext ctx;
    ctx.chunkRows = 2; // three output rows in two pieces
    EXPECT_EQ(sorted(run(out, ctx)), (V{"1:0|1:1|7:0", "1:0|1:2|7:1", "1:3|1:0|7:3"}));
    Extend both(input(), "a", {fwd, bwd}, "b", "");
    EXPECT_EQ(sorted(run(both)), (V{"1:0|1:1", "1:0|1:2", "1:0|1:3", "1:3|1:0"}));
}

TEST_F(OperatorTest, ExplainAndProfile) {
    auto plan = std::make_unique<Projection>(
        std::make_unique<Filter>(source(people()), cmp("age", cudf::binary_operator::GREATER, 25, ">")),
        std::vector<ExprPtr>{columnRef("name", TypeID::STRING)}, std::vector<std::string>{"name"});
    plan->numberOperators();
    EXPECT_EQ(plan->printTree(),
        "Projection#0 [name] {GPU}\n  Filter#1 [age > 25] {GPU}\n    TableSource#2 [5 rows] {GPU}\n");
    ExecContext ctx;
    ctx.profile = true;
    run(*plan, ctx);
    auto profile = plan->printTree(true);
    EXPECT_NE(profile.find("Filter#1 [age > 25] {GPU} in=5 rows=3 chunks=1"), std::string::npos) << profile;
}

TEST_F(OperatorTest, InterruptAndTimeout) {
    std::vector<Value> vals(1000, I(1));
    auto src = source({{"x", TypeID::INT64, vals}});
    ExecContext ctx;
    ctx.chunkRows = 1;
    ctx.interruptState().interrupted = true;
    EXPECT_THROW(collectResult(*src, ctx), InterruptException);
    ExecContext ctx2;
    ctx2.chunkRows = 1;
    ctx2.setTimeout(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_THROW(collectResult(*src, ctx2), TimeoutException);
}

TEST_F(OperatorTest, CardinalityErrorGoesToLedger) {
    auto path = std::string(::testing::TempDir()) + "creekdb_ledger_cardinality.jsonl";
    std::remove(path.c_str());
    const char* old = std::getenv("CREEKDB_ISSUE_LEDGER");
    std::string saved = old ? old : "";
    setenv("CREEKDB_ISSUE_LEDGER", path.c_str(), 1);
    {
        auto f = std::make_unique<Filter>(source(people()), literal(Value(true)));
        f->setEstimatedRows(1000000); // actual 5
        f->numberOperators();
        ExecContext ctx;
        ctx.plan = f.get();
        run(*f, ctx);
    }
    if (old) {
        setenv("CREEKDB_ISSUE_LEDGER", saved.c_str(), 1);
    } else {
        unsetenv("CREEKDB_ISSUE_LEDGER");
    }
    std::ifstream in(path);
    std::string line;
    ASSERT_TRUE(std::getline(in, line));
    EXPECT_NE(line.find("cardinality_error"), std::string::npos) << line;
    EXPECT_NE(line.find("Filter#0 (src/processor/operator/filter.cpp"), std::string::npos) << line;
    EXPECT_NE(line.find("estimated 1000000, actual 5"), std::string::npos) << line;
}

TEST_F(OperatorTest, SmallCardinalityErrorStaysOutOfTheLedger) {
    auto path = std::string(::testing::TempDir()) + "creekdb_ledger_small_cardinality.jsonl";
    std::remove(path.c_str());
    const char* old = std::getenv("CREEKDB_ISSUE_LEDGER");
    std::string saved = old ? old : "";
    setenv("CREEKDB_ISSUE_LEDGER", path.c_str(), 1);
    {
        auto f = std::make_unique<Filter>(source(people()), literal(Value(true)));
        f->setEstimatedRows(1000); // actual 5: off by 200x, but too few rows to matter
        f->numberOperators();
        ExecContext ctx;
        ctx.plan = f.get();
        run(*f, ctx);
    }
    if (old) {
        setenv("CREEKDB_ISSUE_LEDGER", saved.c_str(), 1);
    } else {
        unsetenv("CREEKDB_ISSUE_LEDGER");
    }
    EXPECT_FALSE(std::ifstream(path).good());
}

// GPU-B1: chunks whose rows stand for several tuples each (multiplicities). Their tuple count is summed on the
// device and read when the operator closes; the cardinality check that needs it runs then.
namespace {
class WeightedSource final : public PhysicalOperator {
public:
    WeightedSource(int chunks, cudf::size_type rows, int64_t weight)
        : PhysicalOperator(Schema{{"x"}, {LogicalType(TypeID::INT64)}}, {}), chunks_(chunks), rows_(rows),
          weight_(weight) {}
    std::string name() const override { return "WeightedSource"; }
    bool factorizes() const override { return true; }

protected:
    void openImpl(ExecContext&) override { left_ = chunks_; }
    std::optional<Chunk> nextImpl(ExecContext&) override { return std::nullopt; }
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext&) override {
        if (left_-- <= 0) {
            return std::nullopt;
        }
        Chunk c;
        std::vector<std::unique_ptr<cudf::column>> columns;
        columns.push_back(gpu::int64Sequence(0, rows_));
        c.table = std::make_unique<cudf::table>(std::move(columns));
        c.names = schema_.names;
        c.types = schema_.types;
        auto out = FactorizedChunk::fromFlat(std::move(c));
        out.level(0).multiplicity = std::shared_ptr<cudf::column>(gpu::int64Sequence(weight_, rows_, 0));
        return out;
    }

private:
    int chunks_;
    cudf::size_type rows_;
    int64_t weight_;
    int left_ = 0;
};

size_t cardinalityIssues(const std::string& where) {
    size_t n = 0;
    for (const auto& issue : recentIssues()) {
        n += issue.kind == "cardinality_error" && issue.where.find(where) != std::string::npos;
    }
    return n;
}
} // namespace

TEST_F(OperatorTest, DeferredTupleCountsReachTheCardinalityCheck) {
    const auto drain = [](PhysicalOperator& op) {
        ExecContext ctx;
        ctx.plan = &op;
        op.open(ctx);
        while (op.nextFactorized(ctx)) {
        }
        op.close();
    };
    clearRecentIssues();
    {
        WeightedSource op(3, 5000, 2); // 15000 rows, 30000 tuples
        op.setEstimatedRows(100);
        op.numberOperators();
        drain(op);
        EXPECT_EQ(op.stats().rowsOut, 30000u);
        EXPECT_EQ(op.stats().chunksOut, 3u);
    }
    EXPECT_EQ(cardinalityIssues("WeightedSource#0"), 1u);
    {
        WeightedSource op(3, 5000, 2);
        op.setEstimatedRows(30000); // right: nothing to report
        op.numberOperators();
        drain(op);
        EXPECT_EQ(op.stats().rowsOut, 30000u);
    }
    EXPECT_EQ(cardinalityIssues("WeightedSource#0"), 1u);
    bool found = false;
    for (const auto& issue : recentIssues()) {
        found = found || issue.reason == "estimated 100, actual 30000";
    }
    EXPECT_TRUE(found);
    {
        WeightedSource op(2, 4, std::numeric_limits<int64_t>::max() / 4); // the total saturates
        drain(op);
        EXPECT_EQ(op.stats().rowsOut, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    }
}

TEST_F(OperatorTest, AggregateStreamsPartialResults) {
    // 40 rows in chunks of 3: partial aggregates are merged repeatedly.
    std::vector<Value> k, v;
    for (int64_t i = 0; i < 40; i++) {
        k.push_back(i % 7 == 0 ? N() : I(i % 4));
        v.push_back(i % 5 == 0 ? N() : I(i));
    }
    auto listType = LogicalType::list(TypeID::INT64);
    std::vector<AggregateSpec> aggs{
        {AggKind::COUNT_STAR, "", false, "n", TypeID::INT64},
        {AggKind::COUNT, "v", false, "c", TypeID::INT64},
        {AggKind::SUM, "v", false, "s", TypeID::INT64},
        {AggKind::AVG, "v", false, "a", TypeID::DOUBLE},
        {AggKind::MIN, "v", false, "lo", TypeID::INT64},
        {AggKind::MAX, "v", true, "hi", TypeID::INT64},
        {AggKind::COLLECT, "v", false, "l", listType},
    };
    auto expected = [&] {
        HashAggregate whole(source({{"k", TypeID::INT64, k}, {"v", TypeID::INT64, v}}), {"k"}, aggs);
        ExecContext ctx; // one chunk
        auto rows = run(whole, ctx);
        // COLLECT order depends on chunking; compare its size only.
        for (auto& r : rows) {
            r = r.substr(0, r.rfind('|'));
        }
        return sorted(rows);
    }();
    HashAggregate streamed(source({{"k", TypeID::INT64, k}, {"v", TypeID::INT64, v}}), {"k"}, aggs);
    ExecContext ctx;
    ctx.chunkRows = 3;
    auto rows = run(streamed, ctx);
    for (auto& r : rows) {
        r = r.substr(0, r.rfind('|'));
    }
    EXPECT_EQ(sorted(rows), expected);
    EXPECT_EQ(rows.size(), 5u); // keys 0..3 and NULL
    HashAggregate global(source({{"k", TypeID::INT64, k}, {"v", TypeID::INT64, v}}), {}, aggs);
    auto g = run(global, ctx);
    ASSERT_EQ(g.size(), 1u);
    EXPECT_EQ(g[0].substr(0, g[0].rfind('|')), "40|32|640|20.0|1|39");
}

// EE-30: a join on a key that is not unique can match into far more rows than its inputs hold. The
// output comes in pieces of at most the budget (or the morsel size, whichever is larger), each a
// slice of probe rows; what comes out is the same, and in the same order when asked for.
TEST_F(OperatorTest, LargeJoinOutputComesInPieces) {
    std::vector<Value> pk, pv, bk, bv;
    for (int64_t i = 0; i < 120; i++) {
        pk.push_back(i % 13 == 0 ? N() : I(i % 5));
        pv.push_back(S(("p" + std::to_string(i)).c_str()));
    }
    for (int64_t i = 0; i < 80; i++) {
        bk.push_back(i % 11 == 0 ? N() : I(i % 5));
        bv.push_back(S(("b" + std::to_string(i)).c_str()));
    }
    auto probe = [&] { return source({{"k", TypeID::INT64, pk}, {"v", TypeID::STRING, pv}}); };
    auto build = [&] { return source({{"bk", TypeID::INT64, bk}, {"w", TypeID::STRING, bv}}); };
    for (auto type : {JoinType::INNER, JoinType::LEFT}) {
        ExecContext whole; // the budget is a quarter of the free memory
        HashJoin one(type, probe(), build(), {"k"}, {"bk"}, {"w"});
        auto expected = sorted(run(one, whole));
        EXPECT_EQ(one.stats().chunksOut, 1u);
        EXPECT_GT(expected.size(), 1400u);

        ExecContext small;
        small.chunkRows = 50;
        // Fits the build side, far below the output.
        small.memoryBudget = 4 * 1024;
        HashJoin pieces(type, probe(), build(), {"k"}, {"bk"}, {"w"});
        pieces.open(small);
        EXPECT_EQ(pieces.spilledPartitions(), 0);
        std::vector<std::string> rows;
        size_t chunks = 0;
        while (auto chunk = pieces.next(small)) {
            chunks++;
            // 4 KiB at about 25 bytes per row.
            EXPECT_LE(chunk->numRows(), 200);
            auto text = rowsOf(*chunk);
            rows.insert(rows.end(), text.begin(), text.end());
        }
        pieces.close();
        EXPECT_GT(chunks, 10u);
        EXPECT_EQ(sorted(rows), expected);

        // CFG-35: pieces follow probe order, so the canonical order survives them.
        ExecContext canonical;
        canonical.deterministic = true;
        HashJoin wholeOrdered(type, probe(), build(), {"k"}, {"bk"}, {"w"});
        auto ordered = run(wholeOrdered, canonical);
        small.deterministic = true;
        HashJoin piecesOrdered(type, probe(), build(), {"k"}, {"bk"}, {"w"});
        EXPECT_EQ(run(piecesOrdered, small), ordered);
    }
    // Spilled to host partitions as well: a partition's output comes in pieces too.
    ExecContext tiny;
    tiny.chunkRows = 50;
    tiny.memoryBudget = 1;
    ExecContext whole;
    HashJoin one(JoinType::INNER, probe(), build(), {"k"}, {"bk"}, {"w"});
    HashJoin spilled(JoinType::INNER, probe(), build(), {"k"}, {"bk"}, {"w"});
    auto expected = sorted(run(one, whole));
    EXPECT_EQ(sorted(run(spilled, tiny)), expected);
    EXPECT_GT(spilled.spilledPartitions(), 0);
    EXPECT_GT(spilled.stats().chunksOut, 10u);
}

// GPU-B5: spill copies run on a non-blocking stream (ordered by events, not by the legacy default stream), and
// spill partitioning is a radix pass over the partition number that keeps input order within a partition.
TEST_F(OperatorTest, SpillPartitionsKeepInputOrderOnANonBlockingCopyStream) {
    unsigned flags = 0;
    ASSERT_EQ(cudaStreamGetFlags(copyStream(), &flags), cudaSuccess);
    EXPECT_EQ(flags & cudaStreamNonBlocking, static_cast<unsigned>(cudaStreamNonBlocking));
    const int rows = 10000, partitions = 13;
    std::vector<Value> ids;
    for (int i = 0; i < rows; i++) {
        ids.emplace_back(static_cast<int64_t>((i * 7919) % partitions));
    }
    auto partitionOf = makeColumn(ids, TypeID::INT32);
    std::vector<int32_t> offsets;
    auto order = gpu::stablePartitionOrder(partitionOf->view(), partitions, offsets);
    ASSERT_EQ(offsets.size(), static_cast<size_t>(partitions) + 1);
    EXPECT_EQ(offsets.front(), 0);
    EXPECT_EQ(offsets.back(), rows);
    std::vector<int32_t> host(rows);
    ASSERT_EQ(cudaMemcpy(host.data(), order->view().data<int32_t>(), rows * sizeof(int32_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (int p = 0; p < partitions; p++) {
        for (int at = offsets[p]; at < offsets[p + 1]; at++) {
            const int row = host[static_cast<size_t>(at)];
            EXPECT_EQ((row * 7919) % partitions, p) << at;
            if (at > offsets[p]) {
                EXPECT_LT(host[static_cast<size_t>(at) - 1], row) << at;
            }
        }
    }
    // Hash partitions: every row once, equal keys in one partition, input order kept.
    std::vector<Value> k, seq;
    for (int64_t i = 0; i < rows; i++) {
        k.push_back(I(i % 50));
        seq.push_back(I(i));
    }
    auto chunk = makeTestChunk({{"k", TypeID::INT64, k}, {"seq", TypeID::INT64, seq}});
    SpillPartitions spill(7);
    spill.addHashed(chunk.table->view(), {0});
    size_t seen = 0;
    std::map<std::string, int> partitionOfKey;
    for (int p = 0; p < spill.size(); p++) {
        auto loaded = spill.load(p, chunk.table->view());
        Chunk c;
        c.table = std::move(loaded);
        c.names = chunk.names;
        c.types = chunk.types;
        int64_t last = -1;
        for (const auto& row : rowsOf(c)) {
            const auto bar = row.find('|');
            const auto key = row.substr(0, bar);
            const int64_t s = std::stoll(row.substr(bar + 1));
            EXPECT_LT(last, s);
            last = s;
            EXPECT_EQ(partitionOfKey.emplace(key, p).first->second, p) << key;
            seen++;
        }
    }
    EXPECT_EQ(seen, static_cast<size_t>(rows));
    EXPECT_EQ(partitionOfKey.size(), 50u);
}

// Review W1 (REVIEW_2026-11-10_exec): in a spilled partition whose output comes in pieces, a probe
// prefix with no partner (its keys hash here but are absent from the build side) gives an empty
// first piece. That piece must not end the partition: the remaining probe rows still have matches.
TEST_F(OperatorTest, SpilledJoinKeepsPartitionAfterEmptyPiece) {
    std::vector<Value> pk, pv, bk, bv;
    // 2000 distinct keys that match nothing come first, so every host partition starts with them.
    for (int64_t i = 0; i < 2000; i++) {
        pk.push_back(I(10000 + i));
        pv.push_back(S("miss"));
    }
    // Then 10 keys x 100 rows; each matches 50 build rows, so a partition's output (5000 rows) far
    // exceeds the piece limit (chunkRows = 50) and the first piece shrinks to one probe row.
    for (int64_t i = 0; i < 1000; i++) {
        pk.push_back(I(i % 10));
        pv.push_back(S(("p" + std::to_string(i)).c_str()));
    }
    for (int64_t i = 0; i < 500; i++) {
        bk.push_back(I(i % 10));
        bv.push_back(S(("b" + std::to_string(i)).c_str()));
    }
    auto probe = [&] { return source({{"k", TypeID::INT64, pk}, {"v", TypeID::STRING, pv}}); };
    auto build = [&] { return source({{"bk", TypeID::INT64, bk}, {"w", TypeID::STRING, bv}}); };
    ExecContext whole;
    HashJoin one(JoinType::INNER, probe(), build(), {"k"}, {"bk"}, {"w"});
    auto expected = sorted(run(one, whole));
    EXPECT_EQ(expected.size(), 50000u);
    ExecContext tiny;
    tiny.chunkRows = 50;
    tiny.memoryBudget = 1;
    HashJoin spilled(JoinType::INNER, probe(), build(), {"k"}, {"bk"}, {"w"});
    EXPECT_EQ(sorted(run(spilled, tiny)), expected);
    EXPECT_GT(spilled.spilledPartitions(), 0);
}

// EE-30: with a tiny memory budget, hash join builds, DISTINCT and full sorts spill to host memory
// partitions and give the same results as in memory.
TEST_F(OperatorTest, SpillsToHostMemory) {
    std::vector<Value> pk, pv, bk, bv;
    for (int64_t i = 0; i < 600; i++) {
        pk.push_back(i % 13 == 0 ? N() : I((i * 7) % 250));
        pv.push_back(S(("p" + std::to_string(i % 17)).c_str()));
    }
    for (int64_t i = 0; i < 400; i++) {
        bk.push_back(i % 11 == 0 ? N() : I((i * 3) % 300));
        bv.push_back(i % 5 == 0 ? N(TypeID::STRING) : S(("b" + std::to_string(i)).c_str()));
    }
    auto probe = [&] { return source({{"k", TypeID::INT64, pk}, {"v", TypeID::STRING, pv}}); };
    auto build = [&] { return source({{"bk", TypeID::INT64, bk}, {"w", TypeID::STRING, bv}}); };
    ExecContext big;
    big.chunkRows = 64;
    ExecContext tiny;
    tiny.chunkRows = 64;
    tiny.memoryBudget = 1;
    for (auto type : {JoinType::INNER, JoinType::LEFT, JoinType::SEMI, JoinType::ANTI, JoinType::MARK}) {
        const bool payload = type == JoinType::INNER || type == JoinType::LEFT;
        const std::string mark = type == JoinType::MARK ? "m" : "";
        std::vector<std::string> cols = payload ? std::vector<std::string>{"w"} : std::vector<std::string>{};
        HashJoin inMemory(type, probe(), build(), {"k"}, {"bk"}, cols, mark);
        HashJoin spilled(type, probe(), build(), {"k"}, {"bk"}, cols, mark);
        auto expected = sorted(run(inMemory, big));
        EXPECT_EQ(inMemory.spilledPartitions(), 0);
        EXPECT_EQ(sorted(run(spilled, tiny)), expected) << static_cast<int>(type);
        EXPECT_GT(spilled.spilledPartitions(), 0);
        EXPECT_FALSE(expected.empty());
    }
    Distinct d1(probe());
    Distinct d2(probe());
    auto distinct = sorted(run(d1, big));
    EXPECT_EQ(sorted(run(d2, tiny)), distinct);
    EXPECT_GT(d2.spilledPartitions(), 0);
    EXPECT_EQ(d1.spilledPartitions(), 0);
    EXPECT_LT(distinct.size(), pk.size());
    // Ties on k keep input order (stable) also across range partitions.
    OrderBy o1(probe(), {{"k", false}});
    OrderBy o2(probe(), {{"k", false}});
    auto order = run(o1, big);
    EXPECT_EQ(run(o2, tiny), order);
    EXPECT_GT(o2.spilledPartitions(), 0);
    EXPECT_EQ(order.size(), pk.size());
    EXPECT_EQ(order.front().substr(0, 4), "NULL"); // NULL is the largest value
}
