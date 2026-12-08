// FN-AGG, EXP-16: expectations checked against the reference shell.

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <random>

#include <gtest/gtest.h>

#include <cudf/sorting.hpp>

#include "expression/aggregate.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class AggregateTest : public ExprTest {};

using V = std::vector<std::string>;

// Sorted (key text -> value text) of a grouped result.
std::map<std::string, std::string> byKey(const GroupedAggregates& r, const LogicalType& keyType,
    size_t value, const LogicalType& valueType) {
    auto keys = toValues(r.keys->view().column(0), keyType);
    auto values = toValues(r.values[value]->view(), valueType);
    std::map<std::string, std::string> out;
    for (size_t i = 0; i < keys.size(); i++) {
        out[keys[i].isNull() ? "NULL" : keys[i].toString()] =
            values[i].isNull() ? "NULL" : values[i].toString();
    }
    return out;
}

std::string sortedList(const Value& v) {
    if (v.isNull()) {
        return "NULL";
    }
    std::vector<std::string> items;
    for (const auto& c : v.children()) {
        items.push_back(c.toString());
    }
    std::sort(items.begin(), items.end());
    std::string s;
    for (const auto& i : items) {
        s += (s.empty() ? "" : ",") + i;
    }
    return "[" + s + "]";
}

TEST_F(AggregateTest, UngroupedLikeReference) {
    // UNWIND [1, 2, NULL, 2] AS x RETURN count(x), count(*), sum(x), avg(x), min(x), max(x), ...
    auto x = expr::column(0, TypeID::INT64);
    auto chunk = makeChunk({{TypeID::INT64, {I(1), I(2), N(), I(2)}}});
    auto arg = chunk.table->view().column(0);
    std::vector<ExprPtr> aggs{expr::aggregate("count", {x}, false), expr::aggregate("count", {}, false),
        expr::aggregate("sum", {x}, false), expr::aggregate("avg", {x}, false),
        expr::aggregate("min", {x}, false), expr::aggregate("max", {x}, false),
        expr::aggregate("collect", {x}, false), expr::aggregate("count", {x}, true),
        expr::aggregate("sum", {x}, true), expr::aggregate("collect", {x}, true),
        expr::aggregate("avg", {x}, true)};
    std::vector<AggregateInput> inputs;
    for (const auto& a : aggs) {
        inputs.push_back({a.get(), arg});
    }
    auto r = reduceAggregates(inputs, 4);
    auto text = [&](size_t i) {
        auto v = toValues(r[i]->view(), aggs[i]->type).at(0);
        return v.isNull() ? std::string("NULL") : v.toString();
    };
    EXPECT_EQ(text(0), "3");
    EXPECT_EQ(text(1), "4");
    EXPECT_EQ(text(2), "5");
    EXPECT_NEAR(toValues(r[3]->view(), TypeID::DOUBLE)[0].get<double>(), 5.0 / 3, 1e-12);
    EXPECT_EQ(text(4), "1");
    EXPECT_EQ(text(5), "2");
    EXPECT_EQ(sortedList(toValues(r[6]->view(), aggs[6]->type)[0]), "[1,2,2]");
    EXPECT_EQ(text(7), "2");
    EXPECT_EQ(text(8), "3");
    EXPECT_EQ(sortedList(toValues(r[9]->view(), aggs[9]->type)[0]), "[1,2]");
    EXPECT_EQ(text(10), "1.5");
    EXPECT_EQ(aggs[0]->type, LogicalType(TypeID::INT64));
    EXPECT_EQ(aggs[2]->type, LogicalType(TypeID::INT64));
    EXPECT_EQ(aggs[3]->type, LogicalType(TypeID::DOUBLE));
    EXPECT_EQ(aggs[6]->type, LogicalType::list(TypeID::INT64));
    EXPECT_EQ(aggs[1]->toString(), "COUNT(*)");
    EXPECT_EQ(aggs[8]->toString(), "SUM(DISTINCT #0)");
}

TEST_F(AggregateTest, NoRows) {
    auto x = expr::column(0, TypeID::INT64);
    auto chunk = makeChunk({{TypeID::INT64, {}}});
    std::vector<ExprPtr> aggs{expr::aggregate("count", {x}, false), expr::aggregate("count", {}, false),
        expr::aggregate("sum", {x}, false), expr::aggregate("collect", {x}, false),
        expr::aggregate("min", {x}, false)};
    std::vector<AggregateInput> inputs;
    for (const auto& a : aggs) {
        inputs.push_back({a.get(), chunk.table->view().column(0)});
    }
    auto r = reduceAggregates(inputs, 0);
    std::vector<std::string> got;
    for (size_t i = 0; i < r.size(); i++) {
        auto v = toValues(r[i]->view(), aggs[i]->type).at(0);
        got.push_back(v.isNull() ? "NULL" : v.toString());
    }
    EXPECT_EQ(got, (V{"0", "0", "NULL", "NULL", "NULL"}));
}

TEST_F(AggregateTest, GroupedWithAllNullGroup) {
    // UNWIND [1, 1, 2] AS k WITH k, CASE WHEN k = 1 THEN NULL ELSE 5 END AS v RETURN k, ...
    auto chunk = makeChunk({{TypeID::INT64, {I(1), I(1), I(2), N()}},
        {TypeID::INT64, {N(TypeID::INT64), N(TypeID::INT64), I(5), I(9)}}});
    auto keys = cudf::table_view({chunk.table->view().column(0)});
    auto v = expr::column(1, TypeID::INT64);
    auto arg = chunk.table->view().column(1);
    std::vector<ExprPtr> aggs{expr::aggregate("collect", {v}, false), expr::aggregate("sum", {v}, false),
        expr::aggregate("count", {v}, false), expr::aggregate("collect", {v}, true),
        expr::aggregate("sum", {v}, true), expr::aggregate("avg", {v}, false),
        expr::aggregate("count", {}, false)};
    std::vector<AggregateInput> inputs;
    for (const auto& a : aggs) {
        inputs.push_back({a.get(), arg});
    }
    auto r = groupByAggregate(keys, inputs);
    EXPECT_EQ(r.keys->num_rows(), 3);
    auto k = TypeID::INT64;
    EXPECT_EQ(byKey(r, k, 0, aggs[0]->type), (std::map<std::string, std::string>{{"1", "NULL"}, {"2", "[5]"}, {"NULL", "[9]"}}));
    EXPECT_EQ(byKey(r, k, 1, aggs[1]->type), (std::map<std::string, std::string>{{"1", "NULL"}, {"2", "5"}, {"NULL", "9"}}));
    EXPECT_EQ(byKey(r, k, 2, aggs[2]->type), (std::map<std::string, std::string>{{"1", "0"}, {"2", "1"}, {"NULL", "1"}}));
    EXPECT_EQ(byKey(r, k, 3, aggs[3]->type), (std::map<std::string, std::string>{{"1", "NULL"}, {"2", "[5]"}, {"NULL", "[9]"}}));
    EXPECT_EQ(byKey(r, k, 4, aggs[4]->type), (std::map<std::string, std::string>{{"1", "NULL"}, {"2", "5"}, {"NULL", "9"}}));
    EXPECT_EQ(byKey(r, k, 5, aggs[5]->type), (std::map<std::string, std::string>{{"1", "NULL"}, {"2", "5.0"}, {"NULL", "9.0"}}));
    EXPECT_EQ(byKey(r, k, 6, aggs[6]->type), (std::map<std::string, std::string>{{"1", "2"}, {"2", "1"}, {"NULL", "1"}}));
}

TEST_F(AggregateTest, TypesAndOverflow) {
    auto f = expr::column(0, TypeID::FLOAT);
    EXPECT_EQ(expr::aggregate("sum", {f}, false)->type, LogicalType(TypeID::DOUBLE));
    EXPECT_EQ(expr::aggregate("avg", {f}, false)->type, LogicalType(TypeID::DOUBLE));
    auto i32 = expr::column(0, TypeID::INT32);
    EXPECT_EQ(expr::aggregate("min", {i32}, false)->type, LogicalType(TypeID::INT32));
    EXPECT_EQ(expr::aggregate("collect", {i32}, false)->type, LogicalType::list(TypeID::INT32));
    EXPECT_EQ(expr::aggregate("sum", {i32}, false)->type, LogicalType(TypeID::INT64));
    EXPECT_THROW(expr::aggregate("sum", {expr::column(0, TypeID::STRING)}, false), BinderException);
    EXPECT_THROW(expr::aggregate("nope", {i32}, false), BinderException);
    EXPECT_TRUE(FunctionRegistry::instance().hasAggregate("count"));

    // Sums are exact: intermediate values beyond INT64 are fine, a final one is not.
    auto x = expr::column(0, TypeID::INT64);
    auto sum = expr::aggregate("sum", {x}, false);
    auto ok = makeChunk({{TypeID::INT64, {I(INT64_MAX), I(1), I(-2)}}});
    auto r = reduceAggregates({{sum.get(), ok.table->view().column(0)}}, 3);
    EXPECT_EQ(toValues(r[0]->view(), TypeID::INT64)[0].toString(), "9223372036854775806");
    auto bad = makeChunk({{TypeID::INT64, {I(INT64_MAX), I(1)}}});
    EXPECT_THROW(reduceAggregates({{sum.get(), bad.table->view().column(0)}}, 2), OverflowException);

    // MIN / MAX on strings, booleans and dates.
    auto s = expr::column(0, TypeID::STRING);
    auto strs = makeChunk({{TypeID::STRING, {S("b"), S("a"), N()}}});
    auto mn = expr::aggregate("min", {s}, false);
    auto mx = expr::aggregate("max", {s}, false);
    auto r2 = reduceAggregates({{mn.get(), strs.table->view().column(0)}, {mx.get(), strs.table->view().column(0)}}, 3);
    EXPECT_EQ(toValues(r2[0]->view(), TypeID::STRING)[0].toString(), "a");
    EXPECT_EQ(toValues(r2[1]->view(), TypeID::STRING)[0].toString(), "b");
    auto b = expr::column(0, TypeID::BOOL);
    auto bools = makeChunk({{TypeID::BOOL, {B(true), B(false)}}});
    auto bmin = expr::aggregate("min", {b}, false);
    EXPECT_EQ(toValues(reduceAggregates({{bmin.get(), bools.table->view().column(0)}}, 2)[0]->view(), TypeID::BOOL)[0].toString(), "false");
}

// Two-phase aggregation over random chunks equals one-shot aggregation and a host computation.
TEST_F(AggregateTest, PartialMergeMatchesHost) {
    std::mt19937_64 rng(11);
    auto k = expr::column(0, TypeID::INT64);
    auto v = expr::column(1, TypeID::INT64);
    std::vector<ExprPtr> aggs{expr::aggregate("count", {}, false), expr::aggregate("sum", {v}, false),
        expr::aggregate("avg", {v}, false), expr::aggregate("min", {v}, false),
        expr::aggregate("count", {v}, true), expr::aggregate("sum", {v}, true),
        expr::aggregate("collect", {v}, false)};
    std::vector<const Expr*> aggPtrs;
    for (const auto& a : aggs) {
        aggPtrs.push_back(a.get());
    }
    std::map<int64_t, std::vector<int64_t>> host;
    std::vector<PartialAggregates> partials;
    std::vector<Chunk> chunks;
    for (int c = 0; c < 4; c++) {
        std::vector<Value> keys, values;
        for (int i = 0; i < 1000; i++) {
            const auto key = static_cast<int64_t>(rng() % 17);
            const auto val = static_cast<int64_t>(rng() % 50);
            keys.push_back(I(key));
            if (rng() % 8 == 0) {
                values.push_back(N(TypeID::INT64));
                host[key];
            } else {
                values.push_back(I(val));
                host[key].push_back(val);
            }
        }
        chunks.push_back(makeChunk({{TypeID::INT64, keys}, {TypeID::INT64, values}}));
        std::vector<AggregateInput> inputs;
        for (const auto& a : aggs) {
            inputs.push_back({a.get(), chunks.back().table->view().column(1)});
        }
        partials.push_back(partialAggregate(cudf::table_view({chunks.back().table->view().column(0)}), inputs));
    }
    std::vector<const PartialAggregates*> parts;
    for (const auto& p : partials) {
        parts.push_back(&p);
    }
    auto merged = mergePartials(concatenatePartials(parts), aggPtrs);
    auto result = finalizeAggregates(std::move(merged), aggPtrs);
    ASSERT_EQ(result.keys->num_rows(), static_cast<cudf::size_type>(host.size()));
    auto keys = toValues(result.keys->view().column(0), TypeID::INT64);
    std::vector<std::vector<Value>> values;
    for (size_t a = 0; a < aggs.size(); a++) {
        values.push_back(toValues(result.values[a]->view(), aggs[a]->type));
    }
    for (size_t g = 0; g < keys.size(); g++) {
        const auto& vals = host.at(keys[g].get<int64_t>());
        int64_t sum = 0, mn = INT64_MAX;
        std::set<int64_t> distinct(vals.begin(), vals.end());
        for (auto x : vals) {
            sum += x;
            mn = std::min(mn, x);
        }
        int64_t distinctSum = 0;
        for (auto x : distinct) {
            distinctSum += x;
        }
        EXPECT_GT(values[0][g].get<int64_t>(), 0);
        EXPECT_EQ(values[1][g].get<int64_t>(), sum);
        EXPECT_NEAR(values[2][g].get<double>(), static_cast<double>(sum) / vals.size(), 1e-9);
        EXPECT_EQ(values[3][g].get<int64_t>(), mn);
        EXPECT_EQ(values[4][g].get<int64_t>(), static_cast<int64_t>(distinct.size()));
        EXPECT_EQ(values[5][g].get<int64_t>(), distinctSum);
        EXPECT_EQ(values[6][g].children().size(), vals.size());
    }
}

} // namespace

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/reduction.hpp>

namespace {

// A custom aggregate registered from outside the module: SPAN(x) = MAX(x) - MIN(x), states
// (min, max) computed with segmented reductions over the contiguous groups.
class SpanAggregate : public AggregateImpl {
    static std::unique_ptr<cudf::column> reduce(cudf::column_view v, cudf::column_view offsets, bool max) {
        cudf::device_span<cudf::size_type const> span(offsets.data<cudf::size_type>(),
            static_cast<size_t>(offsets.size()));
        auto agg = max ? cudf::make_max_aggregation<cudf::segmented_reduce_aggregation>()
                       : cudf::make_min_aggregation<cudf::segmented_reduce_aggregation>();
        return cudf::segmented_reduce(v, span, *agg, cudf::data_type{cudf::type_id::INT64},
            cudf::null_policy::EXCLUDE);
    }

public:
    std::vector<std::unique_ptr<cudf::column>> partial(const Expr&, cudf::column_view argument,
        cudf::column_view offsets) const override {
        std::vector<std::unique_ptr<cudf::column>> s;
        s.push_back(reduce(argument, offsets, false));
        s.push_back(reduce(argument, offsets, true));
        return s;
    }
    std::vector<std::unique_ptr<cudf::column>> merge(const Expr&, const std::vector<cudf::column_view>& states,
        cudf::column_view offsets) const override {
        std::vector<std::unique_ptr<cudf::column>> s;
        s.push_back(reduce(states[0], offsets, false));
        s.push_back(reduce(states[1], offsets, true));
        return s;
    }
    std::unique_ptr<cudf::column> finalize(const Expr&, std::vector<std::unique_ptr<cudf::column>> states) const override {
        return cudf::binary_operation(states[1]->view(), states[0]->view(), cudf::binary_operator::SUB,
            cudf::data_type{cudf::type_id::INT64});
    }
};

// KERN-A1 / G-25: weighted COUNT(*) (path multiplicities) never wraps around INT64: not in one
// partial, not when partial counts of several chunks are merged, not for a saturated weight
// (INT64_MAX, the "does not fit" sentinel). Groups that fit stay exact when the total does not.
TEST_F(AggregateTest, WeightedCountsDoNotWrapAcrossChunks) {
    auto countStar = expr::aggregate("count", {}, false);
    const std::vector<const Expr*> aggs{countStar.get()};
    constexpr int64_t BIG = 4'000'000'000'000'000'000; // 4e18: two fit in INT64, three do not
    auto keyed = [&](std::vector<int64_t> keys, std::vector<int64_t> weights) {
        std::vector<Value> k, w;
        for (auto x : keys) {
            k.push_back(I(x));
        }
        for (auto x : weights) {
            w.push_back(I(x));
        }
        return makeChunk({{TypeID::INT64, k}, {TypeID::INT64, w}});
    };
    auto partial = [&](const Chunk& c, bool grouped) {
        const auto view = c.table->view();
        std::vector<AggregateInput> inputs{{countStar.get(), view.column(0), view.column(1)}};
        return grouped ? partialAggregate(cudf::table_view({view.column(0)}), inputs)
                       : partialAggregate(cudf::table_view({view.column(0)}), inputs, true);
    };
    for (bool grouped : {false, true}) {
        SCOPED_TRACE(grouped ? "grouped" : "one group");
        // Each chunk: 8e18 for key 1, fits. Merged: 1.6e19 for key 1.
        auto c1 = keyed({1, 1, 2}, {BIG, BIG, 3});
        auto c2 = keyed({1, 1, 2}, {BIG, BIG, 4});
        auto p1 = partial(c1, grouped);
        auto p2 = partial(c2, grouped);
        EXPECT_THROW(mergePartials(concatenatePartials({&p1, &p2}), aggs), OverflowException);
        // One chunk whose total wraps INT64 once.
        auto c3 = keyed({1, 1, 1}, {BIG, BIG, BIG});
        EXPECT_THROW(partial(c3, grouped), OverflowException);
        // A count that already saturated.
        auto c4 = keyed({1}, {INT64_MAX});
        EXPECT_THROW(partial(c4, grouped), OverflowException);
    }
    // Grouped: each group fits though the total (1.2e19) does not; merged across chunks as well.
    auto c5 = keyed({1, 1, 2}, {BIG, 1, BIG});
    auto c6 = keyed({2, 3}, {BIG, BIG});
    auto p5 = partial(c5, true);
    auto p6 = partial(c6, true);
    auto result = finalizeAggregates(mergePartials(concatenatePartials({&p5, &p6}), aggs), aggs);
    std::map<std::string, std::string> expect{{"1", "4000000000000000001"}, {"2", "8000000000000000000"},
        {"3", "4000000000000000000"}};
    EXPECT_EQ(byKey(result, TypeID::INT64, 0, TypeID::INT64), expect);
}

TEST_F(AggregateTest, CustomAggregatesFromOtherModules) {
    auto& registry = FunctionRegistry::instance();
    if (!registry.hasAggregate("TEST_SPAN")) {
        AggregateFunction f;
        f.name = "TEST_SPAN";
        f.params = {TypeID::INT64};
        f.result = TypeID::INT64;
        f.impl = std::make_shared<SpanAggregate>();
        registry.addAggregate(f);
    }
    auto k = expr::column(0, TypeID::INT64);
    auto v = expr::column(1, TypeID::INT64);
    auto span = expr::aggregate("test_span", {v}, false);
    auto sum = expr::aggregate("sum", {v}, false);
    auto spanDistinct = expr::aggregate("test_span", {v}, true);
    auto chunk = makeChunk({{TypeID::INT64, {I(1), I(2), I(1), I(2), I(3), N(TypeID::INT64)}},
        {TypeID::INT64, {I(5), I(10), I(9), I(10), I(7), I(4)}}});
    auto keys = cudf::table_view({chunk.table->view().column(0)});
    auto arg = chunk.table->view().column(1);
    // One shot: built-in and custom aggregates aligned per group.
    auto r = groupByAggregate(keys, {{span.get(), arg}, {sum.get(), arg}, {spanDistinct.get(), arg}});
    EXPECT_EQ(byKey(r, TypeID::INT64, 0, span->type),
        (std::map<std::string, std::string>{{"1", "4"}, {"2", "0"}, {"3", "0"}, {"NULL", "0"}}));
    EXPECT_EQ(byKey(r, TypeID::INT64, 1, sum->type),
        (std::map<std::string, std::string>{{"1", "14"}, {"2", "20"}, {"3", "7"}, {"NULL", "4"}}));
    EXPECT_EQ(byKey(r, TypeID::INT64, 2, span->type),
        (std::map<std::string, std::string>{{"1", "4"}, {"2", "0"}, {"3", "0"}, {"NULL", "0"}}));
    // Two phase over two chunks.
    auto c1 = makeChunk({{TypeID::INT64, {I(1), I(2)}}, {TypeID::INT64, {I(5), I(10)}}});
    auto c2 = makeChunk({{TypeID::INT64, {I(1), I(2)}}, {TypeID::INT64, {I(9), I(1)}}});
    auto p1 = partialAggregate(cudf::table_view({c1.table->view().column(0)}),
        {{span.get(), c1.table->view().column(1)}, {sum.get(), c1.table->view().column(1)}});
    auto p2 = partialAggregate(cudf::table_view({c2.table->view().column(0)}),
        {{span.get(), c2.table->view().column(1)}, {sum.get(), c2.table->view().column(1)}});
    auto merged = mergePartials(concatenatePartials({&p1, &p2}), {span.get(), sum.get()});
    auto fin = finalizeAggregates(std::move(merged), {span.get(), sum.get()});
    EXPECT_EQ(byKey(fin, TypeID::INT64, 0, span->type), (std::map<std::string, std::string>{{"1", "4"}, {"2", "9"}}));
    EXPECT_EQ(byKey(fin, TypeID::INT64, 1, sum->type), (std::map<std::string, std::string>{{"1", "14"}, {"2", "11"}}));
    // Ungrouped, also without rows.
    auto whole = reduceAggregates({{span.get(), arg}}, 6);
    EXPECT_EQ(toValues(whole[0]->view(), TypeID::INT64)[0].toString(), "6");
    auto none = makeChunk({{TypeID::INT64, {}}});
    auto empty = reduceAggregates({{span.get(), none.table->view().column(0)}}, 0);
    EXPECT_TRUE(toValues(empty[0]->view(), TypeID::INT64)[0].isNull());
}

} // namespace

namespace {

// EE-34: floating-point SUM / AVG do not depend on the order rows arrive in.
TEST_F(AggregateTest, FloatSumsIgnoreRowOrder) {
    std::mt19937_64 rng(21);
    std::vector<std::pair<int64_t, double>> rows;
    for (int i = 0; i < 20000; i++) {
        const double mag = std::pow(10.0, static_cast<double>(rng() % 30) - 10);
        rows.emplace_back(static_cast<int64_t>(rng() % 5), (rng() % 2 ? mag : -mag) * (1 + (rng() % 1000) / 7.0));
    }
    auto k = expr::column(0, TypeID::INT64);
    auto v = expr::column(1, TypeID::DOUBLE);
    auto sum = expr::aggregate("sum", {v}, false);
    auto avg = expr::aggregate("avg", {v}, false);
    auto sumDistinct = expr::aggregate("sum", {v}, true);
    std::map<std::string, std::string> first[3];
    for (int run = 0; run < 3; run++) {
        std::shuffle(rows.begin(), rows.end(), rng);
        std::vector<Value> keys, values;
        for (const auto& [key, x] : rows) {
            keys.push_back(I(key));
            values.push_back(D(x));
        }
        auto chunk = makeChunk({{TypeID::INT64, keys}, {TypeID::DOUBLE, values}});
        auto arg = chunk.table->view().column(1);
        auto r = groupByAggregate(cudf::table_view({chunk.table->view().column(0)}),
            {{sum.get(), arg}, {avg.get(), arg}, {sumDistinct.get(), arg}});
        for (int a = 0; a < 3; a++) {
            auto got = byKey(r, TypeID::INT64, a, TypeID::DOUBLE);
            if (run == 0) {
                first[a] = got;
            } else {
                EXPECT_EQ(got, first[a]) << "aggregate " << a;
            }
        }
    }
}

} // namespace
