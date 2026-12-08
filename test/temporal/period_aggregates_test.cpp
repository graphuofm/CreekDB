// TT-06 period aggregates through the expression module's aggregate API (groupByAggregate and the
// two-phase partial / merge / finalize path), against host computations.
#include <map>
#include <random>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>

#include "expression/aggregate.h"
#include "expression/expr.h"
#include "gpu_test_util.h"
#include "processor/chunk_util.h"
#include "temporal/period.h"
#include "temporal/period_functions.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;

namespace {

class TemporalPeriodAggregateTest : public GpuTest {};

constexpr int64_t INF = PERIOD_POS_INF;

struct Data {
    std::vector<int64_t> key, start, end;
    std::vector<bool> valid;
};

std::unique_ptr<cudf::column> periodsOf(const Data& d) {
    std::vector<Value> s, e;
    for (size_t i = 0; i < d.start.size(); ++i) {
        s.push_back(d.valid[i] ? Value::fixed(LogicalType(TypeID::TIMESTAMP), d.start[i]) : Value::null(TypeID::TIMESTAMP));
        e.push_back(d.end[i] == INF ? Value::null(TypeID::TIMESTAMP) : Value::fixed(LogicalType(TypeID::TIMESTAMP), d.end[i]));
    }
    auto sc = processor::makeColumn(s, LogicalType(TypeID::TIMESTAMP));
    auto ec = processor::makeColumn(e, LogicalType(TypeID::TIMESTAMP));
    return makePeriods(sc->view(), ec->view());
}

} // namespace

TEST_F(TemporalPeriodAggregateTest, GroupedVsHost) {
    std::mt19937_64 rng(3);
    auto col = expr::column(0, LogicalType(TypeID::PERIOD), "p");
    std::vector<ExprPtr> aggs;
    for (auto name : {"COALESCE_PERIODS", "TOTAL_DURATION", "MIN_START", "MAX_END", "AVG_DURATION"}) {
        aggs.push_back(expr::aggregate(name, {col}, false));
    }
    for (int iter = 0; iter < 30; ++iter) {
        Data d;
        const int n = 1 + static_cast<int>(rng() % 60);
        for (int i = 0; i < n; ++i) {
            d.key.push_back(static_cast<int64_t>(rng() % 4));
            const int64_t a = static_cast<int64_t>(rng() % 40);
            d.start.push_back(a);
            d.end.push_back(rng() % 10 == 0 ? INF : a + static_cast<int64_t>(rng() % 6));
            d.valid.push_back(rng() % 8 != 0);
        }
        auto p = periodsOf(d);
        std::vector<Value> kv;
        for (auto k : d.key) {
            kv.push_back(Value(k));
        }
        auto keys = processor::makeColumn(kv, LogicalType(TypeID::INT64));
        std::vector<AggregateInput> inputs;
        for (auto& a : aggs) {
            inputs.push_back({a.get(), p->view()});
        }
        // One shot, and two phases over two halves of the rows.
        auto one = groupByAggregate(cudf::table_view({keys->view()}), inputs);
        const auto half = static_cast<cudf::size_type>(n / 2);
        auto split = [&](cudf::size_type from, cudf::size_type to) {
            auto k = std::make_unique<cudf::column>(cudf::slice(keys->view(), {from, to})[0]);
            auto pp = std::make_unique<cudf::column>(cudf::slice(p->view(), {from, to})[0]);
            std::vector<AggregateInput> in;
            for (auto& a : aggs) {
                in.push_back({a.get(), pp->view()});
            }
            auto part = partialAggregate(cudf::table_view({k->view()}), in);
            return part;
        };
        auto p1 = split(0, half), p2 = split(half, n);
        std::vector<const Expr*> raw;
        for (auto& a : aggs) {
            raw.push_back(a.get());
        }
        auto merged = mergePartials(concatenatePartials({&p1, &p2}), raw);
        auto two = finalizeAggregates(std::move(merged), raw);
        for (GroupedAggregates* result : std::vector<GroupedAggregates*>{&one, &two}) {
            auto rk = processor::copyColumnToHost(result->keys->view().column(0), LogicalType(TypeID::INT64));
            std::vector<std::vector<Value>> vals;
            vals.push_back(processor::copyColumnToHost(result->values[0]->view(), LogicalType::list(LogicalType(TypeID::PERIOD))));
            vals.push_back(processor::copyColumnToHost(result->values[1]->view(), LogicalType(TypeID::INTERVAL)));
            vals.push_back(processor::copyColumnToHost(result->values[2]->view(), LogicalType(TypeID::TIMESTAMP)));
            vals.push_back(processor::copyColumnToHost(result->values[3]->view(), LogicalType(TypeID::TIMESTAMP)));
            vals.push_back(processor::copyColumnToHost(result->values[4]->view(), LogicalType(TypeID::DOUBLE)));
            for (size_t g = 0; g < rk.size(); ++g) {
                const int64_t key = rk[g].get<int64_t>();
                // Host: the group's non-NULL periods.
                std::vector<std::pair<int64_t, int64_t>> ps;
                for (int i = 0; i < n; ++i) {
                    if (d.key[i] == key && d.valid[i]) {
                        ps.emplace_back(d.start[i], d.end[i]);
                    }
                }
                std::sort(ps.begin(), ps.end());
                std::vector<std::pair<int64_t, int64_t>> runs;
                for (auto [a, b] : ps) {
                    if (a == b) {
                        continue;
                    }
                    if (!runs.empty() && a <= runs.back().second) {
                        runs.back().second = std::max(runs.back().second, b);
                    } else {
                        runs.emplace_back(a, b);
                    }
                }
                const auto& list = vals[0][g];
                ASSERT_EQ(list.children().size(), runs.size()) << "key " << key;
                for (size_t r = 0; r < runs.size(); ++r) {
                    ASSERT_EQ(list.children()[r].children()[0].get<int64_t>(), runs[r].first);
                    ASSERT_EQ(list.children()[r].children()[1].isNull() ? INF : list.children()[r].children()[1].get<int64_t>(),
                        runs[r].second);
                }
                bool bounded = !runs.empty();
                int64_t total = 0;
                for (auto [a, b] : runs) {
                    bounded = bounded && b != INF;
                    total += b == INF ? 0 : b - a;
                }
                ASSERT_EQ(!vals[1][g].isNull(), bounded) << "key " << key;
                if (bounded) {
                    ASSERT_EQ(vals[1][g].children()[2].get<int64_t>(), total);
                }
                ASSERT_EQ(vals[2][g].isNull(), ps.empty());
                if (!ps.empty()) {
                    ASSERT_EQ(vals[2][g].get<int64_t>(), ps.front().first);
                    int64_t mx = INT64_MIN;
                    double sum = 0;
                    int c = 0;
                    for (auto [a, b] : ps) {
                        mx = std::max(mx, b);
                        if (b != INF) {
                            sum += static_cast<double>(b - a);
                            ++c;
                        }
                    }
                    ASSERT_EQ(vals[3][g].isNull(), mx == INF);
                    if (mx != INF) {
                        ASSERT_EQ(vals[3][g].get<int64_t>(), mx);
                    }
                    ASSERT_EQ(vals[4][g].isNull(), c == 0);
                    if (c) {
                        ASSERT_NEAR(vals[4][g].get<double>(), sum / c, 1e-9);
                    }
                }
            }
        }
    }
}
