// PERIOD functions on the GPU through the expression registry and evaluator (guide/10 TT-01..TT-05,
// TT-08; TS-V05 on the GPU).
#include <set>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>

#include "expression/evaluator.h"
#include "expression/expr.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "gpu_test_util.h"
#include "temporal/period.h"
#include "temporal/period_functions.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;

namespace {

class TemporalPeriodFunctionTest : public GpuTest {};

constexpr int64_t INF = PERIOD_POS_INF;
constexpr int64_t DAY = 86'400'000'000;

std::unique_ptr<cudf::column> int64Column(const std::vector<int64_t>& v, cudf::type_id type,
    const std::vector<bool>& valid = {}) {
    auto d = toDevice(v);
    rmm::device_buffer mask;
    cudf::size_type nulls = 0;
    if (!valid.empty()) {
        std::vector<cudf::bitmask_type> words(
            cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(v.size())) / 4, 0);
        for (size_t i = 0; i < v.size(); ++i) {
            if (valid[i]) {
                words[i / 32] |= 1u << (i % 32);
            } else {
                ++nulls;
            }
        }
        auto dw = toDevice(words);
        mask = rmm::device_buffer(dw.data(), words.size() * 4, cudf::get_default_stream());
    }
    return std::make_unique<cudf::column>(cudf::data_type{type},
        static_cast<cudf::size_type>(v.size()), d.release(), std::move(mask), nulls);
}

std::unique_ptr<cudf::column> periods(const std::vector<period_t>& ps,
    const std::vector<bool>& valid = {}) {
    std::vector<int64_t> s, e;
    for (auto& p : ps) {
        s.push_back(p.start);
        e.push_back(p.end);
    }
    auto sc = int64Column(s, cudf::type_id::TIMESTAMP_MICROSECONDS, valid);
    auto ec = int64Column(e, cudf::type_id::TIMESTAMP_MICROSECONDS);
    return makePeriods(sc->view(), ec->view());
}

std::unique_ptr<cudf::column> intervals(int32_t months, int32_t days, int64_t micros, size_t n) {
    std::vector<int32_t> m(n, months), d(n, days);
    std::vector<int64_t> u(n, micros);
    std::vector<std::unique_ptr<cudf::column>> children;
    auto dm = toDevice(m), dd = toDevice(d);
    auto du = toDevice(u);
    children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(n), dm.release(), rmm::device_buffer{}, 0));
    children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(n), dd.release(), rmm::device_buffer{}, 0));
    children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::DURATION_MICROSECONDS},
        static_cast<cudf::size_type>(n), du.release(), rmm::device_buffer{}, 0));
    return cudf::make_structs_column(static_cast<cudf::size_type>(n), std::move(children), 0, {});
}

std::vector<bool> validity(cudf::column_view c) {
    std::vector<bool> out(c.size(), true);
    if (!c.nullable()) {
        return out;
    }
    auto words = toHost(c.null_mask(), (c.offset() + c.size() + 31) / 32);
    for (cudf::size_type i = 0; i < c.size(); ++i) {
        const auto b = c.offset() + i;
        out[i] = (words[b / 32] >> (b % 32)) & 1;
    }
    return out;
}

std::vector<int64_t> bools(cudf::column_view c) {
    auto h = toHost(reinterpret_cast<const uint8_t*>(c.data<bool>()), c.size());
    return std::vector<int64_t>(h.begin(), h.end());
}

std::vector<period_t> hostPeriods(cudf::column_view c) {
    cudf::structs_column_view sv(c);
    auto s = sv.get_sliced_child(0, cudf::get_default_stream());
    auto e = sv.get_sliced_child(1, cudf::get_default_stream());
    auto hs = toHost(s.data<int64_t>(), s.size());
    auto he = toHost(e.data<int64_t>(), e.size());
    std::vector<period_t> out;
    for (size_t i = 0; i < hs.size(); ++i) {
        out.push_back({hs[i], he[i]});
    }
    return out;
}

// Rows of a LIST<PERIOD> column.
std::vector<std::vector<std::pair<int64_t, int64_t>>> hostPeriodLists(cudf::column_view c) {
    cudf::lists_column_view lv(c);
    auto off = toHost(lv.offsets().data<int32_t>() + lv.offset(), c.size() + 1);
    auto child = hostPeriods(lv.child());
    std::vector<std::vector<std::pair<int64_t, int64_t>>> out(c.size());
    for (cudf::size_type i = 0; i < c.size(); ++i) {
        for (int32_t j = off[i]; j < off[i + 1]; ++j) {
            out[i].emplace_back(child[j].start, child[j].end);
        }
    }
    return out;
}

std::vector<period_t> allPeriods() {
    std::vector<period_t> out;
    for (int64_t a = 0; a <= 7; ++a) {
        for (int64_t b = a + 1; b <= 7; ++b) {
            out.push_back({a, b});
        }
    }
    return out;
}

// Evaluates FUNCTION(name)(column 0, column 1, ...) through the registry and evaluator.
std::unique_ptr<cudf::column> call(const std::string& name, std::vector<cudf::column_view> cols,
    std::vector<LogicalType> types) {
    std::vector<ExprPtr> args;
    for (size_t i = 0; i < cols.size(); ++i) {
        args.push_back(expr::column(static_cast<uint32_t>(i), types[i]));
    }
    auto e = expr::function(name, std::move(args));
    EvalContext ctx;
    return evaluate(*e, cudf::table_view(cols), cols.empty() ? 0 : cols[0].size(), ctx);
}

const LogicalType PERIOD_T{TypeID::PERIOD};
const LogicalType TS_T{TypeID::TIMESTAMP};
const LogicalType IV_T{TypeID::INTERVAL};

} // namespace

TEST_F(TemporalPeriodFunctionTest, Registered) {
    auto& r = FunctionRegistry::instance();
    for (auto name : {"PERIOD", "START", "END", "DURATION", "IS_EMPTY", "CONTAINS_POINT", "ALLEN",
             "ALLEN_BEFORE", "ALLEN_FINISHED_BY", "BEFORE", "MET_BY", "OVERLAPS", "CONTAINS",
             "PRECEDES", "IMMEDIATELY_SUCCEEDS", "EQUALS", "LENGTH_AT_LEAST", "SHORTER_THAN",
             "LONGER_THAN", "INTERSECT", "SPAN", "PERIOD_MERGE", "MERGE", "MINUS", "TIME_BUCKET",
             "TUMBLE_WINDOW", "HOP_WINDOWS"}) {
        EXPECT_TRUE(r.hasScalar(name)) << name;
    }
}

// TS-V05 on the GPU: 784 pairs, every Allen relation and SQL predicate equal to the host algebra
// (itself checked against point sets in period_test.cpp), each through the evaluator.
TEST_F(TemporalPeriodFunctionTest, Allen784PairsOnGpu) {
    std::vector<period_t> ps, qs;
    for (auto p : allPeriods()) {
        for (auto q : allPeriods()) {
            ps.push_back(p);
            qs.push_back(q);
        }
    }
    ASSERT_EQ(ps.size(), 784u);
    auto p = periods(ps);
    auto q = periods(qs);
    static const char* allen[] = {"BEFORE", "MEETS", "OVERLAPS", "STARTS", "DURING", "FINISHES",
        "EQUALS", "AFTER", "MET_BY", "OVERLAPPED_BY", "STARTED_BY", "CONTAINS", "FINISHED_BY"};
    std::vector<int> hits(784, 0);
    for (int r = 0; r < 13; ++r) {
        auto out = bools(call(std::string("ALLEN_") + allen[r], {p->view(), q->view()}, {PERIOD_T, PERIOD_T})->view());
        for (size_t i = 0; i < 784; ++i) {
            ASSERT_EQ(out[i] != 0, static_cast<int>(allenRelation(ps[i], qs[i])) == r);
            hits[i] += out[i];
        }
    }
    for (auto h : hits) {
        ASSERT_EQ(h, 1); // exactly one relation per pair
    }
    // Names.
    auto names = call("ALLEN", {p->view(), q->view()}, {PERIOD_T, PERIOD_T});
    cudf::strings_column_view sv(names->view());
    auto off = toHost(sv.offsets().data<int32_t>(), 785);
    auto chars = toHost(sv.chars_begin(cudf::get_default_stream()), off.back());
    for (size_t i = 0; i < 784; ++i) {
        const std::string got(chars.begin() + off[i], chars.begin() + off[i + 1]);
        ASSERT_EQ(got, allen[static_cast<int>(allenRelation(ps[i], qs[i]))]);
    }
    // SQL predicates.
    struct S {
        const char* name;
        bool (*f)(period_t, period_t);
    };
    for (auto s : {S{"OVERLAPS", periodOverlaps}, S{"CONTAINS", periodContains},
             S{"PRECEDES", periodPrecedes}, S{"SUCCEEDS", periodSucceeds},
             S{"IMMEDIATELY_PRECEDES", periodImmediatelyPrecedes},
             S{"IMMEDIATELY_SUCCEEDS", periodImmediatelySucceeds}, S{"EQUALS", periodEquals}}) {
        auto out = bools(call(s.name, {p->view(), q->view()}, {PERIOD_T, PERIOD_T})->view());
        for (size_t i = 0; i < 784; ++i) {
            ASSERT_EQ(out[i] != 0, s.f(ps[i], qs[i])) << s.name;
        }
    }
    // Unprefixed Allen names are aliases.
    EXPECT_EQ(bools(call("MET_BY", {p->view(), q->view()}, {PERIOD_T, PERIOD_T})->view()),
        bools(call("ALLEN_MET_BY", {p->view(), q->view()}, {PERIOD_T, PERIOD_T})->view()));
}

// guide/10 §2 example table, plus unbounded periods, empty periods and NULLs.
TEST_F(TemporalPeriodFunctionTest, ExamplesUnboundedEmptyNull) {
    auto p = periods({{1, 3}, {1, 3}, {1, 4}, {1, 3}, {2, 4}, {3, 6}, {1, 6}, {5, INF}, {4, 4}, {0, 1}},
        {true, true, true, true, true, true, true, true, true, false});
    auto q = periods({{4, 6}, {3, 6}, {3, 6}, {1, 6}, {1, 6}, {1, 6}, {1, 6}, {0, INF}, {1, 6}, {0, 1}});
    auto names = call("ALLEN", {p->view(), q->view()}, {PERIOD_T, PERIOD_T});
    auto valid = validity(names->view());
    EXPECT_EQ(valid, (std::vector<bool>{true, true, true, true, true, true, true, true, false, false}));
    auto overlaps = bools(call("OVERLAPS", {p->view(), q->view()}, {PERIOD_T, PERIOD_T})->view());
    EXPECT_EQ(overlaps[1], 0); // MEETS: SQL OVERLAPS is false
    EXPECT_EQ(overlaps[2], 1);
    EXPECT_EQ(overlaps[7], 1);
    // START / END / DURATION / IS_EMPTY.
    auto end = call("END", {p->view()}, {PERIOD_T});
    EXPECT_EQ(validity(end->view())[7], false); // unbounded
    EXPECT_EQ(validity(end->view())[9], false); // NULL period
    EXPECT_EQ(toHost(end->view().data<int64_t>(), 10)[5], 6);
    auto empty = bools(call("IS_EMPTY", {p->view()}, {PERIOD_T})->view());
    EXPECT_EQ(empty[8], 1);
    EXPECT_EQ(empty[0], 0);
    // DURATION(p) resolves to the INTERVAL cast until exact overloads win over ANY (expression).
    auto dur = call("PERIOD_DURATION", {p->view()}, {PERIOD_T});
    cudf::structs_column_view dv(dur->view());
    auto days = toHost(dv.child(1).data<int32_t>(), 10);
    auto micros = toHost(dv.child(2).data<int64_t>(), 10);
    EXPECT_EQ(micros[0], 2);
    EXPECT_EQ(days[0], 0);
    EXPECT_FALSE(validity(dur->view())[7]);
    // CONTAINS_POINT with a TIMESTAMP and with the CONTAINS overload.
    auto t = int64Column({2, 3, 3, 0, 1, 6, 6, 1'000'000'000, 4, 0}, cudf::type_id::TIMESTAMP_MICROSECONDS);
    auto cp = bools(call("CONTAINS_POINT", {p->view(), t->view()}, {PERIOD_T, TS_T})->view());
    EXPECT_EQ(cp, (std::vector<int64_t>{1, 0, 1, 0, 0, 0, 0, 1, 0, 1}));
    EXPECT_EQ(bools(call("CONTAINS", {p->view(), t->view()}, {PERIOD_T, TS_T})->view()), cp);
}

TEST_F(TemporalPeriodFunctionTest, ConstructorRules) {
    auto s = int64Column({1, 5, 7}, cudf::type_id::TIMESTAMP_MICROSECONDS, {true, true, false});
    auto e = int64Column({3, 0, 9}, cudf::type_id::TIMESTAMP_MICROSECONDS, {true, false, true});
    auto p = call("PERIOD", {s->view(), e->view()}, {TS_T, TS_T});
    EXPECT_EQ(validity(p->view()), (std::vector<bool>{true, true, false}));
    auto h = hostPeriods(p->view());
    EXPECT_EQ(h[0].end, 3);
    EXPECT_EQ(h[1].end, INF); // NULL end = unbounded
    auto bad = int64Column({4}, cudf::type_id::TIMESTAMP_MICROSECONDS);
    auto early = int64Column({3}, cudf::type_id::TIMESTAMP_MICROSECONDS);
    EXPECT_THROW(call("PERIOD", {bad->view(), early->view()}, {TS_T, TS_T}), RuntimeException);
}

// TT-05 against point-set semantics on all pairs of periods on 0..7 plus an empty one.
TEST_F(TemporalPeriodFunctionTest, SetOperations) {
    auto all = allPeriods();
    all.push_back({3, 3});
    std::vector<period_t> ps, qs;
    for (auto p : all) {
        for (auto q : all) {
            ps.push_back(p);
            qs.push_back(q);
        }
    }
    auto p = periods(ps), q = periods(qs);
    auto inter = call("INTERSECT", {p->view(), q->view()}, {PERIOD_T, PERIOD_T});
    auto span = call("SPAN", {p->view(), q->view()}, {PERIOD_T, PERIOD_T});
    auto merged = hostPeriodLists(call("MERGE", {p->view(), q->view()}, {PERIOD_T, PERIOD_T})->view());
    auto minus = hostPeriodLists(call("MINUS", {p->view(), q->view()}, {PERIOD_T, PERIOD_T})->view());
    auto iv = validity(inter->view());
    auto ih = hostPeriods(inter->view());
    auto sh = hostPeriods(span->view());
    for (size_t i = 0; i < ps.size(); ++i) {
        period_t expect{};
        const bool nonEmpty = periodIntersect(ps[i], qs[i], expect);
        ASSERT_EQ(iv[i], nonEmpty);
        if (nonEmpty) {
            ASSERT_EQ(ih[i].start, expect.start);
            ASSERT_EQ(ih[i].end, expect.end);
        }
        auto sp = periodSpan(ps[i], qs[i]);
        ASSERT_EQ(sh[i].start, sp.start);
        ASSERT_EQ(sh[i].end, sp.end);
        period_t out[2];
        const int nm = periodMerge(ps[i], qs[i], out);
        std::vector<std::pair<int64_t, int64_t>> em;
        for (int k = 0; k < nm; ++k) {
            em.emplace_back(out[k].start, out[k].end);
        }
        ASSERT_EQ(merged[i], em);
        const int nn = periodMinus(ps[i], qs[i], out);
        std::vector<std::pair<int64_t, int64_t>> en;
        for (int k = 0; k < nn; ++k) {
            en.emplace_back(out[k].start, out[k].end);
        }
        ASSERT_EQ(minus[i], en);
    }
    // The spec's example: [0, inf) MINUS [10, 20) = [0, 10), [20, inf).
    auto a = periods({{0, INF}}), b = periods({{10, 20}});
    EXPECT_EQ(hostPeriodLists(call("MINUS", {a->view(), b->view()}, {PERIOD_T, PERIOD_T})->view())[0],
        (std::vector<std::pair<int64_t, int64_t>>{{0, 10}, {20, INF}}));
}

TEST_F(TemporalPeriodFunctionTest, LengthPredicates) {
    auto p = periods({{1, 6}, {1, 6}, {0, INF}, {0, 2 * DAY}});
    auto len = int64Column({5, 6, INT64_MAX - 1, 0}, cudf::type_id::INT64);
    const LogicalType I64{TypeID::INT64};
    EXPECT_EQ(bools(call("LENGTH_AT_LEAST", {p->view(), len->view()}, {PERIOD_T, I64})->view()),
        (std::vector<int64_t>{1, 0, 1, 1}));
    EXPECT_EQ(bools(call("SHORTER_THAN", {p->view(), len->view()}, {PERIOD_T, I64})->view()),
        (std::vector<int64_t>{0, 1, 0, 0}));
    EXPECT_EQ(bools(call("LONGER_THAN", {p->view(), len->view()}, {PERIOD_T, I64})->view()),
        (std::vector<int64_t>{0, 0, 1, 1}));
    auto oneDay = intervals(0, 1, 0, 4);
    EXPECT_EQ(bools(call("LONGER_THAN", {p->view(), oneDay->view()}, {PERIOD_T, IV_T})->view()),
        (std::vector<int64_t>{0, 0, 1, 1}));
    auto month = intervals(1, 0, 0, 4);
    EXPECT_THROW(call("LONGER_THAN", {p->view(), month->view()}, {PERIOD_T, IV_T}), RuntimeException);
}

// TT-08: buckets and windows, fixed-length and calendar months, negative times.
TEST_F(TemporalPeriodFunctionTest, BucketsAndWindows) {
    constexpr int64_t HOUR = 3'600'000'000;
    // 2024-03-15 10:30 UTC, 1969-12-31 23:00 UTC, 2024-01-31 00:00, 2024-02-29 12:00.
    const int64_t mar15 = (19797 * 24 + 10) * HOUR + HOUR / 2;
    const std::vector<int64_t> ts{mar15, -HOUR, 19753 * DAY, 19782 * DAY + 12 * HOUR};
    auto t = int64Column(ts, cudf::type_id::TIMESTAMP_MICROSECONDS);
    auto hour = intervals(0, 0, HOUR, ts.size());
    auto b = toHost(call("TIME_BUCKET", {hour->view(), t->view()}, {IV_T, TS_T})->view().data<int64_t>(), 4);
    EXPECT_EQ(b, (std::vector<int64_t>{mar15 - HOUR / 2, -HOUR, 19753 * DAY, 19782 * DAY + 12 * HOUR}));
    auto month = intervals(1, 0, 0, ts.size());
    b = toHost(call("TIME_BUCKET", {month->view(), t->view()}, {IV_T, TS_T})->view().data<int64_t>(), 4);
    // 2024-03-01, 1969-12-01, 2024-01-01, 2024-02-01 (days since epoch 19783, -31, 19723, 19754).
    EXPECT_EQ(b, (std::vector<int64_t>{19783 * DAY, -31 * DAY, 19723 * DAY, 19754 * DAY}));
    auto quarter = intervals(3, 0, 0, ts.size());
    b = toHost(call("TIME_BUCKET", {quarter->view(), t->view()}, {IV_T, TS_T})->view().data<int64_t>(), 4);
    // Quarters aligned to January 1970: 2024-01-01, 1969-10-01, 2024-01-01, 2024-01-01.
    EXPECT_EQ(b, (std::vector<int64_t>{19723 * DAY, -92 * DAY, 19723 * DAY, 19723 * DAY}));
    // With an origin at 00:15: 15-minute shifted hours.
    auto origin = int64Column(std::vector<int64_t>(4, HOUR / 4), cudf::type_id::TIMESTAMP_MICROSECONDS);
    b = toHost(call("TIME_BUCKET", {hour->view(), t->view(), origin->view()}, {IV_T, TS_T, TS_T})
                   ->view().data<int64_t>(), 4);
    EXPECT_EQ(b[0], mar15 - HOUR / 4);
    // TUMBLE_WINDOW = [bucket, bucket + size).
    auto w = hostPeriods(call("TUMBLE_WINDOW", {t->view(), hour->view()}, {TS_T, IV_T})->view());
    EXPECT_EQ(w[1].start, -HOUR);
    EXPECT_EQ(w[1].end, 0);
    auto mw = hostPeriods(call("TUMBLE_WINDOW", {t->view(), month->view()}, {TS_T, IV_T})->view());
    EXPECT_EQ(mw[3].start, 19754 * DAY); // 2024-02-01
    EXPECT_EQ(mw[3].end, 19783 * DAY);   // 2024-03-01 (leap year)
    // HOP_WINDOWS(ts, 1 hour, 10 minutes): 6 windows, each containing ts.
    auto ten = intervals(0, 0, HOUR / 6, ts.size());
    auto hops = hostPeriodLists(call("HOP_WINDOWS", {t->view(), hour->view(), ten->view()}, {TS_T, IV_T, IV_T})->view());
    for (size_t i = 0; i < ts.size(); ++i) {
        ASSERT_EQ(hops[i].size(), 6u);
        for (auto& [s, e] : hops[i]) {
            EXPECT_LE(s, ts[i]);
            EXPECT_LT(ts[i], e);
            EXPECT_EQ(e - s, HOUR);
            EXPECT_EQ(((s % (HOUR / 6)) + HOUR / 6) % (HOUR / 6), 0);
        }
    }
    EXPECT_THROW(call("HOP_WINDOWS", {t->view(), month->view(), ten->view()}, {TS_T, IV_T, IV_T}),
        RuntimeException);
}
