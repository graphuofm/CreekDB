// Valid-time operators on the GPU (guide/10 TQ-01, TQ-07, TQ-08, TQ-10, TQ-11, TE-04, TE-05,
// TE-08, TT-06, TA-04) against the valid-time reference model and host computations.
#include <map>
#include <random>
#include <set>

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>

#include "creekdb/exception.h"
#include "gpu_test_util.h"
#include "reference/valid_time_model.h"
#include "processor/chunk_util.h"
#include "temporal/interval_join.h"
#include "temporal/period_functions.h"
#include "temporal/valid_time.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalValidTimeGpuTest : public GpuTest {};

constexpr int64_t INF = PERIOD_POS_INF;

std::unique_ptr<cudf::column> col64(const std::vector<int64_t>& v, cudf::type_id type,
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

std::unique_ptr<cudf::column> col32(const std::vector<int32_t>& v) {
    auto d = toDevice(v);
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(v.size()), d.release(), rmm::device_buffer{}, 0);
}

std::unique_ptr<cudf::column> periods(const std::vector<period_t>& ps, const std::vector<bool>& valid = {}) {
    std::vector<int64_t> s, e;
    for (auto& p : ps) {
        s.push_back(p.start);
        e.push_back(p.end);
    }
    auto sc = col64(s, cudf::type_id::TIMESTAMP_MICROSECONDS, valid);
    auto ec = col64(e, cudf::type_id::TIMESTAMP_MICROSECONDS);
    return makePeriods(sc->view(), ec->view());
}

std::vector<int64_t> i64(cudf::column_view c) {
    if (c.type().id() == cudf::type_id::INT32) {
        auto h = toHost(c.data<int32_t>(), c.size());
        return std::vector<int64_t>(h.begin(), h.end());
    }
    return toHost(c.data<int64_t>(), c.size());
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

std::vector<period_t> hostPeriods(cudf::column_view c) {
    cudf::structs_column_view sv(c);
    auto s = toHost(sv.get_sliced_child(0, cudf::get_default_stream()).data<int64_t>(), c.size());
    auto e = toHost(sv.get_sliced_child(1, cudf::get_default_stream()).data<int64_t>(), c.size());
    std::vector<period_t> out;
    for (cudf::size_type i = 0; i < c.size(); ++i) {
        out.push_back({s[i], e[i]});
    }
    return out;
}

ref::ValidTimeGraph socialGraph() {
    ref::ValidTimeGraph g;
    g.nodes = {{"Alice", {0, INF}}, {"Bob", {0, 8}}, {"Carol", {3, INF}}, {"Dan", {5, INF}}};
    g.rels = {{0, 1, {1, 6}}, {0, 2, {4, INF}}, {0, 3, {5, 9}}, {1, 2, {3, 8}}};
    return g;
}

// The effective period of every relationship of g on the GPU (TD-05).
std::unique_ptr<cudf::column> effective(const ref::ValidTimeGraph& g) {
    std::vector<period_t> rel, src, dst;
    for (auto& r : g.rels) {
        rel.push_back(r.valid);
        src.push_back(g.nodes[r.src].valid);
        dst.push_back(g.nodes[r.dst].valid);
    }
    auto a = periods(rel), b = periods(src), c = periods(dst);
    return effectiveRelPeriods(a->view(), b->view(), c->view());
}

ref::ValidTimeGraph randomGraph(std::mt19937_64& rng) {
    auto randomPeriod = [&]() {
        const int64_t a = static_cast<int64_t>(rng() % 15);
        return period_t{a, rng() % 4 == 0 ? INF : a + static_cast<int64_t>(rng() % 10)};
    };
    ref::ValidTimeGraph g;
    const int n = 1 + static_cast<int>(rng() % 6);
    for (int i = 0; i < n; ++i) {
        g.nodes.push_back({"n" + std::to_string(i), randomPeriod()});
    }
    const int m = static_cast<int>(rng() % 12);
    for (int i = 0; i < m; ++i) {
        g.rels.push_back({static_cast<int32_t>(rng() % n), static_cast<int32_t>(rng() % n), randomPeriod()});
    }
    return g;
}

std::vector<ref::StepRow> stepRows(const cudf::table& t, int32_t group = 0) {
    auto g = i64(t.view().column(0));
    auto p = hostPeriods(t.view().column(1));
    auto c = i64(t.view().column(2));
    std::vector<ref::StepRow> out;
    for (size_t i = 0; i < g.size(); ++i) {
        if (g[i] == group) {
            out.push_back({p[i], c[i]});
        }
    }
    return out;
}

// TE-03 / TO-07: both interval join algorithms give the host answer; the chosen one compares at most
// 1.2 x the pairs of the better one (the two counts are exact).
TEST_F(TemporalValidTimeGpuTest, IntervalJoinAlgorithms) {
    std::mt19937_64 rng(202);
    struct Shape {
        const char* name;
        int64_t span, maxLength;
        int outliers;
    };
    for (const auto& shape : {Shape{"short", 100000, 20, 0}, Shape{"long", 1000, 1000, 0}, Shape{"outlier", 100000, 20, 3}}) {
        constexpr int N = 3000;
        std::vector<period_t> a, b;
        auto make = [&](std::vector<period_t>& out) {
            for (int i = 0; i < N; ++i) {
                const int64_t s = static_cast<int64_t>(rng() % shape.span);
                out.push_back({s, s + 1 + static_cast<int64_t>(rng() % shape.maxLength)});
            }
            for (int i = 0; i < shape.outliers; ++i) {
                out[i] = {0, shape.span * 2};
            }
        };
        make(a);
        make(b);
        std::vector<std::pair<int, int>> expected;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (a[i].start < b[j].end && b[j].start < a[i].end) {
                    expected.emplace_back(i, j);
                }
            }
        }
        auto left = periods(a);
        auto right = periods(b);
        auto pairs = [&](const IntervalJoinResult& r) {
            const auto ls = processor::copyColumnToHost(r.left->view(), LogicalType(TypeID::INT32));
            const auto rs = processor::copyColumnToHost(r.right->view(), LogicalType(TypeID::INT32));
            std::vector<std::pair<int, int>> out;
            for (size_t i = 0; i < ls.size(); ++i) {
                out.emplace_back(ls[i].get<int32_t>(), rs[i].get<int32_t>());
            }
            std::sort(out.begin(), out.end());
            return out;
        };
        auto scan = intervalJoin(left->view(), right->view(), IntervalJoinAlgorithm::SORT_SCAN);
        auto bucket = intervalJoin(left->view(), right->view(), IntervalJoinAlgorithm::BUCKET);
        auto chosen = intervalJoin(left->view(), right->view());
        EXPECT_EQ(pairs(scan), expected) << shape.name;
        EXPECT_EQ(pairs(bucket), expected) << shape.name;
        EXPECT_EQ(pairs(chosen), expected) << shape.name;
        const double best = static_cast<double>(std::min(scan.sortScanComparisons, scan.bucketComparisons));
        EXPECT_LE(static_cast<double>(chosen.comparisons), 1.2 * best) << shape.name;
        std::cout << "TO-07 " << shape.name << ": sort-scan " << scan.sortScanComparisons << ", bucket " << scan.bucketComparisons
                  << " (" << scan.buckets << " buckets), chosen " << chosen.comparisons << "\n";
    }
}

// Audit W-1: the pairs of one interval join go into two INT32 columns, so more than 2^31-1 of them is an error
// that says so, raised before anything of that size is allocated. 46341 x 46341 identical periods are
// 2,147,488,281 pairs (17 GB of row numbers): the host limit of this test keeps a missing check from pinning them.
TEST_F(TemporalValidTimeGpuTest, IntervalJoinRefusesMorePairsThanOneColumnHolds) {
    constexpr int N = 46341;
    auto left = periods(std::vector<period_t>(N, period_t{0, 10}));
    auto right = periods(std::vector<period_t>(N, period_t{0, 10}));
    const auto hostLimit = gpu::hostOverflow().limit;
    gpu::setHostOverflowLimit(uint64_t{64} << 20);
    for (auto algorithm : {IntervalJoinAlgorithm::SORT_SCAN, IntervalJoinAlgorithm::BUCKET}) {
        const uint64_t hostBefore = gpu::hostOverflowBytes();
        try {
            intervalJoin(left->view(), right->view(), algorithm);
            ADD_FAILURE() << "a join of 2147488281 pairs returned";
        } catch (const RuntimeException& e) {
            EXPECT_NE(std::string(e.what()).find("the pairs of an interval join would have 2147488281 rows"), std::string::npos) << e.what();
        } catch (const std::bad_alloc& e) {
            ADD_FAILURE() << "the pairs were allocated without a size check: " << e.what();
        }
        EXPECT_EQ(gpu::hostOverflowBytes(), hostBefore);
    }
    gpu::setHostOverflowLimit(hostLimit);
    // One pair fewer per row fits a column's size; that join is not run here (it is 17 GB of output).
    auto small = intervalJoin(periods(std::vector<period_t>(100, period_t{0, 10}))->view(), periods(std::vector<period_t>(100, period_t{5, 6}))->view());
    EXPECT_EQ(small.left->size(), 10000);
}

} // namespace

// TQ-01 example: neighbours of Alice at valid times 2, 5, 7, 10.
TEST_F(TemporalValidTimeGpuTest, SnapshotExample) {
    auto g = socialGraph();
    auto eff = effective(g);
    std::map<int64_t, std::vector<std::string>> got;
    for (int64_t t : {2, 5, 7, 10}) {
        auto mask = validAt(eff->view(), t);
        auto bits = toHost(reinterpret_cast<const uint8_t*>(mask->view().data<bool>()), 4);
        auto ok = validity(mask->view());
        for (size_t r = 0; r < 4; ++r) {
            if (ok[r] && bits[r] && g.rels[r].src == 0) {
                got[t].push_back(g.nodes[g.rels[r].dst].name);
            }
        }
        std::sort(got[t].begin(), got[t].end());
        EXPECT_EQ(got[t], g.neighborsAt(0, t)) << "t=" << t;
    }
    EXPECT_EQ(got[5], (std::vector<std::string>{"Bob", "Carol", "Dan"}));
}

// TQ-10 / TE-05 and TS-V07: one snapshot join answers every time; equal to per-time snapshots;
// shifting times and periods by a constant shifts nothing else.
TEST_F(TemporalValidTimeGpuTest, SnapshotSequenceBatch) {
    std::mt19937_64 rng(5);
    for (int iter = 0; iter < 100; ++iter) {
        auto g = randomGraph(rng);
        if (g.rels.empty()) {
            continue;
        }
        auto eff = effective(g);
        std::vector<int64_t> times;
        const int q = 1 + static_cast<int>(rng() % 50);
        for (int i = 0; i < q; ++i) {
            times.push_back(static_cast<int64_t>(rng() % 30) - 3);
        }
        auto tc = col64(times, cudf::type_id::TIMESTAMP_MICROSECONDS);
        auto joined = snapshotJoin(eff->view(), tc->view());
        std::set<std::pair<int64_t, int64_t>> got;
        auto qs = i64(joined->view().column(0)), rows = i64(joined->view().column(1));
        for (size_t i = 0; i < qs.size(); ++i) {
            ASSERT_TRUE(got.insert({qs[i], rows[i]}).second);
        }
        std::set<std::pair<int64_t, int64_t>> expect;
        for (int k = 0; k < q; ++k) {
            for (int32_t r = 0; r < static_cast<int32_t>(g.rels.size()); ++r) {
                if (g.relVisibleAt(r, times[k])) {
                    expect.insert({k, r});
                }
            }
        }
        ASSERT_EQ(got, expect);
        // Shift invariance.
        auto shifted = g;
        for (auto& n : shifted.nodes) {
            n.valid = {n.valid.start + 1000, n.valid.end == INF ? INF : n.valid.end + 1000};
        }
        for (auto& r : shifted.rels) {
            r.valid = {r.valid.start + 1000, r.valid.end == INF ? INF : r.valid.end + 1000};
        }
        std::vector<int64_t> later;
        for (auto t : times) {
            later.push_back(t + 1000);
        }
        auto effS = effective(shifted);
        auto tl = col64(later, cudf::type_id::TIMESTAMP_MICROSECONDS);
        auto j2 = snapshotJoin(effS->view(), tl->view());
        ASSERT_EQ(i64(j2->view().column(0)), qs);
        ASSERT_EQ(i64(j2->view().column(1)), rows);
    }
}

// TQ-08 example and TS-V02: the sweep line equals the pointwise definition on random graphs.
TEST_F(TemporalValidTimeGpuTest, SequencedCount) {
    auto g = socialGraph();
    auto eff = effective(g);
    auto t = sequencedCount(eff->view(), cudf::column_view{}, {0, 12});
    const std::vector<ref::StepRow> expected{{{0, 1}, 0}, {{1, 3}, 1}, {{3, 4}, 2}, {{4, 5}, 3},
        {{5, 6}, 4}, {{6, 8}, 3}, {{8, 9}, 2}, {{9, 12}, 1}};
    EXPECT_EQ(stepRows(*t), expected);
    std::mt19937_64 rng(11);
    for (int iter = 0; iter < 300; ++iter) {
        auto rg = randomGraph(rng);
        const period_t window{static_cast<int64_t>(rng() % 5), 10 + static_cast<int64_t>(rng() % 15)};
        auto e = effective(rg);
        ASSERT_EQ(stepRows(*sequencedCount(e->view(), cudf::column_view{}, window)),
            ref::sequencedRelCountPointwise(rg, window))
            << "graph " << iter;
    }
    // Grouped: each group's step function equals the ungrouped one of its rows; listed empty
    // groups get a single zero row.
    std::vector<period_t> ps;
    std::vector<int32_t> gs;
    for (int i = 0; i < 40; ++i) {
        const int64_t a = static_cast<int64_t>(rng() % 20);
        ps.push_back({a, a + 1 + static_cast<int64_t>(rng() % 8)});
        gs.push_back(static_cast<int32_t>(rng() % 3));
    }
    auto pc = periods(ps);
    auto gc = col32(gs);
    auto grouped = sequencedCount(pc->view(), gc->view(), {0, 25}, 5);
    for (int32_t k = 0; k < 3; ++k) {
        std::vector<period_t> mine;
        for (size_t i = 0; i < ps.size(); ++i) {
            if (gs[i] == k) {
                mine.push_back(ps[i]);
            }
        }
        auto one = periods(mine);
        EXPECT_EQ(stepRows(*grouped, k), stepRows(*sequencedCount(one->view(), cudf::column_view{}, {0, 25})));
    }
    for (int32_t k : {3, 4}) {
        EXPECT_EQ(stepRows(*grouped, k), (std::vector<ref::StepRow>{{{0, 25}, 0}}));
    }
}

// TQ-11 example: TEMPORAL_DIFF(..., 2, 7) and random versioned entities.
TEST_F(TemporalValidTimeGpuTest, TemporalDiff) {
    auto g = socialGraph();
    auto eff = effective(g);
    auto ids = col64({0, 1, 2, 3}, cudf::type_id::INT64);
    auto d = temporalDiff(ids->view(), eff->view(), 2, 7);
    EXPECT_EQ(i64(d->view().column(0)), (std::vector<int64_t>{0, 1, 2, 3}));
    EXPECT_EQ(i64(d->view().column(3)), (std::vector<int64_t>{-1, 1, 1, 1}));
    // Versioned: per id, non-overlapping versions; compare with a host scan.
    std::mt19937_64 rng(3);
    for (int iter = 0; iter < 50; ++iter) {
        std::vector<int64_t> id;
        std::vector<period_t> ver;
        for (int64_t e = 0; e < 20; ++e) {
            int64_t t = static_cast<int64_t>(rng() % 5);
            const int k = static_cast<int>(rng() % 4);
            for (int j = 0; j < k; ++j) {
                const int64_t len = 1 + static_cast<int64_t>(rng() % 6);
                id.push_back(e * 7);
                ver.push_back({t, j + 1 == k && rng() % 3 == 0 ? INF : t + len});
                t += len + static_cast<int64_t>(rng() % 3);
            }
        }
        const int64_t t1 = static_cast<int64_t>(rng() % 20), t2 = static_cast<int64_t>(rng() % 20);
        auto ic = col64(id, cudf::type_id::INT64);
        auto pc = periods(ver);
        auto out = temporalDiff(ic->view(), pc->view(), t1, t2);
        std::map<int64_t, std::pair<int64_t, int64_t>> expect; // id -> (row at t1, row at t2)
        for (size_t r = 0; r < id.size(); ++r) {
            if (periodContainsPoint(ver[r], t1)) {
                expect[id[r]].first = static_cast<int64_t>(r) + 1;
            }
            if (periodContainsPoint(ver[r], t2)) {
                expect[id[r]].second = static_cast<int64_t>(r) + 1;
            }
        }
        auto oid = i64(out->view().column(0));
        auto before = i64(out->view().column(1)), after = i64(out->view().column(2));
        auto bv = validity(out->view().column(1)), av = validity(out->view().column(2));
        auto diff = i64(out->view().column(3));
        ASSERT_EQ(oid.size(), expect.size());
        size_t i = 0;
        for (auto& [k, rows] : expect) {
            ASSERT_EQ(oid[i], k);
            ASSERT_EQ(bv[i] ? before[i] + 1 : 0, rows.first);
            ASSERT_EQ(av[i] ? after[i] + 1 : 0, rows.second);
            ASSERT_EQ(diff[i], rows.first && rows.second ? 0 : rows.second ? 1 : -1);
            ++i;
        }
    }
}

// TE-04 / TQ-07: coalescing by key equals a host merge; the guide/10 §5 example coalesces
// [15, 20) 70 and [20, 30) 70.
TEST_F(TemporalValidTimeGpuTest, CoalesceAndAggregates) {
    auto keys = col64({100, 50, 70, 70, 100}, cudf::type_id::INT64);
    auto ps = periods({{0, 10}, {10, 15}, {15, 20}, {20, 30}, {30, INF}});
    auto c = coalesce(cudf::table_view({keys->view()}), ps->view());
    EXPECT_EQ(i64(c->view().column(0)), (std::vector<int64_t>{50, 70, 100, 100}));
    auto cp = hostPeriods(c->view().column(1));
    EXPECT_EQ(cp[1].start, 15);
    EXPECT_EQ(cp[1].end, 30);
    std::mt19937_64 rng(9);
    for (int iter = 0; iter < 100; ++iter) {
        std::vector<int64_t> k;
        std::vector<period_t> p;
        std::vector<bool> valid;
        const int n = static_cast<int>(rng() % 40);
        for (int i = 0; i < n; ++i) {
            k.push_back(static_cast<int64_t>(rng() % 4));
            const int64_t a = static_cast<int64_t>(rng() % 30);
            p.push_back({a, rng() % 10 == 0 ? INF : a + static_cast<int64_t>(rng() % 6)});
            valid.push_back(rng() % 8 != 0);
        }
        auto kc = col64(k, cudf::type_id::INT64);
        auto pc = periods(p, valid);
        auto out = coalesce(cudf::table_view({kc->view()}), pc->view());
        // Host: per key, the union of points as maximal intervals.
        std::map<int64_t, std::vector<std::pair<int64_t, int64_t>>> expect;
        std::map<int64_t, std::vector<period_t>> byKey;
        for (int i = 0; i < n; ++i) {
            if (valid[i] && p[i].start < p[i].end) {
                byKey[k[i]].push_back(p[i]);
            }
        }
        for (auto& [key, list] : byKey) {
            std::sort(list.begin(), list.end(), [](auto a, auto b) { return a.start < b.start; });
            for (auto x : list) {
                auto& v = expect[key];
                if (!v.empty() && x.start <= v.back().second) {
                    v.back().second = std::max(v.back().second, x.end);
                } else {
                    v.emplace_back(x.start, x.end);
                }
            }
        }
        std::map<int64_t, std::vector<std::pair<int64_t, int64_t>>> got;
        auto ok = i64(out->view().column(0));
        auto op = hostPeriods(out->view().column(1));
        for (size_t i = 0; i < ok.size(); ++i) {
            got[ok[i]].emplace_back(op[i].start, op[i].end);
        }
        ASSERT_EQ(got, expect);
        // TT-06 aggregates on the same data.
        auto agg = periodAggregates(cudf::table_view({kc->view()}), pc->view());
        auto ak = i64(agg->view().column(0));
        auto total = i64(agg->view().column(2));
        auto totalValid = validity(agg->view().column(2));
        auto minStart = i64(agg->view().column(3));
        cudf::lists_column_view lists(agg->view().column(1));
        auto listOff = toHost(lists.offsets().data<int32_t>(), ak.size() + 1);
        for (size_t i = 0; i < ak.size(); ++i) {
            const auto& runs = expect[ak[i]];
            ASSERT_EQ(listOff[i + 1] - listOff[i], static_cast<int32_t>(runs.size()));
            bool bounded = true;
            int64_t sum = 0;
            for (auto& [s, e] : runs) {
                bounded = bounded && e != INF;
                sum += e == INF ? 0 : e - s;
            }
            ASSERT_EQ(totalValid[i], bounded);
            if (bounded) {
                ASSERT_EQ(total[i], sum);
            }
            int64_t mn = INT64_MAX;
            for (int j = 0; j < n; ++j) {
                if (valid[j] && k[j] == ak[i]) {
                    mn = std::min(mn, p[j].start);
                }
            }
            ASSERT_EQ(minStart[i], mn);
        }
    }
}

// TA-04: sessions per key with gap g.
TEST_F(TemporalValidTimeGpuTest, Sessions) {
    auto keys = col64({1, 1, 2, 1, 2, 1}, cudf::type_id::INT64);
    auto ts = col64({10, 1, 5, 3, 20, 12}, cudf::type_id::TIMESTAMP_MICROSECONDS);
    auto s = i64(sessionize(cudf::table_view({keys->view()}), ts->view(), 5)->view());
    // Key 1: 1, 3 | 10, 12 -> sessions 0, 0 | 1, 1; key 2: 5 | 20 -> 2 | 3.
    EXPECT_EQ(s, (std::vector<int64_t>{1, 0, 2, 0, 3, 1}));
}

// TE-06 / TQ-13: band join equals the nested-loop definition, NULL times never match.
TEST_F(TemporalValidTimeGpuTest, BandJoin) {
    std::mt19937_64 rng(21);
    for (int iter = 0; iter < 50; ++iter) {
        const int nl = static_cast<int>(rng() % 60), nr = static_cast<int>(rng() % 60);
        std::vector<int64_t> l(nl), r(nr);
        std::vector<bool> lv(nl), rvv(nr);
        for (auto& x : l) {
            x = static_cast<int64_t>(rng() % 100) - 50;
        }
        for (auto& x : r) {
            x = static_cast<int64_t>(rng() % 100) - 50;
        }
        for (int i = 0; i < nl; ++i) {
            lv[i] = rng() % 10 != 0;
        }
        for (int i = 0; i < nr; ++i) {
            rvv[i] = rng() % 10 != 0;
        }
        const int64_t delta = static_cast<int64_t>(rng() % 8);
        auto lc = col64(l, cudf::type_id::TIMESTAMP_MICROSECONDS, lv);
        auto rc = col64(r, cudf::type_id::TIMESTAMP_MICROSECONDS, rvv);
        auto out = bandJoin(lc->view(), rc->view(), delta);
        auto a = i64(out->view().column(0)), b = i64(out->view().column(1));
        std::multiset<std::pair<int64_t, int64_t>> got, expect;
        for (size_t i = 0; i < a.size(); ++i) {
            got.insert({a[i], b[i]});
        }
        for (int i = 0; i < nl; ++i) {
            for (int j = 0; j < nr; ++j) {
                if (lv[i] && rvv[j] && std::abs(l[i] - r[j]) <= delta) {
                    expect.insert({i, j});
                }
            }
        }
        ASSERT_EQ(got, expect);
    }
}
