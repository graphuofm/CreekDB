// T-CSR on the GPU (guide/02 ST-T1, ST-T2, ST-T3, ST-T8).
#include <algorithm>
#include <random>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>

#include "creekdb/exception.h"
#include "gpu_test_util.h"
#include "graph/csr.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;

namespace {

class TemporalTcsrTest : public GpuTest {};

constexpr PathDirection DIRS[] = {PathDirection::OUT, PathDirection::IN};

// The device T-CSR of one direction equals the reference segments, position by position.
void expectMatchesReference(const TemporalCsr& csr, const reference::TemporalGraph& g,
    PathDirection dir) {
    auto rowPtr = csr.hostRowPtr();
    auto nbr = csr.hostNbr();
    auto ts = csr.hostTs();
    auto eid = csr.hostEid();
    ASSERT_EQ(rowPtr.size(), static_cast<size_t>(g.numVertices) + 1);
    ASSERT_EQ(rowPtr[0], 0);
    for (int32_t v = 0; v < g.numVertices; ++v) {
        auto seg = g.segment(v, dir);
        ASSERT_EQ(rowPtr[v + 1] - rowPtr[v], static_cast<int64_t>(seg.size())) << "v=" << v;
        for (size_t i = 0; i < seg.size(); ++i) {
            const auto p = rowPtr[v] + static_cast<int64_t>(i);
            ASSERT_EQ(nbr[p], reference::TemporalGraph::to(seg[i], dir));
            ASSERT_EQ(ts[p], seg[i].t);
            ASSERT_EQ(eid[p], seg[i].eid);
        }
    }
    EXPECT_EQ(validate(csr), "");
}

} // namespace

// ST-T1: G0's out row_ptr is [0, 2, 4, 6, 8, 9]; both directions equal the reference segments.
TEST_F(TemporalTcsrTest, G0RowPtr) {
    auto g0 = reference::fixtureG0();
    auto g = deviceGraph(g0);
    EXPECT_EQ(g.out.hostRowPtr(), (std::vector<int64_t>{0, 2, 4, 6, 8, 9}));
    EXPECT_EQ(g.in.hostRowPtr(), (std::vector<int64_t>{0, 2, 3, 5, 7, 9}));
    for (auto dir : DIRS) {
        expectMatchesReference(g.get(dir), g0, dir);
    }
}

// ST-T1 / ST-T2 on random graphs with negative times, ties, self loops, duplicate edges and
// shuffled, non-contiguous eids.
TEST_F(TemporalTcsrTest, RandomGraphsMatchReference) {
    std::mt19937_64 rng(31);
    for (int iter = 0; iter < 200; ++iter) {
        auto g = randomGraph(rng, 40, 300, 30);
        for (auto& e : g.edges) {
            e.t -= 15;
            e.eid = e.eid * 7 + static_cast<int64_t>(rng() % 5) + (int64_t{1} << 40);
        }
        std::shuffle(g.edges.begin(), g.edges.end(), rng);
        auto d = deviceGraph(g);
        for (auto dir : DIRS) {
            expectMatchesReference(d.get(dir), g, dir);
        }
    }
}

TEST_F(TemporalTcsrTest, EmptyAndIsolated) {
    auto g = deviceGraph(reference::makeTemporalGraph(3, {}));
    EXPECT_EQ(g.out.hostRowPtr(), (std::vector<int64_t>{0, 0, 0, 0}));
    EXPECT_EQ(validate(g.out), "");
    auto empty = deviceGraph(reference::makeTemporalGraph(0, {}));
    EXPECT_EQ(empty.out.hostRowPtr(), (std::vector<int64_t>{0}));
    EXPECT_EQ(validate(empty.in), "");
}

TEST_F(TemporalTcsrTest, EndpointOutOfRangeThrows) {
    auto g = reference::makeTemporalGraph(3, {{0, 1, 5}, {2, 3, 6}});
    DeviceEdges e(g);
    EXPECT_THROW(buildTemporalGraph(e.view(), 3), RuntimeException);
}

// ST-T2: corrupting any invariant is reported.
TEST_F(TemporalTcsrTest, ValidateDetectsCorruption) {
    auto g0 = reference::fixtureG0();
    auto corrupt = [&](auto mutate) {
        auto g = deviceGraph(g0);
        mutate(g.out);
        return validate(g.out);
    };
    auto setAt = [](auto& vec, size_t i, auto value) {
        GG_CUDA_CHECK(cudaMemcpy(vec.data() + i, &value, sizeof(value), cudaMemcpyHostToDevice));
    };
    EXPECT_NE(corrupt([&](TemporalCsr& c) { setAt(c.ts(), 0, int64_t{9}); }), ""); // 9 > 4
    EXPECT_EQ(corrupt([&](TemporalCsr& c) { setAt(c.ts(), 1, int64_t{1}); }), ""); // (1,0) (1,1)
    EXPECT_NE(corrupt([&](TemporalCsr& c) {
        setAt(c.ts(), 1, int64_t{1});
        setAt(c.eid(), 1, int64_t{0});
    }), "");
    EXPECT_NE(corrupt([&](TemporalCsr& c) { setAt(c.nbr(), 3, int32_t{5}); }), "");
    EXPECT_NE(corrupt([&](TemporalCsr& c) { setAt(c.nbr(), 3, int32_t{-1}); }), "");
    EXPECT_NE(corrupt([&](TemporalCsr& c) { setAt(c.rowPtr(), 2, int64_t{1}); }), "");
    EXPECT_NE(corrupt([&](TemporalCsr& c) { setAt(c.rowPtr(), 0, int64_t{1}); }), "");
    EXPECT_NE(corrupt([&](TemporalCsr& c) { setAt(c.rowPtr(), 5, int64_t{8}); }), "");
    // Equal (ts, eid) in one segment is not strictly increasing.
    auto dup = reference::makeTemporalGraph(2, {{0, 1, 5}, {0, 1, 5}});
    dup.edges[1].eid = 0;
    EXPECT_NE(validate(deviceGraph(dup).out), "");
}

// ST-T3: the batched segment lookup equals std::lower_bound / upper_bound on the host segment for
// all five rules, both modes and boundary values of tau and the parameter.
TEST_F(TemporalTcsrTest, SegmentRangesMatchLowerBound) {
    std::mt19937_64 rng(3);
    auto g = randomGraph(rng, 8, 120, 10);
    // Extreme timestamps in the graph too.
    g.edges.push_back({0, 1, INT64_MIN, 1000, 1});
    g.edges.push_back({0, 2, INT64_MAX, 1001, 1});
    g.edges.push_back({0, 3 % g.numVertices, INT64_MIN + 1, 1002, 1});
    g.edges.push_back({0, 1 % g.numVertices, INT64_MAX - 1, 1003, 1});
    for (auto& e : g.edges) {
        e.dst %= g.numVertices;
    }
    auto d = deviceGraph(g);
    const std::vector<int64_t> taus{INT64_MIN, INT64_MIN + 1, -3, 0, 1, 2, 5, 9, 10, 11,
        INT64_MAX - 1, INT64_MAX};
    const std::vector<int64_t> params{0, 1, 3, 7, INT64_MAX, INT64_MIN};
    for (auto dir : DIRS) {
        const auto& csr = d.get(dir);
        for (auto rule : {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::WAIT, TimeRule::BWD,
                 TimeRule::BWD_WINDOW}) {
            for (bool strict : {true, false}) {
                std::vector<int32_t> vs;
                std::vector<int64_t> ts, ps;
                for (int32_t v = 0; v < g.numVertices; ++v) {
                    for (auto tau : taus) {
                        for (auto p : params) {
                            if ((rule == TimeRule::WAIT || rule == TimeRule::BWD_WINDOW) && p < 0) {
                                continue;
                            }
                            vs.push_back(v);
                            ts.push_back(tau);
                            ps.push_back(p);
                        }
                    }
                }
                auto dv = toDevice(vs);
                auto dt = toDevice(ts);
                auto dp = toDevice(ps);
                rmm::device_uvector<int64_t> lo(vs.size(), gpu::stream()), hi(vs.size(), gpu::stream());
                segmentRanges(csr.view(), rule, strict, dv.data(), dt.data(), dp.data(),
                    static_cast<int64_t>(vs.size()), lo.data(), hi.data());
                auto hl = toHost(lo);
                auto hh = toHost(hi);
                auto rowPtr = csr.hostRowPtr();
                auto hts = csr.hostTs();
                for (size_t i = 0; i < vs.size(); ++i) {
                    const auto b = hts.begin() + rowPtr[vs[i]];
                    const auto e = hts.begin() + rowPtr[vs[i] + 1];
                    const auto w = timeRuleWindow(rule, strict, ps[i], ts[i]);
                    int64_t expectLo = rowPtr[vs[i]], expectHi = rowPtr[vs[i]];
                    if (!isEmptyWindow(w)) {
                        expectLo = std::lower_bound(b, e, w.lo) - hts.begin();
                        expectHi = std::upper_bound(b, e, w.hi) - hts.begin();
                    }
                    ASSERT_EQ(hl[i], expectLo) << "rule=" << int(rule) << " tau=" << ts[i];
                    ASSERT_EQ(hh[i], expectHi) << "rule=" << int(rule) << " tau=" << ts[i];
                    // ... and exactly the edges theta accepts.
                    int64_t accepted = 0;
                    for (auto it = b; it != e; ++it) {
                        accepted += timeRuleAccepts(rule, strict, ps[i], ts[i], *it);
                    }
                    ASSERT_EQ(std::max<int64_t>(hh[i] - hl[i], 0), accepted);
                }
            }
        }
    }
}

// A T-CSR derived from the graph module's CSR equals the one built directly.
TEST_F(TemporalTcsrTest, FromPlainCsr) {
    std::mt19937_64 rng(8);
    for (int iter = 0; iter < 30; ++iter) {
        auto g = randomGraph(rng, 30, 200, 25);
        std::vector<int64_t> src, dst, time;
        for (auto& e : g.edges) {
            src.push_back(e.src);
            dst.push_back(e.dst);
            time.push_back(e.t);
        }
        auto dsrc = toDevice(src);
        auto ddst = toDevice(dst);
        auto dtime = toDevice(time);
        graph::EdgeListView edges{dsrc.data(), ddst.data(), nullptr, static_cast<int64_t>(src.size())};
        auto topo = graph::buildTopology(edges, g.numVertices, g.numVertices);
        auto out = fromCsr(topo.forward.view(), dtime.data(), nullptr, static_cast<int64_t>(time.size()));
        auto in = fromCsr(topo.backward.view(), dtime.data(), nullptr, static_cast<int64_t>(time.size()));
        expectMatchesReference(out, g, PathDirection::OUT);
        expectMatchesReference(in, g, PathDirection::IN);
    }
}

// Building from cuDF columns: INT64 internal IDs as endpoints, DATE times (days).
TEST_F(TemporalTcsrTest, FromCudfColumns) {
    auto g0 = reference::fixtureG0();
    std::vector<int64_t> src, dst;
    std::vector<int32_t> days;
    for (auto& e : g0.edges) {
        src.push_back(graph::makeInternalId(3, e.src));
        dst.push_back(graph::makeInternalId(3, e.dst));
        days.push_back(static_cast<int32_t>(e.t));
    }
    auto col = [](auto host, cudf::type_id type) {
        auto d = toDevice(host);
        return std::make_unique<cudf::column>(cudf::data_type{type}, static_cast<cudf::size_type>(host.size()),
            d.release(), rmm::device_buffer{}, 0);
    };
    auto s = col(src, cudf::type_id::INT64);
    auto d = col(dst, cudf::type_id::INT64);
    auto t = col(days, cudf::type_id::TIMESTAMP_DAYS);
    auto g = buildTemporalGraph(s->view(), d->view(), t->view(), std::nullopt, std::nullopt, 5);
    expectMatchesReference(g.out, g0, PathDirection::OUT);
    expectMatchesReference(g.in, g0, PathDirection::IN);
}

// ST-T8: quantiles and degree histogram equal a host computation.
TEST_F(TemporalTcsrTest, StatsMatchHost) {
    std::mt19937_64 rng(4);
    auto g = randomGraph(rng, 50, 400, 1000);
    auto d = deviceGraph(g);
    auto stats = computeStats(d.out, 17);
    std::vector<int64_t> times;
    for (auto& e : g.edges) {
        times.push_back(e.t);
    }
    std::sort(times.begin(), times.end());
    ASSERT_EQ(stats.quantiles.size(), 17u);
    for (int i = 0; i < 17; ++i) {
        EXPECT_EQ(stats.quantiles[i], times[i * (times.size() - 1) / 16]);
    }
    std::vector<int64_t> hist(64, 0);
    for (int32_t v = 0; v < g.numVertices; ++v) {
        const auto deg = g.segment(v, PathDirection::OUT).size();
        hist[63 - __builtin_clzll(deg + 1)]++;
    }
    while (!hist.empty() && hist.back() == 0) {
        hist.pop_back();
    }
    EXPECT_EQ(stats.degreeHistogram, hist);
    EXPECT_DOUBLE_EQ(stats.fraction(INT64_MIN, INT64_MAX), 1.0);
    EXPECT_NEAR(stats.fraction(0, 499), 0.5, 0.1);
}
