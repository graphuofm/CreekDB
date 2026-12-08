#include <limits>
#include <random>
#include <set>
#include <tuple>

#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

void expectCsrMatches(const HostGraph& g, const Topology& t) {
    std::vector<std::tuple<int64_t, int64_t, int64_t>> fwd, bwd;
    for (auto& e : g.edges) {
        fwd.emplace_back(e.src, e.dst, e.id);
        bwd.emplace_back(e.dst, e.src, e.id);
    }
    // Within equal (src, dst) the GPU keeps input order, as does the stable host sort.
    auto f = hostCsr(g.numFrom, fwd);
    auto b = hostCsr(g.numTo, bwd);
    auto hf = toHost(t.forward);
    auto hb = toHost(t.backward);
    EXPECT_EQ(hf.offsets, f.offsets);
    EXPECT_EQ(hf.indices, f.indices);
    EXPECT_EQ(hf.edgeIds, f.edgeIds);
    EXPECT_EQ(hb.offsets, b.offsets);
    EXPECT_EQ(hb.indices, b.indices);
    EXPECT_EQ(hb.edgeIds, b.edgeIds);
    EXPECT_EQ(t.forward.numSources(), g.numFrom);
    EXPECT_EQ(t.forward.numTargets(), g.numTo);
    EXPECT_EQ(t.backward.numSources(), g.numTo);
    EXPECT_EQ(t.backward.numTargets(), g.numFrom);
    EXPECT_EQ(t.forward.numEdges(), static_cast<int64_t>(g.edges.size()));
}

} // namespace

class CsrTest : public GraphTest {};

TEST_F(CsrTest, InternalIdPacking) {
    int64_t id = makeInternalId(7, 123456789);
    EXPECT_EQ(internalIdTable(id), 7u);
    EXPECT_EQ(internalIdOffset(id), 123456789);
    EXPECT_EQ(internalIdOffset(makeInternalId(65535, kIdOffsetMask)), kIdOffsetMask);
    EXPECT_EQ(internalIdTable(makeInternalId(65535, 0)), 65535u);
}

TEST_F(CsrTest, Empty) {
    HostGraph g;
    g.numFrom = 5;
    g.numTo = 3;
    auto t = deviceTopology(g);
    expectCsrMatches(g, t);
    // No vertices at all.
    HostGraph none;
    auto t2 = deviceTopology(none);
    expectCsrMatches(none, t2);
    EXPECT_EQ(toHost(t2.forward.offsets()), std::vector<int64_t>{0});
}

TEST_F(CsrTest, SmallHandMade) {
    // 0->1, 0->2, 2->0, 2->2 (self-loop), 0->1 again (multi-edge), vertex 3 isolated.
    HostGraph g;
    g.numFrom = g.numTo = 4;
    g.edges = {{0, 1, 10}, {0, 2, 11}, {2, 0, 12}, {2, 2, 13}, {0, 1, 14}};
    auto t = deviceTopology(g);
    expectCsrMatches(g, t);
    auto f = toHost(t.forward);
    EXPECT_EQ(f.offsets, (std::vector<int64_t>{0, 3, 3, 5, 5}));
    EXPECT_EQ(f.indices, (std::vector<int64_t>{1, 1, 2, 0, 2}));
    EXPECT_EQ(f.edgeIds, (std::vector<int64_t>{10, 14, 11, 12, 13}));
    auto b = toHost(t.backward);
    EXPECT_EQ(b.offsets, (std::vector<int64_t>{0, 1, 3, 5, 5}));
    EXPECT_EQ(b.indices, (std::vector<int64_t>{2, 0, 0, 0, 2}));
    EXPECT_EQ(b.edgeIds, (std::vector<int64_t>{12, 10, 14, 11, 13}));
}

TEST_F(CsrTest, ImplicitEdgeIdsAndInternalIdEndpoints) {
    // Endpoints given as internal IDs of tables 3 (FROM) and 4 (TO); ids default to positions.
    std::vector<int64_t> src{makeInternalId(3, 2), makeInternalId(3, 0), makeInternalId(3, 2)};
    std::vector<int64_t> dst{makeInternalId(4, 1), makeInternalId(4, 1), makeInternalId(4, 0)};
    auto s = toColumn(src);
    auto d = toColumn(dst);
    auto t = buildTopology(s->view(), d->view(), std::nullopt, 3, 2);
    auto f = toHost(t.forward);
    EXPECT_EQ(f.offsets, (std::vector<int64_t>{0, 1, 1, 3}));
    EXPECT_EQ(f.indices, (std::vector<int64_t>{1, 0, 1}));
    EXPECT_EQ(f.edgeIds, (std::vector<int64_t>{1, 2, 0}));
    auto b = toHost(t.backward);
    EXPECT_EQ(b.offsets, (std::vector<int64_t>{0, 1, 3}));
    EXPECT_EQ(b.indices, (std::vector<int64_t>{2, 0, 2}));
    EXPECT_EQ(b.edgeIds, (std::vector<int64_t>{2, 1, 0}));
}

TEST_F(CsrTest, OutOfRangeThrows) {
    std::vector<int64_t> src{0, 5};
    std::vector<int64_t> dst{0, 0};
    auto s = toColumn(src);
    auto d = toColumn(dst);
    EXPECT_THROW(buildCsr(s->view(), d->view(), std::nullopt, 3, 3), RuntimeException);
}

TEST_F(CsrTest, RandomGraphsMatchHost) {
    struct Case {
        int64_t from, to, edges;
    };
    std::vector<Case> cases{{1, 1, 1}, {1, 1, 50}, {2, 3, 10}, {100, 100, 1000},
        {1000, 37, 5000}, {37, 1000, 5000}, {5000, 5000, 1}, {20000, 20000, 200000},
        {1 << 20, 1 << 20, 300000}};
    uint32_t seed = 1;
    for (auto& c : cases) {
        auto g = randomGraph(c.from, c.to, c.edges, seed++);
        auto t = deviceTopology(g);
        SCOPED_TRACE(testing::Message() << c.from << " " << c.to << " " << c.edges);
        expectCsrMatches(g, t);
    }
}

// Spill: built in batches and a small working memory, on the device or in host memory, the same arrays.
// Batches of adjacency lists are not limited by a column's 2^31 - 1 rows: the sizes stay 64-bit from counting
// the edges to asking for the arrays, which is as far as this machine goes (over 100 GiB). Here the 1 GiB
// test limit refuses the request, and its message says how much was asked for.
TEST_F(CsrTest, BatchesCountPastAColumnsLimit) {
    const int64_t batch = int64_t{1} << 20;
    const int64_t batches = 2049;
    const int64_t total = batch * batches;
    ASSERT_GT(total, int64_t{std::numeric_limits<int32_t>::max()});
    std::vector<int64_t> src(batch), dst(batch);
    for (int64_t i = 0; i < batch; i++) {
        src[i] = i % 7;
        dst[i] = i % 5;
    }
    auto s = toColumn(src), d = toColumn(dst);
    TopologyBuilder builder(7, 5, total, 1 << 20, gpu::memoryResource());
    for (int64_t b = 0; b < batches; b++) {
        builder.count(s->view(), d->view());
    }
    try {
        builder.finish();
        FAIL() << "the arrays of " << total << " edges fit in the test limit";
    } catch (const std::bad_alloc& e) {
        const std::string message = e.what();
        const auto mib = (total * 8) >> 20;
        EXPECT_NE(message.find("an allocation of " + std::to_string(mib) + " MiB"), std::string::npos) << message;
    }
}

TEST_F(CsrTest, BuiltInBatchesMatchesInOnePiece) {
    std::mt19937_64 rng(7);
    for (const auto [from, to, edges, hubShare] : {std::tuple<int64_t, int64_t, int64_t, int>{1000, 800, 20000, 0},
             {5000, 5000, 60000, 3}, {1, 1, 500, 0}, {300, 300, 0, 0}}) {
        std::vector<int64_t> src(edges), dst(edges), ids(edges);
        for (int64_t i = 0; i < edges; i++) {
            // Hubs bigger than a range, and parallel edges.
            src[i] = hubShare && static_cast<int>(rng() % 10) < hubShare ? 3 : static_cast<int64_t>(rng() % from);
            dst[i] = static_cast<int64_t>(rng() % std::min<int64_t>(to, 50 + i % to));
            ids[i] = i * 3 + 1;
        }
        auto column = [](const std::vector<int64_t>& v) { return toColumn(v); };
        auto s = column(src), d = column(dst), e = column(ids);
        const auto whole = buildTopology(s->view(), d->view(), e->view(), from, to);
        for (const size_t working : {size_t{1} << 16, size_t{1} << 22}) {
            for (const bool onHost : {false, true}) {
                TopologyBuilder builder(from, to, edges * 3 + 1, working, onHost ? gpu::hostResource() : gpu::memoryResource());
                const auto batches = {std::pair<int64_t, int64_t>{0, edges / 3}, {edges / 3, edges}};
                for (const auto& [a, b] : batches) {
                    auto sliceOf = [&](const std::vector<int64_t>& v) {
                        return toColumn(std::vector<int64_t>(v.begin() + a, v.begin() + b));
                    };
                    auto x = sliceOf(src), y = sliceOf(dst);
                    builder.count(x->view(), y->view());
                }
                // Batches of the second pass need not be those of the first.
                for (const auto& [a, b] : {std::pair<int64_t, int64_t>{0, edges / 2}, {edges / 2, edges}}) {
                    auto sliceOf = [&](const std::vector<int64_t>& v) {
                        return toColumn(std::vector<int64_t>(v.begin() + a, v.begin() + b));
                    };
                    auto x = sliceOf(src), y = sliceOf(dst), z = sliceOf(ids);
                    builder.place(x->view(), y->view(), z->view());
                }
                auto built = builder.finish();
                EXPECT_EQ(gpu::isHostMemory(built.forward.indices().data()), onHost && edges > 0);
                for (const auto dir : {Direction::FORWARD, Direction::BACKWARD}) {
                    const auto got = toHost(built.get(dir));
                    const auto want = toHost(whole.get(dir));
                    EXPECT_EQ(got.offsets, want.offsets);
                    EXPECT_EQ(got.indices, want.indices);
                    EXPECT_EQ(got.edgeIds, want.edgeIds);
                }
            }
        }
    }
    TopologyBuilder bad(3, 3, 10, 1 << 20, gpu::memoryResource());
    auto x = toColumn(std::vector<int64_t>{0, 7});
    auto y = toColumn(std::vector<int64_t>{1, 1});
    bad.count(x->view(), y->view());
    EXPECT_THROW(bad.finish(), RuntimeException);
}

TEST_F(CsrTest, SymmetricSimple) {
    // 0->1 twice, 1->0, 1->1 self-loop, 2->3, 3 has nothing else, 4 isolated.
    HostGraph g;
    g.numFrom = g.numTo = 5;
    g.edges = {{0, 1, 5}, {0, 1, 2}, {1, 0, 7}, {1, 1, 3}, {2, 3, 9}};
    auto t = deviceTopology(g);
    auto sym = buildSymmetricSimple(t.forward.view(), t.backward.view());
    auto h = toHost(sym);
    EXPECT_EQ(h.offsets, (std::vector<int64_t>{0, 1, 2, 3, 4, 4}));
    EXPECT_EQ(h.indices, (std::vector<int64_t>{1, 0, 3, 2}));
    // Smallest id among the merged parallel edges in both directions.
    EXPECT_EQ(h.edgeIds, (std::vector<int64_t>{2, 2, 9, 9}));
    auto withLoops = toHost(buildSymmetricSimple(t.forward.view(), t.backward.view(), true));
    EXPECT_EQ(withLoops.offsets, (std::vector<int64_t>{0, 1, 3, 4, 5, 5}));
    EXPECT_EQ(withLoops.indices, (std::vector<int64_t>{1, 0, 1, 3, 2}));
    auto simple = toHost(buildSimple(t.forward.view(), false));
    EXPECT_EQ(simple.offsets, (std::vector<int64_t>{0, 1, 2, 3, 3, 3}));
    EXPECT_EQ(simple.indices, (std::vector<int64_t>{1, 0, 3}));
    EXPECT_EQ(simple.edgeIds, (std::vector<int64_t>{2, 7, 9}));
}

TEST_F(CsrTest, SymmetricSimpleRandom) {
    auto g = randomGraph(3000, 3000, 20000, 77);
    auto t = deviceTopology(g);
    auto h = toHost(buildSymmetricSimple(t.forward.view(), t.backward.view()));
    std::vector<std::set<int64_t>> adj(g.numFrom);
    for (auto& e : g.edges) {
        if (e.src == e.dst) continue;
        adj[e.src].insert(e.dst);
        adj[e.dst].insert(e.src);
    }
    std::vector<int64_t> offsets{0}, indices;
    for (auto& s : adj) {
        indices.insert(indices.end(), s.begin(), s.end());
        offsets.push_back(indices.size());
    }
    EXPECT_EQ(h.offsets, offsets);
    EXPECT_EQ(h.indices, indices);
}

// KERN-B2: a carried topology without the deleted edges, merged with a topology of the appended ones, has the
// arrays of a build from all live edges: parallel edges, self-loops, hubs, more vertices than the base, every
// base edge deleted, nothing appended.
TEST_F(CsrTest, MergeEqualsBuildOfTheLiveEdges) {
    std::mt19937_64 rng(11);
    struct Case {
        int64_t from, to, baseFrom, baseTo, base, added;
        int deletedPercent;
    };
    for (const auto& c : {Case{50, 40, 50, 40, 400, 30, 10}, Case{1000, 1000, 900, 950, 20000, 500, 3},
             Case{300, 7, 300, 7, 5000, 5000, 50}, Case{10, 10, 10, 10, 200, 0, 30}, Case{10, 10, 8, 9, 100, 20, 100},
             Case{5, 5, 5, 5, 0, 10, 0}, Case{2000, 3, 2000, 3, 30000, 1, 0}}) {
        SCOPED_TRACE(testing::Message() << c.from << " " << c.to << " " << c.base << " " << c.added);
        std::vector<int64_t> src, dst, ids;
        std::vector<uint8_t> live;
        auto edge = [&](int64_t numFrom, int64_t numTo) {
            const bool hub = rng() % 8 == 0;
            src.push_back(hub ? 0 : static_cast<int64_t>(rng() % numFrom));
            dst.push_back(rng() % 10 == 0 ? src.back() % numTo : static_cast<int64_t>(rng() % numTo));
            ids.push_back(static_cast<int64_t>(ids.size()));
            live.push_back(static_cast<int>(rng() % 100) >= c.deletedPercent ? 1 : 0);
        };
        for (int64_t i = 0; i < c.base; i++) {
            edge(c.baseFrom, c.baseTo);
        }
        for (int64_t i = 0; i < c.added; i++) {
            edge(c.from, c.to);
            live.back() = 1; // appended rels are live (the delta holds only those)
        }
        auto part = [&](int64_t a, int64_t b, bool onlyLive) {
            std::vector<int64_t> s, d, e;
            for (int64_t i = a; i < b; i++) {
                if (!onlyLive || live[i]) {
                    s.push_back(src[i]);
                    d.push_back(dst[i]);
                    e.push_back(ids[i]);
                }
            }
            return std::tuple{toColumn(s), toColumn(d), toColumn(e)};
        };
        auto [bs, bd, be] = part(0, c.base, false);
        auto [ds, dd, de] = part(c.base, c.base + c.added, false);
        auto [ws, wd, we] = part(0, c.base + c.added, true);
        const auto base = buildTopology(bs->view(), bd->view(), be->view(), c.baseFrom, c.baseTo);
        const auto delta = buildTopology(ds->view(), dd->view(), de->view(), c.from, c.to);
        const auto whole = buildTopology(ws->view(), wd->view(), we->view(), c.from, c.to);
        auto liveColumn = toColumn(std::vector<int8_t>(live.begin(), live.end()));
        MaskView keep;
        keep.values = reinterpret_cast<const uint8_t*>(liveColumn->view().data<int8_t>());
        keep.size = c.base;
        for (const bool filter : {true, false}) {
            if (!filter && c.deletedPercent > 0) {
                continue;
            }
            const auto f = mergeCsr(base.forward.view(), filter ? keep : MaskView{}, delta.forward.view(), c.from, c.to);
            const auto b = mergeCsr(base.backward.view(), filter ? keep : MaskView{}, delta.backward.view(), c.to, c.from);
            EXPECT_EQ(f.numSources(), c.from);
            EXPECT_EQ(b.numSources(), c.to);
            for (const auto& [got, want] : {std::pair<const Csr*, const Csr*>{&f, &whole.forward}, {&b, &whole.backward}}) {
                const auto g = toHost(*got), w = toHost(*want);
                EXPECT_EQ(g.offsets, w.offsets);
                EXPECT_EQ(g.indices, w.indices);
                EXPECT_EQ(g.edgeIds, w.edgeIds);
            }
        }
    }
}
