#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>

#include "graph/expand.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

struct Out {
    int32_t row;
    int64_t neighbor, edge;
    bool forward;
    bool operator==(const Out& o) const {
        return row == o.row && neighbor == o.neighbor && edge == o.edge && forward == o.forward;
    }
};

std::vector<Out> toOut(const ExpandResult& r) {
    auto rows = columnToHost<int32_t>(r.row->view());
    auto nbrs = columnToHost<int64_t>(r.neighbor->view());
    auto edges = columnToHost<int64_t>(r.edge->view());
    std::vector<uint8_t> fwd;
    if (r.forward) fwd = columnToHost<uint8_t>(r.forward->view());
    std::vector<Out> out;
    for (size_t i = 0; i < rows.size(); i++) {
        out.push_back({rows[i], nbrs[i], edges[i], fwd.empty() ? true : fwd[i] != 0});
    }
    return out;
}

// Host reference in the documented order: per row, forward neighbors sorted by (neighbor, input
// order), then backward ones.
std::vector<Out> reference(const HostGraph& g, const std::vector<int64_t>& sources,
    const std::vector<bool>& valid, Direction dir, const std::vector<uint8_t>& edgeMask,
    const std::vector<uint8_t>& nbrMask, bool flags) {
    std::vector<std::tuple<int64_t, int64_t, int64_t>> fwd, bwd;
    for (auto& e : g.edges) {
        fwd.emplace_back(e.src, e.dst, e.id);
        bwd.emplace_back(e.dst, e.src, e.id);
    }
    auto f = hostCsr(g.numFrom, fwd);
    auto b = hostCsr(g.numTo, bwd);
    std::vector<Out> out;
    for (size_t r = 0; r < sources.size(); r++) {
        if (!valid[r]) continue;
        int64_t v = sources[r];
        auto emit = [&](const HostCsr& c, int64_t n, bool isFwd) {
            if (v >= n) return;
            for (int64_t p = c.offsets[v]; p < c.offsets[v + 1]; p++) {
                if (!edgeMask.empty() && !edgeMask[c.edgeIds[p]]) continue;
                if (!nbrMask.empty() && !nbrMask[c.indices[p]]) continue;
                out.push_back({int32_t(r), c.indices[p], c.edgeIds[p], flags ? isFwd : true});
            }
        };
        if (dir != Direction::BACKWARD) emit(f, g.numFrom, true);
        if (dir != Direction::FORWARD) emit(b, g.numTo, false);
    }
    return out;
}

} // namespace

class ExpandTest : public GraphTest {};

TEST_F(ExpandTest, HandMadeAllDirections) {
    HostGraph g;
    g.numFrom = g.numTo = 4;
    g.edges = {{0, 1, 10}, {0, 2, 11}, {2, 0, 12}, {2, 2, 13}, {0, 1, 14}};
    auto t = deviceTopology(g);
    auto src = toColumn(std::vector<int64_t>{2, 0, 3, 2});
    ExpandOptions o;
    o.emitForwardFlag = true;
    auto r = expand(t, src->view(), o);
    std::vector<Out> expected{{0, 0, 12, true}, {0, 2, 13, true}, {1, 1, 10, true},
        {1, 1, 14, true}, {1, 2, 11, true}, {3, 0, 12, true}, {3, 2, 13, true}};
    EXPECT_EQ(toOut(r), expected);
    o.direction = Direction::BOTH;
    r = expand(t, src->view(), o);
    // Self-loop 13 shows up twice from 2 (forward and backward), as Kuzu does.
    expected = {{0, 0, 12, true}, {0, 2, 13, true}, {0, 0, 11, false}, {0, 2, 13, false},
        {1, 1, 10, true}, {1, 1, 14, true}, {1, 2, 11, true}, {1, 2, 12, false},
        {3, 0, 12, true}, {3, 2, 13, true}, {3, 0, 11, false}, {3, 2, 13, false}};
    EXPECT_EQ(toOut(r), expected);
}

TEST_F(ExpandTest, InternalIdsAndTables) {
    // Rel table 9 from node table 1 (3 nodes) to node table 2 (2 nodes).
    HostGraph g;
    g.numFrom = 3;
    g.numTo = 2;
    g.edges = {{0, 1, 0}, {2, 0, 1}, {2, 1, 2}};
    auto t = deviceTopology(g);
    // A row of table 1, a row of table 2, a row of an unrelated table 5.
    auto src = toColumn(
        std::vector<int64_t>{makeInternalId(1, 2), makeInternalId(2, 1), makeInternalId(5, 0)});
    ExpandOptions o;
    o.direction = Direction::BOTH;
    o.fromTable = 1;
    o.toTable = 2;
    o.relTable = 9;
    auto r = toOut(expand(t, src->view(), o));
    std::vector<Out> expected{{0, makeInternalId(2, 0), makeInternalId(9, 1), true},
        {0, makeInternalId(2, 1), makeInternalId(9, 2), true},
        {1, makeInternalId(1, 0), makeInternalId(9, 0), true},
        {1, makeInternalId(1, 2), makeInternalId(9, 2), true}};
    EXPECT_EQ(r, expected);
}

TEST_F(ExpandTest, NullSourcesAndEmpty) {
    HostGraph g;
    g.numFrom = g.numTo = 3;
    g.edges = {{0, 1, 0}, {1, 2, 1}};
    auto t = deviceTopology(g);
    auto src = toColumn(std::vector<int64_t>{0, 1, 0});
    // Null out row 1.
    std::vector<uint32_t> bits{0b101u};
    auto mask = toDevice(bits);
    cudf::column_view nullable(cudf::data_type{cudf::type_id::INT64}, 3,
        src->view().data<int64_t>(), mask.data(), 1);
    auto r = toOut(expand(t, nullable, ExpandOptions{}));
    std::vector<Out> expected{{0, 1, 0, true}, {2, 1, 0, true}};
    EXPECT_EQ(r, expected);
    auto none = toColumn(std::vector<int64_t>{});
    EXPECT_EQ(expand(t, none->view(), ExpandOptions{}).numRows(), 0);
    auto isolated = toColumn(std::vector<int64_t>{2, 2});
    EXPECT_EQ(expand(t, isolated->view(), ExpandOptions{}).numRows(), 0);
}

TEST_F(ExpandTest, RandomVsHostWithMasksAndPieces) {
    std::mt19937 rng(5);
    for (int trial = 0; trial < 6; trial++) {
        int64_t n = trial < 3 ? 50 : 5000;
        int64_t m = trial < 3 ? 400 : 200000;
        auto g = randomGraph(n, n, m, 100 + trial);
        auto t = deviceTopology(g);
        int64_t numRows = trial < 3 ? 30 : 20000;
        std::vector<int64_t> sources(numRows);
        for (auto& s : sources) s = rng() % n;
        std::vector<bool> valid(numRows, true);
        auto src = toColumn(sources);
        std::vector<uint8_t> edgeMask(m), nbrMask(n);
        for (auto& x : edgeMask) x = rng() % 3 != 0;
        for (auto& x : nbrMask) x = rng() % 4 != 0;
        auto em = toColumn(edgeMask);
        auto nm = toColumn(nbrMask);
        // BOOL8 columns.
        cudf::column_view emView(cudf::data_type{cudf::type_id::BOOL8}, m, em->view().head(),
            nullptr, 0);
        cudf::column_view nmView(cudf::data_type{cudf::type_id::BOOL8}, n, nm->view().head(),
            nullptr, 0);
        for (auto dir : {Direction::FORWARD, Direction::BACKWARD, Direction::BOTH}) {
            for (int masked = 0; masked < 2; masked++) {
                ExpandOptions o;
                o.direction = dir;
                o.emitForwardFlag = true;
                if (masked) {
                    o.edgeMask = maskView(emView);
                    o.neighborMask = maskView(nmView);
                }
                auto expected = reference(g, sources, valid, dir,
                    masked ? edgeMask : std::vector<uint8_t>{},
                    masked ? nbrMask : std::vector<uint8_t>{}, true);
                SCOPED_TRACE(testing::Message() << trial << " " << int(dir) << " " << masked);
                EXPECT_EQ(toOut(expand(t, src->view(), o)), expected);
                // Piecewise with a small odd piece size gives the same concatenation.
                Expander ex(t, src->view(), o);
                std::vector<Out> pieces;
                int64_t piece = trial < 3 ? 7 : 12345;
                while (!ex.done()) {
                    auto part = toOut(ex.next(piece));
                    pieces.insert(pieces.end(), part.begin(), part.end());
                }
                EXPECT_EQ(pieces, expected);
            }
        }
    }
}

TEST_F(ExpandTest, SkewedHub) {
    // One hub with 300k edges and many leaves; rows mix the hub and leaves.
    HostGraph g;
    g.numFrom = g.numTo = 1000;
    for (int64_t i = 0; i < 300000; i++) g.edges.push_back({0, i % 1000, i});
    for (int64_t v = 1; v < 1000; v++) g.edges.push_back({v, 0, 300000 + v});
    auto t = deviceTopology(g);
    std::vector<int64_t> sources{5, 0, 7, 0, 999};
    auto src = toColumn(sources);
    auto r = toOut(expand(t, src->view(), ExpandOptions{}));
    auto expected = reference(g, sources, std::vector<bool>(5, true), Direction::FORWARD, {}, {},
        false);
    EXPECT_EQ(r.size(), size_t(600003));
    EXPECT_EQ(r, expected);
    Expander ex(t, src->view(), ExpandOptions{});
    auto deg = columnToHost<int64_t>(ex.degrees()->view());
    EXPECT_EQ(deg, (std::vector<int64_t>{1, 300000, 1, 300000, 1}));
}
