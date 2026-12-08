#include <cugraph/algorithms.hpp>

#include "graph/cugraph_bridge.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

class CugraphBridgeTest : public GraphTest {};

// Our CSR / CSC go straight into libcugraph without a copy.
TEST_F(CugraphBridgeTest, ZeroCopyViewsRunAlgorithms) {
    // Two components {0,1,2} (a directed cycle) and {3,4}; 5 isolated.
    HostGraph g;
    g.numFrom = g.numTo = 6;
    g.edges = {{0, 1, 0}, {1, 2, 1}, {2, 0, 2}, {3, 4, 3}};
    auto t = deviceTopology(g);
    auto handle = makeRaftHandle();
    auto sym = buildSymmetricSimple(t.forward.view(), t.backward.view());
    auto view = toCugraphView(sym.view(), true, false);
    EXPECT_EQ(view.number_of_vertices(), 6);
    EXPECT_EQ(view.compute_number_of_edges(handle), 8);
    // The view points at our arrays.
    EXPECT_EQ(view.local_edge_partition_view().offsets().data(), sym.offsets().data());
    rmm::device_uvector<int64_t> components(6, gpu::stream(), gpu::memoryResource());
    cugraph::weakly_connected_components(handle, view, components.data());
    auto c = toHost(components);
    EXPECT_EQ(c[0], c[1]);
    EXPECT_EQ(c[1], c[2]);
    EXPECT_EQ(c[3], c[4]);
    EXPECT_NE(c[0], c[3]);
    EXPECT_NE(c[5], c[0]);
    EXPECT_NE(c[5], c[3]);

    auto transposed = toCugraphTransposedView(t.backward.view(), false, false);
    EXPECT_EQ(transposed.local_edge_partition_view().indices().data(), t.backward.indices().data());
    auto [ranks, meta] = cugraph::pagerank<int64_t, int64_t, double, double, false>(handle,
        transposed, std::nullopt, std::nullopt, std::nullopt, std::nullopt, 0.85, 1e-10, 500,
        false);
    auto r = toHost(ranks);
    EXPECT_TRUE(meta.converged_);
    EXPECT_NEAR(r[0], r[1], 1e-9);
    EXPECT_NEAR(r[1], r[2], 1e-9);
    EXPECT_GT(r[4], r[3]);
    double sum = 0;
    for (double x : r) sum += x;
    EXPECT_NEAR(sum, 1.0, 1e-6);
}
