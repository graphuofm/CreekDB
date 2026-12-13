#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>

#include "creekdb/exception.h"
#include "graph/vector_index.h"
#include "plugins/loader.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

// LIST<FLOAT32> column; an empty optional is a null row.
std::unique_ptr<cudf::column> vectors(const std::vector<std::optional<std::vector<float>>>& rows) {
    std::vector<int32_t> offsets{0};
    std::vector<float> values;
    std::vector<uint32_t> bits((rows.size() + 31) / 32 + 1, 0);
    int nulls = 0;
    for (size_t i = 0; i < rows.size(); i++) {
        if (rows[i]) {
            values.insert(values.end(), rows[i]->begin(), rows[i]->end());
            bits[i / 32] |= 1u << (i % 32);
        } else {
            nulls++;
        }
        offsets.push_back(int32_t(values.size()));
    }
    // cuDF reads null masks in padded allocation units.
    bits.resize(cudf::bitmask_allocation_size_bytes(int(rows.size())) / 4 + 1, 0);
    auto mask = toDevice(bits);
    rmm::device_buffer maskBuffer(mask.data(), bits.size() * 4, gpu::stream());
    return cudf::make_lists_column(int(rows.size()), toColumn(offsets), toColumn(values), nulls,
        nulls ? std::move(maskBuffer) : rmm::device_buffer{});
}

struct Hit {
    int32_t query;
    int64_t node;
    double distance;
};

std::vector<Hit> hits(const cudf::table& t) {
    auto q = columnToHost<int32_t>(t.view().column(0));
    auto n = columnToHost<int64_t>(t.view().column(1));
    auto d = columnToHost<double>(t.view().column(2));
    std::vector<Hit> out;
    for (size_t i = 0; i < q.size(); i++) out.push_back({q[i], n[i], d[i]});
    return out;
}

void expectHits(const std::vector<Hit>& got, const std::vector<std::pair<int64_t, double>>& want) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); i++) {
        EXPECT_EQ(got[i].node, want[i].first) << i;
        EXPECT_NEAR(got[i].distance, want[i].second, 1e-6) << i;
    }
}

} // namespace

class VectorIndexTest : public GraphTest {};

// Kuzu 0.11.3: 0 [1,0,0], 1 [0,1,0], 2 [1,1,0], 3 [-1,0.5,2], 4 [2,2,2]; query [1,0.5,0], K 3.
TEST_F(VectorIndexTest, MatchesKuzuDistances) {
    auto data = vectors({std::vector<float>{1, 0, 0}, std::vector<float>{0, 1, 0},
        std::vector<float>{1, 1, 0}, std::vector<float>{-1, 0.5, 2}, std::vector<float>{2, 2, 2}});
    auto query = vectors({std::vector<float>{1, 0.5, 0}});
    auto search = [&](VectorMetric m, MaskView filter = {}) {
        VectorIndexOptions o;
        o.metric = m;
        auto index = VectorIndex::build(data->view(), o);
        EXPECT_TRUE(index.exact());
        EXPECT_EQ(index.size(), 5);
        EXPECT_EQ(index.dimension(), 3);
        return hits(*index.search(query->view(), 3, filter));
    };
    expectHits(search(VectorMetric::COSINE), {{2, 0.051317}, {0, 0.105573}, {4, 0.225403}});
    expectHits(search(VectorMetric::L2), {{0, 0.5}, {2, 0.5}, {1, 1.118034}});
    expectHits(search(VectorMetric::L2SQ), {{0, 0.25}, {2, 0.25}, {1, 1.25}});
    expectHits(search(VectorMetric::DOT_PRODUCT), {{3, -0.75}, {1, 0.5}, {0, 1.0}});
    // Projected graph without node 2 (XT-33).
    std::vector<uint8_t> keep{1, 1, 0, 1, 1};
    auto mask = toDevice(keep);
    expectHits(search(VectorMetric::COSINE, MaskView{mask.data(), nullptr, 5}),
        {{0, 0.105573}, {4, 0.225403}, {1, 0.552786}});
    // XT-31 row-wise functions.
    auto a = vectors({std::vector<float>{1, 0.5, 0}, std::nullopt, std::vector<float>{1, 2}});
    auto b = vectors({std::vector<float>{1, 1, 0}, std::vector<float>{1, 1, 0},
        std::vector<float>{1, 2, 3}});
    auto cos = rowDistance(a->view(), b->view(), VectorMetric::COSINE);
    EXPECT_NEAR(columnToHost<double>(cos->view())[0], 0.948683, 1e-6);
    EXPECT_EQ(cos->null_count(), 2);
    EXPECT_NEAR(columnToHost<double>(rowDistance(a->view(), b->view(), VectorMetric::L2)->view())[0],
        0.5, 1e-12);
    EXPECT_NEAR(
        columnToHost<double>(rowDistance(a->view(), b->view(), VectorMetric::L2SQ)->view())[0],
        0.25, 1e-12);
    EXPECT_NEAR(columnToHost<double>(
                    rowDistance(a->view(), b->view(), VectorMetric::DOT_PRODUCT)->view())[0],
        1.5, 1e-12);
}

TEST_F(VectorIndexTest, BatchedQueriesNullsAndInternalIds) {
    // Node 1 has no embedding; query rows: valid, null (no answer rows), valid.
    auto data = vectors({std::vector<float>{0, 0}, std::nullopt, std::vector<float>{3, 0},
        std::vector<float>{0, 4}});
    auto index = VectorIndex::build(data->view(), {VectorMetric::L2});
    EXPECT_EQ(index.size(), 3);
    auto queries = vectors({std::vector<float>{0, 1}, std::nullopt, std::vector<float>{3, 1}});
    auto h = hits(*index.search(queries->view(), 2, {}, 7));
    ASSERT_EQ(h.size(), 4u);
    EXPECT_EQ(h[0].query, 0);
    EXPECT_EQ(h[0].node, makeInternalId(7, 0));
    EXPECT_NEAR(h[0].distance, 1.0, 1e-12);
    EXPECT_EQ(h[1].node, makeInternalId(7, 3));
    EXPECT_EQ(h[2].query, 2);
    EXPECT_EQ(h[2].node, makeInternalId(7, 2));
    // K larger than the table.
    EXPECT_EQ(index.search(queries->view(), 10)->num_rows(), 6);
}

// Review M1 (REVIEW_2026-11-10_exec): a query vector of another length than the index is an error
// that says so, not a query that silently gets no rows.
TEST_F(VectorIndexTest, QueryOfAnotherDimensionIsAnError) {
    auto data = vectors({std::vector<float>{0, 0}, std::vector<float>{3, 0}});
    auto index = VectorIndex::build(data->view(), {VectorMetric::L2});
    auto queries = vectors({std::vector<float>{0, 1}, std::nullopt, std::vector<float>{1, 1, 1}});
    try {
        index.search(queries->view(), 1);
        FAIL() << "a 3-element query against a 2-dimensional index was accepted";
    } catch (const RuntimeException& e) {
        EXPECT_NE(std::string(e.what()).find("3 elements"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("index has 2"), std::string::npos) << e.what();
    }
}

// CAGRA (approximate) vs brute force: recall@10 on random data, with and without a filter.
TEST_F(VectorIndexTest, CagraRecall) {
    if (!plugins::available("cuvs")) GTEST_SKIP() << "no cuVS plug-in: every index is exact";
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    int n = 6000, numQueries = 64;
    for (int dim : {16, 13}) { // aligned rows, and rows CAGRA has to pad
    std::vector<std::optional<std::vector<float>>> rows(n), qrows(numQueries);
    for (auto& r : rows) {
        r.emplace(dim);
        for (auto& x : *r) x = normal(rng);
    }
    for (auto& r : qrows) {
        r.emplace(dim);
        for (auto& x : *r) x = normal(rng);
    }
    auto data = vectors(rows);
    auto queries = vectors(qrows);
    std::vector<uint8_t> keep(n);
    for (auto& x : keep) x = rng() % 3 != 0;
    auto mask = toDevice(keep);
    for (auto metric : {VectorMetric::L2, VectorMetric::COSINE, VectorMetric::DOT_PRODUCT}) {
        for (bool filtered : {false, true}) {
            MaskView filter = filtered ? MaskView{mask.data(), nullptr, n} : MaskView{};
            VectorIndexOptions exactOptions{metric};
            auto exact = VectorIndex::build(data->view(), exactOptions);
            VectorIndexOptions approxOptions{metric};
            approxOptions.exactThreshold = 1000;
            auto approx = VectorIndex::build(data->view(), approxOptions);
            ASSERT_FALSE(approx.exact());
            auto truth = hits(*exact.search(queries->view(), 10, filter));
            auto found = hits(*approx.search(queries->view(), 10, filter, -1, 128));
            std::set<std::pair<int32_t, int64_t>> t;
            for (auto& h : truth) t.insert({h.query, h.node});
            int64_t good = 0;
            for (auto& h : found) {
                good += t.count({h.query, h.node});
                if (filtered) EXPECT_TRUE(keep[h.node]);
            }
            SCOPED_TRACE(testing::Message() << int(metric) << " filtered " << filtered << " dim "
                                            << dim);
            EXPECT_EQ(truth.size(), size_t(numQueries * 10));
            EXPECT_GE(double(good) / truth.size(), 0.9);
        }
    }
    }
}

// ownknn: a filter that passes fewer rows than K returns every row that passes. cuVS 26.10's brute force, which
// exact search used before, returned fewer of them (often none) when K was larger than the rows passing: called
// directly (test/graph/cuvs_filter_repro.cu), 5 rows passing out of 1000 and k 10 gave ten times index 0 at
// distance 0 for L2Expanded and CosineExpanded and 3 of the 5 for InnerProduct; the slots past them hold index 0
// (a real row that fails the filter, which the search drops).
TEST_F(VectorIndexTest, SparseFilterReturnsEveryPassingRow) {
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    const int n = 1000;
    std::vector<std::optional<std::vector<float>>> rows(n);
    for (auto& r : rows) {
        r.emplace(16);
        for (auto& x : *r) x = normal(rng);
    }
    auto data = vectors(rows);
    auto query = vectors({rows[3]});
    std::vector<uint8_t> keep(n, 0);
    for (int i : {3, 100, 517, 800, 999}) keep[i] = 1;
    auto mask = toDevice(keep);
    for (auto metric : {VectorMetric::L2, VectorMetric::COSINE, VectorMetric::DOT_PRODUCT}) {
        auto index = VectorIndex::build(data->view(), VectorIndexOptions{metric});
        auto h = hits(*index.search(query->view(), 10, MaskView{mask.data(), nullptr, n}));
        std::set<int64_t> got;
        for (auto& x : h) got.insert(x.node);
        EXPECT_EQ(got, (std::set<int64_t>{3, 100, 517, 800, 999})) << int(metric);
        if (metric != VectorMetric::DOT_PRODUCT) {
            ASSERT_FALSE(h.empty());
            EXPECT_EQ(h[0].node, 3); // the query is row 3
        }
    }
}

// Review ownknn #1: near neighbours of large vectors (L2 in float as |q|^2 + |x|^2 - 2 q.x made every key 0 here
// and returned node 0 at distance 1).
TEST_F(VectorIndexTest, L2NearNeighboursOfLargeVectors) {
    auto data = vectors({std::vector<float>{10000, 0}, std::vector<float>{10000.25f, 0},
        std::vector<float>{10000.5f, 0}, std::vector<float>{10000.75f, 0}, std::vector<float>{10001, 0}});
    auto query = vectors({std::vector<float>{10001, 0}});
    for (auto metric : {VectorMetric::L2, VectorMetric::L2SQ}) {
        auto index = VectorIndex::build(data->view(), VectorIndexOptions{metric});
        expectHits(hits(*index.search(query->view(), 1)), {{4, 0.0}});
    }
}

// Review ownknn #4: a NaN distance ranks last (the merge sort's comparator was no strict weak order with it).
TEST_F(VectorIndexTest, NaNDistanceRanksLast) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto data = vectors({std::vector<float>{1, 1}, std::vector<float>{nan, 1}, std::vector<float>{2, 2}});
    auto query = vectors({std::vector<float>{0, 0}});
    auto index = VectorIndex::build(data->view(), VectorIndexOptions{VectorMetric::L2});
    auto h = hits(*index.search(query->view(), 3));
    ASSERT_EQ(h.size(), 3u);
    EXPECT_EQ(h[0].node, 0);
    EXPECT_NEAR(h[0].distance, std::sqrt(2.0), 1e-12);
    EXPECT_EQ(h[1].node, 2);
    EXPECT_NEAR(h[1].distance, std::sqrt(8.0), 1e-12);
    EXPECT_EQ(h[2].node, 1);
    EXPECT_TRUE(std::isnan(h[2].distance));
}

// Review ownknn #2: a query gets the same rows and distances alone and in batches of 5 and 20 (different tile
// shapes). Every row is a permutation of the same values, so against a constant query only float rounding
// orders them.
TEST_F(VectorIndexTest, SameAnswerAloneOrInABatch) {
    std::mt19937 rng(23);
    std::normal_distribution<float> normal;
    const int n = 3000, dim = 64;
    std::vector<float> values(dim);
    for (auto& v : values) v = normal(rng);
    std::vector<std::optional<std::vector<float>>> rows(n);
    for (auto& r : rows) {
        std::shuffle(values.begin(), values.end(), rng);
        r = values;
    }
    auto data = vectors(rows);
    const std::vector<float> probe(dim, 0.37f);
    for (auto metric : {VectorMetric::L2, VectorMetric::COSINE, VectorMetric::DOT_PRODUCT}) {
        auto index = VectorIndex::build(data->view(), VectorIndexOptions{metric});
        auto alone = hits(*index.search(vectors({probe})->view(), 10));
        ASSERT_EQ(alone.size(), 10u);
        for (int batch : {5, 20}) {
            std::vector<std::optional<std::vector<float>>> qs;
            for (int i = 0; i < batch; i++) {
                if (i == batch - 1) {
                    qs.push_back(probe);
                } else {
                    std::vector<float> other(dim);
                    for (auto& x : other) x = normal(rng);
                    qs.push_back(other);
                }
            }
            std::vector<Hit> mine;
            for (auto& x : hits(*index.search(vectors(qs)->view(), 10)))
                if (x.query == batch - 1) mine.push_back(x);
            ASSERT_EQ(mine.size(), alone.size()) << int(metric) << " batch " << batch;
            for (size_t i = 0; i < mine.size(); i++) {
                EXPECT_EQ(mine[i].node, alone[i].node) << int(metric) << " batch " << batch << " rank " << i;
                EXPECT_EQ(mine[i].distance, alone[i].distance) << int(metric) << " batch " << batch << " rank " << i;
            }
        }
    }
}
