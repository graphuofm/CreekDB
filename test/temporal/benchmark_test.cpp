// Throughput of the temporal GPU operators (disabled by default; run with
//   temporal_gpu_test --gtest_also_run_disabled_tests --gtest_filter='TemporalBenchmark*').
// Numbers depend on what else runs on the shared GPU.
#include <chrono>
#include <random>

#include <cudf/column/column.hpp>

#include "gpu_test_util.h"
#include "temporal/table_functions.h"
#include "temporal/valid_time.h"
#include "temporal/period_functions.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;

namespace {

class TemporalBenchmark : public ::testing::Test {
protected:
    void SetUp() override { gpu::initialize(0, uint64_t{2} << 30); }
};

double seconds(std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
}

struct Graph {
    TemporalGraph g;
    int32_t n;
    int64_t m;
};

Graph randomUniformGraph(int32_t n, int64_t m, int64_t span, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int32_t> src(m), dst(m);
    std::vector<int64_t> ts(m);
    for (int64_t i = 0; i < m; ++i) {
        src[i] = static_cast<int32_t>(rng() % n);
        dst[i] = static_cast<int32_t>(rng() % n);
        ts[i] = static_cast<int64_t>(rng() % span);
    }
    auto a = toDevice(src), b = toDevice(dst);
    auto c = toDevice(ts);
    auto t0 = std::chrono::steady_clock::now();
    Graph g{buildTemporalGraph(TemporalEdgeListView{a.data(), b.data(), c.data(), nullptr, nullptr, m}, n), n, m};
    gpu::stream().sync();
    std::cout << "T-CSR build, both directions, " << m << " edges: " << seconds(t0) * 1e3 << " ms ("
              << g.g.deviceBytes() / (1 << 20) << " MiB resident)\n";
    return g;
}

} // namespace

TEST_F(TemporalBenchmark, DISABLED_BatchedQueries) {
    constexpr int32_t N = 100'000;
    constexpr int64_t M = 2'000'000;
    constexpr int64_t SPAN = 1'000'000;
    auto g = randomUniformGraph(N, M, SPAN, 1);

    // "Time is the batch axis" (QY-07 / TQ-10): one vertex, 8760 start times, DEADLINE h + window.
    std::vector<int64_t> times;
    for (int h = 0; h < 8760; ++h) {
        times.push_back(static_cast<int64_t>(h) * (SPAN / 8760));
    }
    const int64_t window = 20'000;
    tReachSeries(g.g, 7, {0}, window); // warm-up
    auto t0 = std::chrono::steady_clock::now();
    auto batch = tReachSeries(g.g, 7, times, window);
    gpu::stream().sync();
    const double tb = seconds(t0);
    t0 = std::chrono::steady_clock::now();
    constexpr int SINGLES = 100;
    for (int h = 0; h < SINGLES; ++h) {
        tReachSeries(g.g, 7, {times[h * 87]}, window);
    }
    gpu::stream().sync();
    const double ts = seconds(t0) / SINGLES;
    std::cout << "T_REACH_SERIES 8760 times: batch " << tb * 1e3 << " ms, one by one ~"
              << ts * 8760 * 1e3 << " ms (" << ts * 1e3 << " ms per query), speedup "
              << ts * 8760 / tb << "x; " << batch.table->num_rows() << " result rows, "
              << batch.stats.iterations << " rounds\n";

    // QY-01 k-hop from 10^4 random seeds.
    std::mt19937_64 rng(2);
    SeedTable s;
    for (int q = 0; q < 10'000; ++q) {
        s.add(static_cast<int32_t>(rng() % N), static_cast<int64_t>(rng() % SPAN));
    }
    s.setParamAll("deadline", SPAN);
    auto ds = uploadSeeds(s, N);
    for (int k : {2, 3}) {
        t0 = std::chrono::steady_clock::now();
        auto r = tKHop(g.g, ds, k, PathOptions{TimeRule::FWD});
        gpu::stream().sync();
        std::cout << "T_KHOP k=" << k << ", 10^4 seeds: " << seconds(t0) * 1e3 << " ms, "
                  << r.table->num_rows() << " rows\n";
    }
    // Earliest arrival (fix) with a deadline, 10^3 seeds.
    SeedTable s2;
    for (int q = 0; q < 1000; ++q) {
        s2.add(static_cast<int32_t>(rng() % N), static_cast<int64_t>(rng() % (SPAN / 2)));
    }
    std::vector<int64_t> dl;
    for (auto t : s2.tau) {
        dl.push_back(t + 50'000);
    }
    s2.setParam("deadline", dl);
    auto ds2 = uploadSeeds(s2, N);
    t0 = std::chrono::steady_clock::now();
    auto reach = tReach(g.g, ds2, PathOptions{TimeRule::DEADLINE});
    gpu::stream().sync();
    std::cout << "T_REACH DEADLINE (+50000), 10^3 seeds: " << seconds(t0) * 1e3 << " ms, "
              << reach.table->num_rows() << " rows, " << reach.stats.iterations << " rounds\n";
}

TEST_F(TemporalBenchmark, DISABLED_SnapshotJoin) {
    // 10^6 versions, 8760 snapshot times: every snapshot in one pass.
    constexpr int64_t N = 1'000'000;
    std::mt19937_64 rng(3);
    std::vector<int64_t> s(N), e(N), times;
    for (int64_t i = 0; i < N; ++i) {
        s[i] = static_cast<int64_t>(rng() % 1'000'000);
        e[i] = s[i] + 1 + static_cast<int64_t>(rng() % 2'000);
    }
    for (int h = 0; h < 8760; ++h) {
        times.push_back(static_cast<int64_t>(h) * 114);
    }
    auto ds = toDevice(s), de = toDevice(e), dt = toDevice(times);
    cudf::column_view sv(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, N, ds.data(), nullptr, 0);
    cudf::column_view ev(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, N, de.data(), nullptr, 0);
    cudf::column_view tv(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, 8760, dt.data(), nullptr, 0);
    auto p = makePeriods(sv, ev);
    snapshotJoin(p->view(), tv); // warm-up
    auto t0 = std::chrono::steady_clock::now();
    auto j = snapshotJoin(p->view(), tv);
    gpu::stream().sync();
    const double batch = seconds(t0);
    t0 = std::chrono::steady_clock::now();
    for (int h = 0; h < 100; ++h) {
        validAt(p->view(), times[h * 87]);
    }
    gpu::stream().sync();
    const double single = seconds(t0) / 100;
    std::cout << "snapshot join 10^6 versions x 8760 times: " << batch * 1e3 << " ms, "
              << j->num_rows() << " (q, row) pairs; one validAt per time ~" << single * 8760 * 1e3
              << " ms in total\n";
    auto t1 = std::chrono::steady_clock::now();
    auto sc = sequencedCount(p->view(), cudf::column_view{}, {0, 1'002'000});
    gpu::stream().sync();
    std::cout << "sequenced count (sweep line) over 10^6 periods: " << seconds(t1) * 1e3 << " ms, "
              << sc->num_rows() << " steps\n";
}
