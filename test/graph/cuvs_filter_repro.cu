// Evidence, not a test (review ownknn #6): what cuVS 26.10's brute-force search returns, called directly (not
// through libcreekdb_cuvs or our wrapper), when a bitset filter passes fewer rows than k. Prints every neighbour
// index and distance. Built with CREEKDB_BUILD_CUVS; run by hand: build/release/test/graph/cuvs_filter_repro
#include <cstdio>
#include <random>
#include <vector>

#include <cuda_runtime_api.h>
#include <cuvs/neighbors/brute_force.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <rmm/device_uvector.hpp>

namespace {

void run(raft::device_resources& handle, int64_t n, int64_t dim, int64_t k, const std::vector<int64_t>& passing,
    cuvs::distance::DistanceType metric, const char* metricName) {
    auto stream = handle.get_stream();
    cudaStream_t s = stream.get();
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    std::vector<float> hostData(n * dim), hostQuery(dim);
    for (auto& x : hostData) x = normal(rng);
    for (auto& x : hostQuery) x = normal(rng);
    std::vector<uint32_t> hostBits((n + 31) / 32, 0);
    for (int64_t r : passing) hostBits[r / 32] |= 1u << (r % 32);
    rmm::device_uvector<float> data(n * dim, stream), query(dim, stream), distances(k, stream);
    rmm::device_uvector<int64_t> neighbors(k, stream);
    rmm::device_uvector<uint32_t> bits(hostBits.size(), stream);
    cudaMemcpyAsync(data.data(), hostData.data(), hostData.size() * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(query.data(), hostQuery.data(), dim * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(bits.data(), hostBits.data(), hostBits.size() * 4, cudaMemcpyHostToDevice, s);
    cuvs::neighbors::brute_force::index_params params;
    params.metric = metric;
    auto index = cuvs::neighbors::brute_force::build(handle, params,
        raft::make_device_matrix_view<const float, int64_t>(data.data(), n, dim));
    auto bitset = cuvs::core::bitset_view<uint32_t, int64_t>(bits.data(), n);
    cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bitset);
    cuvs::neighbors::brute_force::search(handle, cuvs::neighbors::brute_force::search_params{}, index,
        raft::make_device_matrix_view<const float, int64_t>(query.data(), 1, dim),
        raft::make_device_matrix_view<int64_t, int64_t>(neighbors.data(), 1, k),
        raft::make_device_matrix_view<float, int64_t>(distances.data(), 1, k), filter);
    std::vector<int64_t> hn(k);
    std::vector<float> hd(k);
    cudaMemcpyAsync(hn.data(), neighbors.data(), k * 8, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(hd.data(), distances.data(), k * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    std::printf("%s n %lld dim %lld k %lld, passing rows:", metricName, (long long)n, (long long)dim, (long long)k);
    for (int64_t r : passing) std::printf(" %lld", (long long)r);
    std::printf("\n");
    int found = 0;
    for (int64_t j = 0; j < k; j++) {
        bool passes = hn[j] >= 0 && hn[j] < n && ((hostBits[hn[j] / 32] >> (hn[j] % 32)) & 1u);
        found += passes;
        std::printf("  [%lld] index %lld distance %g%s\n", (long long)j, (long long)hn[j], hd[j],
            passes ? "  (passes)" : "");
    }
    std::printf("  -> %d of %zu passing rows returned\n", found, passing.size());
}

} // namespace

int main() {
    raft::device_resources handle;
    using D = cuvs::distance::DistanceType;
    for (auto [metric, name] : {std::pair{D::L2Expanded, "L2Expanded"}, std::pair{D::InnerProduct, "InnerProduct"},
             std::pair{D::CosineExpanded, "CosineExpanded"}}) {
        run(handle, 1000, 16, 10, {3, 100, 517, 800, 999}, metric, name);
        run(handle, 100, 16, 10, {42}, metric, name);
        run(handle, 1000, 16, 1, {3, 100, 517, 800, 999}, metric, name);
    }
    return 0;
}
