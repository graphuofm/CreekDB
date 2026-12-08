#include <gtest/gtest.h>
#include <unistd.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/device_uvector.hpp>

#include "common/gpu.h"

using namespace creekdb;

// The toolchain works end to end: RMM pool with a limit, a cuDF call, data back on the host.
TEST(GpuTest, InitializeAndSortWithCudf) {
    gpu::initialize(0, uint64_t{1} << 30);
    EXPECT_EQ(gpu::memoryLimit(), uint64_t{1} << 30);
    std::vector<int64_t> host{5, -1, 3, 9, 0};
    rmm::device_uvector<int64_t> values(host.size(), gpu::stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemcpyAsync(values.data(), host.data(), host.size() * sizeof(int64_t),
        cudaMemcpyHostToDevice, gpu::stream().get()));
    auto column = std::make_unique<cudf::column>(std::move(values), rmm::device_buffer{}, 0);
    EXPECT_GT(gpu::memoryUsed(), 0u);
    auto sorted = cudf::sort(cudf::table_view({column->view()}));
    std::vector<int64_t> out(host.size());
    GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), sorted->view().column(0).data<int64_t>(),
        out.size() * sizeof(int64_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    EXPECT_EQ(out, (std::vector<int64_t>{-1, 0, 3, 5, 9}));
}

// Reads NVML only: no fault is needed, and the answer on a machine without NVML or neighbours is empty. The real path
// is covered by TsGpu.PoisonedContextKeepsDataG06.
TEST(GpuTest, NeighboursNeverNameThisProcess) {
    gpu::initialize(0, 1 << 30);
    const auto text = gpu::gpuNeighbours();
    EXPECT_EQ(text.find(" " + std::to_string(getpid()) + " "), std::string::npos) << text;
    if (!text.empty()) {
        EXPECT_NE(text.find("GPU"), std::string::npos) << text;
    }
}
