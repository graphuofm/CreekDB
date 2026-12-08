// A dynamic extension for the tests (guide/09 XT-05): it registers the same function twice, once
// as a CUDA kernel and once computed on the host, so that a test can check both give the same
// result. Built as libsample.creekdb_extension.
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>

#include <vector>

#include "common/gpu.h"
#include "common/issue_ledger.h"
#include "expression/function_registry.h"
#include "extension/extension.h"

namespace {

using creekdb::ExecContext;
using creekdb::Operand;
using creekdb::TypeID;

__global__ void squarePlusOne(const int64_t* in, int64_t* out, cudf::size_type n) {
    const auto i = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = in[i] * in[i] + 1;
    }
}

std::unique_ptr<cudf::column> gpuVersion(std::vector<Operand>& args, const ExecContext& ec) {
    const cudf::column_view in = args[0].materialize(ec.numRows);
    auto out = cudf::make_numeric_column(in.type(), in.size(),
                                         cudf::copy_bitmask(in, creekdb::gpu::stream(), creekdb::gpu::memoryResource()),
                                         in.null_count(), creekdb::gpu::stream(), creekdb::gpu::memoryResource());
    if (in.size() > 0) {
        const int threads = 256;
        const int blocks = (in.size() + threads - 1) / threads;
        squarePlusOne<<<blocks, threads, 0, creekdb::gpu::stream().get()>>>(
            in.data<int64_t>(), out->mutable_view().data<int64_t>(), in.size());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    return out;
}

std::unique_ptr<cudf::column> cpuVersion(std::vector<Operand>& args, const ExecContext& ec) {
    creekdb::ledger::cpuFallback("SAMPLE_SQUARE_CPU (test/extension/sample_extension.cu)",
                              "the sample extension's host version, compared with its GPU kernel");
    const cudf::column_view in = args[0].materialize(ec.numRows);
    std::vector<int64_t> host(static_cast<size_t>(in.size()));
    GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), in.data<int64_t>(), host.size() * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost, creekdb::gpu::stream().get()));
    creekdb::gpu::stream().sync();
    for (int64_t& v : host) {
        v = v * v + 1;
    }
    auto out = cudf::make_numeric_column(in.type(), in.size(),
                                         cudf::copy_bitmask(in, creekdb::gpu::stream(), creekdb::gpu::memoryResource()),
                                         in.null_count(), creekdb::gpu::stream(), creekdb::gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemcpyAsync(out->mutable_view().data<int64_t>(), host.data(), host.size() * sizeof(int64_t),
                                  cudaMemcpyHostToDevice, creekdb::gpu::stream().get()));
    creekdb::gpu::stream().sync();
    return out;
}

} // namespace

CREEKDB_EXTENSION_ENTRY {
    creekdb::ScalarFunction gpu;
    gpu.name = "SAMPLE_SQUARE_GPU";
    gpu.params = {TypeID::INT64};
    gpu.result = TypeID::INT64;
    gpu.exec = gpuVersion;
    context.functions().addScalar(gpu);

    creekdb::ScalarFunction cpu = gpu;
    cpu.name = "SAMPLE_SQUARE_CPU";
    cpu.exec = cpuVersion;
    context.functions().addScalar(cpu);
}
