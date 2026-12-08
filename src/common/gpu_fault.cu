#include "common/gpu.h"

namespace creekdb::gpu {

namespace {
__global__ void illegalAccessKernel(int* p) {
    *p = 1;
}
} // namespace

void injectIllegalAccess() {
    illegalAccessKernel<<<1, 1, 0, stream().get()>>>(nullptr);
    cudaGetLastError();
}

} // namespace creekdb::gpu
