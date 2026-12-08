#pragma once

#include <cuda.h>

namespace creekdb::gpu {

// The CUDA driver API (libcuda.so.1, part of the NVIDIA driver), loaded when first needed instead
// of linked: libcreekdb has to load on a machine without the driver, so that opening a database can
// say what is missing (AP-26) instead of the dynamic loader failing before main().
struct DriverApi {
    decltype(&cuCtxGetCurrent) ctxGetCurrent = nullptr;
    decltype(&cuCtxSetCurrent) ctxSetCurrent = nullptr;
    decltype(&cuDevicePrimaryCtxRetain) devicePrimaryCtxRetain = nullptr;
    decltype(&cuModuleLoadData) moduleLoadData = nullptr;
    decltype(&cuModuleGetFunction) moduleGetFunction = nullptr;
    decltype(&cuGetErrorString) getErrorString = nullptr;
    decltype(&cuLaunchKernel) launchKernel = nullptr;
};

// Throws RuntimeException when the driver cannot be loaded.
const DriverApi& driver();

} // namespace creekdb::gpu
