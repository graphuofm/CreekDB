#include "common/cuda_driver.h"

#include <dlfcn.h>

#include <string>

#include "creekdb/exception.h"

namespace creekdb::gpu {

namespace {

// cuda.h renames versioned entry points with macros (cuCtxCreate is cuCtxCreate_v2); the extra
// level of stringizing looks the macro up.
#define CREEKDB_NAME_OF(x) #x
#define CREEKDB_SYMBOL_OF(x) CREEKDB_NAME_OF(x)

template<typename F>
void load(void* library, F& function, const char* name) {
    function = reinterpret_cast<F>(dlsym(library, name));
    if (function == nullptr) {
        throw RuntimeException(std::string("The NVIDIA driver (libcuda.so.1) has no ") + name +
                               ": it is too old for CUDA 12.");
    }
}

DriverApi loadDriver() {
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (library == nullptr) {
        throw RuntimeException("Cannot load the NVIDIA driver library libcuda.so.1.");
    }
    DriverApi api;
    load(library, api.ctxGetCurrent, CREEKDB_SYMBOL_OF(cuCtxGetCurrent));
    load(library, api.ctxSetCurrent, CREEKDB_SYMBOL_OF(cuCtxSetCurrent));
    load(library, api.devicePrimaryCtxRetain, CREEKDB_SYMBOL_OF(cuDevicePrimaryCtxRetain));
    load(library, api.moduleLoadData, CREEKDB_SYMBOL_OF(cuModuleLoadData));
    load(library, api.moduleGetFunction, CREEKDB_SYMBOL_OF(cuModuleGetFunction));
    load(library, api.getErrorString, CREEKDB_SYMBOL_OF(cuGetErrorString));
    load(library, api.launchKernel, CREEKDB_SYMBOL_OF(cuLaunchKernel));
    return api;
}

} // namespace

const DriverApi& driver() {
    static const DriverApi api = loadDriver();
    return api;
}

} // namespace creekdb::gpu
