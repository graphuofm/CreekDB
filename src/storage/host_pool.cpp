#include "storage/host_pool.h"

#include <sys/mman.h>

#include <cuda_runtime_api.h>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

HostPool::HostPool() {
    // Address space only. Halved until the system grants it (strict overcommit settings).
    for (uint64_t bytes = uint64_t{1} << 42; bytes >= uint64_t{1} << 30; bytes >>= 1) {
        auto p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p != MAP_FAILED) {
            base_ = static_cast<uint8_t*>(p);
            numPages_ = bytes / PAGE_SIZE;
            break;
        }
    }
    if (!base_) {
        throw StorageException("Cannot reserve address space for the host buffer pool.");
    }
}

HostPool::~HostPool() {
    ::munmap(base_, numPages_ * PAGE_SIZE);
}

HostPool::Extent HostPool::allocate(uint64_t bytes) {
    auto pages = std::max<uint64_t>(1, (bytes + PAGE_SIZE - 1) / PAGE_SIZE);
    std::lock_guard lock(mutex_);
    Extent extent;
    extent.numPages = pages;
    if (auto range = free_.take(pages)) {
        extent.startPage = range->start;
    } else {
        if (nextPage_ + pages > numPages_) {
            throw StorageException("The host buffer pool ran out of address space.");
        }
        extent.startPage = nextPage_;
        nextPage_ += pages;
    }
    residentPages_ += pages;
    return extent;
}

void HostPool::release(Extent& extent) {
    if (extent.numPages == 0) {
        return;
    }
    if (extent.mapped) {
        cudaHostUnregister(address(extent));
        extent.mapped = false;
    }
    ::madvise(address(extent), extent.numPages * PAGE_SIZE, MADV_DONTNEED);
    std::lock_guard lock(mutex_);
    free_.add({extent.startPage, extent.numPages});
    residentPages_ -= extent.numPages;
    extent.numPages = 0;
}

void* HostPool::mapForDevice(Extent& extent) {
    if (!extent.mapped) {
        GG_CUDA_CHECK(cudaHostRegister(address(extent), extent.numPages * PAGE_SIZE,
            cudaHostRegisterMapped));
        extent.mapped = true;
    }
    void* device = nullptr;
    GG_CUDA_CHECK(cudaHostGetDevicePointer(&device, address(extent), 0));
    return device;
}

uint64_t HostPool::residentBytes() const {
    std::lock_guard lock(mutex_);
    return residentPages_ * PAGE_SIZE;
}

} // namespace creekdb::storage
