#pragma once

#include <cstdint>
#include <mutex>

#include "storage/page_file.h"

// The host tier's memory (ST-14), in the style of vmcache: one large anonymous mapping of 4 KiB
// pages, reserved up front and only backed by physical memory where it is used. An extent is a run
// of contiguous pages; releasing it gives the physical memory back at once (MADV_DONTNEED) and
// keeps the addresses for reuse, so the pool never fragments the C++ heap. Extents can be mapped
// for the GPU, which then reads them in place over the bus (GM-09).
namespace creekdb::storage {

class HostPool {
public:
    struct Extent {
        uint64_t startPage = 0;
        uint64_t numPages = 0;
        bool mapped = false;
    };

    HostPool();
    ~HostPool();
    HostPool(const HostPool&) = delete;
    HostPool& operator=(const HostPool&) = delete;

    Extent allocate(uint64_t bytes);
    void release(Extent& extent);
    uint8_t* address(const Extent& extent) const { return base_ + extent.startPage * PAGE_SIZE; }
    // A pointer the GPU can dereference: registers the extent's pages with CUDA.
    void* mapForDevice(Extent& extent);
    uint64_t residentBytes() const;

private:
    uint8_t* base_ = nullptr;
    uint64_t numPages_ = 0;
    mutable std::mutex mutex_;
    FreeSpaceMap free_;
    uint64_t nextPage_ = 0;
    uint64_t residentPages_ = 0;
};

} // namespace creekdb::storage
