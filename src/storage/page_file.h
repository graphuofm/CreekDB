#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "catalog/serializer.h"

// Page-managed storage (ST-02, ST-16): <dir>/pages is a file of 4 KiB pages holding what is not a
// Parquet segment: the persisted primary-key indexes and their string overflow. Pages are never
// overwritten while a manifest that can still become current uses them: a checkpoint allocates
// through an OptimisticAllocator (its pages are free in the previous manifest, so a crash or a
// failure just forgets them), and pages it frees become reusable only with the next checkpoint.
// The free-space map and the page count live in the manifest; FSM_INFO reports the free ranges.
namespace creekdb::storage {

constexpr uint64_t PAGE_SIZE = 4096;
using page_idx_t = uint64_t;
constexpr page_idx_t INVALID_PAGE = UINT64_MAX;

struct PageRange {
    page_idx_t start = 0;
    uint64_t count = 0;
};

// Free page ranges, merged when adjacent. take() is best fit, so large ranges survive small
// allocations.
class FreeSpaceMap {
public:
    void add(PageRange range);
    // Exactly `count` contiguous pages, if some free range has them.
    std::optional<PageRange> take(uint64_t count);
    // The largest free range, cut to at most `count` pages (for allocations that may be split).
    std::optional<PageRange> takeUpTo(uint64_t count);
    std::vector<PageRange> ranges() const;
    uint64_t numPages() const { return numPages_; }

    void serialize(catalog::BinaryWriter& writer) const;
    static FreeSpaceMap deserialize(catalog::BinaryReader& reader);

private:
    void insert(PageRange range);
    void erase(std::map<page_idx_t, uint64_t>::iterator it);

    std::map<page_idx_t, uint64_t> byStart_;
    std::set<std::pair<uint64_t, page_idx_t>> bySize_; // (count, start)
    uint64_t numPages_ = 0;
};

class PageFile {
public:
    // Opens or creates the file; `numPages` from the manifest cuts off pages of a checkpoint that
    // did not complete (read-write only).
    PageFile(std::string path, bool readOnly);
    ~PageFile();
    PageFile(const PageFile&) = delete;
    PageFile& operator=(const PageFile&) = delete;

    uint64_t numPages() const { return numPages_; }
    FreeSpaceMap& freeSpace() { return freeSpace_; }
    const FreeSpaceMap& freeSpace() const { return freeSpace_; }
    // The state a manifest recorded.
    void restore(uint64_t numPages, FreeSpaceMap freeSpace);

    PageRange extend(uint64_t count);
    void write(page_idx_t page, uint64_t count, const void* data);
    void read(page_idx_t page, uint64_t count, void* out) const;
    // Bytes at any position (spanning pages).
    void readBytes(uint64_t position, uint64_t bytes, void* out) const;
    void sync();

private:
    std::string path_;
    bool readOnly_;
    int fd_ = -1;
    uint64_t numPages_ = 0;
    FreeSpaceMap freeSpace_;
};

// The allocations of one atomic unit of work (a checkpoint). Allocations come from the free-space
// map, then from the end of the file. rollback() returns them; frees take effect at commit(), as
// the state before the unit still uses those pages until then.
class OptimisticAllocator {
public:
    explicit OptimisticAllocator(PageFile& file) : file_(file) {}
    ~OptimisticAllocator();
    PageFile& file() { return file_; }

    PageRange allocate(uint64_t count);
    // Up to `count` contiguous pages; less only when reusing fragmented free space.
    PageRange allocateUpTo(uint64_t count);
    void free(PageRange range);
    // The free-space map as it will be after commit() (for the manifest).
    FreeSpaceMap afterCommit() const;
    void commit();
    void rollback();

private:
    PageFile& file_;
    std::vector<PageRange> allocated_;
    std::vector<PageRange> freed_;
    bool done_ = false;
};

// A byte array of fixed-size elements on pages (ST-16, the disk array). A directory (a chain of
// pages listing the page runs) makes any element reachable without reading the others, so metadata
// can be read piecemeal; large values such as string overflow may span many pages.
class DiskArray {
public:
    struct Ref {
        page_idx_t root = INVALID_PAGE;
        uint64_t numElements = 0;
        uint32_t elementSize = 0;
        bool empty() const { return root == INVALID_PAGE; }
        void serialize(catalog::BinaryWriter& writer) const;
        static Ref deserialize(catalog::BinaryReader& reader);
    };

    static Ref write(OptimisticAllocator& allocator, const void* data, uint64_t numElements,
        uint32_t elementSize);
    // Elements [first, first + count).
    static void read(const PageFile& file, const Ref& ref, uint64_t first, uint64_t count, void* out);
    // Every page of the array, directory included.
    static std::vector<PageRange> pages(const PageFile& file, const Ref& ref);
};

} // namespace creekdb::storage
