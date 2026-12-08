#include <unistd.h>

#include <filesystem>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "storage/page_file.h"

using namespace creekdb::storage;

namespace {
std::string tempPath(const char* name) {
    return (std::filesystem::temp_directory_path() /
            (std::string("creekdb_pages_") + name + "_" + std::to_string(::getpid())))
        .string();
}
} // namespace

TEST(PageFileTest, FreeSpaceMapMergesAndBestFit) {
    FreeSpaceMap map;
    map.add({10, 5});
    map.add({20, 2});
    map.add({15, 5}); // merges with both neighbours
    ASSERT_EQ(map.ranges().size(), 1u);
    EXPECT_EQ(map.ranges()[0].start, 10u);
    EXPECT_EQ(map.ranges()[0].count, 12u);
    map.add({100, 1});
    auto one = map.take(1);
    ASSERT_TRUE(one.has_value());
    EXPECT_EQ(one->start, 100u); // the smallest range that fits
    auto four = map.take(4);
    EXPECT_EQ(four->start, 10u);
    EXPECT_EQ(map.numPages(), 8u);
    EXPECT_FALSE(map.take(9).has_value());
    EXPECT_THROW(map.add({15, 1}), creekdb::InternalException); // already free
}

TEST(PageFileTest, OptimisticAllocatorCommitAndRollback) {
    auto path = tempPath("alloc");
    std::filesystem::remove(path);
    {
        PageFile file(path, false);
        {
            OptimisticAllocator a(file);
            auto r = a.allocate(8);
            EXPECT_EQ(r.start, 0u);
            EXPECT_EQ(file.numPages(), 8u);
            a.rollback();
        }
        EXPECT_EQ(file.freeSpace().numPages(), 8u); // given back
        {
            OptimisticAllocator a(file);
            auto r = a.allocate(8); // reuses them
            EXPECT_EQ(r.start, 0u);
            EXPECT_EQ(file.numPages(), 8u);
            a.free({0, 2});
            // Frees wait for commit: the state before this unit still uses those pages.
            EXPECT_EQ(file.freeSpace().numPages(), 0u);
            EXPECT_EQ(a.afterCommit().numPages(), 2u);
            a.commit();
        }
        EXPECT_EQ(file.freeSpace().numPages(), 2u);
    }
    std::filesystem::remove(path);
}

// Fragmented free space: the array spans many runs, the directory several pages; any range reads
// back, and pages() lists every page exactly once.
TEST(PageFileTest, DiskArrayAcrossFragmentedPages) {
    auto path = tempPath("array");
    std::filesystem::remove(path);
    {
        PageFile file(path, false);
        uint64_t numRuns = 400; // more runs than one directory page holds
        OptimisticAllocator setup(file);
        auto whole = setup.allocate(2 * numRuns);
        setup.commit();
        for (uint64_t i = 0; i < numRuns; i++) {
            file.freeSpace().add({whole.start + 2 * i, 1}); // every other page is free
        }
        std::vector<int64_t> values(numRuns * PAGE_SIZE / 8 - 7);
        std::iota(values.begin(), values.end(), -1000);
        OptimisticAllocator a(file);
        auto ref = DiskArray::write(a, values.data(), values.size(), 8);
        a.commit();
        std::vector<int64_t> all(values.size());
        DiskArray::read(file, ref, 0, values.size(), all.data());
        EXPECT_EQ(all, values);
        // A piece in the middle crossing page boundaries.
        std::vector<int64_t> piece(1000);
        DiskArray::read(file, ref, 123456 % (values.size() - 1000), 1000, piece.data());
        EXPECT_EQ(piece[0], values[123456 % (values.size() - 1000)]);
        EXPECT_EQ(piece[999], values[123456 % (values.size() - 1000) + 999]);
        uint64_t pages = 0;
        for (auto& r : DiskArray::pages(file, ref)) {
            pages += r.count;
        }
        EXPECT_GE(pages, numRuns + 1);
        EXPECT_EQ(file.freeSpace().numPages(), 0u);
    }
    std::filesystem::remove(path);
}
