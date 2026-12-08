// The locks of the buffer manager and its chunks.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <thread>
#include <vector>

#include <rmm/device_buffer.hpp>

#include "busy_gpu.h"
#include "common/gpu.h"
#include "storage/buffer_manager.h"
#include "storage/host_accounting.h"
#include "storage/row_versions.h"
#include "storage/temp_files.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

// An allocation that fails while a thread holds one of these locks comes back to it through the memory
// resource's pressure handler. On std::mutex that try_lock is undefined behaviour.
TEST(BufferManagerLocks, TryLockSaysNoToTheHolder) {
    TryLockableMutex mutex;
    EXPECT_TRUE(mutex.try_lock());
    EXPECT_FALSE(mutex.try_lock());
    std::atomic<int> other{-1};
    std::thread([&] { other = mutex.try_lock(); }).join();
    EXPECT_EQ(other.load(), 0);
    mutex.unlock();
    std::thread([&] {
        other = mutex.try_lock();
        mutex.unlock();
    }).join();
    EXPECT_EQ(other.load(), 1);
    std::lock_guard lock(mutex);
    EXPECT_FALSE(mutex.try_lock());
}

// A chunk going away while reserveHost drops its host copy on another thread: the destructor read host_
// without any lock, between the test and the use of it.
TEST(BufferManagerLocks, ChunkGoesWhileItsHostCopyIsDropped) {
    initGpu();
    BufferManager manager("", uint64_t{1} << 30, uint64_t{1} << 30, false);
    std::atomic<bool> done{false};
    std::thread dropper([&] {
        gpu::bindThread();
        while (!done) {
            manager.setHostLimit(0);
            manager.setHostLimit(uint64_t{1} << 30);
        }
    });
    gpu::bindThread();
    for (uint64_t i = 1; i <= 3000; i++) {
        auto chunk = std::make_shared<const ColumnChunk>(manager, i, LogicalType(TypeID::INT64), int64Column({1, 2, 3}));
        chunk->setFile(FileRef{"nowhere" + std::to_string(i)});
        manager.evictChunk(chunk.get());
    }
    done = true;
    dropper.join();
    EXPECT_EQ(manager.stats().hostBytes, 0u);
}

// A record of row versions in its dense form: half of the 2^20 offsets marked.
std::unique_ptr<RowVersions> denseVersions(BufferManager& manager) {
    auto versions = std::make_unique<RowVersions>(1 << 20, &manager);
    std::vector<int64_t> offsets(1 << 19);
    for (size_t i = 0; i < offsets.size(); i++) {
        offsets[i] = static_cast<int64_t>(2 * i);
    }
    versions->mark(int64Column(offsets)->view());
    EXPECT_TRUE(versions->dense());
    return versions;
}

// GM-06: a version array lives until a checkpoint and cannot be evicted, so the cache gives way to it.
TEST(BufferManagerCache, RowVersionsCountAgainstTheCache) {
    initGpu();
    const uint64_t array = uint64_t{4} << 20; // 2^20 rows of 4 bytes
    BufferManager manager("", 2 * array, uint64_t{1} << 30, false);
    std::vector<int64_t> values(1 << 17); // 1 MiB
    std::vector<std::shared_ptr<const ColumnChunk>> chunks;
    for (uint64_t i = 1; i <= 6; i++) {
        chunks.push_back(std::make_shared<const ColumnChunk>(manager, i, LogicalType(TypeID::INT64), int64Column(values)));
    }
    EXPECT_EQ(manager.stats().rowVersionBytes, 0u);
    EXPECT_GT(manager.residentBytes(), array);
    {
        auto versions = denseVersions(manager);
        EXPECT_EQ(manager.stats().rowVersionBytes, array);
        EXPECT_LE(manager.residentBytes(), array);
        // More chunks do not push past what is left.
        chunks.push_back(std::make_shared<const ColumnChunk>(manager, 7, LogicalType(TypeID::INT64), int64Column(values)));
        EXPECT_LE(manager.residentBytes(), array);
        // Every chunk is still readable.
        for (const auto& c : chunks) {
            EXPECT_EQ(c->device()->size(), static_cast<cudf::size_type>(values.size()));
        }
        // More arrays than the limit: the cache keeps nothing it can let go.
        auto second = denseVersions(manager);
        auto third = denseVersions(manager);
        EXPECT_EQ(manager.stats().rowVersionBytes, 3 * array);
        EXPECT_EQ(manager.residentBytes(), 0u);
    }
    EXPECT_EQ(manager.stats().rowVersionBytes, 0u);
}

// Review W1 (2026-11-10): a reader drops its pin while the GPU has not run its kernels yet; another
// thread then evicts the chunk. The free is stream-ordered on the evictor's stream, so that stream must
// first wait for the reads: the dropped pin is a pending read until the GPU gets there, and after the
// eviction the evictor's stream is not idle until the reader's kernels are done.
TEST(BufferManagerCache, EvictionWaitsForTheReadsOfADroppedPin) {
    initGpu();
    gpu::bindThread();
    BufferManager manager("", uint64_t{1} << 30, 0, false); // no host tier: eviction frees the copy outright
    std::vector<int64_t> values(1 << 12);
    auto chunk = std::make_shared<const ColumnChunk>(manager, 1, LogicalType(TypeID::INT64), int64Column(values));
    chunk->setFile(FileRef{"nowhere", "v"}); // in a file: evictable
    gpu::stream().sync();
    EXPECT_EQ(chunk->pendingReads(), 0u);
    keepGpuBusy(400); // the reader's kernels queue behind this
    {
        auto pin = chunk->device();
        EXPECT_EQ(pin->size(), static_cast<cudf::size_type>(values.size()));
    }
    EXPECT_EQ(chunk->pendingReads(), 1u);
    cudaError_t evictorStream = cudaSuccess;
    uint64_t resident = 1;
    std::thread evictor([&] {
        gpu::bindThread();
        manager.evictChunk(chunk.get());
        resident = manager.residentBytes();
        evictorStream = cudaStreamQuery(gpu::stream().get());
        (void)cudaGetLastError();
        gpu::stream().sync();
    });
    evictor.join();
    EXPECT_EQ(resident, 0u);
    EXPECT_EQ(evictorStream, cudaErrorNotReady); // its free waits for the reads
    EXPECT_EQ(chunk->pendingReads(), 0u);
    gpu::stream().sync();
    EXPECT_FALSE(chunk->isResident());
}

// Audit W-2: host memory that kernels read (host overflow, host placements) is freed by whoever drops it, which
// need not be the thread whose kernels read it. The pool for blocks under 1 MiB handed such a block to the next
// allocation at once, while the reader's kernel was still running; unpinning a larger one under a kernel is an
// illegal address. A host free returns only when the work queued on the device is done, on every thread's stream.
TEST(HostOverflow, AFreeOnAnotherThreadWaitsForQueuedKernels) {
    initGpu();
    gpu::bindThread();
    for (const size_t bytes : {size_t{512} << 10, size_t{2} << 20}) { // from the pool; pinned by itself
        auto block = std::make_unique<rmm::device_buffer>(bytes, gpu::stream(), gpu::hostResource());
        ASSERT_TRUE(gpu::isHostMemory(block->data()));
        gpu::stream().sync();
        const auto launched = std::chrono::steady_clock::now();
        keepGpuBusy(300); // stands for the kernel that still reads the block, on this thread's stream
        double freedAfterMs = 0;
        std::thread other([&] {
            gpu::bindThread();
            block.reset(); // by a thread that never used it, with no sync of its own
            freedAfterMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launched).count();
        });
        other.join();
        EXPECT_GE(freedAfterMs, 250) << bytes << " bytes were free for reuse while the reader's kernel ran";
        gpu::stream().sync();
    }
    EXPECT_EQ(gpu::hostOverflowBytes(), 0u);
}

// ---- F-18, D-20, G-14: spill directories and files

namespace {

namespace fs = std::filesystem;

// A temporary directory of the test's own (mkdtemp), standing for the shared one; removed at the end.
struct OwnTempRoot {
    std::string path;
    OwnTempRoot() {
        std::string pattern = (fs::temp_directory_path() / "creekdb-tempfiles-test-XXXXXX").string();
        path = ::mkdtemp(pattern.data()) ? pattern : std::string();
    }
    ~OwnTempRoot() {
        std::error_code ec;
        if (!path.empty()) {
            fs::remove_all(path, ec);
        }
    }
};

// One chunk, in no file, pushed to the host tier and from there to a spill file.
std::shared_ptr<const ColumnChunk> spillOne(BufferManager& manager, uint64_t version) {
    auto chunk = std::make_shared<const ColumnChunk>(manager, version, LogicalType(TypeID::INT64),
        int64Column({1, 2, 3, 4}));
    manager.evictChunk(chunk.get());
    manager.setHostLimit(0);
    manager.setHostLimit(uint64_t{1} << 30);
    return chunk;
}

std::string fileText(const std::string& path) {
    std::ifstream in(path);
    return std::string(std::istreambuf_iterator<char>(in), {});
}

// Last changed two hours ago: old enough for removeStaleDirectories.
void age(const std::string& path) {
    auto past = fs::file_time_type::clock::now() - std::chrono::hours(2);
    fs::last_write_time(path, past);
}

mode_t modeOf(const std::string& path) {
    struct stat st{};
    EXPECT_EQ(::lstat(path.c_str(), &st), 0) << path;
    return st.st_mode & 07777;
}

} // namespace

// Each database spills to a new 0700 directory with an unpredictable name; the files in it are 0600.
// A directory and symlink planted at the old predictable name are not used, and the file the symlink points
// to is not truncated.
TEST(SpillFiles, PrivateDirectoryNotThePredictableName) {
    initGpu();
    gpu::bindThread();
    OwnTempRoot root;
    ASSERT_FALSE(root.path.empty());
    const std::string victim = root.path + "/victim";
    std::ofstream(victim) << "keep";
    const std::string planted = root.path + "/creekdb-spill-" + std::to_string(::getpid()) + "-0";
    ASSERT_EQ(::mkdir(planted.c_str(), 0777), 0);
    for (int v = 1; v <= 2; v++) {
        ASSERT_EQ(::symlink(victim.c_str(), (planted + "/c" + std::to_string(v)).c_str()), 0);
    }
    BufferManager a("", uint64_t{1} << 30, uint64_t{1} << 30, false);
    BufferManager b("", uint64_t{1} << 30, uint64_t{1} << 30, false);
    a.setSpillRoot(root.path);
    b.setSpillRoot(root.path);
    auto ca = spillOne(a, 1);
    auto cb = spillOne(b, 2);
    EXPECT_EQ(a.stats().spills, 1u);
    EXPECT_EQ(b.stats().spills, 1u);
    EXPECT_NE(a.spillDirectory(), b.spillDirectory());
    for (const auto* m : {&a, &b}) {
        EXPECT_NE(m->spillDirectory(), planted);
        EXPECT_EQ(fs::path(m->spillDirectory()).parent_path(), fs::path(root.path));
        EXPECT_EQ(modeOf(m->spillDirectory()), 0700u);
    }
    EXPECT_EQ(modeOf(a.spillDirectory() + "/c1"), 0600u);
    EXPECT_EQ(fileText(victim), "keep");
    EXPECT_TRUE(fs::is_symlink(planted + "/c1"));
    EXPECT_EQ(ca->device()->size(), 4); // read back from the spill file
    // The file primitive itself: neither a symlink nor an existing file is opened.
    errno = 0;
    EXPECT_LT(createPrivateFile(planted + "/c1"), 0);
    EXPECT_EQ(errno, EEXIST);
    EXPECT_LT(createPrivateFile(victim), 0);
    EXPECT_EQ(fileText(victim), "keep");
    // The spill bytes are counted and go with the chunk, and so does the file.
    EXPECT_GT(a.spillDiskBytes(), 0u);
    auto file = a.spillDirectory() + "/c1";
    ca.reset();
    EXPECT_EQ(a.spillDiskBytes(), 0u);
    EXPECT_FALSE(fs::exists(file));
}

// The first spill of a process removes spill directories of this user whose process is gone, and only those.
TEST(SpillFiles, StaleDirectoriesOfDeadProcessesAreRemoved) {
    initGpu();
    gpu::bindThread();
    OwnTempRoot root;
    ASSERT_FALSE(root.path.empty());
    pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        ::_exit(0);
    }
    ASSERT_EQ(::waitpid(child, nullptr, 0), child); // its pid is now free
    const std::string dead = root.path + "/creekdb-spill-" + std::to_string(child) + "-Ab12Cd";
    const std::string deadOld = root.path + "/creekdb-spill-" + std::to_string(child) + "-3"; // the old form
    const std::string live = root.path + "/creekdb-spill-" + std::to_string(::getppid()) + "-Xy34Zw";
    const std::string target = root.path + "/kept";
    const std::string link = root.path + "/creekdb-spill-" + std::to_string(child) + "-link";
    const std::string other = root.path + "/creekdb-upload-" + std::to_string(child) + "-Qq";
    const std::string recent = root.path + "/creekdb-spill-" + std::to_string(child) + "-Rc56Ef"; // changed just now
    for (const auto& d : {dead, deadOld, live, target, other, recent}) {
        ASSERT_TRUE(fs::create_directory(d)) << d;
        std::ofstream(d + "/c7") << "x";
        if (d != recent) {
            age(d);
        }
    }
    ASSERT_EQ(::symlink(target.c_str(), link.c_str()), 0);
    BufferManager manager("", uint64_t{1} << 30, uint64_t{1} << 30, false);
    manager.setSpillRoot(root.path);
    auto chunk = spillOne(manager, 3);
    EXPECT_EQ(manager.stats().spills, 1u);
    EXPECT_FALSE(fs::exists(dead));
    EXPECT_FALSE(fs::exists(deadOld));
    EXPECT_TRUE(fs::exists(live + "/c7")); // its process runs
    EXPECT_TRUE(fs::is_symlink(link));     // a symlink is never followed nor removed
    EXPECT_TRUE(fs::exists(target + "/c7"));
    EXPECT_TRUE(fs::exists(other + "/c7")); // another prefix
    EXPECT_TRUE(fs::exists(recent + "/c7")); // changed in the last hour: perhaps an owner without the flock
    EXPECT_TRUE(fs::exists(manager.spillDirectory()));
    // A held directory of a dead pid (an owner in another pid namespace) stays too.
    const std::string held = root.path + "/creekdb-spill-" + std::to_string(child) + "-Held00";
    ASSERT_TRUE(fs::create_directory(held));
    age(held);
    {
        PrivateDirectoryLock lock(held);
        EXPECT_EQ(removeStaleDirectories(root.path, "creekdb-spill"), 0u);
        EXPECT_TRUE(fs::exists(held));
    }
    EXPECT_EQ(removeStaleDirectories(root.path, "creekdb-spill"), 1u);
    EXPECT_FALSE(fs::exists(held));
}

// Spill bytes on disk are capped (spill_max_bytes): past the cap a chunk with no other copy stays where it is.
TEST(SpillFiles, LimitDeclinesTheSpill) {
    initGpu();
    gpu::bindThread();
    OwnTempRoot root;
    ASSERT_FALSE(root.path.empty());
    BufferManager manager("", uint64_t{1} << 30, uint64_t{1} << 30, false);
    manager.setSpillRoot(root.path);
    manager.setSpillLimit(16);
    auto chunk = std::make_shared<const ColumnChunk>(manager, 1, LogicalType(TypeID::INT64),
        int64Column({1, 2, 3, 4, 5, 6, 7, 8}));
    manager.evictChunk(chunk.get());
    manager.setHostLimit(0); // trimming the host tier declines the spill, it does not fail
    EXPECT_EQ(manager.spillsDeclined(), 1u);
    EXPECT_EQ(manager.stats().spills, 0u);
    EXPECT_EQ(manager.spillDiskBytes(), 0u);
    manager.setSpillLimit(0); // no limit
    manager.setHostLimit(0);
    EXPECT_EQ(manager.stats().spills, 1u);
    manager.setHostLimit(uint64_t{1} << 30);
    EXPECT_EQ(chunk->device()->size(), 8);
}

// With the cap reached, the host tier still drops copies that are in a file, older ones that would need a spill
// notwithstanding; trimming (setHostLimit, IntermediateHostBytes) and eviction do not fail.
TEST(SpillFiles, LimitStillDropsFileBackedCopies) {
    initGpu();
    gpu::bindThread();
    OwnTempRoot root;
    ASSERT_FALSE(root.path.empty());
    BufferManager manager("", uint64_t{1} << 30, uint64_t{1} << 30, false);
    manager.setSpillRoot(root.path);
    manager.setSpillLimit(1);
    // Oldest first in the host tier: one that would need a spill, then one in a file.
    auto onlyCopy = std::make_shared<const ColumnChunk>(manager, 1, LogicalType(TypeID::INT64), int64Column({1, 2}));
    manager.evictChunk(onlyCopy.get());
    const auto one = manager.stats().hostBytes;
    ASSERT_GT(one, 0u);
    auto inFile = std::make_shared<const ColumnChunk>(manager, 2, LogicalType(TypeID::INT64), int64Column({3, 4}));
    inFile->setFile(FileRef{"nowhere2"});
    manager.evictChunk(inFile.get());
    ASSERT_GT(manager.stats().hostBytes, one);
    EXPECT_NO_THROW(IntermediateHostBytes(uint64_t{1} << 31)); // asks the tier to give everything back
    EXPECT_NO_THROW(manager.setHostLimit(0));
    EXPECT_EQ(manager.stats().hostBytes, one); // the file-backed copy went, the only copy stayed
    EXPECT_GE(manager.spillsDeclined(), 1u);
    EXPECT_EQ(manager.stats().spills, 0u);
    EXPECT_EQ(onlyCopy->device()->size(), 2); // still readable, from the host tier
}

// Where room is truly needed: a new chunk the device cache cannot make room for, because the chunk that would
// leave has no other copy and the host tier could only take it by spilling past the cap: a clear error.
TEST(SpillFiles, LimitGivesAnErrorWhenTheCacheCannotMakeRoom) {
    initGpu();
    gpu::bindThread();
    OwnTempRoot root;
    ASSERT_FALSE(root.path.empty());
    BufferManager manager("", uint64_t{1} << 30, uint64_t{1} << 30, false);
    manager.setSpillRoot(root.path);
    manager.setSpillLimit(1);
    auto onHost = std::make_shared<const ColumnChunk>(manager, 1, LogicalType(TypeID::INT64), int64Column({1, 2}));
    manager.evictChunk(onHost.get());
    manager.setHostLimit(manager.stats().hostBytes); // the host tier is full with a copy that needs a spill to go
    auto onDevice = std::make_shared<const ColumnChunk>(manager, 2, LogicalType(TypeID::INT64), int64Column({3, 4}));
    manager.setDeviceLimit(manager.stats().deviceBytes); // and the device cache with a chunk with no other copy
    try {
        auto third = std::make_shared<const ColumnChunk>(manager, 3, LogicalType(TypeID::INT64), int64Column({5, 6}));
        FAIL() << "the cache made room past the spill limit";
    } catch (const StorageException& e) {
        EXPECT_NE(std::string(e.what()).find("spill_max_bytes"), std::string::npos) << e.what();
    }
    EXPECT_EQ(manager.stats().spills, 0u);
    EXPECT_EQ(onDevice->device()->size(), 2);
    manager.setSpillLimit(0); // no limit: the same now spills and succeeds
    auto third = std::make_shared<const ColumnChunk>(manager, 3, LogicalType(TypeID::INT64), int64Column({5, 6}));
    EXPECT_EQ(manager.stats().spills, 1u);
    EXPECT_EQ(onHost->device()->size(), 2);
}
