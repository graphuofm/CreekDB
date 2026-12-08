#include "storage/page_file.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include "creekdb/exception.h"

namespace creekdb::storage {

// ---------------------------------------------------------------- FreeSpaceMap

void FreeSpaceMap::insert(PageRange range) {
    byStart_[range.start] = range.count;
    bySize_.insert({range.count, range.start});
    numPages_ += range.count;
}

void FreeSpaceMap::erase(std::map<page_idx_t, uint64_t>::iterator it) {
    bySize_.erase({it->second, it->first});
    numPages_ -= it->second;
    byStart_.erase(it);
}

void FreeSpaceMap::add(PageRange range) {
    if (range.count == 0) {
        return;
    }
    auto next = byStart_.lower_bound(range.start);
    if (next != byStart_.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second > range.start) {
            throw InternalException("Free-space map: page " + std::to_string(range.start) +
                                    " freed twice.");
        }
        if (prev->first + prev->second == range.start) {
            range = {prev->first, prev->second + range.count};
            erase(prev);
        }
    }
    if (next != byStart_.end()) {
        if (range.start + range.count > next->first) {
            throw InternalException("Free-space map: page " + std::to_string(next->first) +
                                    " freed twice.");
        }
        if (range.start + range.count == next->first) {
            range.count += next->second;
            erase(next);
        }
    }
    insert(range);
}

std::optional<PageRange> FreeSpaceMap::take(uint64_t count) {
    auto it = bySize_.lower_bound({count, 0});
    if (it == bySize_.end()) {
        return std::nullopt;
    }
    PageRange range{it->second, it->first};
    erase(byStart_.find(range.start));
    if (range.count > count) {
        insert({range.start + count, range.count - count});
    }
    return PageRange{range.start, count};
}

std::optional<PageRange> FreeSpaceMap::takeUpTo(uint64_t count) {
    if (auto exact = take(count)) {
        return exact;
    }
    if (bySize_.empty()) {
        return std::nullopt;
    }
    auto largest = std::prev(bySize_.end());
    return take(largest->first);
}

std::vector<PageRange> FreeSpaceMap::ranges() const {
    std::vector<PageRange> out;
    for (auto& [start, count] : byStart_) {
        out.push_back({start, count});
    }
    return out;
}

void FreeSpaceMap::serialize(catalog::BinaryWriter& w) const {
    w.write<uint64_t>(byStart_.size());
    for (auto& [start, count] : byStart_) {
        w.write(start);
        w.write(count);
    }
}

FreeSpaceMap FreeSpaceMap::deserialize(catalog::BinaryReader& r) {
    FreeSpaceMap map;
    auto n = r.read<uint64_t>();
    for (uint64_t i = 0; i < n; i++) {
        auto start = r.read<page_idx_t>();
        auto count = r.read<uint64_t>();
        map.insert({start, count});
    }
    return map;
}

// ---------------------------------------------------------------- PageFile

PageFile::PageFile(std::string path, bool readOnly) : path_(std::move(path)), readOnly_(readOnly) {
    fd_ = ::open(path_.c_str(), (readOnly ? O_RDONLY : O_RDWR | O_CREAT) | O_CLOEXEC, 0600);
    if (fd_ < 0 && !(readOnly && errno == ENOENT)) {
        throw StorageException("Cannot open page file " + path_ + ": " + std::strerror(errno));
    }
    if (fd_ >= 0) {
        struct stat st{};
        ::fstat(fd_, &st);
        numPages_ = static_cast<uint64_t>(st.st_size) / PAGE_SIZE;
    }
}

PageFile::~PageFile() {
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

void PageFile::restore(uint64_t numPages, FreeSpaceMap freeSpace) {
    freeSpace_ = std::move(freeSpace);
    if (!readOnly_ && fd_ >= 0 && numPages != numPages_) {
        if (::ftruncate(fd_, static_cast<off_t>(numPages * PAGE_SIZE)) != 0) {
            throw StorageException("Cannot truncate page file " + path_ + ": " +
                                   std::strerror(errno));
        }
    }
    numPages_ = numPages;
}

PageRange PageFile::extend(uint64_t count) {
    if (readOnly_) {
        throw StorageException("Cannot extend the page file of a read-only database.");
    }
    PageRange range{numPages_, count};
    numPages_ += count;
    return range;
}

void PageFile::write(page_idx_t page, uint64_t count, const void* data) {
    auto p = static_cast<const char*>(data);
    uint64_t left = count * PAGE_SIZE;
    auto position = static_cast<off_t>(page * PAGE_SIZE);
    while (left > 0) {
        auto n = ::pwrite(fd_, p, left, position);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw StorageException("Cannot write page file " + path_ + ": " + std::strerror(errno));
        }
        p += n;
        position += n;
        left -= static_cast<uint64_t>(n);
    }
}

void PageFile::read(page_idx_t page, uint64_t count, void* out) const {
    readBytes(page * PAGE_SIZE, count * PAGE_SIZE, out);
}

void PageFile::readBytes(uint64_t position, uint64_t bytes, void* out) const {
    auto p = static_cast<char*>(out);
    while (bytes > 0) {
        auto n = ::pread(fd_, p, bytes, static_cast<off_t>(position));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            throw StorageException("Cannot read page file " + path_ + ": " +
                                   (n == 0 ? std::string("unexpected end of file")
                                           : std::string(std::strerror(errno))));
        }
        p += n;
        position += static_cast<uint64_t>(n);
        bytes -= static_cast<uint64_t>(n);
    }
}

void PageFile::sync() {
    if (fd_ >= 0 && ::fdatasync(fd_) != 0) {
        throw StorageException("Cannot sync page file " + path_ + ": " + std::strerror(errno));
    }
}

// ---------------------------------------------------------------- OptimisticAllocator

OptimisticAllocator::~OptimisticAllocator() {
    if (!done_) {
        rollback();
    }
}

PageRange OptimisticAllocator::allocate(uint64_t count) {
    auto range = file_.freeSpace().take(count);
    auto result = range ? *range : file_.extend(count);
    allocated_.push_back(result);
    return result;
}

PageRange OptimisticAllocator::allocateUpTo(uint64_t count) {
    auto range = file_.freeSpace().takeUpTo(count);
    auto result = range ? *range : file_.extend(count);
    allocated_.push_back(result);
    return result;
}

void OptimisticAllocator::free(PageRange range) {
    freed_.push_back(range);
}

FreeSpaceMap OptimisticAllocator::afterCommit() const {
    auto map = file_.freeSpace();
    for (auto& r : freed_) {
        map.add(r);
    }
    return map;
}

void OptimisticAllocator::commit() {
    for (auto& r : freed_) {
        file_.freeSpace().add(r);
    }
    allocated_.clear();
    freed_.clear();
    done_ = true;
}

void OptimisticAllocator::rollback() {
    for (auto& r : allocated_) {
        file_.freeSpace().add(r);
    }
    allocated_.clear();
    freed_.clear();
    done_ = true;
}

// ---------------------------------------------------------------- DiskArray

namespace {

// A directory page: next directory page, number of runs, then the runs of data pages.
struct Run {
    page_idx_t start;
    uint64_t count;
};
struct DirectoryHeader {
    page_idx_t next;
    uint64_t numRuns;
};
constexpr uint64_t RUNS_PER_PAGE = (PAGE_SIZE - sizeof(DirectoryHeader)) / sizeof(Run);

std::vector<Run> readDirectory(const PageFile& file, page_idx_t root,
    std::vector<PageRange>* directoryPages = nullptr) {
    std::vector<Run> runs;
    std::vector<char> page(PAGE_SIZE);
    for (auto p = root; p != INVALID_PAGE;) {
        file.read(p, 1, page.data());
        if (directoryPages) {
            directoryPages->push_back({p, 1});
        }
        DirectoryHeader h;
        std::memcpy(&h, page.data(), sizeof(h));
        if (h.numRuns > RUNS_PER_PAGE) {
            throw StorageException("Corrupted disk array directory at page " + std::to_string(p) + ".");
        }
        auto first = reinterpret_cast<const Run*>(page.data() + sizeof(DirectoryHeader));
        runs.insert(runs.end(), first, first + h.numRuns);
        p = h.next;
    }
    return runs;
}

} // namespace

void DiskArray::Ref::serialize(catalog::BinaryWriter& w) const {
    w.write(root);
    w.write(numElements);
    w.write(elementSize);
}

DiskArray::Ref DiskArray::Ref::deserialize(catalog::BinaryReader& r) {
    Ref ref;
    ref.root = r.read<page_idx_t>();
    ref.numElements = r.read<uint64_t>();
    ref.elementSize = r.read<uint32_t>();
    return ref;
}

DiskArray::Ref DiskArray::write(OptimisticAllocator& allocator, const void* data,
    uint64_t numElements, uint32_t elementSize) {
    auto bytes = numElements * elementSize;
    auto needed = (bytes + PAGE_SIZE - 1) / PAGE_SIZE;
    auto& file = allocator.file();
    // Data pages, in as few runs as the free space allows.
    std::vector<Run> runs;
    auto src = static_cast<const char*>(data);
    std::vector<char> last;
    uint64_t done = 0;
    while (done < needed) {
        auto range = allocator.allocateUpTo(needed - done);
        auto fullBytes = std::min<uint64_t>(bytes - done * PAGE_SIZE, range.count * PAGE_SIZE);
        auto fullPages = fullBytes / PAGE_SIZE;
        if (fullPages > 0) {
            file.write(range.start, fullPages, src + done * PAGE_SIZE);
        }
        if (fullPages < range.count) {
            // The last, partly used page.
            last.assign(PAGE_SIZE, 0);
            std::memcpy(last.data(), src + (done + fullPages) * PAGE_SIZE,
                fullBytes - fullPages * PAGE_SIZE);
            file.write(range.start + fullPages, 1, last.data());
        }
        runs.push_back({range.start, range.count});
        done += range.count;
    }
    // The directory, last page first so each page knows its successor.
    auto numDirectoryPages = std::max<uint64_t>(1, (runs.size() + RUNS_PER_PAGE - 1) / RUNS_PER_PAGE);
    std::vector<page_idx_t> directory;
    for (uint64_t i = 0; i < numDirectoryPages; i++) {
        directory.push_back(allocator.allocate(1).start);
    }
    std::vector<char> page(PAGE_SIZE);
    size_t runIndex = 0;
    for (uint64_t i = 0; i < numDirectoryPages; i++) {
        std::fill(page.begin(), page.end(), 0);
        DirectoryHeader h;
        h.next = i + 1 < numDirectoryPages ? directory[i + 1] : INVALID_PAGE;
        h.numRuns = std::min<uint64_t>(RUNS_PER_PAGE, runs.size() - runIndex);
        std::memcpy(page.data(), &h, sizeof(h));
        if (h.numRuns > 0) {
            std::memcpy(page.data() + sizeof(h), runs.data() + runIndex, h.numRuns * sizeof(Run));
        }
        file.write(directory[i], 1, page.data());
        runIndex += h.numRuns;
    }
    Ref ref;
    ref.root = directory[0];
    ref.numElements = numElements;
    ref.elementSize = elementSize;
    return ref;
}

void DiskArray::read(const PageFile& file, const Ref& ref, uint64_t first, uint64_t count, void* out) {
    if (first + count > ref.numElements) {
        throw InternalException("DiskArray::read out of range");
    }
    auto begin = first * ref.elementSize;
    auto left = count * ref.elementSize;
    auto dst = static_cast<char*>(out);
    uint64_t position = 0; // bytes of the array before the run
    for (auto& run : readDirectory(file, ref.root)) {
        auto runBytes = run.count * PAGE_SIZE;
        if (left > 0 && begin < position + runBytes) {
            auto inRun = begin - position;
            auto take = std::min(left, runBytes - inRun);
            file.readBytes(run.start * PAGE_SIZE + inRun, take, dst);
            dst += take;
            begin += take;
            left -= take;
        }
        position += runBytes;
    }
    if (left != 0) {
        throw StorageException("Corrupted disk array: it has fewer pages than elements.");
    }
}

std::vector<PageRange> DiskArray::pages(const PageFile& file, const Ref& ref) {
    std::vector<PageRange> out;
    if (ref.empty()) {
        return out;
    }
    for (auto& run : readDirectory(file, ref.root, &out)) {
        out.push_back({run.start, run.count});
    }
    return out;
}

} // namespace creekdb::storage
