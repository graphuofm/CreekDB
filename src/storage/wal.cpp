#include "storage/wal.h"

#include "storage/transfer.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <cudf/contiguous_split.hpp>

#include "common/gpu.h"

namespace creekdb::storage {

PackedTable PackedTable::pack(const cudf::table_view& table) {
    auto packed = cudf::pack(table, gpu::stream(), gpu::memoryResource());
    PackedTable result;
    result.metadata = std::move(*packed.metadata);
    result.data.resize(packed.gpu_data->size());
    if (!result.data.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(result.data.data(), packed.gpu_data->data(),
            result.data.size(), cudaMemcpyDeviceToHost, gpu::stream().get()));
    }
    gpu::stream().sync();
    return result;
}

void PackedTable::write(catalog::BinaryWriter& writer) const {
    writer.write<uint64_t>(metadata.size());
    writer.writeBytes(metadata.data(), metadata.size());
    writer.write<uint64_t>(data.size());
    writer.writeBytes(data.data(), data.size());
}

PackedTable PackedTable::read(catalog::BinaryReader& reader) {
    PackedTable result;
    auto m = reader.read<uint64_t>();
    auto p = reader.skip(m);
    result.metadata.assign(p, p + m);
    auto d = reader.read<uint64_t>();
    p = reader.skip(d);
    result.data.assign(p, p + d);
    return result;
}

PackedTable::Device PackedTable::toDevice() const {
    Device device{rmm::device_buffer(data.size(), gpu::stream(), gpu::memoryResource()), {}};
    TransferEngine::instance().upload(data.data(), data.size(), device.buffer.data());
    device.view = cudf::unpack(metadata.data(), static_cast<const uint8_t*>(device.buffer.data()));
    return device;
}

// ---------------------------------------------------------------- WalWriter

void WalWriter::catalog(const catalog::Catalog& catalog) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::CATALOG);
    catalog::BinaryWriter inner;
    catalog.serialize(inner);
    writer_.write<uint64_t>(inner.buffer().size());
    writer_.writeBytes(inner.buffer().data(), inner.buffer().size());
}

void WalWriter::createTable(table_id_t table, bool isRel) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::CREATE_TABLE);
    writer_.write(table);
    writer_.write<uint8_t>(isRel);
}

void WalWriter::dropTable(table_id_t table) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::DROP_TABLE);
    writer_.write(table);
}

void WalWriter::addColumn(table_id_t table, property_id_t column, const LogicalType& type,
    const Value& value) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::ADD_COLUMN);
    writer_.write(table);
    writer_.write(column);
    writer_.writeType(type);
    writer_.writeValue(value);
}

void WalWriter::dropColumn(table_id_t table, property_id_t column) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::DROP_COLUMN);
    writer_.write(table);
    writer_.write(column);
}

void WalWriter::append(table_id_t table, uint64_t startOffset, const cudf::table_view& rows) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::APPEND);
    writer_.write(table);
    writer_.write(startOffset);
    PackedTable::pack(rows).write(writer_);
    checkLimit();
}

void WalWriter::update(table_id_t table, property_id_t column,
    const cudf::column_view& sortedOffsets, const cudf::column_view& values) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::UPDATE);
    writer_.write(table);
    writer_.write(column);
    PackedTable::pack(cudf::table_view({sortedOffsets, values})).write(writer_);
    checkLimit();
}

void WalWriter::remove(table_id_t table, const cudf::column_view& sortedOffsets) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::DELETE);
    writer_.write(table);
    PackedTable::pack(cudf::table_view({sortedOffsets})).write(writer_);
    checkLimit();
}

void WalWriter::sequence(catalog::sequence_id_t sequence, int64_t value) {
    if (!recording()) {
        return;
    }
    writer_.write(WalOp::SEQUENCE);
    writer_.write(sequence);
    writer_.write(value);
}

void WalWriter::checkLimit() {
    if (writer_.buffer().size() > limit_) {
        overflowed_ = true;
        writer_.buffer().clear();
        writer_.buffer().shrink_to_fit();
    }
}

// ---------------------------------------------------------------- WalFile

namespace {

void writeAll(int fd, const void* data, size_t size, const std::string& path) {
    auto p = static_cast<const char*>(data);
    while (size > 0) {
        auto n = ::write(fd, p, size);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw StorageException("Cannot write " + path + ": " + std::strerror(errno));
        }
        p += n;
        size -= static_cast<size_t>(n);
    }
}

struct Header {
    uint32_t magic;
    uint64_t length;
    uint32_t crc;
    int64_t commitTs;
} __attribute__((packed));

uint32_t timedCrc(uint64_t length, int64_t commitTs, const void* payload) {
    const struct {
        uint64_t length;
        int64_t commitTs;
    } __attribute__((packed)) fields{length, commitTs};
    return catalog::crc32c(payload, length, catalog::crc32c(&fields, sizeof(fields)));
}

constexpr uint32_t WAL_MAGICS[] = {WAL_MAGIC_TIMED, WAL_MAGIC, WAL_MAGIC_NO_CRC};

bool hasChecksum(const Header& h) {
    return h.magic == WAL_MAGIC_TIMED || h.magic == WAL_MAGIC;
}

bool checksumHolds(const Header& h, const void* payload) {
    return h.magic == WAL_MAGIC_TIMED ? timedCrc(h.length, h.commitTs, payload) == h.crc
                                      : catalog::crc32c(payload, h.length) == h.crc;
}

} // namespace

namespace {
struct FileHeader {
    uint32_t magic;
    uint32_t reserved;
    uint64_t id[2];
} __attribute__((packed));
} // namespace

WalFile::WalFile(std::string path, const DatabaseId& id) : path_(std::move(path)), id_(id) {
    fd_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd_ < 0) {
        throw StorageException("Cannot open WAL " + path_ + ": " + std::strerror(errno));
    }
    struct stat st{};
    ::fstat(fd_, &st);
    if (static_cast<size_t>(st.st_size) < sizeof(FileHeader)) {
        writeFileHeader();
        size_ = 0;
        // A commit's fdatasync covers the file, not its name: a new log must not vanish with a power
        // failure after commits were acknowledged through it.
        auto directory = std::filesystem::path(path_).parent_path().string();
        int dir = ::open(directory.empty() ? "." : directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        bool synced = ::fsync(fd_) == 0 && dir >= 0 && (::fsync(dir) == 0 || errno == EINVAL);
        if (dir >= 0) {
            ::close(dir);
        }
        if (!synced) {
            throw StorageException("Cannot sync the new WAL " + path_ + ": " + std::strerror(errno));
        }
    } else {
        size_ = static_cast<uint64_t>(st.st_size) - sizeof(FileHeader);
    }
}

void WalFile::writeFileHeader() {
    if (::ftruncate(fd_, 0) != 0) {
        throw StorageException("Cannot truncate WAL " + path_ + ": " + std::strerror(errno));
    }
    FileHeader h{WAL_FILE_MAGIC, 0, {id_.words[0], id_.words[1]}};
    writeAll(fd_, &h, sizeof(h), path_);
}

WalFile::~WalFile() {
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

void WalFile::appendCommit(int64_t commitTs, const std::vector<char>& payload, bool sync,
    bool checksum) {
    appendCommits({{commitTs, &payload}}, sync, checksum);
}

void WalFile::appendCommits(const std::vector<std::pair<int64_t, const std::vector<char>*>>& records, bool sync,
    bool checksum) {
    if (failed_) {
        throw StorageException("WAL " + path_ + " failed earlier and could not be repaired: open the "
                               "database again.");
    }
    size_t total = 0;
    for (const auto& [ts, payload] : records) {
        total += sizeof(Header) + payload->size();
    }
    std::vector<char> record(total);
    size_t at = 0;
    for (const auto& [commitTs, p] : records) {
        const auto& payload = *p;
        Header h{checksum ? WAL_MAGIC_TIMED : WAL_MAGIC_NO_CRC, payload.size(),
            checksum ? timedCrc(payload.size(), commitTs, payload.data()) : 0u, commitTs};
        std::memcpy(record.data() + at, &h, sizeof(h));
        std::memcpy(record.data() + at + sizeof(h), payload.data(), payload.size());
        at += sizeof(h) + payload.size();
    }
    // A failed commit must leave nothing: later records would come after a torn one, which ends the
    // log for recovery, and a whole record would bring back a transaction that was rolled back.
    try {
        writeAll(fd_, record.data(), record.size(), path_);
        if (sync && ::fdatasync(fd_) != 0) {
            throw StorageException("Cannot sync WAL " + path_ + ": " + std::strerror(errno));
        }
    } catch (...) {
        undoAppend();
        throw;
    }
    syncs_ += sync ? 1 : 0;
    size_ += record.size();
}

void WalFile::undoAppend() {
    if (::ftruncate(fd_, static_cast<off_t>(sizeof(FileHeader) + size_)) != 0 || ::fsync(fd_) != 0) {
        failed_ = true;
    }
}

void WalFile::reset() {
    // Failing half-way would leave a log without its header: refuse commits rather than write records
    // the next open cannot read.
    try {
        writeFileHeader();
        if (::fsync(fd_) != 0) {
            throw StorageException("Cannot truncate WAL " + path_ + ": " + std::strerror(errno));
        }
    } catch (...) {
        failed_ = true;
        throw;
    }
    size_ = 0;
}

std::vector<WalFile::Record> WalFile::readAll(const std::string& path, uint64_t& validBytes,
    const DatabaseId& id, bool* corrupted, bool checkChecksums) {
    validBytes = 0;
    if (corrupted) {
        *corrupted = false;
    }
    std::vector<Record> records;
    // D-17: the log is mapped, not read into memory: what replay holds is the records, and a file
    // with a hole (or a long run of zeros behind the last record) costs no memory.
    struct Mapping {
        const char* bytes = nullptr;
        size_t length = 0;
        ~Mapping() {
            if (bytes) {
                ::munmap(const_cast<char*>(bytes), length);
            }
        }
        const char* data() const { return bytes; }
        size_t size() const { return length; }
        const char* begin() const { return bytes; }
    } data;
    {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (errno == ENOENT) {
                return records;
            }
            throw StorageException("Cannot read WAL " + path + ": " + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            throw StorageException("Cannot read WAL " + path + ": it is not a regular file.");
        }
        data.length = static_cast<size_t>(st.st_size);
        if (data.length >= sizeof(FileHeader)) {
            void* mapped = ::mmap(nullptr, data.length, PROT_READ, MAP_PRIVATE, fd, 0);
            const int error = errno;
            ::close(fd);
            if (mapped == MAP_FAILED) {
                data.length = 0;
                throw StorageException("Cannot read WAL " + path + ": " + std::strerror(error));
            }
            data.bytes = static_cast<const char*>(mapped);
            ::madvise(mapped, data.length, MADV_SEQUENTIAL);
        } else {
            ::close(fd);
        }
    }
    if (data.size() < sizeof(FileHeader)) {
        return records; // torn while it was being created: no record can have been written
    }
    FileHeader file;
    std::memcpy(&file, data.data(), sizeof(file));
    if (file.magic != WAL_FILE_MAGIC) {
        throw StorageException("Corrupted WAL " + path + ": bad file header.");
    }
    if (file.id[0] != id.words[0] || file.id[1] != id.words[1]) {
        throw StorageException("WAL " + path + " belongs to another database (id " +
                               DatabaseId{{file.id[0], file.id[1]}}.toString() + ", this one is " +
                               id.toString() + ").");
    }
    // A bad record header is a torn tail unless a whole record follows it: a torn write has nothing
    // behind it, and commits there would be lost.
    // D-14: every position that looks like a record header costs a checksum over its claimed length,
    // so the search has a budget: a few times the bytes behind `from`. Honest data has such a position
    // by chance about once in 2^31 bytes. Out of budget, the answer is "damage" (nothing is cut off
    // and the open fails unless throwOnWalReplayFailure is false), never a search without end.
    auto recordAfter = [&](size_t from) {
        size_t budget = 4 * (data.size() - from) + (size_t{1} << 20);
        constexpr size_t WINDOW = size_t{64} << 20;
        for (size_t p = from + 1; p + sizeof(Header) <= data.size(); p++) {
            if (p % WINDOW == 0 && p >= from + 2 * WINDOW) {
                // The pages already searched leave the process again (they come back from the file if
                // read once more): a long tail is searched in bounded memory.
                ::madvise(const_cast<char*>(data.data()) + p - 2 * WINDOW, WINDOW, MADV_DONTNEED);
            }
            Header h;
            std::memcpy(&h, data.data() + p, sizeof(h));
            if (hasChecksum(h) && h.length <= data.size() - p - sizeof(h)) {
                if (h.length > budget) {
                    return true;
                }
                budget -= h.length;
                if (checksumHolds(h, data.data() + p + sizeof(h))) {
                    return true;
                }
            }
        }
        return false;
    };
    // What a crash leaves of the last record (S32): a prefix of it, since a file's size follows its
    // data, or zeros in whole sectors where a file system published the size first. So bytes that are
    // neither are damage, and that commit may have been acknowledged. A length past the end of the file
    // stays the one thing the format cannot tell apart: it is what every prefix looks like.
    const auto sectorLost = [&](size_t from) {
        constexpr size_t SECTOR = 512;
        for (size_t at = from; at < data.size();) {
            const size_t end = std::min(data.size(), (at / SECTOR + 1) * SECTOR);
            if (std::all_of(data.begin() + at, data.begin() + end,
                    [](char c) { return c == 0; })) {
                return true;
            }
            at = end;
        }
        return false;
    };
    const auto isMagicPrefix = [&](size_t from) {
        const size_t n = std::min(data.size() - from, sizeof(uint32_t));
        return std::any_of(std::begin(WAL_MAGICS), std::end(WAL_MAGICS),
            [&](uint32_t magic) { return std::memcmp(&magic, data.data() + from, n) == 0; });
    };
    size_t pos = sizeof(FileHeader);
    validBytes = pos;
    while (pos < data.size()) {
        if (data.size() - pos < sizeof(Header)) {
            if (corrupted && checkChecksums && !isMagicPrefix(pos) && !sectorLost(pos)) {
                *corrupted = true;
            }
            break;
        }
        Header h;
        std::memcpy(&h, data.data() + pos, sizeof(h));
        if (!isMagicPrefix(pos)) {
            if (corrupted && checkChecksums && (recordAfter(pos) || !sectorLost(pos))) {
                *corrupted = true;
            }
            break;
        }
        if (h.length > data.size() - pos - sizeof(h)) {
            if (corrupted && checkChecksums && recordAfter(pos)) {
                *corrupted = true;
            }
            break;
        }
        auto payload = data.data() + pos + sizeof(h);
        if (hasChecksum(h) && checkChecksums && !checksumHolds(h, payload)) {
            if (corrupted && (pos + sizeof(h) + h.length < data.size() || !sectorLost(pos))) {
                *corrupted = true;
            }
            break;
        }
        records.push_back({h.commitTs, std::vector<char>(payload, payload + h.length)});
        pos += sizeof(h) + h.length;
        validBytes = pos;
    }
    return records;
}

} // namespace creekdb::storage
