#include "storage/db_header.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <vector>

#include "catalog/serializer.h"
#include "common/log.h"
#include "creekdb/exception.h"

namespace fs = std::filesystem;

namespace creekdb::storage {

namespace {

constexpr size_t HEADER_BYTES = 4096;
constexpr char MAGIC[8] = {'G', 'G', 'D', 'B', 'H', 'D', 'R', '1'};

constexpr size_t VERSION_TEXT_BYTES = 32;

// The rest of the page is zero, so fields can only be added at the end, and a field a format does not
// have reads as zero.
struct OnDisk {
    char magic[8];
    uint32_t storageVersion;
    uint32_t segmentSizeLog2;
    uint64_t id[2];
    int64_t createdMicros;
    // Format 2: library versions, NUL-terminated.
    char createdBy[VERSION_TEXT_BYTES];
    char writtenBy[VERSION_TEXT_BYTES];
} __attribute__((packed));

void setVersionText(char (&target)[VERSION_TEXT_BYTES], const std::string& text) {
    std::memset(target, 0, VERSION_TEXT_BYTES);
    std::memcpy(target, text.data(), std::min(text.size(), VERSION_TEXT_BYTES - 1));
}

std::string versionText(const char (&source)[VERSION_TEXT_BYTES]) {
    return std::string(source, strnlen(source, VERSION_TEXT_BYTES));
}

// An upgrade from format `from` to the next one.
struct UpgradeStep {
    uint32_t from;
    const char* what;
    void (*apply)(const std::string& directory, DatabaseHeader& header);
};

const UpgradeStep UPGRADES[] = {
    {1, "the header records library versions", [](const std::string&, DatabaseHeader&) {
         // Nothing to do but write the new header; which version created the database is not known.
     }},
    {2, "the checksum of a WAL record covers its commit time", [](const std::string&, DatabaseHeader&) {
         // Nothing to rewrite: each record says by its magic number how it was written, so a log of format 2 stays
         // readable and new records follow it.
     }},
    {3, "the catalog can hold primary keys of several columns", [](const std::string&, DatabaseHeader&) {
         // Nothing to rewrite: such a key has a value of its own in place of the key column, which no older catalog holds.
     }},
    {4, "the catalog can hold constraints and the manifest sorted property indexes", [](const std::string&, DatabaseHeader&) {
         // Nothing to rewrite: a catalog and a manifest say by their own format number what they hold, and the
         // older numbers still read (IX-10, CN-01..CN-03).
     }},
};

std::mutex writeFaultMutex;
std::string writeFaultWanted;

[[noreturn]] void failWrite(const std::string& what, const std::string& path, int error) {
    throw StorageException("Cannot " + what + " " + path + ": " + std::strerror(error));
}

} // namespace

// D1: an fsync that fails must stop the caller (the old code ignored it).
void syncPath(const std::string& path, bool directory) {
    int fd = ::open(path.c_str(), (directory ? O_RDONLY | O_DIRECTORY : O_RDONLY) | O_CLOEXEC);
    if (fd < 0) {
        failWrite("open", path, errno);
    }
    int result = ::fsync(fd);
    int error = errno;
    ::close(fd);
    // Some file systems do not sync directories: EINVAL.
    if (result != 0 && !(directory && error == EINVAL)) {
        failWrite("sync", path, error);
    }
}

void storageFailWriteOf(const std::string& name) {
    std::lock_guard lock(writeFaultMutex);
    writeFaultWanted = name;
}

bool storageWriteFaultFor(const std::string& name) {
    std::lock_guard lock(writeFaultMutex);
    if (!writeFaultWanted.empty() && writeFaultWanted == name) {
        writeFaultWanted.clear();
        return true;
    }
    return false;
}

void writeFileDurably(const std::string& directory, const std::string& name, const std::vector<char>& bytes,
    bool* directorySynced) {
    const auto path = directory + "/" + name;
    const auto tmp = path + ".tmp";
    // D-23: owner-only from the start.
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        failWrite("create", tmp, errno);
    }
    auto fail = [&](const char* what, int error) {
        ::close(fd);
        ::unlink(tmp.c_str());
        failWrite(what, tmp, error);
    };
    if (::fchmod(fd, 0600) != 0) {
        fail("set permissions of", errno);
    }
    const bool injected = storageWriteFaultFor(name);
    const size_t limit = injected ? bytes.size() / 2 : bytes.size();
    size_t done = 0;
    while (done < limit) {
        auto n = ::write(fd, bytes.data() + done, limit - done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            fail("write", errno);
        }
        done += static_cast<size_t>(n);
    }
    if (injected) {
        fail("write", ENOSPC);
    }
    if (::fsync(fd) != 0) {
        fail("sync", errno);
    }
    if (::close(fd) != 0) {
        int error = errno;
        ::unlink(tmp.c_str());
        failWrite("close", tmp, error);
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        ::unlink(tmp.c_str());
        throw StorageException("Cannot rename " + tmp + " to " + path + ": " + ec.message());
    }
    // The new file is in place from here on: a failure is not "nothing happened" any more.
    const bool dirFault = storageWriteFaultFor("dir:" + name);
    for (int attempt = 1;; attempt++) {
        try {
            if (dirFault) {
                failWrite("sync", directory, EIO);
            }
            syncPath(directory, true);
            if (directorySynced) {
                *directorySynced = true;
            }
            return;
        } catch (const StorageException&) {
            if (attempt < 3) {
                continue;
            }
            if (directorySynced) {
                *directorySynced = false;
                return;
            }
            throw;
        }
    }
}

std::string DatabaseId::toString() const {
    char text[33];
    std::snprintf(text, sizeof(text), "%016llx%016llx", static_cast<unsigned long long>(words[0]),
        static_cast<unsigned long long>(words[1]));
    return text;
}

DatabaseId DatabaseId::random() {
    std::random_device device;
    std::mt19937_64 rng((uint64_t{device()} << 32) ^ device());
    DatabaseId id;
    id.words = {rng(), rng()};
    return id;
}

DatabaseHeader DatabaseHeader::read(const std::string& directory) {
    auto path = directory + "/" + HEADER_FILE;
    std::ifstream in(path, std::ios::binary);
    std::vector<char> page(HEADER_BYTES);
    if (!in || !in.read(page.data(), HEADER_BYTES)) {
        throw StorageException("Cannot open " + directory + ": " + path +
                               " is not a creekdb database header (too short).");
    }
    OnDisk h;
    std::memcpy(&h, page.data(), sizeof(h));
    if (std::memcmp(h.magic, MAGIC, sizeof(MAGIC)) != 0) {
        throw StorageException("Cannot open " + directory + ": " + path +
                               " is not a creekdb database header (bad magic).");
    }
    uint32_t crc;
    std::memcpy(&crc, page.data() + HEADER_BYTES - 4, 4);
    if (catalog::crc32c(page.data(), HEADER_BYTES - 4) != crc) {
        throw StorageException("Cannot open " + directory + ": its header is corrupted (checksum "
                               "mismatch).");
    }
    if (h.storageVersion > STORAGE_VERSION) {
        throw StorageException("Cannot open " + directory + ": it has storage version " +
                               std::to_string(h.storageVersion) + ", newer than this build of creekdb (" CREEKDB_VERSION
                               ") reads (up to " + std::to_string(STORAGE_VERSION) + "). Use a newer creekdb.");
    }
    if (h.storageVersion < MIN_STORAGE_VERSION) {
        throw StorageException("Cannot open " + directory + ": it has storage version " +
                               std::to_string(h.storageVersion) + ", older than this build of creekdb (" CREEKDB_VERSION
                               ") reads (" + std::to_string(MIN_STORAGE_VERSION) + " to " +
                               std::to_string(STORAGE_VERSION) +
                               "). EXPORT DATABASE with an older creekdb and IMPORT DATABASE here.");
    }
    if (h.segmentSizeLog2 > 30) {
        // D-11: the same bound StorageManager::open puts on the configured value; row counts of a
        // segment are cudf::size_type and `1 << segmentSizeLog2` is computed all over the storage layer.
        throw StorageException("Cannot open " + directory + ": " + HEADER_FILE + " says segments have 2^" +
                               std::to_string(h.segmentSizeLog2) + " rows; at most 2^30 is supported. The file "
                               "is damaged.");
    }
    DatabaseHeader header;
    header.storageVersion = h.storageVersion;
    header.segmentSizeLog2 = h.segmentSizeLog2;
    header.id.words = {h.id[0], h.id[1]};
    header.createdMicros = h.createdMicros;
    header.createdBy = versionText(h.createdBy);
    header.writtenBy = versionText(h.writtenBy);
    return header;
}

void DatabaseHeader::write(const std::string& directory) const {
    std::vector<char> page(HEADER_BYTES, 0);
    OnDisk h{};
    std::memcpy(h.magic, MAGIC, sizeof(MAGIC));
    h.storageVersion = storageVersion;
    h.segmentSizeLog2 = segmentSizeLog2;
    h.id[0] = id.words[0];
    h.id[1] = id.words[1];
    h.createdMicros = createdMicros;
    setVersionText(h.createdBy, createdBy);
    setVersionText(h.writtenBy, writtenBy);
    std::memcpy(page.data(), &h, sizeof(h));
    auto crc = catalog::crc32c(page.data(), HEADER_BYTES - 4);
    std::memcpy(page.data() + HEADER_BYTES - 4, &crc, 4);
    writeFileDurably(directory, HEADER_FILE, page);
}

bool upgradeDatabase(const std::string& directory, DatabaseHeader& header, bool upgradeRequested) {
    const uint32_t found = header.storageVersion;
    if (found < STORAGE_VERSION && !upgradeRequested) {
        throw StorageException("Cannot open " + directory + " for writing: it has storage version " +
                               std::to_string(found) + ", and this build of creekdb (" CREEKDB_VERSION ") writes version " +
                               std::to_string(STORAGE_VERSION) +
                               ". Open it read-only, or upgrade it in place with the option upgradeStorage "
                               "(upgrade_storage in C and Python, --upgrade-storage in the shell). An upgrade cannot "
                               "be undone: older versions of creekdb cannot open it afterwards.");
    }
    for (const auto& step : UPGRADES) {
        if (step.from == header.storageVersion) {
            CREEKDB_LOG(Info, "storage", "Upgrading " + directory + " from storage version " + std::to_string(step.from) +
                                          " to " + std::to_string(step.from + 1) + ": " + step.what + ".");
            step.apply(directory, header);
            header.storageVersion = step.from + 1;
        }
    }
    if (header.storageVersion != STORAGE_VERSION) {
        throw InternalException("No upgrade from storage version " + std::to_string(header.storageVersion) + " to " +
                                std::to_string(STORAGE_VERSION) + ".");
    }
    if (found != STORAGE_VERSION || header.writtenBy != CREEKDB_VERSION) {
        header.writtenBy = CREEKDB_VERSION;
        return true;
    }
    return false;
}

uint64_t directoryBytes(const std::string& directory) {
    uint64_t total = 0;
    std::error_code ec;
    for (auto& entry : fs::recursive_directory_iterator(directory, ec)) {
        std::error_code sizeError;
        if (entry.is_regular_file(sizeError)) {
            auto size = entry.file_size(sizeError);
            if (!sizeError) {
                total += size;
            }
        }
    }
    return total;
}

} // namespace creekdb::storage
