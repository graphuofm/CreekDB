#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "creekdb/version.h"

// The database header (ST-01): <dir>/creekdb.header, one 4 KiB page written when the database is
// created, and rewritten (atomically: temp file + rename) only by an upgrade or to record a new
// writer. It identifies the directory as a creekdb database and fixes what cannot change afterwards. The
// WAL and the manifests carry the database id too, so a log or manifest copied from another database
// is refused instead of replayed (ST-18).
//
// AP-20, the storage format. Any change a build of an older format could not read (header, catalog,
// manifest, WAL records, data files) raises CREEKDB_STORAGE_VERSION in creekdb/version.h, adds a step to
// UPGRADES in db_header.cpp, and freezes a database of the old format under test/compat/ (ApiCompat
// tests open it). Steps must be safe to repeat: a crash in one leaves the old header in place. Formats:
//   1  creekdb 0.1.0
//   2  the header also records the library versions that created and last wrote the database
//   3  the checksum of a WAL record also covers its length and commit time (WAL_MAGIC_TIMED)
namespace creekdb::storage {

constexpr uint32_t STORAGE_VERSION = CREEKDB_STORAGE_VERSION;
constexpr uint32_t MIN_STORAGE_VERSION = CREEKDB_MIN_STORAGE_VERSION;
constexpr const char* HEADER_FILE = "creekdb.header";

struct DatabaseId {
    std::array<uint64_t, 2> words{0, 0};
    bool operator==(const DatabaseId&) const = default;
    std::string toString() const; // 32 hex digits
    static DatabaseId random();
};

struct DatabaseHeader {
    uint32_t storageVersion = STORAGE_VERSION;
    DatabaseId id;
    int64_t createdMicros = 0;
    uint32_t segmentSizeLog2 = 20;
    // Library versions (CREEKDB_VERSION); empty in format 1.
    std::string createdBy;
    std::string writtenBy;

    // Throws StorageException when the file is not a creekdb header, is corrupted, or has a storage
    // version outside MIN_STORAGE_VERSION..STORAGE_VERSION.
    static DatabaseHeader read(const std::string& directory);
    void write(const std::string& directory) const;
};

// A database opened for writing. An older format is brought up to STORAGE_VERSION when upgradeRequested
// says so and refused otherwise, with an error naming the option; this build is recorded as the last
// writer. Returns whether `header` changed: the caller writes it once the manifest and the log are known
// to load (review M5), so a database that cannot be recovered keeps the version its old build reads.
bool upgradeDatabase(const std::string& directory, DatabaseHeader& header, bool upgradeRequested);

// Writes <directory>/<name> so that it is either the old file or all of `bytes` (review KERN-A2):
// a temporary file written with open/write/fsync/close, every return value checked, renamed over the
// name, then the directory fsynced. A failure before the rename (a full disk, a failed fsync) throws
// StorageException and leaves the old file in place; the temporary file is removed.
// After the rename the new file is what a reader of the directory sees. The directory fsync is tried
// three times; if it still fails, `directorySynced` (when given) is set to false and the call returns,
// because the caller must treat the file as in place (it may survive a crash); without it, it throws.
void writeFileDurably(const std::string& directory, const std::string& name, const std::vector<char>& bytes,
    bool* directorySynced = nullptr);

// fsync of a file or directory; throws StorageException when it fails (directories that cannot be
// synced, EINVAL, are accepted).
void syncPath(const std::string& path, bool directory);

// Failure injection for tests: the next writeFileDurably of a file named `name` fails with ENOSPC after
// half of its bytes, as a full disk would ("" cancels). The name "parquet" instead truncates the next
// checkpoint data file to half its length after cuDF wrote it, as a lost final flush would; "dir:<name>"
// makes every fsync of the directory after renaming <name> fail.
void storageFailWriteOf(const std::string& name);
// Consumes the injected failure for `name` (true once after storageFailWriteOf(name)).
bool storageWriteFaultFor(const std::string& name);

// Bytes of the files in a database directory, subdirectories included (ST-01 maxDBSize).
uint64_t directoryBytes(const std::string& directory);

} // namespace creekdb::storage
