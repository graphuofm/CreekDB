#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cudf/table/table_view.hpp>
#include <rmm/device_buffer.hpp>

#include "catalog/catalog.h"
#include "catalog/serializer.h"
#include "storage/db_header.h"
#include "storage/transaction.h"

// Write-ahead log (ST-11, TR-07). Records are logical-physical: each names a table and carries the
// exact columns that were appended / scattered (packed with cudf::pack and copied to the host), so
// replay re-applies them with the same GPU operations and gets bit-identical segments. A
// transaction's records are buffered on the host and written as one commit record:
//   magic u32 | payload length u64 | crc32c(payload) u32 | commit ts i64 | payload
// A record with a bad length or checksum ends the log (a torn write of an uncommitted record).
namespace creekdb::storage {

enum class WalOp : uint8_t {
    CATALOG = 1,  // the whole catalog after a DDL change
    CREATE_TABLE, // storage id, isRel
    DROP_TABLE,   // storage id
    ADD_COLUMN,   // storage id, property id, type, value for existing rows
    DROP_COLUMN,  // storage id, property id
    APPEND,       // storage id, start offset, packed rows (stored columns in layout order)
    UPDATE,       // storage id, column id, packed (sorted offsets, values)
    DELETE,       // storage id, packed (sorted live offsets)
    SEQUENCE,     // sequence id, current value
};

// Formats before 3: the checksum covers the payload only. Still read, also behind an upgrade.
constexpr uint32_t WAL_MAGIC = 0x4C415747; // "GWAL"
// Format 3: the checksum covers the length and the commit time too.
constexpr uint32_t WAL_MAGIC_TIMED = 0x4C415749;
constexpr uint32_t WAL_FILE_MAGIC = 0x48574747; // "GGWH": file header, holds the database id
// A commit record written without a checksum (enableChecksums = false, CFG-22).
constexpr uint32_t WAL_MAGIC_NO_CRC = 0x4C415748;

// A table copied off the GPU by cudf::pack, or read back from the log.
struct PackedTable {
    std::vector<uint8_t> metadata;
    std::vector<uint8_t> data;
    static PackedTable pack(const cudf::table_view& table);
    void write(catalog::BinaryWriter& writer) const;
    static PackedTable read(catalog::BinaryReader& reader);
    // Device copy; `view` points into `buffer`.
    struct Device {
        rmm::device_buffer buffer;
        cudf::table_view view;
    };
    Device toDevice() const;
};

class WalWriter {
public:
    // A disabled writer (in-memory database) records nothing: no device-to-host copies.
    // Past `limit` bytes the writer overflows: it drops its records and stops recording, and the
    // transaction commits by checkpoint instead of through the WAL (bulk loads).
    explicit WalWriter(bool enabled = true, uint64_t limit = UINT64_MAX)
        : enabled_(enabled), limit_(limit) {}
    bool overflowed() const { return overflowed_; }

    void catalog(const catalog::Catalog& catalog);
    void createTable(table_id_t table, bool isRel);
    void dropTable(table_id_t table);
    void addColumn(table_id_t table, property_id_t column, const LogicalType& type,
        const Value& value);
    void dropColumn(table_id_t table, property_id_t column);
    void append(table_id_t table, uint64_t startOffset, const cudf::table_view& rows);
    void update(table_id_t table, property_id_t column, const cudf::column_view& sortedOffsets,
        const cudf::column_view& values);
    void remove(table_id_t table, const cudf::column_view& sortedOffsets);
    void sequence(catalog::sequence_id_t sequence, int64_t value);

    size_t size() const { return writer_.buffer().size(); }
    bool empty() const { return writer_.buffer().empty(); }
    void truncate(size_t size) {
        if (!overflowed_) {
            writer_.buffer().resize(size);
        }
    }
    const std::vector<char>& bytes() const { return writer_.buffer(); }

private:
    bool recording() const { return enabled_ && !overflowed_; }
    void checkLimit();

    bool enabled_;
    uint64_t limit_;
    bool overflowed_ = false;
    catalog::BinaryWriter writer_;
};

// The WAL file of a database directory: a file header naming the database (ST-01, ST-18), then the
// commit records. A log with another database's id is refused.
class WalFile {
public:
    // Opens or creates `path` for appending; the caller has replayed the valid prefix (see
    // readAll) and truncated the file to it.
    WalFile(std::string path, const DatabaseId& id);
    ~WalFile();
    void appendCommit(int64_t commitTs, const std::vector<char>& payload, bool sync,
        bool checksum = true);
    // CW-03 group commit: several commit records, in this order, in one write and one sync. Either all of
    // them are in the log afterwards or none.
    void appendCommits(const std::vector<std::pair<int64_t, const std::vector<char>*>>& records, bool sync,
        bool checksum = true);
    // Syncs and records written through this file (group commit shows in their ratio).
    uint64_t syncs() const { return syncs_; }
    uint64_t size() const { return size_; } // bytes of commit records
    // The file was moved here while open.
    void renamedTo(std::string path) { path_ = std::move(path); }
    // Empties the log (after a checkpoint).
    void reset();

    struct Record {
        int64_t commitTs;
        std::vector<char> payload;
    };
    // Valid commit records of a log file and the byte length of that valid prefix (file header
    // included). A log of another database throws. A complete record with a bad checksum followed
    // by more data is corruption, not a torn tail: sets *corrupted when given (reading stops there
    // either way). Reads the whole file into memory: the torn-tail heuristics look ahead to the end of
    // the file, so the peak is about twice the log's size. With auto-checkpoints on the log stays near
    // checkpointWalBytes plus what commits while the background checkpoint runs; after failed checkpoints it
    // grows until one succeeds (backoff: StorageManager::requestAutoCheckpoint; review M6, KERN-B9).
    static std::vector<Record> readAll(const std::string& path, uint64_t& validBytes,
        const DatabaseId& id, bool* corrupted = nullptr, bool checkChecksums = true);

private:
    void writeFileHeader();
    // Cuts off what a failed append left; the log is unusable if that fails too.
    void undoAppend();

    std::string path_;
    DatabaseId id_;
    int fd_ = -1;
    // Written by whoever appends (under the manager's walMutex_: GPU commits, the CPU path's group-commit leader),
    // read by others under another lock (the checkpoint threshold, statistics): atomic (review 3, A-M5).
    std::atomic<uint64_t> size_{0};
    // A failed append could not be undone: nothing more may be acknowledged through this log.
    bool failed_ = false;
    std::atomic<uint64_t> syncs_{0};
};

} // namespace creekdb::storage
