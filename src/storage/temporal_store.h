#pragma once

#include <chrono>

#include <memory>

#include "storage/table_data.h"

// Storage internals of the temporal rows shared by StorageManager and the transaction code.
namespace creekdb::storage {

class StorageManager;

// TO-02: the commit time of the last change of any entity of a system-versioned table: every entity's
// last change is at or before it, from the zone maps of TX_FROM (main) and TX_TO (history).
int64_t lastChangeOfTable(const TableData& main, const TableData& hist);

// The main table `main` as it was at commit time `ts` (TE-02): rows that began later are not live;
// rows changed or deleted since hold the values of their version at ts, completed from the history
// store on the GPU. An entity whose last change is not after ts is read from the current store: its
// row stays where it is and a segment without any other stays shared with `main` (TO-02). `entry` is
// the table as of ts: its properties must all still exist in `main`. Visibility at ts is not stored:
// see Segment::asOf (TE-01).
std::shared_ptr<const TableData> rebuildTableAsOf(StorageManager& manager, const catalog::TableEntry& entry,
    const TableData& main, const TableData& hist, int64_t ts);

// `hist` without the versions that ended at or before `cutoff` (TK-09); nullptr when it holds none.
std::shared_ptr<const TableData> purgeHistoryBefore(StorageManager& manager, const catalog::TableEntry& entry,
    const TableData& hist, const catalog::Catalog& catalog, table_id_t id, int64_t cutoff);

// TK-08: `old` with the edges of `added` (their rel offsets are larger, `added` has at least as many
// vertices) at the ends of the segments; nullptr when that would break the (time, offset) order.
std::shared_ptr<temporal::TemporalGraph> appendToTemporalGraph(const temporal::TemporalGraph& old,
    const temporal::TemporalGraph& added);

// A time column (any time or integer type) as INT64 in its own unit: same bits for the 64-bit kinds,
// widened for days and smaller integers.
std::unique_ptr<cudf::column> timeAsInt64(const cudf::column_view& column);

// Crash injection for tests (CREEKDB_STORAGE_CRASH_AT=<point>, CREEKDB_STORAGE_CRASH_SKIP=<n>).
void storageCrashPoint(const char* point);
// Failure injection for tests: the next arrival at `point` throws std::bad_alloc ("" cancels). Points:
// the crash points and commit_build_state (the host allocations of a commit, before its log record).
void storageFailAt(const std::string& point);
// The next arrival at `point` waits until storageResume(); storagePaused says whether one has arrived.
void storagePauseAt(const std::string& point);
bool storagePaused(std::chrono::milliseconds wait);
void storageResume();

// +/- infinity of a valid-time column type.
Value validTimeBound(const LogicalType& type, bool max);

} // namespace creekdb::storage
