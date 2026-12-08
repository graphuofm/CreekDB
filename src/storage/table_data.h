#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <list>
#include <map>
#include <string>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include <cudf/column/column.hpp>

#include "catalog/catalog.h"
#include "storage/buffer_manager.h"
#include "storage/page_file.h"
#include "storage/row_versions.h"
#include "storage/transaction.h"

namespace creekdb::graph {
struct Topology;
}
namespace creekdb::temporal {
struct TemporalGraph;
class ShortcutTable;
}

// Internal representation of table data. Everything here is immutable once published: a write
// builds new segments / tables that share the unchanged chunks with the old ones (copy on write at
// chunk granularity), and a transaction's snapshot is just a pointer to a DatabaseState.
namespace creekdb::storage {

struct CompressedTemporalGraph;
struct SecondaryIndex;
struct PersistedSecondaryIndex;

// TE-01: columns of every offset of a segment, not copied; valid while `owner` is held.
struct SegmentColumns {
    std::vector<cudf::column_view> views;
    cudf::size_type rows = 0;
    std::shared_ptr<const void> owner;
};

// Internal column: BOOL8, true for live rows. Absent when every row of the segment is live.
constexpr property_id_t LIVE_COLUMN = 0xFFFFFFFE;
// TE-01: BOOL8 for a scan that applies AS OF itself: on a segment rebuilt for AS OF (Segment::asOf) which
// offsets are live apart from the time test; on other segments the same as LIVE_COLUMN.
constexpr property_id_t BASE_LIVE_COLUMN = 0xFFFFFFFD;

// History store of a system-versioned table (guide/10 TK-03): one more TableData per node table /
// rel pair, in DatabaseState::tables under historyId(id). Its rows are old versions, appended at
// commit in ascending TX_TO, so WAL replay, checkpoints and GC treat it like any table.
constexpr table_id_t HISTORY_ID_BIT = catalog::HISTORY_TABLE_IDS;
constexpr table_id_t historyId(table_id_t table) {
    return table | HISTORY_ID_BIT;
}
constexpr bool isHistoryId(table_id_t table) {
    return (table & HISTORY_ID_BIT) != 0;
}
// History columns besides TX_FROM, TX_TO, SRC, DST and the properties.
constexpr property_id_t ENTITY_COLUMN = 0xFFFFFF06; // INT64 offset of the row in the main table
// INT64 bit set: bit p says this version stores property id p (p < 63; higher ids are always
// stored). A stored NULL is a real NULL; an unstored column has the value of the next newer version
// (backward delta). All bits set (-1) is an anchor: the complete row.
constexpr property_id_t MASK_COLUMN = 0xFFFFFF07;
constexpr int64_t ANCHOR_MASK = -1;

struct StoredColumn {
    property_id_t id;
    LogicalType type;
};

struct Segment {
    uint64_t startOffset = 0;
    cudf::size_type numOffsets = 0;
    cudf::size_type numRows = 0; // live
    std::map<property_id_t, std::shared_ptr<const ColumnChunk>> columns;
    // Which offsets are live in this segment version; read them through liveMask(). Both empty when
    // all are. liveChunk: BOOL8, exact for this version (from a file, or made by a checkpoint, which
    // then drops `versions`; so these are written once while readers run, by atomic store).
    // versions, visibleVersion: GM-06, shared with the other versions of the segment.
    mutable std::shared_ptr<const ColumnChunk> liveChunk;
    mutable std::shared_ptr<RowVersions> versions;
    int32_t visibleVersion = 0;
    // TE-01, only in states rebuilt for AS OF SYSTEM TIME: an offset is visible iff baseLive AND
    // TX_FROM <= asOf AND (TX_TO IS NULL OR asOf < TX_TO). No mask of that is stored: a scan tests it in
    // its own kernel (BASE_LIVE_COLUMN), liveMask() computes it for the other readers.
    std::shared_ptr<const ColumnChunk> baseLive;
    std::optional<int64_t> asOf;

    const ColumnChunk& column(property_id_t id) const;
    // BOOL8 over the offsets, pinned while held; null when every offset is live.
    std::shared_ptr<const cudf::column> liveMask() const;
};

// Primary-key index of a node table version: live keys sorted, with their offsets.
struct PkIndex {
    std::unique_ptr<cudf::column> keys;
    std::unique_ptr<cudf::column> offsets; // INT64
    // WITHOUT OVERLAPS tables (TK-04): the start of each version; keys sort by (key, start), so the
    // index is the key -> version list map, each list ordered by start. Null otherwise.
    std::unique_ptr<cudf::column> validFrom;
};

// What a statement / transaction wrote to a temporal table, for the commit (TU-06, TV-06). Offsets
// are INT64, sorted; shared with savepoints.
struct WriteTrack {
    std::map<property_id_t, std::vector<std::shared_ptr<const cudf::column>>> updated;
    std::vector<std::shared_ptr<const cudf::column>> deleted;
};
using WriteTracks = std::map<table_id_t, WriteTrack>;

// A primary-key index on pages (IX-01, ST-16): sorted keys (fixed-width bytes, or for strings the
// cuDF offsets, with the characters in a separate overflow array whose long values span pages) and
// the node offsets. Loaded straight into GPU columns on first use, without touching the segments.
struct PersistedPkIndex {
    std::shared_ptr<PageFile> file;
    cudf::data_type keyType;
    DiskArray::Ref keys;
    DiskArray::Ref chars;
    DiskArray::Ref offsets;
    uint64_t numKeys = 0;
    // WITHOUT OVERLAPS (TK-04): PkIndex::validFrom, its validity as BOOL8 when some are NULL.
    bool hasValidFrom = false;
    cudf::data_type validFromType{cudf::type_id::EMPTY};
    DiskArray::Ref validFrom;
    DiskArray::Ref validFromValid;
    // Set when a checkpoint gives the pages back: a later one may overwrite them, so a reader on an
    // older snapshot that has not loaded the index yet must build it from its segments instead.
    std::shared_ptr<std::atomic<bool>> pagesFreed = std::make_shared<std::atomic<bool>>(false);
};

// What one write changed in a table, for indexes over it (Transaction::changesSince). A chain of
// these leads back through the table's versions; a change nothing recorded (DDL, valid-time
// rewrites, a chain grown too long) ends it, which reads as "rebuild".
struct TableChange {
    uint64_t fromVersion = 0; // TableData::version this change applies to
    uint64_t insertedFrom = 0; // offsets [insertedFrom, insertedTo) were inserted
    uint64_t insertedTo = 0;
    std::shared_ptr<const cudf::column> deleted; // INT64 offsets
    property_id_t updatedProperty = catalog::INVALID_PROPERTY_ID;
    std::shared_ptr<const cudf::column> updated; // INT64 offsets
    std::shared_ptr<const TableChange> previous;
    uint64_t rowsInChain = 0;
    uint64_t links = 1; // changes in the chain: CW-04 merges add one per table every few milliseconds
};

struct TableData {
    table_id_t id = catalog::INVALID_TABLE_ID;
    uint64_t version = 0; // unique over all table versions of the process
    // CW6 / O2: the version plans depend on. A GPU write makes a new one (= version); a merge of CPU commits
    // (Transaction::applyDelta) carries the old one, so the plan cache keeps its plans while small writes flow.
    mutable uint64_t planVersion = 0; // mutable: set after the table operation made the version, like the caches
    mutable std::shared_ptr<const TableChange> changes;
    bool isRel = false;
    uint64_t numOffsets = 0;
    uint64_t numRows = 0;
    std::vector<std::shared_ptr<const Segment>> segments;

    // Derived structures, built on demand and cached with this version.
    mutable std::mutex cacheMutex;
    mutable std::shared_ptr<const PkIndex> pkIndex;
    // The same index on pages, when the current manifest has it for this version.
    mutable std::shared_ptr<const PersistedPkIndex> persistedPk;
    // (FROM node count, TO node count) -> CSR / CSC; a few entries for snapshots that see
    // different node counts with the same rels.
    mutable std::map<std::pair<int64_t, int64_t>, std::shared_ptr<const graph::Topology>> topologies;
    // KERN-B7, rel tables: a topology of an earlier version that only appends, deletes and property updates led from to this one. Every
    // rel live here at an offset below incidenceCovered is in it, with the same ends; it may also hold rels
    // deleted since. Finds the rels of nodes being deleted (relsTouching) and is the base topologyOf merges
    // the appended rels into (KERN-B2). Carried by appendRows, markDeleted and property updates.
    mutable std::shared_ptr<const graph::Topology> incidence;
    mutable uint64_t incidenceCovered = 0;
    // (time column, weight column, vertex count) -> T-CSR, with the rels it covers (TK-01). After an
    // append the previous version's T-CSR stays here as a base: the rows past `coveredOffsets` are
    // the staged events, merged in by the next read that needs the graph (TK-08, ST-T5).
    struct CachedTemporalGraph {
        std::shared_ptr<const temporal::TemporalGraph> graph;
        uint64_t coveredOffsets = 0;
        // ST-T7: while idle, instead of `graph`.
        std::shared_ptr<const CompressedTemporalGraph> compressed;
    };
    using TemporalGraphKey = std::tuple<property_id_t, property_id_t, int64_t>;
    mutable std::map<TemporalGraphKey, CachedTemporalGraph> temporalGraphs;
    mutable std::map<TemporalGraphKey, CachedTemporalGraph> temporalGraphBases;
    // IX-T1, IX-T2: the temporal shortcut table of this version, and a base from before an append.
    mutable std::shared_ptr<const temporal::ShortcutTable> temporalShortcuts;
    mutable std::shared_ptr<const temporal::ShortcutTable> temporalShortcutBase;
    mutable uint64_t temporalShortcutCovered = 0;
    mutable std::shared_ptr<const cudf::column> versionRepresentatives; // see Transaction
    // TK-07: snapshot CSRs of this version, most recently used first.
    using SnapshotKey = std::tuple<std::string, int64_t, int64_t>; // time, FROM count, TO count
    mutable std::list<std::pair<SnapshotKey, std::shared_ptr<const graph::Topology>>> snapshotTopologies;
    // TE-01: the valid time of the rels in the order of a topology: (FROM count, TO count, backward) ->
    // two INT64 columns, NULLs as +infinity.
    mutable std::map<std::tuple<int64_t, int64_t, bool>, std::shared_ptr<const cudf::table>> validTimesInCsrOrder;
    // (TK-10) number of buckets -> statistics.
    mutable std::map<int, TemporalTableStatistics> temporalStatistics;
    // Planner estimates of a column over the live rows (KERN-O11 / GPU-A4). Writes carry them to the next
    // version and count the rows they changed; they are recomputed once that count reaches the rows the
    // estimate was made over (a factor of two, as the plan cache's rule; at least ESTIMATE_MIN_ROWS, so an
    // estimate of an empty table lasts a few rows). A recompute reads exact chunk statistics.
    // Estimates only: nothing that decides a result reads them (zone maps read the exact chunk statistics).
    static constexpr uint64_t ESTIMATE_MIN_ROWS = 8;
    template <typename T>
    struct Estimate {
        T value{};
        uint64_t rowsAt = 0;  // live rows when computed
        uint64_t changed = 0; // rows inserted, deleted or (for this column) updated since
        bool fresh() const { return changed < std::max<uint64_t>(rowsAt, ESTIMATE_MIN_ROWS); }
    };
    mutable std::map<property_id_t, Estimate<uint64_t>> distinctEstimates; // distinct values
    mutable std::map<property_id_t, Estimate<ColumnStats>> columnEstimates; // min / max / nulls
    // Copies the estimates that stay fresh after `changedRows` rows changed: of every column, or only of
    // `column` when it is given (an update). Locks `from.cacheMutex`.
    void carryEstimatesFrom(const TableData& from, uint64_t changedRows,
        property_id_t column = catalog::INVALID_PROPERTY_ID) const;
    // IX-10..IX-12 (secondary_index.h), by key columns: the latest index known for this version or an
    // earlier one (SecondaryIndex::version says which), and the one on pages.
    mutable std::map<std::vector<property_id_t>, std::shared_ptr<const SecondaryIndex>> secondaryIndexes;
    mutable std::map<std::vector<property_id_t>, std::shared_ptr<const PersistedSecondaryIndex>> persistedSecondary;

    // Copy without the caches.
    std::shared_ptr<TableData> clone() const;
    // TE-01: the system time of the segments rebuilt for AS OF; empty when no segment was.
    std::optional<int64_t> rebuiltAsOf() const;
};

// The catalogs of a database with transaction-time history, by the commit time they took effect:
// AS OF SYSTEM TIME binds against the schema of that time.
using CatalogLog = std::vector<std::pair<int64_t, std::shared_ptr<const catalog::Catalog>>>;

struct DatabaseState {
    int64_t commitTs = 0;
    std::shared_ptr<const catalog::Catalog> catalog;
    // Node tables and rel FROM-TO pairs by storage id, and the history stores (historyId).
    std::map<table_id_t, std::shared_ptr<const TableData>> tables;
    std::shared_ptr<const CatalogLog> catalogLog;
    // Versions that ended at or before this time were removed by retention (TD-09, TK-09).
    int64_t historyCutoff = INT64_MIN;
};

// Stored columns of a node table / rel FROM-TO pair, in storage order: for rels SRC, DST first,
// then the properties in declaration order, then TX_FROM, TX_VERSION for system-versioned tables
// (TX_TO of a main row is NULL and not stored). A history store: ENTITY, TX_FROM, TX_TO, MASK, then
// SRC, DST, the properties.
std::vector<StoredColumn> storedColumns(const catalog::Catalog& catalog, table_id_t table);
// Type and name of a readable column (property or hidden).
LogicalType columnType(const catalog::TableEntry& entry, property_id_t column);
std::string columnName(const catalog::TableEntry& entry, property_id_t column);
// The catalog entry that defines a storage id (node table or the rel table owning the pair).
const catalog::TableEntry& entryOf(const catalog::Catalog& catalog, table_id_t storageId);

} // namespace creekdb::storage
