#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>

#include "catalog/catalog.h"
#include "common/cudf_types.h"
#include "creekdb/value.h"
#include "storage/copy_options.h"
#include "storage/internal_id.h"
#include "storage/row_versions.h"

namespace creekdb::graph {
struct Topology;
}
namespace creekdb::temporal {
struct TemporalGraph;
class ShortcutTable;
}

// A transaction is the only way to read or write table data. Every read sees one consistent
// snapshot: the state committed when the transaction began, plus (in a write transaction) the
// transaction's own changes so far, statement by statement (TR-03, TR-04, TR-11). There is at most
// one write transaction at a time and any number of readers (TR-03, TR-05).
//
// Tables are addressed by storage id: a node table's id, or the id of one FROM-TO pair of a rel
// table (catalog::RelConnection::id). Columns are addressed by property id, plus the hidden
// columns below. All row data lives on the GPU: every read returns cuDF columns allocated with
// gpu::memoryResource() on gpu::stream(), and every write takes cuDF columns.
namespace creekdb::storage {

class StorageManager;
struct DatabaseState;
class Transaction;
struct DeltaBatch;
struct TableData;
struct SegmentColumns;
struct WriteTrack;
class WalWriter;

// Hidden columns, readable like properties.
constexpr property_id_t ID_COLUMN = 0xFFFFFF00;  // INTERNAL_ID of the row ("_ID")
constexpr property_id_t SRC_COLUMN = 0xFFFFFF01; // rels: INTERNAL_ID of the FROM node ("_SRC")
constexpr property_id_t DST_COLUMN = 0xFFFFFF02; // rels: INTERNAL_ID of the TO node ("_DST")
// System-versioned tables (TD-06): commit time that created the row version and that ended it
// (INT64 microseconds; TX_TO is NULL while the version is current: NULL end = +infinity, guide/10
// principle 1). TIMESTAMP columns. A write transaction's own uncommitted rows have TX_FROM NULL until
// commit.
constexpr property_id_t TX_FROM_COLUMN = 0xFFFFFF03; // "_TX_FROM"
constexpr property_id_t TX_TO_COLUMN = 0xFFFFFF04;   // "_TX_TO"
constexpr property_id_t TX_VERSION_COLUMN = 0xFFFFFF05; // "_TX_VERSION": versions of the row so far

// Rows of a table are stored in segments of 2^segmentSizeLog2 offsets (StorageConfig); segment i
// holds offsets [i << log2, (i + 1) << log2). Deleted rows keep their offset.
struct SegmentInfo {
    uint64_t startOffset = 0;
    uint64_t numOffsets = 0; // offsets present in the segment, deleted ones included
    uint64_t numRows = 0;    // live rows
};

// Statistics of one column in one segment (ST-07, GM-05) or a whole table (ST-15). min / max are
// NULL when the type has no order (nested types) or every value is NULL. Deleted rows may still be
// counted (the stats are a superset, which is what zone-map pruning needs).
struct ColumnStats {
    Value min;
    Value max;
    uint64_t nullCount = 0;
    uint64_t distinctCount = 0; // exact per segment; estimate per table
};

struct TableStatistics {
    uint64_t numRows = 0;    // live rows
    uint64_t numOffsets = 0; // offsets allocated
    std::vector<std::pair<property_id_t, ColumnStats>> columns;
};

// Time statistics of a table with EVENT TIME or VALID TIME (TK-10), for the temporal cost model.
struct TemporalTableStatistics {
    bool hasTime = false;
    int64_t minTime = 0, maxTime = 0; // of the time column (EVENT TIME, else valid from), in its unit
    int64_t bucketWidth = 1;
    std::vector<int64_t> bucketRows; // live rows per bucket [minTime + i * width, ...)
    // versions per entity -> entities: WITHOUT OVERLAPS keys, or rows of a system-versioned table.
    std::map<int64_t, int64_t> versionsPerEntity;
    // Event rate: rateHistogram[b] = buckets holding [2^b, 2^(b+1)) rows; empty buckets not counted.
    std::vector<int64_t> rateHistogram;
};

enum class TransactionMode : uint8_t { READ_ONLY, READ_WRITE };

// KERN-B8 / G-8: how long an explicit write transaction has run no statement (StorageManager::watchIdle).
// Lock order: `mutex` before StorageManager's own mutex.
struct IdleWatch {
    std::mutex mutex;
    Transaction* txn = nullptr;           // cleared by ~Transaction, under `mutex`
    std::atomic<bool> busy{false};        // a statement of its connection is running
    std::atomic<int64_t> idleSinceNs{0};  // steady_clock, when the last statement ended
    bool rolledBack = false;              // by idle_in_transaction_timeout, under `mutex`
    int64_t timeoutMs = 0;                // the timeout that rolled it back
};

// Comparison of a column with a constant, for zone-map pruning (GM-05).
enum class CompareOp : uint8_t { EQ, NE, LT, LE, GT, GE, IS_NULL, IS_NOT_NULL };

struct MergeResult {
    std::unique_ptr<cudf::column> offsets; // INT64: the node each input row matched or created
    std::unique_ptr<cudf::column> created; // BOOL8: true for the row that created its node
};

// One segment of one column as STORAGE_INFO / BM_INFO show it (ST-17, GM-13).
struct ChunkInfo {
    table_id_t table;
    uint32_t segment;
    property_id_t column;
    uint64_t version;
    uint64_t numRows;
    bool onGpu;
    uint64_t gpuBytes;
    std::string file; // empty while only in memory (not checkpointed)
    std::string encoding; // of the copy in GPU memory (GM-03)
};

struct CopyResult {
    uint64_t rowsCopied = 0;
    std::vector<CopyWarning> warnings;
};

// GM-14: the GPU a segment belongs on, out of numDevices: segments in turn, each table starting on
// a different card, so that columns of one segment stay together.
int segmentDevice(table_id_t table, uint32_t segment, int numDevices);

class Transaction {
public:
    ~Transaction();
    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;

    uint64_t id() const { return id_; }
    TransactionMode mode() const { return mode_; }
    bool isReadOnly() const { return mode_ == TransactionMode::READ_ONLY; }
    // Commit time (microseconds since the epoch, TV-01) of the snapshot being read.
    int64_t snapshotTs() const;
    // False after commit / rollback.
    bool isActive() const { return active_; }

    // The schema as this transaction sees it (its own DDL included).
    const catalog::Catalog& catalog() const;

    // ======================= reads (node tables and rel FROM-TO pairs) =======================

    // Offsets allocated so far (max offset + 1), deleted rows included: the vertex count of a
    // node table for cuGraph.
    uint64_t numOffsets(table_id_t table) const;
    uint64_t numRows(table_id_t table) const; // live rows
    uint32_t numSegments(table_id_t table) const;
    uint32_t segmentSizeLog2() const;
    SegmentInfo segmentInfo(table_id_t table, uint32_t segment) const;
    // exact = false: what zone maps use (folded by writes, a superset); true: recomputed from the data.
    ColumnStats columnStats(table_id_t table, uint32_t segment, property_id_t column, bool exact = false) const;
    TableStatistics statistics(table_id_t table) const;
    // Planner statistics of one stored column over the table (KERN-O11 / GPU-A4): computed for the
    // column asked only, kept across writes while the rows changed since stay below the rows they were
    // computed over (TableData::Estimate). Approximate: for estimates, never for results. nullopt when
    // the column is not stored.
    std::optional<ColumnStats> estimatedColumnStats(table_id_t table, property_id_t column) const;
    // Estimated distinct non-NULL values of a column over the live rows (exact for one segment when
    // computed; kept across writes as estimatedColumnStats).
    uint64_t distinctCount(table_id_t table, property_id_t column) const;
    // PL-62: the fraction of the column's rows whose chunks are in GPU memory (1 for an empty table).
    double residentFraction(table_id_t table, property_id_t column) const;
    // Segments whose zone map admits `column op value` (GM-05): the others hold no matching row
    // and need not be scanned. EQ / NE / LT / LE / GT / GE take a value of the column's type.
    std::vector<uint32_t> segmentsMatching(table_id_t table, property_id_t column, CompareOp op,
        const Value& value = Value()) const;
    std::vector<ChunkInfo> storageInfo(table_id_t table) const;
    // GM-08: starts loading these columns of these segments (all segments when empty) into GPU
    // memory in the background; a later readSegment finds them resident. Returns at once.
    void prefetch(table_id_t table, const std::vector<property_id_t>& columns,
        const std::vector<uint32_t>& segments = {}) const;

    // The live rows of one segment, in offset order, with the given columns (properties and
    // hidden columns, in the order given). Column names are the property names and "_ID", "_SRC",
    // "_DST", "_TX_FROM", "_TX_TO"; types are the logical types (hidden ones INTERNAL_ID / INT64).
    // A segment of a table that does not fit in GPU memory is loaded on demand (GM-09): scanning
    // segment by segment keeps the working set at about one segment.
    Chunk readSegment(table_id_t table, uint32_t segment,
        const std::vector<property_id_t>& columns) const;
    // TE-01: for a scan with its own visibility kernel: every offset of a segment, not copied.
    SegmentColumns segmentColumns(table_id_t table, uint32_t segment, const std::vector<property_id_t>& columns) const;
    // TE-01, TO-02: the system time this version of the table was rebuilt for; empty when it is read
    // from the current store as it is (its last change is not after that time).
    std::optional<int64_t> rebuiltAsOf(table_id_t table) const;
    // Rows at the given positions, in the same order. `rows` is INT64 offsets within the table or
    // INTERNAL_ID (the table bits are ignored); a NULL position gives a row of NULLs. Positions of
    // deleted rows return their last values. Throws RuntimeException for positions out of range.
    Chunk gather(table_id_t table, const cudf::column_view& rows,
        const std::vector<property_id_t>& columns) const;

    // What changed in a table since one of its versions, for indexes that update themselves
    // instead of rebuilding (FTS, vector). tableVersion identifies the current version; changesSince
    // gives the rows inserted, deleted and updated since `version` (several entries when several
    // statements wrote), or nullopt when that is no longer known and the index must be rebuilt.
    struct RowChanges {
        std::vector<std::pair<uint64_t, uint64_t>> inserted; // offset ranges [first, last)
        std::vector<std::shared_ptr<const cudf::column>> deleted; // INT64 offsets
        std::vector<std::pair<property_id_t, std::shared_ptr<const cudf::column>>> updated;
    };
    uint64_t tableVersion(table_id_t table) const;
    std::optional<RowChanges> changesSince(table_id_t table, uint64_t version) const;
    // CW6 / O2: the version the plan cache compares: new after GPU writes and DDL, unchanged by merges of CPU
    // writes (their rows change no plan; statistics drift by less than cpu_write_threshold rows per commit).
    uint64_t planVersion(table_id_t table) const;
    // KERN-O1 / O2: what the plan cache compares per table a plan read: planVersion and the live rows;
    // nullopt for a table without data. Not recorded by recordReads.
    struct PlanState {
        uint64_t version = 0;
        uint64_t rows = 0;
    };
    std::optional<PlanState> planState(table_id_t table) const;
    // KERN-O1: while recording, every table whose data this transaction is asked for (tables without data
    // too) is noted: the plan cache learns which tables a statement's planning and execution read.
    // recordReads(true) forgets what an earlier recording noted. The record belongs to the transaction and
    // lives as long as it, so a worker thread still running after recordReads(false) writes into live
    // memory (at worst a table too many in a later record).
    struct TableReads {
        std::array<std::atomic<uint64_t>, 1024> bits{}; // one per storage id (table_id_t is 16 bits)
        void add(table_id_t table) {
            auto& word = bits[table >> 6];
            const uint64_t bit = uint64_t{1} << (table & 63);
            if (!(word.load(std::memory_order_relaxed) & bit)) { // seen: no write, so workers do not contend
                word.fetch_or(bit, std::memory_order_relaxed);
            }
        }
    };
    void recordReads(bool on) const;
    std::vector<table_id_t> recordedReads() const; // sorted; call after recordReads(false)

    // IX-10..IX-12 (storage/secondary_index.h): the sorted index over `columns` of a node table or rel
    // FROM-TO pair, kept with the table version and brought up to date after writes. `equal` holds values
    // of the first key columns, `lower` / `upper` bounds on the next one (null: open); a probe with a NULL
    // matches nothing. Returns (probe INT32, offset INT64) of the live rows that match, by probe.
    struct IndexRange {
        cudf::table_view equal;
        const cudf::column_view* lower = nullptr;
        const cudf::column_view* upper = nullptr;
        bool lowerInclusive = true;
        bool upperInclusive = true;
        cudf::size_type numProbes = 0;
    };
    std::unique_ptr<cudf::table> lookupIndex(table_id_t table, const std::vector<property_id_t>& columns,
        const IndexRange& range) const;
    // CREATE INDEX: builds it now rather than at the first lookup.
    void buildIndex(table_id_t table, const std::vector<property_id_t>& columns) const;
    // CN-01..CN-03: live rows inserted, or updated in one of `columns` (in any column when empty), since an
    // earlier version of the table (tableVersion): INT64 offsets, sorted. Every live row when the change log
    // does not reach back that far.
    std::unique_ptr<cudf::column> changedRows(table_id_t table, uint64_t sinceVersion,
        const std::vector<property_id_t>& columns) const;
    // Throw RuntimeException naming the constraint and the value: two live rows share the values of
    // `columns`, none NULL, and one is among `rows` (INT64 offsets) / a row among `rows` has `column` NULL.
    void checkUnique(table_id_t table, const std::vector<property_id_t>& columns, const cudf::column_view& rows,
        const std::string& constraint) const;
    void checkNotNull(table_id_t table, property_id_t column, const cudf::column_view& rows,
        const std::string& constraint) const;

    // GM-14: which GPU each segment of a table is placed on.
    std::vector<std::pair<uint32_t, int>> gpuPlacement(table_id_t table, int numDevices) const;

    // Node table primary-key index (IX-01, IX-02): the INT64 offset of the live node whose key
    // equals each key, NULL where there is none (or the key is NULL). `keys` must have the cuDF
    // type of the key property.
    std::unique_ptr<cudf::column> lookupPrimaryKey(table_id_t nodeTable,
        const cudf::column_view& keys) const;

    // Every live row of each key: (key INT32 = position in `keys`, offset INT64), ordered by key
    // position. For WITHOUT OVERLAPS tables, where a key has one row per valid-time version (TD-04);
    // lookupPrimaryKey returns one of them.
    std::unique_ptr<cudf::table> lookupPrimaryKeyAll(table_id_t nodeTable,
        const cudf::column_view& keys) const;

    // A WITHOUT OVERLAPS table's rows of one key are one entity to anything that walks over time (T_*,
    // temporal paths): for every offset, INT64, the offset of its key's first version (itself for a
    // deleted row). nullptr for other tables.
    std::shared_ptr<const cudf::column> versionRepresentatives(table_id_t nodeTable) const;

    // CSR (by FROM node) and CSC (by TO node) of the live rels of a FROM-TO pair (GM-04), built on
    // the GPU and cached per table version. indices are node offsets in the TO / FROM table,
    // edgeIds rel offsets in this pair. numSources covers every allocated node offset.
    std::shared_ptr<const graph::Topology> topology(table_id_t relConnection) const;
    // T-CSR (both directions, segments sorted by (time, rel offset)) of a FROM-TO pair whose FROM
    // and TO table are the same, keyed by `timeColumn` (default: the table's EVENT TIME), weighted by
    // `weightColumn` if given. Built on the GPU once and kept with the table version, so it always
    // matches this snapshot and every query shares it (TK-01, ST-T6); after appends only the new
    // events are sorted and merged in (TK-08, ST-T5). eid = INTERNAL_ID of the rel; vertices = node
    // offsets. Rels without a time are left out. nullptr when the time or weight column has a type
    // the T-CSR cannot read directly (or NULL weights): the caller builds its own.
    std::shared_ptr<const temporal::TemporalGraph> temporalGraph(table_id_t relConnection,
        property_id_t timeColumn = catalog::INVALID_PROPERTY_ID,
        property_id_t weightColumn = catalog::INVALID_PROPERTY_ID) const;

    // Device bytes of the T-CSRs kept for this pair (ST-T7: small while idle and compressed).
    uint64_t temporalGraphBytes(table_id_t relConnection) const;

    // IX-T1, IX-T2: the shortcut table of a pair with a temporal shortcut index, kept with the table
    // version and extended by appends; nullptr when the pair has no such index.
    std::shared_ptr<const temporal::ShortcutTable> temporalShortcuts(table_id_t relConnection) const;

    // TK-07: the CSR and CSC of the rels of a pair valid at `time` (of the valid-time column's type), on
    // the GPU, cached by (time, table version): repeated analyses at a common time share it. nullptr
    // when the pair has no VALID TIME of that type.
    std::shared_ptr<const graph::Topology> snapshotTopology(table_id_t relConnection, const Value& time) const;
    // TE-01: (start, end) of each rel's valid time in the order of topology()'s CSR, or CSC when backward:
    // two INT64 columns, NULLs as +infinity, cached with the table version. nullptr: no valid time.
    std::shared_ptr<const cudf::table> validTimesInCsrOrder(table_id_t relConnection, bool backward) const;

    // ======================= writes (READ_WRITE only) =======================
    // Each call applies at once to this transaction's state: later reads in the transaction see
    // it. Nothing is visible to other transactions before commit. Every write is logged for the
    // WAL and becomes durable at commit (TR-07, TR-15).

    // Appends nodes (OP-24, OP-28). `columns[i]` gives the values of property `properties[i]`;
    // properties not listed get their default value (PropertyDefinition::defaultValue) and SERIAL
    // properties not listed get the next serial numbers. Value columns must have the cuDF type of
    // their property (toCudfType). Checks the primary key: not NULL, unique within the batch and
    // against existing live nodes (RuntimeException otherwise); for WITHOUT OVERLAPS tables, the
    // valid times of the rows of one key must not overlap instead (TU-04). Returns the INT64
    // offsets of the new nodes, in input order.
    std::unique_ptr<cudf::column> insertNodes(table_id_t nodeTable,
        const std::vector<property_id_t>& properties, const cudf::table_view& columns);
    // `numRows` nodes with every property at its default (SERIAL / DEFAULT nextval('s') draw from
    // their sequence): CREATE (:T) and COPY into a table without copyable columns.
    std::unique_ptr<cudf::column> insertNodes(table_id_t nodeTable, cudf::size_type numRows);

    // Appends rels of one FROM-TO pair (OP-24, OP-28). `src` / `dst` are INT64 offsets or
    // INTERNAL_IDs of live nodes in the pair's FROM / TO tables; NULL endpoints are an error.
    // Checks the ONE side(s) of the multiplicity. Returns the INT64 rel offsets.
    std::unique_ptr<cudf::column> insertRels(table_id_t relConnection,
        const cudf::column_view& src, const cudf::column_view& dst,
        const std::vector<property_id_t>& properties, const cudf::table_view& columns);

    // Valid time (guide/10 §5). FOR PORTION OF VALID TIME FROM `from` TO `to` on version rows of a
    // table with VALID TIME (nodes or a rel FROM-TO pair): every listed live row whose [vf, vt)
    // overlaps [from, to) is split as SQL:2011 says: the parts before `from` and after `to` become
    // new rows with the old values, the part inside gets values[i] for `property` (TU-02) or is
    // deleted (TU-03). Rows not overlapping are untouched. `from` / `to` have the valid-time column
    // type; a NULL `to` is unbounded (a NULL vt is +infinity). WITHOUT OVERLAPS is checked after.
    void updatePortion(table_id_t table, const cudf::column_view& rows, property_id_t property,
        const cudf::column_view& values, const Value& from, const Value& to);
    void deletePortion(table_id_t table, const cudf::column_view& rows, const Value& from,
        const Value& to);

    // MERGE on the primary key (OP-27): rows whose key exists get that node; the others create one
    // node per distinct key, from the first row with that key. `properties` must contain the
    // primary key. ON MATCH / ON CREATE SET are updateProperty calls on the returned offsets.
    MergeResult mergeNodes(table_id_t nodeTable, const std::vector<property_id_t>& properties,
        const cudf::table_view& columns);

    // SET (OP-25): row rows[i] gets values[i]; NULL positions are skipped; when a position
    // appears several times the last one wins. Primary keys cannot be updated.
    void updateProperty(table_id_t table, const cudf::column_view& rows, property_id_t property,
        const cudf::column_view& values);

    // DELETE (OP-26). Nodes that still have rels fail with RuntimeException unless `detach`, in
    // which case their rels in every FROM-TO pair touching the table are deleted too. Rows already
    // deleted and NULL positions are ignored. Returns the number of rows deleted.
    uint64_t deleteNodes(table_id_t nodeTable, const cudf::column_view& rows, bool detach);
    uint64_t deleteRels(table_id_t relConnection, const cudf::column_view& rows);

    // nextval (TR-18): `count` consecutive values of a sequence as an INT64 column. Values handed
    // out are not returned on rollback. currval: the last value handed out (throws if none).
    std::unique_ptr<cudf::column> nextValues(catalog::sequence_id_t sequence, uint64_t count);
    int64_t currentValue(catalog::sequence_id_t sequence) const;
    // Sets the last value handed out (IMPORT DATABASE restores a sequence's position).
    void setSequenceValue(catalog::sequence_id_t sequence, int64_t value);

    // COPY FROM (OP-28, CY-35, CY-36): appends the rows of the files to a node table or to a rel
    // table. Node files hold the properties in declaration order (or `properties`, when given);
    // rel files hold FROM key, TO key, then the properties. For a rel table with several FROM-TO
    // pairs, `relConnection` picks the pair. Files are parsed on the GPU; with ignoreErrors the
    // bad rows are skipped and returned as warnings.
    CopyResult copyFrom(table_id_t table, const std::vector<std::string>& files,
        const ReadOptions& options, const std::vector<property_id_t>& properties = {},
        table_id_t relConnection = catalog::INVALID_TABLE_ID);
    // COPY FROM a computed batch (COPY ... FROM (subquery), CY-37, or a client DataFrame): the
    // same row layout as files.
    CopyResult copyFrom(table_id_t table, const cudf::table_view& rows,
        const std::vector<property_id_t>& properties = {},
        table_id_t relConnection = catalog::INVALID_TABLE_ID, bool ignoreErrors = false,
        const std::string& source = "");

    // COPY ... (CHANGELOG = true, TU-08): rows are (op, time, columns as COPY takes them), op one of
    // INSERT / UPDATE / DELETE (first letter counts). A system-versioned table gets the whole history
    // directly: each insert and update a version from its time to the next change of that key, with
    // that transaction time, so AS OF answers for the past of the log. Keys must be new to the table.
    CopyResult copyChangelog(table_id_t table, const std::vector<std::string>& files, const ReadOptions& options,
        const std::vector<property_id_t>& properties = {}, table_id_t relConnection = catalog::INVALID_TABLE_ID);
    CopyResult copyChangelog(table_id_t table, const cudf::table_view& rows,
        const std::vector<property_id_t>& properties = {}, table_id_t relConnection = catalog::INVALID_TABLE_ID);

    // ---- DDL (OP-30). These change the catalog and the stored data together. Metadata-only
    // changes (rename, comment, sequences, types, macros, indexes) go through catalogForWrite().
    catalog::Catalog& catalogForWrite();
    table_id_t createNodeTable(catalog::NodeTableDefinition definition);
    table_id_t createRelTable(catalog::RelTableDefinition definition);
    void dropTable(table_id_t table);
    // Existing rows get property.defaultValue.
    property_id_t addProperty(table_id_t table, catalog::PropertyDefinition property);
    void dropProperty(table_id_t table, property_id_t property);
    table_id_t addConnection(table_id_t relTable, table_id_t src, table_id_t dst);
    void dropConnection(table_id_t relTable, table_id_t src, table_id_t dst);

    // TR-09: long storage loops (COPY block by block) stop with InterruptException once *flag is
    // set (the connection's interrupt flag). Null: never.
    void setInterruptFlag(const std::atomic<bool>* flag) { interrupt_ = flag; }
    // Same, with a check that throws (InterruptException / TimeoutException) when the statement
    // must stop: covers deadlines too. Empty: none.
    void setInterruptCheck(std::function<void()> check) { interruptCheck_ = std::move(check); }
    void checkInterrupt() const;

    // ---- Temporal DDL (guide/10 TD-06..TD-09), in transaction_versions.cpp.
    // ALTER TABLE ADD / DROP EVENT TIME: `column` must exist.
    void setEventTime(table_id_t table, const std::string& column);
    void dropEventTime(table_id_t table);
    // ALTER TABLE ADD VALID TIME (vf, vt): columns that do not exist are added as TIMESTAMP; existing
    // rows without a start get -infinity, so they keep the default period [-inf, +inf) (TD-08).
    void addValidTime(table_id_t table, const std::string& validFrom, const std::string& validTo);
    void dropValidTime(table_id_t table);
    // ALTER TABLE ADD / DROP SYSTEM VERSIONING: existing rows get TX_FROM = -infinity; dropping
    // discards the table's history.
    void addSystemVersioning(table_id_t table);
    void dropSystemVersioning(table_id_t table);
    void setHistoryRetention(table_id_t table, std::optional<catalog::IntervalSpec> retention);

    // TC-03, TK-06: segments of the pair or node table whose events are all older than `time` (in the
    // unit of the EVENT TIME column) leave GPU memory; they stay readable from the host tier or disk.
    void evictEventsOlderThan(table_id_t table, int64_t time) const;

    // TK-10: on the GPU over the live rows, cached with the table version.
    TemporalTableStatistics temporalStatistics(table_id_t table, int numBuckets = 64) const;

    // ---- History of a system-versioned table (TK-03, TQ-05, TQ-12).
    // Every version that overlaps [from, to) in transaction time (`to` NULL: unbounded), current or
    // old, each as a complete row: `columns` (properties, SRC_COLUMN, DST_COLUMN) followed by the
    // hidden ENTITY, TX_FROM, TX_TO (NULL while current), sorted by (ENTITY, TX_FROM). Runs on the
    // GPU: deltas are completed from the nearest newer anchor or the current row.
    Chunk versionsBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from,
        std::optional<int64_t> to) const;
    // Version changes committed in (from, to]: `columns` plus "_CHANGE" (STRING insert / update /
    // delete), "_COMMIT_TS" INT64 (also the number of the transaction, TV-01) and "_ENTITY".
    // Ordered by commit time, then entity. An update row carries the new values.
    Chunk changesBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from,
        int64_t to) const;

    // Statement-level undo: rollbackTo(savepoint()) discards everything done after it.
    struct Savepoint {
        std::shared_ptr<const DatabaseState> state;
        size_t walSize = 0;
        bool catalogDirty = false;
        std::shared_ptr<const std::map<table_id_t, WriteTrack>> tracks;
        size_t versionMarks = 0;
    };
    Savepoint savepoint() const;
    void rollbackTo(const Savepoint& savepoint);

    // Internal.
    Transaction(StorageManager& manager, uint64_t id, TransactionMode mode,
        std::shared_ptr<const DatabaseState> snapshot);
    const DatabaseState& state() const { return *state_; }
    StorageManager& manager() const { return manager_; }
    // GM-06: takes back this transaction's row-version marks beyond the first `keep`.
    void undoVersionMarks(size_t keep);

private:
    friend class StorageManager;
    void requireWrite() const;
    const TableData& tableData(table_id_t table) const;
    void setTable(table_id_t table, std::shared_ptr<const TableData> data);
    // DDL changes are logged as a whole catalog before the next data record and at commit.
    void logCatalogIfChanged();
    // deleteRels of offsets already sorted, unique and live (KERN-B7: relsTouching gives them so).
    void deleteLiveRels(table_id_t relConnection, const cudf::column_view& targets);
    std::unique_ptr<cudf::column> insertNodesImpl(table_id_t nodeTable,
        const std::vector<property_id_t>& properties, const cudf::table_view& columns,
        cudf::size_type numRows);
    // The sequence filling a property by default: SERIAL, or DEFAULT nextval('name').
    std::optional<catalog::sequence_id_t> defaultSequence(const catalog::TableEntry& entry,
        const catalog::PropertyDefinition& property) const;
    // TU-04: the live versions of these keys have pairwise disjoint valid times.
    void checkNoOverlap(table_id_t nodeTable, const cudf::column_view& keys) const;
    void portion(table_id_t table, const cudf::column_view& rows, property_id_t property,
        const cudf::column_view* values, const Value& from, const Value& to);
    std::unique_ptr<cudf::column> insertRelsRaw(table_id_t relConnection, const cudf::column_view& src,
        const cudf::column_view& dst, const std::vector<property_id_t>& properties,
        const cudf::table_view& columns);
    // A rel inserted at a key with several version rows (WITHOUT OVERLAPS, TD-04) attaches to each
    // version its own time overlaps, its valid time clipped to the version: at any instant it is
    // then seen with the one version valid then, and it stays within its end nodes (TD-05). Returns
    // the offset of the first copy of each input row.
    std::unique_ptr<cudf::column> insertRelsOverVersions(table_id_t relConnection, const cudf::column_view& src,
        const cudf::column_view& dst, const std::vector<property_id_t>& properties,
        const cudf::table_view& columns);
    // V25: the ONE side of a rel table with VALID TIME holds per instant. Whether the live rels at
    // `nodes` (INT64 offsets of FROM nodes if bySrc, else of TO nodes) and the `pending` rows not
    // inserted yet (node offset, valid from, valid to; may be null) have pairwise disjoint valid
    // times at every node. A NULL start is never valid (V20) and collides with nothing.
    bool onePerInstant(table_id_t relConnection, const cudf::column_view& nodes, bool bySrc,
        const cudf::table_view* pending) const;
    // FOR PORTION OF split node versions: moves their rels with them (TD-05).
    struct SplitPiece {
        cudf::column_view old;   // INT64 sorted offsets of the split rows
        cudf::column_view piece; // INT64 row now holding this part
        cudf::column_view from;  // the part's period, sentinels for infinity
        cudf::column_view to;
    };
    void splitRels(table_id_t nodeTable, const SplitPiece& left, const SplitPiece& right,
        const SplitPiece& middle, bool middleDeleted);
    // TU-05: the rels of a pair lie within the valid time of their end nodes.
    void checkRelsWithinEndpoints(const catalog::TableEntry& rel, const catalog::RelConnection& conn) const;
    // Records a write to a temporal table (no-op for plain tables). `column` INVALID: delete.
    void trackWrite(table_id_t table, property_id_t column, const cudf::column_view& sortedOffsets);
    // CW-04: folds CPU commits into this transaction's state, one batch per table and operation, without
    // WAL records (the commits logged their own). Returns the new TableData version of each table.
    std::map<table_id_t, uint64_t> applyDelta(const DeltaBatch& batch);
    // Commit steps, on the GPU, in order: temporal constraints (TV-06), then one history row per
    // version ended by this transaction and TX_FROM of the new versions (TU-06).
    void prepareCommit(int64_t commitTs);
    void checkTemporalConstraints() const;
    void finishVersions(int64_t commitTs);
    void finishVersions(table_id_t table, int64_t commitTs);
    // Rows in the table's types: op, time, (FROM key, TO key of a rel), then `properties`.
    CopyResult importChangelog(table_id_t table, const cudf::table_view& rows,
        const std::vector<property_id_t>& properties, table_id_t relConnection);
    void createHistoryTable(table_id_t table);
    // COPY of rows already in the table's types (FROM / TO keys first for rels).
    CopyResult copyRows(table_id_t table, const cudf::table_view& rows,
        const std::vector<property_id_t>& properties, table_id_t relConnection,
        bool ignoreErrors, std::vector<CopyWarning>* warnings, const std::string& source);

    StorageManager& manager_;
    uint64_t id_;
    TransactionMode mode_;
    bool active_ = true;
    std::shared_ptr<const DatabaseState> snapshot_; // committed state at begin
    std::shared_ptr<const DatabaseState> state_;    // snapshot_ plus own changes
    std::unique_ptr<WalWriter> wal_;                 // records of this transaction
    std::vector<VersionMark> versionMarks_;          // GM-06: for rollback
    bool catalogCopied_ = false;
    bool catalogDirty_ = false;
    std::shared_ptr<const std::map<table_id_t, WriteTrack>> tracks_;
    const std::atomic<bool>* interrupt_ = nullptr;
    mutable std::atomic<TableReads*> reads_{nullptr}; // KERN-O1: owned, freed with the transaction
    mutable std::atomic<bool> recording_{false};
    std::function<void()> interruptCheck_;
    std::shared_ptr<IdleWatch> idle_; // explicit write transactions only (KERN-B8)
};

} // namespace creekdb::storage
