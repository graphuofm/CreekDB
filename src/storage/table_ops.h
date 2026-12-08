#pragma once

#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>

#include "storage/table_data.h"

// GPU operations on table versions. Each write returns a new TableData sharing every unchanged
// chunk with the input; nothing here touches the WAL or the transaction.
namespace creekdb::storage {

class StorageManager;

std::shared_ptr<const ColumnChunk> makeChunk(StorageManager& manager,
    std::unique_ptr<cudf::column> data, const LogicalType& type, table_id_t table,
    property_id_t column);

// Rows in [begin, end) of sorted offsets that fall in `segment`.
struct SegmentRange {
    uint32_t segment;
    cudf::size_type begin;
    cudf::size_type end;
};
// `sortedOffsets` is INT64, ascending, no nulls.
std::vector<SegmentRange> segmentRanges(const cudf::column_view& sortedOffsets, uint32_t log2);

// KERN-B1, `inPlace` (appendRows, scatterColumn): the caller replaces `table` by the result (a merge, a write
// statement, WAL replay), so the chunks it changes may write into the buffers of the old version's chunks when no
// reader holds them (ColumnChunk::handOver); readers of the old version rebuild its data. Without it every changed
// chunk is a copy (for writes over a version that stays current, such as states rebuilt for AS OF).
// Appends rows (one column per stored column, in `layout` order) at offset numOffsets.
// `hostRows`: the same rows on the host (hostRows[c][i] for layout[c]), when the caller has them (the delta
// merge): the new chunks' statistics are then folded on the host instead of recomputed (KERN-O11).
std::shared_ptr<const TableData> appendRows(StorageManager& manager, const TableData& table,
    const std::vector<StoredColumn>& layout, const cudf::table_view& rows,
    const std::vector<std::vector<Value>>* hostRows = nullptr, bool inPlace = false);
// values[i] goes to sortedOffsets[i]; offsets ascending, unique, in range. `hostValues`: the values on
// the host, in the same order, when the caller has them (as hostRows above).
std::shared_ptr<const TableData> scatterColumn(StorageManager& manager, const TableData& table,
    const StoredColumn& column, const cudf::column_view& sortedOffsets,
    const cudf::column_view& values, const std::vector<Value>* hostValues = nullptr, bool inPlace = false);
// Offsets ascending, unique, live.
// `marks`: what to undo if the transaction rolls back; replay and rebuilt states pass none.
std::shared_ptr<const TableData> markDeleted(StorageManager& manager, const TableData& table,
    const cudf::column_view& sortedOffsets, std::vector<VersionMark>* marks = nullptr);
std::shared_ptr<const TableData> addColumn(StorageManager& manager, const TableData& table,
    const StoredColumn& column, const Value& value);
std::shared_ptr<const TableData> dropColumn(const TableData& table, property_id_t column);

// One stored or hidden column of a segment, all offsets (deleted rows included).
std::unique_ptr<cudf::column> segmentColumn(const catalog::TableEntry& entry,
    const TableData& table, uint32_t segment, property_id_t column);
// TE-01: columns of every offset of a segment without copying them (deleted rows included).
SegmentColumns segmentColumns(const TableData& table, uint32_t segment, const std::vector<property_id_t>& columns);
// Live rows of a segment.
Chunk readSegmentRows(const catalog::TableEntry& entry, const TableData& table, uint32_t segment,
    const std::vector<property_id_t>& columns);
// Rows at `offsets` (INT64, may hold NULLs); checks the range.
std::unique_ptr<cudf::table> gatherRows(const catalog::TableEntry& entry, const TableData& table,
    const cudf::column_view& offsets, const std::vector<property_id_t>& columns, uint32_t log2);
// BOOL8: whether each offset (INT64, in range, no nulls) is live.
std::unique_ptr<cudf::column> liveAt(const TableData& table, const cudf::column_view& offsets,
    uint32_t log2);

// Links `change` into next's chain of changes, which leads back from `from` (see TableChange).
void recordChange(const TableData& next, const TableData& from, TableChange change);

// Writes a key index to pages / loads it to the GPU (IX-01).
PersistedPkIndex writePkIndex(OptimisticAllocator& allocator, const std::shared_ptr<PageFile>& file,
    const PkIndex& index);
std::shared_ptr<const PkIndex> readPkIndex(const PersistedPkIndex& persisted);
std::shared_ptr<const PkIndex> primaryKeyIndex(const catalog::TableEntry& entry,
    const TableData& table);
std::unique_ptr<cudf::column> lookupKeys(const PkIndex& index, const cudf::column_view& keys);
// Index without the entries of these offsets (INT64, sorted).
std::shared_ptr<const PkIndex> removeFromIndex(const PkIndex& index,
    const cudf::column_view& sortedOffsets);
// Index with extra (key, offset) pairs added (keys known to be new).
std::shared_ptr<const PkIndex> extendIndex(const PkIndex& index, const cudf::column_view& keys,
    const cudf::column_view& offsets, const cudf::column_view* validFrom = nullptr);

// CSR / CSC of the live rels of this version, cached with it. KERN-B2: when an earlier version's topology was
// carried here by appends and deletes (TableData::incidence), it is merged with the rels appended since and
// stripped of the rels deleted since (graph::mergeCsr: the same arrays as a build, without sorting every rel).
std::shared_ptr<const graph::Topology> topologyOf(const catalog::TableEntry& entry,
    const TableData& rel, int64_t numFrom, int64_t numTo);
// KERN-B2, for tests: off, topologyOf always builds from all rels. Topologies made by merging and by building.
void setTopologyMergeEnabled(bool enabled);
uint64_t relTopologyMerges();
uint64_t relTopologyFullBuilds();
// INT64 ascending live-rel offsets of a pair whose SRC (or DST) is in `nodeOffsets` (node offsets, NULLs
// ignored). KERN-B7: work in proportion to those rels where a topology of the rels is cached or carried
// (TableData::incidence); otherwise a scan of the segments whose zone map on SRC (DST) may hold one of the
// nodes. With the node counts given (numFrom / numTo: FROM / TO node table offsets), a scan that would read
// many rels and a good part of the table builds and caches the topology instead (falling back to the scan
// when that runs out of memory). Each rel once, also when a node repeats in nodeOffsets.
std::unique_ptr<cudf::column> relsTouching(const catalog::TableEntry& entry, const TableData& rel,
    const cudf::column_view& nodeOffsets, bool bySrc, uint32_t log2, int64_t numFrom = -1, int64_t numTo = -1);
// Rel segments relsTouching has scanned, and topologies it had built, in this process (for tests).
uint64_t relSegmentsScanned();
uint64_t relTopologyBuilds();

// Sorts INT64 positions, drops NULLs and duplicates keeping the last occurrence of each, and
// returns (sorted positions, matching row indices into the input).
std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>> dedupLast(
    const cudf::column_view& positions);
// Strips the table bits of INTERNAL_IDs (no-op on plain offsets).
std::unique_ptr<cudf::column> toOffsets(const cudf::column_view& rows);
// Throws RuntimeException unless every non-null offset is < limit.
// `allPlain`, when given: every non-NULL value is itself in [0, limit), not only its offset bits.
void checkRange(const cudf::column_view& offsets, uint64_t limit, const std::string& what,
    bool* allPlain = nullptr);

} // namespace creekdb::storage
