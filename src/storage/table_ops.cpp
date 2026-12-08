#include "storage/table_ops.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <functional>
#include <optional>
#include <limits>
#include <mutex>
#include <unordered_map>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/merge.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include "common/cudf_types.h"
#include "common/fast_column.h"
#include "common/gpu.h"
#include "graph/csr.h"
#include "graph/expand.h"
#include "storage/column_util.h"
#include "storage/index_kernels.h"
#include "storage/internal_id.h"
#include "storage/inplace_write.h"
#include "storage/storage_manager.h"
#include "storage/transfer.h"
#include "storage/value_column.h"

namespace creekdb::storage {

using cudf::size_type;

namespace {

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

std::unique_ptr<cudf::column> int64Scalar(const cudf::column_view& col, int64_t v,
    cudf::binary_operator op) {
    return gpu::int64WithConstant(col, v, op);
}

std::shared_ptr<Segment> cloneSegment(const Segment& s) {
    auto copy = std::make_shared<Segment>();
    copy->startOffset = s.startOffset;
    copy->numOffsets = s.numOffsets;
    copy->numRows = s.numRows;
    copy->columns = s.columns;
    copy->liveChunk = std::atomic_load(&s.liveChunk);
    copy->baseLive = s.baseLive;
    copy->asOf = s.asOf;
    copy->versions = std::atomic_load(&s.versions);
    copy->visibleVersion = s.visibleVersion;
    return copy;
}

int64_t firstElement(const cudf::column_view& col, size_type i) {
    int64_t v = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&v, col.data<int64_t>() + i, sizeof(v), cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    return v;
}

} // namespace

const ColumnChunk& Segment::column(property_id_t id) const {
    auto it = columns.find(id);
    if (it == columns.end()) {
        throw InternalException("Segment has no column " + std::to_string(id));
    }
    return *it->second;
}

std::shared_ptr<const cudf::column> Segment::liveMask() const {
    if (asOf) { // TE-01
        const cudf::data_type bools{cudf::type_id::BOOL8};
        cudf::timestamp_scalar<cudf::timestamp_us> at(cudf::duration_us{*asOf}, true, gpu::stream(), mr());
        cudf::numeric_scalar<bool> no(false, true, gpu::stream(), mr());
        auto live = baseLive->device();
        auto from = column(TX_FROM_COLUMN).device();
        auto begun = cudf::binary_operation(from->view(), at, cudf::binary_operator::LESS_EQUAL, bools, gpu::stream(), mr());
        auto begunKnown = cudf::replace_nulls(begun->view(), no, gpu::stream(), mr());
        std::unique_ptr<cudf::column> visible = cudf::binary_operation(live->view(), begunKnown->view(),
            cudf::binary_operator::LOGICAL_AND, bools, gpu::stream(), mr());
        if (auto to = columns.find(TX_TO_COLUMN); to != columns.end()) {
            auto end = to->second->device();
            auto ended = cudf::binary_operation(at, end->view(), cudf::binary_operator::LESS, bools, gpu::stream(), mr());
            auto open = cudf::is_null(end->view(), gpu::stream(), mr());
            auto notEnded = cudf::replace_nulls(ended->view(), no, gpu::stream(), mr());
            auto within = cudf::binary_operation(open->view(), notEnded->view(), cudf::binary_operator::LOGICAL_OR, bools, gpu::stream(), mr());
            visible = cudf::binary_operation(visible->view(), within->view(), cudf::binary_operator::LOGICAL_AND, bools, gpu::stream(), mr());
        }
        return std::shared_ptr<const cudf::column>(std::move(visible));
    }
    // In this order: a checkpoint stores liveChunk before it clears versions.
    auto v = std::atomic_load(&versions);
    if (auto chunk = std::atomic_load(&liveChunk)) {
        return chunk->device();
    }
    if (v) {
        return std::shared_ptr<const cudf::column>(v->visibleMask(numOffsets, visibleVersion));
    }
    return nullptr;
}

std::optional<int64_t> TableData::rebuiltAsOf() const {
    for (const auto& s : segments) {
        if (s->asOf) {
            return s->asOf;
        }
    }
    return std::nullopt;
}

std::shared_ptr<TableData> TableData::clone() const {
    static std::atomic<uint64_t> nextVersion{1};
    auto copy = std::make_shared<TableData>();
    copy->version = nextVersion++;
    copy->planVersion = copy->version;
    copy->id = id;
    copy->isRel = isRel;
    copy->numOffsets = numOffsets;
    copy->numRows = numRows;
    copy->segments = segments;
    return copy;
}

void TableData::carryEstimatesFrom(const TableData& from, uint64_t changedRows, property_id_t column) const {
    if (&from == this) {
        return;
    }
    std::scoped_lock lock(from.cacheMutex, cacheMutex);
    auto carry = [&](const auto& source, auto& target) {
        for (const auto& [c, e] : source) {
            auto next = e;
            if (column == catalog::INVALID_PROPERTY_ID || column == c) {
                next.changed += changedRows;
            }
            if (next.fresh()) {
                target[c] = next;
            }
        }
    };
    carry(from.distinctEstimates, distinctEstimates);
    carry(from.columnEstimates, columnEstimates);
}

const catalog::TableEntry& entryOf(const catalog::Catalog& catalog, table_id_t storageId) {
    storageId &= static_cast<table_id_t>(~HISTORY_ID_BIT);
    if (auto rel = catalog.findRelTableOfConnection(storageId)) {
        return *rel;
    }
    auto t = catalog.findTable(storageId);
    if (!t || !t->isNode()) {
        throw InternalException("No node table or rel FROM-TO pair with id " +
                                std::to_string(storageId));
    }
    return *t;
}

std::vector<StoredColumn> storedColumns(const catalog::Catalog& catalog, table_id_t table) {
    auto& entry = entryOf(catalog, table);
    std::vector<StoredColumn> result;
    if (isHistoryId(table)) {
        result.push_back({ENTITY_COLUMN, LogicalType(TypeID::INT64)});
        result.push_back({TX_FROM_COLUMN, LogicalType(TypeID::TIMESTAMP)});
        result.push_back({TX_TO_COLUMN, LogicalType(TypeID::TIMESTAMP)});
        result.push_back({MASK_COLUMN, LogicalType(TypeID::INT64)});
    }
    if (entry.isRel()) {
        result.push_back({SRC_COLUMN, LogicalType(TypeID::INTERNAL_ID)});
        result.push_back({DST_COLUMN, LogicalType(TypeID::INTERNAL_ID)});
    }
    for (auto& p : entry.properties) {
        result.push_back({p.id, p.type});
    }
    if (!isHistoryId(table) && entry.temporal.systemVersioning) {
        result.push_back({TX_FROM_COLUMN, LogicalType(TypeID::TIMESTAMP)});
        result.push_back({TX_VERSION_COLUMN, LogicalType(TypeID::INT64)});
    }
    return result;
}

LogicalType columnType(const catalog::TableEntry& entry, property_id_t column) {
    switch (column) {
    case ID_COLUMN:
    case SRC_COLUMN:
    case DST_COLUMN:
        return TypeID::INTERNAL_ID;
    case TX_FROM_COLUMN:
    case TX_TO_COLUMN:
        return TypeID::TIMESTAMP;
    case TX_VERSION_COLUMN:
    case ENTITY_COLUMN:
    case MASK_COLUMN:
        return TypeID::INT64;
    case LIVE_COLUMN:
    case BASE_LIVE_COLUMN:
        return TypeID::BOOL;
    default: {
        auto p = entry.findProperty(column);
        if (!p) {
            throw InternalException("Table " + entry.name + " has no property id " +
                                    std::to_string(column));
        }
        return p->type;
    }
    }
}

std::string columnName(const catalog::TableEntry& entry, property_id_t column) {
    switch (column) {
    case ID_COLUMN: return "_ID";
    case SRC_COLUMN: return "_SRC";
    case DST_COLUMN: return "_DST";
    case TX_FROM_COLUMN: return "_TX_FROM";
    case TX_TO_COLUMN: return "_TX_TO";
    case TX_VERSION_COLUMN: return "_TX_VERSION";
    case ENTITY_COLUMN: return "_ENTITY";
    case MASK_COLUMN: return "_MASK";
    case LIVE_COLUMN:
    case BASE_LIVE_COLUMN: return "_LIVE";
    default: return entry.findProperty(column)->name;
    }
}

std::unique_ptr<cudf::column> offsetsToIds(table_id_t table, const cudf::column_view& offsets) {
    return int64Scalar(offsets, makeInternalId(table, 0), cudf::binary_operator::BITWISE_OR);
}

std::unique_ptr<cudf::column> idsToOffsets(const cudf::column_view& ids) {
    return int64Scalar(ids, static_cast<int64_t>(OFFSET_MASK), cudf::binary_operator::BITWISE_AND);
}

std::unique_ptr<cudf::column> toOffsets(const cudf::column_view& rows) {
    if (rows.type().id() != cudf::type_id::INT64) {
        throw RuntimeException("Row positions must be INT64 offsets or internal IDs.");
    }
    return idsToOffsets(rows);
}

namespace {
[[noreturn]] void throwOutOfRange(const cudf::column_view& offsets, int64_t row, uint64_t limit, const std::string& what) {
    int64_t v = 0;
    GG_CUDA_CHECK(cudaMemcpy(&v, offsets.data<int64_t>() + row, sizeof(v), cudaMemcpyDeviceToHost));
    throw RuntimeException("Offset " + std::to_string(v) + " is out of range for " + what +
                           " (" + std::to_string(limit) + " offsets).");
}
} // namespace

void checkRange(const cudf::column_view& offsets, uint64_t limit, const std::string& what,
    bool* allPlain) {
    if (allPlain) {
        *allPlain = false;
    }
    if (offsets.size() == offsets.null_count()) {
        return;
    }
    auto bad = firstOutOfRange(offsets, limit, allPlain);
    if (bad >= 0) {
        throwOutOfRange(offsets, bad, limit, what);
    }
}

std::shared_ptr<const ColumnChunk> makeChunk(StorageManager& manager,
    std::unique_ptr<cudf::column> data, const LogicalType& type, table_id_t table,
    property_id_t column) {
    auto version = manager.allocateChunkVersion();
    auto bytes = data->alloc_size();
    manager.noteChunk(version, table, column, bytes);
    return std::make_shared<const ColumnChunk>(manager.bufferManager(), version, type,
        std::move(data));
}

std::vector<SegmentRange> segmentRanges(const cudf::column_view& sortedOffsets, uint32_t log2) {
    std::vector<SegmentRange> ranges;
    auto n = sortedOffsets.size();
    if (n == 0) {
        return ranges;
    }
    auto first = firstElement(sortedOffsets, 0);
    auto last = n == 1 ? first : firstElement(sortedOffsets, n - 1);
    auto firstSeg = static_cast<uint32_t>(first >> log2);
    auto lastSeg = static_cast<uint32_t>(last >> log2);
    if (firstSeg == lastSeg) {
        ranges.push_back({firstSeg, 0, n});
        return ranges;
    }
    auto numBounds = static_cast<size_type>(lastSeg - firstSeg);
    auto needles = sequenceColumn(static_cast<int64_t>(firstSeg + 1) << log2, numBounds,
        int64_t{1} << log2);
    auto pos = cudf::lower_bound(cudf::table_view({sortedOffsets}), cudf::table_view({needles->view()}),
        {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
    std::vector<size_type> bounds(numBounds);
    GG_CUDA_CHECK(cudaMemcpyAsync(bounds.data(), pos->view().data<size_type>(),
        bounds.size() * sizeof(size_type), cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    size_type begin = 0;
    for (uint32_t s = firstSeg; s <= lastSeg; s++) {
        size_type end = s == lastSeg ? n : bounds[s - firstSeg];
        if (end > begin) {
            ranges.push_back({s, begin, end});
        }
        begin = end;
    }
    return ranges;
}

// ---------------------------------------------------------------- writes

// KERN-B7: appends and deletes keep every rel that stays at its offset with its ends, so a topology of
// `from` still holds every rel of `to` below from.numOffsets that is live (plus some deleted ones).
static void carryIncidence(const TableData& from, TableData& to) {
    if (!from.isRel) {
        return;
    }
    std::lock_guard lock(from.cacheMutex);
    if (!from.topologies.empty()) {
        to.incidence = from.topologies.rbegin()->second;
        to.incidenceCovered = from.numOffsets;
    } else {
        to.incidence = from.incidence;
        to.incidenceCovered = from.incidenceCovered;
    }
}

namespace {

// KERN-B1: rows of capacity for a chunk of `rows` rows that will likely grow: doubling, within the segment.
size_type grownCapacity(size_type rows, size_type previous, uint64_t segSize) {
    auto want = std::max<uint64_t>({static_cast<uint64_t>(rows), 2 * static_cast<uint64_t>(previous), 1024});
    return static_cast<size_type>(std::max<uint64_t>(std::min(want, segSize), static_cast<uint64_t>(rows)));
}

} // namespace

std::shared_ptr<const TableData> appendRows(StorageManager& manager, const TableData& table,
    const std::vector<StoredColumn>& layout, const cudf::table_view& rows,
    const std::vector<std::vector<Value>>* hostRows, bool inPlace) {
    gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: what a write stores outlives its statement
    if (static_cast<size_t>(rows.num_columns()) != layout.size()) {
        throw InternalException("appendRows: column count does not match the table layout");
    }
    auto result = table.clone();
    auto n = rows.num_rows();
    result->carryEstimatesFrom(table, static_cast<uint64_t>(n));
    carryIncidence(table, *result); // KERN-B7
    auto log2 = manager.config().segmentSizeLog2;
    // KERN-O11 / GPU-A4: statistics of the written rows, folded on the host when the caller has them.
    auto tailStats = [&](size_t c, size_type begin, size_type end) -> std::optional<ColumnStats> {
        if (!hostRows || c >= hostRows->size()) {
            return std::nullopt;
        }
        return hostStats((*hostRows)[c], static_cast<size_t>(begin), static_cast<size_t>(end), layout[c].type);
    };
    uint64_t segSize = uint64_t{1} << log2;
    size_type pos = 0;
    while (pos < n) {
        uint64_t offset = table.numOffsets + pos;
        auto segIndex = offset >> log2;
        auto inSeg = offset & (segSize - 1);
        auto take = static_cast<size_type>(std::min<uint64_t>(n - pos, segSize - inSeg));
        // The whole input when it fits (cudf::slice counts the nulls of each slice: a wait).
        auto slice = take == n ? rows : cudf::slice(rows, {pos, pos + take}, gpu::stream())[0];
        if (inSeg != 0) {
            if (segIndex + 1 != result->segments.size()) {
                throw InternalException("appendRows: tail segment missing");
            }
            auto& old = *result->segments.back();
            auto seg = cloneSegment(old);
            for (size_t c = 0; c < layout.size(); c++) {
                const auto& oldChunk = old.column(layout[c].id);
                const auto add = slice.column(static_cast<int>(c));
                std::shared_ptr<const ColumnChunk> chunk;
                if (inPlace) {
                    // KERN-B1: into the spare capacity of the old chunk's buffers, when no reader holds them.
                    auto version = manager.allocateChunkVersion();
                    chunk = oldChunk.handOver(version,
                        [&](std::unique_ptr<cudf::column>& column, ChunkUndo&) { return appendInPlace(column, add); });
                    if (chunk) {
                        manager.noteChunk(version, table.id, layout[c].id, chunk->deviceBytes());
                        noteChunkWrite(true, 0);
                    }
                }
                if (!chunk) {
                    auto existing = oldChunk.device();
                    auto merged = inPlace
                        ? appendWithCapacity(existing->view(), add,
                              grownCapacity(existing->size() + take, existing->size(), segSize))
                        : cudf::concatenate(std::vector<cudf::column_view>{existing->view(), add}, gpu::stream(), mr());
                    noteChunkWrite(false, existing->alloc_size());
                    chunk = makeChunk(manager, std::move(merged), layout[c].type, table.id, layout[c].id);
                }
                // The old rows' statistics carry over; only the appended rows are folded in.
                if (auto base = oldChunk.knownStats()) {
                    if (auto tail = tailStats(c, pos, pos + take)) {
                        chunk->seedStats(appendedStats(*base, static_cast<uint64_t>(oldChunk.numRows()), *tail,
                            static_cast<uint64_t>(take), layout[c].type));
                    } else {
                        chunk->seedAppendBase(*base, oldChunk.numRows());
                    }
                }
                seg->columns[layout[c].id] = std::move(chunk);
            }
            if (old.liveChunk) {
                auto ones = boolColumn(true, take);
                auto existing = old.liveChunk->device();
                auto merged = cudf::concatenate(
                    std::vector<cudf::column_view>{existing->view(), ones->view()}, gpu::stream(),
                    mr());
                seg->liveChunk = makeChunk(manager, std::move(merged), TypeID::BOOL, table.id, LIVE_COLUMN);
            }
            seg->numOffsets += take;
            seg->numRows += take;
            result->segments.back() = std::move(seg);
        } else {
            auto seg = std::make_shared<Segment>();
            seg->startOffset = offset;
            seg->numOffsets = take;
            seg->numRows = take;
            for (size_t c = 0; c < layout.size(); c++) {
                const auto add = slice.column(static_cast<int>(c));
                // KERN-B1: a new tail segment gets room for the rows that will follow.
                auto data = inPlace ? appendWithCapacity(cudf::empty_like(add)->view(), add,
                                          grownCapacity(take, 0, segSize))
                                    : copyColumn(add);
                auto chunk = makeChunk(manager, std::move(data), layout[c].type, table.id, layout[c].id);
                if (auto tail = tailStats(c, pos, pos + take)) {
                    chunk->seedStats(std::move(*tail), true); // all of the chunk's rows: exact
                }
                seg->columns[layout[c].id] = std::move(chunk);
            }
            result->segments.push_back(std::move(seg));
        }
        pos += take;
    }
    result->numOffsets += n;
    result->numRows += n;
    return result;
}

std::shared_ptr<const TableData> scatterColumn(StorageManager& manager, const TableData& table,
    const StoredColumn& column, const cudf::column_view& sortedOffsets,
    const cudf::column_view& values, const std::vector<Value>* hostValues, bool inPlace) {
    gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: what a write stores outlives its statement
    auto result = table.clone();
    result->carryEstimatesFrom(table, static_cast<uint64_t>(sortedOffsets.size()), column.id);
    for (auto& r : segmentRanges(sortedOffsets, manager.config().segmentSizeLog2)) {
        auto& old = *result->segments.at(r.segment);
        // The whole input when it is all in this segment (cudf::slice counts nulls: a wait).
        const bool whole = r.begin == 0 && r.end == sortedOffsets.size();
        auto offs = whole ? sortedOffsets : cudf::slice(sortedOffsets, {r.begin, r.end}, gpu::stream())[0];
        auto vals = whole ? values : cudf::slice(values, {r.begin, r.end}, gpu::stream())[0];
        const auto& oldChunk = old.column(column.id);
        std::shared_ptr<const ColumnChunk> chunk;
        if (inPlace) {
            // KERN-B1: overwrite the positions in the old chunk's buffers, when no reader holds them; the old
            // values stay with the old chunk, which reads its data through the new one.
            auto version = manager.allocateChunkVersion();
            chunk = oldChunk.handOver(version, [&](std::unique_ptr<cudf::column>& target, ChunkUndo& undo) {
                return scatterInPlace(target, offs, static_cast<int64_t>(old.startOffset), vals, undo.positions,
                    undo.values);
            });
            if (chunk) {
                manager.noteChunk(version, table.id, column.id, chunk->deviceBytes());
                noteChunkWrite(true, 0);
            }
        }
        if (!chunk) {
            auto local = int64Scalar(offs, static_cast<int64_t>(old.startOffset), cudf::binary_operator::SUB);
            auto target = oldChunk.device();
            auto scattered = cudf::scatter(cudf::table_view({vals}), local->view(),
                cudf::table_view({target->view()}), gpu::stream(), mr());
            noteChunkWrite(false, target->alloc_size());
            chunk = makeChunk(manager, std::move(scattered->release()[0]), column.type, table.id, column.id);
        }
        auto seg = cloneSegment(old);
        // KERN-O11 / GPU-A4: bounds that stay safe for zone maps, from the old statistics and the new values.
        if (auto base = oldChunk.knownStats(); base && hostValues) {
            if (auto written = hostStats(*hostValues, static_cast<size_t>(r.begin), static_cast<size_t>(r.end),
                    column.type)) {
                const bool anyValue = written->nullCount < static_cast<uint64_t>(r.end - r.begin);
                if (auto bounded = overwrittenStats(*base, static_cast<uint64_t>(oldChunk.numRows()), *written,
                        anyValue, column.type)) {
                    chunk->seedStats(std::move(*bounded));
                }
            }
        }
        seg->columns[column.id] = std::move(chunk);
        result->segments[r.segment] = std::move(seg);
    }
    return result;
}

std::shared_ptr<const TableData> markDeleted(StorageManager& manager, const TableData& table,
    const cudf::column_view& sortedOffsets, std::vector<VersionMark>* marks) {
    gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: what a write stores outlives its statement
    auto result = table.clone();
    result->carryEstimatesFrom(table, static_cast<uint64_t>(sortedOffsets.size()));
    carryIncidence(table, *result); // KERN-B7: relsTouching looks the rels up there
    auto log2 = manager.config().segmentSizeLog2;
    for (auto& r : segmentRanges(sortedOffsets, log2)) {
        auto& old = *result->segments.at(r.segment);
        auto offs = cudf::slice(sortedOffsets, {r.begin, r.end}, gpu::stream())[0];
        auto local = int64Scalar(offs, static_cast<int64_t>(old.startOffset),
            cudf::binary_operator::SUB);
        // GM-06: the segment's version array, in place. Later versions of the segment and older
        // snapshots share it and tell their rows apart by version.
        auto versions = std::atomic_load(&old.versions);
        if (!versions) {
            versions = std::make_shared<RowVersions>(static_cast<size_type>(size_type{1} << log2), &manager.bufferManager());
            if (auto chunk = std::atomic_load(&old.liveChunk)) {
                auto live = chunk->device();
                versions->initFromLive(live->view());
            }
        }
        auto before = versions->version();
        auto version = versions->mark(local->view());
        if (marks) {
            marks->push_back({versions, before});
        }
        auto seg = cloneSegment(old);
        seg->liveChunk = nullptr;
        seg->versions = versions;
        seg->visibleVersion = version;
        seg->numRows -= r.end - r.begin;
        result->segments[r.segment] = std::move(seg);
        result->numRows -= r.end - r.begin;
    }
    return result;
}

std::shared_ptr<const TableData> addColumn(StorageManager& manager, const TableData& table,
    const StoredColumn& column, const Value& value) {
    gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: what a write stores outlives its statement
    auto result = table.clone();
    result->carryEstimatesFrom(table, 0);
    for (auto& s : result->segments) {
        auto seg = cloneSegment(*s);
        seg->columns[column.id] =
            makeChunk(manager, constantColumn(value, column.type, seg->numOffsets), column.type,
                table.id, column.id);
        s = std::move(seg);
    }
    return result;
}

std::shared_ptr<const TableData> dropColumn(const TableData& table, property_id_t column) {
    auto result = table.clone();
    result->carryEstimatesFrom(table, 0);
    result->distinctEstimates.erase(column); // not shared yet: no lock needed
    result->columnEstimates.erase(column);
    for (auto& s : result->segments) {
        auto seg = cloneSegment(*s);
        seg->columns.erase(column);
        s = std::move(seg);
    }
    return result;
}

// ---------------------------------------------------------------- reads

namespace {

// Views of the requested columns of a segment (all offsets), keeping the data pinned.
struct SegmentViews {
    std::vector<std::shared_ptr<const void>> pins;
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> views;
};

// `rows`: how many rows will be read from them (GM-09 picks how by it).
SegmentViews segmentViews(const TableData& table, const Segment& seg,
    const std::vector<property_id_t>& columns, size_type rows) {
    SegmentViews v;
    auto read = [&](const ColumnChunk& chunk) {
        auto pinned = chunk.viewForRows(rows);
        v.pins.push_back(std::move(pinned.pin));
        v.views.push_back(pinned.view);
    };
    for (auto c : columns) {
        if (c == ID_COLUMN) {
            v.owned.push_back(sequenceColumn(makeInternalId(table.id, seg.startOffset),
                seg.numOffsets));
            v.views.push_back(v.owned.back()->view());
        } else if (c == BASE_LIVE_COLUMN && seg.baseLive) { // TE-01
            read(*seg.baseLive);
        } else if (c == LIVE_COLUMN || c == BASE_LIVE_COLUMN) {
            if (auto mask = seg.liveMask()) {
                v.views.push_back(mask->view());
                v.pins.push_back(std::move(mask));
            } else {
                v.owned.push_back(boolColumn(true, seg.numOffsets));
                v.views.push_back(v.owned.back()->view());
            }
        } else if (c == TX_TO_COLUMN && !seg.columns.count(c)) {
            // A main row is the current version: its end is +infinity. Only history stores and
            // states rebuilt for AS OF store TX_TO.
            v.owned.push_back(constantColumn(Value::null(TypeID::TIMESTAMP), TypeID::TIMESTAMP, seg.numOffsets));
            v.views.push_back(v.owned.back()->view());
        } else {
            read(seg.column(c));
        }
    }
    return v;
}

} // namespace

std::unique_ptr<cudf::column> segmentColumn(const catalog::TableEntry&, const TableData& table,
    uint32_t segment, property_id_t column) {
    auto& seg = *table.segments.at(segment);
    auto v = segmentViews(table, seg, {column}, seg.numOffsets);
    return copyColumn(v.views[0]);
}

SegmentColumns segmentColumns(const TableData& table, uint32_t segment, const std::vector<property_id_t>& columns) {
    auto& seg = *table.segments.at(segment);
    auto holder = std::make_shared<SegmentViews>(segmentViews(table, seg, columns, seg.numOffsets));
    SegmentColumns out;
    out.rows = seg.numOffsets;
    out.views = holder->views;
    out.owner = std::move(holder);
    return out;
}

Chunk readSegmentRows(const catalog::TableEntry& entry, const TableData& table, uint32_t segment,
    const std::vector<property_id_t>& columns) {
    auto& seg = *table.segments.at(segment);
    auto v = segmentViews(table, seg, columns, seg.numOffsets);
    Chunk chunk;
    auto mask = seg.numRows < seg.numOffsets ? seg.liveMask() : nullptr;
    if (mask) {
        chunk.table = cudf::apply_boolean_mask(cudf::table_view(v.views), mask->view(),
            gpu::stream(), mr());
    } else {
        chunk.table = std::make_unique<cudf::table>(cudf::table_view(v.views), gpu::stream(), mr());
    }
    for (auto c : columns) {
        chunk.names.push_back(columnName(entry, c));
        chunk.types.push_back(columnType(entry, c));
    }
    return chunk;
}

std::unique_ptr<cudf::table> gatherRows(const catalog::TableEntry& entry, const TableData& table,
    const cudf::column_view& offsets, const std::vector<property_id_t>& columns, uint32_t log2) {
    auto n = offsets.size();
    // Columns other than _ID come from the segments; _ID is computed from the offsets.
    std::vector<property_id_t> stored;
    for (auto c : columns) {
        if (c != ID_COLUMN) {
            stored.push_back(c);
        }
    }
    std::unique_ptr<cudf::table> gathered;
    if (!stored.empty() && table.segments.size() == 1 && n > 0 && offsets.null_count() == 0) {
        // A few rows of one segment: the range check and the gather share their one wait. The
        // kernels clamp the positions meanwhile, so that a bad one reads nothing it may not.
        auto v = segmentViews(table, *table.segments[0], stored, n);
        const cudf::table_view from(v.views);
        const bool inViews = std::all_of(v.views.begin(), v.views.end(),
            [&](const cudf::column_view& c) { return static_cast<uint64_t>(c.size()) >= table.numOffsets; });
        if (inViews && table.numOffsets > 0 && gpu::canGatherFast(from, offsets)) {
            RangeCheck check(offsets, table.numOffsets);
            auto fast = gpu::gatherFast(from, offsets, static_cast<int64_t>(table.numOffsets));
            bool plain = false;
            const auto bad = check.finish(&plain);
            if (bad >= 0) {
                throwOutOfRange(offsets, bad, table.numOffsets, "table " + entry.name);
            }
            if (plain) {
                gathered = std::move(fast);
            }
        }
    }
    bool allPlain = false;
    if (!gathered) {
        checkRange(offsets, table.numOffsets, "table " + entry.name, &allPlain);
    }
    if (!stored.empty() && !gathered) {
        if (table.segments.empty() || n == offsets.null_count()) {
            // Nothing to read: all-NULL rows of the right types.
            std::vector<std::unique_ptr<cudf::column>> cols;
            for (auto c : stored) {
                cols.push_back(constantColumn(Value::null(columnType(entry, c)),
                    columnType(entry, c), n));
            }
            gathered = std::make_unique<cudf::table>(std::move(cols));
        } else if (table.segments.size() == 1) {
            auto v = segmentViews(table, *table.segments[0], stored, n);
            const bool inViews = std::all_of(v.views.begin(), v.views.end(),
                [&](const cudf::column_view& c) { return static_cast<uint64_t>(c.size()) >= table.numOffsets; });
            if (allPlain && offsets.null_count() == 0 && inViews) {
                // Every position is a row of the views, so no row turns NULL: checking each one
                // again would only cost cuDF's bitmask work and its waits.
                gathered = cudf::gather(cudf::table_view(v.views), offsets, cudf::out_of_bounds_policy::DONT_CHECK,
                    cudf::negative_index_policy::NOT_ALLOWED, gpu::stream(), mr());
            } else {
                cudf::numeric_scalar<int64_t> minusOne(-1, true, gpu::stream(), mr());
                auto map = cudf::replace_nulls(offsets, minusOne, gpu::stream(), mr());
                gathered = cudf::gather(cudf::table_view(v.views), map->view(),
                    cudf::out_of_bounds_policy::NULLIFY, cudf::negative_index_policy::NOT_ALLOWED, gpu::stream(), mr());
            }
        } else {
            cudf::numeric_scalar<int64_t> big(INT64_MAX, true, gpu::stream(), mr());
            auto keyed = cudf::replace_nulls(offsets, big, gpu::stream(), mr());
            auto perm = cudf::sorted_order(cudf::table_view({keyed->view()}), {}, {}, gpu::stream(),
                mr());
            auto sortedT = cudf::gather(cudf::table_view({keyed->view()}), perm->view(),
                cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
            auto sorted = sortedT->view().column(0);
            auto valid = n - offsets.null_count();
            std::vector<std::unique_ptr<cudf::table>> parts;
            auto validPart = cudf::slice(sorted, {0, valid}, gpu::stream())[0];
            for (auto& r : segmentRanges(validPart, log2)) {
                auto& seg = *table.segments.at(r.segment);
                auto offs = cudf::slice(validPart, {r.begin, r.end}, gpu::stream())[0];
                auto local = int64Scalar(offs, static_cast<int64_t>(seg.startOffset),
                    cudf::binary_operator::SUB);
                auto v = segmentViews(table, seg, stored, r.end - r.begin);
                parts.push_back(cudf::gather(cudf::table_view(v.views), local->view(),
                    cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr()));
            }
            if (valid < n) {
                cudf::numeric_scalar<int64_t> minusOne(-1, true, gpu::stream(), mr());
                auto map = cudf::make_column_from_scalar(minusOne, n - valid, gpu::stream(), mr());
                auto v = segmentViews(table, *table.segments[0], stored, 0);
                parts.push_back(cudf::gather(cudf::table_view(v.views), map->view(),
                    cudf::out_of_bounds_policy::NULLIFY, cudf::negative_index_policy::NOT_ALLOWED, gpu::stream(), mr()));
            }
            std::vector<cudf::table_view> partViews;
            for (auto& p : parts) {
                partViews.push_back(p->view());
            }
            auto sortedRows = cudf::concatenate(partViews, gpu::stream(), mr());
            // inverse[perm[i]] = i
            auto iota = sequenceColumn(0, n);
            auto permView = perm->view();
            auto inverse = cudf::scatter(cudf::table_view({iota->view()}), permView,
                cudf::table_view({iota->view()}), gpu::stream(), mr());
            gathered = cudf::gather(sortedRows->view(), inverse->view().column(0),
                cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
        }
    }
    std::vector<std::unique_ptr<cudf::column>> out;
    std::vector<std::unique_ptr<cudf::column>> storedCols;
    if (gathered) {
        storedCols = gathered->release();
    }
    size_t next = 0;
    for (auto c : columns) {
        if (c == ID_COLUMN) {
            out.push_back(offsetsToIds(table.id, offsets));
        } else {
            out.push_back(std::move(storedCols[next++]));
        }
    }
    return std::make_unique<cudf::table>(std::move(out));
}

std::unique_ptr<cudf::column> liveAt(const TableData& table, const cudf::column_view& offsets,
    uint32_t log2) {
    if (table.numRows == table.numOffsets) {
        return boolColumn(true, offsets.size());
    }
    catalog::TableEntry dummy;
    auto t = gatherRows(dummy, table, offsets, {LIVE_COLUMN}, log2);
    return std::move(t->release()[0]);
}

void recordChange(const TableData& next, const TableData& from, TableChange change) {
    constexpr uint64_t MAX_ROWS_IN_CHAIN = uint64_t{1} << 22;
    auto rows = change.insertedTo - change.insertedFrom +
                (change.deleted ? static_cast<uint64_t>(change.deleted->size()) : 0) +
                (change.updated ? static_cast<uint64_t>(change.updated->size()) : 0);
    change.fromVersion = from.version;
    change.previous = from.changes;
    constexpr uint64_t MAX_LINKS = 4096;
    change.rowsInChain = rows + (from.changes ? from.changes->rowsInChain : 0);
    change.links = 1 + (from.changes ? from.changes->links : 0);
    if (change.rowsInChain > MAX_ROWS_IN_CHAIN || change.links > MAX_LINKS) {
        change.previous = nullptr;
        change.rowsInChain = rows;
        change.links = 1;
    }
    next.changes = std::make_shared<const TableChange>(std::move(change));
}

// ---------------------------------------------------------------- primary key index

namespace {

std::vector<char> toHost(const void* device, size_t bytes) {
    std::vector<char> host(bytes);
    TransferEngine::instance().download(device, bytes, host.data());
    return host;
}

rmm::device_buffer arrayToDevice(const PageFile& file, const DiskArray::Ref& ref) {
    auto bytes = ref.numElements * ref.elementSize;
    rmm::device_buffer buffer(bytes, gpu::stream(), mr());
    if (bytes > 0) {
        std::vector<char> host(bytes);
        DiskArray::read(file, ref, 0, ref.numElements, host.data());
        TransferEngine::instance().upload(host.data(), bytes, buffer.data());
    }
    return buffer;
}

} // namespace

PersistedPkIndex writePkIndex(OptimisticAllocator& allocator, const std::shared_ptr<PageFile>& file,
    const PkIndex& index) {
    PersistedPkIndex out;
    out.file = file;
    out.keyType = index.keys->type();
    out.numKeys = static_cast<uint64_t>(index.keys->size());
    auto writeColumn = [&](const cudf::column_view& c) {
        auto width = static_cast<uint32_t>(cudf::size_of(c.type()));
        auto host = toHost(c.head(), static_cast<size_t>(c.size()) * width);
        return DiskArray::write(allocator, host.data(), static_cast<uint64_t>(c.size()), width);
    };
    auto keys = index.keys->view();
    if (keys.type().id() == cudf::type_id::STRING) {
        cudf::strings_column_view strings(keys);
        if (keys.size() > 0) {
            out.keys = writeColumn(strings.offsets());
            auto bytes = static_cast<size_t>(strings.chars_size(gpu::stream()));
            auto chars = toHost(strings.chars_begin(gpu::stream()), bytes);
            out.chars = DiskArray::write(allocator, chars.data(), bytes, 1);
        }
    } else {
        out.keys = writeColumn(keys);
    }
    out.offsets = writeColumn(index.offsets->view());
    if (index.validFrom) {
        auto vf = index.validFrom->view();
        out.hasValidFrom = true;
        out.validFromType = vf.type();
        out.validFrom = writeColumn(vf);
        if (vf.null_count() > 0) {
            auto valid = cudf::is_valid(vf, gpu::stream(), mr());
            out.validFromValid = writeColumn(valid->view());
        }
    }
    return out;
}

std::shared_ptr<const PkIndex> readPkIndex(const PersistedPkIndex& p) {
    auto index = std::make_shared<PkIndex>();
    auto n = static_cast<size_type>(p.numKeys);
    if (p.keyType.id() == cudf::type_id::STRING) {
        if (n == 0) {
            index->keys = cudf::make_empty_column(p.keyType);
        } else {
            auto offsetType = p.keys.elementSize == 8 ? cudf::type_id::INT64 : cudf::type_id::INT32;
            auto offsets = std::make_unique<cudf::column>(cudf::data_type{offsetType}, n + 1,
                arrayToDevice(*p.file, p.keys), rmm::device_buffer{}, 0);
            index->keys = cudf::make_strings_column(n, std::move(offsets),
                arrayToDevice(*p.file, p.chars), 0, rmm::device_buffer{});
        }
    } else {
        index->keys = std::make_unique<cudf::column>(p.keyType, n, arrayToDevice(*p.file, p.keys),
            rmm::device_buffer{}, 0);
    }
    index->offsets = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, n,
        arrayToDevice(*p.file, p.offsets), rmm::device_buffer{}, 0);
    if (p.hasValidFrom) {
        index->validFrom = std::make_unique<cudf::column>(p.validFromType, n, arrayToDevice(*p.file, p.validFrom),
            rmm::device_buffer{}, 0);
        if (p.validFromValid.numElements > 0) {
            auto valid = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, n,
                arrayToDevice(*p.file, p.validFromValid), rmm::device_buffer{}, 0);
            auto [mask, nullCount] = cudf::bools_to_mask(valid->view(), gpu::stream(), mr());
            index->validFrom->set_null_mask(std::move(*mask), nullCount);
        }
    }
    return index;
}

std::shared_ptr<const PkIndex> primaryKeyIndex(const catalog::TableEntry& entry,
    const TableData& table) {
    std::lock_guard lock(table.cacheMutex);
    if (table.pkIndex) {
        return table.pkIndex;
    }
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: built for every reader, not the statement's memory
    if (auto persisted = table.persistedPk; persisted && !persisted->pagesFreed->load()) {
        // Checked again after the read: pages are only overwritten after the flag is set.
        try {
            auto loaded = readPkIndex(*persisted);
            if (!persisted->pagesFreed->load()) {
                gpu::stream().sync(); // other connections read it on their own streams
                table.pkIndex = std::move(loaded);
                return table.pkIndex;
            }
        } catch (const StorageException&) {
            if (!persisted->pagesFreed->load()) {
                throw;
            }
        }
    }
    rowsInOneColumn(table.numRows, "the primary key index of " + entry.name);
    auto index = std::make_shared<PkIndex>();
    bool versioned = entry.temporal.withoutOverlaps;
    if (entry.hasCompositeKey()) {
        // CY-97: the same index over one derived STRING per row.
        auto columns = entry.compositeKey;
        columns.push_back(ID_COLUMN);
        std::vector<std::unique_ptr<cudf::table>> keyed;
        for (uint32_t s = 0; s < table.segments.size(); s++) {
            keyed.push_back(std::move(readSegmentRows(entry, table, s, columns).table));
        }
        if (keyed.empty()) {
            index->keys = cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING});
            index->offsets = sequenceColumn(0, 0);
        } else {
            std::vector<cudf::table_view> views;
            for (auto& p : keyed) {
                views.push_back(p->view());
            }
            auto all = keyed.size() == 1 ? std::move(keyed[0]) : cudf::concatenate(views, gpu::stream(), mr());
            std::vector<cudf::column_view> keyViews;
            for (size_t i = 0; i < entry.compositeKey.size(); i++) {
                keyViews.push_back(all->view().column(static_cast<size_type>(i)));
            }
            auto encoded = compositeKeyColumn(keyViews, entry.keyTypes());
            auto offs = idsToOffsets(all->view().column(static_cast<size_type>(entry.compositeKey.size())));
            auto sorted = cudf::sort_by_key(cudf::table_view({encoded->view(), offs->view()}), cudf::table_view({encoded->view()}),
                {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
            auto cols = sorted->release();
            index->keys = std::move(cols[0]);
            index->offsets = std::move(cols[1]);
        }
        gpu::stream().sync(); // other connections read it on their own streams
        table.pkIndex = index;
        return index;
    }
    auto pk = entry.primaryKey;
    std::vector<property_id_t> columns{pk, ID_COLUMN};
    if (versioned) {
        columns.push_back(entry.temporal.validFrom);
    }
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (uint32_t s = 0; s < table.segments.size(); s++) {
        auto chunk = readSegmentRows(entry, table, s, columns);
        parts.push_back(std::move(chunk.table));
    }
    if (parts.empty()) {
        index->keys = constantColumn(Value::null(entry.primaryKeyProperty().type),
            entry.primaryKeyProperty().type, 0);
        index->offsets = sequenceColumn(0, 0);
        if (versioned) {
            auto& type = entry.findProperty(entry.temporal.validFrom)->type;
            index->validFrom = constantColumn(Value::null(type), type, 0);
        }
    } else if (versioned) {
        std::vector<cudf::table_view> views;
        for (auto& p : parts) {
            views.push_back(p->view());
        }
        auto all = parts.size() == 1 ? std::move(parts[0])
                                     : cudf::concatenate(views, gpu::stream(), mr());
        auto offs = idsToOffsets(all->view().column(1));
        auto sorted = cudf::sort_by_key(
            cudf::table_view({all->view().column(0), offs->view(), all->view().column(2)}),
            cudf::table_view({all->view().column(0), all->view().column(2)}),
            {cudf::order::ASCENDING, cudf::order::ASCENDING},
            {cudf::null_order::AFTER, cudf::null_order::BEFORE}, gpu::stream(), mr());
        auto cols = sorted->release();
        index->keys = std::move(cols[0]);
        index->offsets = std::move(cols[1]);
        index->validFrom = std::move(cols[2]);
    } else {
        std::vector<cudf::table_view> views;
        for (auto& p : parts) {
            views.push_back(p->view());
        }
        auto all = parts.size() == 1 ? std::move(parts[0])
                                     : cudf::concatenate(views, gpu::stream(), mr());
        auto offs = idsToOffsets(all->view().column(1));
        auto sorted = cudf::sort_by_key(cudf::table_view({all->view().column(0), offs->view()}),
            cudf::table_view({all->view().column(0)}), {cudf::order::ASCENDING},
            {cudf::null_order::AFTER}, gpu::stream(), mr());
        auto cols = sorted->release();
        index->keys = std::move(cols[0]);
        index->offsets = std::move(cols[1]);
    }
    gpu::stream().sync(); // other connections read it on their own streams
    table.pkIndex = index;
    return index;
}

std::shared_ptr<const PkIndex> extendIndex(const PkIndex& index, const cudf::column_view& keys,
    const cudf::column_view& offsets, const cudf::column_view* validFrom) {
    gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: what a write stores outlives its statement
    if (index.validFrom && validFrom) {
        std::vector<cudf::order> orders{cudf::order::ASCENDING, cudf::order::ASCENDING};
        std::vector<cudf::null_order> nulls{cudf::null_order::AFTER, cudf::null_order::BEFORE};
        auto sortedNew = cudf::sort_by_key(cudf::table_view({keys, offsets, *validFrom}),
            cudf::table_view({keys, *validFrom}), orders, nulls, gpu::stream(), mr());
        auto merged = cudf::merge(
            {cudf::table_view({index.keys->view(), index.offsets->view(), index.validFrom->view()}),
                sortedNew->view()},
            {0, 2}, orders, nulls, gpu::stream(), mr());
        auto cols = merged->release();
        auto result = std::make_shared<PkIndex>();
        result->keys = std::move(cols[0]);
        result->offsets = std::move(cols[1]);
        result->validFrom = std::move(cols[2]);
        return result;
    }
    auto sortedNew = cudf::sort_by_key(cudf::table_view({keys, offsets}), cudf::table_view({keys}),
        {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
    auto merged = cudf::merge({cudf::table_view({index.keys->view(), index.offsets->view()}),
                                  sortedNew->view()},
        {0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
    auto cols = merged->release();
    auto result = std::make_shared<PkIndex>();
    result->keys = std::move(cols[0]);
    result->offsets = std::move(cols[1]);
    return result;
}

std::shared_ptr<const PkIndex> removeFromIndex(const PkIndex& index,
    const cudf::column_view& sortedOffsets) {
    gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: what a write stores outlives its statement
    auto gone = cudf::contains(sortedOffsets, index.offsets->view(), gpu::stream(), mr());
    auto keep = cudf::unary_operation(gone->view(), cudf::unary_operator::NOT, gpu::stream(), mr());
    std::vector<cudf::column_view> columns{index.keys->view(), index.offsets->view()};
    if (index.validFrom) {
        columns.push_back(index.validFrom->view());
    }
    auto kept = cudf::apply_boolean_mask(cudf::table_view(columns), keep->view(), gpu::stream(), mr());
    auto cols = kept->release();
    auto result = std::make_shared<PkIndex>();
    result->keys = std::move(cols[0]);
    result->offsets = std::move(cols[1]);
    if (index.validFrom) {
        result->validFrom = std::move(cols[2]);
    }
    return result;
}

std::unique_ptr<cudf::column> lookupKeys(const PkIndex& index, const cudf::column_view& keys) {
    auto n = index.keys->size();
    auto m = keys.size();
    if (n == 0 || m == 0) {
        return cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, m,
            m ? cudf::mask_state::ALL_NULL : cudf::mask_state::UNALLOCATED, gpu::stream(), mr());
    }
    if (keys.type() != index.keys->type()) {
        throw RuntimeException("Primary key lookup with keys of the wrong type.");
    }
    if (fastLookupSupported(keys.type())) {
        return fastLookup(index.keys->view(), index.offsets->view(), keys);
    }
    auto pos = cudf::lower_bound(cudf::table_view({index.keys->view()}), cudf::table_view({keys}),
        {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
    cudf::numeric_scalar<size_type> lo(0, true, gpu::stream(), mr());
    cudf::numeric_scalar<size_type> hi(n - 1, true, gpu::stream(), mr());
    auto clamped = cudf::clamp(pos->view(), lo, hi, gpu::stream(), mr());
    auto cand = cudf::gather(cudf::table_view({index.keys->view(), index.offsets->view()}),
        clamped->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    auto eq = cudf::binary_operation(cand->view().column(0), keys, cudf::binary_operator::EQUAL,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
    cudf::numeric_scalar<bool> no(false, true, gpu::stream(), mr());
    auto mask = cudf::replace_nulls(eq->view(), no, gpu::stream(), mr());
    cudf::numeric_scalar<int64_t> null(0, false, gpu::stream(), mr());
    return cudf::copy_if_else(cand->view().column(1), null, mask->view(), gpu::stream(), mr());
}

// ---------------------------------------------------------------- topology

namespace {

std::unique_ptr<cudf::table> liveRels(const catalog::TableEntry& entry, const TableData& rel,
    const std::vector<property_id_t>& columns) {
    rowsInOneColumn(rel.numRows, "the adjacency lists of " + entry.name);
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (uint32_t s = 0; s < rel.segments.size(); s++) {
        parts.push_back(std::move(readSegmentRows(entry, rel, s, columns).table));
    }
    if (parts.empty()) {
        std::vector<std::unique_ptr<cudf::column>> cols;
        for (size_t i = 0; i < columns.size(); i++) {
            cols.push_back(sequenceColumn(0, 0));
        }
        return std::make_unique<cudf::table>(std::move(cols));
    }
    if (parts.size() == 1) {
        return std::move(parts[0]);
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    return cudf::concatenate(views, gpu::stream(), mr());
}

} // namespace

namespace {

// The same CSR over more vertices: the new vertices have no edges (offsets padded with numEdges).
graph::Csr extendCsr(const graph::Csr& old, int64_t numSources, int64_t numTargets) {
    graph::Csr out(numSources, numTargets, old.numEdges(),
        gpu::isHostMemory(old.offsets().data()) ? gpu::hostResource() : gpu::memoryResource());
    auto s = gpu::stream().get();
    GG_CUDA_CHECK(cudaMemcpyAsync(out.offsets().data(), old.offsets().data(),
        (old.numSources() + 1) * sizeof(int64_t), cudaMemcpyDefault, s));
    if (numSources > old.numSources()) {
        cudf::mutable_column_view offsets(cudf::data_type{cudf::type_id::INT64},
            static_cast<cudf::size_type>(numSources + 1), out.offsets().data(), nullptr, 0);
        cudf::numeric_scalar<int64_t> e(old.numEdges(), true, gpu::stream(), mr());
        cudf::fill_in_place(offsets, static_cast<cudf::size_type>(old.numSources() + 1),
            static_cast<cudf::size_type>(numSources + 1), e, gpu::stream());
    }
    if (old.numEdges() > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(out.indices().data(), old.indices().data(),
            old.numEdges() * sizeof(int64_t), cudaMemcpyDefault, s));
        GG_CUDA_CHECK(cudaMemcpyAsync(out.edgeIds().data(), old.edgeIds().data(),
            old.numEdges() * sizeof(int64_t), cudaMemcpyDefault, s));
    }
    return out;
}

} // namespace

// Which cached topologies are on the device. Together they get at most three quarters of it, so that working memory always
// keeps the rest; the most recently used stay, and a topology nobody is reading moves to pinned host memory to make room,
// where the same kernels read it through the same view, and back when it is wanted and fits. A reader holds a pin for as long
// as it may hold views of the arrays: only a topology without pins moves. Cached topologies are few and large, so one lock
// over a linear search is fine.
class TopologyResidency {
public:
    static TopologyResidency& instance() {
        static auto* residency = new TopologyResidency; // topologies may go after main
        return *residency;
    }

    void add(const graph::Topology* topology) {
        std::lock_guard lock(mutex_);
        const bool onDevice = !gpu::isHostMemory(topology->forward.indices().data()) && !gpu::isHostMemory(topology->forward.offsets().data());
        entries_[topology] = Entry{const_cast<graph::Topology*>(topology), topology->deviceBytes(), onDevice, 0, ++clock_};
        deviceBytes_ += onDevice ? topology->deviceBytes() : 0;
    }

    void remove(const graph::Topology* topology) {
        std::lock_guard lock(mutex_);
        auto it = entries_.find(topology);
        deviceBytes_ -= it->second.onDevice ? it->second.bytes : 0;
        entries_.erase(it);
    }

    // Whether `bytes` more can be on the device, after moving what is idle away.
    bool makeRoom(uint64_t bytes) {
        std::lock_guard lock(mutex_);
        return makeRoomLocked(bytes);
    }

    std::shared_ptr<const graph::Topology> pin(std::shared_ptr<const graph::Topology> topology) {
        std::lock_guard lock(mutex_);
        auto& entry = entries_.at(topology.get());
        entry.lastUse = ++clock_;
        // Only with no reader on it (audit C-1): move() replaces the arrays and frees the old ones, and a reader's
        // views point into them. A topology that readers found on the host stays there until the last of them is gone.
        if (!entry.onDevice && entry.pins == 0 && makeRoomLocked(entry.bytes)) {
            move(entry, true);
        }
        entry.pins++;
        const auto* raw = topology.get();
        return std::shared_ptr<const graph::Topology>(std::make_shared<Pin>(std::move(topology)), raw);
    }

private:
    struct Entry {
        graph::Topology* topology;
        uint64_t bytes;
        bool onDevice;
        int pins;
        uint64_t lastUse;
    };
    struct Pin {
        std::shared_ptr<const graph::Topology> topology;
        explicit Pin(std::shared_ptr<const graph::Topology> t) : topology(std::move(t)) {}
        ~Pin() {
            auto& residency = instance();
            std::lock_guard lock(residency.mutex_);
            residency.entries_.at(topology.get()).pins--;
        }
    };

    bool makeRoomLocked(uint64_t bytes) {
        const uint64_t share = gpu::memoryLimit() / 4 * 3;
        if (bytes > share) {
            return false;
        }
        while (deviceBytes_ + bytes > share) {
            Entry* oldest = nullptr;
            for (auto& [key, entry] : entries_) {
                if (entry.onDevice && entry.pins == 0 && (!oldest || entry.lastUse < oldest->lastUse)) {
                    oldest = &entry;
                }
            }
            if (!oldest || !move(*oldest, false)) {
                return false;
            }
        }
        return true;
    }

    static graph::Csr copyCsr(const graph::Csr& from, rmm::device_async_resource_ref memory) {
        graph::Csr to(from.numSources(), from.numTargets(), from.numEdges(), memory);
        const auto copy = [](auto& out, const auto& in) {
            if (in.size() > 0) {
                GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), in.data(), in.size() * sizeof(int64_t), cudaMemcpyDefault, gpu::stream().get()));
            }
        };
        copy(to.offsets(), from.offsets());
        copy(to.indices(), from.indices());
        copy(to.edgeIds(), from.edgeIds());
        return to;
    }

    // False if the other side has no room: it stays where it is.
    bool move(Entry& entry, bool toDevice) {
        gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: not the memory of the statement that pins it
        try {
            gpu::DeviceOnlyScope deviceOnly; // on the device for real, or not at all
            auto memory = toDevice ? gpu::memoryResource() : gpu::hostResource();
            graph::Topology moved;
            moved.forward = copyCsr(entry.topology->forward, memory);
            moved.backward = copyCsr(entry.topology->backward, memory);
            gpu::stream().sync();
            // Kernels of readers that have closed may still run on their own streams.
            GG_CUDA_CHECK(cudaDeviceSynchronize());
            *entry.topology = std::move(moved);
            entry.onDevice = toDevice;
            deviceBytes_ = toDevice ? deviceBytes_ + entry.bytes : deviceBytes_ - entry.bytes;
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    std::mutex mutex_;
    std::unordered_map<const graph::Topology*, Entry> entries_;
    uint64_t deviceBytes_ = 0;
    uint64_t clock_ = 0;
};

// What building in one piece takes at its peak: the edges twice while they are put together, four arrays for the
// sort, and the arrays of the result.
constexpr uint64_t IN_ONE_PIECE_BYTES_PER_EDGE = 100;
// KERN-B2: what merging a carried topology with the appended rels takes besides the result (see topologyOf).
constexpr uint64_t MERGE_BYTES_PER_EDGE = 48;

// Passes over the live rels, a segment at a time, without copying what needs no copy.
void forEachLiveBatch(const TableData& rel, const std::vector<property_id_t>& columns,
    const std::function<void(const cudf::table_view&)>& batch) {
    for (const auto& s : rel.segments) {
        auto views = segmentViews(rel, *s, columns, s->numOffsets);
        const cudf::table_view all(views.views);
        if (auto mask = s->numRows < s->numOffsets ? s->liveMask() : nullptr) {
            auto live = cudf::apply_boolean_mask(all, mask->view(), gpu::stream(), mr());
            batch(live->view());
        } else {
            batch(all);
        }
        gpu::stream().sync(); // the kernels are done with this segment's columns before they can be evicted
    }
}

graph::Topology buildTopologyInBatches(const TableData& rel, int64_t numFrom, int64_t numTo, uint64_t working,
    rmm::device_async_resource_ref memory) {
    graph::TopologyBuilder builder(numFrom, numTo, static_cast<int64_t>(rel.numOffsets), working, memory);
    forEachLiveBatch(rel, {SRC_COLUMN, DST_COLUMN}, [&](const cudf::table_view& edges) {
        builder.count(edges.column(0), edges.column(1));
    });
    forEachLiveBatch(rel, {SRC_COLUMN, DST_COLUMN, ID_COLUMN}, [&](const cudf::table_view& edges) {
        builder.place(edges.column(0), edges.column(1), edges.column(2));
    });
    return builder.finish();
}

namespace {

std::atomic<bool> topologyMergeEnabled{true};
std::atomic<uint64_t> relTopologyMergesCount{0};
std::atomic<uint64_t> relTopologyFullBuildsCount{0};

// KERN-B2: SRC, DST and offset (INT64) of the live rels at offsets from `from` on, in offset order.
std::unique_ptr<cudf::table> liveRelsFrom(const TableData& rel, uint64_t from) {
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (const auto& s : rel.segments) {
        const uint64_t end = s->startOffset + static_cast<uint64_t>(s->numOffsets);
        if (end <= from || s->numRows == 0) {
            continue;
        }
        const auto begin = static_cast<size_type>(from > s->startOffset ? from - s->startOffset : 0);
        const auto count = s->numOffsets - begin;
        auto views = segmentViews(rel, *s, {SRC_COLUMN, DST_COLUMN}, count);
        auto offsets = sequenceColumn(static_cast<int64_t>(s->startOffset) + begin, count);
        const cudf::table_view range({cudf::slice(views.views[0], {begin, s->numOffsets})[0],
            cudf::slice(views.views[1], {begin, s->numOffsets})[0], offsets->view()});
        auto mask = s->numRows < s->numOffsets ? s->liveMask() : nullptr;
        if (mask) {
            parts.push_back(cudf::apply_boolean_mask(range, cudf::slice(mask->view(), {begin, s->numOffsets})[0],
                gpu::stream(), mr()));
        } else {
            parts.push_back(std::make_unique<cudf::table>(range, gpu::stream(), mr()));
        }
        gpu::stream().sync(); // done with the segment's columns before their pins go
    }
    if (parts.empty()) {
        std::vector<std::unique_ptr<cudf::column>> cols;
        for (int i = 0; i < 3; i++) {
            cols.push_back(sequenceColumn(0, 0));
        }
        return std::make_unique<cudf::table>(std::move(cols));
    }
    if (parts.size() == 1) {
        return std::move(parts[0]);
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    return cudf::concatenate(views, gpu::stream(), mr());
}

// KERN-B2: whether each offset below `covered` is live in this version, one byte per offset.
rmm::device_uvector<uint8_t> liveBelow(const TableData& rel, uint64_t covered) {
    rmm::device_uvector<uint8_t> live(covered, gpu::stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemsetAsync(live.data(), 1, covered, gpu::stream().get()));
    for (const auto& s : rel.segments) {
        if (s->startOffset >= covered || s->numRows == s->numOffsets) {
            continue;
        }
        const auto rows = std::min<uint64_t>(static_cast<uint64_t>(s->numOffsets), covered - s->startOffset);
        if (s->numRows == 0) {
            GG_CUDA_CHECK(cudaMemsetAsync(live.data() + s->startOffset, 0, rows, gpu::stream().get()));
            continue;
        }
        auto mask = s->liveMask();
        if (!mask) {
            continue;
        }
        if (mask->nullable()) {
            throw InternalException("liveBelow: a live mask has NULLs");
        }
        GG_CUDA_CHECK(cudaMemcpyAsync(live.data() + s->startOffset, mask->view().data<uint8_t>(), rows,
            cudaMemcpyDefault, gpu::stream().get()));
        gpu::stream().sync(); // before the mask's pin goes
    }
    return live;
}

} // namespace

void setTopologyMergeEnabled(bool enabled) {
    topologyMergeEnabled = enabled;
}

uint64_t relTopologyMerges() {
    return relTopologyMergesCount.load();
}

uint64_t relTopologyFullBuilds() {
    return relTopologyFullBuildsCount.load();
}

std::shared_ptr<const graph::Topology> topologyOf(const catalog::TableEntry& entry,
    const TableData& rel, int64_t numFrom, int64_t numTo) {
    std::lock_guard lock(rel.cacheMutex);
    auto key = std::make_pair(numFrom, numTo);
    auto& residency = TopologyResidency::instance();
    auto it = rel.topologies.find(key);
    if (it != rel.topologies.end()) {
        return residency.pin(it->second);
    }
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: built for every reader, not the statement's memory
    std::shared_ptr<const graph::Topology> topology;
    auto own = [&](graph::Topology built) {
        topology = std::shared_ptr<const graph::Topology>(new graph::Topology(std::move(built)), [](const graph::Topology* t) {
            TopologyResidency::instance().remove(t);
            delete t;
        });
        residency.add(topology.get());
    };
    // Only the node tables grew since a cached topology of these rels: pad it (O(V + E) copies)
    // instead of sorting again.
    for (auto& [k, cached] : rel.topologies) {
        if (k.first <= numFrom && k.second <= numTo) {
            const auto held = residency.pin(cached); // it must not move while it is copied
            graph::Topology padded;
            padded.forward = extendCsr(held->forward, numFrom, numTo);
            padded.backward = extendCsr(held->backward, numTo, numFrom);
            gpu::stream().sync();
            own(std::move(padded));
            break;
        }
    }
    // KERN-B2: the topology of an earlier version that only appends and deletes led from to this one
    // (`incidence`): every rel live here below `covered` is in it with its ends, plus some rels deleted since.
    // This version's topology is that one without the rels no longer live, merged with a small topology of the
    // live rels from `covered` on: the same arrays a build gives, in O(E) copies instead of a sort of every rel.
    if (!topology && rel.incidence && topologyMergeEnabled.load()) {
        const uint64_t covered = rel.incidenceCovered;
        const auto base = residency.pin(rel.incidence); // it must not move while it is read
        const auto onDevice = [](const graph::Csr& c) {
            return !gpu::isHostMemory(c.offsets().data()) && !gpu::isHostMemory(c.indices().data()) &&
                   !gpu::isHostMemory(c.edgeIds().data());
        };
        const auto baseEdges = static_cast<uint64_t>(base->forward.numEdges());
        const uint64_t maxAdded = covered <= rel.numOffsets ? rel.numOffsets - covered : 0;
        const uint64_t result = 2 * 2 * sizeof(int64_t) * rel.numRows + sizeof(int64_t) * static_cast<uint64_t>(numFrom + numTo + 2);
        // Working memory: the appended rels read and copied (3 INT64 columns, twice while concatenated), their
        // topology built in one piece, the liveness of the covered offsets, and per direction the base's
        // sources, a filtered copy and the result's sources. The pinned base counts as cache but cannot go.
        const uint64_t working = MERGE_BYTES_PER_EDGE * rel.numRows + (IN_ONE_PIECE_BYTES_PER_EDGE + 48) * maxAdded + covered;
        const uint64_t limit = gpu::memoryLimit();
        const uint64_t cache = totalCacheBytes();
        const uint64_t used = gpu::memoryUsed();
        const uint64_t baseBytes = base->deviceBytes();
        const uint64_t evictable = cache > baseBytes ? cache - baseBytes : 0;
        const uint64_t held = used > evictable ? used - evictable : 0;
        const uint64_t room = limit > held ? limit - held : 0;
        if (working + result <= room && covered <= rel.numOffsets && base->forward.numSources() <= numFrom &&
            base->forward.numTargets() <= numTo && onDevice(base->forward) && onDevice(base->backward) &&
            rel.numRows <= baseEdges + maxAdded && rel.numRows <= uint64_t{std::numeric_limits<cudf::size_type>::max()} &&
            residency.makeRoom(result)) {
            std::optional<graph::Topology> merged;
            try {
                auto appended = liveRelsFrom(rel, covered);
                const auto added = static_cast<uint64_t>(appended->num_rows());
                // Every live rel below `covered` is in the base: base edges >= live rels - added, the rest are dead.
                // A delta as large as the base is cheaper to sort with it.
                if (baseEdges + added >= rel.numRows && added <= std::max<uint64_t>(baseEdges, 1024)) {
                    // Endpoints checked as the build checks them (same exception).
                    auto delta = graph::buildTopology(appended->view().column(0), appended->view().column(1),
                        appended->view().column(2), numFrom, numTo);
                    appended.reset();
                    graph::MaskView keep;
                    rmm::device_uvector<uint8_t> live(0, gpu::stream(), gpu::memoryResource());
                    if (baseEdges + added > rel.numRows) {
                        live = liveBelow(rel, covered);
                        keep.values = live.data();
                        keep.size = static_cast<int64_t>(covered);
                    }
                    merged.emplace();
                    merged->forward = graph::mergeCsr(base->forward.view(), keep, delta.forward.view(), numFrom, numTo);
                    merged->backward = graph::mergeCsr(base->backward.view(), keep, delta.backward.view(), numTo, numFrom);
                    gpu::stream().sync();
                    if (static_cast<uint64_t>(merged->forward.numEdges()) != rel.numRows ||
                        static_cast<uint64_t>(merged->backward.numEdges()) != rel.numRows) {
                        // The carried topology does not hold what it should: build from all rels instead.
                        static std::once_flag logged;
                        std::call_once(logged, [&] {
                            std::fprintf(stderr, "creekdb: merged topology of %s has %lld rels, the version %llu; built instead\n",
                                entry.name.c_str(), static_cast<long long>(merged->forward.numEdges()),
                                static_cast<unsigned long long>(rel.numRows));
                        });
                        merged.reset();
                    }
                }
            } catch (const std::bad_alloc&) {
                merged.reset(); // the full build below picks its batched form by the memory left
            }
            if (merged) {
                own(std::move(*merged));
                relTopologyMergesCount++;
            }
        }
    }
    if (!topology) {
        relTopologyFullBuildsCount++;
        const uint64_t edges = rel.numRows;
        const uint64_t bytes = 2 * 2 * sizeof(int64_t) * edges + sizeof(int64_t) * static_cast<uint64_t>(numFrom + numTo + 2);
        const uint64_t limit = gpu::memoryLimit();
        const uint64_t cache = totalCacheBytes();
        const uint64_t used = gpu::memoryUsed();
        const uint64_t held = used > cache ? used - cache : 0; // what eviction cannot free
        const uint64_t room = limit > held ? limit - held : 0;
        const bool onHost = !residency.makeRoom(bytes);
        // In batches nothing is limited by a column's size, only by memory.
        if (onHost || IN_ONE_PIECE_BYTES_PER_EDGE * edges > room || edges > uint64_t{std::numeric_limits<cudf::size_type>::max()}) {
            own(buildTopologyInBatches(rel, numFrom, numTo, std::max<uint64_t>(room / 2, uint64_t{1} << 20),
                onHost ? gpu::hostResource() : gpu::memoryResource()));
        } else {
            auto columns = liveRels(entry, rel, {SRC_COLUMN, DST_COLUMN, ID_COLUMN});
            auto edgeIds = idsToOffsets(columns->view().column(2));
            own(graph::buildTopology(columns->view().column(0), columns->view().column(1), edgeIds->view(), numFrom, numTo));
        }
    }
    if (rel.topologies.size() >= 4) {
        rel.topologies.erase(rel.topologies.begin());
    }
    gpu::stream().sync(); // other connections read it on their own streams
    rel.topologies[key] = topology;
    rel.incidence.reset(); // KERN-B2: the topologies hold the rels now (relsTouching reads them first)
    rel.incidenceCovered = 0;
    return residency.pin(std::move(topology));
}

namespace {

std::atomic<uint64_t> relSegmentsScannedCount{0};
std::atomic<uint64_t> relTopologyBuildsCount{0};
// KERN-B7: a scan that would read at least this many rels builds the topology instead; later deletes of
// this rel version and of the versions that only deletes made from it look the rels up in it.
constexpr uint64_t BUILD_INCIDENCE_MIN_ROWS = uint64_t{1} << 16;
// ...and at least 1/BUILD_INCIDENCE_MIN_SHARE of the rel table's rows.
constexpr uint64_t BUILD_INCIDENCE_MIN_SHARE = 4;
// Up to this many nodes are copied to the host for the zone-map test of each segment; more are tested
// against their range only.
constexpr cudf::size_type HOST_NODES_MAX = 4096;

std::unique_ptr<cudf::column> concatenateAll(std::vector<std::unique_ptr<cudf::column>> parts) {
    if (parts.empty()) {
        return sequenceColumn(0, 0);
    }
    if (parts.size() == 1) {
        return std::move(parts[0]);
    }
    std::vector<cudf::column_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    return cudf::concatenate(views, gpu::stream(), mr());
}

} // namespace

uint64_t relSegmentsScanned() {
    return relSegmentsScannedCount.load();
}

uint64_t relTopologyBuilds() {
    return relTopologyBuildsCount.load();
}

std::unique_ptr<cudf::column> relsTouching(const catalog::TableEntry& entry, const TableData& rel,
    const cudf::column_view& nodeOffsetsIn, bool bySrc, uint32_t log2, int64_t numFrom, int64_t numTo) {
    if (nodeOffsetsIn.size() == 0 || rel.numRows == 0) {
        return sequenceColumn(0, 0);
    }
    std::unique_ptr<cudf::column> noNulls;
    cudf::column_view nodeOffsets = nodeOffsetsIn;
    if (nodeOffsets.has_nulls()) {
        noNulls = std::move(cudf::drop_nulls(cudf::table_view({nodeOffsets}), {0}, gpu::stream(), mr())->release()[0]);
        nodeOffsets = noNulls->view();
        if (nodeOffsets.size() == 0) {
            return sequenceColumn(0, 0);
        }
    }
    const auto endColumn = bySrc ? SRC_COLUMN : DST_COLUMN;
    // KERN-B7: the rels of these nodes from a topology where there is one: exact for this version (a read
    // built it), or carried by deletes from an earlier version (`incidence`: may hold rels deleted since,
    // and lacks the rels at offsets from `covered` on). The rest is scanned, segment by segment.
    std::shared_ptr<const graph::Topology> topology;
    uint64_t covered = 0;
    bool exact = false;
    {
        std::lock_guard lock(rel.cacheMutex);
        if (!rel.topologies.empty()) {
            topology = rel.topologies.rbegin()->second;
            covered = rel.numOffsets;
            exact = true;
        } else if (rel.incidence) {
            topology = rel.incidence;
            covered = rel.incidenceCovered;
        }
    }
    // Segments with offsets past `covered` whose zone map on the node's end may hold one of the nodes.
    std::vector<uint32_t> toScan;
    for (uint32_t s = 0; s < rel.segments.size(); s++) {
        auto& seg = *rel.segments[s];
        if (seg.numRows > 0 && seg.startOffset + static_cast<uint64_t>(seg.numOffsets) > covered) {
            toScan.push_back(s);
        }
    }
    if (!toScan.empty()) {
        // Zone maps (chunk statistics: exact or a superset of the values, deleted rows included).
        std::vector<int64_t> nodes;
        int64_t lo = 0, hi = 0;
        if (nodeOffsets.size() <= HOST_NODES_MAX) {
            nodes.resize(static_cast<size_t>(nodeOffsets.size()));
            GG_CUDA_CHECK(cudaMemcpyAsync(nodes.data(), nodeOffsets.data<int64_t>(), nodes.size() * sizeof(int64_t),
                cudaMemcpyDeviceToHost, gpu::stream().get()));
            gpu::stream().sync();
            for (auto& n : nodes) {
                n = static_cast<int64_t>(offsetOf(n));
            }
            std::sort(nodes.begin(), nodes.end());
            lo = nodes.front();
            hi = nodes.back();
        } else {
            auto [mn, mx] = cudf::minmax(nodeOffsets, gpu::stream(), mr());
            lo = static_cast<int64_t>(offsetOf(static_cast<cudf::numeric_scalar<int64_t>&>(*mn).value(gpu::stream())));
            hi = static_cast<int64_t>(offsetOf(static_cast<cudf::numeric_scalar<int64_t>&>(*mx).value(gpu::stream())));
            if (lo > hi) { // packed ids of different tables: no range
                lo = 0;
                hi = std::numeric_limits<int64_t>::max();
            }
        }
        auto mayHold = [&](const Segment& seg) {
            auto stats = seg.column(endColumn).stats();
            if (stats.min.isNull() || stats.max.isNull()) {
                return stats.nullCount < static_cast<uint64_t>(seg.numOffsets); // unknown bounds
            }
            const auto mn = stats.min.get<int64_t>(), mx = stats.max.get<int64_t>();
            if (graph::internalIdTable(mn) != graph::internalIdTable(mx)) {
                return true;
            }
            const auto a = static_cast<int64_t>(offsetOf(mn)), b = static_cast<int64_t>(offsetOf(mx));
            if (b < lo || a > hi) {
                return false;
            }
            if (nodes.empty()) {
                return true;
            }
            auto it = std::lower_bound(nodes.begin(), nodes.end(), a);
            return it != nodes.end() && *it <= b;
        };
        std::vector<uint32_t> kept;
        uint64_t rows = 0;
        for (auto s : toScan) {
            if (mayHold(*rel.segments[s])) {
                kept.push_back(s);
                rows += rel.segments[s]->numRows;
            }
        }
        toScan = std::move(kept);
        // Build when the scan would read many rels and a good part of the table (the build reads all of it).
        if (!exact && numFrom >= 0 && numTo >= 0 && rows >= BUILD_INCIDENCE_MIN_ROWS &&
            rows * BUILD_INCIDENCE_MIN_SHARE >= rel.numRows) {
            try {
                relTopologyBuildsCount++;
                topology = topologyOf(entry, rel, numFrom, numTo);
                covered = rel.numOffsets;
                exact = true;
                toScan.clear();
            } catch (const std::bad_alloc&) {
                // Out of memory (device and host): the scan needs much less. topologyOf stored nothing.
            }
        }
    }
    std::vector<std::unique_ptr<cudf::column>> parts;
    if (topology) {
        auto held = TopologyResidency::instance().pin(topology);
        graph::ExpandOptions options;
        options.direction = bySrc ? graph::Direction::FORWARD : graph::Direction::BACKWARD;
        graph::Expander expander(*held, nodeOffsets, options);
        std::vector<std::unique_ptr<cudf::column>> found;
        while (!expander.done()) {
            auto r = expander.next();
            if (r.numRows() > 0) {
                found.push_back(std::move(r.edge));
            }
        }
        if (!found.empty()) {
            auto edges = toOffsets(concatenateAll(std::move(found))->view());
            if (!exact && rel.numRows < rel.numOffsets) {
                auto live = liveAt(rel, edges->view(), log2);
                auto kept = cudf::apply_boolean_mask(cudf::table_view({edges->view()}), live->view(), gpu::stream(), mr());
                edges = std::move(kept->release()[0]);
            }
            if (edges->size() > 0) {
                parts.push_back(std::move(edges));
            }
        }
    }
    for (auto s : toScan) {
        relSegmentsScannedCount++;
        auto rows = readSegmentRows(entry, rel, s, {endColumn, ID_COLUMN});
        auto ends = idsToOffsets(rows.table->view().column(0));
        auto hit = cudf::contains(nodeOffsets, ends->view(), gpu::stream(), mr());
        auto ids = cudf::apply_boolean_mask(cudf::table_view({rows.table->view().column(1)}),
            hit->view(), gpu::stream(), mr());
        if (ids->num_rows() == 0) {
            continue;
        }
        auto offsets = idsToOffsets(ids->view().column(0));
        if (rel.segments[s]->startOffset < covered) { // the part below `covered` came from the topology
            cudf::numeric_scalar<int64_t> bound(static_cast<int64_t>(covered), true, gpu::stream());
            auto ge = cudf::binary_operation(offsets->view(), bound,
                cudf::binary_operator::GREATER_EQUAL, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
            auto kept = cudf::apply_boolean_mask(cudf::table_view({offsets->view()}), ge->view(), gpu::stream(), mr());
            offsets = std::move(kept->release()[0]);
        }
        if (offsets->size() > 0) {
            parts.push_back(std::move(offsets));
        }
    }
    if (parts.empty()) {
        return sequenceColumn(0, 0);
    }
    const bool sorted = !topology; // scanned segments come in offset order
    auto all = concatenateAll(std::move(parts));
    if (sorted || all->size() <= 1) {
        return all;
    }
    // The expansion gives a rel once per occurrence of its node in nodeOffsets: duplicates go here.
    auto out = cudf::sort(cudf::table_view({all->view()}), {}, {}, gpu::stream(), mr());
    if (nodeOffsets.size() > 1) {
        out = cudf::unique(out->view(), {0}, cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL,
            gpu::stream(), mr());
    }
    return std::move(out->release()[0]);
}

std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>> dedupLast(
    const cudf::column_view& positions) {
    auto idx = sequenceColumn(0, positions.size());
    auto noNulls = cudf::drop_nulls(cudf::table_view({positions, idx->view()}), {0}, gpu::stream(),
        mr());
    auto distinct = cudf::stable_distinct(noNulls->view(), {0},
        cudf::duplicate_keep_option::KEEP_LAST, cudf::null_equality::EQUAL,
        cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
    auto sorted = cudf::sort_by_key(distinct->view(), cudf::table_view({distinct->view().column(0)}),
        {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
    auto cols = sorted->release();
    return {std::move(cols[0]), std::move(cols[1])};
}

} // namespace creekdb::storage
