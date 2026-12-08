// Transaction APIs for the planner and temporal operators: distinct estimates, zone-map pruning,
// storage info, MERGE on the primary key and per-snapshot T-CSRs.
#include <cmath>

#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/approx_distinct_count.hpp>
#include <cudf/replace.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include "common/gpu.h"
#include "graph/csr.h"
#include "storage/column_util.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/storage_manager.h"
#include "storage/temporal_codec.h"
#include "storage/temporal_store.h"
#include "storage/transaction.h"
#include "storage/value_column.h"
#include "temporal/shortcuts.h"
#include "temporal/tcsr.h"

namespace creekdb::storage {

int segmentDevice(table_id_t table, uint32_t segment, int numDevices) {
    return numDevices <= 1 ? 0 : static_cast<int>((table + segment) % static_cast<uint32_t>(numDevices));
}

namespace {

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

} // namespace

uint64_t Transaction::distinctCount(table_id_t table, property_id_t column) const {
    auto& data = tableData(table);
    if (column == ID_COLUMN) {
        return data.numRows;
    }
    {
        std::lock_guard lock(data.cacheMutex);
        auto it = data.distinctEstimates.find(column);
        if (it != data.distinctEstimates.end() && it->second.fresh()) {
            // KERN-O11: an estimate from before recent writes. A column whose values were nearly all
            // distinct grows with the rows; otherwise the values repeat and the count stays.
            const auto& e = it->second;
            uint64_t d = e.value;
            if (e.rowsAt >= 32 && e.value * 10 >= e.rowsAt * 9 && data.numRows > e.rowsAt) {
                d = e.value + (data.numRows - e.rowsAt);
            }
            return std::min<uint64_t>(d, data.numRows);
        }
    }
    auto& entry = entryOf(catalog(), table);
    auto type = columnType(entry, column);
    uint64_t estimate = 0;
    if (data.segments.size() == 1 && data.numRows == data.numOffsets) {
        estimate = data.segments[0]->column(column).exactStats().distinctCount;
    } else if (!data.segments.empty() && hasOrder(type)) {
        // HyperLogLog over the live rows of every segment (ST-15), on the GPU.
        countStatisticsPass();
        std::unique_ptr<cudf::approx_distinct_count> sketch;
        for (uint32_t s = 0; s < data.segments.size(); s++) {
            auto rows = readSegmentRows(entry, data, s, {column});
            if (!sketch) {
                sketch = std::make_unique<cudf::approx_distinct_count>(rows.table->view(), 12,
                    cudf::null_policy::EXCLUDE, cudf::nan_policy::NAN_IS_VALID, gpu::stream(), mr());
            } else {
                sketch->add(rows.table->view(), gpu::stream());
            }
        }
        estimate = sketch->estimate(gpu::stream());
    } else {
        for (auto& seg : data.segments) {
            estimate = std::max(estimate, seg->column(column).exactStats().distinctCount);
        }
    }
    estimate = std::min<uint64_t>(estimate, data.numRows);
    std::lock_guard lock(data.cacheMutex);
    data.distinctEstimates[column] = {estimate, data.numRows, 0};
    return estimate;
}

double Transaction::residentFraction(table_id_t table, property_id_t column) const {
    auto& data = tableData(table);
    double total = 0, resident = 0;
    for (const auto& seg : data.segments) {
        if (seg->columns.count(column) == 0) {
            continue;
        }
        const auto& chunk = seg->column(column);
        total += chunk.numRows();
        resident += chunk.isResident() ? chunk.numRows() : 0;
    }
    return total > 0 ? resident / total : 1;
}

std::vector<uint32_t> Transaction::segmentsMatching(table_id_t table, property_id_t column,
    CompareOp op, const Value& value) const {
    auto& data = tableData(table);
    std::vector<uint32_t> result;
    for (uint32_t s = 0; s < data.segments.size(); s++) {
        auto& seg = *data.segments[s];
        if (seg.numRows == 0) {
            continue;
        }
        auto stats = columnStats(table, s, column);
        bool keep = true;
        switch (op) {
        case CompareOp::IS_NULL:
            keep = stats.nullCount > 0;
            break;
        case CompareOp::IS_NOT_NULL:
            keep = stats.nullCount < static_cast<uint64_t>(seg.numOffsets);
            break;
        default: {
            if (value.isNull()) {
                keep = false; // comparisons with NULL are never true
                break;
            }
            if (stats.min.isNull() || stats.max.isNull()) {
                // All NULL (ordered type) or no order: only the unordered case can match.
                keep = !hasOrder(stats.min.type()) && stats.nullCount < static_cast<uint64_t>(seg.numOffsets);
                break;
            }
            if (value.type() != stats.min.type()) {
                break; // cannot compare: keep the segment
            }
            if ((value.type().id() == TypeID::DOUBLE && std::isnan(value.get<double>())) ||
                (value.type().id() == TypeID::FLOAT && std::isnan(value.get<float>()))) {
                break; // a comparison with NaN has no order (<> holds for every row)
            }
            int lo = compareValues(stats.min, value); // min vs value
            int hi = compareValues(stats.max, value); // max vs value
            switch (op) {
            case CompareOp::EQ: keep = lo <= 0 && hi >= 0; break;
            case CompareOp::NE: keep = !(lo == 0 && hi == 0); break;
            case CompareOp::LT: keep = lo < 0; break;
            case CompareOp::LE: keep = lo <= 0; break;
            case CompareOp::GT: keep = hi > 0; break;
            case CompareOp::GE: keep = hi >= 0; break;
            default: break;
            }
        }
        }
        if (keep) {
            result.push_back(s);
        }
    }
    return result;
}

uint64_t Transaction::planVersion(table_id_t table) const {
    return tableData(table).planVersion;
}

uint64_t Transaction::tableVersion(table_id_t table) const {
    return tableData(table).version;
}

std::optional<Transaction::RowChanges> Transaction::changesSince(table_id_t table, uint64_t version) const {
    auto& data = tableData(table);
    RowChanges result;
    if (data.version == version) {
        return result;
    }
    for (auto change = data.changes; change; change = change->previous) {
        if (change->insertedTo > change->insertedFrom) {
            result.inserted.emplace_back(change->insertedFrom, change->insertedTo);
        }
        if (change->deleted) {
            result.deleted.push_back(change->deleted);
        }
        if (change->updated) {
            result.updated.emplace_back(change->updatedProperty, change->updated);
        }
        if (change->fromVersion == version) {
            return result;
        }
    }
    return std::nullopt;
}

std::vector<std::pair<uint32_t, int>> Transaction::gpuPlacement(table_id_t table, int numDevices) const {
    std::vector<std::pair<uint32_t, int>> result;
    auto& data = tableData(table);
    for (uint32_t s = 0; s < data.segments.size(); s++) {
        result.emplace_back(s, segmentDevice(table, s, numDevices));
    }
    return result;
}

std::vector<ChunkInfo> Transaction::storageInfo(table_id_t table) const {
    auto& data = tableData(table);
    std::vector<ChunkInfo> result;
    for (uint32_t s = 0; s < data.segments.size(); s++) {
        auto& seg = *data.segments[s];
        auto add = [&](property_id_t id, const ColumnChunk& c) {
            result.push_back({table, s, id, c.version(), static_cast<uint64_t>(c.numRows()),
                c.isResident(), c.isResident() ? c.deviceBytes() : 0, c.file().path, c.encoding()});
        };
        for (auto& [id, chunk] : seg.columns) {
            add(id, *chunk);
        }
        if (auto live = std::atomic_load(&seg.liveChunk)) { // a checkpoint may be storing it
            add(LIVE_COLUMN, *live);
        }
    }
    return result;
}

void Transaction::prefetch(table_id_t table, const std::vector<property_id_t>& columns,
    const std::vector<uint32_t>& segments) const {
    auto& data = tableData(table);
    std::vector<std::shared_ptr<const ColumnChunk>> chunks;
    auto add = [&](const Segment& seg) {
        for (auto c : columns) {
            auto it = seg.columns.find(c);
            if (it != seg.columns.end() && !it->second->isResident()) {
                chunks.push_back(it->second);
            }
        }
        if (auto live = std::atomic_load(&seg.liveChunk); live && !live->isResident()) {
            chunks.push_back(std::move(live));
        }
    };
    if (segments.empty()) {
        for (auto& seg : data.segments) {
            add(*seg);
        }
    } else {
        for (auto s : segments) {
            add(*data.segments.at(s));
        }
    }
    manager_.prefetch(std::move(chunks));
}

MergeResult Transaction::mergeNodes(table_id_t nodeTable,
    const std::vector<property_id_t>& properties, const cudf::table_view& columns) {
    requireWrite();
    auto& entry = catalog().getTable(nodeTable);
    auto pkIt = std::find(properties.begin(), properties.end(), entry.primaryKey);
    if (pkIt == properties.end()) {
        throw RuntimeException("MERGE on " + entry.name + " needs its primary key.");
    }
    auto keys = columns.column(static_cast<int>(pkIt - properties.begin()));
    if (keys.null_count() > 0) {
        throw RuntimeException("Found NULL, which violates the non-null constraint of the "
                               "primary key column.");
    }
    auto existing = lookupPrimaryKey(nodeTable, keys);
    auto missing = cudf::is_null(existing->view(), gpu::stream(), mr());
    // The first row of each missing key creates the node.
    auto idx = sequenceColumn(0, keys.size());
    auto missingRows = cudf::apply_boolean_mask(cudf::table_view({keys, idx->view()}),
        missing->view(), gpu::stream(), mr());
    auto firsts = cudf::stable_distinct(missingRows->view(), {0},
        cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL,
        cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
    auto creators = firsts->view().column(1);
    if (creators.size() > 0) {
        auto newRows = cudf::gather(columns, creators, cudf::out_of_bounds_policy::DONT_CHECK,
            gpu::stream(), mr());
        insertNodes(nodeTable, properties, newRows->view());
    }
    MergeResult result;
    result.offsets = lookupPrimaryKey(nodeTable, keys);
    auto created = boolColumn(false, keys.size());
    auto trues = boolColumn(true, creators.size());
    auto scattered = cudf::scatter(cudf::table_view({trues->view()}), creators,
        cudf::table_view({created->view()}), gpu::stream(), mr());
    result.created = std::move(scattered->release()[0]);
    return result;
}

std::shared_ptr<const temporal::TemporalGraph> Transaction::temporalGraph(table_id_t relConnection,
    property_id_t timeColumn, property_id_t weightColumn) const {
    auto& entry = entryOf(catalog(), relConnection);
    if (!entry.isRel()) {
        throw RuntimeException(entry.name + " is not a rel table.");
    }
    auto conn = *entry.findConnection(relConnection);
    if (conn.src != conn.dst) {
        throw RuntimeException("A temporal graph needs a rel table whose FROM and TO tables are "
                               "the same; " + entry.name + " connects two tables.");
    }
    if (timeColumn == catalog::INVALID_PROPERTY_ID) {
        timeColumn = entry.temporal.eventTime;
        if (timeColumn == catalog::INVALID_PROPERTY_ID) {
            throw RuntimeException("Rel table " + entry.name + " has no EVENT TIME.");
        }
    }
    auto timeType = columnType(entry, timeColumn).id();
    if (timeType != TypeID::INT64 && timeType != TypeID::INT32 && timeType != TypeID::TIMESTAMP &&
        timeType != TypeID::DATE) {
        return nullptr;
    }
    bool weighted = weightColumn != catalog::INVALID_PROPERTY_ID;
    if (weighted) {
        auto weightType = columnType(entry, weightColumn).id();
        if (weightType != TypeID::FLOAT && weightType != TypeID::DOUBLE) {
            return nullptr;
        }
    }
    auto numVertices = static_cast<int64_t>(numOffsets(conn.src));
    if (numVertices >= INT32_MAX) {
        throw RuntimeException("Temporal graphs support at most 2^31 - 1 vertices.");
    }
    auto& data = tableData(relConnection);
    std::lock_guard lock(data.cacheMutex);
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: built for every reader, not the statement's memory
    TableData::TemporalGraphKey key{timeColumn, weightColumn, numVertices};
    // ST-T7: a compressed T-CSR comes back bit-identical; the bucket index is derived again.
    auto decoded = [&](TableData::CachedTemporalGraph& cached) {
        if (!cached.graph && cached.compressed) {
            auto graph = std::make_shared<temporal::TemporalGraph>();
            graph->out = decompressTemporalCsr(*cached.compressed->out);
            graph->in = decompressTemporalCsr(*cached.compressed->in);
            if (auto minDegree = manager_.config().temporalBucketMinDegree; minDegree > 0) {
                graph->out.buildBucketIndex(minDegree, manager_.config().temporalBuckets);
                graph->in.buildBucketIndex(minDegree, manager_.config().temporalBuckets);
            }
            cached.graph = std::move(graph);
            cached.compressed.reset();
        }
    };
    if (auto it = data.temporalGraphs.find(key); it != data.temporalGraphs.end()) {
        decoded(it->second);
        return it->second.graph;
    }
    // The events past `from`, as a T-CSR of their own.
    auto eventsFrom = [&](uint64_t from) -> std::shared_ptr<temporal::TemporalGraph> {
        std::vector<property_id_t> columns{SRC_COLUMN, DST_COLUMN, ID_COLUMN, timeColumn};
        if (weighted) {
            columns.push_back(weightColumn);
        }
        std::vector<std::unique_ptr<cudf::table>> parts;
        for (auto s = static_cast<uint32_t>(from >> segmentSizeLog2()); s < data.segments.size(); s++) {
            auto rows = readSegmentRows(entry, data, s, columns);
            auto table = cudf::drop_nulls(rows.table->view(), {3}, gpu::stream(), mr());
            if (from > data.segments[s]->startOffset) {
                auto offsets = idsToOffsets(table->view().column(2));
                cudf::numeric_scalar<int64_t> limit(static_cast<int64_t>(from), true, gpu::stream(), mr());
                auto keep = cudf::binary_operation(offsets->view(), limit, cudf::binary_operator::GREATER_EQUAL,
                    cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
                table = cudf::apply_boolean_mask(table->view(), keep->view(), gpu::stream(), mr());
            }
            parts.push_back(std::move(table));
        }
        std::unique_ptr<cudf::table> all;
        if (parts.size() == 1) {
            all = std::move(parts[0]);
        } else if (!parts.empty()) {
            std::vector<cudf::table_view> views;
            for (auto& p : parts) {
                views.push_back(p->view());
            }
            all = cudf::concatenate(views, gpu::stream(), mr());
        }
        auto graph = std::make_shared<temporal::TemporalGraph>();
        if (!all) {
            std::vector<std::unique_ptr<cudf::column>> empty;
            for (int i = 0; i < 4; i++) {
                empty.push_back(sequenceColumn(0, 0));
            }
            auto v = cudf::table(std::move(empty));
            *graph = temporal::buildTemporalGraph(v.view().column(0), v.view().column(1), v.view().column(3),
                v.view().column(2), std::nullopt, static_cast<int32_t>(numVertices));
            return graph;
        }
        auto v = all->view();
        if (v.column(3).null_count() > 0) {
            // A rel without an event time is not an event (V21): MATCH never matches it at a time,
            // PROJECT_TEMPORAL_GRAPH drops it, so the T-CSR leaves it out too instead of failing.
            auto timed = cudf::is_valid(v.column(3), gpu::stream(), mr());
            all = cudf::apply_boolean_mask(v, timed->view(), gpu::stream(), mr());
            v = all->view();
        }
        if (weighted && v.column(4).null_count() > 0) {
            return nullptr;
        }
        *graph = temporal::buildTemporalGraph(v.column(0), v.column(1), v.column(3), v.column(2),
            weighted ? std::optional<cudf::column_view>(v.column(4)) : std::nullopt,
            static_cast<int32_t>(numVertices));
        return graph;
    };
    // A base from an earlier version of these rels, or of the node table with fewer vertices.
    std::shared_ptr<temporal::TemporalGraph> graph;
    auto tryBase = [&](std::map<TableData::TemporalGraphKey, TableData::CachedTemporalGraph>& bases) {
        for (auto it = bases.rbegin(); it != bases.rend() && !graph; ++it) {
            auto [time, weight, vertices] = it->first;
            if (time != timeColumn || weight != weightColumn || vertices > numVertices) {
                continue;
            }
            decoded(it->second);
            auto added = eventsFrom(it->second.coveredOffsets);
            if (added) {
                graph = appendToTemporalGraph(*it->second.graph, *added);
            }
        }
    };
    tryBase(data.temporalGraphs);
    tryBase(data.temporalGraphBases);
    if (graph) {
        manager_.noteTemporalGraph(false);
    } else {
        graph = eventsFrom(0);
        if (!graph) {
            return nullptr;
        }
        manager_.noteTemporalGraph(true);
    }
    if (auto minDegree = manager_.config().temporalBucketMinDegree; minDegree > 0) {
        graph->out.buildBucketIndex(minDegree, manager_.config().temporalBuckets); // ST-T4
        graph->in.buildBucketIndex(minDegree, manager_.config().temporalBuckets);
    }
    gpu::stream().sync(); // other connections read it on their own streams
    data.temporalGraphs[key] = {graph, data.numOffsets};
    data.temporalGraphBases.clear();
    return graph;
}

uint64_t Transaction::temporalGraphBytes(table_id_t relConnection) const {
    auto& data = tableData(relConnection);
    std::lock_guard lock(data.cacheMutex);
    uint64_t bytes = 0;
    for (auto& [key, cached] : data.temporalGraphs) {
        bytes += cached.graph ? cached.graph->deviceBytes() : cached.compressed ? cached.compressed->bytes() : 0;
    }
    return bytes;
}

std::shared_ptr<const temporal::ShortcutTable> Transaction::temporalShortcuts(table_id_t relConnection) const {
    auto& entry = entryOf(catalog(), relConnection);
    if (!entry.isRel() || !entry.temporal.hasEventTime()) {
        return nullptr;
    }
    const auto* index = catalog().findIndex(entry.id, temporal::SHORTCUT_INDEX_NAME);
    if (!index) {
        return nullptr;
    }
    auto config = temporal::parseShortcutOptions(index->options);
    auto& data = tableData(relConnection);
    auto graph = temporalGraph(relConnection);
    if (!graph) {
        return nullptr;
    }
    std::lock_guard lock(data.cacheMutex);
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: built for every reader, not the statement's memory
    if (data.temporalShortcuts && data.temporalShortcuts->config() == config &&
        data.temporalShortcuts->numVertices() == graph->numVertices()) {
        return data.temporalShortcuts;
    }
    std::shared_ptr<const temporal::ShortcutTable> table;
    auto base = data.temporalShortcuts ? data.temporalShortcuts : data.temporalShortcutBase;
    auto covered = data.temporalShortcuts ? data.numOffsets : data.temporalShortcutCovered;
    if (base && base->config() == config && base->numVertices() <= graph->numVertices()) {
        // The rows past what the base covers, if they all come at or after what it has.
        std::vector<std::unique_ptr<cudf::table>> parts;
        for (auto s = static_cast<uint32_t>(covered >> segmentSizeLog2()); s < data.segments.size(); s++) {
            auto rows = readSegmentRows(entry, data, s, {SRC_COLUMN, DST_COLUMN, ID_COLUMN, entry.temporal.eventTime});
            auto kept = cudf::drop_nulls(rows.table->view(), {3}, gpu::stream(), mr());
            auto offsets = idsToOffsets(kept->view().column(2));
            cudf::numeric_scalar<int64_t> limit(static_cast<int64_t>(covered), true, gpu::stream(), mr());
            auto keep = cudf::binary_operation(offsets->view(), limit, cudf::binary_operator::GREATER_EQUAL,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
            parts.push_back(cudf::apply_boolean_mask(kept->view(), keep->view(), gpu::stream(), mr()));
        }
        std::vector<cudf::table_view> views;
        for (auto& p : parts) {
            views.push_back(p->view());
        }
        std::unique_ptr<cudf::table> events;
        if (views.size() == 1) {
            events = std::move(parts[0]);
        } else if (!views.empty()) {
            events = cudf::concatenate(views, gpu::stream(), mr());
        }
        if (!events || events->num_rows() == 0) {
            table = temporal::extendShortcuts(*base, *graph, cudf::empty_like(cudf::column_view(cudf::data_type{cudf::type_id::INT32}, 0, nullptr, nullptr, 0))->view(),
                cudf::empty_like(cudf::column_view(cudf::data_type{cudf::type_id::INT32}, 0, nullptr, nullptr, 0))->view(),
                cudf::empty_like(cudf::column_view(cudf::data_type{cudf::type_id::INT64}, 0, nullptr, nullptr, 0))->view());
        } else {
            auto v = events->view();
            auto times = timeAsInt64(v.column(3));
            auto least = cudf::reduce(times->view(), *cudf::make_min_aggregation<cudf::reduce_aggregation>(),
                cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
            if (static_cast<cudf::numeric_scalar<int64_t>&>(*least).value(gpu::stream()) >= base->watermark()) {
                auto narrow = [&](const cudf::column_view& ids) {
                    auto offsets = idsToOffsets(ids);
                    return cudf::cast(offsets->view(), cudf::data_type{cudf::type_id::INT32}, gpu::stream(), mr());
                };
                auto src = narrow(v.column(0));
                auto dst = narrow(v.column(1));
                table = temporal::extendShortcuts(*base, *graph, src->view(), dst->view(), times->view());
            }
        }
        if (table) {
            manager_.noteShortcuts(false);
        }
    }
    if (!table) {
        table = temporal::buildShortcuts(*graph, config);
        manager_.noteShortcuts(true);
    }
    gpu::stream().sync(); // other connections read it on their own streams
    data.temporalShortcuts = table;
    data.temporalShortcutBase.reset();
    return table;
}

std::shared_ptr<const cudf::table> Transaction::validTimesInCsrOrder(table_id_t relConnection, bool backward) const {
    auto& entry = entryOf(catalog(), relConnection);
    auto& t = entry.temporal;
    if (!entry.isRel() || !t.hasValidTime()) {
        return nullptr;
    }
    auto conn = *entry.findConnection(relConnection);
    auto topo = topology(relConnection);
    auto& data = tableData(relConnection);
    const std::tuple<int64_t, int64_t, bool> key{static_cast<int64_t>(numOffsets(conn.src)), static_cast<int64_t>(numOffsets(conn.dst)), backward};
    std::lock_guard lock(data.cacheMutex);
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: built for every reader, not the statement's memory
    if (auto it = data.validTimesInCsrOrder.find(key); it != data.validTimesInCsrOrder.end()) {
        return it->second;
    }
    const auto csr = backward ? topo->backward.view() : topo->forward.view();
    const cudf::column_view edges(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(csr.numEdges), csr.edgeIds, nullptr, 0);
    auto gathered = gatherRows(entry, data, edges, {t.validFrom, t.validTo}, segmentSizeLog2());
    cudf::numeric_scalar<int64_t> infinity(INT64_MAX, true, gpu::stream(), mr());
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (int c = 0; c < 2; c++) {
        auto wide = timeAsInt64(gathered->view().column(c));
        cols.push_back(cudf::replace_nulls(wide->view(), infinity, gpu::stream(), mr()));
    }
    auto table = std::make_shared<const cudf::table>(std::move(cols));
    gpu::stream().sync();
    data.validTimesInCsrOrder[key] = table;
    return table;
}

std::shared_ptr<const graph::Topology> Transaction::snapshotTopology(table_id_t relConnection, const Value& time) const {
    auto& entry = entryOf(catalog(), relConnection);
    auto& t = entry.temporal;
    if (!entry.isRel() || !t.hasValidTime() || time.isNull() || entry.findProperty(t.validFrom)->type != time.type()) {
        return nullptr;
    }
    auto conn = *entry.findConnection(relConnection);
    auto numFrom = static_cast<int64_t>(numOffsets(conn.src));
    auto numTo = static_cast<int64_t>(numOffsets(conn.dst));
    auto& data = tableData(relConnection);
    TableData::SnapshotKey key{time.toString(), numFrom, numTo};
    std::lock_guard lock(data.cacheMutex);
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: built for every reader, not the statement's memory
    auto& cache = data.snapshotTopologies;
    for (auto it = cache.begin(); it != cache.end(); ++it) {
        if (it->first == key) {
            cache.splice(cache.begin(), cache, it); // most recently used first
            return cache.front().second;
        }
    }
    auto column = valuesToColumn({time}, time.type());
    auto at = cudf::get_element(column->view(), 0, gpu::stream(), mr());
    const cudf::data_type bools{cudf::type_id::BOOL8};
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (uint32_t s = 0; s < data.segments.size(); s++) {
        auto& seg = *data.segments[s];
        // The block summary leaves out the segments with nothing valid at this time.
        auto from = seg.column(t.validFrom).stats();
        auto to = seg.column(t.validTo).stats();
        if ((!from.min.isNull() && compareValues(from.min, time) > 0) ||
            (to.nullCount == 0 && !to.max.isNull() && compareValues(to.max, time) <= 0) || seg.numRows == 0) {
            continue;
        }
        auto rows = readSegmentRows(entry, data, s, {SRC_COLUMN, DST_COLUMN, ID_COLUMN, t.validFrom, t.validTo});
        auto v = rows.table->view();
        auto begun = cudf::binary_operation(v.column(3), *at, cudf::binary_operator::LESS_EQUAL, bools, gpu::stream(), mr());
        auto notEnded = cudf::binary_operation(*at, v.column(4), cudf::binary_operator::LESS, bools, gpu::stream(), mr());
        auto open = cudf::is_null(v.column(4), gpu::stream(), mr());
        cudf::numeric_scalar<bool> no(false, true, gpu::stream(), mr());
        auto ended = cudf::replace_nulls(notEnded->view(), no, gpu::stream(), mr());
        auto within = cudf::binary_operation(open->view(), ended->view(), cudf::binary_operator::LOGICAL_OR, bools, gpu::stream(), mr());
        auto started = cudf::replace_nulls(begun->view(), no, gpu::stream(), mr());
        auto keep = cudf::binary_operation(started->view(), within->view(), cudf::binary_operator::LOGICAL_AND, bools, gpu::stream(), mr());
        parts.push_back(cudf::apply_boolean_mask(v.select(std::vector<int>{0, 1, 2}), keep->view(), gpu::stream(), mr()));
    }
    std::shared_ptr<graph::Topology> topology;
    if (parts.empty()) {
        auto none = sequenceColumn(0, 0);
        topology = std::make_shared<graph::Topology>(graph::buildTopology(none->view(), none->view(), none->view(), numFrom, numTo));
    } else {
        std::vector<cudf::table_view> views;
        for (auto& p : parts) {
            views.push_back(p->view());
        }
        auto all = parts.size() == 1 ? std::move(parts[0]) : cudf::concatenate(views, gpu::stream(), mr());
        auto edgeIds = idsToOffsets(all->view().column(2));
        topology = std::make_shared<graph::Topology>(graph::buildTopology(all->view().column(0), all->view().column(1),
            edgeIds->view(), numFrom, numTo));
    }
    manager_.noteSnapshotTopology();
    gpu::stream().sync(); // other connections read it on their own streams
    cache.emplace_front(std::move(key), topology);
    while (cache.size() > 8) {
        cache.pop_back();
    }
    return topology;
}

} // namespace creekdb::storage
