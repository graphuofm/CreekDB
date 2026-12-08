#include "storage/transaction.h"

#include <algorithm>

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/aggregation.hpp>
#include <cudf/sorting.hpp>
#include <cudf/unary.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/stream_compaction.hpp>

#include "common/gpu.h"
#include "graph/csr.h"
#include "storage/column_util.h"
#include "storage/storage_manager.h"
#include "storage/table_data.h"
#include "storage/secondary_index.h"
#include "storage/table_ops.h"
#include "storage/value_column.h"
#include "storage/wal.h"

#include <cctype>

namespace creekdb::storage {

using cudf::size_type;

namespace {

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

bool allTrue(const cudf::column_view& mask) {
    if (mask.size() == 0) {
        return true;
    }
    auto agg = cudf::make_all_aggregation<cudf::reduce_aggregation>();
    auto result = cudf::reduce(mask, *agg, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(),
        mr());
    auto& s = static_cast<cudf::numeric_scalar<bool>&>(*result);
    return s.is_valid(gpu::stream()) && s.value(gpu::stream());
}

// First value appearing twice in `keys` (no nulls), or NULL.
Value firstDuplicate(const cudf::column_view& keys, const LogicalType& type) {
    auto n = keys.size();
    if (n < 2) {
        return Value::null(type);
    }
    auto sorted = cudf::sort(cudf::table_view({keys}), {}, {}, gpu::stream(), mr());
    auto a = cudf::slice(sorted->view().column(0), {0, n - 1}, gpu::stream())[0];
    auto b = cudf::slice(sorted->view().column(0), {1, n}, gpu::stream())[0];
    auto eq = cudf::binary_operation(a, b, cudf::binary_operator::EQUAL,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
    auto dups = cudf::apply_boolean_mask(cudf::table_view({a}), eq->view(), gpu::stream(), mr());
    if (dups->num_rows() == 0) {
        return Value::null(type);
    }
    return columnValue(dups->view().column(0), type, 0);
}

// First row of `values` where `mask` is true.
Value firstWhere(const cudf::column_view& values, const cudf::column_view& mask,
    const LogicalType& type) {
    auto hits = cudf::apply_boolean_mask(cudf::table_view({values}), mask, gpu::stream(), mr());
    if (hits->num_rows() == 0) {
        return Value::null(type);
    }
    return columnValue(hits->view().column(0), type, 0);
}

std::string duplicateKeyMessage(const Value& key) {
    return "Found duplicated primary key value " + key.toString() +
           ", which violates the uniqueness constraint of the primary key column.";
}

std::unique_ptr<cudf::column> notNull(const cudf::column_view& col) {
    return cudf::is_valid(col, gpu::stream(), mr());
}

cudf::column_view int64View(const rmm::device_uvector<int64_t>& v) {
    return cudf::column_view(cudf::data_type{cudf::type_id::INT64}, static_cast<size_type>(v.size()),
        v.data(), nullptr, 0);
}

// Number of neighbors of each node offset in a CSR / CSC.
std::unique_ptr<cudf::column> degrees(const graph::Csr& csr, const cudf::column_view& nodes) {
    auto offsets = int64View(csr.offsets());
    auto begin = cudf::gather(cudf::table_view({offsets}), nodes,
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    cudf::numeric_scalar<int64_t> one(1, true, gpu::stream(), mr());
    auto next = cudf::binary_operation(nodes, one, cudf::binary_operator::ADD,
        cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
    auto end = cudf::gather(cudf::table_view({offsets}), next->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    return cudf::binary_operation(end->view().column(0), begin->view().column(0),
        cudf::binary_operator::SUB, cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
}

} // namespace

Transaction::Transaction(StorageManager& manager, uint64_t id, TransactionMode mode,
    std::shared_ptr<const DatabaseState> snapshot)
    : manager_(manager), id_(id), mode_(mode), snapshot_(snapshot), state_(std::move(snapshot)) {
    if (mode_ == TransactionMode::READ_WRITE) {
        wal_ = std::make_unique<WalWriter>(!manager.inMemory(), manager.config().bulkCommitBytes);
    }
}

Transaction::~Transaction() {
    if (idle_) {
        std::lock_guard lock(idle_->mutex); // waits for a timeout rollback running on another thread
        idle_->txn = nullptr;
    }
    if (active_) {
        try {
            manager_.rollback(*this);
        } catch (...) {
        }
    }
    delete reads_.load(); // KERN-O1; last, since the rollback above may still read tables
}

int64_t Transaction::snapshotTs() const {
    return snapshot_->commitTs;
}

const catalog::Catalog& Transaction::catalog() const {
    return *state_->catalog;
}

void Transaction::requireWrite() const {
    if (!active_) {
        throw TransactionException("The transaction has already ended.");
    }
    if (mode_ != TransactionMode::READ_WRITE) {
        throw TransactionException("Cannot execute write operations in a read-only transaction.");
    }
}

const TableData& Transaction::tableData(table_id_t table) const {
    if (recording_.load(std::memory_order_acquire)) {
        if (auto* reads = reads_.load(std::memory_order_acquire)) {
            reads->add(table);
        }
    }
    auto it = state_->tables.find(table);
    if (it == state_->tables.end()) {
        throw RuntimeException("Table id " + std::to_string(table) + " has no data.");
    }
    return *it->second;
}

void Transaction::recordReads(bool on) const {
    if (on) {
        auto* reads = reads_.load(std::memory_order_acquire);
        if (!reads) {
            reads = new TableReads();
            reads_.store(reads, std::memory_order_release);
        } else {
            for (auto& word : reads->bits) {
                word.store(0, std::memory_order_relaxed);
            }
        }
    }
    recording_.store(on, std::memory_order_release);
}

std::vector<table_id_t> Transaction::recordedReads() const {
    std::vector<table_id_t> tables;
    if (auto* reads = reads_.load(std::memory_order_acquire)) {
        for (size_t w = 0; w < reads->bits.size(); w++) {
            const auto word = reads->bits[w].load(std::memory_order_relaxed);
            for (int b = 0; b < 64; b++) {
                if (word & (uint64_t{1} << b)) {
                    tables.push_back(static_cast<table_id_t>(w * 64 + b));
                }
            }
        }
    }
    return tables;
}

std::optional<Transaction::PlanState> Transaction::planState(table_id_t table) const {
    auto it = state_->tables.find(table);
    if (it == state_->tables.end()) {
        return std::nullopt;
    }
    return PlanState{it->second->planVersion, it->second->numRows};
}

void Transaction::setTable(table_id_t table, std::shared_ptr<const TableData> data) {
    auto next = std::make_shared<DatabaseState>(*state_);
    if (data) {
        // IX-10: the new version takes over the old one's sorted indexes, brought up to date when read.
        if (auto old = state_->tables.find(table); old != state_->tables.end()) {
            carrySecondaryIndexes(*old->second, *data);
        }
        next->tables[table] = std::move(data);
    } else {
        next->tables.erase(table);
    }
    state_ = std::move(next);
}

void Transaction::logCatalogIfChanged() {
    if (catalogDirty_) {
        wal_->catalog(*state_->catalog);
        catalogDirty_ = false;
    }
}

void Transaction::checkInterrupt() const {
    if (interrupt_ && interrupt_->load()) {
        throw InterruptException("Interrupted.");
    }
    if (interruptCheck_) {
        interruptCheck_();
    }
}

// ---------------------------------------------------------------- reads

uint64_t Transaction::numOffsets(table_id_t table) const {
    return tableData(table).numOffsets;
}

uint64_t Transaction::numRows(table_id_t table) const {
    return tableData(table).numRows;
}

uint32_t Transaction::numSegments(table_id_t table) const {
    return static_cast<uint32_t>(tableData(table).segments.size());
}

uint32_t Transaction::segmentSizeLog2() const {
    return manager_.config().segmentSizeLog2;
}

SegmentInfo Transaction::segmentInfo(table_id_t table, uint32_t segment) const {
    auto& seg = *tableData(table).segments.at(segment);
    return {seg.startOffset, static_cast<uint64_t>(seg.numOffsets),
        static_cast<uint64_t>(seg.numRows)};
}

ColumnStats Transaction::columnStats(table_id_t table, uint32_t segment,
    property_id_t column, bool exact) const {
    auto& data = tableData(table);
    auto& seg = *data.segments.at(segment);
    if (column == ID_COLUMN) {
        ColumnStats s;
        s.min = Value::fixed(LogicalType(TypeID::INTERNAL_ID), makeInternalId(table, seg.startOffset));
        s.max = Value::fixed(LogicalType(TypeID::INTERNAL_ID),
            makeInternalId(table, seg.startOffset + seg.numOffsets - 1));
        s.distinctCount = static_cast<uint64_t>(seg.numRows);
        return s;
    }
    return exact ? seg.column(column).exactStats() : seg.column(column).stats();
}

TableStatistics Transaction::statistics(table_id_t table) const {
    auto& data = tableData(table);
    auto& entry = entryOf(catalog(), table);
    TableStatistics stats;
    stats.numRows = data.numRows;
    stats.numOffsets = data.numOffsets;
    for (auto& col : storedColumns(catalog(), table)) {
        ColumnStats merged;
        merged.min = Value::null(col.type);
        merged.max = Value::null(col.type);
        for (auto& seg : data.segments) {
            mergeStats(merged, seg->column(col.id).exactStats(), col.type); // shown by STATS_INFO: exact
        }
        // Distinct values cannot exceed the live rows.
        merged.distinctCount = std::min<uint64_t>(merged.distinctCount, data.numRows);
        stats.columns.emplace_back(col.id, std::move(merged));
    }
    (void)entry;
    return stats;
}

std::optional<ColumnStats> Transaction::estimatedColumnStats(table_id_t table, property_id_t column) const {
    auto& data = tableData(table);
    {
        std::lock_guard lock(data.cacheMutex);
        auto it = data.columnEstimates.find(column);
        if (it != data.columnEstimates.end() && it->second.fresh()) {
            return it->second.value;
        }
    }
    std::optional<LogicalType> type;
    for (auto& col : storedColumns(catalog(), table)) {
        if (col.id == column) {
            type = col.type;
        }
    }
    if (!type) {
        return std::nullopt;
    }
    ColumnStats merged;
    merged.min = Value::null(*type);
    merged.max = Value::null(*type);
    // Exact chunk statistics: the folded bounds of writes since the last recompute would stay otherwise.
    for (auto& seg : data.segments) {
        mergeStats(merged, seg->column(column).exactStats(), *type);
    }
    merged.distinctCount = std::min<uint64_t>(merged.distinctCount, data.numRows);
    std::lock_guard lock(data.cacheMutex);
    data.columnEstimates[column] = {merged, data.numRows, 0};
    return merged;
}

Chunk Transaction::readSegment(table_id_t table, uint32_t segment,
    const std::vector<property_id_t>& columns) const {
    auto& data = tableData(table);
    if (segment >= data.segments.size()) {
        throw RuntimeException("Segment " + std::to_string(segment) + " out of range.");
    }
    return readSegmentRows(entryOf(catalog(), table), data, segment, columns);
}

SegmentColumns Transaction::segmentColumns(table_id_t table, uint32_t segment,
    const std::vector<property_id_t>& columns) const {
    return storage::segmentColumns(tableData(table), segment, columns);
}

std::optional<int64_t> Transaction::rebuiltAsOf(table_id_t table) const {
    return tableData(table).rebuiltAsOf();
}

Chunk Transaction::gather(table_id_t table, const cudf::column_view& rows,
    const std::vector<property_id_t>& columns) const {
    auto& entry = entryOf(catalog(), table);
    auto offsets = toOffsets(rows);
    Chunk chunk;
    chunk.table = gatherRows(entry, tableData(table), offsets->view(), columns, segmentSizeLog2());
    for (auto c : columns) {
        chunk.names.push_back(columnName(entry, c));
        chunk.types.push_back(columnType(entry, c));
    }
    return chunk;
}

std::unique_ptr<cudf::column> Transaction::lookupPrimaryKey(table_id_t nodeTable,
    const cudf::column_view& keys) const {
    auto& entry = catalog().getTable(nodeTable);
    if (!entry.isNode()) {
        throw RuntimeException(entry.name + " is not a node table.");
    }
    auto index = primaryKeyIndex(entry, tableData(nodeTable));
    return lookupKeys(*index, keys);
}

std::shared_ptr<const graph::Topology> Transaction::topology(table_id_t relConnection) const {
    auto& entry = entryOf(catalog(), relConnection);
    if (!entry.isRel()) {
        throw RuntimeException(entry.name + " is not a rel table.");
    }
    auto conn = entry.findConnection(relConnection);
    return topologyOf(entry, tableData(relConnection),
        static_cast<int64_t>(numOffsets(conn->src)), static_cast<int64_t>(numOffsets(conn->dst)));
}

// ---------------------------------------------------------------- writes

std::optional<catalog::sequence_id_t> Transaction::defaultSequence(
    const catalog::TableEntry& entry, const catalog::PropertyDefinition& property) const {
    if (property.serial) {
        return catalog().serialSequence(entry.id, property.id);
    }
    // DEFAULT nextval('name'): the sequence fills the column like SERIAL does.
    auto& e = property.defaultExpression;
    std::string lower;
    for (auto c : e) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    if (lower.rfind("nextval(", 0) != 0 || lower.size() < 12 || lower.back() != ')') {
        return std::nullopt;
    }
    auto inner = lower.substr(8, lower.size() - 9);
    if (inner.size() < 2 || (inner.front() != '\'' && inner.front() != '"') ||
        inner.back() != inner.front()) {
        return std::nullopt;
    }
    // The name as written (sequence names match case-insensitively).
    auto name = inner.substr(1, inner.size() - 2);
    auto seq = catalog().findSequence(name);
    if (!seq) {
        throw RuntimeException("Sequence " + name + " in the DEFAULT of " + entry.name + "." +
                               property.name + " does not exist.");
    }
    return seq->id;
}

std::unique_ptr<cudf::column> Transaction::insertNodes(table_id_t nodeTable,
    cudf::size_type numRows) {
    return insertNodesImpl(nodeTable, {}, cudf::table_view(std::vector<cudf::column_view>{}),
        numRows);
}

std::unique_ptr<cudf::column> Transaction::insertNodes(table_id_t nodeTable,
    const std::vector<property_id_t>& properties, const cudf::table_view& columns) {
    if (properties.empty()) {
        throw InternalException("insertNodes without columns: use insertNodes(table, numRows)");
    }
    return insertNodesImpl(nodeTable, properties, columns, columns.num_rows());
}

std::unique_ptr<cudf::column> Transaction::insertNodesImpl(table_id_t nodeTable,
    const std::vector<property_id_t>& properties, const cudf::table_view& columns,
    cudf::size_type numRows) {
    requireWrite();
    auto& entry = catalog().getTable(nodeTable);
    if (!entry.isNode()) {
        throw RuntimeException(entry.name + " is not a node table.");
    }
    if (properties.size() != static_cast<size_t>(columns.num_columns())) {
        throw InternalException("insertNodes: properties and columns differ in number");
    }
    auto n = numRows;
    auto layout = storedColumns(catalog(), nodeTable);
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> views;
    for (auto& col : layout) {
        auto it = std::find(properties.begin(), properties.end(), col.id);
        auto def = entry.findProperty(col.id);
        if (!def) {
            // TX_FROM (set at commit), TX_VERSION.
            owned.push_back(constantColumn(col.id == TX_VERSION_COLUMN ? Value(int64_t{0})
                                                                       : Value::null(col.type),
                col.type, n));
            views.push_back(owned.back()->view());
        } else if (it != properties.end()) {
            auto view = columns.column(static_cast<int>(it - properties.begin()));
            if (!hasLayout(view, col.type)) {
                throw RuntimeException("Values for property " + def->name + " do not have type " +
                                       col.type.toString() + ".");
            }
            views.push_back(view);
        } else if (auto seq = defaultSequence(entry, *def)) {
            owned.push_back(nextValues(*seq, static_cast<uint64_t>(n)));
            if (col.type.id() != TypeID::INT64) {
                owned.back() = conformToType(std::move(owned.back()), col.type);
            }
            views.push_back(owned.back()->view());
        } else {
            owned.push_back(constantColumn(def->defaultValue, col.type, n));
            views.push_back(owned.back()->view());
        }
    }
    // CY-97: a key of several columns is indexed by one derived STRING.
    std::vector<cudf::column_view> keyViews;
    for (auto column : entry.keyColumns()) {
        keyViews.push_back(views[entry.propertyIndex(column)]);
        if (keyViews.back().null_count() > 0) {
            throw RuntimeException("Found NULL, which violates the non-null constraint of the "
                                   "primary key column.");
        }
    }
    std::unique_ptr<cudf::column> encodedKeys;
    if (entry.hasCompositeKey()) {
        encodedKeys = compositeKeyColumn(keyViews, entry.keyTypes());
    }
    const cudf::column_view keys = encodedKeys ? encodedKeys->view() : keyViews[0];
    const LogicalType keyType = encodedKeys ? LogicalType(TypeID::STRING) : entry.primaryKeyProperty().type;
    auto duplicate = [&](Value key) {
        return encodedKeys ? duplicateKeyMessage(Value(compositeKeyText(key.toString()))) : duplicateKeyMessage(key);
    };
    auto& data = tableData(nodeTable);
    auto index = primaryKeyIndex(entry, data);
    bool versioned = entry.temporal.withoutOverlaps;
    if (!versioned) {
        if (n > 1 && cudf::distinct_count(keys, cudf::null_policy::INCLUDE,
                         cudf::nan_policy::NAN_IS_VALID, gpu::stream()) != n) {
            throw RuntimeException(duplicate(firstDuplicate(keys, keyType)));
        }
        auto existing = lookupKeys(*index, keys);
        if (existing->null_count() < n) {
            auto found = notNull(existing->view());
            throw RuntimeException(duplicate(firstWhere(keys, found->view(), keyType)));
        }
    }
    logCatalogIfChanged();
    auto start = data.numOffsets;
    auto rows = cudf::table_view(views);
    auto next = appendRows(manager_, data, layout, rows, nullptr, true); // KERN-B1
    auto offsets = sequenceColumn(static_cast<int64_t>(start), n);
    if (versioned) {
        auto vf = views[entry.propertyIndex(entry.temporal.validFrom)];
        next->pkIndex = extendIndex(*index, keys, offsets->view(), &vf);
    } else {
        next->pkIndex = extendIndex(*index, keys, offsets->view());
    }
    {
        TableChange change;
        change.insertedFrom = start;
        change.insertedTo = start + static_cast<uint64_t>(n);
        recordChange(*next, data, std::move(change));
    }
    auto before = savepoint();
    setTable(nodeTable, next);
    if (versioned) {
        try {
            checkNoOverlap(nodeTable, keys);
        } catch (...) {
            rollbackTo(before);
            throw;
        }
    }
    wal_->append(nodeTable, start, rows);
    return offsets;
}

std::unique_ptr<cudf::column> Transaction::insertRels(table_id_t relConnection,
    const cudf::column_view& src, const cudf::column_view& dst,
    const std::vector<property_id_t>& properties, const cudf::table_view& columns) {
    requireWrite();
    auto& entry = entryOf(catalog(), relConnection);
    if (!entry.isRel()) {
        throw RuntimeException(entry.name + " is not a rel table.");
    }
    auto conn = *entry.findConnection(relConnection);
    // tstorage hook (TD-05): an end node with one row per valid-time version.
    if (catalog().getTable(conn.src).temporal.withoutOverlaps ||
        catalog().getTable(conn.dst).temporal.withoutOverlaps) {
        return insertRelsOverVersions(relConnection, src, dst, properties, columns);
    }
    return insertRelsRaw(relConnection, src, dst, properties, columns);
}

std::unique_ptr<cudf::column> Transaction::insertRelsRaw(table_id_t relConnection,
    const cudf::column_view& src, const cudf::column_view& dst,
    const std::vector<property_id_t>& properties, const cudf::table_view& columns) {
    auto& entry = entryOf(catalog(), relConnection);
    auto conn = *entry.findConnection(relConnection);
    auto n = src.size();
    if (dst.size() != n || (columns.num_columns() > 0 && columns.num_rows() != n) ||
        properties.size() != static_cast<size_t>(columns.num_columns())) {
        throw InternalException("insertRels: inputs differ in length");
    }
    if (src.null_count() > 0 || dst.null_count() > 0) {
        throw RuntimeException("Cannot insert a rel with a NULL endpoint into " + entry.name + ".");
    }
    auto srcOff = toOffsets(src);
    auto dstOff = toOffsets(dst);
    auto& srcEntry = catalog().getTable(conn.src);
    auto& dstEntry = catalog().getTable(conn.dst);
    auto& srcData = tableData(conn.src);
    auto& dstData = tableData(conn.dst);
    checkRange(srcOff->view(), srcData.numOffsets, "table " + srcEntry.name);
    checkRange(dstOff->view(), dstData.numOffsets, "table " + dstEntry.name);
    auto log2 = segmentSizeLog2();
    // A table without deleted rows has nothing to check.
    auto allLive = [&](const TableData& data, const cudf::column_view& offsets) {
        return data.numRows == data.numOffsets || allTrue(liveAt(data, offsets, log2)->view());
    };
    if (!allLive(srcData, srcOff->view()) || !allLive(dstData, dstOff->view())) {
        throw RuntimeException("Cannot insert a rel into " + entry.name +
                               " whose endpoint node has been deleted.");
    }
    auto& data = tableData(relConnection);
    if (entry.dstMultiplicity == catalog::Multiplicity::ONE ||
        entry.srcMultiplicity == catalog::Multiplicity::ONE) {
        auto topo = topology(relConnection);
        // V25 (review M16): with VALID TIME the ONE side holds per instant. A node that would get
        // a second rel is fine while the valid times of its rels are disjoint: the versions FOR
        // PORTION OF leaves are such rels, and counting them refused every split.
        const bool perInstant = entry.temporal.hasValidTime();
        std::unique_ptr<cudf::column> defaultFrom, defaultTo;
        auto timeOf = [&](property_id_t p, std::unique_ptr<cudf::column>& owner) {
            auto it = std::find(properties.begin(), properties.end(), p);
            if (it != properties.end()) {
                return columns.column(static_cast<int>(it - properties.begin()));
            }
            auto& def = *entry.findProperty(p);
            owner = constantColumn(def.defaultValue, def.type, n);
            return owner->view();
        };
        auto check = [&](const cudf::column_view& nodes, const graph::Csr& csr,
                         const char* direction, bool bySrc) {
            bool bad = cudf::distinct_count(nodes, cudf::null_policy::INCLUDE,
                           cudf::nan_policy::NAN_IS_VALID, gpu::stream()) != n;
            if (!bad) {
                auto deg = degrees(csr, nodes);
                cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream(), mr());
                auto pos = cudf::binary_operation(deg->view(), zero, cudf::binary_operator::GREATER,
                    cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
                bad = !allTrue(cudf::unary_operation(pos->view(), cudf::unary_operator::NOT,
                    gpu::stream(), mr())->view());
            }
            if (bad && perInstant) {
                cudf::table_view pending({nodes, timeOf(entry.temporal.validFrom, defaultFrom),
                    timeOf(entry.temporal.validTo, defaultTo)});
                bad = !onePerInstant(relConnection, nodes, bySrc, &pending);
            }
            if (bad) {
                throw RuntimeException("Insertion into " + entry.name + " (" +
                                       entry.multiplicityString() +
                                       ") would give a node more than one neighbour in the " +
                                       direction + (perInstant ? " direction at the same valid time." : " direction."));
            }
        };
        if (entry.dstMultiplicity == catalog::Multiplicity::ONE) {
            check(srcOff->view(), topo->forward, "forward", true);
        }
        if (entry.srcMultiplicity == catalog::Multiplicity::ONE) {
            check(dstOff->view(), topo->backward, "backward", false);
        }
    }
    auto layout = storedColumns(catalog(), relConnection);
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> views;
    owned.push_back(offsetsToIds(conn.src, srcOff->view()));
    views.push_back(owned.back()->view());
    owned.push_back(offsetsToIds(conn.dst, dstOff->view()));
    views.push_back(owned.back()->view());
    for (size_t i = 2; i < layout.size(); i++) {
        auto& col = layout[i];
        auto it = std::find(properties.begin(), properties.end(), col.id);
        auto def = entry.findProperty(col.id);
        if (!def) {
            // TX_FROM (set at commit), TX_VERSION.
            owned.push_back(constantColumn(col.id == TX_VERSION_COLUMN ? Value(int64_t{0})
                                                                       : Value::null(col.type),
                col.type, n));
            views.push_back(owned.back()->view());
        } else if (it != properties.end()) {
            auto view = columns.column(static_cast<int>(it - properties.begin()));
            if (!hasLayout(view, col.type)) {
                throw RuntimeException("Values for property " + def->name + " do not have type " +
                                       col.type.toString() + ".");
            }
            views.push_back(view);
        } else if (auto seq = defaultSequence(entry, *def)) {
            owned.push_back(nextValues(*seq, static_cast<uint64_t>(n)));
            if (col.type.id() != TypeID::INT64) {
                owned.back() = conformToType(std::move(owned.back()), col.type);
            }
            views.push_back(owned.back()->view());
        } else {
            owned.push_back(constantColumn(def->defaultValue, col.type, n));
            views.push_back(owned.back()->view());
        }
    }
    logCatalogIfChanged();
    auto start = data.numOffsets;
    auto rows = cudf::table_view(views);
    auto appended = appendRows(manager_, data, layout, rows, nullptr, true); // KERN-B1
    {
        // tstorage hook (TK-08): the T-CSRs stay valid for the old rows: the new ones are staged.
        std::lock_guard lock(data.cacheMutex);
        appended->temporalGraphBases = data.temporalGraphBases;
        for (auto& [key, cached] : data.temporalGraphs) {
            appended->temporalGraphBases[key] = cached;
        }
        // IX-T2: the same for the shortcut table.
        appended->temporalShortcutBase = data.temporalShortcuts ? data.temporalShortcuts : data.temporalShortcutBase;
        appended->temporalShortcutCovered = data.temporalShortcuts ? data.numOffsets : data.temporalShortcutCovered;
    }
    {
        TableChange change;
        change.insertedFrom = start;
        change.insertedTo = start + static_cast<uint64_t>(n);
        recordChange(*appended, data, std::move(change));
    }
    setTable(relConnection, std::move(appended));
    wal_->append(relConnection, start, rows);
    return sequenceColumn(static_cast<int64_t>(start), n);
}

void Transaction::updateProperty(table_id_t table, const cudf::column_view& rows,
    property_id_t property, const cudf::column_view& values) {
    requireWrite();
    auto& entry = entryOf(catalog(), table);
    auto def = entry.findProperty(property);
    if (!def) {
        throw RuntimeException("Table " + entry.name + " has no property id " +
                               std::to_string(property) + ".");
    }
    if (entry.isPrimaryKeyColumn(property)) {
        throw RuntimeException("Cannot set property " + def->name + " in table " + entry.name +
                               " because it is used as primary key.");
    }
    if (rows.size() != values.size()) {
        throw InternalException("updateProperty: rows and values differ in length");
    }
    if (!hasLayout(values, def->type)) {
        throw RuntimeException("Values for property " + def->name + " do not have type " +
                               def->type.toString() + ".");
    }
    auto& data = tableData(table);
    auto offsets = toOffsets(rows);
    checkRange(offsets->view(), data.numOffsets, "table " + entry.name);
    auto [sorted, idx] = dedupLast(offsets->view());
    if (sorted->size() == 0) {
        return;
    }
    auto vals = cudf::gather(cudf::table_view({values}), idx->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    logCatalogIfChanged();
    auto next = scatterColumn(manager_, data, StoredColumn{property, def->type}, sorted->view(),
        vals->view().column(0), nullptr, true); // KERN-B1
    // The key index and the topology do not depend on this property: carry them over.
    {
        std::lock_guard lock(data.cacheMutex);
        // The version index sorts by start time (TK-04): it follows that column.
        if (!(entry.temporal.withoutOverlaps && property == entry.temporal.validFrom)) {
            next->pkIndex = data.pkIndex;
            next->persistedPk = data.persistedPk;
        }
        next->topologies = data.topologies;
        next->incidence = data.incidence; // KERN-B2: same offsets, same liveness
        next->incidenceCovered = data.incidenceCovered;
        auto keep = [&](const auto& from, auto& to) {
            for (auto& [key, graph] : from) {
                if (std::get<0>(key) != property && std::get<1>(key) != property) {
                    to[key] = graph;
                }
            }
        };
        keep(data.temporalGraphs, next->temporalGraphs);
        keep(data.temporalGraphBases, next->temporalGraphBases);
        if (property != entry.temporal.eventTime) {
            next->temporalShortcuts = data.temporalShortcuts;
            next->temporalShortcutBase = data.temporalShortcutBase;
            next->temporalShortcutCovered = data.temporalShortcutCovered;
        }
        // The planner estimates came along in scatterColumn (KERN-O11).
    }
    {
        gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: the change log outlives the statement
        TableChange change;
        change.updatedProperty = property;
        change.updated = std::make_shared<const cudf::column>(sorted->view());
        recordChange(*next, data, std::move(change));
    }
    setTable(table, next);
    wal_->update(table, property, sorted->view(), vals->view().column(0));
    trackWrite(table, property, sorted->view());
}

namespace {

// Sorted unique live offsets among `rows`.
std::unique_ptr<cudf::column> liveTargets(const TableData& data, const cudf::column_view& rows,
    const std::string& what, uint32_t log2) {
    auto offsets = toOffsets(rows);
    checkRange(offsets->view(), data.numOffsets, what);
    auto sorted = dedupLast(offsets->view()).first;
    if (sorted->size() == 0) {
        return sorted;
    }
    auto live = liveAt(data, sorted->view(), log2);
    auto kept = cudf::apply_boolean_mask(cudf::table_view({sorted->view()}), live->view(),
        gpu::stream(), gpu::memoryResource());
    return std::move(kept->release()[0]);
}

} // namespace

uint64_t Transaction::deleteRels(table_id_t relConnection, const cudf::column_view& rows) {
    requireWrite();
    auto& entry = entryOf(catalog(), relConnection);
    if (!entry.isRel()) {
        throw RuntimeException(entry.name + " is not a rel table.");
    }
    auto& data = tableData(relConnection);
    auto targets = liveTargets(data, rows, "rel table " + entry.name, segmentSizeLog2());
    auto count = static_cast<uint64_t>(targets->size());
    if (count == 0) {
        return 0;
    }
    deleteLiveRels(relConnection, targets->view());
    return count;
}

void Transaction::deleteLiveRels(table_id_t relConnection, const cudf::column_view& targets) {
    auto& data = tableData(relConnection);
    logCatalogIfChanged();
    auto nextRels = markDeleted(manager_, data, targets, &versionMarks_);
    {
        gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: the change log outlives the statement
        TableChange change;
        change.deleted = std::make_shared<const cudf::column>(targets);
        recordChange(*nextRels, data, std::move(change));
    }
    setTable(relConnection, std::move(nextRels));
    wal_->remove(relConnection, targets);
    trackWrite(relConnection, catalog::INVALID_PROPERTY_ID, targets);
}

uint64_t Transaction::deleteNodes(table_id_t nodeTable, const cudf::column_view& rows,
    bool detach) {
    requireWrite();
    auto& entry = catalog().getTable(nodeTable);
    if (!entry.isNode()) {
        throw RuntimeException(entry.name + " is not a node table.");
    }
    auto targets = liveTargets(tableData(nodeTable), rows, "table " + entry.name,
        segmentSizeLog2());
    auto count = static_cast<uint64_t>(targets->size());
    if (count == 0) {
        return 0;
    }
    for (auto rel : catalog().relTablesReferencing(nodeTable)) {
        for (auto& conn : rel->connections) {
            for (int side = 0; side < 2; side++) {
                bool bySrc = side == 0;
                if ((bySrc ? conn.src : conn.dst) != nodeTable) {
                    continue;
                }
                // KERN-B7: in proportion to the rels of these nodes (see relsTouching).
                auto touching = relsTouching(*rel, tableData(conn.id), targets->view(), bySrc, segmentSizeLog2(),
                    static_cast<int64_t>(tableData(conn.src).numOffsets), static_cast<int64_t>(tableData(conn.dst).numOffsets));
                if (touching->size() == 0) {
                    continue;
                }
                if (!detach) {
                    // Name one offending node.
                    auto ends = gather(conn.id, touching->view(),
                        {bySrc ? SRC_COLUMN : DST_COLUMN});
                    auto node = columnValue(ends.table->view().column(0), TypeID::INTERNAL_ID, 0);
                    throw RuntimeException(
                        "Node(nodeOffset: " + std::to_string(offsetOf(node.get<int64_t>())) +
                        ") has connected edges in table " + rel->name + " in the " +
                        (bySrc ? "fwd" : "bwd") +
                        " direction, which cannot be deleted. Please delete the edges first or "
                        "try DETACH DELETE.");
                }
                deleteLiveRels(conn.id, touching->view()); // sorted, unique, live
            }
        }
    }
    logCatalogIfChanged();
    auto& before = tableData(nodeTable);
    auto next = markDeleted(manager_, before, targets->view(), &versionMarks_);
    // The key index without the deleted rows: a filter, not a new sort.
    std::shared_ptr<const PkIndex> index;
    {
        std::lock_guard lock(before.cacheMutex);
        index = before.pkIndex;
    }
    if (index) {
        next->pkIndex = removeFromIndex(*index, targets->view());
    }
    {
        gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: the change log outlives the statement
        TableChange change;
        change.deleted = std::make_shared<const cudf::column>(targets->view());
        recordChange(*next, before, std::move(change));
    }
    setTable(nodeTable, next);
    wal_->remove(nodeTable, targets->view());
    trackWrite(nodeTable, catalog::INVALID_PROPERTY_ID, targets->view());
    return count;
}

std::unique_ptr<cudf::column> Transaction::nextValues(catalog::sequence_id_t sequence,
    uint64_t count) {
    auto def = catalog().findSequence(sequence);
    if (!def) {
        throw RuntimeException("Sequence id " + std::to_string(sequence) + " does not exist.");
    }
    std::vector<int64_t> values;
    auto first = manager_.sequenceNext(sequence, *def, count, values);
    if (wal_) {
        wal_->sequence(sequence, manager_.sequenceCurrent(sequence));
    }
    if (values.empty()) {
        return sequenceColumn(first, static_cast<size_type>(count), def->increment);
    }
    // The sequence cycled inside the batch: the values were generated on the host.
    std::vector<Value> boxed;
    for (auto v : values) {
        boxed.emplace_back(v);
    }
    return valuesToColumn(boxed, TypeID::INT64);
}

int64_t Transaction::currentValue(catalog::sequence_id_t sequence) const {
    return manager_.sequenceCurrent(sequence);
}

void Transaction::setSequenceValue(catalog::sequence_id_t sequence, int64_t value) {
    requireWrite();
    manager_.sequenceRestore(sequence, value);
    if (wal_) {
        wal_->sequence(sequence, value);
    }
}

// ---------------------------------------------------------------- DDL

catalog::Catalog& Transaction::catalogForWrite() {
    requireWrite();
    auto copy = std::make_shared<catalog::Catalog>(*state_->catalog);
    if (!catalogCopied_) {
        copy->setVersion(copy->version() + 1);
        catalogCopied_ = true;
    }
    auto next = std::make_shared<DatabaseState>(*state_);
    next->catalog = copy;
    state_ = std::move(next);
    catalogDirty_ = true;
    return *copy;
}

table_id_t Transaction::createNodeTable(catalog::NodeTableDefinition definition) {
    auto id = catalogForWrite().createNodeTable(std::move(definition));
    auto data = std::make_shared<TableData>();
    data->id = id;
    setTable(id, data);
    logCatalogIfChanged();
    wal_->createTable(id, false);
    if (catalog().getTable(id).temporal.systemVersioning) {
        createHistoryTable(id);
    }
    return id;
}

table_id_t Transaction::createRelTable(catalog::RelTableDefinition definition) {
    auto id = catalogForWrite().createRelTable(std::move(definition));
    logCatalogIfChanged();
    for (auto& conn : catalog().getTable(id).connections) {
        auto data = std::make_shared<TableData>();
        data->id = conn.id;
        data->isRel = true;
        setTable(conn.id, data);
        wal_->createTable(conn.id, true);
        if (catalog().getTable(id).temporal.systemVersioning) {
            createHistoryTable(conn.id);
        }
    }
    return id;
}

void Transaction::dropTable(table_id_t table) {
    auto entry = catalog().getTable(table); // copy: the catalog changes below
    catalogForWrite().dropTable(table);
    logCatalogIfChanged();
    auto drop = [&](table_id_t id) {
        setTable(id, nullptr);
        wal_->dropTable(id);
        if (entry.temporal.systemVersioning) {
            setTable(historyId(id), nullptr);
            wal_->dropTable(historyId(id));
        }
    };
    if (entry.isNode()) {
        drop(table);
    } else {
        for (auto& conn : entry.connections) {
            drop(conn.id);
        }
    }
}

property_id_t Transaction::addProperty(table_id_t table, catalog::PropertyDefinition property) {
    {
        auto& before = catalog().getTable(table);
        if (before.isRel() && defaultSequence(before, property)) {
            throw RuntimeException("Cannot set a non-constant default value when adding columns "
                                   "on REL tables.");
        }
    }
    auto id = catalogForWrite().addProperty(table, std::move(property));
    logCatalogIfChanged();
    auto& entry = catalog().getTable(table);
    auto def = *entry.findProperty(id);
    if (auto seq = defaultSequence(entry, def)) {
        // Existing rows draw values from the sequence, in offset order of the live rows.
        auto& data = tableData(table);
        auto ids = std::vector<std::unique_ptr<cudf::column>>{};
        std::vector<cudf::column_view> idViews;
        for (uint32_t s = 0; s < data.segments.size(); s++) {
            auto rows = readSegmentRows(entry, data, s, {ID_COLUMN});
            ids.push_back(std::move(rows.table->release()[0]));
            idViews.push_back(ids.back()->view());
        }
        setTable(table, addColumn(manager_, data, StoredColumn{id, def.type}, Value::null(def.type)));
        wal_->addColumn(table, id, def.type, Value::null(def.type));
        if (entry.temporal.systemVersioning) {
            // As below: older versions do not store it.
            auto null = Value::null(def.type);
            setTable(historyId(table), addColumn(manager_, tableData(historyId(table)), StoredColumn{id, def.type}, null));
            wal_->addColumn(historyId(table), id, def.type, null);
        }
        for (auto& v : idViews) {
            if (v.size() == 0) {
                continue;
            }
            auto values = nextValues(*seq, static_cast<uint64_t>(v.size()));
            if (def.type.id() != TypeID::INT64) {
                values = conformToType(std::move(values), def.type);
            }
            updateProperty(table, v, id, values->view());
        }
        return id;
    }
    std::vector<table_id_t> storage;
    if (entry.isNode()) {
        storage.push_back(table);
    } else {
        for (auto& c : entry.connections) {
            storage.push_back(c.id);
        }
    }
    for (auto s : storage) {
        setTable(s, addColumn(manager_, tableData(s), StoredColumn{id, def.type}, def.defaultValue));
        wal_->addColumn(s, id, def.type, def.defaultValue);
        if (entry.temporal.systemVersioning) {
            // Older versions do not store it (mask bit clear): they read through to the current row.
            auto null = Value::null(def.type);
            setTable(historyId(s), addColumn(manager_, tableData(historyId(s)), StoredColumn{id, def.type}, null));
            wal_->addColumn(historyId(s), id, def.type, null);
        }
    }
    return id;
}

void Transaction::dropProperty(table_id_t table, property_id_t property) {
    catalogForWrite().dropProperty(table, property);
    logCatalogIfChanged();
    auto& entry = catalog().getTable(table);
    std::vector<table_id_t> storage;
    if (entry.isNode()) {
        storage.push_back(table);
    } else {
        for (auto& c : entry.connections) {
            storage.push_back(c.id);
        }
    }
    for (auto s : storage) {
        setTable(s, dropColumn(tableData(s), property));
        wal_->dropColumn(s, property);
        if (entry.temporal.systemVersioning) {
            setTable(historyId(s), dropColumn(tableData(historyId(s)), property));
            wal_->dropColumn(historyId(s), property);
        }
    }
}

table_id_t Transaction::addConnection(table_id_t relTable, table_id_t src, table_id_t dst) {
    auto id = catalogForWrite().addConnection(relTable, src, dst);
    logCatalogIfChanged();
    auto data = std::make_shared<TableData>();
    data->id = id;
    data->isRel = true;
    setTable(id, data);
    wal_->createTable(id, true);
    if (catalog().getTable(relTable).temporal.systemVersioning) {
        createHistoryTable(id);
    }
    return id;
}

void Transaction::dropConnection(table_id_t relTable, table_id_t src, table_id_t dst) {
    auto conn = *catalog().getTable(relTable).findConnection(src, dst);
    bool versioned = catalog().getTable(relTable).temporal.systemVersioning;
    catalogForWrite().dropConnection(relTable, src, dst);
    logCatalogIfChanged();
    setTable(conn.id, nullptr);
    wal_->dropTable(conn.id);
    if (versioned) {
        setTable(historyId(conn.id), nullptr);
        wal_->dropTable(historyId(conn.id));
    }
}

Transaction::Savepoint Transaction::savepoint() const {
    return {state_, wal_ ? wal_->size() : 0, catalogDirty_, tracks_, versionMarks_.size()};
}

void Transaction::undoVersionMarks(size_t keep) {
    // A transaction can end on a thread that has not touched the GPU (no current context): the sync
    // would throw and the rollback would stop before it released the writer.
    gpu::bindThread();
    while (versionMarks_.size() > keep) {
        auto& m = versionMarks_.back();
        m.versions->undo(m.before);
        versionMarks_.pop_back();
    }
    gpu::stream().sync();
}

void Transaction::rollbackTo(const Savepoint& savepoint) {
    requireWrite();
    undoVersionMarks(savepoint.versionMarks);
    state_ = savepoint.state;
    wal_->truncate(savepoint.walSize);
    catalogDirty_ = savepoint.catalogDirty;
    tracks_ = savepoint.tracks;
}

} // namespace creekdb::storage
